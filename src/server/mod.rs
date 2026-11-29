//! axum HTTP surface for `okf serve`: `/ops/*`, `/health`, discovery file.
//!
//! Stage C starts with the blocking op plane and the discovery contract the
//! public `OKFClient` depends on. Long ops can be submitted with
//! `mode="job"` (currently `reembed`) or `POST /jobs/{op}`; the owner keeps
//! job state in memory and runs the blocking router op on the same
//! `spawn_blocking` pool, serialised by one owner lock. The MCP mount and
//! TCP/UDS transports are live M4 surfaces.

/// The blocking client, at its 0.16 path. It lives in `crate::client` from
/// 0.17 so a build without the server can have it.
pub use crate::client::blocking as client;
pub use crate::client::discovery_file;

use crate::error::{Envelope, OkfError, Result};
use crate::ops::{Router, OP_NAMES};
use crate::settings::Settings;
use axum::body::Bytes;
#[cfg(feature = "mcp")]
use axum::extract::Request;
use axum::extract::{Path, State};
use axum::http::StatusCode;
#[cfg(feature = "mcp")]
use axum::response::Response;
#[cfg(feature = "mcp")]
use axum::routing::any;
use axum::routing::{get, post};
use axum::{Json, Router as AxumRouter};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
struct AppState {
    router: Arc<Router>,
    settings: Settings,
    jobs: JobManager,
    /// One lock per owner: Ladybug connections are not concurrent. Python's
    /// `LockedRouter` serialises every op; HTTP jobs take the same lock.
    op_lock: Arc<Mutex<()>>,
    #[cfg(feature = "mcp")]
    mcp: crate::mcp::McpHttpService,
}

/// Public job view returned by `/jobs` and `/jobs/{id}`.
///
/// The field names and terminal statuses mirror Python 0.15's
/// `JobRegistry.view()`: clients can poll `phase`/`done`/`total` and read a
/// cancelled reembed's partial counts from `result`.
#[derive(Clone, Serialize)]
struct JobView {
    id: String,
    op: String,
    status: String,
    kwargs: Map<String, Value>,
    phase: Option<String>,
    done: usize,
    total: usize,
    submitted: u64,
    started: Option<u64>,
    finished: Option<u64>,
    result: Value,
    error: Option<Value>,
    elapsed: f64,
}

struct Job {
    view: JobView,
    cancel: Arc<AtomicBool>,
}

#[derive(Clone, Default)]
struct JobManager {
    jobs: Arc<Mutex<BTreeMap<String, Job>>>,
    next: Arc<AtomicU64>,
}

const KEEP_TERMINAL: usize = 64;
const RETIRE_AFTER_SECS: u64 = 3600;

pub use crate::meta::ops::JOB_OPS;

impl JobManager {
    fn new_id(&self) -> String {
        let n = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{:08x}{:04x}", now_secs() as u32, n as u16)
    }

    #[cfg(test)]
    fn submit_with<F>(&self, op: &str, run: F) -> String
    where
        F: FnOnce() -> Result<Value> + Send + 'static,
    {
        let id = self.new_id();
        let cancel = Arc::new(AtomicBool::new(false));
        let view = JobView {
            id: id.clone(),
            op: op.to_string(),
            status: "queued".into(),
            kwargs: Map::new(),
            phase: None,
            done: 0,
            total: 0,
            submitted: now_secs(),
            started: None,
            finished: None,
            result: Value::Null,
            error: None,
            elapsed: 0.0,
        };
        self.jobs.lock().expect("job mutex").insert(
            id.clone(),
            Job {
                view,
                cancel: cancel.clone(),
            },
        );
        let jobs = self.clone();
        let job_id = id.clone();
        let worker_cancel = cancel.clone();
        tokio::task::spawn_blocking(move || {
            // Test-only hook: lets the parity smoke cancel a job while it is
            // still running without loading a large model on every CI box.
            if let Ok(delay) = std::env::var("OKFGRAPH_JOB_TEST_DELAY_MS") {
                if let Ok(millis) = delay.parse::<u64>() {
                    std::thread::sleep(std::time::Duration::from_millis(millis));
                }
            }
            if jobs.is_cancelled(&job_id) || worker_cancel.load(Ordering::Acquire) {
                jobs.finish(&job_id, "cancelled", Value::Null, None);
                return;
            }
            // Only the op's cooperative result decides cancellation: a
            // cancel that arrived after the op finished must not rewrite its
            // successful result, exactly like Python's JobRegistry.
            jobs.set_running(&job_id);
            match run() {
                Ok(value) => {
                    let status = if value.get("cancelled") == Some(&Value::Bool(true)) {
                        "cancelled"
                    } else {
                        "done"
                    };
                    jobs.finish(&job_id, status, value, None);
                }
                Err(err) => jobs.finish(
                    &job_id,
                    "failed",
                    Value::Null,
                    Some(serde_json::to_value(err.envelope_body()).unwrap_or(Value::Null)),
                ),
            }
        });
        id
    }

    fn submit(
        &self,
        op: &str,
        params: Map<String, Value>,
        router: Arc<Router>,
        op_lock: Arc<Mutex<()>>,
    ) -> Result<String> {
        if !JOB_OPS.contains(&op) {
            return Err(
                OkfError::new("BAD_VALUE", format!("'{op}' cannot run as a job"))
                    .op("jobs")
                    .field("job_ops", json!(JOB_OPS)),
            );
        }
        if self.has_running("reembed") || router.reembed_active() {
            return Err(OkfError::new(
                "REEMBED_IN_PROGRESS",
                "another reembed is already running (or queued) on this graph",
            )
            .op("reembed")
            .remedy("watch GET /jobs/<id>, or cancel it with POST /jobs/<id>/cancel"));
        }
        // Claim before publishing the queued record: a second submit (or a
        // sync reembed) must see the slot taken immediately. The guard is
        // moved into the worker and released on every exit path.
        let Some(claim) = router.try_claim_reembed() else {
            return Err(OkfError::new(
                "REEMBED_IN_PROGRESS",
                "another reembed is already running (or queued) on this graph",
            )
            .op("reembed")
            .remedy("watch GET /jobs/<id>, or cancel it with POST /jobs/<id>/cancel"));
        };
        let id = self.new_id();
        let cancel = Arc::new(AtomicBool::new(false));
        let view = JobView {
            id: id.clone(),
            op: op.to_string(),
            status: "queued".into(),
            kwargs: params.clone(),
            phase: None,
            done: 0,
            total: 0,
            submitted: now_secs(),
            started: None,
            finished: None,
            result: Value::Null,
            error: None,
            elapsed: 0.0,
        };
        self.jobs.lock().expect("job mutex").insert(
            id.clone(),
            Job {
                view,
                cancel: cancel.clone(),
            },
        );
        let jobs = self.clone();
        let job_id = id.clone();
        let run: Box<dyn FnOnce() -> Result<Value> + Send> = {
            let progress_jobs = jobs.clone();
            let progress_id = job_id.clone();
            let progress = move |phase: &str, done: usize, total: usize| {
                progress_jobs.set_progress(&progress_id, phase, done, total);
            };
            let cancelled = {
                let flag = cancel.clone();
                move || flag.load(Ordering::Acquire)
            };
            let params = params.clone();
            let router = Arc::clone(&router);
            let reembed_lock = Arc::clone(&op_lock);
            Box::new(move || {
                // Same order as a sync `/ops/reembed`: owner lock, then the
                // inter-process write lock. No `Router::call` here, so the
                // write lock is not taken twice.
                let _owner_guard = reembed_lock.lock().expect("op lock");
                router.reembed_with_control_locked(
                    &params,
                    crate::ops::ReembedControl {
                        progress: Some(Arc::new(progress)),
                        cancelled: Some(Arc::new(cancelled)),
                    },
                    claim,
                )
            })
        };
        tokio::task::spawn_blocking(move || {
            if let Ok(delay) = std::env::var("OKFGRAPH_JOB_TEST_DELAY_MS") {
                if let Ok(millis) = delay.parse::<u64>() {
                    std::thread::sleep(std::time::Duration::from_millis(millis));
                }
            }
            // Do not short-circuit here: a queued reembed must enter the op so
            // its cooperative hook can return the same cancelled-with-counts
            // report Python produces, even when the cancel arrived first.
            // Only the op's own `cancelled` flag decides the terminal status;
            // a cancel after completion must not rewrite a successful result.
            jobs.set_running(&job_id);
            match run() {
                Ok(value) => {
                    let status = if value.get("cancelled") == Some(&Value::Bool(true)) {
                        "cancelled"
                    } else {
                        "done"
                    };
                    jobs.finish(&job_id, status, value, None);
                }
                Err(err) => jobs.finish(
                    &job_id,
                    "failed",
                    Value::Null,
                    Some(serde_json::to_value(err.envelope_body()).unwrap_or(Value::Null)),
                ),
            }
        });
        Ok(id)
    }

    fn has_running(&self, op: &str) -> bool {
        self.jobs.lock().expect("job mutex").values().any(|job| {
            job.view.op == op
                && matches!(
                    job.view.status.as_str(),
                    "queued" | "running" | "cancelling"
                )
        })
    }

    fn retire_locked(jobs: &mut BTreeMap<String, Job>) {
        let now = now_secs();
        jobs.retain(|_, job| {
            job.view
                .finished
                .is_none_or(|finished| now.saturating_sub(finished) <= RETIRE_AFTER_SECS)
        });
    }

    fn view_with_elapsed(view: &JobView) -> JobView {
        let mut view = view.clone();
        // Python's `view()` reports 0.0 until the worker actually starts.
        view.elapsed = match view.started {
            Some(started) => {
                let end = view.finished.unwrap_or_else(now_secs);
                (end.saturating_sub(started) as f64 * 10.0).round() / 10.0
            }
            None => 0.0,
        };
        view
    }

    fn list(&self) -> Vec<JobView> {
        let mut jobs = self.jobs.lock().expect("job mutex");
        Self::retire_locked(&mut jobs);
        let mut rows: Vec<JobView> = jobs
            .values()
            .map(|job| Self::view_with_elapsed(&job.view))
            .collect();
        rows.sort_by(|a, b| b.submitted.cmp(&a.submitted).then_with(|| b.id.cmp(&a.id)));
        for row in &mut rows {
            row.result = Value::Null;
            row.error = None;
        }
        rows.truncate(KEEP_TERMINAL);
        rows
    }

    fn get(&self, id: &str) -> Option<JobView> {
        self.jobs
            .lock()
            .expect("job mutex")
            .get(id)
            .map(|job| Self::view_with_elapsed(&job.view))
    }

    fn cancel(&self, id: &str) -> Option<JobView> {
        let mut jobs = self.jobs.lock().expect("job mutex");
        let job = jobs.get_mut(id)?;
        job.cancel.store(true, Ordering::Release);
        if matches!(job.view.status.as_str(), "queued" | "running") {
            job.view.status = "cancelling".into();
        }
        Some(Self::view_with_elapsed(&job.view))
    }

    /// Ask every unfinished job to stop (shutdown). Returns how many.
    fn cancel_active(&self) -> usize {
        let ids: Vec<String> = {
            let jobs = self.jobs.lock().expect("job mutex");
            jobs.iter()
                .filter(|(_, job)| !Self::is_terminal(&job.view.status))
                .map(|(id, _)| id.clone())
                .collect()
        };
        for id in &ids {
            self.cancel(id);
        }
        ids.len()
    }

    /// How many jobs have not reached a terminal state.
    fn active_count(&self) -> usize {
        self.jobs
            .lock()
            .expect("job mutex")
            .values()
            .filter(|job| !Self::is_terminal(&job.view.status))
            .count()
    }

    fn is_terminal(status: &str) -> bool {
        matches!(status, "done" | "failed" | "cancelled")
    }

    #[cfg(test)]
    fn is_cancelled(&self, id: &str) -> bool {
        self.jobs
            .lock()
            .expect("job mutex")
            .get(id)
            .map(|job| job.cancel.load(Ordering::Acquire))
            .unwrap_or(false)
    }

    fn set_running(&self, id: &str) {
        if let Some(job) = self.jobs.lock().expect("job mutex").get_mut(id) {
            if job.view.status == "queued" {
                job.view.status = "running".into();
                job.view.started = Some(now_secs());
            }
        }
    }

    fn set_progress(&self, id: &str, phase: &str, done: usize, total: usize) {
        if let Some(job) = self.jobs.lock().expect("job mutex").get_mut(id) {
            job.view.phase = Some(phase.to_string());
            job.view.done = done;
            job.view.total = total;
        }
    }

    fn finish(&self, id: &str, status: &str, result: Value, error: Option<Value>) {
        if let Some(job) = self.jobs.lock().expect("job mutex").get_mut(id) {
            job.view.status = status.to_string();
            job.view.finished = Some(now_secs());
            job.view.result = result;
            job.view.error = error;
            // Python keeps the last progress phase on terminal records.
        }
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_secs())
        .unwrap_or_default()
}

fn envelope_json(
    op: &str,
    result: std::result::Result<Value, OkfError>,
) -> (StatusCode, Json<Value>) {
    let status = match &result {
        Err(err) => match err.code.as_str() {
            "DB_LOCKED" | "WRITE_LOCK_TIMEOUT" | "REEMBED_IN_PROGRESS" => StatusCode::CONFLICT,
            "BAD_VALUE" | "MISSING_PARAM" | "FILE_NOT_FOUND" | "CONFIG_INVALID" => {
                StatusCode::BAD_REQUEST
            }
            _ => StatusCode::OK,
        },
        Ok(_) => StatusCode::OK,
    };
    envelope_json_status(op, result, status)
}

fn envelope_json_status(
    op: &str,
    result: std::result::Result<Value, OkfError>,
    status: StatusCode,
) -> (StatusCode, Json<Value>) {
    let body = match result {
        Ok(data) => Envelope::success(op, data),
        Err(err) => Envelope::failure(op, &err),
    };
    (status, Json(serde_json::to_value(body).expect("envelope")))
}

fn unknown_op(op: &str) -> (StatusCode, Json<Value>) {
    let err = OkfError::new("BAD_VALUE", format!("unknown op '{op}'"))
        .field("op", json!(op))
        .field("ops", json!(OP_NAMES));
    envelope_json_status(op, Err(err), StatusCode::NOT_FOUND)
}

fn submit_result(
    state: &Arc<AppState>,
    op: &str,
    mut params: Map<String, Value>,
) -> (StatusCode, Json<Value>) {
    // The transport-level switch is not an op argument stored on the record.
    params.remove("mode");
    match state.jobs.submit(
        op,
        params,
        Arc::clone(&state.router),
        Arc::clone(&state.op_lock),
    ) {
        Ok(id) => envelope_json(
            op,
            Ok(json!({
                "job": id,
                "status": "queued",
                "op": op,
            })),
        ),
        Err(err) => {
            let status = if err.code == "REEMBED_IN_PROGRESS" {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            envelope_json_status(op, Err(err), status)
        }
    }
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let db_path = std::path::absolute(&state.settings.db_path)
        .unwrap_or_else(|_| PathBuf::from(&state.settings.db_path));
    let data = json!({
        "db_path": db_path.to_string_lossy(),
        "created": state.router.db_created(),
        "pid": std::process::id(),
        "ops": OP_NAMES,
        "lanes": state.router.lanes().unwrap_or(Value::Null),
        // OKF-3: what a client checks before it calls anything.
        "contract": crate::meta::ops::CONTRACT,
        "version": env!("CARGO_PKG_VERSION"),
        "features": crate::meta::ops::build_features(),
        "op_catalog": crate::meta::ops::op_catalog(),
        // OKF-8: the graph's pin next to the engine's, per lane.
        "pins": state.router.pin_report().unwrap_or(Value::Null),
    });
    Json(serde_json::to_value(Envelope::success("health", data)).expect("envelope"))
}

#[cfg(feature = "mcp")]
async fn mcp_http(State(state): State<Arc<AppState>>, request: Request) -> Response {
    state.mcp.handle(request).await
}

async fn list_ops() -> Json<Value> {
    Json(json!(OP_NAMES))
}

async fn list_jobs(State(state): State<Arc<AppState>>) -> Json<Value> {
    let jobs = serde_json::to_value(state.jobs.list()).expect("jobs");
    Json(serde_json::to_value(Envelope::success("jobs", jobs)).expect("envelope"))
}

async fn get_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> (StatusCode, Json<Value>) {
    match state.jobs.get(&id) {
        Some(view) => envelope_json("job", Ok(serde_json::to_value(view).expect("job"))),
        None => unknown_job(&id),
    }
}

async fn cancel_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> (StatusCode, Json<Value>) {
    match state.jobs.cancel(&id) {
        Some(view) => envelope_json("jobs.cancel", Ok(serde_json::to_value(view).expect("job"))),
        None => unknown_job(&id),
    }
}

async fn submit_job_op(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    body: Bytes,
) -> (StatusCode, Json<Value>) {
    let op = id;
    if !JOB_OPS.contains(&op.as_str()) {
        let err = OkfError::new("BAD_VALUE", format!("'{op}' cannot run as a job"))
            .op("jobs")
            .field("job_ops", json!(JOB_OPS));
        return envelope_json_status("job", Err(err), StatusCode::BAD_REQUEST);
    }
    let params = parse_params(&body, &op);
    let params = match params {
        Ok(params) => params,
        Err(status) => return status,
    };
    submit_result(&state, &op, params)
}

async fn submit_job_body(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> (StatusCode, Json<Value>) {
    let request: Map<String, Value> = if body.is_empty() {
        Map::new()
    } else {
        match serde_json::from_slice(&body) {
            Ok(map) => map,
            Err(err) => {
                return envelope_json(
                    "job",
                    Err(OkfError::new(
                        "BAD_VALUE",
                        format!("bad request body: {err}"),
                    )),
                )
            }
        }
    };
    let op = match request.get("op").and_then(Value::as_str) {
        Some(op) if JOB_OPS.contains(&op) => op.to_string(),
        Some(op) if OP_NAMES.contains(&op) => {
            let err = OkfError::new("BAD_VALUE", format!("'{op}' cannot run as a job"))
                .op("jobs")
                .field("job_ops", json!(JOB_OPS));
            return envelope_json_status("job", Err(err), StatusCode::BAD_REQUEST);
        }
        Some(op) => {
            let err = OkfError::new("BAD_VALUE", format!("unknown op '{op}'"))
                .field("op", json!(op))
                .field("ops", json!(OP_NAMES));
            return envelope_json_status("job", Err(err), StatusCode::NOT_FOUND);
        }
        None => {
            return envelope_json(
                "job",
                Err(OkfError::new("MISSING_PARAM", "job submission needs op")
                    .field("op", Value::Null)),
            )
        }
    };
    let mut params = request
        .get("params")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if params.is_empty() {
        for (key, value) in &request {
            if key != "op" && key != "params" {
                params.insert(key.clone(), value.clone());
            }
        }
    }
    submit_result(&state, &op, params)
}

fn parse_params(
    body: &[u8],
    op: &str,
) -> std::result::Result<Map<String, Value>, (StatusCode, Json<Value>)> {
    if body.is_empty() {
        return Ok(Map::new());
    }
    serde_json::from_slice(body).map_err(|err| {
        envelope_json(
            op,
            Err(OkfError::new(
                "BAD_VALUE",
                format!("bad request body: {err}"),
            )),
        )
    })
}

fn unknown_job(job_id: &str) -> (StatusCode, Json<Value>) {
    let err =
        OkfError::new("BAD_VALUE", format!("unknown job {job_id:?}")).field("job", json!(job_id));
    envelope_json_status("job", Err(err), StatusCode::NOT_FOUND)
}

async fn call_op(
    State(state): State<Arc<AppState>>,
    Path(op): Path<String>,
    body: Bytes,
) -> (StatusCode, Json<Value>) {
    if !OP_NAMES.contains(&op.as_str()) {
        return unknown_op(&op);
    }
    let mut params = match parse_params(&body, &op) {
        Ok(params) => params,
        Err(response) => return response,
    };
    // `OKFClient.reembed_job` uses this documented switch. Python pops the
    // mode before calling the op and refuses values other than `sync`/`job`.
    if op == "reembed" {
        if let Some(mode) = params.remove("mode") {
            let mode = match mode.as_str() {
                Some(value) => value,
                None => {
                    let shown = serde_json::to_string(&mode).unwrap_or_default();
                    return envelope_json(
                        &op,
                        Err(OkfError::new(
                            "BAD_VALUE",
                            format!("mode must be 'sync' or 'job', got {shown}"),
                        )
                        .op(&op)),
                    );
                }
            };
            if !matches!(mode, "sync" | "job") {
                return envelope_json(
                    &op,
                    Err(OkfError::new(
                        "BAD_VALUE",
                        format!("mode must be 'sync' or 'job', got '{mode}'"),
                    )
                    .op(&op)),
                );
            }
            if mode == "job" {
                return submit_result(&state, &op, params);
            }
        }
    }
    let router = Arc::clone(&state.router);
    let op_lock = Arc::clone(&state.op_lock);
    let op_name = op.clone();
    let result = tokio::task::spawn_blocking(move || {
        let _guard = op_lock.lock().expect("op lock");
        router.call(&op_name, &params)
    })
    .await
    .unwrap_or_else(|err| Err(OkfError::internal(err.to_string(), "join")));
    envelope_json(&op, result)
}

pub fn http_router(router: Arc<Router>, settings: Settings) -> AxumRouter {
    app_with_jobs(router, settings).0
}

/// The axum app and the job registry it serves, so shutdown can cancel jobs.
fn app_with_jobs(router: Arc<Router>, settings: Settings) -> (AxumRouter, JobManager) {
    let jobs = JobManager::default();
    let op_lock = Arc::new(Mutex::new(()));
    #[cfg(feature = "mcp")]
    let mcp = crate::mcp::McpHttpService::new(
        Arc::clone(&router) as Arc<dyn crate::ops::OpClient>,
        settings.clone(),
        Arc::clone(&op_lock),
    );
    let state = Arc::new(AppState {
        router,
        settings,
        jobs: jobs.clone(),
        op_lock,
        #[cfg(feature = "mcp")]
        mcp,
    });
    #[allow(unused_mut)]
    let mut app = AxumRouter::new()
        .route("/health", get(health))
        .route("/ops", get(list_ops))
        .route("/ops/{op}", post(call_op))
        .route("/jobs", get(list_jobs).post(submit_job_body))
        .route("/jobs/{id}", post(submit_job_op).get(get_job))
        .route("/jobs/{id}/cancel", post(cancel_job));
    #[cfg(feature = "mcp")]
    {
        app = app.route("/mcp", any(mcp_http));
    }
    (app.with_state(state), jobs)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ListenTarget {
    Tcp(String),
    Unix(PathBuf),
}

fn parse_listen(listen: &str) -> Result<ListenTarget> {
    if let Some(path) = listen.strip_prefix("unix://") {
        if path.is_empty() {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                "unix:// listen needs a socket path",
            ));
        }
        let path = std::path::absolute(path).unwrap_or_else(|_| PathBuf::from(path));
        Ok(ListenTarget::Unix(path))
    } else if !listen.is_empty() && listen.contains(':') {
        Ok(ListenTarget::Tcp(listen.to_string()))
    } else {
        Err(OkfError::new(
            "CONFIG_INVALID",
            format!("invalid --listen {listen:?}; use host:port or unix:///path"),
        ))
    }
}

/// The version of the discovery record's format (`<db>.serve.json`).
pub const DISCOVERY_FORMAT: u64 = 1;

/// `okf serve`'s exit code when another process owns the database. Stable:
/// a manager that sees it discovers the holder instead of retrying.
pub const LOCKED_EXIT_CODE: i32 = 3;

/// How long shutdown waits for cancelled jobs to stop.
const SHUTDOWN_JOB_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

/// `path` made absolute and canonical, without Windows' `\\?\` prefix.
fn canonical_db_path(path: &str) -> String {
    let full = std::fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| PathBuf::from(path));
    let text = full.to_string_lossy().into_owned();
    match text.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC\\") => rest.to_string(),
        _ => text,
    }
}

/// The discovery record (format 1). `started_at` is Unix seconds.
fn discovery_record(url: &str, db_path: &str) -> Value {
    json!({
        "format": DISCOVERY_FORMAT,
        "url": url,
        "pid": std::process::id(),
        "db_path": canonical_db_path(db_path),
        "started_at": now_secs(),
        "version": env!("CARGO_PKG_VERSION"),
        "contract": crate::meta::ops::CONTRACT,
    })
}

/// Write `bytes` to a temp name next to `path`, then rename it into place,
/// so a reader never sees half a record.
fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let temp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    std::fs::write(&temp, bytes)?;
    std::fs::rename(&temp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temp);
    })
}

/// Whether opening the database failed because another process holds it.
fn is_lock_failure(err: &OkfError) -> bool {
    if err.code == "DB_LOCKED" {
        return true;
    }
    // lbug: "IO exception: Could not set lock on file : <path> (Error: 33)".
    let message = err.message.to_ascii_lowercase();
    err.code == "INTERNAL" && message.contains("could not set lock")
}

/// `DB_LOCKED` for a database another process owns, naming the holder when
/// its discovery record says who it is.
fn locked_error(db_path: &str, cause: &OkfError) -> OkfError {
    let record: Option<Value> = std::fs::read_to_string(discovery_file(db_path))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());
    let holder_pid = record
        .as_ref()
        .and_then(|r| r.get("pid"))
        .and_then(Value::as_u64);
    let holder_url = record
        .as_ref()
        .and_then(|r| r.get("url"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut err = OkfError::new("DB_LOCKED", format!("another process owns {db_path}"))
        .op("serve")
        .field(
            "cause",
            json!(cause.message.lines().next().unwrap_or_default()),
        )
        .field("db_path", json!(canonical_db_path(db_path)))
        .field("holder_pid", json!(holder_pid))
        .field("holder_url", json!(holder_url));
    err = err.remedy(match (&holder_url, holder_pid) {
        (Some(url), _) => format!(
            "use the okf serve at {url} (okf and okf-mcp find it on their own), or stop it first"
        ),
        (None, Some(pid)) => format!("stop process {pid}, or use the okf serve it runs"),
        (None, None) => "close the other process using this database (an okf, okf-mcp or Python okfgraph), then retry".into(),
    });
    err
}

/// The one stderr line `okf serve` prints when the database is locked.
pub fn locked_line(err: &OkfError) -> String {
    json!({
        "kind": "locked",
        "code": err.code,
        "db_path": err.fields.get("db_path"),
        "holder_pid": err.fields.get("holder_pid"),
        "holder_url": err.fields.get("holder_url"),
        "fix": err.remedy,
    })
    .to_string()
}

/// Resolves on Ctrl-C, and on SIGTERM (Unix) or Ctrl-Break / console close /
/// system shutdown (Windows).
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                match term.as_mut() {
                    Some(term) => { term.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
        }
    }
    #[cfg(windows)]
    {
        use tokio::signal::windows;
        let mut brk = windows::ctrl_break().ok();
        let mut close = windows::ctrl_close().ok();
        let mut shutdown = windows::ctrl_shutdown().ok();
        // A signal that could not be installed never fires.
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                match brk.as_mut() {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
            _ = async {
                match close.as_mut() {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
            _ = async {
                match shutdown.as_mut() {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Cancel unfinished jobs and wait (up to [`SHUTDOWN_JOB_WAIT`]) for them to
/// stop. A reembed stops at its next batch; finished batches stay committed.
async fn stop_jobs(jobs: &JobManager) {
    let asked = jobs.cancel_active();
    if asked == 0 {
        return;
    }
    tracing::info!("okf serve: cancelling {asked} running job(s) before exit");
    let jobs = jobs.clone();
    let left = tokio::task::spawn_blocking(move || {
        let start = std::time::Instant::now();
        while jobs.active_count() > 0 && start.elapsed() < SHUTDOWN_JOB_WAIT {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        jobs.active_count()
    })
    .await
    .unwrap_or(0);
    if left > 0 {
        tracing::warn!("okf serve: {left} job(s) still running after {SHUTDOWN_JOB_WAIT:?}");
    }
}

/// Own the database, then write the discovery record (so "the record
/// exists" means "ready"), serve until a shutdown signal, stop running jobs,
/// and remove the record and a Unix socket (if this owner created one).
async fn serve_bound<L>(
    listener: L,
    url: String,
    settings: &Settings,
    socket: Option<PathBuf>,
) -> Result<PathBuf>
where
    L: axum::serve::Listener + Send + 'static,
    L::Addr: std::fmt::Debug,
{
    serve_until(listener, url, settings, socket, shutdown_signal()).await
}

async fn serve_until<L, S>(
    listener: L,
    url: String,
    settings: &Settings,
    socket: Option<PathBuf>,
    shutdown: S,
) -> Result<PathBuf>
where
    L: axum::serve::Listener + Send + 'static,
    L::Addr: std::fmt::Debug,
    S: std::future::Future<Output = ()> + Send + 'static,
{
    let router = match Router::open(settings) {
        Ok(router) => Arc::new(router),
        Err(err) if is_lock_failure(&err) => return Err(locked_error(&settings.db_path, &err)),
        Err(err) => return Err(err),
    };
    let (app, jobs) = app_with_jobs(router, settings.clone());
    let discovery = discovery_file(&settings.db_path);
    let record = discovery_record(&url, &settings.db_path);
    write_atomic(
        &discovery,
        serde_json::to_string_pretty(&record)
            .expect("record")
            .as_bytes(),
    )
    .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))?;
    tracing::info!("okf serve: {url} owns {}", settings.db_path);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await;
    stop_jobs(&jobs).await;
    let _ = std::fs::remove_file(&discovery);
    if let Some(path) = socket {
        let _ = std::fs::remove_file(path);
    }
    result.map_err(|err| OkfError::internal(err.to_string(), "axum"))?;
    Ok(discovery)
}

#[cfg(unix)]
fn bind_unix(path: &std::path::Path) -> Result<tokio::net::UnixListener> {
    match tokio::net::UnixListener::bind(path) {
        Ok(listener) => Ok(listener),
        Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
            // A stale socket file is common after SIGKILL. Refuse to displace
            // a live listener; otherwise clear the file and retry once.
            if std::os::unix::net::UnixStream::connect(path).is_ok() {
                return Err(OkfError::new(
                    "DB_LOCKED",
                    format!("unix socket already in use: {}", path.display()),
                )
                .field("path", json!(path.to_string_lossy())));
            }
            std::fs::remove_file(path)
                .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))?;
            tokio::net::UnixListener::bind(path)
                .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))
        }
        Err(err) => Err(OkfError::internal(err.to_string(), "std::io::Error")),
    }
}

#[cfg(unix)]
async fn serve_unix(settings: &Settings, path: PathBuf) -> Result<PathBuf> {
    let listener = bind_unix(&path)?;
    let url = format!("unix://{}", path.to_string_lossy());
    serve_bound(listener, url, settings, Some(path)).await
}

#[cfg(not(unix))]
async fn serve_unix(_settings: &Settings, path: PathBuf) -> Result<PathBuf> {
    Err(OkfError::new(
        "CONFIG_INVALID",
        format!(
            "unix sockets are unavailable on this platform: {}",
            path.display()
        ),
    ))
}

/// Own the database and serve the HTTP op plane until Ctrl-C. Returns the
/// discovery file path so the CLI can print it. Accepts `host:port` and, on
/// Unix hosts, `unix:///absolute/path`.
pub fn serve(settings: &Settings, listen: &str) -> Result<PathBuf> {
    let target = parse_listen(listen)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| OkfError::internal(err.to_string(), "tokio"))?;
    runtime.block_on(async move {
        match target {
            ListenTarget::Tcp(addr) => {
                let listener = tokio::net::TcpListener::bind(&addr)
                    .await
                    .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))?;
                let url = listener
                    .local_addr()
                    .map(|addr| format!("http://{}", addr))
                    .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))?;
                serve_bound(listener, url, settings, None).await
            }
            ListenTarget::Unix(path) => serve_unix(settings, path).await,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    async fn terminal(jobs: &JobManager, id: &str) -> JobView {
        for _ in 0..200 {
            if let Some(view) = jobs.get(id) {
                if matches!(view.status.as_str(), "done" | "failed" | "cancelled") {
                    return view;
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("job {id} never reached a terminal state");
    }

    #[test]
    fn listen_target_supports_tcp_and_unix() {
        assert_eq!(
            parse_listen("127.0.0.1:8765").unwrap(),
            ListenTarget::Tcp("127.0.0.1:8765".into())
        );
        let unix = parse_listen("unix:///tmp/okf.sock").unwrap();
        match unix {
            ListenTarget::Unix(path) => assert!(path.is_absolute()),
            other => panic!("unexpected {other:?}"),
        }
        assert!(parse_listen("nonsense").is_err());
        assert!(parse_listen("unix://").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn stale_unix_socket_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("okf.sock");
        std::fs::write(&path, b"stale").unwrap();
        let listener = bind_unix(&path).unwrap();
        assert!(path.exists());
        drop(listener);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_listener_serves_the_health_envelope() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("okf.sock");
        let db = dir.path().join("graph.db");
        std::fs::copy("parity/fixtures/oracle-v10.db", &db).unwrap();
        let settings = Settings {
            db_path: db.to_string_lossy().into_owned(),
            ..Default::default()
        };

        let listener = bind_unix(&path).unwrap();
        let app = http_router(Arc::new(Router::open(&settings).unwrap()), settings);
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut stream = tokio::net::UnixStream::connect(&path).await.unwrap();
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        let response = String::from_utf8(response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(response.contains("\"op\":\"health\""), "{response}");
        server.abort();
    }

    /// OKF-3/4: the async client calls typed ops on a live server, in tokio.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_async_client_speaks_the_typed_contract() {
        use crate::client::OkfClient;
        use crate::meta::contract::*;

        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("graph.db");
        std::fs::copy("parity/fixtures/oracle-v10.db", &db).unwrap();
        let settings = Settings {
            db_path: db.to_string_lossy().into_owned(),
            ..Settings::default()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = http_router(Arc::new(Router::open(&settings).unwrap()), settings);
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = OkfClient::at(&url).unwrap();

        let health = client.health().await.unwrap();
        assert_eq!(health.contract.as_deref(), Some(crate::meta::ops::CONTRACT));
        assert_eq!(health.version.as_deref(), Some(env!("CARGO_PKG_VERSION")));
        assert_eq!(health.pid, Some(std::process::id()));
        assert_eq!(health.op_catalog, crate::meta::ops::op_catalog());
        assert_eq!(health.features, crate::meta::ops::build_features());
        let pins = health.pins.expect("health reports pins");
        assert!(!pins.embed.engine_loaded, "health never loads an engine");
        assert_eq!(pins.embed.engine_pin, None);
        assert_eq!(pins.embed.matches, None);
        assert!(health.rest.is_empty(), "{:?}", health.rest);

        let alpha = client
            .call(&GetByIdParams {
                concept_id: "alpha".into(),
                ..Default::default()
            })
            .await
            .unwrap()
            .expect("alpha exists");
        assert_eq!(alpha.id, "alpha");
        let missing = client
            .call(&GetByIdParams {
                concept_id: "no-such-id".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(missing.is_none());
        let walked = client
            .call(&TraverseParams {
                start_id: "alpha".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(walked.iter().all(|c| !c.id.is_empty()));
        client
            .call(&ReadParams {
                concept_id: "alpha".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        client.call(&PinInfoParams::default()).await.unwrap();
        client.call(&ListDirectoryParams::default()).await.unwrap();

        let deleted = client
            .call(&DeleteParams {
                concept_id: "alpha".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            (deleted.concept_id.as_str(), deleted.deleted),
            ("alpha", true)
        );
        let listed = client.call(&ListDeletedParams::default()).await.unwrap();
        assert!(listed.iter().any(|e| e.concept_id == "alpha"));
        let recovered = client
            .call(&RecoverDeletedParams {
                concept_id: "alpha".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(recovered.recovered);

        let err = client
            .call(&GetImageParams {
                asset_id: "no-such-asset".into(),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(
            err.category(),
            crate::error::ErrorCategory::NotFound,
            "{err:?}"
        );

        // Jobs: a dry-run reembed runs to a terminal state, typed either way
        // (a build without `embed` fails it with FEATURE_DISABLED).
        let ticket = client
            .submit_job(&ReembedParams {
                dry_run: Some(true),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ticket.op, "reembed");
        let mut status = client.job(&ticket.job).await.unwrap();
        for _ in 0..500 {
            if status.status.is_terminal() {
                break;
            }
            // No tokio `time` here; the second worker keeps serving.
            std::thread::sleep(Duration::from_millis(20));
            status = client.job(&ticket.job).await.unwrap();
        }
        assert_eq!(status.id, ticket.job);
        match status.status {
            JobState::Done => {
                let out = status.output::<ReembedParams>().unwrap().expect("a result");
                assert_eq!(out.dry_run, Some(true));
            }
            JobState::Failed => {
                assert!(status.failure().is_some(), "{status:?}");
            }
            other => panic!("not terminal: {other:?}"),
        }
        let listed = client.jobs().await.unwrap();
        assert!(listed
            .iter()
            .any(|j| j.id == ticket.job && j.result.is_null()));
        let err = client.job(&JobId("no-such-job".into())).await.unwrap_err();
        assert_eq!(err.code, "BAD_VALUE");
        server.abort();
    }

    /// OKF-6: the record appears only once the owner is ready, whole and
    /// versioned, and goes away on a clean exit.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn discovery_is_atomic_versioned_and_removed_on_exit() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("graph.db");
        std::fs::copy("parity/fixtures/oracle-v10.db", &db).unwrap();
        let db_text = db.to_string_lossy().into_owned();
        let settings = Settings {
            db_path: db_text.clone(),
            ..Settings::default()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        // Shutdown fires when something connects here (no tokio `sync`).
        let trigger = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let trigger_addr = trigger.local_addr().unwrap();
        let shutdown = async move {
            let _ = trigger.accept().await;
        };
        let served =
            tokio::spawn(
                async move { serve_until(listener, url, &settings, None, shutdown).await },
            );

        let record_path = discovery_file(&db_text);
        for _ in 0..500 {
            if record_path.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let record: Value =
            serde_json::from_str(&std::fs::read_to_string(&record_path).unwrap()).unwrap();
        assert_eq!(record["format"], json!(DISCOVERY_FORMAT));
        assert_eq!(record["pid"], json!(std::process::id()));
        assert_eq!(record["contract"], json!(crate::meta::ops::CONTRACT));
        assert_eq!(record["version"], json!(env!("CARGO_PKG_VERSION")));
        assert_eq!(record["db_path"], json!(canonical_db_path(&db_text)));
        assert!(!record["db_path"].as_str().unwrap().starts_with(r"\\?\"));
        assert!(record["started_at"].as_u64().unwrap() > 0);
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");

        let client = crate::client::OkfClient::connect(&db_text, Duration::from_secs(5))
            .await
            .unwrap()
            .expect("the record leads to the owner");
        assert!(client.health().await.is_ok());

        tokio::net::TcpStream::connect(trigger_addr).await.unwrap();
        let returned = served.await.unwrap().unwrap();
        assert_eq!(returned, record_path);
        assert!(!record_path.exists(), "a clean exit removes the record");
    }

    #[test]
    fn a_locked_database_names_its_holder() {
        let lbug = OkfError::internal(
            "IO exception: Could not set lock on file : g.db (Error: 33)\nSee the docs",
            "lbug::Error",
        );
        assert!(is_lock_failure(&lbug));
        assert!(!is_lock_failure(&OkfError::internal("disk full", "io")));

        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("graph.db");
        let db = db.to_string_lossy().into_owned();
        let none = locked_error(&db, &lbug);
        assert_eq!(none.code, "DB_LOCKED");
        assert_eq!(none.fields["holder_pid"], Value::Null);
        assert!(none.remedy.is_some());

        std::fs::write(
            discovery_file(&db),
            json!({"format": 1, "url": "http://127.0.0.1:9", "pid": 42}).to_string(),
        )
        .unwrap();
        let err = locked_error(&db, &lbug);
        assert_eq!(err.fields["holder_pid"], json!(42));
        assert_eq!(err.fields["holder_url"], json!("http://127.0.0.1:9"));
        assert_eq!(
            err.fields["cause"],
            json!("IO exception: Could not set lock on file : g.db (Error: 33)")
        );
        assert!(err
            .remedy
            .as_deref()
            .unwrap()
            .contains("http://127.0.0.1:9"));

        let line = locked_line(&err);
        assert!(!line.contains('\n'), "one line");
        let line: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(line["kind"], "locked");
        assert_eq!(line["holder_pid"], json!(42));
        assert_eq!(line["fix"], json!(err.remedy));
    }

    #[test]
    fn records_are_replaced_whole() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph.db.serve.json");
        std::fs::write(&path, b"{\"url\": \"stale\"").unwrap();
        write_atomic(&path, b"{\"format\": 1}").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"{\"format\": 1}");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_cancels_running_jobs_and_waits() {
        let jobs = JobManager::default();
        let id = jobs.submit_with("reembed", || {
            std::thread::sleep(Duration::from_millis(200));
            Ok(json!({"dry_run": false, "cancelled": true}))
        });
        for _ in 0..100 {
            if jobs.get(&id).is_some_and(|v| v.status == "running") {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(jobs.active_count(), 1);
        stop_jobs(&jobs).await;
        assert_eq!(jobs.active_count(), 0);
        assert_eq!(jobs.get(&id).unwrap().status, "cancelled");
        assert_eq!(jobs.cancel_active(), 0, "nothing left to cancel");
    }

    #[tokio::test]
    async fn job_runs_to_completion_with_a_result() {
        let jobs = JobManager::default();
        let id = jobs.submit_with("reembed", || Ok(json!({"dry_run": true})));
        let view = terminal(&jobs, &id).await;
        assert_eq!(view.status, "done");
        assert_eq!(view.result, json!({"dry_run": true}));
        assert!(view.finished.is_some());
        assert_eq!(jobs.list().len(), 1);
        assert_eq!(jobs.list()[0].result, Value::Null);
        assert!(jobs.cancel(&id).unwrap().error.is_none());
    }

    #[tokio::test]
    async fn late_cancel_does_not_rewrite_a_finished_result() {
        let jobs = JobManager::default();
        let ran = Arc::new(AtomicUsize::new(0));
        let worker = ran.clone();
        let id = jobs.submit_with("reembed", move || {
            worker.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(250));
            Ok(json!({"too": "late"}))
        });
        for _ in 0..50 {
            if jobs.get(&id).is_some_and(|view| view.status == "running") {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let cancelling = jobs.cancel(&id).unwrap();
        assert_eq!(cancelling.status, "cancelling");
        assert!(cancelling.kwargs.is_empty());
        let view = terminal(&jobs, &id).await;
        // Python's job registry lets the op decide: only a cooperative
        // `cancelled: true` report becomes a cancelled job.
        assert_eq!(view.status, "done");
        assert_eq!(view.result, json!({"too": "late"}));
    }

    #[test]
    fn unknown_job_error_uses_the_typed_envelope() {
        let (status, body) = unknown_job("nope");
        assert_eq!(status, StatusCode::NOT_FOUND);
        let value = body.0;
        assert_eq!(value["error"]["code"], "BAD_VALUE");
        assert_eq!(value["error"]["fields"]["job"], "nope");
    }
}
