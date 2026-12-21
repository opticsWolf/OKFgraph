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

pub use crate::client::token_file;

use crate::error::{Envelope, OkfError, Result};
use crate::meta::contract::JobProgress;
use crate::meta::ops::{
    op_catalog, op_kind, OpInfo, COOPERATIVE_JOB_OPS, SESSION_CONTROL_OPS, SESSION_OPS, WRITE_OPS,
};
use crate::ops::{JobControl, Router, OP_NAMES};
use crate::settings::Settings;
use axum::body::Bytes;
use axum::extract::Request;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
#[cfg(feature = "mcp")]
use axum::routing::any;
use axum::routing::{get, post};
use axum::{Json, Router as AxumRouter};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Which ops an owner serves (0.21, M1b).
///
/// `Full` is every `okf-ops/1` op; `Session` is the 37 session ops plus the
/// control ops `ping` and `status`. A session owner still answers `/leases`,
/// `/admin/shutdown`, `/health` and the `<db>.lock` lifecycle exactly as a
/// full owner does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ServerMode {
    Full,
    Session,
}

impl ServerMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Session => "session",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "full" => Some(Self::Full),
            "session" => Some(Self::Session),
            _ => None,
        }
    }

    /// Whether `op` is accepted on `/ops/<op>` and `/jobs/<op>` in this mode.
    pub fn accepts(self, op: &str) -> bool {
        match self {
            Self::Full => OP_NAMES.contains(&op),
            Self::Session => SESSION_OPS.contains(&op) || SESSION_CONTROL_OPS.contains(&op),
        }
    }

    /// The op names `/ops` and `/health` announce.
    pub fn ops(self) -> Vec<&'static str> {
        match self {
            Self::Full => OP_NAMES.to_vec(),
            Self::Session => SESSION_OPS
                .iter()
                .chain(SESSION_CONTROL_OPS)
                .copied()
                .collect(),
        }
    }

    /// The catalog `/health` announces: the full catalog in full mode, the
    /// session subset plus the control ops in session mode.
    pub fn catalog(self) -> Vec<OpInfo> {
        match self {
            Self::Full => op_catalog(),
            Self::Session => SESSION_OPS
                .iter()
                .chain(SESSION_CONTROL_OPS)
                .map(|name| OpInfo {
                    name: (*name).to_string(),
                    kind: op_kind(name).unwrap_or(crate::meta::ops::OpKind::Read),
                    job: false,
                })
                .collect(),
        }
    }
}

struct AppState {
    router: Arc<Router>,
    settings: Settings,
    mode: ServerMode,
    jobs: JobManager,
    /// One lock per owner: Ladybug connections are not concurrent. Python's
    /// `LockedRouter` serialises every op; HTTP jobs take the same lock.
    op_lock: Arc<Mutex<()>>,
    access: Access,
    leases: LeaseManager,
    activity: Activity,
    /// Notified to stop the owner: `POST /admin/shutdown` or `--idle-exit`.
    stop: Arc<tokio::sync::Notify>,
    idle_exit: Option<Duration>,
    #[cfg(feature = "mcp")]
    mcp: crate::mcp::McpHttpService,
}

/// Who may call the owner (OKF-7).
#[derive(Clone, Default)]
struct Access {
    /// The bearer token every route but `GET /health` wants; `None` with
    /// `--no-auth`.
    token: Option<Arc<str>>,
    /// `--allow-remote`: skip the loopback `Host` check.
    allow_remote: bool,
}

/// How long a lease lives unless renewed (OKF-6).
pub const LEASE_TTL: Duration = Duration::from_secs(60);

struct LeaseEntry {
    #[allow(dead_code)] // kept for a future `GET /leases`
    client: String,
    #[allow(dead_code)]
    pid: Option<u64>,
    expires: Instant,
}

/// Client leases: an owner with `--idle-exit` stays up while one is live.
#[derive(Clone, Default)]
struct LeaseManager {
    leases: Arc<Mutex<BTreeMap<String, LeaseEntry>>>,
}

impl LeaseManager {
    fn take(&self, client: String, pid: Option<u64>) -> String {
        let id = uuid::Uuid::new_v4().simple().to_string();
        self.leases.lock().expect("lease mutex").insert(
            id.clone(),
            LeaseEntry {
                client,
                pid,
                expires: Instant::now() + LEASE_TTL,
            },
        );
        id
    }

    /// Extend a live lease; `false` for an unknown or expired one.
    fn renew(&self, id: &str) -> bool {
        let mut leases = self.leases.lock().expect("lease mutex");
        Self::prune(&mut leases);
        match leases.get_mut(id) {
            Some(lease) => {
                lease.expires = Instant::now() + LEASE_TTL;
                true
            }
            None => false,
        }
    }

    fn release(&self, id: &str) -> bool {
        self.leases
            .lock()
            .expect("lease mutex")
            .remove(id)
            .is_some()
    }

    fn live(&self) -> usize {
        let mut leases = self.leases.lock().expect("lease mutex");
        Self::prune(&mut leases);
        leases.len()
    }

    fn prune(leases: &mut BTreeMap<String, LeaseEntry>) {
        let now = Instant::now();
        leases.retain(|_, lease| lease.expires > now);
    }
}

/// Requests in flight and when the last one ended, for `--idle-exit`.
/// `GET /health` does not count, so a manager polling it does not keep an
/// idle owner alive.
#[derive(Clone)]
struct Activity {
    last: Arc<Mutex<Instant>>,
    in_flight: Arc<AtomicUsize>,
}

impl Default for Activity {
    fn default() -> Self {
        Self {
            last: Arc::new(Mutex::new(Instant::now())),
            in_flight: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Activity {
    fn begin(&self) {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        *self.last.lock().expect("activity mutex") = Instant::now();
    }

    fn end(&self) {
        self.in_flight.fetch_sub(1, Ordering::AcqRel);
        *self.last.lock().expect("activity mutex") = Instant::now();
    }

    fn idle_for(&self) -> Duration {
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return Duration::ZERO;
        }
        self.last.lock().expect("activity mutex").elapsed()
    }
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
    /// `phase`, `done` and `total` as one object (0.18, OKF-5).
    progress: JobProgress,
    /// Whether a cancel can still stop the job (0.18).
    cancellable: bool,
}

impl JobView {
    fn queued(id: &str, op: &str, kwargs: Map<String, Value>) -> Self {
        Self {
            id: id.to_string(),
            op: op.to_string(),
            status: "queued".into(),
            kwargs,
            phase: None,
            done: 0,
            total: 0,
            submitted: now_secs(),
            started: None,
            finished: None,
            result: Value::Null,
            error: None,
            elapsed: 0.0,
            progress: JobProgress::default(),
            cancellable: true,
        }
    }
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
        let view = JobView::queued(&id, op, Map::new());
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
        // One write job at a time: every job op writes.
        if let Some(err) = self.busy(op) {
            return Err(err);
        }
        let claim = if op == "reembed" {
            if router.reembed_active() {
                return Err(reembed_busy(None));
            }
            // Claim before publishing the queued record: a second submit (or
            // a sync reembed) must see the slot taken immediately. The guard
            // is moved into the worker and released on every exit path.
            Some(
                router
                    .try_claim_reembed()
                    .ok_or_else(|| reembed_busy(None))?,
            )
        } else {
            None
        };
        let id = self.new_id();
        let cancel = Arc::new(AtomicBool::new(false));
        let view = JobView::queued(&id, op, params.clone());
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
            let owner_lock = Arc::clone(&op_lock);
            let op_name = op.to_string();
            Box::new(move || {
                // Same order as a sync `/ops/{op}`: owner lock, then the
                // inter-process write lock (taken inside each branch once).
                let _owner_guard = owner_lock.lock().expect("op lock");
                let control = JobControl {
                    progress: Some(Arc::new(progress)),
                    cancelled: Some(Arc::new(cancelled)),
                };
                match (op_name.as_str(), claim) {
                    ("reembed", Some(claim)) => {
                        router.reembed_with_control_locked(&params, control, claim)
                    }
                    ("import_files", _) => router.import_files_with_control(&params, control),
                    (other, _) => router.call(other, &params),
                }
            })
        };
        let cooperative = COOPERATIVE_JOB_OPS.contains(&op);
        let queued_cancel = cancel.clone();
        tokio::task::spawn_blocking(move || {
            if let Ok(delay) = std::env::var("OKFGRAPH_JOB_TEST_DELAY_MS") {
                if let Ok(millis) = delay.parse::<u64>() {
                    std::thread::sleep(std::time::Duration::from_millis(millis));
                }
            }
            // An op without cancel hooks can only be stopped before it starts.
            if !cooperative && queued_cancel.load(Ordering::Acquire) {
                jobs.finish(&job_id, "cancelled", Value::Null, None);
                return;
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

    /// The busy refusal for a write `op` while a job is unfinished: a
    /// reembed keeps 0.17's `REEMBED_IN_PROGRESS`, any other job is
    /// `JOB_IN_PROGRESS`. Both name the job in `fields.job`.
    fn busy(&self, op: &str) -> Option<OkfError> {
        let jobs = self.jobs.lock().expect("job mutex");
        let job = jobs
            .values()
            .find(|job| !Self::is_terminal(&job.view.status))?;
        let (id, job_op) = (job.view.id.clone(), job.view.op.clone());
        drop(jobs);
        if job_op == "reembed" {
            return Some(reembed_busy(Some(&id)).op(op));
        }
        Some(
            OkfError::new(
                "JOB_IN_PROGRESS",
                format!("a {job_op} job ({id}) is writing to this graph"),
            )
            .op(op)
            .field("job", json!(id))
            .field("job_op", json!(job_op))
            .remedy(format!(
                "wait for it (GET /jobs/{id}/events), or cancel it with POST /jobs/{id}/cancel"
            )),
        )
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
        view.progress = JobProgress {
            fraction: (view.total > 0).then(|| view.done as f64 / view.total as f64),
            done: view.done as u64,
            total: view.total as u64,
            message: view.phase.clone(),
        };
        view.cancellable = !Self::is_terminal(&view.status)
            && (COOPERATIVE_JOB_OPS.contains(&view.op.as_str()) || view.status == "queued");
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
        // A running op without cancel hooks finishes anyway: it stays
        // `running` (and `cancellable: false`) rather than claim otherwise.
        let stoppable = job.view.status == "queued"
            || (job.view.status == "running"
                && COOPERATIVE_JOB_OPS.contains(&job.view.op.as_str()));
        if stoppable {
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

/// 0.17's refusal of a second reembed, naming the running job if known.
fn reembed_busy(job: Option<&str>) -> OkfError {
    let mut err = OkfError::new(
        "REEMBED_IN_PROGRESS",
        "another reembed is already running (or queued) on this graph",
    )
    .op("reembed")
    .remedy("watch GET /jobs/<id>, or cancel it with POST /jobs/<id>/cancel");
    if let Some(job) = job {
        err = err.field("job", json!(job));
    }
    err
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
            "DB_LOCKED" | "WRITE_LOCK_TIMEOUT" | "REEMBED_IN_PROGRESS" | "JOB_IN_PROGRESS" => {
                StatusCode::CONFLICT
            }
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

/// A known op this server's mode does not serve (0.21). Structured on the
/// same `okf-ops/1` envelope, naming the mode.
fn mode_refused(op: &str, mode: ServerMode) -> (StatusCode, Json<Value>) {
    let err = OkfError::new(
        "FEATURE_DISABLED",
        format!(
            "op '{op}' is not available in {} mode: this server serves the session ops only",
            mode.as_str()
        ),
    )
    .op(op)
    .field("mode", json!(mode.as_str()))
    .field("ops", json!(mode.ops()))
    .remedy("use okf serve --mode full (the default) or connect to a full owner for graph ops");
    envelope_json_status(op, Err(err), StatusCode::FORBIDDEN)
}

fn submit_result(
    state: &Arc<AppState>,
    op: &str,
    mut params: Map<String, Value>,
) -> (StatusCode, Json<Value>) {
    if state.mode == ServerMode::Session {
        return mode_refused(op, state.mode);
    }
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
            let status = if matches!(err.code.as_str(), "REEMBED_IN_PROGRESS" | "JOB_IN_PROGRESS") {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            envelope_json_status(op, Err(err), status)
        }
    }
}

fn health_data(state: &Arc<AppState>) -> Value {
    let db_path = std::path::absolute(&state.settings.db_path)
        .unwrap_or_else(|_| PathBuf::from(&state.settings.db_path));
    let mut data = json!({
        "db_path": db_path.to_string_lossy(),
        "created": state.router.db_created(),
        "pid": std::process::id(),
        "ops": state.mode.ops(),
        "lanes": state.router.lanes().unwrap_or(Value::Null),
        // OKF-3: what a client checks before it calls anything.
        "contract": crate::meta::ops::CONTRACT,
        "version": env!("CARGO_PKG_VERSION"),
        "features": crate::meta::ops::build_features(),
        "op_catalog": state.mode.catalog(),
        // OKF-8: the graph's pin next to the engine's, per lane.
        "pins": state.router.pin_report().unwrap_or(Value::Null),
        // OKF-6/7: what a daemon manager checks before it stops anything.
        "auth": state.access.token.is_some(),
        "leases": state.leases.live(),
        "jobs": state.jobs.active_count(),
        "idle_exit": state.idle_exit.map(|d| d.as_secs_f64()),
    });
    // Full mode keeps the exact 0.20 record; session mode names itself.
    if state.mode == ServerMode::Session {
        if let Some(object) = data.as_object_mut() {
            object.insert("mode".into(), json!(state.mode.as_str()));
        }
    }
    data
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(serde_json::to_value(Envelope::success("health", health_data(&state))).expect("envelope"))
}

/// `POST /ops/ping` and `POST /ops/status` in session mode: the lightweight
/// liveness and status control ops of the session subset.
fn session_control_op(state: &Arc<AppState>, op: &str) -> (StatusCode, Json<Value>) {
    let data = match op {
        "ping" => json!({"pong": true, "mode": state.mode.as_str()}),
        "status" => health_data(state),
        _ => unreachable!("only ping and status are control ops"),
    };
    envelope_json(op, Ok(data))
}

#[cfg(feature = "mcp")]
async fn mcp_http(State(state): State<Arc<AppState>>, request: Request) -> Response {
    state.mcp.handle(request).await
}

async fn list_ops(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!(state.mode.ops()))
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
    if state.mode == ServerMode::Session {
        return mode_refused(&op, state.mode);
    }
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
    let op = if state.mode == ServerMode::Session {
        let op = request.get("op").and_then(Value::as_str).unwrap_or("job");
        return mode_refused(op, state.mode);
    } else {
        match request.get("op").and_then(Value::as_str) {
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
    if state.mode == ServerMode::Session && matches!(op.as_str(), "ping" | "status") {
        return session_control_op(&state, &op);
    }
    if !state.mode.accepts(&op) {
        if state.mode == ServerMode::Session {
            return mode_refused(&op, state.mode);
        }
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
    // OKF-5: a write answers `busy` at once while a job writes, instead of
    // waiting on the owner lock for as long as the job runs.
    if WRITE_OPS.contains(&op.as_str()) {
        if let Some(err) = state.jobs.busy(&op) {
            return envelope_json(&op, Err(err));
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

/// How often the job event stream looks at the job.
const EVENT_POLL: Duration = Duration::from_millis(100);

/// `GET /jobs/{id}/events`: Server-Sent Events, `progress` on each change,
/// then one `done`, `failed` or `cancelled` with the final view (OKF-5).
async fn job_events(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    if state.jobs.get(&id).is_none() {
        return unknown_job(&id).into_response();
    }
    type Key = (String, Option<String>, usize, usize);
    let jobs = state.jobs.clone();
    let stream = futures_util::stream::unfold(
        (jobs, id, None::<Key>, false),
        |(jobs, id, last, finished)| async move {
            if finished {
                return None;
            }
            loop {
                // A job retired while watched ends the stream.
                let view = jobs.get(&id)?;
                let key: Key = (
                    view.status.clone(),
                    view.phase.clone(),
                    view.done,
                    view.total,
                );
                let terminal = JobManager::is_terminal(&view.status);
                if terminal || last.as_ref() != Some(&key) {
                    let name = if terminal {
                        view.status.clone()
                    } else {
                        "progress".to_string()
                    };
                    let event = Event::default()
                        .event(name)
                        .json_data(&view)
                        .unwrap_or_default();
                    return Some((
                        Ok::<_, std::convert::Infallible>(event),
                        (jobs, id, Some(key), terminal),
                    ));
                }
                tokio::time::sleep(EVENT_POLL).await;
            }
        },
    );
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn body_map(body: &[u8], op: &str) -> std::result::Result<Map<String, Value>, Response> {
    parse_params(body, op).map_err(IntoResponse::into_response)
}

/// `POST /leases {client, pid}` → `{lease_id, ttl}` (OKF-6).
async fn take_lease(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let params = match body_map(&body, "leases") {
        Ok(params) => params,
        Err(response) => return response,
    };
    let client = params
        .get("client")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let pid = params.get("pid").and_then(Value::as_u64);
    let id = state.leases.take(client.clone(), pid);
    envelope_json(
        "leases",
        Ok(json!({"lease_id": id, "ttl": LEASE_TTL.as_secs_f64(), "client": client})),
    )
    .into_response()
}

fn unknown_lease(id: &str) -> (StatusCode, Json<Value>) {
    let err = OkfError::new("BAD_VALUE", format!("unknown or expired lease {id:?}"))
        .op("leases")
        .field("lease", json!(id))
        .remedy("take a new lease with POST /leases");
    envelope_json_status("leases", Err(err), StatusCode::NOT_FOUND)
}

async fn renew_lease(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> (StatusCode, Json<Value>) {
    if !state.leases.renew(&id) {
        return unknown_lease(&id);
    }
    envelope_json(
        "leases",
        Ok(json!({"lease_id": id, "ttl": LEASE_TTL.as_secs_f64()})),
    )
}

/// `DELETE /leases/{id}`; releasing an unknown lease is not an error.
async fn release_lease(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> (StatusCode, Json<Value>) {
    let released = state.leases.release(&id);
    envelope_json("leases", Ok(json!({"lease_id": id, "released": released})))
}

/// `POST /admin/shutdown`: stop like Ctrl+C (cancel jobs, remove the record).
async fn admin_shutdown(State(state): State<Arc<AppState>>) -> (StatusCode, Json<Value>) {
    let jobs = state.jobs.active_count();
    state.stop.notify_one();
    envelope_json("shutdown", Ok(json!({"shutting_down": true, "jobs": jobs})))
}

/// Whether the request's `Host` names this machine's loopback interface.
fn host_is_loopback(headers: &HeaderMap) -> bool {
    let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or_default(),
        None => match host.rsplit_once(':') {
            Some((name, port)) if port.chars().all(|c| c.is_ascii_digit()) => name,
            _ => host,
        },
    };
    let name = name.trim_end_matches('.').to_ascii_lowercase();
    name == "localhost"
        || name.ends_with(".localhost")
        || name
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// `Authorization: Bearer <token>`, compared in constant time.
fn bearer_matches(headers: &HeaderMap, token: &str) -> bool {
    let Some(sent) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
    else {
        return false;
    };
    let (a, b) = (sent.trim().as_bytes(), token.as_bytes());
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// OKF-7: the loopback `Host` check (DNS rebinding) and the bearer token on
/// every route but `GET /health`; OKF-6: counts requests for `--idle-exit`.
async fn guard(State(state): State<Arc<AppState>>, request: Request, next: Next) -> Response {
    if !state.access.allow_remote && !host_is_loopback(request.headers()) {
        let host = request
            .headers()
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string();
        let err = OkfError::new(
            "HOST_REFUSED",
            "okf serve answers only requests addressed to a loopback host",
        )
        .field("host", json!(host))
        .remedy("call it as http://127.0.0.1:<port> or http://localhost:<port>; start okf serve with --allow-remote to accept other hosts");
        return envelope_json_status("http", Err(err), StatusCode::MISDIRECTED_REQUEST)
            .into_response();
    }
    if request.method() == Method::GET && request.uri().path() == "/health" {
        return next.run(request).await;
    }
    if let Some(token) = &state.access.token {
        if !bearer_matches(request.headers(), token) {
            let err = OkfError::new("AUTH_REQUIRED", "this okf serve wants its bearer token")
                .remedy("send Authorization: Bearer <token>; the token is in the file the discovery record names (token_file), readable only by the user who started okf serve");
            let mut response =
                envelope_json_status("http", Err(err), StatusCode::UNAUTHORIZED).into_response();
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            return response;
        }
    }
    state.activity.begin();
    let response = next.run(request).await;
    state.activity.end();
    response
}

/// The app with no token and the loopback `Host` check, for embedding and
/// tests. `okf serve` builds its own with a token.
pub fn http_router(router: Arc<Router>, settings: Settings) -> AxumRouter {
    http_router_with_mode(router, settings, ServerMode::Full)
}

/// [`http_router`] with an explicit [`ServerMode`].
pub fn http_router_with_mode(
    router: Arc<Router>,
    settings: Settings,
    mode: ServerMode,
) -> AxumRouter {
    build_app(router, settings, Access::default(), None, mode).0
}

/// The axum app and its state, so shutdown can cancel jobs and the idle
/// watch can see leases and activity.
fn build_app(
    router: Arc<Router>,
    settings: Settings,
    access: Access,
    idle_exit: Option<Duration>,
    mode: ServerMode,
) -> (AxumRouter, Arc<AppState>) {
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
        mode,
        jobs,
        op_lock,
        access,
        leases: LeaseManager::default(),
        activity: Activity::default(),
        stop: Arc::new(tokio::sync::Notify::new()),
        idle_exit,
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
        .route("/jobs/{id}/cancel", post(cancel_job))
        .route("/jobs/{id}/events", get(job_events))
        .route("/leases", post(take_lease))
        .route("/leases/{id}", axum::routing::delete(release_lease))
        .route("/leases/{id}/renew", post(renew_lease))
        .route("/admin/shutdown", post(admin_shutdown));
    #[cfg(feature = "mcp")]
    {
        app = app.route("/mcp", any(mcp_http));
    }
    let app = app
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            guard,
        ))
        .with_state(Arc::clone(&state));
    (app, state)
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
/// `token_file` names the bearer-token file (0.18); `auth` is `false` for
/// an owner started with `--no-auth`.
fn discovery_record(url: &str, db_path: &str, token_file: Option<&std::path::Path>) -> Value {
    json!({
        "format": DISCOVERY_FORMAT,
        "url": url,
        "pid": std::process::id(),
        "db_path": canonical_db_path(db_path),
        "started_at": now_secs(),
        "version": env!("CARGO_PKG_VERSION"),
        "contract": crate::meta::ops::CONTRACT,
        "auth": token_file.is_some(),
        "token_file": token_file.map(|p| canonical_db_path(&p.to_string_lossy())),
    })
}

/// How `okf serve` runs (0.18: OKF-6 and OKF-7; 0.21: mode).
#[derive(Debug, Clone)]
pub struct ServeOptions {
    /// `host:port` or `unix:///path`.
    pub listen: String,
    /// Require the bearer token (default). `--no-auth` turns it off.
    pub auth: bool,
    /// Accept a non-loopback listen address and any `Host` (`--allow-remote`).
    pub allow_remote: bool,
    /// `--idle-exit`: exit once no lease, job or request was live this long.
    pub idle_exit: Option<Duration>,
    /// `--mode full` (default) or `--mode session`. `canette` always uses
    /// [`ServerMode::Session`].
    pub mode: ServerMode,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8765".into(),
            auth: true,
            allow_remote: false,
            idle_exit: None,
            mode: ServerMode::Full,
        }
    }
}

/// A fresh bearer token: 244 random bits from the OS, as hex.
fn new_token() -> String {
    format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

/// Write the token so only the current user can read it: mode 0600 on
/// Unix; on Windows an ACL granting only this user (applied before the
/// token is written).
fn write_token(path: &std::path::Path, token: &str) -> std::io::Result<()> {
    use std::io::Write;
    let _ = std::fs::remove_file(path);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        file.write_all(token.as_bytes())
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, b"")?;
        #[cfg(windows)]
        if let Err(err) = restrict_to_user(path) {
            let _ = std::fs::remove_file(path);
            return Err(err);
        }
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(path)?;
        file.write_all(token.as_bytes())
    }
}

/// Replace the file's inherited ACL with one entry: full control for the
/// current user (`icacls /inheritance:r /grant:r`).
#[cfg(windows)]
fn restrict_to_user(path: &std::path::Path) -> std::io::Result<()> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let user = match (std::env::var("USERDOMAIN"), std::env::var("USERNAME")) {
        (Ok(domain), Ok(user)) if !domain.is_empty() => format!("{domain}\\{user}"),
        (_, Ok(user)) => user,
        _ => {
            return Err(std::io::Error::other(
                "USERNAME is not set; cannot restrict the token file",
            ))
        }
    };
    let status = std::process::Command::new("icacls")
        .arg(path)
        .args(["/inheritance:r", "/grant:r", &format!("{user}:F")])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(std::io::Error::other(format!(
            "icacls could not restrict the token file ({status})"
        )))
    }
}

/// `--idle-exit`: stop the owner once it had no live lease, no unfinished
/// job and no request (other than `GET /health`) for `idle`.
fn spawn_idle_watch(state: Arc<AppState>, idle: Duration) {
    tokio::spawn(async move {
        let tick = idle.clamp(Duration::from_millis(50), Duration::from_secs(1));
        loop {
            tokio::time::sleep(tick).await;
            if state.jobs.active_count() == 0
                && state.leases.live() == 0
                && state.activity.idle_for() >= idle
            {
                tracing::info!("okf serve: idle for {idle:?}, exiting");
                state.stop.notify_one();
                return;
            }
        }
    });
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
    options: &ServeOptions,
) -> Result<PathBuf>
where
    L: axum::serve::Listener + Send + 'static,
    L::Addr: std::fmt::Debug,
{
    serve_until(listener, url, settings, socket, options, shutdown_signal()).await
}

async fn serve_until<L, S>(
    listener: L,
    url: String,
    settings: &Settings,
    socket: Option<PathBuf>,
    options: &ServeOptions,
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
    let io = |err: std::io::Error| OkfError::internal(err.to_string(), "std::io::Error");
    let token = options.auth.then(new_token);
    let token_path = token_file(&settings.db_path);
    match &token {
        Some(token) => write_token(&token_path, token).map_err(|err| {
            io(err).op("serve").remedy(
                "check that the database folder is writable, or start okf serve with --no-auth",
            )
        })?,
        None => {
            let _ = std::fs::remove_file(&token_path);
            eprintln!("okf serve: auth is off (--no-auth); any local process can call every op");
        }
    }
    let access = Access {
        token: token.map(Arc::from),
        allow_remote: options.allow_remote,
    };
    let auth = access.token.is_some();
    let (app, state) = build_app(
        router,
        settings.clone(),
        access,
        options.idle_exit,
        options.mode,
    );
    let discovery = discovery_file(&settings.db_path);
    let record = discovery_record(&url, &settings.db_path, auth.then_some(&*token_path));
    write_atomic(
        &discovery,
        serde_json::to_string_pretty(&record)
            .expect("record")
            .as_bytes(),
    )
    .map_err(io)?;
    tracing::info!("okf serve: {url} owns {}", settings.db_path);
    if let Some(idle) = options.idle_exit {
        spawn_idle_watch(Arc::clone(&state), idle);
    }
    // A signal, `POST /admin/shutdown` or the idle watch. Jobs are asked to
    // stop first, so a client watching job events is not left hanging on
    // the graceful wait.
    let stop = Arc::clone(&state.stop);
    let jobs = state.jobs.clone();
    let shutdown = async move {
        tokio::select! {
            _ = shutdown => {}
            _ = stop.notified() => {}
        }
        jobs.cancel_active();
    };
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await;
    stop_jobs(&state.jobs).await;
    let _ = std::fs::remove_file(&discovery);
    if auth {
        let _ = std::fs::remove_file(&token_path);
    }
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
async fn serve_unix(settings: &Settings, path: PathBuf, options: &ServeOptions) -> Result<PathBuf> {
    let listener = bind_unix(&path)?;
    let url = format!("unix://{}", path.to_string_lossy());
    serve_bound(listener, url, settings, Some(path), options).await
}

#[cfg(not(unix))]
async fn serve_unix(
    _settings: &Settings,
    path: PathBuf,
    _options: &ServeOptions,
) -> Result<PathBuf> {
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
    serve_with(
        settings,
        &ServeOptions {
            listen: listen.to_string(),
            ..ServeOptions::default()
        },
    )
}

/// [`serve`] with every option: token, remote access, idle exit.
pub fn serve_with(settings: &Settings, options: &ServeOptions) -> Result<PathBuf> {
    let target = parse_listen(&options.listen)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| OkfError::internal(err.to_string(), "tokio"))?;
    runtime.block_on(async move {
        match target {
            ListenTarget::Tcp(addr) => {
                let io = |err: std::io::Error| OkfError::internal(err.to_string(), "std::io::Error");
                let listener = tokio::net::TcpListener::bind(&addr).await.map_err(io)?;
                let local = listener.local_addr().map_err(io)?;
                if !local.ip().is_loopback() && !options.allow_remote {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!("refusing to listen on {local}: not a loopback address"),
                    )
                    .op("serve")
                    .field("listen", json!(options.listen))
                    .remedy("listen on 127.0.0.1 (the default), or pass --allow-remote to serve other machines"));
                }
                let url = format!("http://{local}");
                serve_bound(listener, url, settings, None, options).await
            }
            ListenTarget::Unix(path) => serve_unix(settings, path, options).await,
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

    /// 0.19: every new provenance/annotation/embedding op is reachable over
    /// the generic HTTP `/ops/<op>` route with its §5.3 parameter shape.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn new_provenance_and_annotation_ops_round_trip_over_http() {
        use crate::client::OkfClient;
        use crate::meta::contract::*;

        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("graph.db");
        std::fs::copy("parity/fixtures/oracle-v10.db", &db).unwrap();
        let settings = Settings {
            db_path: db.to_string_lossy().into_owned(),
            embedding_dim: 32,
            ..Settings::default()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = http_router(Arc::new(Router::open(&settings).unwrap()), settings);
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = OkfClient::at(&url).unwrap();

        let event = serde_json::json!({
            "event_id": "http-evt-1",
            "session_id": "s1",
            "based_on": "git:abc123",
            "op_kind": "replace_body",
            "status": "Applied",
            "rationale": "why",
            "file_path": "src/lib.rs",
            "pre_hash": "11".repeat(32),
            "post_hash": "22".repeat(32),
            "diff_patch": ""
        });
        let edit = client
            .call(&ProvenanceRecordEditParams {
                repo: "repo-http".into(),
                events: vec![event],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(edit["event_ids"], serde_json::json!(["http-evt-1"]));
        let verify = client
            .call(&ProvenanceVerifyChainParams {
                repo: "repo-http".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(verify["ok"], true);
        let created = client
            .call(&AnnotationsCreateParams {
                repo: "repo-http".into(),
                kind: "annotation".into(),
                about: "src/lib.rs::f".into(),
                body: "- [ ] http
"
                .into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(created["id"], "annotation:src/lib.rs::f:1");
        let on = client
            .call(&AnnotationsOnParams {
                repo: "repo-http".into(),
                about: "src/lib.rs::f".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            on[0]["body"],
            "- [ ] http
"
        );
        let enrich = client
            .call(&AnnotationsEnrichParams {
                repo: "repo-http".into(),
                canonical_ids: vec!["src/lib.rs::f".into()],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(enrich["by_id"]["src/lib.rs::f"]["annotations"][0]["n"], 1);
        let pins = client
            .call(&CodeEntitiesEmbeddingPinsParams {
                repo: "repo-http".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(pins["dimension"], 3);
        server.abort();
    }

    /// 0.20: the session ops (schema v12) over HTTP with the typed client,
    /// on a database migrated from v10 at open.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn session_ops_round_trip_over_http() {
        use crate::client::OkfClient;
        use crate::meta::contract::*;

        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("session.db");
        std::fs::copy("parity/fixtures/oracle-v10.db", &db).unwrap();
        let settings = Settings {
            db_path: db.to_string_lossy().into_owned(),
            embedding_dim: 32,
            ..Settings::default()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = http_router(Arc::new(Router::open(&settings).unwrap()), settings);
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = OkfClient::at(&url).unwrap();

        let appended = client
            .call(&TranscriptAppendParams {
                conv_id: "c1".into(),
                message: Some(serde_json::json!({"role": "user", "content": "over http"})),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(appended["ids"], serde_json::json!(["msg:c1:1"]));
        let stale = client
            .call(&TranscriptAppendParams {
                conv_id: "c1".into(),
                message: Some(serde_json::json!({"role": "user", "content": "late"})),
                expected_seq: Some(0),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(stale.code, "REVISION_CONFLICT");
        let context = client
            .call(&TranscriptContextParams {
                conv_id: "c1".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(context["entries"][0]["message"]["content"], "over http");
        let started = client
            .call(&PlanStartParams {
                goal: "g".into(),
                actor: "lead".into(),
                tasks: Some(vec![serde_json::json!("t")]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(started["status"], "applied");
        let claimed = client
            .call(&TaskClaimParams {
                task_id: "t1".into(),
                actor: "w".into(),
                run_id: Some("r1".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(claimed["plan"]["tasks"][0]["claimed_by"], "w");
        client
            .call(&HistoryRunStartParams {
                run_id: "r1".into(),
                owner: Some("proc".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        let reaped = client
            .call(&HistoryReapParams {
                owner: "proc".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(reaped["interrupted"], serde_json::json!(["r1"]));
        assert_eq!(reaped["released"][0]["task_id"], "t1");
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
        let served = tokio::spawn(async move {
            serve_until(
                listener,
                url,
                &settings,
                None,
                &ServeOptions::default(),
                shutdown,
            )
            .await
        });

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
        assert_eq!(record["auth"], json!(true));
        let token_path = token_file(&db_text);
        assert_eq!(
            record["token_file"],
            json!(canonical_db_path(&token_path.to_string_lossy()))
        );
        assert_eq!(std::fs::read_to_string(&token_path).unwrap().len(), 64);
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
        assert!(!token_path.exists(), "and the token");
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

    fn headers(pairs: &[(header::HeaderName, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(name.clone(), HeaderValue::from_str(value).unwrap());
        }
        map
    }

    #[test]
    fn only_loopback_hosts_and_the_exact_token_pass() {
        for host in [
            "127.0.0.1:8765",
            "localhost",
            "LOCALHOST:1",
            "app.localhost:3000",
            "[::1]:8765",
            "127.1.2.3",
        ] {
            assert!(
                host_is_loopback(&headers(&[(header::HOST, host)])),
                "{host}"
            );
        }
        for host in [
            "evil.example",
            "evil.example:8765",
            "localhost.evil.example",
            "10.0.0.1:8765",
            "[2001:db8::1]:80",
        ] {
            assert!(
                !host_is_loopback(&headers(&[(header::HOST, host)])),
                "{host}"
            );
        }
        assert!(!host_is_loopback(&HeaderMap::new()), "no Host");

        let auth = |value| headers(&[(header::AUTHORIZATION, value)]);
        assert!(bearer_matches(&auth("Bearer s3cret"), "s3cret"));
        assert!(!bearer_matches(&auth("Bearer s3cre"), "s3cret"));
        assert!(!bearer_matches(&auth("Bearer s3cretX"), "s3cret"));
        assert!(!bearer_matches(&auth("Basic s3cret"), "s3cret"));
        assert!(!bearer_matches(&HeaderMap::new(), "s3cret"));
    }

    #[test]
    fn tokens_are_long_and_fresh() {
        let (a, b) = (new_token(), new_token());
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    /// Embeds as fast as the test wants: `pause` per batch call.
    #[derive(Debug)]
    struct SlowStub {
        pause: Duration,
    }

    impl crate::embed::Embedder for SlowStub {
        fn encode(&self, _text: &str, _task: crate::embed::Task) -> Result<Vec<f32>> {
            Ok(vec![1.0, 2.0, 3.0])
        }
        fn encode_many(
            &self,
            texts: &[String],
            _task: crate::embed::Task,
        ) -> Result<Vec<Vec<f32>>> {
            std::thread::sleep(self.pause);
            Ok(texts.iter().map(|_| vec![1.0, 2.0, 3.0]).collect())
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
        }
        fn dim(&self) -> usize {
            3
        }
        fn model_id(&self) -> &str {
            "stub"
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &'static str {
            "fp32"
        }
        fn max_len(&self) -> usize {
            512
        }
    }

    /// A fresh 3-wide graph with `count` notes in its bundle, embedding
    /// with [`SlowStub`].
    fn stub_graph(
        dir: &std::path::Path,
        count: usize,
        pause: Duration,
    ) -> (Arc<Router>, Settings, Vec<String>) {
        let bundle = dir.join("bundle");
        std::fs::create_dir_all(&bundle).unwrap();
        let paths = (0..count)
            .map(|i| {
                let path = bundle.join(format!("note-{i:03}.md"));
                std::fs::write(&path, format!("# Note {i}\n\nBody of note {i}.\n")).unwrap();
                path.to_string_lossy().into_owned()
            })
            .collect();
        let settings = Settings {
            db_path: dir.join("graph.db").to_string_lossy().into_owned(),
            bundle_root: Some(bundle.to_string_lossy().into_owned()),
            embedding_dim: 3,
            model_id: "stub".into(),
            ..Settings::default()
        };
        let router = Router::open(&settings).unwrap();
        router.preload_embedder(Arc::new(SlowStub { pause }));
        (Arc::new(router), settings, paths)
    }

    /// OKF-5: a cancelled import stops at a batch boundary, reports what it
    /// imported, leaves a consistent graph, and a rerun finishes it.
    #[test]
    fn a_cancelled_import_stops_between_batches_and_resumes() {
        let dir = tempfile::tempdir().unwrap();
        let (router, _, paths) = stub_graph(dir.path(), 64, Duration::ZERO);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let watch = Arc::clone(&seen);
        let control = JobControl {
            progress: Some(Arc::new(move |phase: &str, done, total| {
                log.lock().unwrap().push((phase.to_string(), done, total));
            })),
            cancelled: Some(Arc::new(move || {
                watch
                    .lock()
                    .unwrap()
                    .last()
                    .is_some_and(|(_, done, _)| *done >= 32)
            })),
        };
        let mut params = Map::new();
        params.insert("paths".into(), json!(paths));
        let report = router.import_files_with_control(&params, control).unwrap();
        assert_eq!(report["cancelled"], json!(true), "{report}");
        assert_eq!(report["resumable"], json!(true));
        assert_eq!(report["imported"], json!({"files": 32, "total": 64}));
        assert_eq!(report["concept_ids"].as_array().unwrap().len(), 32);
        let steps: Vec<usize> = seen.lock().unwrap().iter().map(|s| s.1).collect();
        assert_eq!(steps, vec![0, 16, 32]);

        let doctor = router.call("doctor", &Map::new()).unwrap();
        assert_eq!(doctor["report"]["concepts"], json!(32), "{doctor}");

        let rerun = router
            .import_files_with_control(&params, JobControl::default())
            .unwrap();
        assert!(rerun.get("cancelled").is_none(), "{rerun}");
        let doctor = router.call("doctor", &Map::new()).unwrap();
        assert_eq!(doctor["report"]["concepts"], json!(64), "{doctor}");
    }

    async fn spawn_app(
        router: Arc<Router>,
        settings: Settings,
        access: Access,
    ) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (app, _) = build_app(router, settings, access, None, ServerMode::Full);
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (url, server)
    }

    /// OKF-5 over HTTP: an import job streams progress, writes are busy
    /// meanwhile, and the stream ends with `done`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_import_job_streams_progress_and_blocks_writes() {
        use crate::client::OkfClient;
        use crate::meta::contract::{ImportFilesParams, JobState, UpdateParams};

        let dir = tempfile::tempdir().unwrap();
        let (router, settings, paths) = stub_graph(dir.path(), 64, Duration::from_millis(60));
        let access = Access {
            token: Some("t0ken".into()),
            allow_remote: false,
        };
        let (url, server) = spawn_app(router, settings, access).await;
        let client = OkfClient::at(&url)
            .unwrap()
            .with_token(Some("t0ken".into()));

        let ticket = client
            .submit_job(&ImportFilesParams {
                paths,
                ..Default::default()
            })
            .await
            .unwrap();
        let err = client
            .call(&UpdateParams {
                concept_id: "note-000".into(),
                title: Some("x".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code, "JOB_IN_PROGRESS", "{err:?}");
        assert_eq!(err.fields["job"], json!(ticket.job.0));
        let second = client
            .submit_job(&ImportFilesParams::default())
            .await
            .unwrap_err();
        assert_eq!(second.code, "JOB_IN_PROGRESS");

        let mut events = client.job_events(&ticket.job).await.unwrap();
        let mut seen = Vec::new();
        while let Some(event) = events.next().await {
            seen.push(event.unwrap());
        }
        let last = seen.last().expect("a final event");
        assert_eq!(last.event, "done", "{:?}", last.job);
        assert_eq!(last.job.status, JobState::Done);
        let progress = last.job.progress.as_ref().unwrap();
        assert_eq!((progress.done, progress.total), (64, 64));
        assert_eq!(progress.fraction, Some(1.0));
        assert_eq!(last.job.cancellable, Some(false));
        let steps = seen.iter().filter(|e| e.event == "progress").count();
        assert!(steps >= 2, "{steps} progress events");
        assert!(seen[..seen.len() - 1].iter().all(|e| !e.is_final()));
        server.abort();
    }

    /// OKF-7: `/health` is open; everything else wants the token and a
    /// loopback `Host`. OKF-6: leases over HTTP.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_guard_wants_a_token_and_a_loopback_host() {
        use crate::client::OkfClient;

        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("graph.db");
        std::fs::copy("parity/fixtures/oracle-v10.db", &db).unwrap();
        let settings = Settings {
            db_path: db.to_string_lossy().into_owned(),
            ..Settings::default()
        };
        let router = Arc::new(Router::open(&settings).unwrap());
        let access = Access {
            token: Some("t0ken".into()),
            allow_remote: false,
        };
        let (url, server) = spawn_app(router, settings, access).await;
        let http = reqwest::Client::new();

        let open = http.get(format!("{url}/health")).send().await.unwrap();
        assert_eq!(open.status(), 200);
        let body: Value = open.json().await.unwrap();
        assert_eq!(body["data"]["auth"], json!(true));
        assert_eq!(body["data"]["leases"], json!(0));

        let anonymous = http.get(format!("{url}/jobs")).send().await.unwrap();
        assert_eq!(anonymous.status(), 401);
        assert_eq!(anonymous.headers()[header::WWW_AUTHENTICATE], "Bearer");
        let body: Value = anonymous.json().await.unwrap();
        assert_eq!(body["error"]["code"], "AUTH_REQUIRED");

        let wrong = http
            .get(format!("{url}/jobs"))
            .bearer_auth("nope")
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), 401);

        let rebound = http
            .get(format!("{url}/health"))
            .header(header::HOST, "evil.example")
            .send()
            .await
            .unwrap();
        assert_eq!(rebound.status(), 421, "DNS rebinding is refused");
        let body: Value = rebound.json().await.unwrap();
        assert_eq!(body["error"]["code"], "HOST_REFUSED");

        let client = OkfClient::at(&url)
            .unwrap()
            .with_token(Some("t0ken".into()));
        assert!(client.jobs().await.unwrap().is_empty());
        let lease = client.take_lease("test").await.unwrap();
        assert_eq!(lease.ttl, LEASE_TTL.as_secs_f64());
        assert_eq!(client.health().await.unwrap().leases, Some(1));
        client.renew_lease(&lease).await.unwrap();
        client.release_lease(&lease).await.unwrap();
        assert_eq!(client.health().await.unwrap().leases, Some(0));
        let gone = client.renew_lease(&lease).await.unwrap_err();
        assert_eq!(gone.code, "BAD_VALUE");
        assert_eq!(gone.fields["lease"], json!(lease.lease_id));
        server.abort();
    }

    /// Run `serve_until` on a copy of the fixture with `options`, never
    /// shutting down on its own.
    async fn spawn_owner(
        dir: &std::path::Path,
        options: ServeOptions,
    ) -> (String, tokio::task::JoinHandle<Result<PathBuf>>) {
        let db = dir.join("graph.db");
        std::fs::copy("parity/fixtures/oracle-v10.db", &db).unwrap();
        let db_text = db.to_string_lossy().into_owned();
        let settings = Settings {
            db_path: db_text.clone(),
            ..Settings::default()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let served = tokio::spawn(async move {
            serve_until(
                listener,
                url,
                &settings,
                None,
                &options,
                std::future::pending::<()>(),
            )
            .await
        });
        let record = discovery_file(&db_text);
        for _ in 0..500 {
            if record.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(record.exists(), "the owner wrote its record");
        (db_text, served)
    }

    /// OKF-6: a live lease keeps an `--idle-exit` owner up; once released,
    /// it exits on its own and removes its record.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn idle_exit_waits_for_leases() {
        let dir = tempfile::tempdir().unwrap();
        let options = ServeOptions {
            idle_exit: Some(Duration::from_millis(300)),
            ..ServeOptions::default()
        };
        let (db, served) = spawn_owner(dir.path(), options).await;
        let client = crate::client::OkfClient::connect(&db, Duration::from_secs(5))
            .await
            .unwrap()
            .expect("owner");
        let lease = client.take_lease("test").await.unwrap();
        assert_eq!(client.health().await.unwrap().idle_exit, Some(0.3));
        tokio::time::sleep(Duration::from_millis(900)).await;
        assert!(!served.is_finished(), "a lease keeps the owner up");
        client.release_lease(&lease).await.unwrap();
        let returned = tokio::time::timeout(Duration::from_secs(10), served)
            .await
            .expect("idle exit")
            .unwrap()
            .unwrap();
        assert!(!returned.exists(), "the record is removed");
        assert!(!token_file(&db).exists(), "and the token");
    }

    /// OKF-6: `POST /admin/shutdown` stops the owner like Ctrl+C.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_shutdown_stops_the_owner() {
        let dir = tempfile::tempdir().unwrap();
        let (db, served) = spawn_owner(dir.path(), ServeOptions::default()).await;
        let client = crate::client::OkfClient::connect(&db, Duration::from_secs(5))
            .await
            .unwrap()
            .expect("owner");
        let anonymous = crate::client::OkfClient::at(&crate::client::record_url(&db).unwrap())
            .unwrap()
            .with_token(None);
        let refused = anonymous.shutdown().await.unwrap_err();
        assert_eq!(refused.code, "AUTH_REQUIRED");
        let answer = client.shutdown().await.unwrap();
        assert_eq!(answer["shutting_down"], json!(true));
        let returned = tokio::time::timeout(Duration::from_secs(10), served)
            .await
            .expect("shutdown")
            .unwrap()
            .unwrap();
        assert!(!returned.exists());
    }
}
