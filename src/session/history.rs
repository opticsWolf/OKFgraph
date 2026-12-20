//! Run history: runs, their turns and compactions, and recall over both.
//!
//! A run row is updated in place (status, turn count, summary); turns are
//! `<run_id>:<index>` and re-recording an index replaces its text. A
//! compaction marks turn indexes as dropped; `history_turns` leaves them
//! out unless `include_superseded`. `owner` is the process (lease holder)
//! that started the run: `history_reap` marks that owner's running runs
//! `interrupted` and releases the task claims they held.

use super::plan::release_claims_on;
use super::{
    bad, check_id, exec, i, iso, merge_agent_on, now_us, nullable, opt_bool, opt_i64, opt_str,
    opt_strings, req_str, row_i64, row_json, row_str, rows, s, str_list, Reader,
};
use crate::error::{OkfError, Result};
use crate::store::Store;
use lbug::Connection;
use serde_json::{json, Map, Value as Json};
use std::collections::{BTreeSet, HashSet};

const RUN_COLS: &str = "r.run_id AS run_id, r.agent AS agent, r.session AS session, \
    r.goal AS goal, r.started_at AS started_at, r.updated_at AS updated_at, \
    r.finished_at AS finished_at, r.status AS status, r.summary AS summary, \
    r.owner AS owner, r.turns AS turns, r.started_us AS started_us";

const TURN_COLS: &str = "t.id AS id, t.run_id AS run_id, t.idx AS idx, t.role AS role, \
    t.text AS text, t.at AS at, t.tools AS tools, t.files AS files";

const CMP_COLS: &str = "c.id AS id, c.run_id AS run_id, c.n AS n, c.dropped AS dropped, \
    c.kept AS kept, c.rationale AS rationale, c.at AS at";

const STATUS_RUNNING: &str = "running";
const STATUS_INTERRUPTED: &str = "interrupted";

fn unknown_run(op: &str, run: &str) -> OkfError {
    OkfError::new("UNKNOWN_RUN", format!("no run '{run}'"))
        .op(op)
        .field("run_id", json!(run))
}

fn run_json(row: &Map<String, Json>) -> Json {
    json!({
        "run_id": row_str(row, "run_id"),
        "agent": nullable(row_str(row, "agent")),
        "session": nullable(row_str(row, "session")),
        "goal": row_str(row, "goal"),
        "status": row_str(row, "status"),
        "summary": nullable(row_str(row, "summary")),
        "owner": nullable(row_str(row, "owner")),
        "turns": row_i64(row, "turns"),
        "started_at": row_str(row, "started_at"),
        "updated_at": row_str(row, "updated_at"),
        "finished_at": nullable(row_str(row, "finished_at")),
    })
}

fn list_or_empty(v: Json) -> Json {
    if v.is_null() {
        json!([])
    } else {
        v
    }
}

fn turn_json(row: &Map<String, Json>) -> Json {
    json!({
        "id": row_str(row, "id"),
        "run_id": row_str(row, "run_id"),
        "index": row_i64(row, "idx"),
        "role": row_str(row, "role"),
        "text": row_str(row, "text"),
        "at": row_str(row, "at"),
        "tools": list_or_empty(row_json(row, "tools")),
        "files": list_or_empty(row_json(row, "files")),
    })
}

fn compaction_json(row: &Map<String, Json>) -> Json {
    json!({
        "id": row_str(row, "id"),
        "run_id": row_str(row, "run_id"),
        "index": row_i64(row, "n"),
        "dropped": list_or_empty(row_json(row, "dropped")),
        "kept": row_i64(row, "kept"),
        "rationale": row_str(row, "rationale"),
        "at": row_str(row, "at"),
    })
}

fn run_row(r: &dyn Reader, run: &str) -> Result<Option<Map<String, Json>>> {
    Ok(r.q(
        &format!("MATCH (r:Run {{run_id: $r}}) RETURN {RUN_COLS}"),
        vec![("r", s(run))],
    )?
    .into_iter()
    .next())
}

fn create_run_on(
    conn: &Connection<'_>,
    run: &str,
    agent: &str,
    session: &str,
    goal: &str,
    owner: &str,
) -> Result<()> {
    let now = now_us();
    exec(
        conn,
        "CREATE (:Run {run_id: $r, agent: $agent, session: $session, goal: $goal, \
                started_at: $at, updated_at: $at, finished_at: '', status: 'running', \
                summary: '', owner: $owner, turns: 0, started_us: $now})",
        vec![
            ("r", s(run)),
            ("agent", s(agent)),
            ("session", s(session)),
            ("goal", s(goal)),
            ("at", s(iso(now))),
            ("owner", s(owner)),
            ("now", i(now)),
        ],
    )?;
    link_agent_on(conn, run, agent, now)
}

fn link_agent_on(conn: &Connection<'_>, run: &str, agent: &str, now: i64) -> Result<()> {
    if agent.is_empty() {
        return Ok(());
    }
    merge_agent_on(conn, agent, now)?;
    exec(
        conn,
        "MATCH (r:Run {run_id: $r}), (a:Agent {actor: $a}) CREATE (r)-[:BY_AGENT]->(a)",
        vec![("r", s(run)), ("a", s(agent))],
    )
}

/// The turn indexes every compaction of `run` dropped.
fn dropped_of(r: &dyn Reader, run: &str) -> Result<HashSet<i64>> {
    let mut out = HashSet::new();
    for row in r.q(
        "MATCH (c:Compaction) WHERE c.run_id = $r RETURN c.dropped AS dropped",
        vec![("r", s(run))],
    )? {
        if let Some(list) = row_json(&row, "dropped").as_array() {
            out.extend(list.iter().filter_map(Json::as_i64));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------

/// `history_run_start` op: `{run_id, agent?, session?, goal?, owner?}`. A
/// run `history_turn_append` already stubbed gets these fields.
pub fn history_run_start(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_run_start";
    let run = req_str(params, "run_id", OP)?.to_string();
    check_id(&run, "run_id", OP)?;
    let agent = opt_str(params, "agent", OP)?.unwrap_or_default();
    let session = opt_str(params, "session", OP)?.unwrap_or_default();
    let goal = opt_str(params, "goal", OP)?.unwrap_or_default();
    let owner = opt_str(params, "owner", OP)?.unwrap_or_default();
    let row = super::write(store, |conn| {
        match run_row(conn, &run)? {
            None => create_run_on(conn, &run, &agent, &session, &goal, &owner)?,
            Some(prev) => {
                let now = now_us();
                let keep = |new: &str, col: &str| {
                    if new.is_empty() {
                        row_str(&prev, col)
                    } else {
                        new.to_string()
                    }
                };
                exec(
                    conn,
                    "MATCH (r:Run {run_id: $r}) SET r.agent = $agent, r.session = $session, \
                     r.goal = $goal, r.owner = $owner, r.status = 'running', r.finished_at = '', \
                     r.updated_at = $at",
                    vec![
                        ("r", s(run.clone())),
                        ("agent", s(keep(&agent, "agent"))),
                        ("session", s(keep(&session, "session"))),
                        ("goal", s(keep(&goal, "goal"))),
                        ("owner", s(keep(&owner, "owner"))),
                        ("at", s(iso(now))),
                    ],
                )?;
                if row_str(&prev, "agent").is_empty() {
                    link_agent_on(conn, &run, &agent, now)?;
                }
            }
        }
        run_row(conn, &run)?.ok_or_else(|| unknown_run(OP, &run))
    })?;
    Ok(run_json(&row))
}

/// `history_turn_append` op: `{run_id, index, role, text, tools?, files?}`.
/// Stubs the run when it has not been started.
pub fn history_turn_append(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_turn_append";
    let run = req_str(params, "run_id", OP)?.to_string();
    check_id(&run, "run_id", OP)?;
    let index = opt_i64(params, "index", OP)?.ok_or_else(|| super::missing(OP, "index"))?;
    if index < 0 {
        return Err(bad(OP, "index must be >= 0"));
    }
    let role = req_str(params, "role", OP)?.to_string();
    let text = opt_str(params, "text", OP)?.unwrap_or_default();
    let tools = opt_strings(params, "tools", OP)?;
    let files = opt_strings(params, "files", OP)?;
    let id = format!("{run}:{index}");
    super::write(store, |conn| {
        let prev = match run_row(conn, &run)? {
            Some(row) => row,
            None => {
                create_run_on(conn, &run, "", "", "", "")?;
                run_row(conn, &run)?.ok_or_else(|| unknown_run(OP, &run))?
            }
        };
        let now = now_us();
        let exists = !rows(
            conn,
            "MATCH (t:Turn {id: $id}) RETURN t.id AS id",
            vec![("id", s(id.clone()))],
        )?
        .is_empty();
        let values = vec![
            ("id", s(id.clone())),
            ("r", s(run.clone())),
            ("idx", i(index)),
            ("role", s(role.clone())),
            ("text", s(text.clone())),
            ("at", s(iso(now))),
            ("tools", s(Json::from(tools.clone()).to_string())),
            ("files", s(Json::from(files.clone()).to_string())),
        ];
        if exists {
            exec(
                conn,
                "MATCH (t:Turn {id: $id}) SET t.run_id = $r, t.idx = $idx, t.role = $role, \
                 t.text = $text, t.at = $at, t.tools = $tools, t.files = $files",
                values,
            )?;
        } else {
            exec(
                conn,
                "MATCH (r:Run {run_id: $r}) CREATE (t:Turn {id: $id, run_id: $r, idx: $idx, \
                 role: $role, text: $text, at: $at, tools: $tools, files: $files})-[:IN_RUN]->(r)",
                values,
            )?;
        }
        let turns = row_i64(&prev, "turns").max(index + 1);
        exec(
            conn,
            "MATCH (r:Run {run_id: $r}) SET r.turns = $n, r.updated_at = $at",
            vec![("r", s(run.clone())), ("n", i(turns)), ("at", s(iso(now)))],
        )?;
        Ok(())
    })?;
    Ok(json!({"id": id, "run_id": run, "index": index}))
}

/// `history_run_finish` op: `{run_id, status, summary?}`.
pub fn history_run_finish(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_run_finish";
    let run = req_str(params, "run_id", OP)?.to_string();
    let status = req_str(params, "status", OP)?.to_string();
    if status == STATUS_RUNNING {
        return Err(bad(OP, "a finished run's status cannot be 'running'"));
    }
    let summary = opt_str(params, "summary", OP)?.unwrap_or_default();
    let row = super::write(store, |conn| {
        if run_row(conn, &run)?.is_none() {
            return Err(unknown_run(OP, &run));
        }
        let at = iso(now_us());
        exec(
            conn,
            "MATCH (r:Run {run_id: $r}) SET r.status = $st, r.summary = $sum, \
             r.finished_at = $at, r.updated_at = $at",
            vec![
                ("r", s(run.clone())),
                ("st", s(status.clone())),
                ("sum", s(summary.clone())),
                ("at", s(at)),
            ],
        )?;
        run_row(conn, &run)?.ok_or_else(|| unknown_run(OP, &run))
    })?;
    Ok(run_json(&row))
}

/// `history_compact` op: `{run_id, dropped: [index], kept, rationale}`.
pub fn history_compact(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_compact";
    let run = req_str(params, "run_id", OP)?.to_string();
    let dropped: Vec<i64> = match params.get("dropped") {
        Some(Json::Array(list)) => list
            .iter()
            .map(|v| {
                v.as_i64()
                    .ok_or_else(|| bad(OP, "dropped must be a list of turn indexes"))
            })
            .collect::<Result<_>>()?,
        None | Some(Json::Null) => return Err(super::missing(OP, "dropped")),
        Some(_) => return Err(bad(OP, "dropped must be a list of turn indexes")),
    };
    let kept = opt_i64(params, "kept", OP)?.unwrap_or(0);
    let rationale = req_str(params, "rationale", OP)?.to_string();
    let row = super::write(store, |conn| {
        if run_row(conn, &run)?.is_none() {
            return Err(unknown_run(OP, &run));
        }
        let n = rows(
            conn,
            "MATCH (c:Compaction) WHERE c.run_id = $r RETURN count(*) AS n",
            vec![("r", s(run.clone()))],
        )?
        .first()
        .map(|r| row_i64(r, "n"))
        .unwrap_or(0);
        let id = format!("{run}:c{n}");
        exec(
            conn,
            "MATCH (r:Run {run_id: $r}) CREATE (c:Compaction {id: $id, run_id: $r, n: $n, \
             dropped: $dropped, kept: $kept, rationale: $why, at: $at})-[:COMPACTS]->(r)",
            vec![
                ("r", s(run.clone())),
                ("id", s(id.clone())),
                ("n", i(n)),
                ("dropped", s(Json::from(dropped.clone()).to_string())),
                ("kept", i(kept)),
                ("why", s(rationale.clone())),
                ("at", s(iso(now_us()))),
            ],
        )?;
        rows(
            conn,
            &format!("MATCH (c:Compaction {{id: $id}}) RETURN {CMP_COLS}"),
            vec![("id", s(id))],
        )
    })?;
    Ok(row.first().map(compaction_json).unwrap_or(Json::Null))
}

/// `history_run` op: `{run_id}`.
pub fn history_run(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_run";
    let run = req_str(params, "run_id", OP)?;
    let row = run_row(store, run)?.ok_or_else(|| unknown_run(OP, run))?;
    Ok(run_json(&row))
}

/// `history_runs` op: `{agent?, session?, status?, owner?, limit? = 50}`,
/// newest first.
pub fn history_runs(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_runs";
    let mut clauses = Vec::new();
    let mut values = Vec::new();
    for (name, key) in [
        ("agent", "agent"),
        ("session", "session"),
        ("status", "status"),
        ("owner", "owner"),
    ] {
        if let Some(v) = opt_str(params, name, OP)? {
            clauses.push(format!("r.{name} = ${key}"));
            values.push((key, s(v)));
        }
    }
    let limit = opt_i64(params, "limit", OP)?.unwrap_or(50).max(0);
    let filter = if clauses.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", clauses.join(" AND "))
    };
    let found = store.query(
        &format!(
            "MATCH (r:Run) {filter} RETURN {RUN_COLS} ORDER BY r.started_us DESC LIMIT {limit}"
        ),
        values,
    )?;
    Ok(Json::Array(found.iter().map(run_json).collect()))
}

/// `history_turns` op: `{run_id, include_superseded? = false}`, by index.
pub fn history_turns(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_turns";
    let run = req_str(params, "run_id", OP)?;
    let all = opt_bool(params, "include_superseded", OP)?.unwrap_or(false);
    let dropped = if all {
        HashSet::new()
    } else {
        dropped_of(store, run)?
    };
    let found = store.query(
        &format!("MATCH (t:Turn) WHERE t.run_id = $r RETURN {TURN_COLS} ORDER BY t.idx"),
        vec![("r", s(run))],
    )?;
    Ok(Json::Array(
        found
            .iter()
            .filter(|row| !dropped.contains(&row_i64(row, "idx")))
            .map(turn_json)
            .collect(),
    ))
}

/// `history_compactions` op: `{run_id}`, oldest first.
pub fn history_compactions(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_compactions";
    let run = req_str(params, "run_id", OP)?;
    let found = store.query(
        &format!("MATCH (c:Compaction) WHERE c.run_id = $r RETURN {CMP_COLS} ORDER BY c.n"),
        vec![("r", s(run))],
    )?;
    Ok(Json::Array(found.iter().map(compaction_json).collect()))
}

/// The sorted union of a JSON list column over turns (of `run`, or all).
fn turn_union(store: &Store, params: &Map<String, Json>, op: &str, col: &str) -> Result<Json> {
    let run = opt_str(params, "run_id", op)?;
    let (filter, values) = match &run {
        Some(r) => ("WHERE t.run_id = $r", vec![("r", s(r.clone()))]),
        None => ("", vec![]),
    };
    let mut out = BTreeSet::new();
    for row in store.query(
        &format!("MATCH (t:Turn) {filter} RETURN t.{col} AS v"),
        values,
    )? {
        if let Some(list) = row_json(&row, "v").as_array() {
            out.extend(list.iter().filter_map(Json::as_str).map(str::to_string));
        }
    }
    Ok(json!(out.into_iter().collect::<Vec<_>>()))
}

/// `history_touched` op: `{run_id?}`: the files turns touched, sorted.
pub fn history_touched(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    turn_union(store, params, "history_touched", "files")
}

/// `history_used` op: `{run_id?}`: the tools turns used, sorted.
pub fn history_used(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    turn_union(store, params, "history_used", "tools")
}

/// `history_recall` op: `{query, top_k? = 10, kinds? = ["turn", "run"]}`:
/// full-text hits over turn text and run goals, best first.
pub fn history_recall(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_recall";
    let query = req_str(params, "query", OP)?;
    let top_k = opt_i64(params, "top_k", OP)?.unwrap_or(10).clamp(1, 200);
    let kinds = opt_strings(params, "kinds", OP)?;
    let want = |k: &str| kinds.is_empty() || kinds.iter().any(|x| x == k);
    if kinds.iter().any(|k| k != "turn" && k != "run") {
        return Err(bad(OP, "kinds items must be 'turn' or 'run'"));
    }
    let mut hits: Vec<(f64, Json)> = Vec::new();
    if want("turn") {
        let found = store.fts_hits_by("Turn", "turn_fts", query, top_k, "id")?;
        let ids: Vec<String> = found.iter().map(|(id, _)| id.clone()).collect();
        if !ids.is_empty() {
            let rows = store.query(
                &format!("MATCH (t:Turn) WHERE t.id IN $ids RETURN {TURN_COLS}"),
                vec![("ids", str_list(&ids))],
            )?;
            for (id, score) in &found {
                if let Some(row) = rows.iter().find(|r| row_str(r, "id") == *id) {
                    hits.push((
                        *score,
                        json!({
                            "id": id, "kind": "turn", "run_id": row_str(row, "run_id"),
                            "index": row_i64(row, "idx"), "role": row_str(row, "role"),
                            "at": row_str(row, "at"), "title": Json::Null,
                            "text": row_str(row, "text"), "score": score, "via": "fts",
                        }),
                    ));
                }
            }
        }
    }
    if want("run") {
        let found = store.fts_hits_by("Run", "run_fts", query, top_k, "run_id")?;
        for (id, score) in &found {
            if let Some(row) = run_row(store, id)? {
                let summary = row_str(&row, "summary");
                hits.push((
                    *score,
                    json!({
                        "id": id, "kind": "run", "run_id": id, "index": Json::Null,
                        "role": Json::Null, "at": row_str(&row, "started_at"),
                        "title": row_str(&row, "goal"),
                        "text": if summary.is_empty() { row_str(&row, "goal") } else { summary },
                        "score": score, "via": "fts",
                    }),
                ));
            }
        }
    }
    hits.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    hits.truncate(top_k as usize);
    Ok(Json::Array(hits.into_iter().map(|(_, h)| h).collect()))
}

/// `history_reap` op: `{owner}`: the owner died. Its running runs become
/// `interrupted`; the claims they held are released (actor `system`).
pub fn history_reap(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "history_reap";
    let owner = req_str(params, "owner", OP)?.to_string();
    let (runs, released) = super::write(store, |conn| {
        let runs: Vec<String> = rows(
            conn,
            "MATCH (r:Run) WHERE r.owner = $o AND r.status = $running RETURN r.run_id AS run_id",
            vec![("o", s(owner.clone())), ("running", s(STATUS_RUNNING))],
        )?
        .iter()
        .map(|row| row_str(row, "run_id"))
        .collect();
        let at = iso(now_us());
        for run in &runs {
            exec(
                conn,
                "MATCH (r:Run {run_id: $r}) SET r.status = $st, r.finished_at = $at, r.updated_at = $at",
                vec![("r", s(run.clone())), ("st", s(STATUS_INTERRUPTED)), ("at", s(at.clone()))],
            )?;
        }
        let released = release_claims_on(
            conn,
            &runs,
            &format!("owner '{owner}' exited; its runs were interrupted"),
        )?;
        Ok((runs, released))
    })?;
    Ok(json!({"owner": owner, "interrupted": runs, "released": released}))
}
