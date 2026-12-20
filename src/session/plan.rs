//! The plan: one goal and its tasks per `plan_id` (`"default"` when absent).
//!
//! Every mutation bumps the plan revision and writes a `TaskRevision`
//! entry `{revision, at, actor, op, args, rationale, deviation}`. Plan and
//! task rows are versioned like the transcript head (the current row has
//! `valid_to = i64::MAX`; older versions keep theirs), so `plan_get` reads
//! any past state with `as_of`.
//!
//! Outcomes are data, as in Silk's `Commit`: `{"status": "applied", plan,
//! revision}`, `{"status": "conflict", conflict: {current_revision,
//! reason, target}}` (a stale `expected_revision`, a task claimed by
//! someone else, a closed task, an existing plan) or `{"status":
//! "no_plan"}`. Bad params are errors.

use super::{
    bad, exec, i, iso, merge_agent_on, now_us, opt_as_of, opt_bool, opt_i64, opt_str, opt_strings,
    req_str, row_i64, row_json, row_str, rows, s, str_list, to_text, Reader, OPEN_US,
};
use crate::error::{OkfError, Result};
use crate::store::Store;
use lbug::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as Json};
use std::collections::BTreeMap;

pub(crate) const DEFAULT_PLAN: &str = "default";
const UPDATE_STATUSES: [&str; 3] = ["pending", "in_progress", "blocked"];
const STATUS_DONE: &str = "done";
const STATUS_DROPPED: &str = "dropped";

const TASK_COLS: &str = "t.task_id AS task_id, t.version AS version, t.title AS title, \
    t.status AS status, t.parent AS parent, t.ord AS ord, t.note AS note, t.origin AS origin, \
    t.added_by AS added_by, t.claimed_by AS claimed_by, t.claim_run AS claim_run, \
    t.done_by AS done_by, t.created_at AS created_at, t.updated_at AS updated_at, \
    t.valid_from AS valid_from";

const PLAN_COLS: &str = "p.plan_id AS plan_id, p.revision AS revision, p.goal AS goal, \
    p.created_at AS created_at, p.updated_at AS updated_at, p.valid_from AS valid_from";

const REV_COLS: &str = "r.n AS n, r.at AS at, r.actor AS actor, r.op AS op, r.args AS args, \
    r.rationale AS rationale, r.deviation AS deviation";

#[derive(Debug, Clone, Default)]
pub(crate) struct Task {
    task_id: String,
    version: i64,
    title: String,
    status: String,
    parent: String,
    ord: i64,
    note: String,
    origin: String,
    added_by: String,
    claimed_by: String,
    claim_run: String,
    done_by: String,
    created_at: String,
    updated_at: String,
    valid_from: i64,
}

impl Task {
    fn from_row(row: &Map<String, Json>) -> Self {
        Self {
            task_id: row_str(row, "task_id"),
            version: row_i64(row, "version"),
            title: row_str(row, "title"),
            status: row_str(row, "status"),
            parent: row_str(row, "parent"),
            ord: row_i64(row, "ord"),
            note: row_str(row, "note"),
            origin: row_str(row, "origin"),
            added_by: row_str(row, "added_by"),
            claimed_by: row_str(row, "claimed_by"),
            claim_run: row_str(row, "claim_run"),
            done_by: row_str(row, "done_by"),
            created_at: row_str(row, "created_at"),
            updated_at: row_str(row, "updated_at"),
            valid_from: row_i64(row, "valid_from"),
        }
    }

    fn content(&self) -> [&str; 9] {
        [
            &self.title,
            &self.status,
            &self.parent,
            &self.note,
            &self.origin,
            &self.added_by,
            &self.claimed_by,
            &self.claim_run,
            &self.done_by,
        ]
    }

    fn closed(&self) -> bool {
        self.status == STATUS_DONE || self.status == STATUS_DROPPED
    }

    fn json(&self) -> Json {
        let opt = |v: &str| if v.is_empty() { Json::Null } else { json!(v) };
        json!({
            "id": self.task_id,
            "title": self.title,
            "status": self.status,
            "parent": opt(&self.parent),
            "order": self.ord,
            "note": opt(&self.note),
            "origin": self.origin,
            "added_by": opt(&self.added_by),
            "claimed_by": opt(&self.claimed_by),
            "claim_run": opt(&self.claim_run),
            "done_by": opt(&self.done_by),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Goal {
    text: String,
    original_text: String,
    #[serde(default)]
    acceptance: Vec<String>,
    #[serde(default)]
    revised: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PlanState {
    plan_id: String,
    revision: i64,
    goal: Goal,
    created_at: String,
    updated_at: String,
    valid_from: i64,
    tasks: Vec<Task>,
}

impl PlanState {
    fn from_rows(plan: &Map<String, Json>, tasks: &[Map<String, Json>]) -> Self {
        let mut tasks: Vec<Task> = tasks.iter().map(Task::from_row).collect();
        tasks.sort_by_key(|t| (t.ord, task_number(&t.task_id)));
        Self {
            plan_id: row_str(plan, "plan_id"),
            revision: row_i64(plan, "revision"),
            goal: serde_json::from_value(row_json(plan, "goal")).unwrap_or_default(),
            created_at: row_str(plan, "created_at"),
            updated_at: row_str(plan, "updated_at"),
            valid_from: row_i64(plan, "valid_from"),
            tasks,
        }
    }

    fn json(&self) -> Json {
        json!({
            "plan_id": self.plan_id,
            "revision": self.revision,
            "goal": self.goal,
            "tasks": self.tasks.iter().map(Task::json).collect::<Vec<_>>(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        })
    }

    fn task_mut(&mut self, id: &str, op: &str) -> Result<&mut Task> {
        self.tasks
            .iter_mut()
            .find(|t| t.task_id == id)
            .ok_or_else(|| {
                bad(op, format!("no task '{id}' in the plan")).field("task_id", json!(id))
            })
    }

    fn next_task_id(&self) -> String {
        let n = self
            .tasks
            .iter()
            .map(|t| task_number(&t.task_id))
            .max()
            .unwrap_or(0);
        format!("t{}", n + 1)
    }
}

fn task_number(id: &str) -> i64 {
    id.strip_prefix('t')
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

fn load_now(r: &dyn Reader, plan_id: &str) -> Result<Option<PlanState>> {
    let plan = r.q(
        &format!("MATCH (p:Plan {{key: $k}}) RETURN {PLAN_COLS}"),
        vec![("k", s(plan_id))],
    )?;
    let Some(plan) = plan.first() else {
        return Ok(None);
    };
    let tasks = r.q(
        &format!("MATCH (t:Task) WHERE t.plan_id = $p AND t.valid_to = $open RETURN {TASK_COLS}"),
        vec![("p", s(plan_id)), ("open", i(OPEN_US))],
    )?;
    Ok(Some(PlanState::from_rows(plan, &tasks)))
}

fn load_at(r: &dyn Reader, plan_id: &str, t: i64) -> Result<Option<PlanState>> {
    let plan = r.q(
        &format!(
            "MATCH (p:Plan) WHERE p.plan_id = $p AND p.valid_from <= $t AND p.valid_to > $t \
             RETURN {PLAN_COLS}"
        ),
        vec![("p", s(plan_id)), ("t", i(t))],
    )?;
    let Some(plan) = plan.first() else {
        return Ok(None);
    };
    let tasks = r.q(
        &format!(
            "MATCH (t:Task) WHERE t.plan_id = $p AND t.valid_from <= $t AND t.valid_to > $t \
             RETURN {TASK_COLS}"
        ),
        vec![("p", s(plan_id)), ("t", i(t))],
    )?;
    Ok(Some(PlanState::from_rows(plan, &tasks)))
}

fn write_task_on(
    conn: &Connection<'_>,
    plan_id: &str,
    t: &Task,
    key: &str,
    valid_to: i64,
) -> Result<()> {
    exec(
        conn,
        "CREATE (:Task {key: $key, plan_id: $plan, task_id: $id, version: $v, title: $title, \
                status: $status, parent: $parent, ord: $ord, note: $note, origin: $origin, \
                added_by: $added_by, claimed_by: $claimed_by, claim_run: $claim_run, \
                done_by: $done_by, created_at: $created_at, updated_at: $updated_at, \
                valid_from: $vf, valid_to: $vt})",
        vec![
            ("key", s(key)),
            ("plan", s(plan_id)),
            ("id", s(t.task_id.clone())),
            ("v", i(t.version)),
            ("title", s(t.title.clone())),
            ("status", s(t.status.clone())),
            ("parent", s(t.parent.clone())),
            ("ord", i(t.ord)),
            ("note", s(t.note.clone())),
            ("origin", s(t.origin.clone())),
            ("added_by", s(t.added_by.clone())),
            ("claimed_by", s(t.claimed_by.clone())),
            ("claim_run", s(t.claim_run.clone())),
            ("done_by", s(t.done_by.clone())),
            ("created_at", s(t.created_at.clone())),
            ("updated_at", s(t.updated_at.clone())),
            ("vf", i(t.valid_from)),
            ("vt", i(valid_to)),
        ],
    )
}

fn write_plan_on(conn: &Connection<'_>, p: &PlanState, key: &str, valid_to: i64) -> Result<()> {
    exec(
        conn,
        "CREATE (:Plan {key: $key, plan_id: $plan, revision: $rev, goal: $goal, \
                created_at: $created_at, updated_at: $updated_at, valid_from: $vf, valid_to: $vt})",
        vec![
            ("key", s(key)),
            ("plan", s(p.plan_id.clone())),
            ("rev", i(p.revision)),
            (
                "goal",
                s(serde_json::to_string(&p.goal).unwrap_or_default()),
            ),
            ("created_at", s(p.created_at.clone())),
            ("updated_at", s(p.updated_at.clone())),
            ("vf", i(p.valid_from)),
            ("vt", i(valid_to)),
        ],
    )
}

/// What a mutation decided.
pub(crate) enum Step {
    Apply {
        args: Json,
        rationale: String,
        deviation: Json,
    },
    Conflict {
        reason: &'static str,
        target: Json,
    },
}

fn conflict(current_revision: i64, reason: &str, target: Json) -> Json {
    json!({
        "status": "conflict",
        "conflict": {"current_revision": current_revision, "reason": reason, "target": target},
    })
}

/// Write `after` over `before` (`None` for a new plan): versioned copies
/// of changed rows, the bumped revision and its `TaskRevision` entry.
#[allow(clippy::too_many_arguments)]
fn commit_on(
    conn: &Connection<'_>,
    before: Option<&PlanState>,
    after: &mut PlanState,
    actor: &str,
    op: &str,
    args: &Json,
    rationale: &str,
    deviation: &Json,
) -> Result<Json> {
    let now = now_us();
    let at = iso(now);
    let plan_id = after.plan_id.clone();
    let old: BTreeMap<&str, &Task> = before
        .map(|b| b.tasks.iter().map(|t| (t.task_id.as_str(), t)).collect())
        .unwrap_or_default();
    for task in after.tasks.iter_mut() {
        let key = format!("{plan_id}|{}", task.task_id);
        match old.get(task.task_id.as_str()) {
            None => {
                task.version = 1;
                task.created_at = at.clone();
                task.updated_at = at.clone();
                task.valid_from = now;
                write_task_on(conn, &plan_id, task, &key, OPEN_US)?;
            }
            Some(prev) if prev.content() != task.content() || prev.ord != task.ord => {
                write_task_on(
                    conn,
                    &plan_id,
                    prev,
                    &format!("{key}|v{}", prev.version),
                    now,
                )?;
                exec(
                    conn,
                    "MATCH (t:Task {key: $k}) DELETE t",
                    vec![("k", s(key.clone()))],
                )?;
                task.version = prev.version + 1;
                task.updated_at = at.clone();
                task.valid_from = now;
                write_task_on(conn, &plan_id, task, &key, OPEN_US)?;
            }
            Some(_) => {}
        }
    }
    if let Some(prev) = before {
        write_plan_on(conn, prev, &format!("{plan_id}|r{}", prev.revision), now)?;
        exec(
            conn,
            "MATCH (p:Plan {key: $k}) DELETE p",
            vec![("k", s(plan_id.clone()))],
        )?;
    } else {
        after.created_at = at.clone();
    }
    after.revision += 1;
    after.updated_at = at.clone();
    after.valid_from = now;
    write_plan_on(conn, after, &plan_id, OPEN_US)?;
    let n = after.revision;
    exec(
        conn,
        "CREATE (:TaskRevision {key: $key, plan_id: $plan, n: $n, at: $at, actor: $actor, op: $op, \
                args: $args, rationale: $rationale, deviation: $deviation, recorded_us: $now})",
        vec![
            ("key", s(format!("{plan_id}|{n}"))),
            ("plan", s(plan_id.clone())),
            ("n", i(n)),
            ("at", s(at.clone())),
            ("actor", s(actor)),
            ("op", s(op)),
            ("args", s(to_text(args))),
            ("rationale", s(rationale)),
            ("deviation", s(to_text(deviation))),
            ("now", i(now)),
        ],
    )?;
    merge_agent_on(conn, actor, now)?;
    exec(
        conn,
        "MATCH (r:TaskRevision {key: $key}), (a:Agent {actor: $actor}) CREATE (r)-[:BY_AGENT]->(a)",
        vec![("key", s(format!("{plan_id}|{n}"))), ("actor", s(actor))],
    )?;
    Ok(json!({
        "status": "applied",
        "plan": after.json(),
        "revision": {
            "revision": n, "at": at, "actor": actor, "op": op, "args": args,
            "rationale": if rationale.is_empty() { Json::Null } else { json!(rationale) },
            "deviation": deviation,
        },
    }))
}

/// Load, check `expected_revision`, run `f`, commit: one plan mutation.
pub(crate) fn mutate_on(
    conn: &Connection<'_>,
    plan_id: &str,
    actor: &str,
    op: &str,
    expected: Option<i64>,
    f: impl FnOnce(&mut PlanState) -> Result<Step>,
) -> Result<Json> {
    let Some(before) = load_now(conn, plan_id)? else {
        return Ok(json!({"status": "no_plan", "plan_id": plan_id}));
    };
    if let Some(expected) = expected {
        if expected != before.revision {
            return Ok(conflict(
                before.revision,
                "stale_revision",
                json!({"plan_id": plan_id, "expected": expected}),
            ));
        }
    }
    let mut after = before.clone();
    match f(&mut after)? {
        Step::Conflict { reason, target } => Ok(conflict(before.revision, reason, target)),
        Step::Apply {
            args,
            rationale,
            deviation,
        } => commit_on(
            conn,
            Some(&before),
            &mut after,
            actor,
            op,
            &args,
            &rationale,
            &deviation,
        ),
    }
}

struct Common {
    plan_id: String,
    actor: String,
    expected: Option<i64>,
}

fn common(params: &Map<String, Json>, op: &str) -> Result<Common> {
    Ok(Common {
        plan_id: opt_str(params, "plan_id", op)?.unwrap_or_else(|| DEFAULT_PLAN.into()),
        actor: req_str(params, "actor", op)?.to_string(),
        expected: opt_i64(params, "expected_revision", op)?,
    })
}

fn run(
    store: &Store,
    params: &Map<String, Json>,
    op: &'static str,
    f: impl FnOnce(&mut PlanState) -> Result<Step>,
) -> Result<Json> {
    let c = common(params, op)?;
    super::write(store, |conn| {
        mutate_on(conn, &c.plan_id, &c.actor, op, c.expected, f)
    })
}

fn closed(task: &Task) -> Step {
    Step::Conflict {
        reason: "task_closed",
        target: json!({"task_id": task.task_id, "status": task.status}),
    }
}

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------

/// `plan_start` op: `{plan_id?, goal, acceptance?, tasks?, actor, rationale?}`.
/// `tasks` items are titles or `{title, parent?, note?}`; ids are `t1`,
/// `t2`, ... in order, and `parent` names one of them.
pub fn plan_start(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "plan_start";
    let plan_id = opt_str(params, "plan_id", OP)?.unwrap_or_else(|| DEFAULT_PLAN.into());
    super::check_id(&plan_id, "plan_id", OP)?;
    let actor = req_str(params, "actor", OP)?.to_string();
    let text = req_str(params, "goal", OP)?.to_string();
    let acceptance = opt_strings(params, "acceptance", OP)?;
    let rationale = opt_str(params, "rationale", OP)?.unwrap_or_default();
    let mut tasks = Vec::new();
    if let Some(list) = params.get("tasks").filter(|v| !v.is_null()) {
        let list = list
            .as_array()
            .ok_or_else(|| bad(OP, "tasks must be a list"))?;
        for (n, item) in list.iter().enumerate() {
            let (title, parent, note) = match item {
                Json::String(t) => (t.clone(), String::new(), String::new()),
                Json::Object(obj) => (
                    req_str(obj, "title", OP)?.to_string(),
                    opt_str(obj, "parent", OP)?.unwrap_or_default(),
                    opt_str(obj, "note", OP)?.unwrap_or_default(),
                ),
                _ => {
                    return Err(bad(
                        OP,
                        "tasks items must be titles or {title, parent?, note?}",
                    ))
                }
            };
            if title.is_empty() {
                return Err(bad(OP, "a task title must not be empty"));
            }
            tasks.push(Task {
                task_id: format!("t{}", n + 1),
                title,
                status: "pending".into(),
                parent,
                ord: n as i64 + 1,
                note,
                origin: "initial".into(),
                added_by: actor.clone(),
                ..Default::default()
            });
        }
    }
    for t in &tasks {
        if !t.parent.is_empty() && !tasks.iter().any(|o| o.task_id == t.parent) {
            return Err(bad(
                OP,
                format!("task {} names an unknown parent '{}'", t.task_id, t.parent),
            ));
        }
    }
    let args = json!({"goal": text, "acceptance": acceptance, "tasks": tasks.len()});
    super::write(store, |conn| {
        if let Some(existing) = load_now(conn, &plan_id)? {
            return Ok(conflict(
                existing.revision,
                "plan_exists",
                json!({"plan_id": plan_id}),
            ));
        }
        let mut plan = PlanState {
            plan_id: plan_id.clone(),
            revision: 0,
            goal: Goal {
                text: text.clone(),
                original_text: text.clone(),
                acceptance: acceptance.clone(),
                revised: false,
            },
            tasks: tasks.clone(),
            ..Default::default()
        };
        commit_on(
            conn,
            None,
            &mut plan,
            &actor,
            OP,
            &args,
            &rationale,
            &Json::Null,
        )
    })
}

/// `task_add` op: `{plan_id?, title, parent?, note?, actor, rationale?,
/// expected_revision?}`.
pub fn task_add(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "task_add";
    let title = req_str(params, "title", OP)?.to_string();
    let parent = opt_str(params, "parent", OP)?.unwrap_or_default();
    let note = opt_str(params, "note", OP)?.unwrap_or_default();
    let rationale = opt_str(params, "rationale", OP)?.unwrap_or_default();
    let actor = req_str(params, "actor", OP)?.to_string();
    run(store, params, OP, |plan| {
        if !parent.is_empty() && !plan.tasks.iter().any(|t| t.task_id == parent) {
            return Err(
                bad(OP, format!("no task '{parent}' in the plan")).field("parent", json!(parent))
            );
        }
        let id = plan.next_task_id();
        let ord = plan.tasks.iter().map(|t| t.ord).max().unwrap_or(0) + 1;
        plan.tasks.push(Task {
            task_id: id.clone(),
            title: title.clone(),
            status: "pending".into(),
            parent: parent.clone(),
            ord,
            note: note.clone(),
            origin: "added".into(),
            added_by: actor.clone(),
            ..Default::default()
        });
        Ok(Step::Apply {
            args: json!({"task_id": id, "title": title, "parent": parent}),
            rationale,
            deviation: Json::Null,
        })
    })
}

/// `task_update` op: `{plan_id?, task_id, status?, title?, note?, actor,
/// rationale?, expected_revision?}`. `status` is pending, in_progress or
/// blocked; `task_complete` and `task_rescope` close a task.
pub fn task_update(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "task_update";
    let id = req_str(params, "task_id", OP)?.to_string();
    let status = opt_str(params, "status", OP)?;
    let title = opt_str(params, "title", OP)?;
    let note = opt_str(params, "note", OP)?;
    let rationale = opt_str(params, "rationale", OP)?.unwrap_or_default();
    if let Some(st) = &status {
        if !UPDATE_STATUSES.contains(&st.as_str()) {
            return Err(bad(
                OP,
                format!("status must be one of {}", UPDATE_STATUSES.join(", ")),
            ));
        }
    }
    if status.is_none() && title.is_none() && note.is_none() {
        return Err(bad(OP, "pass at least one of status, title, note"));
    }
    run(store, params, OP, |plan| {
        let task = plan.task_mut(&id, OP)?;
        if task.closed() {
            return Ok(closed(task));
        }
        if let Some(v) = &status {
            task.status = v.clone();
        }
        if let Some(v) = &title {
            task.title = v.clone();
        }
        if let Some(v) = &note {
            task.note = v.clone();
        }
        Ok(Step::Apply {
            args: json!({"task_id": id, "status": status, "title": title, "note": note}),
            rationale,
            deviation: Json::Null,
        })
    })
}

/// `task_complete` op: `{plan_id?, task_id, actor, rationale, note?,
/// expected_revision?}`. Releases the task's claim.
pub fn task_complete(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "task_complete";
    let id = req_str(params, "task_id", OP)?.to_string();
    let rationale = req_str(params, "rationale", OP)?.to_string();
    let note = opt_str(params, "note", OP)?;
    let actor = req_str(params, "actor", OP)?.to_string();
    run(store, params, OP, |plan| {
        let task = plan.task_mut(&id, OP)?;
        if task.closed() {
            return Ok(closed(task));
        }
        task.status = STATUS_DONE.into();
        task.done_by = actor.clone();
        task.claimed_by.clear();
        task.claim_run.clear();
        if let Some(n) = &note {
            task.note = n.clone();
        }
        Ok(Step::Apply {
            args: json!({"task_id": id}),
            rationale,
            deviation: Json::Null,
        })
    })
}

/// `task_rescope` op: `{plan_id?, task_id, actor, rationale, drop? | title?,
/// note?, expected_revision?}`: drop the task (`drop_task`) or change its
/// title (`rescope_task`); the revision records the deviation.
pub fn task_rescope(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "task_rescope";
    let id = req_str(params, "task_id", OP)?.to_string();
    let rationale = req_str(params, "rationale", OP)?.to_string();
    let drop = opt_bool(params, "drop", OP)?.unwrap_or(false);
    let title = opt_str(params, "title", OP)?.filter(|t| !t.is_empty());
    let note = opt_str(params, "note", OP)?;
    if drop == title.is_some() {
        return Err(bad(OP, "pass exactly one of drop: true or a new title"));
    }
    run(store, params, OP, |plan| {
        let task = plan.task_mut(&id, OP)?;
        if task.closed() {
            return Ok(closed(task));
        }
        if let Some(n) = &note {
            task.note = n.clone();
        }
        let deviation = if drop {
            let from = std::mem::replace(&mut task.status, STATUS_DROPPED.into());
            task.claimed_by.clear();
            task.claim_run.clear();
            json!({"kind": "drop_task", "task_id": id, "from_status": from})
        } else {
            let to = title.clone().unwrap_or_default();
            let from = std::mem::replace(&mut task.title, to.clone());
            json!({"kind": "rescope_task", "task_id": id, "from": from, "to": to})
        };
        Ok(Step::Apply {
            args: json!({"task_id": id, "drop": drop, "title": title}),
            rationale,
            deviation,
        })
    })
}

/// `goal_revise` op: `{plan_id?, actor, rationale, text?, acceptance?,
/// expected_revision?}`: `revise_goal` (text, perhaps acceptance too) or
/// `change_acceptance`. The original text is kept.
pub fn goal_revise(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "goal_revise";
    let rationale = req_str(params, "rationale", OP)?.to_string();
    let text = opt_str(params, "text", OP)?.filter(|t| !t.is_empty());
    let acceptance = match params.get("acceptance") {
        None | Some(Json::Null) => None,
        Some(_) => Some(opt_strings(params, "acceptance", OP)?),
    };
    if text.is_none() && acceptance.is_none() {
        return Err(bad(OP, "pass text, acceptance or both"));
    }
    run(store, params, OP, |plan| {
        let from = plan.goal.clone();
        if let Some(t) = &text {
            plan.goal.text = t.clone();
        }
        if let Some(a) = &acceptance {
            plan.goal.acceptance = a.clone();
        }
        plan.goal.revised = true;
        let kind = if text.is_some() {
            "revise_goal"
        } else {
            "change_acceptance"
        };
        let deviation = json!({
            "kind": kind,
            "from": {"text": from.text, "acceptance": from.acceptance},
            "to": {"text": plan.goal.text, "acceptance": plan.goal.acceptance},
        });
        Ok(Step::Apply {
            args: json!({"text": text, "acceptance": acceptance}),
            rationale,
            deviation,
        })
    })
}

/// `task_claim` op: `{plan_id?, task_id, actor, run_id?, release?,
/// expected_revision?}`. A task claimed by another actor is a `claimed`
/// conflict; `release: true` gives up the actor's own claim.
pub fn task_claim(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "task_claim";
    let id = req_str(params, "task_id", OP)?.to_string();
    let actor = req_str(params, "actor", OP)?.to_string();
    let run_id = opt_str(params, "run_id", OP)?.unwrap_or_default();
    let release = opt_bool(params, "release", OP)?.unwrap_or(false);
    run(store, params, OP, |plan| {
        let task = plan.task_mut(&id, OP)?;
        if task.closed() {
            return Ok(closed(task));
        }
        if !task.claimed_by.is_empty() && task.claimed_by != actor {
            return Ok(Step::Conflict {
                reason: "claimed",
                target: json!({"task_id": id, "claimed_by": task.claimed_by, "claim_run": task.claim_run}),
            });
        }
        if release {
            task.claimed_by.clear();
            task.claim_run.clear();
        } else {
            task.claimed_by = actor.clone();
            task.claim_run = run_id.clone();
        }
        Ok(Step::Apply {
            args: json!({"task_id": id, "run_id": run_id, "release": release}),
            rationale: String::new(),
            deviation: Json::Null,
        })
    })
}

/// `plan_get` op: `{plan_id?, as_of?}` -> `{plan}` (`null` without a plan).
pub fn plan_get(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "plan_get";
    let plan_id = opt_str(params, "plan_id", OP)?.unwrap_or_else(|| DEFAULT_PLAN.into());
    let plan = match opt_as_of(params, OP)? {
        Some(t) => load_at(store, &plan_id, t)?,
        None => load_now(store, &plan_id)?,
    };
    Ok(json!({"plan": plan.map(|p| p.json())}))
}

/// `plan_revisions` op: `{plan_id?, limit? = 50}`, newest first.
pub fn plan_revisions(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "plan_revisions";
    let plan_id = opt_str(params, "plan_id", OP)?.unwrap_or_else(|| DEFAULT_PLAN.into());
    let limit = opt_i64(params, "limit", OP)?.unwrap_or(50).max(0);
    let found = store.query(
        &format!("MATCH (r:TaskRevision) WHERE r.plan_id = $p RETURN {REV_COLS} ORDER BY r.n DESC LIMIT {limit}"),
        vec![("p", s(plan_id))],
    )?;
    Ok(Json::Array(found.iter().map(revision_json).collect()))
}

fn revision_json(row: &Map<String, Json>) -> Json {
    let rationale = row_str(row, "rationale");
    json!({
        "revision": row_i64(row, "n"),
        "at": row_str(row, "at"),
        "actor": row_str(row, "actor"),
        "op": row_str(row, "op"),
        "args": row_json(row, "args"),
        "rationale": if rationale.is_empty() { Json::Null } else { json!(rationale) },
        "deviation": row_json(row, "deviation"),
    })
}

/// Release every claim held by one of `runs` (`history_reap`), one
/// `system` revision per plan. Returns `[{plan_id, task_id}]`.
pub(crate) fn release_claims_on(
    conn: &Connection<'_>,
    runs: &[String],
    reason: &str,
) -> Result<Vec<Json>> {
    if runs.is_empty() {
        return Ok(Vec::new());
    }
    let held = rows(
        conn,
        "MATCH (t:Task) WHERE t.valid_to = $open AND t.claim_run IN $runs \
         RETURN t.plan_id AS plan_id, t.task_id AS task_id",
        vec![("open", i(OPEN_US)), ("runs", str_list(runs))],
    )?;
    let mut by_plan: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in &held {
        by_plan
            .entry(row_str(row, "plan_id"))
            .or_default()
            .push(row_str(row, "task_id"));
    }
    let mut released = Vec::new();
    for (plan_id, ids) in by_plan {
        let outcome = mutate_on(conn, &plan_id, "system", "task_release", None, |plan| {
            for id in &ids {
                if let Some(t) = plan.tasks.iter_mut().find(|t| &t.task_id == id) {
                    t.claimed_by.clear();
                    t.claim_run.clear();
                }
            }
            Ok(Step::Apply {
                args: json!({"task_ids": ids, "runs": runs}),
                rationale: reason.to_string(),
                deviation: Json::Null,
            })
        })?;
        if outcome.get("status").and_then(Json::as_str) != Some("applied") {
            return Err(OkfError::internal(
                format!("releasing claims in plan '{plan_id}' failed: {outcome}"),
                "session",
            ));
        }
        released.extend(
            ids.iter()
                .map(|id| json!({"plan_id": plan_id, "task_id": id})),
        );
    }
    Ok(released)
}
