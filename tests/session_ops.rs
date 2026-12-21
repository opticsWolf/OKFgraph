//! Session ops (schema v12, okfgraph 0.20): transcript, blobs, plan,
//! history, export/import, through the Router like every client.
#![cfg(feature = "store")]
#![allow(clippy::result_large_err)]

use okfgraph::error::Result;
use okfgraph::ops::Router;
use okfgraph::settings::Settings;
use serde_json::{json, Map, Value as Json};
use std::sync::Arc;

fn router(dir: &tempfile::TempDir, name: &str) -> Router {
    let settings = Settings::default()
        .with(
            "db_path",
            Json::String(dir.path().join(name).to_string_lossy().into_owned()),
        )
        .expect("settings")
        .with("embedding_dim", Json::from(32))
        .expect("dim");
    Router::open(&settings).expect("router")
}

fn call(r: &Router, op: &str, params: Json) -> Result<Json> {
    let map: Map<String, Json> = params.as_object().cloned().unwrap_or_default();
    r.call(op, &map)
}

fn ok(r: &Router, op: &str, params: Json) -> Json {
    call(r, op, params).unwrap_or_else(|e| panic!("{op}: {e:?}"))
}

fn ids(entries: &Json) -> Vec<String> {
    entries
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["id"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn append_path_and_head_versions() {
    let dir = tempfile::tempdir().unwrap();
    let r = router(&dir, "t.db");
    let a = ok(
        &r,
        "transcript_append",
        json!({"conv_id": "c1", "message": {"role": "user", "content": "hello"}}),
    );
    assert_eq!(a["ids"], json!(["msg:c1:1"]));
    assert_eq!(a["head"]["seq"], 1);
    let b = ok(
        &r,
        "transcript_append",
        json!({"conv_id": "c1", "messages": [
            {"role": "assistant", "content": "hi"},
            {"message": {"role": "user", "content": "more"}, "run_id": "r1", "files": ["a.rs"]},
        ]}),
    );
    assert_eq!(b["ids"], json!(["msg:c1:2", "msg:c1:3"]));
    let path = ok(&r, "transcript_path", json!({"conv_id": "c1"}));
    assert_eq!(ids(&path["entries"]), ["msg:c1:1", "msg:c1:2", "msg:c1:3"]);
    assert_eq!(path["entries"][1]["parent"], "msg:c1:1");
    assert_eq!(path["entries"][2]["run_id"], "r1");
    assert_eq!(path["entries"][2]["files"], json!(["a.rs"]));
    assert_eq!(path["entries"][0]["message"]["content"], "hello");
    let tail = ok(&r, "transcript_path", json!({"conv_id": "c1", "limit": 1}));
    assert_eq!(ids(&tail["entries"]), ["msg:c1:3"]);
    assert_eq!(tail["total"], 3);

    // as_of the first head: one entry.
    let first_at = a["head"]["valid_from"].as_str().unwrap().to_string();
    let then = ok(
        &r,
        "transcript_path",
        json!({"conv_id": "c1", "as_of": first_at}),
    );
    assert_eq!(ids(&then["entries"]), ["msg:c1:1"]);
    let head = ok(&r, "transcript_head", json!({"conv_id": "c1", "as_of": 0}));
    assert_eq!(head["seq"], 0);
    assert!(head["leaf"].is_null());

    // stale expected_seq
    let err = call(
        &r,
        "transcript_append",
        json!({"conv_id": "c1", "expected_seq": 1,
        "message": {"role": "user", "content": "x"}}),
    )
    .unwrap_err();
    assert_eq!(err.code, "REVISION_CONFLICT");
    assert_eq!(err.fields["current"], 3);
    let err = call(&r, "transcript_head", json!({"conv_id": "nope"})).unwrap_err();
    assert_eq!(err.code, "UNKNOWN_CONVERSATION");
    let list = ok(&r, "transcript_list", json!({}));
    assert_eq!(list[0]["conv_id"], "c1");
    assert_eq!(list[0]["head"]["seq"], 3);
}

#[test]
fn blobs_offload_inline_and_range() {
    let dir = tempfile::tempdir().unwrap();
    let r = router(&dir, "b.db");
    let big = "x".repeat(5000);
    ok(
        &r,
        "transcript_append",
        json!({"conv_id": "c", "messages": [
            {"role": "user", "content": big},
            {"role": "tool", "content": "short tool output", "tool_call_id": "t1"},
            {"role": "assistant", "content": [{"type": "text", "text": "parts"}]},
        ]}),
    );
    let lean = ok(&r, "transcript_path", json!({"conv_id": "c"}));
    let e0 = &lean["entries"][0];
    assert_eq!(e0["message"]["content"], "");
    assert_eq!(e0["content_size"], 5000);
    assert_eq!(e0["preview"].as_str().unwrap().len(), 512);
    assert!(
        lean["entries"][1]["content_blob"].is_string(),
        "tool content goes to a blob"
    );
    assert!(lean["entries"][2]["content_blob"].is_null());
    let full = ok(
        &r,
        "transcript_path",
        json!({"conv_id": "c", "inline_blobs": true}),
    );
    assert_eq!(full["entries"][0]["message"]["content"], big);
    assert_eq!(
        full["entries"][1]["message"]["content"],
        "short tool output"
    );
    assert_eq!(full["entries"][1]["message"]["tool_call_id"], "t1");

    let hash = e0["content_blob"].as_str().unwrap();
    let part = ok(
        &r,
        "blob_get",
        json!({"hash": hash, "offset": 4990, "len": 100}),
    );
    assert_eq!(part["eof"], true);
    assert_eq!(part["size"], 5000);
    use base64::Engine;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(part["data"].as_str().unwrap())
        .unwrap();
    assert_eq!(bytes, b"xxxxxxxxxx");

    // 1 MiB round trip through blob_put / blob_get in chunks
    let data: Vec<u8> = (0..(1 << 20)).map(|n: u32| (n % 251) as u8).collect();
    let put = ok(
        &r,
        "blob_put",
        json!({"data": base64::engine::general_purpose::STANDARD.encode(&data), "mime": "application/octet-stream"}),
    );
    assert_eq!(put["created"], true);
    let again = ok(
        &r,
        "blob_put",
        json!({"data": base64::engine::general_purpose::STANDARD.encode(&data)}),
    );
    assert_eq!(again["created"], false);
    let mut back = Vec::new();
    loop {
        let chunk = ok(
            &r,
            "blob_get",
            json!({"hash": put["hash"], "offset": back.len(), "len": 300_000}),
        );
        back.extend(
            base64::engine::general_purpose::STANDARD
                .decode(chunk["data"].as_str().unwrap())
                .unwrap(),
        );
        if chunk["eof"] == true {
            break;
        }
    }
    assert_eq!(back, data);
    assert_eq!(
        call(&r, "blob_get", json!({"hash": "0"})).unwrap_err().code,
        "UNKNOWN_BLOB"
    );

    // redact drops the blob
    let red = ok(&r, "transcript_redact", json!({"id": "msg:c:1"}));
    assert_eq!(red["blob_deleted"], true);
    let e = ok(&r, "transcript_entry", json!({"id": "msg:c:1"}));
    assert_eq!(e["redacted"], true);
    assert_eq!(e["message"]["content"], "");
    assert_eq!(
        call(&r, "blob_get", json!({"hash": hash}))
            .unwrap_err()
            .code,
        "UNKNOWN_BLOB"
    );
}

#[test]
fn compact_rewind_fork_and_context() {
    let dir = tempfile::tempdir().unwrap();
    let r = router(&dir, "c.db");
    for n in 1..=4 {
        ok(
            &r,
            "transcript_append",
            json!({"conv_id": "c", "message": {"role": "user", "content": format!("m{n}")}}),
        );
    }
    let err = call(
        &r,
        "transcript_compact",
        json!({"conv_id": "c", "summary": "s", "first_kept": "msg:c:9"}),
    )
    .unwrap_err();
    assert_eq!(err.code, "BAD_VALUE");
    let cmp = ok(
        &r,
        "transcript_compact",
        json!({"conv_id": "c", "summary": "first three", "first_kept": "msg:c:3", "meta": {"tokens": 10}}),
    );
    assert_eq!(cmp["id"], "cmp:c:5");
    assert_eq!(cmp["replaced"], json!(["msg:c:1", "msg:c:2"]));
    ok(
        &r,
        "transcript_append",
        json!({"conv_id": "c", "message": {"role": "user", "content": "m6"}}),
    );
    let ctx = ok(&r, "transcript_context", json!({"conv_id": "c"}));
    assert_eq!(ctx["compaction"]["summary"], "first three");
    assert_eq!(ctx["compaction"]["meta"]["tokens"], 10);
    assert_eq!(ids(&ctx["entries"]), ["msg:c:3", "msg:c:4", "msg:c:6"]);
    // msg:c:3 is in the window; msg:c:1 no longer is.
    assert!(call(
        &r,
        "transcript_compact",
        json!({"conv_id": "c", "summary": "s", "first_kept": "msg:c:1"})
    )
    .is_err());

    // rewind with a branch summary keeps the counter
    let rw = ok(
        &r,
        "transcript_rewind",
        json!({"conv_id": "c", "to": "msg:c:2", "summary": "tried X"}),
    );
    assert_eq!(rw["id"], "bsum:c:7");
    assert_eq!(rw["head"]["seq"], 7);
    let e = ok(&r, "transcript_entry", json!({"id": "bsum:c:7"}));
    assert_eq!(e["from_leaf"], "msg:c:6");
    assert_eq!(e["parent"], "msg:c:2");
    let next = ok(
        &r,
        "transcript_append",
        json!({"conv_id": "c", "message": {"role": "user", "content": "m8"}}),
    );
    assert_eq!(next["ids"], json!(["msg:c:8"]));
    let path = ok(&r, "transcript_path", json!({"conv_id": "c"}));
    assert_eq!(
        ids(&path["entries"]),
        ["msg:c:1", "msg:c:2", "bsum:c:7", "msg:c:8"]
    );
    let plain = ok(
        &r,
        "transcript_rewind",
        json!({"conv_id": "c", "to": "msg:c:1"}),
    );
    assert_eq!(plain["head"]["seq"], 8);
    assert_eq!(plain["head"]["leaf"], "msg:c:1");

    // fork from an entry of c
    let f = ok(
        &r,
        "transcript_fork",
        json!({"conv_id": "c", "at": "msg:c:4", "new_conv_id": "f", "title": "alt"}),
    );
    assert_eq!(f["head"]["leaf"], "msg:c:4");
    assert_eq!(f["head"]["seq"], 0);
    ok(
        &r,
        "transcript_append",
        json!({"conv_id": "f", "message": {"role": "user", "content": "fork"}}),
    );
    let fp = ok(&r, "transcript_path", json!({"conv_id": "f"}));
    assert_eq!(
        ids(&fp["entries"]),
        ["msg:c:1", "msg:c:2", "msg:c:3", "msg:c:4", "msg:f:1"]
    );
    let fctx = ok(&r, "transcript_context", json!({"conv_id": "f"}));
    assert!(
        fctx["compaction"].is_null(),
        "cmp:c:5 is not on the fork's path"
    );
}

#[test]
fn plan_lifecycle_conflicts_and_as_of() {
    let dir = tempfile::tempdir().unwrap();
    let r = router(&dir, "p.db");
    assert_eq!(ok(&r, "plan_get", json!({}))["plan"], Json::Null);
    assert_eq!(
        ok(&r, "task_add", json!({"title": "x", "actor": "a"}))["status"],
        "no_plan"
    );
    let start = ok(
        &r,
        "plan_start",
        json!({"goal": "ship", "acceptance": ["tests pass"], "actor": "lead",
        "tasks": ["design", {"title": "build", "parent": "t1"}]}),
    );
    assert_eq!(start["status"], "applied");
    assert_eq!(start["plan"]["revision"], 1);
    assert_eq!(start["plan"]["tasks"][1]["parent"], "t1");
    let t_start = start["revision"]["at"].as_str().unwrap().to_string();
    assert_eq!(
        ok(&r, "plan_start", json!({"goal": "again", "actor": "lead"}))["conflict"]["reason"],
        "plan_exists"
    );

    let add = ok(
        &r,
        "task_add",
        json!({"title": "docs", "actor": "lead", "expected_revision": 1}),
    );
    assert_eq!(add["plan"]["tasks"][2]["id"], "t3");
    assert_eq!(add["plan"]["tasks"][2]["origin"], "added");
    let stale = ok(
        &r,
        "task_add",
        json!({"title": "late", "actor": "lead", "expected_revision": 1}),
    );
    assert_eq!(stale["status"], "conflict");
    assert_eq!(stale["conflict"]["reason"], "stale_revision");
    assert_eq!(stale["conflict"]["current_revision"], 2);

    let claim = ok(
        &r,
        "task_claim",
        json!({"task_id": "t1", "actor": "w1", "run_id": "run-1"}),
    );
    assert_eq!(claim["plan"]["tasks"][0]["claimed_by"], "w1");
    let taken = ok(&r, "task_claim", json!({"task_id": "t1", "actor": "w2"}));
    assert_eq!(taken["conflict"]["reason"], "claimed");
    assert_eq!(taken["conflict"]["target"]["claimed_by"], "w1");
    let upd = ok(
        &r,
        "task_update",
        json!({"task_id": "t1", "status": "in_progress", "actor": "w1"}),
    );
    assert_eq!(upd["plan"]["tasks"][0]["status"], "in_progress");
    assert_eq!(
        call(
            &r,
            "task_update",
            json!({"task_id": "t1", "status": "done", "actor": "w1"})
        )
        .unwrap_err()
        .code,
        "BAD_VALUE"
    );
    assert_eq!(
        call(&r, "task_complete", json!({"task_id": "t1", "actor": "w1"}))
            .unwrap_err()
            .code,
        "MISSING_PARAM"
    );
    let done = ok(
        &r,
        "task_complete",
        json!({"task_id": "t1", "actor": "w1", "rationale": "merged"}),
    );
    assert_eq!(done["plan"]["tasks"][0]["status"], "done");
    assert_eq!(done["plan"]["tasks"][0]["done_by"], "w1");
    assert!(done["plan"]["tasks"][0]["claimed_by"].is_null());
    assert_eq!(
        ok(
            &r,
            "task_update",
            json!({"task_id": "t1", "note": "n", "actor": "w1"})
        )["conflict"]["reason"],
        "task_closed"
    );

    let drop = ok(
        &r,
        "task_rescope",
        json!({"task_id": "t3", "drop": true, "actor": "lead", "rationale": "out of scope"}),
    );
    assert_eq!(drop["revision"]["deviation"]["kind"], "drop_task");
    let re = ok(
        &r,
        "task_rescope",
        json!({"task_id": "t2", "title": "build v2", "actor": "lead", "rationale": "narrower"}),
    );
    assert_eq!(re["revision"]["deviation"]["kind"], "rescope_task");
    assert_eq!(re["revision"]["deviation"]["from"], "build");
    let goal = ok(
        &r,
        "goal_revise",
        json!({"acceptance": ["tests pass", "docs"], "actor": "lead", "rationale": "docs too"}),
    );
    assert_eq!(goal["revision"]["deviation"]["kind"], "change_acceptance");
    assert_eq!(goal["plan"]["goal"]["revised"], true);
    assert_eq!(goal["plan"]["goal"]["original_text"], "ship");

    let revs = ok(&r, "plan_revisions", json!({"limit": 3}));
    assert_eq!(revs.as_array().unwrap().len(), 3);
    assert_eq!(revs[0]["op"], "goal_revise");
    assert_eq!(revs[0]["revision"], goal["plan"]["revision"]);

    let then = ok(&r, "plan_get", json!({"as_of": t_start}));
    assert_eq!(then["plan"]["revision"], 1);
    assert_eq!(then["plan"]["tasks"].as_array().unwrap().len(), 2);
    assert_eq!(then["plan"]["tasks"][1]["title"], "build");
    let now = ok(&r, "plan_get", json!({}));
    assert_eq!(now["plan"]["tasks"][1]["title"], "build v2");
}

#[test]
fn concurrent_claims_have_one_winner() {
    let dir = tempfile::tempdir().unwrap();
    let r = Arc::new(router(&dir, "race.db"));
    ok(
        &r,
        "plan_start",
        json!({"goal": "g", "actor": "lead", "tasks": ["only"]}),
    );
    let handles: Vec<_> = (0..8)
        .map(|n| {
            let r = Arc::clone(&r);
            std::thread::spawn(move || {
                ok(
                    &r,
                    "task_claim",
                    json!({"task_id": "t1", "actor": format!("w{n}")}),
                )
            })
        })
        .collect();
    let outcomes: Vec<Json> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let winners: Vec<&Json> = outcomes
        .iter()
        .filter(|o| o["status"] == "applied")
        .collect();
    assert_eq!(winners.len(), 1, "{outcomes:?}");
    assert!(outcomes
        .iter()
        .filter(|o| o["status"] == "conflict")
        .all(|o| o["conflict"]["reason"] == "claimed"));
    assert_eq!(ok(&r, "plan_get", json!({}))["plan"]["revision"], 2);
}

#[test]
fn history_runs_turns_recall_and_reap() {
    let dir = tempfile::tempdir().unwrap();
    let r = router(&dir, "h.db");
    // a turn before the run starts stubs the run
    ok(
        &r,
        "history_turn_append",
        json!({"run_id": "r1", "index": 0, "role": "user", "text": "refactor the parser", "files": ["p.rs"]}),
    );
    let run = ok(
        &r,
        "history_run_start",
        json!({"run_id": "r1", "agent": "coder", "goal": "parser cleanup", "owner": "proc-a"}),
    );
    assert_eq!(run["status"], "running");
    assert_eq!(run["turns"], 1);
    assert_eq!(run["agent"], "coder");
    ok(
        &r,
        "history_turn_append",
        json!({"run_id": "r1", "index": 1, "role": "assistant", "text": "done with lexer", "tools": ["edit", "grep"], "files": ["lex.rs"]}),
    );
    ok(
        &r,
        "history_turn_append",
        json!({"run_id": "r1", "index": 2, "role": "assistant", "text": "tests green", "tools": ["test"]}),
    );
    let cmp = ok(
        &r,
        "history_compact",
        json!({"run_id": "r1", "dropped": [0, 1], "kept": 1, "rationale": "long"}),
    );
    assert_eq!(cmp["index"], 0);
    assert_eq!(
        ok(&r, "history_turns", json!({"run_id": "r1"}))
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        ok(
            &r,
            "history_turns",
            json!({"run_id": "r1", "include_superseded": true})
        )
        .as_array()
        .unwrap()
        .len(),
        3
    );
    assert_eq!(
        ok(&r, "history_touched", json!({"run_id": "r1"})),
        json!(["lex.rs", "p.rs"])
    );
    assert_eq!(
        ok(&r, "history_used", json!({})),
        json!(["edit", "grep", "test"])
    );
    assert_eq!(
        ok(&r, "history_compactions", json!({"run_id": "r1"}))
            .as_array()
            .unwrap()
            .len(),
        1
    );

    let hits = ok(&r, "history_recall", json!({"query": "parser"}));
    let kinds: Vec<&str> = hits
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"turn") && kinds.contains(&"run"), "{hits}");
    let only_runs = ok(
        &r,
        "history_recall",
        json!({"query": "parser", "kinds": ["run"]}),
    );
    assert!(only_runs
        .as_array()
        .unwrap()
        .iter()
        .all(|h| h["kind"] == "run"));

    // reap: r1 runs under proc-a and holds a claim
    ok(
        &r,
        "plan_start",
        json!({"goal": "g", "actor": "lead", "tasks": ["a", "b"]}),
    );
    ok(
        &r,
        "task_claim",
        json!({"task_id": "t2", "actor": "coder", "run_id": "r1"}),
    );
    ok(
        &r,
        "history_run_start",
        json!({"run_id": "r2", "owner": "proc-b"}),
    );
    let reap = ok(&r, "history_reap", json!({"owner": "proc-a"}));
    assert_eq!(reap["interrupted"], json!(["r1"]));
    assert_eq!(
        reap["released"],
        json!([{"plan_id": "default", "task_id": "t2"}])
    );
    assert_eq!(
        ok(&r, "history_run", json!({"run_id": "r1"}))["status"],
        "interrupted"
    );
    assert_eq!(
        ok(&r, "history_run", json!({"run_id": "r2"}))["status"],
        "running"
    );
    let plan = ok(&r, "plan_get", json!({}));
    assert!(plan["plan"]["tasks"][1]["claimed_by"].is_null());
    let rev = &ok(&r, "plan_revisions", json!({"limit": 1}))[0];
    assert_eq!(rev["actor"], "system");
    assert_eq!(rev["op"], "task_release");

    let fin = ok(
        &r,
        "history_run_finish",
        json!({"run_id": "r2", "status": "done", "summary": "ok"}),
    );
    assert!(fin["finished_at"].is_string());
    assert_eq!(
        call(
            &r,
            "history_run_finish",
            json!({"run_id": "zz", "status": "done"})
        )
        .unwrap_err()
        .code,
        "UNKNOWN_RUN"
    );
    let runs = ok(&r, "history_runs", json!({"status": "done"}));
    assert_eq!(runs.as_array().unwrap().len(), 1);
}

#[test]
fn export_import_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let r = router(&dir, "src.db");
    ok(
        &r,
        "history_run_start",
        json!({"run_id": "r1", "agent": "a"}),
    );
    ok(
        &r,
        "transcript_append",
        json!({"conv_id": "c", "run_id": "r1", "messages": [
        {"role": "user", "content": "q"}, {"role": "tool", "content": "out"}]}),
    );
    ok(
        &r,
        "transcript_compact",
        json!({"conv_id": "c", "summary": "s", "first_kept": "msg:c:2"}),
    );
    ok(
        &r,
        "transcript_fork",
        json!({"conv_id": "c", "new_conv_id": "f"}),
    );
    ok(
        &r,
        "plan_start",
        json!({"goal": "g", "actor": "a", "tasks": ["x"]}),
    );
    ok(
        &r,
        "history_turn_append",
        json!({"run_id": "r1", "index": 0, "role": "user", "text": "t"}),
    );
    let doc = ok(&r, "session_export", json!({}));
    assert_eq!(doc["format"], "okfgraph.session.v1");
    let stats = ok(&r, "session_stats", json!({}));

    let dst = router(&dir, "dst.db");
    let imp = ok(&dst, "session_import", json!({"document": doc}));
    assert_eq!(imp["imported"]["Entry"], 3);
    assert_eq!(
        ok(&dst, "session_stats", json!({}))["counts"],
        stats["counts"]
    );
    assert_eq!(
        ok(&dst, "transcript_context", json!({"conv_id": "c"})),
        ok(&r, "transcript_context", json!({"conv_id": "c"}))
    );
    assert_eq!(
        ok(&dst, "transcript_path", json!({"conv_id": "f"})),
        ok(&r, "transcript_path", json!({"conv_id": "f"}))
    );
    assert_eq!(
        ok(&dst, "plan_get", json!({})),
        ok(&r, "plan_get", json!({}))
    );
    // edges came back: the blob is reachable and a new append continues the chain
    let next = ok(
        &dst,
        "transcript_append",
        json!({"conv_id": "c", "message": {"role": "user", "content": "go"}}),
    );
    assert_eq!(next["ids"], json!(["msg:c:4"]));
    // a second import is refused; a bad document is refused before writing
    assert_eq!(
        call(&dst, "session_import", json!({"document": doc}))
            .unwrap_err()
            .code,
        "BAD_VALUE"
    );
    let empty = router(&dir, "empty.db");
    let mut bad = doc.clone();
    bad["tables"]["Entry"][0]["seq"] = json!("one");
    assert_eq!(
        call(&empty, "session_import", json!({"document": bad}))
            .unwrap_err()
            .code,
        "BAD_VALUE"
    );
    assert_eq!(
        ok(&empty, "session_stats", json!({}))["counts"]["Conversation"],
        0
    );
}

/// Record `tests/contract/okf-ops-1/<op>.json` for the session ops from one
/// real run. Existing fixtures are contract and are never overwritten:
/// `cargo test --test session_ops -- --ignored record_contract_fixtures`.
#[test]
#[ignore]
fn record_contract_fixtures() {
    use base64::Engine;
    let dir = tempfile::tempdir().unwrap();
    let r = router(&dir, "fixtures.db");
    let mut calls: Vec<(String, Json, Json)> = Vec::new();
    let mut rec = |op: &str, params: Json| -> Json {
        let data = ok(&r, op, params.clone());
        calls.push((op.to_string(), params, data.clone()));
        data
    };
    rec(
        "transcript_create",
        json!({"conv_id": "conv-1", "title": "parser work", "agent": "coder"}),
    );
    rec(
        "transcript_append",
        json!({"conv_id": "conv-1", "message": {"role": "user", "content": "refactor the parser"}}),
    );
    rec(
        "transcript_append",
        json!({"conv_id": "conv-1", "run_id": "run-1", "files": ["src/parser.rs"], "expected_seq": 1, "messages": [
            {"role": "assistant", "content": "reading it", "tool_calls": [{"id": "call-1", "name": "read"}]},
            {"message": {"role": "tool", "tool_call_id": "call-1", "content": "fn parse() {}"}},
        ]}),
    );
    rec(
        "transcript_append",
        json!({"conv_id": "conv-1", "message": {"role": "assistant", "content": "done"}}),
    );
    rec("transcript_head", json!({"conv_id": "conv-1"}));
    rec("transcript_entry", json!({"id": "msg:conv-1:3"}));
    rec(
        "transcript_entry",
        json!({"id": "msg:conv-1:3", "inline_blobs": false}),
    );
    rec(
        "transcript_compact",
        json!({"conv_id": "conv-1", "summary": "user asked for a parser refactor", "first_kept": "msg:conv-1:3", "meta": {"tokens_before": 1200}}),
    );
    rec("transcript_context", json!({"conv_id": "conv-1"}));
    rec(
        "transcript_rewind",
        json!({"conv_id": "conv-1", "to": "msg:conv-1:2", "summary": "abandoned the first approach"}),
    );
    rec("transcript_path", json!({"conv_id": "conv-1", "limit": 3}));
    rec(
        "transcript_fork",
        json!({"conv_id": "conv-1", "at": "msg:conv-1:2", "new_conv_id": "conv-2", "title": "alternative"}),
    );
    rec("transcript_list", json!({"limit": 2}));
    rec("transcript_redact", json!({"id": "msg:conv-1:4"}));
    let put = rec(
        "blob_put",
        json!({"data": base64::engine::general_purpose::STANDARD.encode(b"hello blob"), "mime": "text/plain"}),
    );
    rec(
        "blob_get",
        json!({"hash": put["hash"], "offset": 0, "len": 5}),
    );
    rec("plan_get", json!({}));
    rec(
        "plan_start",
        json!({"goal": "ship the parser refactor", "acceptance": ["tests pass"], "actor": "lead",
        "tasks": ["split the lexer", {"title": "port the tests", "parent": "t1", "note": "keep the fixtures"}]}),
    );
    rec(
        "task_add",
        json!({"title": "update docs", "actor": "lead", "expected_revision": 1}),
    );
    rec(
        "task_claim",
        json!({"task_id": "t1", "actor": "coder", "run_id": "run-1"}),
    );
    rec("task_claim", json!({"task_id": "t1", "actor": "reviewer"}));
    rec(
        "task_update",
        json!({"task_id": "t1", "status": "in_progress", "actor": "coder", "note": "lexer split started"}),
    );
    rec(
        "task_complete",
        json!({"task_id": "t1", "actor": "coder", "rationale": "lexer split merged"}),
    );
    rec(
        "task_rescope",
        json!({"task_id": "t3", "drop": true, "actor": "lead", "rationale": "docs move to the next plan"}),
    );
    rec(
        "goal_revise",
        json!({"text": "ship the parser refactor and its tests", "actor": "lead", "rationale": "tests are part of it", "expected_revision": 6}),
    );
    rec("plan_revisions", json!({"limit": 2}));
    rec(
        "history_run_start",
        json!({"run_id": "run-1", "agent": "coder", "session": "conv-1", "goal": "refactor the parser", "owner": "proc-a"}),
    );
    rec(
        "history_turn_append",
        json!({"run_id": "run-1", "index": 0, "role": "user", "text": "refactor the parser"}),
    );
    rec(
        "history_turn_append",
        json!({"run_id": "run-1", "index": 1, "role": "assistant", "text": "split the lexer", "tools": ["read", "edit"], "files": ["src/parser.rs", "src/lexer.rs"]}),
    );
    rec(
        "history_compact",
        json!({"run_id": "run-1", "dropped": [0], "kept": 1, "rationale": "context limit"}),
    );
    rec("history_turns", json!({"run_id": "run-1"}));
    rec(
        "history_turns",
        json!({"run_id": "run-1", "include_superseded": true}),
    );
    rec("history_compactions", json!({"run_id": "run-1"}));
    rec("history_touched", json!({"run_id": "run-1"}));
    rec("history_used", json!({}));
    rec("history_recall", json!({"query": "lexer", "top_k": 3}));
    rec("history_run", json!({"run_id": "run-1"}));
    rec(
        "history_run_start",
        json!({"run_id": "run-2", "owner": "proc-b"}),
    );
    rec("history_reap", json!({"owner": "proc-b"}));
    rec(
        "history_run_finish",
        json!({"run_id": "run-1", "status": "done", "summary": "lexer split"}),
    );
    rec("history_runs", json!({"limit": 5}));
    rec("session_stats", json!({}));
    let mut doc = rec("session_export", json!({}));
    // The import fixture carries a small document: one conversation.
    let keep = |rows: &Json, key: &str, val: &str| {
        json!(rows
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r[key] == val)
            .cloned()
            .collect::<Vec<_>>())
    };
    let t = doc["tables"].clone();
    doc["tables"] = json!({
        "Conversation": keep(&t["Conversation"], "conv_id", "conv-2"),
        "Head": keep(&t["Head"], "key", "conv-2"),
    });
    let dst = router(&dir, "import.db");
    let data = ok(&dst, "session_import", json!({"document": doc}));
    calls.push(("session_import".into(), json!({"document": doc}), data));

    let fixture_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/contract/okf-ops-1");
    let mut by_op: std::collections::BTreeMap<String, Vec<Json>> = Default::default();
    for (op, params, data) in calls {
        let examples = by_op.entry(op).or_default();
        if examples.len() < 2 {
            examples.push(json!({"scenario": "v0.20", "params": params, "data": data}));
        }
    }
    let mut written = 0;
    for (op, examples) in by_op {
        let path = fixture_dir.join(format!("{op}.json"));
        if path.exists() {
            continue;
        }
        let body = json!({"op": op, "contract": "okf-ops/1", "examples": examples});
        std::fs::write(&path, serde_json::to_string_pretty(&body).unwrap() + "\n").unwrap();
        written += 1;
    }
    eprintln!("wrote {written} fixtures");
}

/// The M1 latency bar: `transcript_append` p95 under 5 ms over 10,000
/// appends, through the Router (write lock included). Release builds only:
/// `cargo test --release --test session_ops -- --ignored append_latency`.
#[test]
#[ignore]
fn append_latency_bench() {
    let dir = tempfile::tempdir().unwrap();
    let r = router(&dir, "bench.db");
    let mut samples = Vec::with_capacity(10_000);
    for n in 0..10_000 {
        let text = format!("turn {n}: the agent edits parser.rs and runs the tests");
        let t = std::time::Instant::now();
        ok(
            &r,
            "transcript_append",
            json!({"conv_id": "bench", "message": {"role": if n % 2 == 0 { "user" } else { "assistant" }, "content": text}}),
        );
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| samples[((samples.len() as f64 - 1.0) * p) as usize];
    eprintln!(
        "append ms: p50 {:.2} p95 {:.2} p99 {:.2} max {:.2}",
        q(0.5),
        q(0.95),
        q(0.99),
        q(1.0)
    );
    let t = std::time::Instant::now();
    let ctx = ok(
        &r,
        "transcript_context",
        json!({"conv_id": "bench", "inline_blobs": false}),
    );
    eprintln!(
        "context of {} entries: {:.1} ms",
        ctx["entries"].as_array().unwrap().len(),
        t.elapsed().as_secs_f64() * 1000.0
    );
    assert!(q(0.95) < 5.0, "p95 {:.2} ms is over the 5 ms bar", q(0.95));
}

/// 0.21 (M1b): the same session surface against the lean `canette` binary,
/// plus the session-mode refusals and lifecycle. Built only when the server
/// feature (and the `canette` bin it requires) is on.
#[cfg(feature = "server")]
mod canette_acceptance {
    use super::*;
    use okfgraph::client::blocking::OpHttpClient;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    struct Canette {
        child: Child,
        url: String,
    }

    impl Canette {
        fn client(&self) -> OpHttpClient {
            OpHttpClient::new(&self.url).expect("client")
        }
    }

    impl Drop for Canette {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    fn start(bin: &str, db: &Path, args: &[&str], extra: &[&str]) -> Canette {
        let stderr_path = db.with_extension("stderr.log");
        let stderr = std::fs::File::create(&stderr_path).expect("stderr log");
        let mut child = Command::new(bin)
            .args(args)
            .args(["--db-path", db.to_str().unwrap()])
            .args(extra)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(stderr))
            .spawn()
            .unwrap_or_else(|err| panic!("spawn {bin}: {err}"));
        let record = PathBuf::from(format!("{}.serve.json", db.to_string_lossy()));
        let began = Instant::now();
        loop {
            if let Ok(text) = std::fs::read_to_string(&record) {
                if let Ok(value) = serde_json::from_str::<Json>(&text) {
                    if value["pid"].as_u64() == Some(u64::from(child.id())) {
                        let url = value["url"].as_str().expect("url").to_string();
                        return Canette { child, url };
                    }
                }
            }
            if let Some(status) = child.try_wait().unwrap() {
                let log = std::fs::read_to_string(&stderr_path).unwrap_or_default();
                panic!("canette exited before writing its record: {status}: {log}");
            }
            assert!(began.elapsed() < Duration::from_secs(60), "no record");
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    /// Touch the Ladybug extension cache in this process first: two fresh
    /// canette processes on a cold CI cache would race INSTALL vector/fts
    /// (the in-process mutex does not span processes).
    fn warm_extensions() {
        let dir = tempfile::tempdir().unwrap();
        drop(router(&dir, "warm.db"));
    }

    fn call(client: &OpHttpClient, op: &str, params: Json) -> Result<Json> {
        client.request("POST", &format!("/ops/{op}"), Some(params))
    }

    fn okc(client: &OpHttpClient, op: &str, params: Json) -> Json {
        call(client, op, params).unwrap_or_else(|err| panic!("{op}: {err:?}"))
    }

    fn canette(db: &Path, extra: &[&str]) -> Canette {
        start(
            env!("CARGO_BIN_EXE_canette"),
            db,
            &["--port", "0", "--no-auth"],
            extra,
        )
    }

    #[test]
    fn canette_serves_session_ops_and_refuses_graph_ops() {
        warm_extensions();
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("session.db");
        let owner = canette(&db, &["--idle-exit", "60"]);
        let client = owner.client();

        let health = client.health().expect("health");
        assert_eq!(health["contract"], "okf-ops/1");
        assert_eq!(health["mode"], "session");
        let ops: Vec<&str> = health["ops"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(ops.len(), 39, "{ops:?}");
        assert!(ops.contains(&"transcript_append"));
        assert!(ops.contains(&"session_import"));
        assert!(ops.contains(&"ping") && ops.contains(&"status"));
        assert!(!ops.contains(&"search"));
        let catalog = health["op_catalog"].as_array().unwrap();
        assert_eq!(catalog.len(), 39);
        assert!(catalog.iter().all(|entry| entry["job"] == false));

        // ping and status are the session control ops.
        assert_eq!(
            okc(&client, "ping", json!({})),
            json!({"pong": true, "mode": "session"})
        );
        let status = okc(&client, "status", json!({}));
        assert_eq!(status["mode"], "session");
        assert_eq!(status["ops"].as_array().unwrap().len(), 39);

        // Transcript + blob policy is the shared server core.
        let big = "y".repeat(5000);
        let appended = okc(
            &client,
            "transcript_append",
            json!({"conv_id": "c1", "message": {"role": "user", "content": big}}),
        );
        assert_eq!(appended["ids"], json!(["msg:c1:1"]));
        assert_eq!(appended["head"]["seq"], 1);
        let path = okc(&client, "transcript_path", json!({"conv_id": "c1"}));
        let hash = path["entries"][0]["content_blob"]
            .as_str()
            .expect("offloaded blob")
            .to_string();
        let blob = okc(&client, "blob_get", json!({"hash": hash}));
        assert_eq!(blob["size"], 5000);
        let stale = call(
            &client,
            "transcript_append",
            json!({"conv_id": "c1", "expected_seq": 0,
            "message": {"role": "user", "content": "late"}}),
        )
        .unwrap_err();
        assert_eq!(stale.code, "REVISION_CONFLICT");

        // Plans and history.
        let started = okc(
            &client,
            "plan_start",
            json!({"goal": "g", "actor": "lead", "tasks": ["ship"]}),
        );
        assert_eq!(started["status"], "applied");
        let claimed = okc(
            &client,
            "task_claim",
            json!({"task_id": "t1", "actor": "w", "run_id": "r1"}),
        );
        assert_eq!(claimed["plan"]["tasks"][0]["claimed_by"], "w");
        okc(
            &client,
            "history_run_start",
            json!({"run_id": "r1", "owner": "proc"}),
        );
        okc(
            &client,
            "history_turn_append",
            json!({"run_id": "r1", "index": 0, "role": "user", "text": "find the lexer"}),
        );
        let hits = okc(&client, "history_recall", json!({"query": "lexer"}));
        assert!(hits.as_array().unwrap().iter().any(|h| h["kind"] == "turn"));
        let exported = okc(&client, "session_export", json!({}));
        assert_eq!(exported["format"], "okfgraph.session.v1");
        assert_eq!(
            okc(&client, "session_stats", json!({}))["counts"]["Entry"],
            1
        );

        // A graph op is refused with the session-mode error on okf-ops/1.
        for op in ["search", "get_by_id", "reembed", "import_files"] {
            let err = call(&client, op, json!({})).unwrap_err();
            assert_eq!(err.code, "FEATURE_DISABLED", "{op}: {err:?}");
            assert_eq!(err.fields["mode"], "session", "{op}: {err:?}");
            assert!(
                err.message.contains("session mode"),
                "{op}: {}",
                err.message
            );
            assert!(
                err.remedy.as_deref().unwrap_or("").contains("--mode full"),
                "{op}: {err:?}"
            );
        }
        let job = client
            .request("POST", "/jobs/reembed", Some(json!({})))
            .unwrap_err();
        assert_eq!(job.code, "FEATURE_DISABLED");
        assert!(job.message.contains("session mode"));
        let body_job = client
            .request("POST", "/jobs", Some(json!({"op": "search"})))
            .unwrap_err();
        assert_eq!(body_job.code, "FEATURE_DISABLED");
        let unknown = call(&client, "nope", json!({})).unwrap_err();
        assert!(unknown.message.contains("session mode"));

        // Lease endpoints work in session mode.
        let lease = client
            .request(
                "POST",
                "/leases",
                Some(json!({"client": "test", "pid": std::process::id()})),
            )
            .unwrap();
        let lease_id = lease["lease_id"].as_str().unwrap().to_string();
        let renewed = client
            .request("POST", &format!("/leases/{lease_id}/renew"), None)
            .unwrap();
        assert_eq!(renewed["lease_id"], lease_id);
        let released = client
            .request("DELETE", &format!("/leases/{lease_id}"), None)
            .unwrap();
        assert_eq!(released["released"], true);
    }

    #[test]
    fn canette_refuses_a_second_owner_and_exits_when_idle() {
        warm_extensions();
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("locked.db");
        let owner = canette(&db, &[]);
        let second = Command::new(env!("CARGO_BIN_EXE_canette"))
            .args([
                "--db-path",
                db.to_str().unwrap(),
                "--port",
                "0",
                "--no-auth",
            ])
            .output()
            .expect("second canette");
        assert_eq!(
            second.status.code(),
            Some(okfgraph::server::LOCKED_EXIT_CODE)
        );
        let stderr = String::from_utf8_lossy(&second.stderr);
        let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 1, "{stderr}");
        let line: Json = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(line["kind"], "locked");
        assert_eq!(
            line["holder_pid"].as_u64(),
            Some(u64::from(owner.child.id()))
        );
        drop(owner);

        // A fresh canette with --idle-exit exits on its own and clears its record.
        let idle_db = dir.path().join("idle.db");
        let mut idle = canette(&idle_db, &["--idle-exit", "1"]);
        let started = Instant::now();
        loop {
            if let Some(status) = idle.child.try_wait().unwrap() {
                assert!(status.success(), "{status}");
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "canette --idle-exit did not stop"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        let idle_record = PathBuf::from(format!("{}.serve.json", idle_db.to_string_lossy()));
        assert!(!idle_record.exists(), "the idle owner removes its record");
    }

    #[cfg(all(feature = "cli", feature = "mcp"))]
    #[test]
    fn okf_serve_mode_session_uses_the_same_subset() {
        warm_extensions();
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("okf-session.db");
        let owner = start(
            env!("CARGO_BIN_EXE_okf"),
            &db,
            &["serve", "--port", "0", "--no-auth", "--mode", "session"],
            &[],
        );
        let client = owner.client();
        let health = client.health().expect("health");
        assert_eq!(health["mode"], "session");
        assert_eq!(health["ops"].as_array().unwrap().len(), 39);
        okc(
            &client,
            "transcript_append",
            json!({"conv_id": "c", "message": {"role": "user", "content": "hi"}}),
        );
        assert_eq!(okc(&client, "ping", json!({}))["pong"], true);
        let err = call(&client, "search", json!({"query": "x"})).unwrap_err();
        assert_eq!(err.code, "FEATURE_DISABLED");
        assert_eq!(err.fields["mode"], "session");
        assert!(err.message.contains("session mode"));
    }
}
