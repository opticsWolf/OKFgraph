#![cfg(feature = "store")]
#![allow(clippy::result_large_err)]

use okfgraph::annotations::annotations_comments_on;
use okfgraph::annotations::annotations_create;
use okfgraph::annotations::annotations_enrich;
use okfgraph::annotations::annotations_export;
use okfgraph::annotations::annotations_import;
use okfgraph::annotations::annotations_on;
use okfgraph::annotations::annotations_open_items;
use okfgraph::annotations::annotations_retire;
use okfgraph::annotations::annotations_revise;
use okfgraph::annotations::annotations_versions;
use okfgraph::error::Result;
use okfgraph::provenance::hex_lower;
use okfgraph::provenance::record_edit;
use okfgraph::settings::Settings;
use okfgraph::store::Store;
use serde_json::{Map, Value as Json};

fn params(value: Json) -> Map<String, Json> {
    value.as_object().expect("object params").clone()
}

fn test_store(name: &str) -> (tempfile::TempDir, Store, Settings) {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join(name);
    let settings = Settings::default()
        .with("db_path", Json::String(path.to_string_lossy().into_owned()))
        .expect("settings")
        .with("embedding_dim", Json::from(32))
        .expect("dim");
    let store = Store::open_or_create(&settings).expect("store");
    (dir, store, settings)
}

#[test]
fn create_read_round_trip_and_ids() -> Result<()> {
    let (_dir, store, _settings) = test_store("ann1.db");
    let c = annotations_create(
        &store,
        &params(serde_json::json!({
            "repo": "r1",
            "kind": "annotation",
            "about": "a.py::g",
            "body": "- [ ] do\n- [x] did\n"
        })),
    )?;
    assert_eq!(c["id"], "annotation:a.py::g:1");
    assert_eq!(c["kind"], "annotation");
    assert_eq!(c["about"], "a.py::g");
    assert_eq!(c["n"], 1);
    assert_eq!(c["open"], 1);
    assert_eq!(c["repaired"], false);

    let on = annotations_on(
        &store,
        &params(serde_json::json!({"repo": "r1", "about": "a.py::g"})),
    )?;
    assert_eq!(on.as_array().unwrap().len(), 1);
    assert_eq!(on[0]["id"], "annotation:a.py::g:1");
    assert_eq!(on[0]["body"], "- [ ] do\n- [x] did\n");
    assert_eq!(on[0]["current"], true);
    assert_eq!(on[0]["retired"], false);

    let comments = annotations_comments_on(
        &store,
        &params(serde_json::json!({"repo": "r1", "about": "a.py::g"})),
    )?;
    assert!(comments.as_array().unwrap().is_empty());

    let versions = annotations_versions(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": "annotation:a.py::g:1"})),
    )?;
    assert_eq!(versions.as_array().unwrap().len(), 1);
    assert_eq!(versions[0]["version"], 1);
    assert_eq!(versions[0]["current"], true);
    Ok(())
}

#[test]
fn sequences_never_reuse_retired_ids_and_prefix_safety() -> Result<()> {
    let (_dir, store, _settings) = test_store("ann2.db");
    let a = annotations_create(
        &store,
        &params(
            serde_json::json!({"repo": "r1", "kind": "annotation", "about": "a.py::g", "body": "- one\n"}),
        ),
    )?;
    let other = annotations_create(
        &store,
        &params(
            serde_json::json!({"repo": "r1", "kind": "annotation", "about": "a.py::g::extra", "body": "- other\n"}),
        ),
    )?;
    assert_eq!(other["n"], 1);
    assert_eq!(a["n"], 1);
    let retired = annotations_retire(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": "annotation:a.py::g:1"})),
    )?;
    assert_eq!(retired["retired"], true);
    assert_eq!(retired["existed"], true);
    let again = annotations_retire(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": "annotation:a.py::g:1"})),
    )?;
    assert_eq!(again["retired"], false);
    assert_eq!(again["existed"], true);
    let absent = annotations_retire(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": "annotation:missing:1"})),
    )?;
    assert_eq!(absent["retired"], false);
    assert_eq!(absent["existed"], false);

    let b = annotations_create(
        &store,
        &params(
            serde_json::json!({"repo": "r1", "kind": "annotation", "about": "a.py::g", "body": "- two\n"}),
        ),
    )?;
    assert_eq!(b["n"], 2);
    assert_eq!(b["id"], "annotation:a.py::g:2");
    Ok(())
}

#[test]
fn toggle_is_a_version_with_history_and_identical_revise_is_noop() -> Result<()> {
    let (_dir, store, _settings) = test_store("ann3.db");
    let c = annotations_create(
        &store,
        &params(
            serde_json::json!({"repo": "r1", "kind": "annotation", "about": "a.py::g", "body": "- [ ] task\n"}),
        ),
    )?;
    let id = c["id"].as_str().unwrap();
    let r = annotations_revise(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": id, "body": "- [x] task\n"})),
    )?;
    assert_eq!(r["version"], 2);
    assert_eq!(r["open"], 0);
    assert_eq!(r["revised"], true);
    let chain = annotations_versions(&store, &params(serde_json::json!({"repo": "r1", "id": id})))?;
    let chain = chain.as_array().unwrap();
    assert_eq!(chain.len(), 2);
    assert_eq!(chain[0]["version"], 1);
    assert_eq!(chain[0]["current"], false);
    assert_eq!(chain[0]["open"], 1);
    assert_eq!(chain[1]["version"], 2);
    assert_eq!(chain[1]["current"], true);
    // contiguity derives: earlier closes where later starts
    assert_eq!(chain[1]["valid_from"], chain[0]["valid_to"]);

    let same = annotations_revise(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": id, "body": "- [x] task\n"})),
    )?;
    assert_eq!(same["revised"], false);
    assert_eq!(same["version"], 2);
    let chain = annotations_versions(&store, &params(serde_json::json!({"repo": "r1", "id": id})))?;
    assert_eq!(chain.as_array().unwrap().len(), 2);

    // Retired row refuses revision and vanishes from live reads.
    annotations_retire(&store, &params(serde_json::json!({"repo": "r1", "id": id})))?;
    let live = annotations_on(
        &store,
        &params(serde_json::json!({"repo": "r1", "about": "a.py::g"})),
    )?;
    assert!(live.as_array().unwrap().is_empty());
    let err = annotations_revise(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": id, "body": "- [ ] again\n"})),
    )
    .expect_err("retired revise");
    assert_eq!(err.code, "BAD_VALUE");
    Ok(())
}

#[test]
fn open_items_scope_rules_and_retire() -> Result<()> {
    let (_dir, store, _settings) = test_store("ann4.db");
    for (kind, about, body) in [
        ("annotation", "a.py::f", "- [ ] one\n- [x] two\n"),
        ("annotation", "a.py::C.m", "- [ ] three\n"),
        ("annotation", "a.pyx::z", "- [ ] lookalike\n"),
        ("comment", "a.py::f", "- [ ] prose is not an item\n"),
    ] {
        annotations_create(
            &store,
            &params(serde_json::json!({"repo": "r1", "kind": kind, "about": about, "body": body})),
        )?;
    }
    let all = annotations_open_items(&store, &params(serde_json::json!({"repo": "r1"})))?;
    let texts: Vec<_> = all
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["text"].as_str().unwrap())
        .collect();
    assert_eq!(texts, vec!["three", "one", "lookalike"]);
    let count = |scope: &str| -> usize {
        annotations_open_items(
            &store,
            &params(serde_json::json!({"repo": "r1", "scope": scope})),
        )
        .unwrap()
        .as_array()
        .unwrap()
        .len()
    };
    assert_eq!(count("a.py"), 2);
    assert_eq!(count("a.py::C"), 1);
    assert_eq!(count("a.pyx"), 1);
    assert_eq!(count("a.py/"), 0);

    let id = "annotation:a.py::f:1";
    annotations_revise(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": id, "body": "- [x] one\n- [ ] four\n"})),
    )?;
    let live = annotations_open_items(
        &store,
        &params(serde_json::json!({"repo": "r1", "scope": "a.py::f"})),
    )?;
    let texts: Vec<_> = live
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["text"].as_str().unwrap())
        .collect();
    assert_eq!(texts, vec!["four"]);
    annotations_retire(&store, &params(serde_json::json!({"repo": "r1", "id": id})))?;
    assert_eq!(count("a.py::f"), 0);
    Ok(())
}

#[test]
fn export_import_roundtrip_skip_replace_and_validation_rollback() -> Result<()> {
    let (_dir, store, _settings) = test_store("ann5.db");
    let c = annotations_create(
        &store,
        &params(
            serde_json::json!({"repo": "r1", "kind": "annotation", "about": "a.py::g", "body": "- [ ] do\n"}),
        ),
    )?;
    let id = c["id"].as_str().unwrap();
    annotations_revise(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": id, "body": "- [ ] do\n- [x] did\n"})),
    )?;
    annotations_create(
        &store,
        &params(
            serde_json::json!({"repo": "r1", "kind": "comment", "about": "a.py", "body": "why\n"}),
        ),
    )?;
    let exported = annotations_export(&store, &params(serde_json::json!({"repo": "r1"})))?;
    assert_eq!(exported["format"], "coderadar.annotations.v1");
    assert_eq!(exported["rows"].as_array().unwrap().len(), 2);
    assert_eq!(exported["rows"][0]["id"], "annotation:a.py::g:1");
    assert_eq!(exported["rows"][0]["versions"].as_array().unwrap().len(), 2);
    assert_eq!(exported["rows"][1]["id"], "comment:a.py:1");

    // Fresh repo imports cleanly.
    let imported = annotations_import(
        &store,
        &params(
            serde_json::json!({"repo": "r2", "document": exported.clone(), "on_conflict": "skip"}),
        ),
    )?;
    assert_eq!(imported["rows"], 2);
    assert_eq!(imported["versions"], 3);
    assert_eq!(imported["imported"], 2);
    assert_eq!(imported["skipped"], serde_json::json!([]));
    assert_eq!(imported["verified"], 2);
    let re_export = annotations_export(&store, &params(serde_json::json!({"repo": "r2"})))?;
    assert_eq!(
        re_export["rows"], exported["rows"],
        "export -> import -> export should preserve rows"
    );

    // Skip leaves existing rows untouched and reports skipped ids.
    let skip = annotations_import(
        &store,
        &params(serde_json::json!({"repo": "r1", "document": exported, "on_conflict": "skip"})),
    )?;
    assert_eq!(skip["imported"], 0);
    assert_eq!(
        skip["skipped"],
        serde_json::json!(["annotation:a.py::g:1", "comment:a.py:1"])
    );
    assert_eq!(skip["verified"], 0);

    // Replace rewrites the chain.
    let mut changed = exported.clone();
    changed["rows"][0]["versions"][1]["body"] = Json::String("- [x] replaced\n".into());
    let replace = annotations_import(
        &store,
        &params(serde_json::json!({"repo": "r1", "document": changed, "on_conflict": "replace"})),
    )?;
    assert_eq!(replace["imported"], 2);
    assert_eq!(replace["verified"], 2);
    let on = annotations_on(
        &store,
        &params(serde_json::json!({"repo": "r1", "about": "a.py::g"})),
    )?;
    assert_eq!(on[0]["body"], "- [x] replaced\n");

    // Malformed second row refuses before writing anything to a fresh repo.
    let mut bad = exported.clone();
    bad["rows"][1]["versions"][0]["body"] = Json::String("   \n".into());
    let err = annotations_import(
        &store,
        &params(serde_json::json!({"repo": "r3", "document": bad, "on_conflict": "skip"})),
    )
    .expect_err("invalid row");
    assert_eq!(err.code, "BAD_VALUE");
    let exported_r3 = annotations_export(&store, &params(serde_json::json!({"repo": "r3"})))?;
    assert!(exported_r3["rows"].as_array().unwrap().is_empty());

    // Wrong format refuses.
    let mut wrong_format = exported.clone();
    wrong_format["format"] = Json::String("coderadar.annotations.v0".into());
    let err = annotations_import(
        &store,
        &params(serde_json::json!({"repo": "r4", "document": wrong_format, "on_conflict": "skip"})),
    )
    .expect_err("wrong format");
    assert_eq!(err.code, "BAD_VALUE");
    Ok(())
}

#[test]
fn enrich_batches_many_ids_and_returns_recent_edits() -> Result<()> {
    let (_dir, store, _settings) = test_store("ann6.db");
    let mut ids = Vec::new();
    for i in 0..100 {
        ids.push(format!("pkg/f{i}.py::f"));
    }
    for (i, id) in ids.iter().take(3).enumerate() {
        annotations_create(
            &store,
            &params(serde_json::json!({
                "repo": "r1",
                "kind": "annotation",
                "about": id,
                "body": format!("- [ ] task {i}\n")
            })),
        )?;
    }
    annotations_create(
        &store,
        &params(
            serde_json::json!({"repo": "r1", "kind": "comment", "about": ids[0], "body": "why\n"}),
        ),
    )?;

    // Record an edit targeting one of the ids.
    let event = serde_json::json!({
        "repo": "r1",
        "events": [{
            "event_id": "evt-enrich",
            "session_id": "s1",
            "based_on": "git:abc123",
            "op_kind": "replace_body",
            "status": "Applied",
            "rationale": "why",
            "file_path": "pkg/f0.py",
            "canonical_ids": [ids[0]],
            "pre_hash": hex_lower(&[0x11u8; 32]),
            "post_hash": hex_lower(&[0x22u8; 32]),
            "diff_patch": "diff"
        }]
    });
    record_edit(&store, &params(event))?;

    let out = annotations_enrich(
        &store,
        &params(serde_json::json!({"repo": "r1", "canonical_ids": ids})),
    )?;
    let by_id = out["by_id"].as_object().unwrap();
    assert_eq!(by_id.len(), 100);
    let first = &by_id[&ids[0]];
    assert_eq!(first["annotations"].as_array().unwrap().len(), 1);
    assert_eq!(first["comments"].as_array().unwrap().len(), 1);
    assert_eq!(first["open_items"].as_array().unwrap().len(), 1);
    assert_eq!(first["open_items"][0]["text"], "task 0");
    assert_eq!(first["recent_edits"].as_array().unwrap().len(), 1);
    assert_eq!(first["recent_edits"][0]["event_id"], "evt-enrich");
    let unknown = &by_id[&ids[99]];
    assert!(unknown["annotations"].as_array().unwrap().is_empty());
    assert!(unknown["recent_edits"].as_array().unwrap().is_empty());
    Ok(())
}

#[test]
fn bad_inputs_refuse() -> Result<()> {
    let (_dir, store, _settings) = test_store("ann7.db");
    for body in ["", "   \n", "just prose\n", "- [ ] ok\n  - nested\n"] {
        let err = annotations_create(
            &store,
            &params(serde_json::json!({"repo": "r1", "kind": "annotation", "about": "a.py", "body": body})),
        )
        .expect_err("bad annotation");
        assert_eq!(err.code, "BAD_VALUE");
    }
    let err = annotations_create(
        &store,
        &params(serde_json::json!({"repo": "r1", "kind": "annotation", "about": "annotation:x:1", "body": "- x\n"})),
    )
    .expect_err("nested target");
    assert_eq!(err.code, "BAD_VALUE");
    let err = annotations_revise(
        &store,
        &params(serde_json::json!({"repo": "r1", "id": "bogus", "body": "- x\n"})),
    )
    .expect_err("bad id");
    assert_eq!(err.code, "BAD_VALUE");
    Ok(())
}
