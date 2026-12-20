#![cfg(feature = "store")]
#![allow(clippy::result_large_err)]

use okfgraph::error::Result;
use okfgraph::provenance::{
    code_entities_embedding_pins, code_entities_search, code_entities_upsert_embeddings,
    edit_event_entry_hash, hex_lower, record_commit, record_edit, verify_chain, EditEventCanonical,
};
use okfgraph::settings::Settings;
use okfgraph::store::Store;
use serde_json::{Map, Value as Json};

fn params(value: Json) -> Map<String, Json> {
    value.as_object().expect("object params").clone()
}

fn temp_store(name: &str, dim: i64) -> (tempfile::TempDir, Store, Settings) {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join(name);
    let settings = Settings::default()
        .with("db_path", Json::String(path.to_string_lossy().into_owned()))
        .expect("settings")
        .with("embedding_dim", Json::from(dim))
        .expect("dim");
    let store = Store::open_or_create(&settings).expect("store");
    (dir, store, settings)
}

fn vec_x() -> Json {
    let mut v = vec![0.0f64; 32];
    v[0] = 1.0;
    serde_json::json!(v)
}

fn vec_y() -> Json {
    let mut v = vec![0.0f64; 32];
    v[1] = 1.0;
    serde_json::json!(v)
}

fn sample_event(event_id: &str, based_on: &str, path: &str) -> Json {
    serde_json::json!({
        "event_id": event_id,
        "session_id": "s1",
        "based_on": based_on,
        "op_kind": "replace_body",
        "status": "Applied",
        "rationale": "why",
        "file_path": path,
        "pre_hash": hex_lower(&[0x11u8; 32]),
        "post_hash": hex_lower(&[0x22u8; 32]),
        "diff_patch": "diff",
    })
}

#[test]
fn canonical_encoder_pins_golden_digest() {
    let event = EditEventCanonical {
        event_id: "01948f7a-0000-7000-8000-000000000001".into(),
        repo: "repo-1".into(),
        seq: 1,
        session_id: "session-1".into(),
        based_on: "git:0123456789abcdef".into(),
        op_kind: "replace_body".into(),
        status: "Applied".into(),
        rationale: "fix".into(),
        file_path: "src/lib.rs".into(),
        pre_hash: [0x11; 32],
        post_hash: Some([0x22; 32]),
        diff_patch: "--- a\n+++ b\n".into(),
        recorded_at: 1_700_000_000,
        valid_from: 1_700_000_000,
        valid_to: None,
        prev_event_id: String::new(),
        prev_hash: [0u8; 32],
    };
    assert_eq!(
        hex_lower(&edit_event_entry_hash(&event)),
        "405c6235b1cb5e9989f3801ade12c5aa1e556a6c62a63e9884cde61d3ce41fdb"
    );
}

#[test]
fn chain_genesis_append_supersede_and_verify() -> Result<()> {
    let (_dir, store, _settings) = temp_store("chain.db", 32);
    let first = params(serde_json::json!({
        "repo": "repo-a",
        "events": [sample_event("evt-1", "git:abc123", "src\\lib.rs")],
    }));
    let result = record_edit(&store, &first)?;
    assert_eq!(result["event_ids"], serde_json::json!(["evt-1"]));
    assert_eq!(result["head_seq"], 1);
    assert_eq!(result["commit_closed"], false);
    let hash1 = result["entry_hashes"][0].as_str().unwrap().to_string();
    assert_eq!(hash1.len(), 64);

    let second = params(serde_json::json!({
        "repo": "repo-a",
        "events": [
            sample_event("evt-2", "event:evt-1", "src/lib.rs"),
            {
                "event_id": "evt-3",
                "session_id": "s1",
                "based_on": "git:abc123",
                "op_kind": "replace_body",
                "status": "RejectedStale",
                "rationale": "stale",
                "file_path": "src/lib.rs",
                "pre_hash": hex_lower(&[0x22u8; 32]),
                "post_hash": null,
                "diff_patch": ""
            }
        ],
    }));
    let result2 = record_edit(&store, &second)?;
    assert_eq!(result2["head_seq"], 3);
    assert_eq!(
        result2["closed_event_ids"],
        serde_json::json!(["evt-1", "evt-2"])
    );

    let verify = verify_chain(&store, &params(serde_json::json!({"repo": "repo-a"})))?;
    assert_eq!(verify["ok"], true, "{verify}");
    assert_eq!(verify["length"], 3);
    assert_eq!(verify["head_event_id"], "evt-3");
    assert!(verify["errors"].as_array().unwrap().is_empty());

    store.write(
        "MATCH (e:EditEvent {event_id: 'evt-2'}) SET e.rationale = 'tampered'",
        vec![],
    )?;
    let broken = verify_chain(&store, &params(serde_json::json!({"repo": "repo-a"})))?;
    assert_eq!(broken["ok"], false);
    let errors = broken["errors"].as_array().unwrap();
    assert!(errors.iter().any(|e| e["seq"] == 2
        && e["reason"]
            .as_str()
            .unwrap_or("")
            .contains("entry_hash mismatch")));
    // Head metadata also no longer matches the recomputed last event? The
    // tampered event is not the head, so the head event digest is unchanged;
    // the recomputed mismatch is the one reported.
    assert!(errors.iter().any(|e| e["event_id"] == "evt-2"));

    let dup = params(serde_json::json!({
        "repo": "repo-a",
        "events": [sample_event("evt-1", "git:abc123", "src/lib.rs")],
    }));
    let err = record_edit(&store, &dup).expect_err("duplicate");
    assert_eq!(err.code, "BAD_VALUE");

    let mut bad = sample_event("evt-bad", "git:abc123", "src/lib.rs");
    bad["status"] = Json::String("Exploded".into());
    let err = record_edit(
        &store,
        &params(serde_json::json!({"repo": "repo-a", "events": [bad]})),
    )
    .expect_err("bad status");
    assert_eq!(err.code, "BAD_VALUE");

    let bad_based = sample_event("evt-bad2", "event:missing", "src/lib.rs");
    let err = record_edit(
        &store,
        &params(serde_json::json!({"repo": "repo-a", "events": [bad_based]})),
    )
    .expect_err("missing based_on event");
    assert_eq!(err.code, "BAD_VALUE");

    // Uppercase / truncated digests are refused.
    let mut upper = sample_event("evt-upper", "git:abc123", "src/lib.rs");
    upper["pre_hash"] = Json::String("A".repeat(64));
    assert_eq!(
        record_edit(
            &store,
            &params(serde_json::json!({"repo": "repo-a", "events": [upper]})),
        )
        .expect_err("upper")
        .code,
        "BAD_VALUE"
    );
    Ok(())
}

#[test]
fn commit_closure_is_idempotent_scoped_and_lazy_head_closes() -> Result<()> {
    let (_dir, store, _settings) = temp_store("commit.db", 32);
    record_edit(
        &store,
        &params(serde_json::json!({
            "repo": "repo-b",
            "events": [
                sample_event("e1", "git:111", "a.py"),
                sample_event("e2", "git:111", "b.py"),
            ],
        })),
    )?;
    let commit = params(serde_json::json!({
        "repo": "repo-b",
        "sha": "111",
        "committed_at": 1700000200,
        "message": "first",
        "paths": ["a.py"],
    }));
    let out = record_commit(&store, &commit)?;
    assert_eq!(out["commit_key"], "repo-b@111");
    assert_eq!(out["closed_event_ids"], serde_json::json!(["e1"]));
    let live = store.query(
        "MATCH (e:EditEvent {repo: 'repo-b', event_id: 'e2'}) RETURN e.valid_to AS vt",
        vec![],
    )?;
    assert_eq!(live[0].get("vt"), Some(&Json::Null));
    let again = record_commit(&store, &commit)?;
    assert_eq!(again["closed_event_ids"], serde_json::json!([]));

    let out = record_edit(
        &store,
        &params(serde_json::json!({
            "repo": "repo-b",
            "head": {"sha": "222", "committed_at": 1700000300, "message": "second"},
            "events": [sample_event("e3", "git:222", "c.py")],
        })),
    )?;
    assert_eq!(out["commit_closed"], true);
    assert_eq!(out["closed_event_ids"], serde_json::json!(["e2"]));
    assert_eq!(out["head_seq"], 3);
    let commits = store.query(
        "MATCH (c:Commit {repo: 'repo-b'}) RETURN c.sha AS sha ORDER BY c.sha",
        vec![],
    )?;
    assert_eq!(commits.len(), 2);
    let anchored = store.query(
        "MATCH (:EditEvent)-[:ANCHORED_IN]->(c:Commit {key: 'repo-b@222'}) RETURN count(*) AS n",
        vec![],
    )?;
    assert_eq!(anchored[0].get("n"), Some(&Json::from(1)));
    assert_eq!(
        verify_chain(&store, &params(serde_json::json!({"repo": "repo-b"})))?["ok"],
        true
    );

    // History and blame read back targets and rationale.
    let history = okfgraph::provenance::edit_history(
        &store,
        &params(serde_json::json!({"repo": "repo-b", "canonical_ids": ["c.py"], "limit": 2})),
    )?;
    assert_eq!(history.as_array().unwrap().len(), 1);
    assert_eq!(history[0]["event_id"], "e3");
    assert_eq!(history[0]["targets"], serde_json::json!(["c.py"]));
    let blame = okfgraph::provenance::agent_blame(
        &store,
        &params(serde_json::json!({"repo": "repo-b", "canonical_id": "c.py"})),
    )?;
    assert_eq!(blame["latest"]["event_id"], "e3");
    assert_eq!(blame["chain"]["ok"], true);
    Ok(())
}

#[test]
fn code_entity_embeddings_validate_dedup_and_search() -> Result<()> {
    let (_dir, store, settings) = temp_store("emb.db", 32);
    let key_a = format!("google/embeddinggemma-2#pp2#{}", "a".repeat(64));
    let key_b = format!("google/embeddinggemma-2#pp2#{}", "b".repeat(64));
    let upsert = params(serde_json::json!({
        "repo": "repo-e",
        "model": "google/embeddinggemma-2",
        "preprocess_version": 2,
        "precision": "int8",
        "items": [
            {"canonical_id": "src/lib.rs::f", "kind": "function", "embedding_key": key_a, "vector": vec_x()},
            {"canonical_id": "src/lib.rs::g", "kind": "function", "embedding_key": key_b, "vector": vec_y()}
        ],
    }));
    let out = code_entities_upsert_embeddings(&store, &settings, &upsert)?;
    assert_eq!(out["upserted"], 2);
    assert_eq!(out["skipped"], 0);
    let repeat = code_entities_upsert_embeddings(&store, &settings, &upsert)?;
    assert_eq!(repeat["upserted"], 0);
    assert_eq!(repeat["skipped"], 2);

    let pins = code_entities_embedding_pins(
        &store,
        &settings,
        &params(serde_json::json!({"repo": "repo-e"})),
    )?;
    assert_eq!(pins["model"], "google/embeddinggemma-2");
    assert_eq!(pins["preprocess_version"], 2);
    assert_eq!(pins["dimension"], 32);
    assert_eq!(pins["precision"], "int8");

    let wrong_dim = params(serde_json::json!({
        "repo": "repo-e",
        "model": "google/embeddinggemma-2",
        "preprocess_version": 2,
        "precision": "int8",
        "items": [{"canonical_id": "x", "embedding_key": key_a, "vector": [1.0, 0.0]}],
    }));
    assert_eq!(
        code_entities_upsert_embeddings(&store, &settings, &wrong_dim)
            .expect_err("dim")
            .code,
        "DIM_MISMATCH"
    );

    for bad_key in [
        format!("google/embeddinggemma-2#pp2#{}", "A".repeat(64)),
        "google/embeddinggemma-2#pp2#abc".to_string(),
        format!("other/model#pp2#{}", "a".repeat(64)),
    ] {
        let bad = params(serde_json::json!({
            "repo": "repo-e",
            "model": "google/embeddinggemma-2",
            "preprocess_version": 2,
            "precision": "int8",
            "items": [{"canonical_id": "x", "embedding_key": bad_key, "vector": vec_x()}],
        }));
        assert_eq!(
            code_entities_upsert_embeddings(&store, &settings, &bad)
                .expect_err("bad key")
                .code,
            "BAD_VALUE"
        );
    }

    // Model pin mismatch on upsert.
    let other_model = params(serde_json::json!({
        "repo": "repo-e",
        "model": "other/model",
        "preprocess_version": 2,
        "precision": "int8",
        "items": [{"canonical_id": "x", "embedding_key": format!("other/model#pp2#{}", "c".repeat(64)), "vector": vec_x()}],
    }));
    assert_eq!(
        code_entities_upsert_embeddings(&store, &settings, &other_model)
            .expect_err("model pin")
            .code,
        "BAD_VALUE"
    );

    let search = params(serde_json::json!({
        "repo": "repo-e",
        "vector": vec_x(),
        "k": 2,
        "model": "google/embeddinggemma-2",
        "preprocess_version": 2,
        "dimension": 32,
        "precision": "int8",
    }));
    let hits = code_entities_search(&store, &settings, &search)?;
    assert_eq!(hits["hits"][0]["canonical_id"], "src/lib.rs::f");
    let mut wrong_model = search.clone();
    wrong_model.insert("model".into(), Json::String("other/model".into()));
    assert_eq!(
        code_entities_search(&store, &settings, &wrong_model)
            .expect_err("pin mismatch")
            .code,
        "BAD_VALUE"
    );
    let mut wrong_vec = search.clone();
    wrong_vec.insert("vector".into(), serde_json::json!([1.0, 0.0]));
    assert_eq!(
        code_entities_search(&store, &settings, &wrong_vec)
            .expect_err("wrong vector width")
            .code,
        "DIM_MISMATCH"
    );
    Ok(())
}

#[test]
fn doctor_reports_schema_v11_and_migration_provenance() -> Result<()> {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("oracle.db");
    std::fs::copy("parity/fixtures/oracle-v10.db", &path).expect("copy fixture");
    let settings = Settings::default()
        .with("db_path", Json::String(path.to_string_lossy().into_owned()))
        .expect("settings");
    let router = okfgraph::ops::Router::open(&settings)?;
    let report = router.call("doctor", &Map::new())?;
    let info = report["report"]["info"].as_array().unwrap();
    assert!(
        info.iter().any(|row| row["rule"] == "schema"
            && row["message"].as_str().unwrap_or("").contains("schema v12")
            && row["message"]
                .as_str()
                .unwrap_or("")
                .contains("migrated from v10")),
        "doctor info missing migration line: {info:?}"
    );
    assert_eq!(report["report"]["schema"]["version"], 12);
    assert_eq!(report["report"]["schema"]["migrated_from"], "10");
    assert!(report["report"]["schema"]["migrated_at"].as_str().is_some());
    Ok(())
}

#[test]
fn generic_defaults_stay_unchanged_and_consumer_pins_are_honored() -> Result<()> {
    let dir = tempfile::tempdir().expect("temp dir");

    // OKFgraph's generic defaults are the pre-0.19 baseline, not CodeRadar's
    // explicit configuration.
    let defaults = Settings::default();
    assert_eq!(defaults.model_id, okfgraph::settings::DEFAULT_MODEL_ID);
    assert_eq!(defaults.model_id, "google/embeddinggemma-2");
    assert_eq!(defaults.embedding_dim, 512);
    assert_eq!(defaults.precision, "auto");
    assert_eq!(defaults.device, "auto");
    assert_eq!(defaults.checks().0, Vec::<String>::new());

    // An unrelated consumer sets its own model, width and precision for its
    // own database through the existing settings surface.
    let custom_settings = Settings::default()
        .with(
            "db_path",
            Json::String(dir.path().join("custom.db").to_string_lossy().into_owned()),
        )?
        .with("model_id", Json::String("someone/custom-embed".into()))?
        .with("embedding_dim", Json::from(64))?
        .with("precision", Json::String("fp16".into()))?
        .with("device", Json::String("cpu".into()))?;
    assert_eq!(custom_settings.checks().0, Vec::<String>::new());
    let custom_store = Store::open_or_create(&custom_settings)?;
    let custom_key = format!("someone/custom-embed#pp2#{}", "c".repeat(64));
    let custom_vec = {
        let mut v = vec![0.0f64; 64];
        v[0] = 1.0;
        serde_json::json!(v)
    };
    let custom_out = code_entities_upsert_embeddings(
        &custom_store,
        &custom_settings,
        &params(serde_json::json!({
            "repo": "repo-custom",
            "model": "someone/custom-embed",
            "preprocess_version": 2,
            "items": [{
                "canonical_id": "src/custom.rs::Entry",
                "kind": "function",
                "embedding_key": custom_key,
                "vector": custom_vec.clone(),
            }],
        })),
    )?;
    assert_eq!(custom_out["upserted"], 1);
    let custom_pins = code_entities_embedding_pins(
        &custom_store,
        &custom_settings,
        &params(serde_json::json!({"repo": "repo-custom"})),
    )?;
    assert_eq!(custom_pins["model"], "someone/custom-embed");
    assert_eq!(custom_pins["preprocess_version"], 2);
    assert_eq!(custom_pins["dimension"], 64);
    assert_eq!(custom_pins["precision"], "fp16");
    let custom_search = code_entities_search(
        &custom_store,
        &custom_settings,
        &params(serde_json::json!({
            "repo": "repo-custom",
            "vector": custom_vec.clone(),
            "model": "someone/custom-embed",
            "preprocess_version": 2,
            "dimension": 64,
            "precision": "fp16",
        })),
    )?;
    assert_eq!(
        custom_search["hits"][0]["canonical_id"],
        "src/custom.rs::Entry"
    );
    let custom_mixed = params(serde_json::json!({
        "repo": "repo-custom",
        "vector": custom_vec,
        "model": "someone/custom-embed",
        "preprocess_version": 2,
        "dimension": 64,
        "precision": "int8",
    }));
    assert_eq!(
        code_entities_search(&custom_store, &custom_settings, &custom_mixed)
            .expect_err("precision mismatch")
            .code,
        "BAD_VALUE"
    );

    // A consumer pin in the CodeRadar style (Gemma 2 / 512d / int8 on CPU)
    // is accepted when set explicitly for that consumer's own database and
    // is reported/checked by the code-entity vector ops.
    let consumer_settings = Settings::default()
        .with(
            "db_path",
            Json::String(
                dir.path()
                    .join("consumer.db")
                    .to_string_lossy()
                    .into_owned(),
            ),
        )?
        .with("model_id", Json::String("google/embeddinggemma-2".into()))?
        .with("embedding_dim", Json::from(512))?
        .with("precision", Json::String("int8".into()))?
        .with("device", Json::String("cpu".into()))?;
    assert_eq!(consumer_settings.checks().0, Vec::<String>::new());
    let consumer_store = Store::open_or_create(&consumer_settings)?;
    let consumer_key = format!("google/embeddinggemma-2#pp2#{}", "d".repeat(64));
    let consumer_vec = {
        let mut v = vec![0.0f64; 512];
        v[0] = 1.0;
        serde_json::json!(v)
    };
    let consumer_out = code_entities_upsert_embeddings(
        &consumer_store,
        &consumer_settings,
        &params(serde_json::json!({
            "repo": "repo-consumer",
            "model": "google/embeddinggemma-2",
            "preprocess_version": 2,
            "items": [{
                "canonical_id": "src/lib.rs::pinned",
                "kind": "function",
                "embedding_key": consumer_key,
                "vector": consumer_vec.clone(),
            }],
        })),
    )?;
    assert_eq!(consumer_out["upserted"], 1);
    let consumer_pins = code_entities_embedding_pins(
        &consumer_store,
        &consumer_settings,
        &params(serde_json::json!({"repo": "repo-consumer"})),
    )?;
    assert_eq!(consumer_pins["model"], "google/embeddinggemma-2");
    assert_eq!(consumer_pins["preprocess_version"], 2);
    assert_eq!(consumer_pins["dimension"], 512);
    assert_eq!(consumer_pins["precision"], "int8");
    let consumer_search = code_entities_search(
        &consumer_store,
        &consumer_settings,
        &params(serde_json::json!({
            "repo": "repo-consumer",
            "vector": consumer_vec.clone(),
            "model": "google/embeddinggemma-2",
            "preprocess_version": 2,
            "dimension": 512,
            "precision": "int8",
        })),
    )?;
    assert_eq!(
        consumer_search["hits"][0]["canonical_id"],
        "src/lib.rs::pinned"
    );
    let consumer_mixed = params(serde_json::json!({
        "repo": "repo-consumer",
        "vector": consumer_vec,
        "model": "google/embeddinggemma-2",
        "preprocess_version": 2,
        "dimension": 512,
        "precision": "fp16",
    }));
    assert_eq!(
        code_entities_search(&consumer_store, &consumer_settings, &consumer_mixed)
            .expect_err("precision mismatch")
            .code,
        "BAD_VALUE"
    );
    Ok(())
}
