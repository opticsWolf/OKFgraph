//! OKF-8: `okf --settings FILE` and `okf settings [--schema]`.
#![cfg(all(feature = "cli", feature = "server", feature = "mcp"))]

use serde_json::Value;
use std::io::Write;
use std::process::{Command, Stdio};

fn okf(dir: &std::path::Path, args: &[&str], stdin: Option<&str>) -> (i32, Value, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_okf"))
        .current_dir(dir)
        .env_remove("OKFGRAPH_DB_PATH")
        .args(["--json"])
        .args(args)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    if let Some(text) = stdin {
        child
            .stdin
            .take()
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let envelope = serde_json::from_str(&stdout).unwrap_or(Value::Null);
    (
        out.status.code().unwrap(),
        envelope,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn the_schema_needs_no_configuration() {
    let dir = tempfile::tempdir().unwrap();
    // A broken settings file does not hide the schema.
    let (code, envelope, err) = okf(
        dir.path(),
        &["--settings", "missing.json", "settings", "--schema"],
        None,
    );
    assert_eq!(code, 0, "{err}");
    let schema = &envelope["data"];
    assert_eq!(schema["$id"], "urn:okfgraph:settings:1");
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(
        schema["properties"]["db_path"]["x-okf"]["env"],
        "OKFGRAPH_DB_PATH"
    );
}

#[test]
fn a_settings_file_configures_any_verb() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("s.json"),
        r#"{"db_path": "from-file.db", "chunk_size": 256}"#,
    )
    .unwrap();
    let (code, envelope, err) = okf(dir.path(), &["--settings", "s.json", "settings"], None);
    assert_eq!(code, 0, "{err}");
    assert_eq!(envelope["data"]["db_path"], "from-file.db");
    assert_eq!(envelope["data"]["chunk_size"], 256);

    // Flags beat the file; `-` reads stdin.
    let (code, envelope, err) = okf(
        dir.path(),
        &["--settings", "-", "--chunk-size", "128", "settings"],
        Some(r#"{"chunk_size": 64}"#),
    );
    assert_eq!(code, 0, "{err}");
    assert_eq!(envelope["data"]["chunk_size"], 128);

    std::fs::write(dir.path().join("bad.json"), r#"{"chunk_sise": 256}"#).unwrap();
    let (code, envelope, _) = okf(dir.path(), &["--settings", "bad.json", "settings"], None);
    assert_eq!(code, 2, "CONFIG_INVALID is a usage error");
    assert_eq!(envelope["error"]["code"], "CONFIG_INVALID");
    assert_eq!(envelope["error"]["fields"]["setting"], "chunk_sise");
}
