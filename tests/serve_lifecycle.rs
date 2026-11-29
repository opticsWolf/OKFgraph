//! OKF-6: `okf serve` as a daemon a manager can rely on, across processes.
#![cfg(all(feature = "cli", feature = "server", feature = "mcp"))]

use serde_json::Value;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const LOCKED_EXIT_CODE: i32 = 3;

fn okf() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_okf"));
    cmd.stdin(Stdio::null());
    cmd
}

fn record_of(db: &Path) -> Option<Value> {
    let path = db.with_file_name(format!(
        "{}.serve.json",
        db.file_name().unwrap().to_string_lossy()
    ));
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// Start `okf serve --port 0` and wait for its record.
fn start(db: &Path) -> (Child, Value) {
    let mut child = okf()
        .args(["--db-path", db.to_str().unwrap(), "serve", "--port", "0"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = Instant::now();
    loop {
        if let Some(record) = record_of(db) {
            if record["pid"] == child.id() {
                return (child, record);
            }
        }
        if let Some(status) = child.try_wait().unwrap() {
            panic!("okf serve exited early: {status}");
        }
        assert!(start.elapsed() < Duration::from_secs(60), "no record");
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn a_second_owner_is_refused_with_one_json_line() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("graph.db");
    std::fs::copy("parity/fixtures/oracle-v10.db", &db).unwrap();

    let (mut first, record) = start(&db);
    assert_eq!(record["format"], 1);
    let url = record["url"].as_str().unwrap().to_string();
    assert!(
        url.starts_with("http://127.0.0.1:") && !url.ends_with(":0"),
        "--port 0 writes the real port: {url}"
    );

    let second = okf()
        .args(["--db-path", db.to_str().unwrap(), "serve", "--port", "0"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert_eq!(second.status.code(), Some(LOCKED_EXIT_CODE), "{stderr}");
    let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "{stderr}");
    let line: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(line["kind"], "locked");
    assert_eq!(line["holder_pid"], Value::from(first.id()));
    assert_eq!(line["holder_url"], Value::from(url.as_str()));
    assert!(line["fix"].as_str().unwrap().contains(&url));
    assert_eq!(
        record_of(&db).unwrap()["pid"],
        Value::from(first.id()),
        "the refused owner leaves the holder's record alone"
    );

    // A killed owner leaves a stale record; the next owner replaces it.
    first.kill().unwrap();
    first.wait().unwrap();
    let (mut next, record) = start(&db);
    assert_eq!(record["pid"], Value::from(next.id()));
    next.kill().unwrap();
    next.wait().unwrap();
}
