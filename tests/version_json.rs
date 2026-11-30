//! OKF-10: `okf --version --json`, the shape a program checks before it uses
//! a binary it found on `PATH`.
#![cfg(all(feature = "cli", feature = "server", feature = "mcp"))]

use assert_cmd::Command;
use serde_json::Value;

fn okf(args: &[&str]) -> String {
    let out = Command::cargo_bin("okf")
        .expect("okf binary")
        .env_remove("OKFGRAPH_DB_PATH")
        .args(args)
        .output()
        .expect("run okf");
    assert!(
        out.status.success(),
        "okf {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8 stdout")
}

#[test]
fn version_json_names_the_contract_and_engines() {
    let report: Value = serde_json::from_str(&okf(&["--version", "--json"])).expect("json");
    let keys: Vec<&str> = report
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, ["version", "contract", "features", "ort", "lbug"]);
    assert_eq!(report["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(report["contract"], "okf-ops/1");
    assert!(report["features"].is_array(), "features: {}", report);
    // `ort` and `lbug` follow the compiled-in engines: a string when the
    // build has the engine, null when it does not.
    if cfg!(feature = "embed") {
        let ort = report["ort"].as_str().expect("ort string");
        assert!(ort.starts_with("1."), "ort: {ort}");
    } else {
        assert!(report["ort"].is_null(), "ort: {}", report);
    }
    if cfg!(feature = "store") {
        let lbug = report["lbug"].as_str().expect("lbug string");
        assert!(!lbug.is_empty(), "lbug: {lbug}");
    } else {
        assert!(report["lbug"].is_null(), "lbug: {}", report);
    }
}

#[test]
fn the_json_flag_is_read_on_either_side_of_version() {
    let first = okf(&["--version", "--json"]);
    let second = okf(&["--json", "--version"]);
    assert_eq!(first, second);
}

#[test]
fn plain_version_keeps_one_line() {
    // `parity/tools/check_wheel.py` parses this line; keep it as it is.
    let out = okf(&["--version"]);
    assert_eq!(out.trim(), format!("okf {}", env!("CARGO_PKG_VERSION")));
}
