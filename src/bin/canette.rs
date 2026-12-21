//! Canette: the lean session-only server (0.21, M1b).
//!
//! The same server core as `okf serve`, in [`ServerMode::Session`] as its
//! default and only mode. Built with `--no-default-features --features server`
//! so no embedding, vision or SQLite stack is linked in. It takes the same
//! settings sources (okfgraph.toml < `OKFGRAPH_*` env < `--settings` file <
//! CLI flags) and the same locking, leases, `--idle-exit`, discovery record
//! and HTTP loop.
#![allow(clippy::result_large_err)]

use okfgraph::error::{OkfError, Result};
use okfgraph::server::{self, ServeOptions, ServerMode};
use okfgraph::settings::{read_settings_file, Settings};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::time::Duration;

const USAGE: &str = "\
canette — the lean session-only OKFgraph server

Usage:
  canette [serve] [OPTIONS]

Options:
  --db-path PATH         Session database (default: .okfgraph/okfgraph.db)
  --bundle-root DIR      Primary bundle root (sessions need none)
  --root ALIAS=PATH      Named bundle root (repeatable)
  --settings FILE        JSON settings file (canonical names; - for stdin)
  --listen HOST:PORT     Serve on HOST:PORT; 0 in the port picks a free one
  --port PORT            Serve on 127.0.0.1:PORT; 0 picks a free port
  --no-auth              Serve without the bearer token
  --allow-remote         Allow a non-loopback --listen address and any Host
  --idle-exit SECONDS    Exit after SECONDS with no lease, job or request
  --mode session         Session mode (the only mode; accepted for symmetry)
  --version [--json]     Print the version (or the okf-ops/1 version report)
  -h, --help             Show this help

Session mode serves the 37 session ops plus `ping` and `status`; graph ops are
refused with a structured error naming the mode. Contract: okf-ops/1.
";

#[derive(Default)]
struct Args {
    db_path: Option<String>,
    bundle_root: Option<String>,
    roots: Vec<String>,
    settings_file: Option<String>,
    listen: Option<String>,
    port: Option<u16>,
    no_auth: bool,
    allow_remote: bool,
    idle_exit: Option<u64>,
    mode: Option<String>,
    version: bool,
    json: bool,
    help: bool,
}

fn usage_error(message: impl Into<String>) -> OkfError {
    OkfError::new("BAD_VALUE", message).op("canette")
}

fn parse_args<I>(args: I) -> Result<Args>
where
    I: IntoIterator<Item = OsString>,
{
    let mut parsed = Args::default();
    let mut args = args
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned());
    let mut saw_serve = false;
    while let Some(arg) = args.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => {
                (flag.to_string(), Some(value.to_string()))
            }
            _ => (arg.clone(), None),
        };
        let mut value = |name: &str| -> Result<String> {
            if let Some(value) = inline.clone() {
                return Ok(value);
            }
            args.next()
                .ok_or_else(|| usage_error(format!("{name} needs a value")))
        };
        match flag.as_str() {
            "serve" if inline.is_none() && !saw_serve => saw_serve = true,
            "--db-path" => parsed.db_path = Some(value("--db-path")?),
            "--bundle-root" => parsed.bundle_root = Some(value("--bundle-root")?),
            "--settings" => parsed.settings_file = Some(value("--settings")?),
            "--root" => parsed.roots.push(value("--root")?),
            "--listen" => parsed.listen = Some(value("--listen")?),
            "--port" => {
                let raw = value("--port")?;
                parsed.port =
                    Some(raw.parse::<u16>().map_err(|_| {
                        usage_error(format!("--port must be 0..65535, got {raw:?}"))
                    })?);
            }
            "--idle-exit" => {
                let raw = value("--idle-exit")?;
                parsed.idle_exit = Some(raw.parse::<u64>().map_err(|_| {
                    usage_error(format!("--idle-exit must be whole seconds, got {raw:?}"))
                })?);
            }
            "--mode" => parsed.mode = Some(value("--mode")?),
            "--no-auth" if inline.is_none() => parsed.no_auth = true,
            "--allow-remote" if inline.is_none() => parsed.allow_remote = true,
            "--version" | "-V" if inline.is_none() => parsed.version = true,
            "--json" if inline.is_none() => parsed.json = true,
            "--help" | "-h" if inline.is_none() => parsed.help = true,
            other => {
                return Err(usage_error(format!(
                    "unknown argument {other:?}; run canette --help"
                )))
            }
        }
    }
    Ok(parsed)
}

fn settings_from(parsed: &Args) -> Result<Settings> {
    let mut cli = Map::new();
    if let Some(db_path) = &parsed.db_path {
        cli.insert("db_path".into(), Value::String(db_path.clone()));
    }
    if let Some(bundle_root) = &parsed.bundle_root {
        cli.insert("bundle_root".into(), Value::String(bundle_root.clone()));
    }
    if !parsed.roots.is_empty() {
        cli.insert(
            "roots".into(),
            Value::Array(parsed.roots.iter().cloned().map(Value::String).collect()),
        );
    }
    let file = match &parsed.settings_file {
        Some(source) => read_settings_file(source)?,
        None => Map::new(),
    };
    let toml_root = cli
        .get("bundle_root")
        .or_else(|| file.get("bundle_root"))
        .and_then(Value::as_str)
        .unwrap_or(".")
        .to_string();
    let environ: BTreeMap<String, String> = std::env::vars().collect();
    let mut settings = Settings::load_with_file(Some(&toml_root), &file, &cli, &environ, &[])?;
    let fallback = parsed
        .db_path
        .as_deref()
        .and_then(|path| std::path::Path::new(path).parent())
        .and_then(|parent| parent.to_str())
        .filter(|parent| !parent.is_empty())
        .unwrap_or(".")
        .to_string();
    settings.bundle_root = Some(settings.default_bundle_root(&fallback));
    Ok(settings)
}

fn run<I>(args: I) -> i32
where
    I: IntoIterator<Item = OsString>,
{
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("[ERROR] {}", err.titles());
            return 2;
        }
    };
    if parsed.help {
        print!("{USAGE}");
        return 0;
    }
    if parsed.version {
        if parsed.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&okfgraph::meta::ops::version_report()).expect("json")
            );
        } else {
            println!("canette {}", okfgraph::version());
        }
        return 0;
    }
    match parsed.mode.as_deref() {
        None | Some("session") => {}
        Some(other) => {
            eprintln!(
                "[ERROR] canette only runs in session mode (--mode session), got --mode {other:?}"
            );
            return 2;
        }
    }
    let settings = match settings_from(&parsed) {
        Ok(settings) => settings,
        Err(err) => {
            eprintln!("[ERROR] {}", err.titles());
            return err.exit_code();
        }
    };
    let listen = match parsed.port {
        Some(port) => format!("127.0.0.1:{port}"),
        None => parsed
            .listen
            .clone()
            .unwrap_or_else(|| "127.0.0.1:8765".into()),
    };
    let options = ServeOptions {
        listen,
        auth: !parsed.no_auth,
        allow_remote: parsed.allow_remote,
        idle_exit: parsed.idle_exit.map(Duration::from_secs),
        mode: ServerMode::Session,
    };
    match server::serve_with(&settings, &options) {
        Ok(discovery) => {
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "discovery": discovery.to_string_lossy(),
                    "db_path": settings.db_path,
                }))
                .expect("json")
            );
            0
        }
        Err(err) if err.code == "DB_LOCKED" => {
            eprintln!("{}", server::locked_line(&err));
            server::LOCKED_EXIT_CODE
        }
        Err(err) => {
            eprintln!("[ERROR] {}", err.titles());
            err.exit_code()
        }
    }
}

fn main() {
    std::process::exit(run(std::env::args_os().skip(1)));
}
