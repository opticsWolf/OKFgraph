//! `clap` command tree generated from `SETTINGS`, plus renderers.
//!
//! The 29 verbs mirror `okfgraph/cli.py`; global settings flags come from the
//! generated table so the Rust and Python CLIs accept the same configuration
//! grammar. All business logic stays in `ops`/`diagnostics`/`producers`.

mod local;

use crate::error::{Envelope, OkfError, Result};
use crate::ops::{OpClient, Router};
use crate::server::client::OpHttpClient;
use crate::settings::{row, SettingKind, Settings, SETTINGS};
use clap::{Arg, ArgAction, ArgMatches, Command, Id};
use serde_json::{json, Map, Value};
use std::ffi::OsString;
use std::sync::Arc;
use std::time::Duration;

/// All 29 public CLI verbs (the oracle's `_COMMANDS` keys).
pub const COMMANDS: &[&str] = &[
    "init",
    "model-info",
    "import",
    "ingest",
    "search",
    "read",
    "traverse",
    "export",
    "images",
    "image",
    "shell",
    "broken-links",
    "repair-links",
    "retitle-thoughts",
    "diff",
    "doctor",
    "lint",
    "produce",
    "reindex",
    "reembed",
    "deleted-list",
    "deleted-recover",
    "delete",
    "deleted-purge",
    "detach",
    "update",
    "supersede",
    "serve",
    "setup",
];

/// Global settings flags shared by `okf` and `okf-mcp`.
pub fn with_global_args(cmd: Command) -> Command {
    let mut cmd = cmd;
    for def in SETTINGS {
        if !def.cli {
            continue;
        }
        let dest = leak(def.dest_name());
        let long = leak(def.flag_name().trim_start_matches('-').to_string());
        let mut arg = Arg::new(Id::from(dest))
            .long(long)
            .global(true)
            .help(def.help);
        match def.kind {
            SettingKind::Bool => arg = arg.action(ArgAction::SetTrue),
            SettingKind::Int => arg = arg.value_parser(clap::value_parser!(i64)),
            SettingKind::Float => arg = arg.value_parser(clap::value_parser!(f64)),
            SettingKind::Str | SettingKind::Csv => {
                arg = arg.value_name(match def.kind {
                    SettingKind::Csv => "A,B",
                    _ => "VALUE",
                });
            }
        }
        cmd = cmd.arg(arg);
    }
    cmd.arg(
        Arg::new("root")
            .long("root")
            .global(true)
            .action(ArgAction::Append)
            .value_name("ALIAS=PATH")
            .help("Named bundle root (repeatable)"),
    )
    .arg(
        Arg::new("settings-file")
            .long("settings")
            .global(true)
            .value_name("FILE")
            .help("JSON settings file (canonical names; - for stdin), between env and flags: okfgraph.toml < env < file < flags. okf settings --schema describes it"),
    )
}

/// Verbs the Rust CLI adds beyond the oracle's 29 (0.17).
pub const RUST_COMMANDS: &[&str] = &["settings"];

fn flag(name: &'static str, short: Option<char>, help: &'static str) -> Arg {
    let mut arg = Arg::new(name)
        .long(name)
        .global(true)
        .action(ArgAction::SetTrue)
        .help(help);
    if let Some(short) = short {
        arg = arg.short(short);
    }
    arg
}

pub fn command() -> Command {
    let cmd = with_global_args(
        Command::new("okf")
            .version(super::version())
            .about("OKFgraph Rust core")
            .arg(flag("json", None, "Emit the uniform JSON envelope"))
            .arg(flag("verbose", Some('v'), "Enable debug logging"))
            .arg(flag("quiet", Some('q'), "Suppress logging except errors"))
            .arg(
                Arg::new("log-file")
                    .long("log-file")
                    .global(true)
                    .default_value("")
                    .help("Write logs to a rotating file"),
            )
            .arg(flag("profile", None, "Profile the invocation")),
    );
    let mut cmd = cmd;
    for (name, help, args) in command_specs() {
        let mut sub = Command::new(name).about(help);
        for arg in args {
            sub = sub.arg(arg);
        }
        cmd = cmd.subcommand(sub);
    }
    cmd
}

type Spec = (&'static str, &'static str, Vec<Arg>);

fn text(name: &'static str) -> Arg {
    Arg::new(name).long(name).value_name("VALUE")
}

fn number(name: &'static str) -> Arg {
    Arg::new(name)
        .long(name)
        .value_parser(clap::value_parser!(i64))
}

fn decimal(name: &'static str) -> Arg {
    Arg::new(name)
        .long(name)
        .value_parser(clap::value_parser!(f64))
}

fn toggle(name: &'static str) -> Arg {
    Arg::new(name).long(name).action(ArgAction::SetTrue)
}

fn choices(name: &'static str, values: &'static [&'static str], default: &'static str) -> Arg {
    Arg::new(name)
        .long(name)
        .value_parser(clap::builder::PossibleValuesParser::new(
            values.iter().copied(),
        ))
        .default_value(default)
}

fn repeat(name: &'static str, value_name: &'static str) -> Arg {
    Arg::new(name)
        .long(name)
        .value_name(value_name)
        .action(ArgAction::Append)
}

fn command_specs() -> Vec<Spec> {
    vec![
        ("init", "Initialize database and schema", vec![]),
        (
            "model-info",
            "Show model cache status",
            vec![toggle("converters")],
        ),
        (
            "import",
            "Import OKF files (delta-aware)",
            vec![
                Arg::new("files").num_args(0..),
                toggle("all"),
                text("bundle-path"),
                number("batch-size"),
                choices("mode", &["text", "optional", "omni"], "text"),
                toggle("prune-missing"),
                toggle("force"),
                choices("rebuild", &["auto", "defer", "force"], "auto"),
            ],
        ),
        (
            "search",
            "Search concepts, chunks or images",
            vec![
                Arg::new("query").required(true),
                choices("target", &["concepts", "chunks", "images"], "concepts"),
                Arg::new("limit")
                    .long("limit")
                    .value_parser(clap::value_parser!(i64))
                    .default_value("10"),
                text("concept-type"),
                text("tags"),
                text("parent-id"),
                toggle("include-chunks"),
                Arg::new("max-chunks-per-doc")
                    .long("max-chunks-per-doc")
                    .value_parser(clap::value_parser!(i64))
                    .default_value("3"),
                toggle("expand"),
                Arg::new("context-hops")
                    .long("context-hops")
                    .value_parser(clap::value_parser!(i64))
                    .default_value("1"),
                toggle("hub-rerank"),
                Arg::new("hub-weight")
                    .long("hub-weight")
                    .value_parser(clap::value_parser!(f64))
                    .default_value("0.3"),
                choices("rank", &["none", "hub", "ppr", "cross"], "none"),
                choices("retrieval", &["hybrid", "vector", "keyword"], "hybrid"),
                number("efs"),
                toggle("dedupe"),
                toggle("rerank"),
                repeat("where", "KEY=VALUE"),
                text("since"),
                text("until"),
                text("exclude-tags"),
                text("link-kinds"),
                text("near"),
                number("hops"),
                Arg::new("offset")
                    .long("offset")
                    .value_parser(clap::value_parser!(i64))
                    .default_value("0"),
                decimal("recency"),
                decimal("recency-weight"),
            ],
        ),
        (
            "read",
            "Read a concept",
            vec![
                Arg::new("concept_id").required(true),
                choices(
                    "include",
                    &["body", "chunks", "document", "context"],
                    "body",
                ),
                text("output-path"),
                number("max-tokens"),
            ],
        ),
        (
            "traverse",
            "Traverse relationships",
            vec![
                Arg::new("start_id").default_value(""),
                choices(
                    "relationship",
                    &["CONTAINS", "LINKS_TO", "PART_OF", "INCLUDES_ASSET"],
                    "CONTAINS",
                ),
                choices("direction", &["OUTGOING", "INCOMING", "BOTH"], "OUTGOING"),
                Arg::new("depth")
                    .long("depth")
                    .value_parser(clap::value_parser!(i64))
                    .default_value("1"),
                text("node-type"),
                text("target"),
                Arg::new("max-path-length")
                    .long("max-path-length")
                    .value_parser(clap::value_parser!(i64))
                    .default_value("6"),
                text("link-kinds"),
            ],
        ),
        (
            "ingest",
            "Add content: markdown, PDF/Office, thoughts, images or BibTeX",
            vec![
                Arg::new("kind")
                    .long("kind")
                    .required(true)
                    .value_parser(["md", "pdf", "thoughts", "bib", "image"]),
                text("md-path"),
                text("bib-path"),
                Arg::new("pdf-path").long("pdf-path").num_args(1..),
                text("image-path"),
                text("caption"),
                text("thoughts"),
                text("topic"),
                text("concept-id"),
                text("title"),
                text("description"),
                text("tags"),
                Arg::new("auto-import")
                    .long("no-auto-import")
                    .action(ArgAction::SetFalse)
                    .default_value("true"),
                text("output-dir"),
                choices(
                    "routing-mode",
                    &["auto", "surgical", "always", "never"],
                    "auto",
                ),
                Arg::new("mode")
                    .long("mode")
                    .value_parser(["text", "optional", "omni"]),
                number("batch-size"),
                toggle("prune-missing"),
                toggle("force"),
                Arg::new("extract-images")
                    .long("no-extract-images")
                    .action(ArgAction::SetFalse)
                    .default_value("true"),
                number("render-dpi"),
                decimal("min-figure-area-pts"),
                toggle("no-append-unreferenced-images"),
                text("type"),
                repeat("extra", "KEY=VALUE"),
                toggle("materialize"),
                repeat("related", "ID"),
                text("folder"),
            ],
        ),
        (
            "export",
            "Export the bundle or one concept",
            vec![
                toggle("all"),
                Arg::new("output-dir").long("output-dir").required(true),
                text("concept-id"),
                text("concept-type"),
                text("tags"),
                text("directory-id"),
                choices("flavor", &["okf", "obsidian"], "okf"),
            ],
        ),
        (
            "diff",
            "Structural diff",
            vec![Arg::new("old"), Arg::new("new")],
        ),
        (
            "doctor",
            "Health scan with optional safe fix",
            vec![
                toggle("strict"),
                toggle("fix"),
                Arg::new("stale-days")
                    .long("stale-days")
                    .value_parser(clap::value_parser!(i64))
                    .default_value("365"),
            ],
        ),
        (
            "lint",
            "Validate bundle frontmatter and links",
            vec![Arg::new("dir")],
        ),
        (
            "produce",
            "Generate a bundle from a data source",
            vec![
                Arg::new("from_").long("from").required(true),
                text("source"),
                toggle("sync"),
                text("output-dir"),
                text("prefix"),
                toggle("overwrite"),
            ],
        ),
        ("shell", "Interactive REPL", vec![]),
        ("broken-links", "List broken links", vec![]),
        ("repair-links", "Repair broken links", vec![]),
        (
            "retitle-thoughts",
            "Retitle legacy thoughts by first sentence",
            vec![text("topic"), toggle("apply")],
        ),
        (
            "reindex",
            "Rebuild vector and FTS indexes",
            vec![toggle("if-dirty")],
        ),
        (
            "reembed",
            "Rebuild every vector",
            vec![
                toggle("dry-run"),
                choices("images", &["strict", "reembed", "demote"], "strict"),
            ],
        ),
        ("deleted-list", "List soft-deleted concepts", vec![]),
        (
            "deleted-recover",
            "Recover a soft-deleted concept",
            vec![Arg::new("concept_id").required(true)],
        ),
        (
            "delete",
            "Soft-delete a concept",
            vec![Arg::new("concept_id").required(true), toggle("remove-file")],
        ),
        (
            "deleted-purge",
            "Permanently delete expired soft-deleted concepts",
            vec![number("older-than")],
        ),
        (
            "detach",
            "End the mirror relationship",
            vec![text("bundle-path"), toggle("no-verify"), toggle("force")],
        ),
        (
            "update",
            "Edit a concept's frontmatter via its bundle file",
            vec![
                Arg::new("concept_id").required(true),
                text("title"),
                text("description"),
                text("type"),
                text("tags"),
                text("add-tags"),
                text("remove-tags"),
                repeat("extra", "KEY=VALUE"),
                repeat("unset", "KEY"),
            ],
        ),
        (
            "supersede",
            "Record NEW supersedes OLD",
            vec![
                Arg::new("old_id").required(true),
                Arg::new("new_id").required(true),
            ],
        ),
        (
            "serve",
            "Own the database and serve the HTTP op plane",
            vec![
                Arg::new("listen")
                    .long("listen")
                    .default_value("127.0.0.1:8765"),
                Arg::new("port")
                    .long("port")
                    .value_parser(clap::value_parser!(u16))
                    .conflicts_with("listen")
                    .help("Serve on 127.0.0.1:PORT; 0 picks a free port (the discovery file has the real URL)"),
                Arg::new("no_auth")
                    .long("no-auth")
                    .action(ArgAction::SetTrue)
                    .help("Serve without the bearer token (any local process can call every op)"),
                Arg::new("allow_remote")
                    .long("allow-remote")
                    .action(ArgAction::SetTrue)
                    .help("Allow a non-loopback --listen address and any Host header"),
                Arg::new("idle_exit")
                    .long("idle-exit")
                    .value_name("SECONDS")
                    .value_parser(clap::value_parser!(u64))
                    .help("Exit after SECONDS with no lease, no running job and no request"),
                Arg::new("mode")
                    .long("mode")
                    .value_name("MODE")
                    .value_parser(["full", "session"])
                    .default_value("full")
                    .help("Serve every op (full) or only the 37 session ops plus ping and status (session; no model is loaded)"),
            ],
        ),
        (
            "setup",
            "One-time setup tasks",
            vec![
                Arg::new("what")
                    .required(true)
                    .value_parser(["extensions", "skills"]),
                Arg::new("from_dir").long("from"),
                text("to"),
                repeat("skill", "NAME"),
                toggle("no-download"),
            ],
        ),
        (
            "settings",
            "Print the merged settings, or with --schema their JSON Schema",
            vec![Arg::new("schema")
                .long("schema")
                .action(ArgAction::SetTrue)
                .help("Print the settings JSON Schema (types, defaults, choices, env, flags, show_when)")],
        ),
        (
            "images",
            "List image assets attached to a concept",
            vec![Arg::new("concept_id").required(true)],
        ),
        (
            "image",
            "Fetch one image asset",
            vec![Arg::new("asset_id").required(true), text("output-path")],
        ),
    ]
}

pub fn run<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let let_args: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let matches = match command().try_get_matches_from(let_args.clone()) {
        Ok(m) => m,
        Err(err) => {
            // `okf --version --json` (OKF-10): clap answers `--version` with
            // its own display error and exit, so the JSON form is printed
            // here. Plain `okf --version` keeps clap's line — the parity and
            // wheel checks parse it.
            if matches!(err.kind(), clap::error::ErrorKind::DisplayVersion)
                && let_args.iter().any(|arg| arg.to_str() == Some("--json"))
            {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&crate::meta::ops::version_report())
                        .expect("json")
                );
                return 0;
            }
            let code = if err.use_stderr() { 2 } else { 0 };
            err.print().expect("clap output");
            return code;
        }
    };
    let (name, _) = match matches.subcommand() {
        Some(pair) => pair,
        None => {
            command().print_help().expect("help");
            return 0;
        }
    };
    let json = matches.get_flag("json");
    match execute(&matches, json, &let_args) {
        Ok((op, data)) => {
            if json {
                println!(
                    "{}",
                    Envelope::success(op, data).to_json_pretty().expect("json")
                );
            } else {
                render(data);
            }
            0
        }
        Err(mut err) => {
            let op = err.op.clone().unwrap_or_else(|| name.to_string());
            if err.code == "INTERNAL" {
                let argv: Vec<String> = let_args
                    .iter()
                    .map(|arg| arg.to_string_lossy().into_owned())
                    .collect();
                if let Some(path) = crate::util::crash::write_report(&err, name, &argv) {
                    let shown = path.to_string_lossy().into_owned();
                    err.remedy = Some(format!(
                        "this is a bug — full traceback: {shown}; report it with that file"
                    ));
                    err.fields
                        .insert("crash_report".into(), Value::String(shown));
                }
            }
            if json {
                println!(
                    "{}",
                    Envelope::failure(op, &err).to_json_pretty().expect("json")
                );
            }
            // A locked `serve` is one JSON line and a stable exit code, so a
            // daemon manager can discover the holder instead of retrying.
            if name == "serve" && err.code == "DB_LOCKED" {
                eprintln!("{}", crate::server::locked_line(&err));
                return crate::server::LOCKED_EXIT_CODE;
            }
            if !json {
                eprintln!("[ERROR] {}", err.titles());
            }
            err.exit_code()
        }
    }
}

/// The CLI either owns the router or borrows a live `okf serve` owner.
enum CliOpClient {
    Local(Box<Router>),
    /// A borrowed owner, and the lease (OKF-6) that keeps an `--idle-exit`
    /// owner up while this command runs. 0.17 owners have no leases.
    Remote(
        Arc<OpHttpClient>,
        #[allow(dead_code)] Option<crate::client::blocking::LeaseGuard>,
    ),
}

impl CliOpClient {
    fn local(&self) -> Option<&Router> {
        match self {
            Self::Local(router) => Some(router.as_ref()),
            Self::Remote(..) => None,
        }
    }
}

impl OpClient for CliOpClient {
    fn call(&self, op: &str, params: &Map<String, Value>) -> Result<Value> {
        match self {
            Self::Local(router) => router.call(op, params),
            Self::Remote(client, _) => client.call(op, params),
        }
    }
}

fn execute(matches: &ArgMatches, json: bool, argv: &[OsString]) -> Result<(&'static str, Value)> {
    let (name, sub) = matches
        .subcommand()
        .ok_or_else(|| OkfError::new("BAD_VALUE", "a command is required"))?;
    // The schema needs no configuration, so a broken one cannot hide it.
    if name == "settings" && sub.get_flag("schema") {
        return Ok(("settings", crate::settings::schema::schema()));
    }
    let settings = settings_from(matches)?;
    if name == "settings" {
        return Ok(("settings", settings.to_value()));
    }

    if name == "init" {
        let warnings = Router::init(&settings.db_path, settings.embedding_dim)?;
        return Ok((
            "init",
            json!({"db_path": settings.db_path, "warnings": warnings}),
        ));
    }
    if name == "serve" {
        let listen = match sub.get_one::<u16>("port") {
            Some(port) => format!("127.0.0.1:{port}"),
            None => sub
                .get_one::<String>("listen")
                .cloned()
                .unwrap_or_else(|| "127.0.0.1:8765".into()),
        };
        let mode = sub
            .get_one::<String>("mode")
            .map(String::as_str)
            .and_then(crate::server::ServerMode::parse)
            .unwrap_or(crate::server::ServerMode::Full);
        let options = crate::server::ServeOptions {
            listen,
            auth: !sub.get_flag("no_auth"),
            allow_remote: sub.get_flag("allow_remote"),
            idle_exit: sub
                .get_one::<u64>("idle_exit")
                .map(|secs| Duration::from_secs(*secs)),
            mode,
        };
        let discovery = crate::server::serve_with(&settings, &options)?;
        return Ok((
            "serve",
            json!({"discovery": discovery.to_string_lossy(), "db_path": settings.db_path}),
        ));
    }
    if name == "model-info" {
        return Ok((
            "model_info",
            local::model_info(&settings, sub.get_flag("converters"))?,
        ));
    }
    if name == "lint" {
        let dir = sub
            .get_one::<String>("dir")
            .map(String::as_str)
            .unwrap_or(".");
        return Ok(("lint", crate::diagnostics::lint(dir, &settings)?));
    }
    if name == "setup" {
        let what = sub
            .get_one::<String>("what")
            .map(String::as_str)
            .unwrap_or("extensions");
        let skills = sub
            .get_many::<String>("skill")
            .map(|values| values.cloned().collect());
        let data = if what == "skills" {
            if sub.get_one::<String>("from_dir").is_some() || sub.get_flag("no-download") {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    "--from/--no-download are for 'setup extensions'",
                )
                .op("setup_skills"));
            }
            local::setup_skills(sub.get_one::<String>("to").map(String::as_str), skills)?
        } else {
            if skills.is_some() {
                return Err(OkfError::new("BAD_VALUE", "--skill is for 'setup skills'")
                    .op("setup_extensions"));
            }
            local::setup_extensions(
                sub.get_one::<String>("to").map(String::as_str),
                sub.get_one::<String>("from_dir").map(String::as_str),
                !sub.get_flag("no-download"),
            )?
        };
        let op = if what == "skills" {
            "setup_skills"
        } else {
            "setup_extensions"
        };
        return Ok((op, data));
    }
    if name == "diff" && sub.get_one::<String>("new").is_some() {
        let old = sub
            .get_one::<String>("old")
            .map(String::as_str)
            .unwrap_or_default();
        let new = sub
            .get_one::<String>("new")
            .map(String::as_str)
            .unwrap_or_default();
        let report = crate::diagnostics::diff_dirs(old, new, &settings)?;
        return diff_result(report);
    }
    if name == "produce" && !sub.get_flag("sync") {
        let source = sub
            .get_one::<String>("source")
            .map(String::as_str)
            .ok_or_else(|| {
                OkfError::new("MISSING_PARAM", "produce needs --source (or --sync)")
                    .op("produce")
                    .field("source", Value::Null)
            })?;
        let from = sub.get_one::<String>("from_").expect("required").as_str();
        let output = sub
            .get_one::<String>("output-dir")
            .map(String::as_str)
            .or(settings.bundle_root.as_deref())
            .unwrap_or(".");
        let bundle = crate::producers::run(
            from,
            Some(source),
            std::path::Path::new(output),
            sub.get_one::<String>("prefix").map(String::as_str),
            sub.get_flag("overwrite"),
            None,
            "produce",
        )?;
        let root = bundle.root.join(&bundle.prefix);
        let lint = crate::diagnostics::lint(output, &settings)?;
        return Ok((
            "produce",
            json!({
                "producer": bundle.producer,
                "files": bundle.files,
                "root": crate::producers::native(&root),
                "prefix": bundle.prefix,
                "lint": lint,
            }),
        ));
    }
    if name == "shell" {
        shell(&settings, argv)?;
        return Ok(("shell", Value::Null));
    }

    // Python 0.15's CLI routes every op through a live `okf serve` owner so a
    // second process never opens the same Ladybug file. `OKFGRAPH_NO_SERVER=1`
    // opts out (useful for testing the direct path).
    let discovered = if std::env::var("OKFGRAPH_NO_SERVER").as_deref() != Ok("1") {
        crate::server::client::connect(
            &settings.db_path,
            Duration::from_secs(2),
            Duration::from_secs(600),
        )
    } else {
        None
    };
    let router = match discovered {
        Some(client) => {
            let client = Arc::new(client);
            let lease = client.lease("okf-cli").ok();
            CliOpClient::Remote(client, lease)
        }
        None => CliOpClient::Local(Box::new(Router::open(&settings)?)),
    };
    match name {
        "import" => import_cmd(&router, &settings, sub),
        "ingest" => ingest_cmd(&router, &settings, sub),
        "search" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "query");
            put_str(&mut params, sub, "target");
            put_i64(&mut params, sub, "limit");
            put_str(&mut params, sub, "concept-type");
            put_csv(&mut params, sub, "tags");
            put_str(&mut params, sub, "parent-id");
            put_bool(&mut params, sub, "include-chunks");
            put_i64(&mut params, sub, "max-chunks-per-doc");
            put_bool(&mut params, sub, "expand");
            put_i64(&mut params, sub, "context-hops");
            put_bool(&mut params, sub, "hub-rerank");
            put_f64(&mut params, sub, "hub-weight");
            put_str(&mut params, sub, "rank");
            put_str(&mut params, sub, "retrieval");
            put_i64(&mut params, sub, "efs");
            put_bool(&mut params, sub, "dedupe");
            put_bool(&mut params, sub, "rerank");
            put_kv(&mut params, sub, "where")?;
            put_str(&mut params, sub, "since");
            put_str(&mut params, sub, "until");
            if let Some(value) = sub.get_one::<String>("exclude-tags") {
                params.insert("exclude_tags".into(), csv_array(value));
            }
            put_csv(&mut params, sub, "link-kinds");
            if let Some(value) = sub.get_one::<String>("near") {
                params.insert("near_id".into(), Value::String(value.clone()));
            }
            put_i64(&mut params, sub, "hops");
            put_i64(&mut params, sub, "offset");
            put_f64(&mut params, sub, "recency");
            put_f64(&mut params, sub, "recency-weight");
            Ok(("search", router.call("search", &params)?))
        }
        "read" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "concept_id");
            put_str(&mut params, sub, "include");
            put_i64(&mut params, sub, "max-tokens");
            let data = router.call("read", &params)?;
            if !json {
                if let Some(path) = sub.get_one::<String>("output-path") {
                    let include = sub
                        .get_one::<String>("include")
                        .map(String::as_str)
                        .unwrap_or("body");
                    if include != "document" || params.contains_key("max_tokens") {
                        return Err(OkfError::new(
                            "BAD_VALUE",
                            "--output-path only applies to --include document",
                        )
                        .op("read")
                        .field("include", Value::String(include.into())));
                    }
                    let markdown =
                        data.get("markdown")
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                OkfError::new("BAD_VALUE", "document read has no markdown")
                                    .op("read")
                            })?;
                    std::fs::write(path, markdown)
                        .map_err(|err| OkfError::internal(err.to_string(), "std::fs::write"))?;
                }
            }
            Ok(("read", data))
        }
        "traverse" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "start_id");
            put_str(&mut params, sub, "relationship");
            put_str(&mut params, sub, "direction");
            put_i64(&mut params, sub, "depth");
            put_str(&mut params, sub, "node-type");
            put_str(&mut params, sub, "target");
            put_i64(&mut params, sub, "max-path-length");
            put_csv(&mut params, sub, "link-kinds");
            Ok(("traverse", router.call("traverse", &params)?))
        }
        "export" => {
            if sub.get_flag("all") && sub.get_one::<String>("concept-id").is_some() {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    "export takes --all or --concept-id, not both",
                )
                .op("export_bundle"));
            }
            let mut params = Map::new();
            put_str(&mut params, sub, "output-dir");
            put_str(&mut params, sub, "flavor");
            let (op, data) = if sub.get_flag("all") {
                put_str(&mut params, sub, "directory-id");
                put_str(&mut params, sub, "concept-type");
                put_csv(&mut params, sub, "tags");
                ("export_bundle", router.call("export_bundle", &params)?)
            } else {
                let concept_id = sub.get_one::<String>("concept-id").ok_or_else(|| {
                    OkfError::new("MISSING_PARAM", "export needs --all or --concept-id ID")
                        .op("export_concept")
                })?;
                let ignored = [
                    ("--directory-id", "directory-id"),
                    ("--concept-type", "concept-type"),
                    ("--tags", "tags"),
                ]
                .into_iter()
                .filter_map(|(label, key)| sub.get_one::<String>(key).map(|_| label.to_string()))
                .collect::<Vec<_>>();
                if !ignored.is_empty() {
                    return Err(OkfError::new(
                        "BAD_VALUE",
                        format!("single-concept export ignores: {}", ignored.join(", ")),
                    )
                    .op("export_concept")
                    .field("ignored", json!(ignored))
                    .remedy("filters apply to --all only"));
                }
                params.insert("concept_id".into(), Value::String(concept_id.clone()));
                ("export_concept", router.call("export_concept", &params)?)
            };
            Ok((op, data))
        }
        "images" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "concept_id");
            Ok(("list_images", router.call("list_images", &params)?))
        }
        "image" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "asset_id");
            let data = router.call("get_image", &params)?;
            if !json {
                if let Some(path) = sub.get_one::<String>("output-path") {
                    let encoded = data.get("data").and_then(Value::as_str).ok_or_else(|| {
                        let asset = sub.get_one::<String>("asset_id").expect("required");
                        OkfError::new(
                            "UNKNOWN_ASSET",
                            format!("image asset '{asset}' has no stored bytes"),
                        )
                        .op("get_image")
                        .field("asset_id", Value::String(asset.clone()))
                    })?;
                    use base64::Engine;
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(encoded)
                        .map_err(|err| OkfError::internal(err.to_string(), "base64"))?;
                    std::fs::write(path, bytes)
                        .map_err(|err| OkfError::internal(err.to_string(), "std::fs::write"))?;
                }
            }
            Ok(("get_image", data))
        }
        "broken-links" => Ok((
            "list_broken_links",
            router.call("list_broken_links", &Map::new())?,
        )),
        "repair-links" => Ok(("repair_links", router.call("repair_links", &Map::new())?)),
        "retitle-thoughts" => {
            let local = router.local().ok_or_else(|| {
                OkfError::new(
                    "CONFIG_INVALID",
                    "retitle-thoughts needs the local graph; it is not a server op",
                )
                .op("retitle_thoughts")
            })?;
            Ok((
                "retitle_thoughts",
                local.retitle_thoughts(
                    sub.get_one::<String>("topic").map(String::as_str),
                    sub.get_flag("apply"),
                )?,
            ))
        }
        "diff" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "old");
            put_str(&mut params, sub, "new");
            match router.call("diff", &params) {
                Ok(report) => diff_result(report),
                Err(err) => Err(err),
            }
        }
        "doctor" => {
            let mut params = Map::new();
            put_i64(&mut params, sub, "stale-days");
            put_bool(&mut params, sub, "fix");
            put_bool(&mut params, sub, "strict");
            if let Some(cache) = settings.cache_dir.as_deref() {
                params.insert("cache_dir".into(), Value::String(cache.into()));
            }
            Ok(("doctor", router.call("doctor", &params)?))
        }
        "produce" | "sync" => {
            let mut params = Map::new();
            let op = if sub.get_flag("sync") {
                "sync"
            } else {
                "produce"
            };
            // `--from` names the producer: `producer` for sync,
            // `source_type` for produce.
            if let Some(from) = sub.get_one::<String>("from_") {
                let key = if op == "sync" {
                    "producer"
                } else {
                    "source_type"
                };
                params.insert(key.into(), Value::String(from.clone()));
            }
            put_str(&mut params, sub, "source");
            if op == "sync" && params.contains_key("source") {
                let source = params.remove("source").expect("checked");
                params.insert("source".into(), source);
            } else if params.contains_key("source") {
                let source = params.remove("source").expect("checked");
                params.insert("source_path".into(), source);
            }
            put_str(&mut params, sub, "output-dir");
            put_str(&mut params, sub, "prefix");
            put_bool(&mut params, sub, "overwrite");
            Ok((op, router.call(op, &params)?))
        }
        "reindex" => {
            let mut params = Map::new();
            put_bool(&mut params, sub, "if-dirty");
            Ok(("reindex", router.call("reindex", &params)?))
        }
        "reembed" => {
            let mut params = Map::new();
            put_bool(&mut params, sub, "dry-run");
            put_str(&mut params, sub, "images");
            Ok(("reembed", router.call("reembed", &params)?))
        }
        "deleted-list" => Ok(("list_deleted", router.call("list_deleted", &Map::new())?)),
        "deleted-recover" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "concept_id");
            Ok(("recover_deleted", router.call("recover_deleted", &params)?))
        }
        "delete" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "concept_id");
            put_bool(&mut params, sub, "remove-file");
            Ok(("delete", router.call("delete", &params)?))
        }
        "deleted-purge" => {
            let mut params = Map::new();
            put_i64(&mut params, sub, "older-than");
            Ok(("purge_deleted", router.call("purge_deleted", &params)?))
        }
        "detach" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "bundle-path");
            if sub.get_flag("no-verify") {
                params.insert("verify".into(), Value::Bool(false));
            }
            put_bool(&mut params, sub, "force");
            Ok(("detach", router.call("detach", &params)?))
        }
        "update" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "concept_id");
            for key in [
                "title",
                "description",
                "type",
                "tags",
                "add-tags",
                "remove-tags",
            ] {
                put_str(&mut params, sub, key);
            }
            let mut extra = kv_pairs(sub, "extra", "--extra")?;
            for key in sub
                .get_many::<String>("unset")
                .map(|v| v.cloned().collect::<Vec<_>>())
                .unwrap_or_default()
            {
                extra.insert(key, Value::Null);
            }
            if !extra.is_empty() {
                params.insert("extra".into(), Value::Object(extra));
            }
            Ok(("update", router.call("update", &params)?))
        }
        "supersede" => {
            let mut params = Map::new();
            put_str(&mut params, sub, "old_id");
            put_str(&mut params, sub, "new_id");
            Ok(("supersede", router.call("supersede", &params)?))
        }
        _ => Err(OkfError::new(
            "BAD_VALUE",
            format!("unknown command: {name}"),
        )),
    }
}

fn diff_result(report: Value) -> Result<(&'static str, Value)> {
    match report.get("identical").and_then(Value::as_bool) {
        Some(false) => Err(OkfError::outcome(
            "DIFF_DIFFERENT",
            "structures differ (report in data)",
            report,
        )
        .op("diff")),
        _ => Ok(("diff", report)),
    }
}

fn import_cmd(
    router: &dyn OpClient,
    settings: &Settings,
    sub: &ArgMatches,
) -> Result<(&'static str, Value)> {
    let mode = sub
        .get_one::<String>("mode")
        .map(String::as_str)
        .unwrap_or(&settings.mode);
    let mut files: Vec<String> = sub
        .get_many::<String>("files")
        .map(|values| values.cloned().collect())
        .unwrap_or_default();
    let all = sub.get_flag("all");
    if all && !files.is_empty() {
        return Err(OkfError::new(
            "BAD_VALUE",
            "import --all takes no FILES (use --bundle-path DIR to pin one tree)",
        )
        .op("import_bundle")
        .field("files", json!(files)));
    }
    let rebuild = sub
        .get_one::<String>("rebuild")
        .map(String::as_str)
        .unwrap_or("auto");
    if !matches!(rebuild, "auto" | "defer" | "force") {
        return Err(OkfError::new(
            "BAD_VALUE",
            format!("rebuild must be 'auto', 'defer' or 'force', got '{rebuild}'"),
        )
        .op("import_file")
        .field("rebuild", json!(rebuild)));
    }
    let mut params = Map::new();
    put_i64(&mut params, sub, "batch-size");
    params.insert("mode".into(), Value::String(mode.into()));
    params.insert("rebuild".into(), Value::String(rebuild.into()));
    put_bool(&mut params, sub, "prune-missing");
    put_bool(&mut params, sub, "force");
    if all {
        put_str(&mut params, sub, "bundle-path");
        return Ok(("import_bundle", router.call("import_bundle", &params)?));
    }
    if files.is_empty() {
        return Err(
            OkfError::new("MISSING_PARAM", "import needs FILES or --all").op("import_file"),
        );
    }
    // Positional files use --bundle-path as Python's explicit identity root.
    if let Some(value) = sub.get_one::<String>("bundle-path") {
        params.insert("identity_root".into(), Value::String(value.clone()));
    }
    if sub.get_flag("prune-missing") {
        return Err(
            OkfError::new("BAD_VALUE", "--prune-missing only applies with --all")
                .op("import_file")
                .field("flag", Value::String("--prune-missing".into())),
        );
    }
    let missing: Vec<String> = files
        .iter()
        .filter(|path| !std::path::Path::new(path).is_file())
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(OkfError::new(
            "FILE_NOT_FOUND",
            format!("file(s) not found: {}", missing.join(", ")),
        )
        .op("import_file")
        .field("files", json!(missing)));
    }
    if files.len() > 1 {
        params.insert(
            "paths".into(),
            Value::Array(files.into_iter().map(Value::String).collect()),
        );
        return Ok(("import_files", router.call("import_files", &params)?));
    }
    params.insert("file_path".into(), Value::String(files.remove(0)));
    let data = router.call("import_file", &params)?;
    Ok(("import_file", json!([data])))
}

const PDF_EXTENSIONS: &[&str] = &["pdf", "docx", "xlsx", "pptx", "doc", "xls", "ppt"];

fn is_convertible_pdf(path: &std::path::Path) -> bool {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    path.is_file()
        && !name.starts_with("~$")
        && !name.starts_with('.')
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| {
                PDF_EXTENSIONS
                    .iter()
                    .any(|value| value.eq_ignore_ascii_case(ext))
            })
}

fn sorted_convertible(
    paths: impl IntoIterator<Item = std::path::PathBuf>,
) -> Vec<std::path::PathBuf> {
    let mut paths: Vec<_> = paths
        .into_iter()
        .filter(|path| is_convertible_pdf(path))
        .collect();
    paths.sort_by_key(|path| {
        path.file_name()
            .map(|value| value.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    });
    paths
}

fn pdf_path_not_found(
    message: String,
    field: &str,
    shown: String,
    remedy: &'static str,
) -> OkfError {
    OkfError::new("FILE_NOT_FOUND", message)
        .op("ingest")
        .field(field, Value::String(shown))
        .field("extensions", json!(PDF_EXTENSIONS))
        .remedy(remedy)
}

/// Python 0.15 expands directories and literal `*?` patterns inside the CLI
/// so PowerShell's unexpanded globs still work. Literal paths are passed
/// through untouched: bobine's own refusal is the better error.
fn expand_pdf_paths(raw: &[String]) -> Result<Vec<String>> {
    let mut expanded = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut add = |shown: String| {
        let key = std::fs::canonicalize(&shown)
            .or_else(|_| std::path::absolute(&shown))
            .unwrap_or_else(|_| std::path::PathBuf::from(&shown))
            .to_string_lossy()
            .to_lowercase();
        if seen.insert(key) {
            expanded.push(shown);
        }
    };
    for text in raw {
        let path = std::path::Path::new(text);
        if path.is_dir() {
            let entries = std::fs::read_dir(path)
                .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))?
                .flatten()
                .map(|entry| entry.path());
            let matches = sorted_convertible(entries);
            if matches.is_empty() {
                return Err(pdf_path_not_found(
                    format!("no convertible files in folder: {text}"),
                    "path",
                    text.clone(),
                    "pass a PDF/Office file, a folder that contains one, or a pattern such as 'dir/*.pdf'",
                ));
            }
            for item in matches {
                add(item.to_string_lossy().into_owned());
            }
        } else if text.contains('*') || text.contains('?') {
            // A `[` is a literal character in Python's CLI glob grammar.
            let pattern = text.replace('[', "[[]");
            let matches = sorted_convertible(
                glob::glob(&pattern)
                    .map_err(|err| OkfError::new("BAD_VALUE", format!("bad PDF pattern: {err}")))?
                    .filter_map(std::result::Result::ok),
            );
            if matches.is_empty() {
                return Err(pdf_path_not_found(
                    format!("no convertible files match: {text}"),
                    "pattern",
                    text.clone(),
                    "check the pattern, or pass the files directly",
                ));
            }
            for item in matches {
                add(item.to_string_lossy().into_owned());
            }
        } else {
            add(text.clone());
        }
    }
    Ok(expanded)
}

fn ingest_many_pdfs(
    router: &dyn OpClient,
    base: &Map<String, Value>,
    paths: &[String],
) -> Result<(&'static str, Value)> {
    let mut files = Vec::new();
    let mut first_error = None;
    for path in paths {
        let mut params = base.clone();
        params.insert("pdf_path".into(), Value::String(path.clone()));
        match router.call("ingest", &params) {
            Ok(result) => files.push(json!({
                "pdf_path": path,
                "ok": true,
                "result": result,
            })),
            Err(err) => {
                files.push(json!({
                    "pdf_path": path,
                    "ok": false,
                    "error": err.envelope_body(),
                }));
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
    }
    let data = json!({ "files": files });
    match first_error {
        Some(mut err) => {
            err.data = Some(data);
            Err(err)
        }
        None => Ok(("ingest", data)),
    }
}

fn ingest_cmd(
    router: &dyn OpClient,
    settings: &Settings,
    sub: &ArgMatches,
) -> Result<(&'static str, Value)> {
    let mut params = Map::new();
    put_str(&mut params, sub, "kind");
    for key in [
        "md-path",
        "bib-path",
        "image-path",
        "caption",
        "thoughts",
        "topic",
        "concept-id",
        "title",
        "description",
        "type",
        "output-dir",
        "routing-mode",
        "folder",
    ] {
        put_str(&mut params, sub, key);
    }
    let pdf_paths: Vec<String> = sub
        .get_many::<String>("pdf-path")
        .map(|values| values.cloned().collect())
        .unwrap_or_default();
    let expanded = if sub.get_one::<String>("kind").map(String::as_str) == Some("pdf")
        && !pdf_paths.is_empty()
    {
        expand_pdf_paths(&pdf_paths)?
    } else {
        pdf_paths.clone()
    };
    put_csv(&mut params, sub, "tags");
    if let Some(values) = sub.get_many::<String>("related") {
        params.insert(
            "related".into(),
            Value::Array(values.cloned().map(Value::String).collect()),
        );
    }
    let extra = kv_pairs(sub, "extra", "--extra")?;
    if !extra.is_empty() {
        params.insert("extra".into(), Value::Object(extra));
    }
    params.insert(
        "mode".into(),
        Value::String(
            sub.get_one::<String>("mode")
                .map(String::as_str)
                .unwrap_or(&settings.mode)
                .into(),
        ),
    );
    params.insert(
        "auto_import".into(),
        Value::Bool(sub.get_flag("auto-import")),
    );
    params.insert(
        "extract_images".into(),
        Value::Bool(sub.get_flag("extract-images")),
    );
    put_i64(&mut params, sub, "render-dpi");
    put_f64(&mut params, sub, "min-figure-area-pts");
    if sub.get_flag("no-append-unreferenced-images") {
        params.insert("append_unreferenced_images".into(), Value::Bool(false));
    }
    put_i64(&mut params, sub, "batch-size");
    put_bool(&mut params, sub, "prune-missing");
    put_bool(&mut params, sub, "force");
    put_bool(&mut params, sub, "materialize");
    if sub.get_one::<String>("kind").map(String::as_str) == Some("pdf") {
        if expanded.len() > 1 {
            return ingest_many_pdfs(router, &params, &expanded);
        }
        if let Some(path) = expanded.first() {
            params.insert("pdf_path".into(), Value::String(path.clone()));
        }
    }
    Ok(("ingest", router.call("ingest", &params)?))
}

fn diff_params_key(name: &str) -> String {
    match name {
        "batch-size" => "batch_size",
        "prune-missing" => "prune_missing",
        "node-type" => "node_type",
        "max-path-length" => "max_path_length",
        "link-kinds" => "link_kinds",
        "include-chunks" => "include_chunks",
        "max-chunks-per-doc" => "max_chunks_per_doc",
        "context-hops" => "context_hops",
        "hub-rerank" => "hub_rerank",
        "hub-weight" => "hub_weight",
        "recency-weight" => "recency_weight",
        "if-dirty" => "if_dirty",
        "dry-run" => "dry_run",
        "remove-file" => "remove_file",
        "older-than" => "older_than",
        "no-verify" => "no_verify",
        "stale-days" => "stale_days",
        "add-tags" => "add_tags",
        "remove-tags" => "remove_tags",
        "bundle-path" => "bundle_path",
        "md-path" => "md_path",
        "bib-path" => "bib_path",
        "pdf-path" => "pdf_path",
        "image-path" => "image_path",
        "concept-id" => "concept_id",
        "output-dir" => "output_dir",
        "routing-mode" => "routing_mode",
        "render-dpi" => "render_dpi",
        "min-figure-area-pts" => "min_figure_area_pts",
        "output-path" => "output_path",
        "source" => "source",
        "from_" => "from",
        other => other,
    }
    .to_string()
}

fn put_str(params: &mut Map<String, Value>, matches: &ArgMatches, name: &str) {
    if let Some(value) = matches.get_one::<String>(name) {
        params.insert(diff_params_key(name), Value::String(value.clone()));
    }
}

fn put_bool(params: &mut Map<String, Value>, matches: &ArgMatches, name: &str) {
    if matches.try_get_one::<bool>(name).ok().flatten().copied() == Some(true) {
        params.insert(diff_params_key(name), Value::Bool(true));
    }
}

fn put_i64(params: &mut Map<String, Value>, matches: &ArgMatches, name: &str) {
    if let Some(value) = matches.try_get_one::<i64>(name).ok().flatten().copied() {
        params.insert(diff_params_key(name), Value::from(value));
    }
}

fn put_f64(params: &mut Map<String, Value>, matches: &ArgMatches, name: &str) {
    if let Some(value) = matches.try_get_one::<f64>(name).ok().flatten().copied() {
        params.insert(
            diff_params_key(name),
            serde_json::Number::from_f64(value)
                .map(Value::Number)
                .unwrap_or(Value::Null),
        );
    }
}

fn put_csv(params: &mut Map<String, Value>, matches: &ArgMatches, name: &str) {
    if let Some(value) = matches.get_one::<String>(name) {
        params.insert(diff_params_key(name), csv_array(value));
    }
}

fn csv_array(value: &str) -> Value {
    Value::Array(
        value
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(|item| Value::String(item.into()))
            .collect(),
    )
}

fn kv_pairs(matches: &ArgMatches, name: &str, flag: &str) -> Result<Map<String, Value>> {
    let mut out = Map::new();
    for item in matches
        .get_many::<String>(name)
        .map(|values| values.cloned().collect::<Vec<_>>())
        .unwrap_or_default()
    {
        let (key, value) = item.split_once('=').ok_or_else(|| {
            OkfError::new(
                "BAD_VALUE",
                format!("{flag} must be KEY=VALUE, got '{item}'"),
            )
            .field(flag, Value::String(item.clone()))
        })?;
        if key.is_empty() {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!("{flag} must be KEY=VALUE, got '{item}'"),
            )
            .field(flag, Value::String(item)));
        }
        out.insert(key.into(), Value::String(value.into()));
    }
    Ok(out)
}

fn put_kv(params: &mut Map<String, Value>, matches: &ArgMatches, name: &str) -> Result<()> {
    let value = kv_pairs(matches, name, &format!("--{name}"))?;
    if !value.is_empty() {
        params.insert(name.into(), Value::Object(value));
    }
    Ok(())
}

fn shell(settings: &Settings, argv: &[OsString]) -> Result<()> {
    use std::io::BufRead;
    println!(
        "OKF Interactive Shell\ntype 'help' for commands, 'quit' to exit (http ops via okf serve)"
    );
    let prefix: Vec<OsString> = argv
        .iter()
        .take_while(|arg| arg.to_string_lossy() != "shell")
        .cloned()
        .collect();
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(line) => line.trim().to_string(),
            Err(_) => break,
        };
        if line.is_empty() {
            continue;
        }
        if matches!(line.as_str(), "quit" | "exit") {
            break;
        }
        if line == "help" {
            println!("import, search, read, traverse, images, delete, model-info, broken-links, repair-links, quit");
            continue;
        }
        let tokens: Vec<String> = line.split_whitespace().map(str::to_string).collect();
        let mut args = prefix.clone();
        args.extend(tokens.iter().map(OsString::from));
        let _ = super::cli::run(args);
        // The DB owner is per command; keep the shell usable even when one
        // line fails. Settings are resolved again from the same global flags.
        let _ = settings;
    }
    Ok(())
}

pub fn settings_from(matches: &ArgMatches) -> Result<Settings> {
    let fallback = if matches.subcommand_name() == Some("serve") {
        db_parent_fallback(&cli_signal(matches))
    } else {
        ".".to_string()
    };
    settings_from_with(matches, &[], &fallback)
}

/// `okf-mcp` has no CWD contract: some layer must pin `db_path` explicitly,
/// and its bundle defaults live beside the database.
pub fn settings_from_mcp(matches: &ArgMatches) -> Result<Settings> {
    let cli = cli_signal(matches);
    let fallback = db_parent_fallback(&cli);
    settings_from_with(matches, &["db_path"], &fallback)
}

fn db_parent_fallback(cli: &Map<String, Value>) -> String {
    cli.get("db_path")
        .and_then(Value::as_str)
        .map(|path| {
            std::path::Path::new(path)
                .parent()
                .and_then(|parent| parent.to_str())
                .filter(|parent| !parent.is_empty())
                .unwrap_or(".")
                .to_string()
        })
        .unwrap_or_else(|| ".".to_string())
}

/// Collect only the settings flags actually present on the command line,
/// using the generated table's canonical names (the Python `cli_signal`
/// contract). `--root` is deliberately left as raw `ALIAS=PATH` strings for
/// `Settings::from_map` to normalize.
fn cli_signal(matches: &ArgMatches) -> Map<String, Value> {
    let mut map = Map::new();
    for def in SETTINGS {
        if !def.cli {
            continue;
        }
        let dest = def.dest_name();
        let value = match def.kind {
            SettingKind::Bool => {
                if !matches.get_flag(&dest) {
                    continue;
                }
                Value::Bool(!def.invert)
            }
            SettingKind::Int => match matches.get_one::<i64>(&dest) {
                Some(v) => Value::from(*v),
                None => continue,
            },
            SettingKind::Float => match matches.get_one::<f64>(&dest) {
                Some(v) => json!(v),
                None => continue,
            },
            SettingKind::Str | SettingKind::Csv => match matches.get_one::<String>(&dest) {
                Some(v) => Value::String(v.clone()),
                None => continue,
            },
        };
        let name = row(def.name).expect("table row").name;
        map.insert(name.to_string(), value);
    }
    if let Some(roots) = matches.get_many::<String>("root") {
        map.insert(
            "roots".into(),
            Value::Array(roots.cloned().map(Value::String).collect()),
        );
    }
    map
}

fn settings_from_with(
    matches: &ArgMatches,
    require: &[&str],
    bundle_fallback: &str,
) -> Result<Settings> {
    let cli = cli_signal(matches);
    let file = match matches
        .try_get_one::<String>("settings-file")
        .ok()
        .flatten()
    {
        Some(source) => crate::settings::read_settings_file(source)?,
        None => Map::new(),
    };
    let toml_root = cli
        .get("bundle_root")
        .or_else(|| file.get("bundle_root"))
        .and_then(Value::as_str)
        .unwrap_or(".");
    let environ = std::collections::BTreeMap::from_iter(std::env::vars());
    let mut settings = Settings::load_with_file(Some(toml_root), &file, &cli, &environ, require)?;
    settings.bundle_root = Some(settings.default_bundle_root(bundle_fallback));
    Ok(settings)
}

fn render(data: Value) {
    match data {
        Value::Array(items) => {
            for item in items {
                println!("{}", serde_json::to_string(&item).expect("json"));
            }
        }
        Value::Object(_) => println!("{}", serde_json::to_string_pretty(&data).expect("json")),
        Value::Null => {}
        other => println!("{other}"),
    }
}

fn leak(value: String) -> &'static str {
    Box::leak(value.into_boxed_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_tree_has_all_29_verbs() {
        let cmd = command();
        let actual: Vec<String> = cmd
            .get_subcommands()
            .map(|sub| sub.get_name().to_string())
            .collect();
        let mut actual = actual;
        let mut expected = COMMANDS
            .iter()
            .chain(RUST_COMMANDS)
            .map(|name| name.to_string())
            .collect::<Vec<_>>();
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected);
    }

    #[test]
    fn kv_pairs_rejects_malformed_items() {
        let matches = command()
            .try_get_matches_from(["okf", "update", "alpha", "--extra", "oops"])
            .unwrap();
        let sub = matches.subcommand().unwrap().1;
        let err = kv_pairs(sub, "extra", "--extra").unwrap_err();
        assert_eq!(err.code, "BAD_VALUE");
    }

    #[test]
    fn pdf_paths_expand_folders_patterns_and_dedupe() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("docs");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("b.PDF"), b"b").unwrap();
        std::fs::write(dir.join("a.pdf"), b"a").unwrap();
        std::fs::write(dir.join("notes.txt"), b"n").unwrap();
        let folder = dir.to_string_lossy().into_owned();
        let expanded = expand_pdf_paths(std::slice::from_ref(&folder)).unwrap();
        assert_eq!(expanded.len(), 2);
        assert!(expanded[0].to_lowercase().ends_with("a.pdf"));

        let pattern = format!("{}/b.*", folder);
        let expanded = expand_pdf_paths(&[
            format!("{}/a.pdf", folder),
            pattern,
            format!("{}/a.pdf", folder),
        ])
        .unwrap();
        assert_eq!(expanded.len(), 2, "{expanded:?}");

        let err = expand_pdf_paths(&[format!("{}/missing-*.pdf", folder)]).unwrap_err();
        assert_eq!(err.code, "FILE_NOT_FOUND");
        assert_eq!(
            err.fields["pattern"],
            json!(format!("{}/missing-*.pdf", folder))
        );
    }

    struct RecordingClient {
        calls: std::sync::Mutex<Vec<String>>,
    }

    impl OpClient for RecordingClient {
        fn call(&self, op: &str, params: &Map<String, Value>) -> Result<Value> {
            assert_eq!(op, "ingest");
            let path = params["pdf_path"].as_str().unwrap().to_string();
            self.calls.lock().unwrap().push(path.clone());
            if path.ends_with("bad.pdf") {
                return Err(OkfError::new("CONVERSION_FAILED", "bad PDF"));
            }
            Ok(json!({ "page_count": 1 }))
        }
    }

    #[test]
    fn multiple_pdf_batch_reports_every_file_and_first_error() {
        let client = RecordingClient {
            calls: std::sync::Mutex::new(Vec::new()),
        };
        let base = Map::new();
        let paths = vec!["good.pdf".to_string(), "good2.pdf".to_string()];
        let (op, data) = ingest_many_pdfs(&client, &base, &paths).unwrap();
        assert_eq!(op, "ingest");
        let files = data["files"].as_array().unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0]["ok"], json!(true));
        assert_eq!(files[1]["ok"], json!(true));
        assert_eq!(client.calls.lock().unwrap().len(), 2);

        let err = ingest_many_pdfs(&client, &base, &["bad.pdf".to_string()]).unwrap_err();
        assert_eq!(err.code, "CONVERSION_FAILED");
        assert_eq!(err.data.as_ref().unwrap()["files"][0]["ok"], json!(false));

        let err = ingest_many_pdfs(&client, &base, &["bad.pdf".to_string()]).unwrap_err();
        assert_eq!(err.code, "CONVERSION_FAILED");
        assert_eq!(
            err.data.as_ref().unwrap()["files"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn cli_accepts_pdf_picture_settings_and_ingest_flags() {
        let matches = command()
            .try_get_matches_from([
                "okf",
                "--pdf-render-dpi",
                "180",
                "--pdf-min-figure-area-pts",
                "50.5",
                "--no-pdf-append-unreferenced-images",
                "ingest",
                "--kind",
                "pdf",
                "--pdf-path",
                "doc.pdf",
                "--render-dpi",
                "200",
                "--min-figure-area-pts",
                "25.0",
                "--no-append-unreferenced-images",
            ])
            .expect("cli parse");
        let signal = cli_signal(&matches);
        assert_eq!(signal["pdf_render_dpi"], json!(180));
        assert_eq!(signal["pdf_min_figure_area_pts"], json!(50.5));
        assert_eq!(signal["pdf_append_unreferenced_images"], json!(false));

        let (_, sub) = matches.subcommand().unwrap();
        assert_eq!(sub.get_one::<i64>("render-dpi").copied(), Some(200));
        assert_eq!(
            sub.get_one::<f64>("min-figure-area-pts").copied(),
            Some(25.0)
        );
        assert!(sub.get_flag("no-append-unreferenced-images"));
    }
}
