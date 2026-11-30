//! OKF-8 acceptance: lane A (in-process embroider), lane B (an embroider
//! host over HTTP) and lane C (a declared host such as llama-server) on
//! copies of one bundle. A and B must pin the same space and store the same
//! vectors (`abs = 0`); C pins `gguf/<stem>+p<6hex>:<dim>` (llama.cpp) or a
//! declared space (other hosts), and the pins keep the lanes apart.
//!
//! Needs running hosts, so it is ignored by default:
//!
//! ```sh
//! python -m embroider.serve --kind embed --model google/embeddinggemma-2 \
//!     --device cpu --precision fp32 --dim 512 --port 8091
//! llama-server -m <embedder>.gguf --embeddings --pooling mean --port 8092
//! OKF_LANE_B_URL=http://127.0.0.1:8091 \
//! OKF_LANE_C_URL=http://127.0.0.1:8092 OKF_LANE_C_MODEL=<model id> \
//! OKF_LANE_C_FAMILY=<family> OKF_LANE_C_DIM=<width> \
//! cargo test --features cli,server,mcp \
//!     --test lane_parity -- --ignored --nocapture
//! ```
//!
//! Lane C is skipped when `OKF_LANE_C_URL` is unset.
#![cfg(all(feature = "cli", feature = "server", feature = "mcp"))]

use okfgraph::settings::Settings;
use okfgraph::store::Store;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const MODEL: &str = "google/embeddinggemma-2";
const DIM: u64 = 512;

struct Lane {
    name: &'static str,
    dir: tempfile::TempDir,
}

impl Lane {
    fn new(name: &'static str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).unwrap();
        for entry in std::fs::read_dir("tests/fixtures/bundle").unwrap() {
            let path = entry.unwrap().path();
            std::fs::copy(&path, bundle.join(path.file_name().unwrap())).unwrap();
        }
        Lane { name, dir }
    }

    fn db(&self) -> PathBuf {
        self.dir.path().join("graph.db")
    }

    fn bundle(&self) -> PathBuf {
        self.dir.path().join("bundle")
    }
}

fn base_settings(lane: &Lane) -> Map<String, Value> {
    let mut s = Map::new();
    s.insert("db_path".into(), json!(lane.db().to_string_lossy()));
    s.insert("bundle_root".into(), json!(lane.bundle().to_string_lossy()));
    s.insert("model_id".into(), json!(MODEL));
    s.insert("embedding_dim".into(), json!(DIM));
    s.insert("device".into(), json!("cpu"));
    s.insert("precision".into(), json!("fp32"));
    s
}

fn embroider_host(lane: &Lane, url: &str) -> Map<String, Value> {
    let mut s = base_settings(lane);
    s.insert("backend".into(), json!("external"));
    s.insert("endpoint_url".into(), json!(url));
    s.insert("embed_identity".into(), json!("auto"));
    s
}

fn declared_host(
    lane: &Lane,
    url: &str,
    family: &str,
    model: &str,
    dim: u64,
) -> Map<String, Value> {
    let mut s = base_settings(lane);
    s.insert("backend".into(), json!("external"));
    s.insert("endpoint_url".into(), json!(url));
    s.insert("embed_identity".into(), json!("auto"));
    s.insert("embed_family".into(), json!(family));
    s.insert("model_id".into(), json!(model));
    s.insert("embedding_dim".into(), json!(dim));
    s
}

/// Run `okf --settings <file> <args> --json` and return its envelope.
fn okf(lane: &Lane, settings: &Map<String, Value>, args: &[&str]) -> Value {
    let file = lane.dir.path().join("settings.json");
    std::fs::write(&file, serde_json::to_vec(settings).unwrap()).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_okf"))
        .arg("--settings")
        .arg(&file)
        .args(args)
        .arg("--json")
        .env("OKFGRAPH_NO_SERVER", "1")
        .current_dir(lane.dir.path())
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let body = stdout.find('{').map(|at| &stdout[at..]);
    match body.and_then(|b| serde_json::from_str(b).ok()) {
        Some(envelope) => envelope,
        None => panic!(
            "{}: okf {args:?} gave no envelope (status {})\nstdout: {stdout}\nstderr: {}",
            lane.name,
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ),
    }
}

fn import(lane: &Lane, settings: &Map<String, Value>) {
    let bundle = lane.bundle();
    let env = okf(
        lane,
        settings,
        &["import", "--all", "--bundle-path", bundle.to_str().unwrap()],
    );
    assert_eq!(env["ok"], true, "{}: import failed: {env}", lane.name);
}

struct Graph {
    space: String,
    model: String,
    vectors: BTreeMap<String, Vec<f64>>,
}

fn read_graph(db: &Path) -> Graph {
    let settings = Settings {
        db_path: db.to_string_lossy().into_owned(),
        ..Default::default()
    };
    let store = Store::open(&settings).unwrap();
    let space = store
        .meta_text("embedding_space")
        .unwrap()
        .unwrap_or_default();
    let model = store
        .meta_text("embedding_model")
        .unwrap()
        .unwrap_or_default();
    let mut vectors = BTreeMap::new();
    for (table, key) in [("Concept", "c"), ("Chunk", "k")] {
        let rows = store
            .query(
                &format!("MATCH ({key}:{table}) RETURN {key}.id AS id, {key}.embedding AS e"),
                vec![],
            )
            .unwrap();
        for row in rows {
            let id = row["id"].as_str().unwrap().to_string();
            let Some(e) = row["e"].as_array() else {
                continue;
            };
            let v: Vec<f64> = e.iter().map(|x| x.as_f64().unwrap()).collect();
            vectors.insert(format!("{table}:{id}"), v);
        }
    }
    Graph {
        space,
        model,
        vectors,
    }
}

fn error_code(env: &Value) -> &str {
    env["error"]["code"].as_str().unwrap_or("")
}

fn search(lane: &Lane, settings: &Map<String, Value>) -> Value {
    okf(lane, settings, &["search", "chunking"])
}

#[test]
#[ignore = "needs an embroider host (OKF_LANE_B_URL) and optionally a declared host"]
fn lanes_a_b_c_pin_and_match() {
    let b_url = std::env::var("OKF_LANE_B_URL").expect("set OKF_LANE_B_URL");

    // Lane A: in-process embroider.
    let a = Lane::new("lane A");
    let a_settings = base_settings(&a);
    import(&a, &a_settings);
    let ga = read_graph(&a.db());
    println!("lane A: {} vectors, space {}", ga.vectors.len(), ga.space);
    assert!(
        ga.space.starts_with("embroider/"),
        "lane A space: {}",
        ga.space
    );
    assert!(!ga.vectors.is_empty());

    // Lane B: the same embroider over HTTP.
    let b = Lane::new("lane B");
    let b_settings = embroider_host(&b, &b_url);
    import(&b, &b_settings);
    let gb = read_graph(&b.db());
    println!("lane B: {} vectors, space {}", gb.vectors.len(), gb.space);
    assert_eq!(ga.space, gb.space, "A and B must pin one space");
    assert_eq!(ga.model, gb.model);
    assert_eq!(
        ga.vectors.keys().collect::<Vec<_>>(),
        gb.vectors.keys().collect::<Vec<_>>(),
        "A and B must store the same rows"
    );
    let mut worst = 0.0f64;
    for (id, va) in &ga.vectors {
        let vb = &gb.vectors[id];
        assert_eq!(va.len(), vb.len(), "{id}: width");
        for (x, y) in va.iter().zip(vb) {
            worst = worst.max((x - y).abs());
        }
    }
    println!(
        "lane A vs B: max |a - b| = {worst:e} over {} rows",
        ga.vectors.len()
    );
    assert_eq!(worst, 0.0, "lane B vectors must equal lane A's (abs = 0)");

    // The same space crosses lanes: A's graph searches through B's host.
    let cross = search(&a, &embroider_host(&a, &b_url));
    assert_eq!(cross["ok"], true, "A graph via B host: {cross}");

    // Lane C: a declared host.
    let Ok(c_url) = std::env::var("OKF_LANE_C_URL") else {
        println!("lane C skipped: OKF_LANE_C_URL unset");
        return;
    };
    let c_model = std::env::var("OKF_LANE_C_MODEL").expect("set OKF_LANE_C_MODEL");
    let c_dim: u64 = std::env::var("OKF_LANE_C_DIM")
        .expect("set OKF_LANE_C_DIM")
        .parse()
        .unwrap();
    let c_family = std::env::var("OKF_LANE_C_FAMILY").expect("set OKF_LANE_C_FAMILY");
    let c = Lane::new("lane C");
    let c_settings = declared_host(&c, &c_url, &c_family, &c_model, c_dim);
    import(&c, &c_settings);
    let gc = read_graph(&c.db());
    println!("lane C: {} vectors, space {}", gc.vectors.len(), gc.space);
    let declared = format!("declared/{c_family}@{c_model}:{c_dim}");
    assert_eq!(gc.vectors.len(), ga.vectors.len(), "C stores the same rows");
    assert!(gc.vectors.values().all(|v| v.len() as u64 == c_dim));
    if gc.space.starts_with("gguf/") {
        // llama.cpp reported its GGUF: `gguf/<stem>+p<6hex>:<dim>`.
        let (_, rest) = gc.space.split_once("+p").expect("gguf space has +p");
        let (hex, dim) = rest.split_once(':').expect("gguf space has :dim");
        assert!(hex.len() == 6 && hex.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(dim, c_dim.to_string());

        // A 0.17.0 graph pinned the declared space: accepted, and the next
        // write upgrades it to the GGUF pin.
        {
            let settings = Settings {
                db_path: c.db().to_string_lossy().into_owned(),
                ..Default::default()
            };
            let store = Store::open_writable(&settings).unwrap();
            store.set_meta_text("embedding_space", &declared).unwrap();
        }
        let old = search(&c, &c_settings);
        assert_eq!(
            old["ok"], true,
            "the 0.17.0 declared pin is accepted: {old}"
        );
        std::fs::write(c.bundle().join("added.md"), "# Added\n\nA new note.\n").unwrap();
        import(&c, &c_settings);
        let upgraded = read_graph(&c.db()).space;
        println!("lane C: {declared} upgraded to {upgraded}");
        assert_eq!(upgraded, gc.space, "the next write upgrades the pin");
    } else {
        assert_eq!(gc.space, declared);
    }

    // The pins keep the lanes apart, both ways.
    let a_via_c = search(
        &a,
        &declared_host(&a, &c_url, "embeddinggemma-2", MODEL, DIM),
    );
    println!("A graph via C host: {}", a_via_c["error"]);
    assert_eq!(error_code(&a_via_c), "SPACE_PIN_MISMATCH", "{a_via_c}");
    // A declared graph through an embroider host: refused by the width
    // guard when the widths differ, else by the pins.
    let c_via_b = search(&c, &embroider_host(&c, &b_url));
    println!("C graph via B host: {}", c_via_b["error"]);
    assert_eq!(c_via_b["ok"], false, "{c_via_b}");
    let code = error_code(&c_via_b);
    let wide = c_dim != DIM && code == "CONFIG_INVALID";
    assert!(
        wide || matches!(code, "SPACE_PIN_MISMATCH" | "MODEL_PIN_MISMATCH"),
        "{c_via_b}"
    );
}
