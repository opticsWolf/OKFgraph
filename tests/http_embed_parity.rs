//! Live parity for the `http-embed` backend (M4b, D12).
//!
//! Builds nothing itself: it locates a locally built `embroider` binary
//! (`EMBROIDER_BIN`, or the sibling `weave-plugins` checkout's
//! `target/debug/embroider` after `cargo build -p embroider-plugin`), starts
//! it on a loopback port with a cached small model, and compares the
//! in-process embroider vectors with the HTTP backend's. It is ignored by
//! default like the other live tests:
//!
//! ```sh
//! export ORT_DYLIB_PATH='<venv>/Lib/site-packages/onnxruntime/capi/onnxruntime.dll'
//! cargo test --features store,embed,external --test http_embed_parity -- --ignored --nocapture
//! ```
//!
//! When the binary, the ONNX Runtime, or the cached model is not available
//! the test prints a `SKIP http-embed parity: ...` line and returns instead of
//! failing.
#![cfg(all(feature = "store", feature = "embed", feature = "external"))]

use okfgraph::embed::external::ExternalEmbedder;
use okfgraph::embed::{Embedder, NativeEmbedder, RerankerPool, Task};
use okfgraph::settings::Settings;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const MODEL: &str = "jinaai/jina-embeddings-v5-text-nano-retrieval";
const MODEL_REPO_DIR: &str = "models--jinaai--jina-embeddings-v5-text-nano-retrieval";
const RERANK_MODEL: &str = "cross-encoder/ms-marco-MiniLM-L-6-v2";
const RERANK_REPO_DIR: &str = "models--cross-encoder--ms-marco-MiniLM-L-6-v2";
const DIM: i64 = 256;
const BATCH_SIZE: usize = 32;
const CONCURRENCY: usize = 4;
const BULK_CHUNKS: usize = 1024;
/// Max absolute component difference accepted between the in-process and
/// HTTP vectors for the same model/precision/width. Same ONNX export, same
/// CPU fp32 math, so in practice the vectors are bit-identical; the bound is
/// generous to cover any float round-trip.
const PARITY_TOLERANCE: f32 = 1e-5;

fn skip(reason: impl std::fmt::Display) {
    println!("SKIP http-embed parity: {reason}");
}

fn embroider_binary() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("EMBROIDER_BIN") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let suffix = std::env::consts::EXE_SUFFIX;
    let roots: Vec<PathBuf> = std::env::var_os("WEAVE_PLUGINS_DIR")
        .map(PathBuf::from)
        .into_iter()
        .chain([
            PathBuf::from("D:/User/Documents/Rust/weave-plugins"),
            PathBuf::from("../weave-plugins"),
            PathBuf::from("../../weave-plugins"),
        ])
        .collect();
    for root in roots {
        for profile in ["debug", "release"] {
            let candidate = root
                .join("target")
                .join(profile)
                .join(format!("embroider{suffix}"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn hub_cache() -> PathBuf {
    if let Some(cache) = std::env::var_os("HUGGINGFACE_HUB_CACHE") {
        return PathBuf::from(cache);
    }
    if let Some(home) = std::env::var_os("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    let base = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join(".cache").join("huggingface").join("hub")
}

fn repo_cached(repo_dir: &str, cache_dir: Option<&str>) -> bool {
    let hub = cache_dir.map(PathBuf::from).unwrap_or_else(hub_cache);
    let snapshots = hub.join(repo_dir).join("snapshots");
    let Ok(entries) = std::fs::read_dir(&snapshots) else {
        return false;
    };
    entries.filter_map(Result::ok).any(|entry| {
        let dir = entry.path();
        dir.join("onnx/model.onnx").is_file() || dir.join("model.onnx").is_file()
    })
}

struct Host {
    child: Child,
    url: String,
}

impl Host {
    fn spawn(binary: &PathBuf, model: &str, dim: Option<i64>) -> Result<Self, String> {
        let mut args = vec![
            "--listen".to_string(),
            "127.0.0.1:0".to_string(),
            "--model".to_string(),
            model.to_string(),
            "--device".to_string(),
            "cpu".to_string(),
            "--precision".to_string(),
            "fp32".to_string(),
        ];
        if let Some(dim) = dim {
            args.push("--dim".to_string());
            args.push(dim.to_string());
        }
        args.push("--idle".to_string());
        args.push("0".to_string());
        let mut command = Command::new(binary);
        command
            .args(args)
            .env("HF_HUB_OFFLINE", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command
            .spawn()
            .map_err(|err| format!("spawn failed: {err}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "embroider stdout was not piped".to_string())?;
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let mut line = String::new();
            let mut reader = BufReader::new(stdout);
            let _ = reader.read_line(&mut line);
            let _ = sender.send(line);
        });
        let line = match receiver.recv_timeout(Duration::from_secs(30)) {
            Ok(line) => line,
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("no announcement line within 30 s".to_string());
            }
        };
        let url = serde_json::from_str::<Value>(line.trim())
            .ok()
            .and_then(|value| value.get("url").and_then(Value::as_str).map(str::to_string));
        let Some(url) = url else {
            let _ = child.kill();
            let _ = child.wait();
            let mut stderr = String::new();
            if let Some(mut pipe) = child.stderr.take() {
                let _ = pipe.read_to_string(&mut stderr);
            }
            return Err(format!(
                "no {{\"url\"}} announcement (stdout {line:?}, stderr {stderr})"
            ));
        };
        Ok(Self { child, url })
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn max_abs_diff(left: &[Vec<f32>], right: &[Vec<f32>]) -> f32 {
    assert_eq!(left.len(), right.len(), "vector batch lengths differ");
    let mut worst = 0.0f32;
    for (a, b) in left.iter().zip(right) {
        assert_eq!(a.len(), b.len(), "vector widths differ");
        for (x, y) in a.iter().zip(b) {
            worst = worst.max((x - y).abs());
        }
    }
    worst
}

fn bulk_texts() -> Vec<String> {
    let topics = [
        "retrieval augmented generation grounds answers in stored evidence",
        "knowledge graph concepts link chunks through typed relations",
        "vector search compares normalized embeddings by cosine similarity",
        "cargo check verifies feature combinations without linking ONNX Runtime",
        "the embedding space pin refuses vectors from another model revision",
        "batch requests amortize network overhead across many stored chunks",
        "rerank scores document pairs with the cross encoder host route",
        "local inference keeps the embedding space identical to the host",
    ];
    (0..BULK_CHUNKS)
        .map(|index| {
            format!(
                "Chunk {index}: {} unique token{index}.",
                topics[index % topics.len()]
            )
        })
        .collect()
}

#[test]
#[ignore = "live parity: needs a built embroider binary (EMBROIDER_BIN or sibling weave-plugins), ONNX Runtime, and the cached nano model; run with --ignored --nocapture"]
fn http_and_in_process_vectors_match_and_bulk_throughput_is_reported() {
    let Some(binary) = embroider_binary() else {
        skip("no embroider binary (set EMBROIDER_BIN or build weave-plugins/plugins/embroider)");
        return;
    };
    let settings_base = Settings {
        model_id: MODEL.into(),
        embedding_dim: DIM,
        device: "cpu".into(),
        precision: "fp32".into(),
        batch_size: BATCH_SIZE as i64,
        ..Default::default()
    };
    if !repo_cached(MODEL_REPO_DIR, settings_base.cache_dir.as_deref()) {
        skip(format!(
            "model {MODEL} is not cached under {}",
            hub_cache().display()
        ));
        return;
    }

    let host = match Host::spawn(&binary, MODEL, Some(DIM)) {
        Ok(host) => host,
        Err(reason) => {
            skip(format!("embroider did not start: {reason}"));
            return;
        }
    };
    println!(
        "http_embed_parity: embroider={} url={} model={MODEL} dim={DIM}",
        binary.display(),
        host.url
    );

    let native = match NativeEmbedder::open(&settings_base) {
        Ok(engine) => engine,
        Err(err) => {
            skip(format!("in-process model unavailable: {err}"));
            return;
        }
    };
    let http_settings = Settings {
        backend: "external".into(),
        endpoint_url: host.url.clone(),
        embed_identity: "auto".into(),
        ..settings_base.clone()
    };
    let http = match ExternalEmbedder::open_with_options(
        &http_settings,
        Duration::from_secs(120),
        CONCURRENCY,
    ) {
        Ok(engine) => engine,
        Err(err) => {
            skip(format!("HTTP host model unavailable: {err}"));
            return;
        }
    };
    assert_eq!(
        native.space(),
        http.space(),
        "in-process and HTTP backends must pin the same vector space"
    );

    // Parity on explicit query/document texts.
    let samples: Vec<String> = [
        "find the shard configuration",
        "The quick brown fox jumps over the lazy dog.",
        "Batch Qdrant points by namespace and payload hash.",
        "How does the embedding space pin protect a graph?",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    for task in [Task::Query, Task::Document] {
        let native_vectors = native.encode_many(&samples, task).expect("in-process");
        let http_vectors = Embedder::encode_many(&http, &samples, task).expect("HTTP");
        let worst = max_abs_diff(&native_vectors, &http_vectors);
        println!(
            "http_embed_parity: task={} samples={} max_abs={worst:e} tolerance={PARITY_TOLERANCE:e}",
            task.as_str(),
            samples.len()
        );
        assert!(
            worst <= PARITY_TOLERANCE,
            "{} samples differ by {worst:e} > {PARITY_TOLERANCE:e}",
            task.as_str()
        );
    }

    // Rerank parity: the in-process cross-encoder and its HTTP route over
    // embroider's `/v1/rerank` must score the same query/document pairs.
    if repo_cached(RERANK_REPO_DIR, settings_base.cache_dir.as_deref()) {
        match Host::spawn(&binary, RERANK_MODEL, None) {
            Ok(rerank_host) => {
                let native_rerank = Settings {
                    rerank_backend: "embroider".into(),
                    rerank_model_id: RERANK_MODEL.into(),
                    rerank_device: "cpu".into(),
                    rerank_precision: "fp32".into(),
                    ..settings_base.clone()
                };
                let http_rerank = Settings {
                    rerank_backend: "external".into(),
                    rerank_endpoint_url: rerank_host.url.clone(),
                    rerank_model_id: RERANK_MODEL.into(),
                    rerank_identity: "auto".into(),
                    ..settings_base.clone()
                };
                let query = "which configuration controls batch size and throughput?";
                let docs: Vec<String> = [
                    "Batch requests amortize network overhead across many stored chunks.",
                    "The embedding space pin refuses vectors from another model revision.",
                    "A reranker scores each query/document pair with a cross encoder.",
                    "Ladybug stores concepts, chunks and image assets in one graph.",
                ]
                .into_iter()
                .map(str::to_string)
                .collect();
                let native_scores = RerankerPool::new()
                    .score(&native_rerank, query, &docs)
                    .expect("in-process rerank");
                let http_scores = RerankerPool::new()
                    .score(&http_rerank, query, &docs)
                    .expect("HTTP rerank");
                assert_eq!(native_scores.len(), docs.len());
                assert_eq!(http_scores.len(), docs.len());
                let worst = native_scores
                    .iter()
                    .zip(&http_scores)
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0f64, f64::max);
                println!(
                    "http_embed_parity: rerank model={RERANK_MODEL} pairs={} max_abs={worst:e} tolerance={PARITY_TOLERANCE:e}",
                    docs.len()
                );
                assert!(
                    worst <= f64::from(PARITY_TOLERANCE),
                    "rerank scores differ by {worst:e} > {PARITY_TOLERANCE:e}"
                );
            }
            Err(reason) => skip(format!("rerank embroider did not start: {reason}")),
        }
    } else {
        skip(format!(
            "rerank model {RERANK_MODEL} is not cached under {}",
            hub_cache().display()
        ));
    }

    // Bulk parity + throughput over 1024 chunks through both paths.
    let texts = bulk_texts();
    let started = Instant::now();
    let native_bulk = native
        .encode_many(&texts, Task::Document)
        .expect("in-process bulk");
    let native_elapsed = started.elapsed();

    let started = Instant::now();
    let http_bulk = Embedder::encode_many(&http, &texts, Task::Document).expect("HTTP bulk");
    let http_elapsed = started.elapsed();

    let bulk_worst = max_abs_diff(&native_bulk, &http_bulk);
    assert!(
        bulk_worst <= PARITY_TOLERANCE,
        "bulk vectors differ by {bulk_worst:e} > {PARITY_TOLERANCE:e}"
    );
    let native_cps = texts.len() as f64 / native_elapsed.as_secs_f64().max(1e-9);
    let http_cps = texts.len() as f64 / http_elapsed.as_secs_f64().max(1e-9);
    println!(
        "http_embed_parity: chunks={} batch_size={BATCH_SIZE} concurrency={CONCURRENCY} \
         in-process={native_cps:.1} chunks/s ({native_elapsed:?}) \
         http={http_cps:.1} chunks/s ({http_elapsed:?}) \
         max_abs={bulk_worst:e} tolerance={PARITY_TOLERANCE:e}",
        texts.len()
    );
}
