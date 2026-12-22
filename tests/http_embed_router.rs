//! Router-level tests for the `http-embed` backend, spoken to a loopback
//! stub of embroider's model wire.
//!
//! `server,http-embed` links no ONNX Runtime, so these tests open a graph with
//! an `HttpBackend` selected and prove that search query embeddings, ingest,
//! reembed, image embeddings, image reembed and cross-rerank all go over HTTP
//! and never need a caller-supplied vector. They run under both feature sets
//! that contain `http-embed`:
//!
//! ```sh
//! cargo test --no-default-features --features server,http-embed --test http_embed_router
//! cargo test --features http-embed --test http_embed_router
//! ```
#![cfg(all(feature = "store", feature = "http-embed"))]

use okfgraph::embed::http::{HttpBackend, HttpEndpoint};
use okfgraph::ops::Router;
use okfgraph::settings::Settings;
use okfgraph::store::Store;
use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DIM: i64 = 32;
const TEXT_MODEL: &str = "owner/text-model";
const VISION_MODEL: &str = "owner/vision-model";
const RERANK_MODEL: &str = "owner/rerank-model";
const TEXT_SPACE: &str = "embroider/owner/text-model@rev:fp32:32:2048:text_embed:v1";
const VISION_SPACE: &str = "embroider/owner/vision-model@rev:fp32:32:0:image_embed:v1";

fn unit_axis0() -> Vec<f32> {
    let mut vector = vec![0.0f32; DIM as usize];
    vector[0] = 1.0;
    vector
}

fn text_vector(text: &str) -> Vec<f32> {
    if text.to_ascii_lowercase().contains("chart") {
        return unit_axis0();
    }
    let hash = text.bytes().fold(0u32, |acc, byte| {
        acc.wrapping_mul(31).wrapping_add(byte as u32)
    });
    (0..DIM)
        .map(|index| (((hash.wrapping_add(index as u32 * 17)) % 97) as f32) / 97.0 + 0.01)
        .collect()
}

fn text_row(space: &str) -> Value {
    json!({
        "engine": "embroider",
        "kind": "embed",
        "id": TEXT_MODEL,
        "dim": DIM,
        "max_length": 2048,
        "family": "owner-text",
        "precision": "fp32",
        "space": space,
        "device": "cpu"
    })
}

fn vision_row() -> Value {
    json!({
        "engine": "embroider",
        "kind": "vision",
        "id": VISION_MODEL,
        "dim": DIM,
        "max_length": 0,
        "family": "owner-vision",
        "precision": "fp32",
        "space": VISION_SPACE,
        "text_partner": TEXT_MODEL,
        "text_partner_space": TEXT_SPACE,
        "device": "cpu"
    })
}

fn rerank_row() -> Value {
    json!({
        "engine": "embroider",
        "kind": "rerank",
        "id": RERANK_MODEL,
        "family": "owner-rerank",
        "precision": "fp32",
        "max_length": 512,
        "device": "cpu"
    })
}

#[derive(Clone)]
struct StubRequest {
    method: String,
    path: String,
    body: Value,
}

struct StubReply {
    status: u16,
    body: String,
}

impl StubReply {
    fn json(status: u16, body: Value) -> Self {
        Self {
            status,
            body: body.to_string(),
        }
    }
}

struct StubServer {
    url: String,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl StubServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&StubRequest) -> StubReply + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
        listener.set_nonblocking(true).expect("nonblocking stub");
        let url = format!("http://{}", listener.local_addr().expect("addr"));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let handler = Arc::new(handler);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::spawn(move || {
            let _ = ready_tx.send(());
            while !stop_thread.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        // Accepted sockets can inherit non-blocking mode on
                        // Windows; make the per-connection stream blocking.
                        let _ = stream.set_nonblocking(false);
                        let handler = Arc::clone(&handler);
                        std::thread::spawn(move || {
                            let Some(request) = read_request(&mut stream) else {
                                return;
                            };
                            let reply = handler(&request);
                            let reason = match reply.status {
                                200 => "OK",
                                404 => "Not Found",
                                500 => "Internal Server Error",
                                _ => "Status",
                            };
                            let wire = format!(
                                "HTTP/1.1 {} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                reply.status,
                                reply.body.len(),
                                reply.body
                            );
                            let _ = stream.write_all(wire.as_bytes());
                            let _ = stream.flush();
                        });
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            }
        });
        let _ = ready_rx.recv();
        Self {
            url,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for StubServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn find_header_end(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|window| window == b"\r\n\r\n")
}

fn read_request(stream: &mut TcpStream) -> Option<StubRequest> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            return None;
        }
        bytes.extend_from_slice(&chunk[..read]);
        if let Some(end) = find_header_end(&bytes) {
            break end;
        }
    };
    let head = String::from_utf8_lossy(&bytes[..header_end]).to_string();
    let content_length = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    let mut body = bytes[header_end + 4..].to_vec();
    while body.len() < content_length {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..read]);
    }
    let first = head.lines().next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let body = if content_length == 0 {
        Value::Null
    } else {
        serde_json::from_slice(&body[..content_length.min(body.len())]).unwrap_or(Value::Null)
    };
    Some(StubRequest { method, path, body })
}

#[derive(Default)]
struct Seen {
    text_posts: Vec<Value>,
    image_posts: Vec<Value>,
    rerank_posts: Vec<Value>,
    image_model_requests: Vec<String>,
    rerank_model_requests: Vec<String>,
}

fn input_texts(body: &Value) -> Vec<String> {
    match body.get("input") {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|value| value.as_str().map(str::to_string))
            .collect(),
        Some(Value::String(text)) => vec![text.clone()],
        _ => Vec::new(),
    }
}

fn text_models(space: &str) -> StubReply {
    StubReply::json(200, json!({"data": [text_row(space)]}))
}

fn text_embeddings(body: &Value) -> StubReply {
    let rows: Vec<Value> = input_texts(body)
        .iter()
        .enumerate()
        .map(|(index, text)| {
            json!({
                "object": "embedding",
                "index": index,
                "embedding": text_vector(text),
            })
        })
        .collect();
    StubReply::json(200, json!({"data": rows}))
}

fn vision_embeddings(body: &Value) -> StubReply {
    let count = body
        .get("image")
        .and_then(Value::as_array)
        .map_or(1, Vec::len);
    let rows: Vec<Value> = (0..count)
        .map(|index| {
            json!({
                "object": "embedding",
                "index": index,
                "embedding": unit_axis0(),
            })
        })
        .collect();
    StubReply::json(200, json!({"data": rows}))
}

fn rerank(body: &Value) -> StubReply {
    let documents = body
        .get("documents")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut results: Vec<Value> = documents
        .iter()
        .enumerate()
        .map(|(index, document)| {
            let text = document.as_str().unwrap_or("");
            let score = if text.contains("Beta") || text.contains("beta") {
                0.9
            } else if text.contains("Alpha") || text.contains("alpha") {
                0.1
            } else {
                0.5
            };
            json!({"index": index, "relevance_score": score})
        })
        .collect();
    results.sort_by(|left, right| {
        right["relevance_score"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&left["relevance_score"].as_f64().unwrap_or(0.0))
    });
    StubReply::json(200, json!({"results": results}))
}

fn tokenize_reply(body: &Value) -> StubReply {
    let content = body.get("content").and_then(Value::as_str).unwrap_or("");
    StubReply::json(
        200,
        json!({"count": content.split_whitespace().count().max(1)}),
    )
}

fn base_settings(dir: &Path, bundle: &Path) -> Settings {
    Settings {
        db_path: dir.join("graph.db").to_string_lossy().into_owned(),
        bundle_root: Some(bundle.to_string_lossy().into_owned()),
        model_id: TEXT_MODEL.into(),
        embedding_dim: DIM,
        rerank_model_id: RERANK_MODEL.into(),
        ..Settings::default()
    }
}

fn params(pairs: impl IntoIterator<Item = (&'static str, Value)>) -> Map<String, Value> {
    pairs
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}

fn write_markdown(bundle: &Path, name: &str, body: &str) -> String {
    let path = bundle.join(name);
    std::fs::write(&path, body).expect("write markdown");
    path.to_string_lossy().into_owned()
}

fn ingest_markdown(router: &Router, path: &str) -> String {
    let report = router
        .call(
            "ingest",
            &params([("kind", json!("md")), ("md_path", json!(path))]),
        )
        .expect("ingest md");
    report["concept_id"]
        .as_str()
        .expect("concept id")
        .to_string()
}

#[test]
fn router_search_and_reembed_use_http_query_and_document_embeddings() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let handler_seen = Arc::clone(&seen);
    let host =
        StubServer::start(
            move |request| match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/text/v1/models") => text_models(TEXT_SPACE),
                ("POST", "/text/v1/embeddings") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .text_posts
                        .push(request.body.clone());
                    text_embeddings(&request.body)
                }
                ("POST", "/text/tokenize") => tokenize_reply(&request.body),
                _ => StubReply::json(404, json!({})),
            },
        );
    let dir = tempfile::tempdir().expect("temp dir");
    let bundle = dir.path().join("bundle");
    std::fs::create_dir_all(&bundle).expect("bundle");
    let base = base_settings(dir.path(), &bundle);
    let settings = HttpBackend::new(HttpEndpoint::new(format!("{}/text", host.url)))
        .apply(&base)
        .expect("apply http backend");
    let router = Router::open(&settings).expect("open router");

    let md = write_markdown(
        &bundle,
        "alpha.md",
        "# Alpha\n\nalpha retrieval notes about vector spaces and graph search.\n",
    );
    ingest_markdown(&router, &md);
    assert!(
        !seen.lock().unwrap().text_posts.is_empty(),
        "ingest encoded documents over HTTP"
    );

    seen.lock().unwrap().text_posts.clear();
    let rows = router
        .call(
            "search",
            &params([
                ("query", json!("completely unrelated zqzq query")),
                ("target", json!("concepts")),
                ("limit", json!(5)),
            ]),
        )
        .expect("search without an explicit query_vector");
    let rows = rows.as_array().expect("search rows");
    assert!(
        !rows.is_empty(),
        "vector search returned the stored concept"
    );
    assert_eq!(rows[0]["id"], json!("alpha"));
    let posts = seen.lock().unwrap();
    assert!(
        posts.text_posts.iter().any(|body| input_texts(body)
            .iter()
            .any(|text| text == "completely unrelated zqzq query")),
        "search embedded the query through the HTTP backend: {:?}",
        posts.text_posts
    );
    drop(posts);

    // Re-embed goes over the same HTTP embedder and keeps the stubbed space.
    seen.lock().unwrap().text_posts.clear();
    let report = router
        .call("reembed", &params([("dry_run", json!(false))]))
        .expect("reembed over HTTP");
    assert_eq!(report["dry_run"], json!(false));
    assert!(
        report["reembedded"]["concepts"].as_u64().unwrap_or(0) >= 1,
        "reembed rewrote the concept: {report}"
    );
    assert!(
        !seen.lock().unwrap().text_posts.is_empty(),
        "reembed encoded through the HTTP backend"
    );
    let pins = router.pin_info().expect("pin info");
    assert_eq!(pins["pinned"]["space"], json!(TEXT_SPACE));
    assert_eq!(pins["mismatch"], json!([]));

    // The graph still searches through the HTTP embedder after reembed.
    let rows = router
        .call(
            "search",
            &params([
                ("query", json!("another query after reembed")),
                ("target", json!("chunks")),
                ("limit", json!(5)),
            ]),
        )
        .expect("search after reembed");
    assert!(rows.is_array());
}

#[test]
fn router_rerank_uses_embroidery_rerank_route() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let handler_seen = Arc::clone(&seen);
    let host =
        StubServer::start(
            move |request| match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/text/v1/models") => text_models(TEXT_SPACE),
                ("POST", "/text/v1/embeddings") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .text_posts
                        .push(request.body.clone());
                    text_embeddings(&request.body)
                }
                ("POST", "/text/tokenize") => tokenize_reply(&request.body),
                ("GET", "/rr/v1/models") => StubReply::json(200, json!({"data": [rerank_row()]})),
                ("POST", "/rr/v1/rerank") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .rerank_posts
                        .push(request.body.clone());
                    rerank(&request.body)
                }
                ("POST", "/rr/tokenize") => tokenize_reply(&request.body),
                _ => StubReply::json(404, json!({})),
            },
        );
    let dir = tempfile::tempdir().expect("temp dir");
    let bundle = dir.path().join("bundle");
    std::fs::create_dir_all(&bundle).expect("bundle");
    let mut base = base_settings(dir.path(), &bundle);
    base.chunk_size = 64;
    base.chunk_overlap = 0;
    let settings = HttpBackend::new(HttpEndpoint::new(format!("{}/text", host.url)))
        .with_rerank(HttpEndpoint::new(format!("{}/rr", host.url)))
        .apply(&base)
        .expect("apply http backend");
    let router = Router::open(&settings).expect("open router");

    let words = "alpha gamma delta epsilon zeta eta theta iota kappa lambda mu ".repeat(12);
    let alpha = write_markdown(&bundle, "alpha.md", &format!("# Alpha\n\n{words}\n"));
    let beta = write_markdown(&bundle, "beta.md", &format!("# Beta\n\n{words}\n"));
    ingest_markdown(&router, &alpha);
    ingest_markdown(&router, &beta);

    let rows = router
        .call(
            "search",
            &params([
                ("query", json!("alpha")),
                ("target", json!("concepts")),
                ("rank", json!("cross")),
                ("limit", json!(10)),
            ]),
        )
        .expect("concept cross-rerank");
    let rows = rows.as_array().expect("concept rows");
    assert!(!rows.is_empty(), "cross-rerank returned concepts");
    assert_eq!(
        rows[0]["id"],
        json!("beta"),
        "rerank scores reordered the concepts: {rows:?}"
    );
    assert_eq!(rows[0]["cross_score"], json!(0.9));
    let rerank_posts = seen.lock().unwrap().rerank_posts.clone();
    assert_eq!(
        rerank_posts.len(),
        1,
        "one rerank request for the concept list"
    );
    assert_eq!(rerank_posts[0]["model"], json!(RERANK_MODEL));
    assert_eq!(rerank_posts[0]["query"], json!("alpha"));
    assert!(
        rerank_posts[0]["documents"]
            .as_array()
            .is_some_and(|docs| docs.len() >= 2),
        "the request carried the candidate documents: {}",
        rerank_posts[0]
    );

    // target=chunks with rerank=true uses the same cross_rerank route.
    seen.lock().unwrap().rerank_posts.clear();
    let chunks = router
        .call(
            "search",
            &params([
                ("query", json!("alpha")),
                ("target", json!("chunks")),
                ("rerank", json!(true)),
                ("limit", json!(5)),
            ]),
        )
        .expect("chunk rerank");
    let chunks = chunks.as_array().expect("chunk rows");
    assert!(!chunks.is_empty(), "chunk search returned rows");
    assert!(chunks.iter().all(|row| row.get("cross_score").is_some()));
    assert!(
        !seen.lock().unwrap().rerank_posts.is_empty(),
        "chunk rerank called the HTTP rerank route"
    );
}

#[test]
fn router_image_embeddings_and_image_reembed_use_http_vision() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let handler_seen = Arc::clone(&seen);
    let host =
        StubServer::start(
            move |request| match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/text/v1/models") => text_models(TEXT_SPACE),
                ("POST", "/text/v1/embeddings") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .text_posts
                        .push(request.body.clone());
                    text_embeddings(&request.body)
                }
                ("POST", "/text/tokenize") => tokenize_reply(&request.body),
                ("GET", "/vision/v1/models") => {
                    StubReply::json(200, json!({"data": [vision_row()]}))
                }
                ("POST", "/vision/v1/images/embeddings") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .image_posts
                        .push(request.body.clone());
                    vision_embeddings(&request.body)
                }
                _ => StubReply::json(404, json!({})),
            },
        );
    let dir = tempfile::tempdir().expect("temp dir");
    let bundle = dir.path().join("bundle");
    std::fs::create_dir_all(&bundle).expect("bundle");
    let mut base = base_settings(dir.path(), &bundle);
    base.mode = "omni".into();
    let settings = HttpBackend::new(HttpEndpoint::new(format!("{}/text", host.url)))
        .with_image(HttpEndpoint::new(format!("{}/vision", host.url)))
        .apply(&base)
        .expect("apply http backend");
    let router = Router::open(&settings).expect("open router");

    std::fs::write(
        bundle.join("chart.png"),
        [0x89u8, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3],
    )
    .expect("write png");
    let md = write_markdown(
        &bundle,
        "chart.md",
        "# Chart\n\n![sales chart](chart.png)\n\nquarterly sales figures.\n",
    );
    let concept_id = ingest_markdown(&router, &md);
    let image_posts = seen.lock().unwrap().image_posts.clone();
    assert_eq!(image_posts.len(), 1, "ingest embedded the image over HTTP");
    assert_eq!(image_posts[0]["model"], json!(VISION_MODEL));
    assert!(
        image_posts[0]["image"]
            .as_array()
            .is_some_and(|images| images.len() == 1),
        "the image was sent as bytes on the wire: {}",
        image_posts[0]
    );

    let images = router
        .call("list_images", &params([("concept_id", json!(concept_id))]))
        .expect("list images");
    let images = images.as_array().expect("image rows");
    assert_eq!(images.len(), 1);
    assert_eq!(images[0]["embed_route"], json!("vision-onnx"));

    let rows = router
        .call(
            "search",
            &params([
                ("query", json!("find the sales chart")),
                ("target", json!("images")),
                ("limit", json!(5)),
            ]),
        )
        .expect("image search without an explicit query_vector");
    let rows = rows.as_array().expect("image search rows");
    assert!(!rows.is_empty(), "image search found the vision row");
    assert_eq!(rows[0]["embed_route"], json!("vision-onnx"));

    let pins = router.pin_info().expect("pin info");
    assert_eq!(pins["image"]["pinned_model"], json!(VISION_MODEL));
    assert_eq!(pins["image"]["pinned_space"], json!(VISION_SPACE));
    assert_eq!(pins["image"]["pinned_text_space"], json!(TEXT_SPACE));
    assert_eq!(pins["image_mismatch"], json!([]));
    assert_eq!(pins["mismatch"], json!([]));
    let lanes = router.lanes().expect("lanes");
    assert_eq!(lanes["image"]["model_id"], json!(VISION_MODEL));
    assert_eq!(lanes["image"]["space"], json!(VISION_SPACE));

    // images=reembed re-encodes the stored bytes with the HTTP vision lane and
    // repins the graph to the host's declared model.
    router
        .store()
        .set_meta_text("embedding_image_model", "acme/old-vision")
        .expect("age image pin");
    router
        .store()
        .write(
            "MATCH (i:ImageAsset) SET i.content_hash = 'stale-hash'",
            vec![],
        )
        .expect("age image row hash");
    let report = router
        .call(
            "reembed",
            &params([("images", json!("reembed")), ("dry_run", json!(false))]),
        )
        .expect("image reembed over HTTP");
    assert_eq!(report["images"]["plan"], json!("vision"));
    assert_eq!(report["reembedded"]["images_vision"], json!(1));
    assert_eq!(
        seen.lock().unwrap().image_posts.len(),
        2,
        "image reembed called the HTTP vision host"
    );
    assert_eq!(
        router
            .store()
            .meta_text("embedding_image_model")
            .expect("image pin"),
        Some(VISION_MODEL.to_string())
    );
    let pins = router.pin_info().expect("pin info after reembed");
    assert_eq!(pins["mismatch"], json!([]));
}

#[test]
fn router_search_refuses_a_space_pin_mismatch_before_any_http_embedding() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let handler_seen = Arc::clone(&seen);
    let new_space = "embroider/owner/text-model@newrev:fp32:32:2048:text_embed:v1";
    let host =
        StubServer::start(
            move |request| match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/text/v1/models") => text_models(new_space),
                ("POST", "/text/v1/embeddings") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .text_posts
                        .push(request.body.clone());
                    text_embeddings(&request.body)
                }
                ("POST", "/text/tokenize") => tokenize_reply(&request.body),
                _ => StubReply::json(404, json!({})),
            },
        );
    let dir = tempfile::tempdir().expect("temp dir");
    let bundle = dir.path().join("bundle");
    std::fs::create_dir_all(&bundle).expect("bundle");
    let db = dir.path().join("graph.db");
    Store::init(&db, DIM).expect("init graph");
    let base = base_settings(dir.path(), &bundle);
    let store = Store::open_writable(&base).expect("open store");
    store
        .write(
            "CREATE (:Concept {id: 'seed', title: 'Seed', body: 'seed'})",
            vec![],
        )
        .expect("seed concept");
    store
        .set_meta_text("embedding_model", TEXT_MODEL)
        .expect("pin model");
    store
        .set_meta_int("embedding_precision", 32)
        .expect("pin precision");
    store
        .set_meta_text(
            "embedding_space",
            "embroider/owner/text-model@oldrev:fp32:32:2048:text_embed:v1",
        )
        .expect("pin space");
    drop(store);

    let settings = HttpBackend::new(HttpEndpoint::new(format!("{}/text", host.url)))
        .apply(&base)
        .expect("apply http backend");
    let router = Router::open(&settings).expect("open router");
    let err = router
        .call(
            "search",
            &params([
                ("query", json!("seed")),
                ("target", json!("concepts")),
                ("limit", json!(5)),
            ]),
        )
        .expect_err("space pin must refuse the query embedding");
    assert_eq!(err.code, "SPACE_PIN_MISMATCH");
    assert!(
        err.message.contains("oldrev") && err.message.contains("newrev"),
        "the refusal names both spaces: {}",
        err.message
    );
    assert_eq!(
        seen.lock().unwrap().text_posts.len(),
        0,
        "no embedding request may reach the host before the pin check"
    );
}

#[test]
fn router_opens_with_only_a_text_model_and_errors_per_call_for_image_and_rerank() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let handler_seen = Arc::clone(&seen);
    let host =
        StubServer::start(
            move |request| match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/text/v1/models") => text_models(TEXT_SPACE),
                ("POST", "/text/v1/embeddings") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .text_posts
                        .push(request.body.clone());
                    text_embeddings(&request.body)
                }
                ("POST", "/text/tokenize") => tokenize_reply(&request.body),
                // The host serves only the text row on every lane endpoint:
                // it has no image or rerank model loaded.
                ("GET", "/vision/v1/models") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .image_model_requests
                        .push(request.path.clone());
                    text_models(TEXT_SPACE)
                }
                ("GET", "/rr/v1/models") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .rerank_model_requests
                        .push(request.path.clone());
                    text_models(TEXT_SPACE)
                }
                ("POST", "/vision/v1/images/embeddings") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .image_posts
                        .push(request.body.clone());
                    StubReply::json(500, json!({"error": "image lane must not be called"}))
                }
                ("POST", "/rr/v1/rerank") => {
                    handler_seen
                        .lock()
                        .unwrap()
                        .rerank_posts
                        .push(request.body.clone());
                    StubReply::json(500, json!({"error": "rerank lane must not be called"}))
                }
                _ => StubReply::json(404, json!({})),
            },
        );
    let dir = tempfile::tempdir().expect("temp dir");
    let bundle = dir.path().join("bundle");
    std::fs::create_dir_all(&bundle).expect("bundle");
    let mut base = base_settings(dir.path(), &bundle);
    base.mode = "omni".into();
    base.image_model_id = Some(VISION_MODEL.into());
    let settings = HttpBackend::new(HttpEndpoint::new(format!("{}/text", host.url)))
        .with_image(HttpEndpoint::new(format!("{}/vision", host.url)))
        .with_rerank(HttpEndpoint::new(format!("{}/rr", host.url)))
        .apply(&base)
        .expect("apply http backend");
    let router = Router::open(&settings).expect("open router with no image or rerank model");
    {
        let seen = seen.lock().unwrap();
        assert!(
            seen.image_model_requests.is_empty() && seen.rerank_model_requests.is_empty(),
            "opening the graph must not probe the image or rerank lane"
        );
    }

    // The text lane works against the same graph.
    let alpha = write_markdown(
        &bundle,
        "alpha.md",
        "# Alpha\n\nalpha notes about vector spaces and graph search.\n",
    );
    ingest_markdown(&router, &alpha);
    let rows = router
        .call(
            "search",
            &params([
                ("query", json!("alpha")),
                ("target", json!("concepts")),
                ("limit", json!(5)),
            ]),
        )
        .expect("text search works");
    assert!(rows.as_array().is_some_and(|rows| !rows.is_empty()));

    // Image embedding opens the image lane on first use and reports its own
    // clear error rather than failing the graph open.
    std::fs::write(
        bundle.join("chart.png"),
        [0x89u8, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3],
    )
    .expect("write png");
    let chart = write_markdown(
        &bundle,
        "chart.md",
        "# Chart\n\n![sales chart](chart.png)\n\nquarterly sales figures.\n",
    );
    let err = router
        .call(
            "ingest",
            &params([("kind", json!("md")), ("md_path", json!(chart))]),
        )
        .expect_err("image embedding must fail when the host has no image model");
    assert_eq!(err.code, "CONFIG_INVALID");
    assert!(
        err.message.contains("[image]") && err.message.contains(VISION_MODEL),
        "the per-call error names the image lane and model: {}",
        err.message
    );
    assert!(
        err.message.contains("not an image one"),
        "the per-call error explains the host serves no image model: {}",
        err.message
    );
    assert_eq!(err.fields.get("lane"), Some(&json!("image")));
    assert_eq!(err.fields.get("model"), Some(&json!(VISION_MODEL)));

    // Cross-rerank opens the rerank lane on first use and reports its own
    // clear error too.
    let err = router
        .call(
            "search",
            &params([
                ("query", json!("alpha")),
                ("target", json!("concepts")),
                ("rank", json!("cross")),
                ("limit", json!(5)),
            ]),
        )
        .expect_err("rerank must fail when the host has no rerank model");
    assert_eq!(err.code, "CONFIG_INVALID");
    assert!(
        err.message.contains("[rerank]") && err.message.contains(RERANK_MODEL),
        "the per-call error names the rerank lane and model: {}",
        err.message
    );
    assert!(
        err.message.contains("not a reranker"),
        "the per-call error explains the host serves no reranker: {}",
        err.message
    );
    assert_eq!(err.fields.get("lane"), Some(&json!("rerank")));
    assert_eq!(err.fields.get("model"), Some(&json!(RERANK_MODEL)));

    let seen = seen.lock().unwrap();
    assert_eq!(
        seen.image_model_requests,
        vec!["/vision/v1/models".to_string()],
        "the image lane was resolved once, on its first use"
    );
    assert_eq!(
        seen.rerank_model_requests,
        vec!["/rr/v1/models".to_string()],
        "the rerank lane was resolved once, on its first use"
    );
    assert!(
        seen.image_posts.is_empty(),
        "no image embedding request reached the host: {:?}",
        seen.image_posts
    );
    assert!(
        seen.rerank_posts.is_empty(),
        "no rerank request reached the host: {:?}",
        seen.rerank_posts
    );
    drop(seen);

    // The failed lanes leave the graph open and its text lane usable.
    let rows = router
        .call(
            "search",
            &params([
                ("query", json!("alpha")),
                ("target", json!("concepts")),
                ("limit", json!(5)),
            ]),
        )
        .expect("text search still works after the per-call lane errors");
    assert!(rows.as_array().is_some_and(|rows| !rows.is_empty()));
}

#[test]
fn router_omitted_http_lanes_are_disabled_with_per_call_lane_errors() {
    let host =
        StubServer::start(
            |request| match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/text/v1/models") => text_models(TEXT_SPACE),
                ("POST", "/text/v1/embeddings") => text_embeddings(&request.body),
                ("POST", "/text/tokenize") => tokenize_reply(&request.body),
                _ => StubReply::json(404, json!({})),
            },
        );
    let dir = tempfile::tempdir().expect("temp dir");
    let bundle = dir.path().join("bundle");
    std::fs::create_dir_all(&bundle).expect("bundle");
    let mut base = base_settings(dir.path(), &bundle);
    base.mode = "omni".into();
    base.image_model_id = Some(VISION_MODEL.into());
    let settings = HttpBackend::new(HttpEndpoint::new(format!("{}/text", host.url)))
        .apply(&base)
        .expect("apply text-only backend");
    assert_eq!(settings.image_backend, "none");
    assert_eq!(settings.rerank_backend, "none");
    let router = Router::open(&settings).expect("open router");

    let alpha = write_markdown(
        &bundle,
        "alpha.md",
        "# Alpha\n\nalpha notes about vector spaces and graph search.\n",
    );
    ingest_markdown(&router, &alpha);

    std::fs::write(
        bundle.join("chart.png"),
        [0x89u8, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3],
    )
    .expect("write png");
    let chart = write_markdown(
        &bundle,
        "chart.md",
        "# Chart\n\n![sales chart](chart.png)\n\nquarterly sales figures.\n",
    );
    let err = router
        .call(
            "ingest",
            &params([("kind", json!("md")), ("md_path", json!(chart))]),
        )
        .expect_err("omitted image lane must be reported, not caption-fallback");
    assert_eq!(err.code, "CONFIG_INVALID");
    assert!(
        err.message.contains("[image]") && err.message.contains("disabled"),
        "{}",
        err.message
    );
    assert_eq!(err.fields.get("lane"), Some(&json!("image")));
    assert_eq!(err.fields.get("model"), Some(&json!(VISION_MODEL)));

    let err = router
        .call(
            "search",
            &params([
                ("query", json!("alpha")),
                ("target", json!("concepts")),
                ("rank", json!("cross")),
                ("limit", json!(5)),
            ]),
        )
        .expect_err("omitted rerank lane must be reported");
    assert_eq!(err.code, "CONFIG_INVALID");
    assert!(
        err.message.contains("[rerank]") && err.message.contains("disabled"),
        "{}",
        err.message
    );
    assert_eq!(err.fields.get("lane"), Some(&json!("rerank")));
    assert_eq!(err.fields.get("model"), Some(&json!(RERANK_MODEL)));
}
