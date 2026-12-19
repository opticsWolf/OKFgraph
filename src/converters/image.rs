//! Stage B `ingest` kind `image`: one small concept per standalone image.
//!
//! Every `ImageAsset` row is owned by a concept through `INCLUDES_ASSET`: the
//! re-import cleanup and `doctor --fix` delete unowned rows, and an image hit
//! reaches its concept through that edge. So this kind never writes an image
//! row itself. It copies the bytes into the bundle's asset store under a
//! content-derived id, and the concept it commits references them as
//! `![alt](okf-asset://<id>)`: the ordinary import pipeline (`commit` ->
//! `commit_parsed` -> `import_one` -> `ingest_concept_images`) does the
//! encoding, the upsert, the link and the pins, exactly as it does for a
//! markdown document. The same bytes ingested twice, or referenced from a
//! document, are one shared row.

use super::{
    check_extra, commit, counts, json_string, materialize_parsed, require_file,
    safe_materialize_id, slugify_topic,
};
use crate::embed::{EmbedderPool, Pools};
use crate::error::{OkfError, Result};
use crate::image_ingest::{sniff_signature, ASSET_STORE_DIRNAME};
use crate::ingest::{refresh_content_sig, Parsed};
use crate::model::{extra_value, normalize_tags};
use crate::pycompat::PyValue;
use crate::roots::Roots;
use crate::settings::Settings;
use crate::store::Store;
use serde_json::{Map, Value as Json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// The concept type a standalone image gets when the caller names none.
const DEFAULT_TYPE: &str = "image";
/// The id namespace these concepts live in by default.
const DEFAULT_FOLDER: &str = "images";
/// The formats `sniff_signature` recognises, for the refusals.
const ACCEPTED: &str = "png, jpeg, gif or webp";

/// One image file read from `image_path`, with the format its bytes name.
struct Source {
    file_name: String,
    mime: &'static str,
    data: Vec<u8>,
}

/// The concept-level parameters, resolved once and applied to every image.
struct Plan<'a> {
    caption: Option<&'a str>,
    title: Option<&'a str>,
    concept_type: &'a str,
    description: &'a str,
    tags: Vec<String>,
    extra: BTreeMap<String, Json>,
    materialize: bool,
}

pub(super) fn ingest_image(
    store: &Store,
    settings: &Settings,
    embedder: &EmbedderPool,
    pools: &Pools,
    params: &Map<String, Json>,
) -> Result<Json> {
    let path = require_file(
        params.get("image_path").and_then(Json::as_str),
        "image",
        "image file",
        "image_path",
    )?;
    let path = PathBuf::from(path);
    let directory = path.is_dir();
    let caption = text_param(params, "caption");
    let title = text_param(params, "title");
    let concept_id = json_string(params.get("concept_id")).filter(|value| !value.is_empty());
    let folder = text_param(params, "folder").map(|value| value.replace('\\', "/"));
    if folder.is_some() && concept_id.is_some() {
        // Like `thoughts`: two names for one id, one of them silently ignored.
        return Err(OkfError::new(
            "BAD_VALUE",
            "folder and concept_id both set where the image concept goes",
        )
        .op("ingest")
        .field("folder", Json::String(folder.clone().unwrap_or_default()))
        .field(
            "concept_id",
            Json::String(concept_id.clone().unwrap_or_default()),
        )
        .remedy("pass folder (the id prefix) or concept_id, not both"));
    }
    if directory {
        // One concept per file: nothing here could apply to only one of them.
        for (name, given) in [
            ("concept_id", &concept_id),
            ("title", &title),
            ("caption", &caption),
        ] {
            let Some(value) = given else {
                continue;
            };
            return Err(OkfError::new(
                "BAD_VALUE",
                format!(
                    "kind='image' ingests a directory one concept per file, so {name} cannot be \
                     per-file: the defaults name each concept"
                ),
            )
            .op("ingest")
            .field(name, Json::String(value.clone()))
            .remedy(
                "pass one image_path to name that concept, or drop these and take the per-file \
                 defaults",
            ));
        }
    }
    let (sources, skipped) = collect_sources(&path, directory)?;
    if sources.is_empty() {
        return Err(OkfError::new(
            "FILE_NOT_FOUND",
            format!("no {ACCEPTED} image in {}", path.display()),
        )
        .op("ingest")
        .field("path", Json::String(path.to_string_lossy().into_owned()))
        .field("skipped", Json::Array(skipped)));
    }
    let concept_type = text_param(params, "type").unwrap_or_else(|| DEFAULT_TYPE.to_string());
    let description = text_param(params, "description").unwrap_or_default();
    let plan = Plan {
        caption: caption.as_deref(),
        title: title.as_deref(),
        concept_type: &concept_type,
        description: &description,
        tags: params.get("tags").map(normalize_tags).unwrap_or_default(),
        extra: check_extra(params.get("extra"))?,
        materialize: params
            .get("materialize")
            .and_then(Json::as_bool)
            .unwrap_or(false),
    };
    let roots = Roots::from_settings(settings);
    let mut taken: BTreeMap<String, usize> = BTreeMap::new();
    let mut images = Vec::new();
    for source in &sources {
        let id = match &concept_id {
            Some(given) => given.clone(),
            None => default_concept_id(folder.as_deref(), source, &mut taken)?,
        };
        images.push(ingest_one(
            store, settings, embedder, pools, &roots, &plan, source, &id,
        )?);
    }
    if !directory {
        return Ok(images.into_iter().next().unwrap_or(Json::Null));
    }
    Ok(serde_json::json!({ "images": images, "skipped": skipped }))
}

/// A non-empty, trimmed string param: an empty value means "take the default",
/// as it does for the other kinds.
fn text_param(params: &Map<String, Json>, name: &str) -> Option<String> {
    json_string(params.get(name))
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn io_error(action: &str, path: &Path, err: &std::io::Error) -> OkfError {
    OkfError::new(
        "BAD_VALUE",
        format!("cannot {action} {}: {err}", path.display()),
    )
    .op("ingest")
    .field("path", Json::String(path.to_string_lossy().into_owned()))
    .remedy("pass a readable png, jpeg, gif or webp file")
}

fn file_name_of(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn read_source(path: &Path) -> Result<Source> {
    let data = fs::read(path).map_err(|err| io_error("read", path, &err))?;
    let Some(mime) = sniff_signature(&data) else {
        // The sniff, not the extension: a `.png` that is not one would import
        // as an image row with no bytes the vision lane can read.
        return Err(OkfError::new(
            "BAD_VALUE",
            format!("{} is not a {ACCEPTED} image", path.display()),
        )
        .op("ingest")
        .field("path", Json::String(path.to_string_lossy().into_owned()))
        .field("accepted", Json::String(ACCEPTED.into()))
        .remedy("pass an image file, or kind='md' for a document that references it"));
    };
    Ok(Source {
        file_name: file_name_of(path),
        mime,
        data,
    })
}

/// Every image `path` holds: the file itself, or the images directly inside a
/// directory (no recursion; name order, like the PDF folder expansion). What a
/// directory holds and this kind cannot take is reported, not refused.
fn collect_sources(path: &Path, directory: bool) -> Result<(Vec<Source>, Vec<Json>)> {
    if !directory {
        return Ok((vec![read_source(path)?], Vec::new()));
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(path)
        .map_err(|err| io_error("read the directory", path, &err))?
        .flatten()
        .map(|entry| entry.path())
        .collect();
    entries.sort_by_key(|entry| file_name_of(entry).to_lowercase());
    let mut sources = Vec::new();
    let mut skipped = Vec::new();
    for entry in entries {
        if !entry.is_file() {
            skipped.push(serde_json::json!({
                "file_name": file_name_of(&entry),
                "reason": "not a file: only the images directly inside this directory are \
                           ingested (no recursion)",
            }));
            continue;
        }
        match read_source(&entry) {
            Ok(source) => sources.push(source),
            Err(err) => skipped.push(serde_json::json!({
                "file_name": file_name_of(&entry),
                "reason": err.message,
            })),
        }
    }
    Ok((sources, skipped))
}

/// `<folder or "images">/<slug of the file stem>`, with the bibliography
/// kind's `~N` suffix when two files in one directory slug alike: one concept
/// per image, nothing overwritten.
fn default_concept_id(
    folder: Option<&str>,
    source: &Source,
    taken: &mut BTreeMap<String, usize>,
) -> Result<String> {
    let slug = {
        let value = slugify_topic(&stem_of(&source.file_name));
        if value.is_empty() {
            "untitled".to_string()
        } else {
            value
        }
    };
    let base = folder
        .map(|value| value.trim_matches('/'))
        .filter(|value| !value.is_empty())
        .unwrap_or(DEFAULT_FOLDER);
    let mut id = format!("{base}/{slug}");
    let count = taken.entry(id.clone()).or_insert(0);
    *count += 1;
    if *count > 1 {
        id = format!("{id}~{count}");
    }
    if !safe_materialize_id(&id) {
        return Err(OkfError::new(
            "BAD_VALUE",
            format!(
                "folder {base:?} is not a bundle sub-path (letters, digits, '_', '.', '-' and '/' \
                 only; no '..', not absolute; @alias/ names a root)"
            ),
        )
        .op("ingest")
        .field("folder", Json::String(base.into())));
    }
    Ok(id)
}

fn stem_of(file_name: &str) -> String {
    Path::new(file_name)
        .file_stem()
        .map(|value| value.to_string_lossy().into_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| file_name.to_string())
}

/// The asset store a concept's id lives under: a named root owns its own
/// `@alias/...` concepts, everything else the primary bundle root.
fn asset_root(roots: &Roots, concept_id: &str) -> Result<PathBuf> {
    let (alias, _) = crate::roots::split_namespaced(concept_id);
    if alias.is_empty() {
        return roots
            .root_for_alias("")
            .map(Path::to_path_buf)
            .ok_or_else(|| {
                OkfError::new(
                    "MISSING_PARAM",
                    "kind='image' needs a bundle root: the image bytes are copied into the \
                     bundle's _assets store and the concept references them there",
                )
                .op("ingest")
                .field("bundle_root", Json::Null)
                .remedy(
                    "open the router with bundle_root, or ingest a document that already \
                     references the image with kind='md'",
                )
            });
    }
    roots
        .root_for_alias(&alias)
        .map(Path::to_path_buf)
        .ok_or_else(|| {
            OkfError::new(
                "BAD_VALUE",
                format!("unknown root alias @{alias} in concept_id {concept_id:?}"),
            )
            .op("ingest")
            .field("concept_id", Json::String(concept_id.into()))
            .remedy("configure the root in [[roots]], or drop the @alias/ prefix")
        })
}

/// `<content hash>.<ext>`: the id every reference to these bytes shares, so a
/// second ingest or a document that references the same id is one row. The id
/// shape lives in `image_ingest` because the delete guard recognises it (and
/// hashes the file to confirm it): one helper, so the two cannot drift.
fn content_asset_id(source: &Source) -> String {
    crate::image_ingest::content_asset_id_for(&source.data, source.mime)
}

/// Copy the bytes into the root's asset store, and say whether this call put a
/// file there that was not there before.
///
/// The id is content-derived, so a file already at the name holds the same
/// bytes: a second ingest, or one the user placed for a markdown reference,
/// reuses it. `created` is what a commit that fails afterwards may undo — a
/// pre-existing file belongs to whoever wrote it and never goes with this call.
fn write_asset(root: &Path, asset_id: &str, data: &[u8]) -> Result<(PathBuf, bool)> {
    let Some(target) = crate::image_ingest::asset_file_path(root, asset_id) else {
        return Err(OkfError::internal(
            format!("image asset id {asset_id:?} is not a file name"),
            "std::path::PathBuf",
        )
        .op("ingest"));
    };
    if fs::read(&target).ok().as_deref() == Some(data) {
        return Ok((target, false));
    }
    let created = !target.exists();
    let store = root.join(ASSET_STORE_DIRNAME);
    fs::create_dir_all(&store).map_err(|err| io_error("create the asset store", &store, &err))?;
    fs::write(&target, data).map_err(|err| io_error("write the image asset", &target, &err))?;
    Ok((target, created))
}

/// Undo the copy [`write_asset`] made when the commit that would have owned it
/// failed.
///
/// The row keeps its own copy of the bytes in `data`, so the file is only
/// needed while a row with the id exists — or while a document on disk names
/// it, which is what a `materialize` that already wrote its markdown leaves
/// behind. Anything else is not this call's to remove. The copy it made is
/// content-addressed, which is the only shape the delete guard removes.
fn discard_uncommitted_asset(
    store: &Store,
    root: &Path,
    asset_id: &str,
    created: bool,
    referenced_on_disk: bool,
) {
    if !created || referenced_on_disk {
        return;
    }
    match store.image_asset_fingerprint(asset_id) {
        // A commit that failed after the row landed leaves the file the row
        // can be re-imported from.
        Ok(Some(_)) => {}
        Ok(None) => {
            crate::image_ingest::remove_asset_file(root, asset_id);
        }
        Err(err) => tracing::warn!(
            "cannot tell whether the failed ingest left image row {asset_id}: {}",
            err.message
        ),
    }
}

/// The alt text of the reference. A bracket or a newline would end the `![alt]`
/// early and lose the source, so they are flattened here; the caption's own
/// paragraph below the image keeps the text verbatim.
fn alt_text(value: &str) -> String {
    let cleaned: String = value
        .chars()
        .map(|ch| {
            if ch.is_control() || matches!(ch, '[' | ']') {
                ' '
            } else {
                ch
            }
        })
        .collect();
    let cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.is_empty() {
        "image".to_string()
    } else {
        cleaned
    }
}

/// The `Parsed` the import pipeline commits: a concept whose body is the
/// `okf-asset://` reference, plus the caption as a paragraph so the concept's
/// own text search finds it.
fn concept(
    source: &Source,
    concept_id: &str,
    asset_id: &str,
    root: &Path,
    plan: &Plan<'_>,
) -> Parsed {
    let alt = alt_text(plan.caption.unwrap_or(source.file_name.as_str()));
    let mut body = format!("![{alt}](okf-asset://{asset_id})\n");
    if let Some(caption) = plan.caption {
        body.push_str(&format!("\n{caption}\n"));
    }
    let mut authored: BTreeMap<String, PyValue> = BTreeMap::new();
    let mut extra: BTreeMap<String, String> = BTreeMap::new();
    for (key, value) in &plan.extra {
        let tagged = PyValue::from_golden(value);
        extra.insert(key.clone(), extra_value(&tagged));
        authored.insert(key.clone(), tagged);
    }
    let title = plan
        .title
        .map(str::to_string)
        .unwrap_or_else(|| stem_of(&source.file_name));
    let (alias, native) = crate::roots::split_namespaced(concept_id);
    let mut parsed = Parsed {
        id: concept_id.to_string(),
        title,
        concept_type: plan.concept_type.to_string(),
        description: Some(plan.description.to_string()),
        resource: None,
        tags: plan.tags.clone(),
        timestamp: None,
        authored,
        body,
        search_text_override: None,
        extra,
        sig: String::new(),
        // Where materialise would write it, so the concept's own directory is
        // the import's base dir whether or not a file is written.
        path: root.join(format!("{native}.md")),
        alias,
        // The root that owns the asset store: the import resolves the bytes
        // through it now and on every later re-import and sync.
        source_root: Some(root.to_path_buf()),
        synthetic: true,
    };
    refresh_content_sig(&mut parsed);
    parsed
}

fn asset_route(store: &Store, asset_id: &str) -> Result<String> {
    let rows = store.query(
        "MATCH (i:ImageAsset {id: $id}) RETURN i.embed_route AS route",
        vec![("id", lbug::Value::String(asset_id.into()))],
    )?;
    Ok(rows
        .first()
        .and_then(|row| row.get("route"))
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string())
}

#[allow(clippy::too_many_arguments)]
fn ingest_one(
    store: &Store,
    settings: &Settings,
    embedder: &EmbedderPool,
    pools: &Pools,
    roots: &Roots,
    plan: &Plan<'_>,
    source: &Source,
    concept_id: &str,
) -> Result<Json> {
    let root = asset_root(roots, concept_id)?;
    let asset_id = content_asset_id(source);
    let (asset_path, created) = write_asset(&root, &asset_id, &source.data)?;
    let parsed = concept(source, concept_id, &asset_id, &root, plan);
    let markdown_path = parsed.path.clone();
    let committed = if plan.materialize {
        materialize_parsed(store, settings, embedder, pools, &parsed, "ingest").map(|report| {
            report
                .get("concept_id")
                .and_then(Json::as_str)
                .unwrap_or(&parsed.id)
                .to_string()
        })
    } else {
        let id = parsed.id.clone();
        commit(store, settings, embedder, pools, parsed).map(|()| id)
    };
    let concept_id = match committed {
        Ok(concept_id) => concept_id,
        Err(err) => {
            // The copy is only needed by the row the commit would have written
            // (or by a markdown this call materialized), so a failure that
            // left neither takes it back.
            discard_uncommitted_asset(
                store,
                &root,
                &asset_id,
                created,
                plan.materialize && markdown_path.is_file(),
            );
            return Err(err);
        }
    };
    let (chunk_count, image_count) = counts(store, &concept_id)?;
    let title = plan
        .title
        .map(str::to_string)
        .unwrap_or_else(|| stem_of(&source.file_name));
    let mut entry = serde_json::json!({
        "concept_id": concept_id,
        "asset_id": asset_id,
        "file_name": source.file_name,
        "mime_type": source.mime,
        "route": asset_route(store, &asset_id)?,
        "image_count": image_count,
        "chunk_count": chunk_count,
        "title": title,
        "type": plan.concept_type,
        "tags": plan.tags,
        "asset_path": asset_path.to_string_lossy().into_owned(),
    });
    if plan.materialize {
        entry["materialized"] = Json::Bool(true);
        entry["path"] = Json::String(markdown_path.to_string_lossy().into_owned());
    }
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{Embedder, Task};
    use std::sync::{Arc, Mutex};

    const PNG: &[u8] = &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3];
    const GIF: &[u8] = b"GIF89a\x01\x00\x01\x00\x00";

    /// A text engine that records the texts it encodes, so a re-ingest can be
    /// shown to reach no image encode at all.
    struct RecordingText {
        model_id: String,
        encoded: Arc<Mutex<Vec<String>>>,
    }

    impl std::fmt::Debug for RecordingText {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("RecordingText").finish()
        }
    }

    impl Embedder for RecordingText {
        fn encode(&self, text: &str, _task: Task) -> Result<Vec<f32>> {
            self.encoded
                .lock()
                .expect("encoded lock")
                .push(text.to_string());
            Ok(vec![1.0; 3])
        }
        fn encode_many(&self, texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            self.encoded
                .lock()
                .expect("encoded lock")
                .extend(texts.iter().cloned());
            Ok(texts.iter().map(|_| vec![1.0; 3]).collect())
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
        }
        fn dim(&self) -> usize {
            3
        }
        fn model_id(&self) -> &str {
            &self.model_id
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            "fp32"
        }
        fn max_len(&self) -> usize {
            512
        }
    }

    struct Fixture {
        dir: tempfile::TempDir,
        store: Store,
        settings: Settings,
        embedder: EmbedderPool,
        pools: Pools,
        text: Arc<RecordingText>,
    }

    impl Fixture {
        fn new(mode: &str) -> Self {
            let dir = tempfile::tempdir().expect("temp dir");
            let db = dir.path().join("graph.db");
            Store::init(&db, 3).expect("init");
            let bundle = dir.path().join("bundle");
            fs::create_dir_all(&bundle).expect("bundle");
            let settings = Settings {
                db_path: db.to_string_lossy().into_owned(),
                embedding_dim: 3,
                model_id: "google/embeddinggemma-2".into(),
                mode: mode.into(),
                bundle_root: Some(bundle.to_string_lossy().into_owned()),
                ..Settings::default()
            };
            let store = Store::open_writable(&settings).expect("store");
            let text = Arc::new(RecordingText {
                model_id: "google/embeddinggemma-2".into(),
                encoded: Arc::new(Mutex::new(Vec::new())),
            });
            let embedder = EmbedderPool::new();
            embedder.preload(Arc::clone(&text) as Arc<dyn Embedder>);
            Self {
                dir,
                store,
                settings,
                embedder,
                pools: Pools::new(),
                text,
            }
        }

        fn bundle(&self) -> PathBuf {
            self.dir.path().join("bundle")
        }

        fn write(&self, name: &str, data: &[u8]) -> String {
            let path = self.dir.path().join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("source dir");
            }
            fs::write(&path, data).expect("source file");
            path.to_string_lossy().into_owned()
        }

        fn ingest(&self, params: &[(&str, Json)]) -> Result<Json> {
            let mut map = Map::new();
            for (key, value) in params {
                map.insert((*key).to_string(), value.clone());
            }
            map.insert("kind".into(), Json::String("image".into()));
            ingest_image(
                &self.store,
                &self.settings,
                &self.embedder,
                &self.pools,
                &map,
            )
        }

        fn asset_file(&self, asset_id: &str) -> PathBuf {
            self.bundle().join(ASSET_STORE_DIRNAME).join(asset_id)
        }

        fn count(&self, sql: &str) -> i64 {
            self.store
                .query(sql, vec![])
                .expect("count")
                .first()
                .and_then(|row| row.get("n"))
                .and_then(Json::as_i64)
                .unwrap_or(0)
        }

        fn count_concepts(&self) -> i64 {
            self.count("MATCH (c:Concept) RETURN count(c) AS n")
        }

        fn links(&self, asset_id: &str) -> i64 {
            self.store
                .query(
                    "MATCH (c:Concept)-[:INCLUDES_ASSET]->(i:ImageAsset {id: $id}) \
                     RETURN count(c) AS n",
                    vec![("id", lbug::Value::String(asset_id.into()))],
                )
                .expect("links")
                .first()
                .and_then(|row| row.get("n"))
                .and_then(Json::as_i64)
                .unwrap_or(0)
        }

        fn asset_rows(&self) -> i64 {
            self.store.count_image_assets().expect("assets")
        }

        fn asset_has_data(&self, asset_id: &str) -> bool {
            self.store
                .image_asset_fingerprint(asset_id)
                .expect("fingerprint")
                .is_some_and(|state| state.has_data)
        }

        fn asset_row(&self, asset_id: &str) -> Map<String, Json> {
            self.store
                .query(
                    "MATCH (i:ImageAsset {id: $id}) RETURN i.file_name AS file_name, \
                     i.mime_type AS mime_type, i.alt_text AS alt_text, i.caption AS caption, \
                     i.embed_route AS route",
                    vec![("id", lbug::Value::String(asset_id.into()))],
                )
                .expect("row")
                .into_iter()
                .next()
                .expect("one row")
        }

        fn encodes(&self, text: &str) -> usize {
            self.text
                .encoded
                .lock()
                .expect("encoded lock")
                .iter()
                .filter(|encoded| encoded.as_str() == text)
                .count()
        }

        #[cfg(any(feature = "vision", feature = "external"))]
        fn pins(&self) -> (Option<String>, Option<i64>, Option<String>) {
            (
                self.store.meta_text("embedding_image_model").expect("pin"),
                self.store
                    .meta_int("embedding_image_precision")
                    .expect("pin"),
                self.store.meta_text("embedding_image_space").expect("pin"),
            )
        }
    }

    #[test]
    fn a_single_png_becomes_one_concept_with_the_caption() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("caption", Json::String("the logo".into())),
                ("tags", serde_json::json!(["brand", "logo"])),
            ])
            .expect("ingest");
        assert_eq!(report["concept_id"], "images/logo");
        assert_eq!(report["title"], "logo");
        assert_eq!(report["type"], "image");
        assert_eq!(report["image_count"], 1);
        assert_eq!(
            report["chunk_count"],
            fixture
                .store
                .get_chunks("images/logo")
                .expect("chunks")
                .len()
        );
        assert_eq!(report["route"], "text");
        assert_eq!(report["mime_type"], "image/png");
        assert_eq!(report["file_name"], "logo.png");
        assert_eq!(report["tags"], serde_json::json!(["brand", "logo"]));
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        assert!(asset_id.ends_with(".png"), "{asset_id}");
        // The asset store holds the bytes under the id the concept references.
        assert_eq!(
            fs::read(fixture.asset_file(&asset_id)).expect("asset file"),
            PNG
        );
        assert_eq!(
            report["asset_path"],
            fixture.asset_file(&asset_id).to_string_lossy().as_ref()
        );
        // One row, linked by the concept, on the caption route with the caption.
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(fixture.links(&asset_id), 1);
        let row = fixture.asset_row(&asset_id);
        assert_eq!(row["route"], "text");
        assert_eq!(row["caption"], "the logo");
        assert_eq!(row["alt_text"], "the logo");
        assert_eq!(row["mime_type"], "image/png");
        // The body references the asset and repeats the caption as text.
        let body = fixture
            .store
            .concept_raw("images/logo")
            .expect("concept")
            .and_then(|row| row.get("body").and_then(Json::as_str).map(str::to_string))
            .expect("body");
        assert_eq!(
            body,
            format!("![the logo](okf-asset://{asset_id})\n\nthe logo\n")
        );
        // The concept's own text search finds the caption.
        let chunks = fixture.store.get_chunks("images/logo").expect("chunks");
        assert!(
            chunks.iter().any(|chunk| chunk
                .get("chunk_text")
                .and_then(Json::as_str)
                .is_some_and(|text| text.contains("the logo"))),
            "{chunks:?}"
        );
    }

    #[test]
    fn the_same_image_twice_is_one_row_and_no_second_encode() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let params = [
            ("image_path", Json::String(path)),
            ("caption", Json::String("the logo".into())),
        ];
        let first = fixture.ingest(&params).expect("first");
        let second = fixture.ingest(&params).expect("second");
        assert_eq!(first["asset_id"], second["asset_id"]);
        assert_eq!(first["concept_id"], second["concept_id"]);
        assert_eq!(fixture.asset_rows(), 1);
        // The row already carried this caption's hash: nothing re-encoded it.
        assert_eq!(fixture.encodes("the logo"), 1);
    }

    #[test]
    fn two_concepts_and_a_document_share_one_row() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let one = fixture
            .ingest(&[
                ("image_path", Json::String(path.clone())),
                ("concept_id", Json::String("brand/one".into())),
            ])
            .expect("one");
        let two = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("concept_id", Json::String("brand/two".into())),
            ])
            .expect("two");
        assert_eq!(one["asset_id"], two["asset_id"]);
        let asset_id = one["asset_id"].as_str().expect("asset id").to_string();
        assert_eq!(fixture.asset_rows(), 1);
        // A markdown document that references the same stored id links it too.
        let markdown = fixture.write(
            "notes/ref.md",
            format!("---\ntitle: Ref\n---\n\n![shared](okf-asset://{asset_id})\n").as_bytes(),
        );
        crate::ingest::import_files(
            &fixture.store,
            &fixture.settings,
            &fixture.embedder,
            &fixture.pools,
            &[markdown],
        )
        .expect("import");
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(fixture.links(&asset_id), 3);
    }

    #[test]
    fn a_directory_is_one_concept_per_image_and_lists_what_it_skips() {
        let fixture = Fixture::new("text");
        let dir = fixture.dir.path().join("pics");
        fs::create_dir_all(dir.join("nested")).expect("dir");
        fs::write(dir.join("b.png"), PNG).expect("png");
        fs::write(dir.join("a.gif"), GIF).expect("gif");
        fs::write(dir.join("notes.txt"), b"not an image").expect("txt");
        let report = fixture
            .ingest(&[(
                "image_path",
                Json::String(dir.to_string_lossy().into_owned()),
            )])
            .expect("ingest");
        let images = report["images"].as_array().expect("images");
        assert_eq!(images.len(), 2);
        // Name order, like the PDF folder expansion.
        assert_eq!(images[0]["concept_id"], "images/a");
        assert_eq!(images[0]["mime_type"], "image/gif");
        assert_eq!(images[1]["concept_id"], "images/b");
        assert_eq!(images[1]["mime_type"], "image/png");
        assert_eq!(fixture.asset_rows(), 2);
        let skipped = report["skipped"].as_array().expect("skipped");
        let names: Vec<&str> = skipped
            .iter()
            .filter_map(|entry| entry["file_name"].as_str())
            .collect();
        assert_eq!(names, ["nested", "notes.txt"]);
        // Per-file defaults only: nothing that names one file applies.
        let err = fixture
            .ingest(&[
                (
                    "image_path",
                    Json::String(dir.to_string_lossy().into_owned()),
                ),
                ("caption", Json::String("a caption".into())),
            ])
            .expect_err("refuses a directory caption");
        assert_eq!(err.code, "BAD_VALUE");
        assert!(err.message.contains("caption"), "{}", err.message);
    }

    #[test]
    fn folder_sets_the_id_prefix_and_is_refused_beside_a_concept_id() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[
                ("image_path", Json::String(path.clone())),
                ("folder", Json::String("brand".into())),
            ])
            .expect("ingest");
        assert_eq!(report["concept_id"], "brand/logo");
        let err = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("folder", Json::String("brand".into())),
                ("concept_id", Json::String("brand/other".into())),
            ])
            .expect_err("two names for one id");
        assert_eq!(err.code, "BAD_VALUE");
        assert!(err.message.contains("concept_id"), "{}", err.message);
    }

    #[test]
    fn a_missing_or_foreign_path_writes_nothing() {
        let fixture = Fixture::new("text");
        let err = fixture.ingest(&[]).expect_err("missing path");
        assert_eq!(err.code, "MISSING_PARAM");
        assert!(err.message.contains("image_path"), "{}", err.message);
        let foreign = fixture.write("notes.txt", b"just text");
        let err = fixture
            .ingest(&[("image_path", Json::String(foreign))])
            .expect_err("not an image");
        assert_eq!(err.code, "BAD_VALUE");
        assert_eq!(fixture.asset_rows(), 0);
        assert_eq!(fixture.count_concepts(), 0);
        assert!(!fixture.bundle().join(ASSET_STORE_DIRNAME).exists());
    }

    /// The vision lane the tests preload: paired with the graph's text model,
    /// with a space of its own, so `mode=omni` reaches it.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct PairedVision;

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for PairedVision {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PairedVision").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl crate::embed::VisionEncoder for PairedVision {
        fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
            Ok(vec![data.len() as f32; 3])
        }
        fn model_id(&self) -> &str {
            "google/embeddinggemma-2-vision"
        }
        fn dim(&self) -> usize {
            3
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            "fp32"
        }
        fn space(&self) -> Option<String> {
            Some("vision-space".into())
        }
        fn text_partner(&self) -> Option<&str> {
            Some("google/embeddinggemma-2")
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    fn vision_fixture(mode: &str) -> Fixture {
        let fixture = Fixture::new(mode);
        fixture
            .pools
            .vision
            .preload(Arc::new(PairedVision) as Arc<dyn crate::embed::VisionEncoder>);
        fixture
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn omni_takes_the_vision_lane_and_writes_the_pins() {
        let fixture = vision_fixture("omni");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("caption", Json::String("the logo".into())),
            ])
            .expect("ingest");
        assert_eq!(report["route"], "vision-onnx");
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        assert_eq!(fixture.asset_row(&asset_id)["route"], "vision-onnx");
        let (model, precision, space) = fixture.pins();
        assert_eq!(model.as_deref(), Some("google/embeddinggemma-2-vision"));
        assert_eq!(precision, Some(32));
        assert_eq!(space.as_deref(), Some("vision-space"));
    }

    /// Deleting the concept the image was ingested as, then purging it, takes
    /// the row with it: nothing else links it, and the vision pins go with the
    /// last vision row.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn purging_the_concept_takes_the_row_and_the_pins() {
        let fixture = vision_fixture("omni");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[("image_path", Json::String(path))])
            .expect("ingest");
        let concept_id = report["concept_id"].as_str().expect("id").to_string();
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        assert_eq!(fixture.asset_rows(), 1);
        assert!(crate::purge::soft_delete(&fixture.store, &concept_id).expect("soft delete"));
        // An explicit window past the retention purges what the ops call left
        // in the deleted list.
        crate::purge::purge_deleted(&fixture.store, Some(-1)).expect("purge");
        assert_eq!(fixture.asset_rows(), 0);
        assert_eq!(fixture.links(&asset_id), 0);
        let (model, precision, space) = fixture.pins();
        assert_eq!(model, None);
        assert_eq!(precision, None);
        assert_eq!(space, None);
    }

    #[test]
    fn a_deleted_asset_file_is_rewritten_and_nothing_is_lost() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let params = [
            ("image_path", Json::String(path)),
            ("caption", Json::String("the logo".into())),
        ];
        let report = fixture.ingest(&params).expect("ingest");
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        fs::remove_file(fixture.asset_file(&asset_id)).expect("remove asset");
        let again = fixture.ingest(&params).expect("re-ingest");
        assert_eq!(again["asset_id"], report["asset_id"]);
        // The source still held the bytes: the store copy comes back, and the
        // row's hash matched, so nothing was re-encoded and the row kept its
        // stored bytes.
        assert_eq!(
            fs::read(fixture.asset_file(&asset_id)).expect("asset file"),
            PNG
        );
        assert_eq!(fixture.asset_rows(), 1);
        assert!(fixture.asset_has_data(&asset_id));
        assert_eq!(fixture.encodes("the logo"), 1);
    }

    #[test]
    fn materialize_writes_the_markdown_that_names_the_asset() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("caption", Json::String("the logo".into())),
                ("materialize", Json::Bool(true)),
            ])
            .expect("ingest");
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        assert_eq!(report["materialized"], Json::Bool(true));
        let written = report["path"].as_str().expect("path").to_string();
        assert_eq!(
            fs::canonicalize(&written).expect("written"),
            fs::canonicalize(fixture.bundle().join("images").join("logo.md")).expect("expected")
        );
        let text = fs::read_to_string(&written).expect("materialized file");
        assert!(
            text.contains(&format!("![the logo](okf-asset://{asset_id})")),
            "{text}"
        );
        assert!(text.contains("type: image"), "{text}");
        assert_eq!(fixture.asset_rows(), 1);
        // The file and the graph agree: re-importing it is the same concept
        // with the same signature, not a new one.
        let sig = |store: &Store| {
            store
                .concept_raw("images/logo")
                .expect("concept")
                .and_then(|row| {
                    row.get("content_sig")
                        .and_then(Json::as_str)
                        .map(str::to_string)
                })
                .expect("sig")
        };
        let before = sig(&fixture.store);
        crate::ingest::import_files(
            &fixture.store,
            &fixture.settings,
            &fixture.embedder,
            &fixture.pools,
            &[written],
        )
        .expect("re-import");
        assert_eq!(sig(&fixture.store), before);
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(fixture.links(&asset_id), 1);
    }

    // =====================================================================
    // `_assets` cleanup: the file copy of an image row goes when the row goes,
    // and a commit that fails after the copy takes back the copy it made.
    // Kept as one block so an unrelated edit to the tests above merges cleanly.
    // =====================================================================

    /// An engine that refuses every encode, so an ingest can copy its bytes
    /// and then never commit them: the failed-commit cases need nothing else.
    #[derive(Debug)]
    struct FailingText;

    impl Embedder for FailingText {
        fn encode(&self, _text: &str, _task: Task) -> Result<Vec<f32>> {
            Err(OkfError::new(
                "CONVERSION_FAILED",
                "this engine fails every encode on purpose",
            ))
        }
        fn encode_many(&self, _texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            Err(OkfError::new(
                "CONVERSION_FAILED",
                "this engine fails every encode on purpose",
            ))
        }
        fn count_tokens(&self, _text: &str) -> Result<usize> {
            Ok(1)
        }
        fn dim(&self) -> usize {
            3
        }
        fn model_id(&self) -> &str {
            "google/embeddinggemma-2"
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            "fp32"
        }
        fn max_len(&self) -> usize {
            512
        }
    }

    impl Fixture {
        /// The same fixture, with an engine no commit can get past.
        fn with_failing_engine(mode: &str) -> Self {
            let mut fixture = Self::new(mode);
            fixture.embedder = EmbedderPool::new();
            fixture
                .embedder
                .preload(Arc::new(FailingText) as Arc<dyn Embedder>);
            fixture
        }

        /// The id `ingest` derives for these bytes, for a test that has to put
        /// the file there before the ingest runs.
        fn asset_id_of(data: &[u8], mime: &'static str) -> String {
            content_asset_id(&Source {
                file_name: "logo.png".into(),
                mime,
                data: data.to_vec(),
            })
        }

        /// Add a named root beside the primary bundle, the way a `[[roots]]`
        /// entry reaches the settings, and hand back where it lives: its own
        /// `_assets` store is what an `@alias/...` concept writes into.
        ///
        /// The roots are read from the settings the store was opened with —
        /// that is where a deployment's `[[roots]]` comes from — so the store
        /// is reopened over the updated settings.
        fn with_named_root(mut self, alias: &str) -> (Self, PathBuf) {
            let path = self.dir.path().join(alias);
            fs::create_dir_all(&path).expect("named root");
            self.settings
                .roots
                .insert(alias.to_string(), path.to_string_lossy().into_owned());
            drop(std::mem::replace(
                &mut self.store,
                Store::open_writable(&self.settings).expect("store with roots"),
            ));
            (self, path)
        }
    }

    /// The concept that owned the row was its last link: the `_assets` file
    /// goes with it, and the purge that did it leaves no error behind.
    #[test]
    fn deleting_the_sole_owner_of_an_asset_removes_its_file() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[("image_path", Json::String(path))])
            .expect("ingest");
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        let file = fixture.asset_file(&asset_id);
        assert!(file.is_file(), "{file:?}");
        assert!(crate::purge::soft_delete(&fixture.store, "images/logo").expect("soft delete"));
        assert_eq!(fixture.asset_rows(), 0);
        assert!(
            !file.exists(),
            "the last owner took its stored copy with it: {file:?}"
        );
    }

    /// Two concepts of the same bytes are one row: deleting the first leaves
    /// the file the second still needs, deleting the second removes it.
    #[test]
    fn a_shared_asset_file_stays_until_the_last_owner_goes() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let ingest = |concept_id: &str| {
            fixture
                .ingest(&[
                    ("image_path", Json::String(path.clone())),
                    ("concept_id", Json::String(concept_id.into())),
                ])
                .expect("ingest")
        };
        let one = ingest("brand/one");
        let two = ingest("brand/two");
        assert_eq!(one["asset_id"], two["asset_id"]);
        let asset_id = one["asset_id"].as_str().expect("asset id").to_string();
        let file = fixture.asset_file(&asset_id);
        assert_eq!(fixture.links(&asset_id), 2);
        crate::purge::soft_delete(&fixture.store, "brand/one").expect("delete one");
        assert_eq!(fixture.asset_rows(), 1);
        assert!(file.is_file(), "brand/two still links the row: {file:?}");
        crate::purge::soft_delete(&fixture.store, "brand/two").expect("delete two");
        assert_eq!(fixture.asset_rows(), 0);
        assert!(!file.exists(), "the last owner took the file: {file:?}");
    }

    /// The same bytes in two roots: an `@alias/...` concept copies them into
    /// that root's own `_assets` store, so one shared row can have one file per
    /// root. The files belong to the row, so one owner keeps both and the last
    /// owner removes both.
    #[test]
    fn a_shared_asset_in_two_roots_keeps_both_files_until_the_last_owner() {
        let (fixture, named) = Fixture::new("text").with_named_root("named");
        let path = fixture.write("logo.png", PNG);
        let primary = fixture
            .ingest(&[
                ("image_path", Json::String(path.clone())),
                ("concept_id", Json::String("brand/one".into())),
            ])
            .expect("primary concept");
        let aliased = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("concept_id", Json::String("@named/two".into())),
            ])
            .expect("alias concept");
        assert_eq!(primary["asset_id"], aliased["asset_id"]);
        let asset_id = primary["asset_id"].as_str().expect("asset id").to_string();
        assert_eq!(fixture.asset_rows(), 1, "one row for the same bytes");
        assert_eq!(fixture.links(&asset_id), 2);
        // Each concept wrote its own root's store, and the result names it.
        let in_primary = fixture.asset_file(&asset_id);
        let in_named = named.join(ASSET_STORE_DIRNAME).join(&asset_id);
        assert_eq!(
            primary["asset_path"].as_str().expect("path"),
            in_primary.to_string_lossy().as_ref()
        );
        assert_eq!(
            aliased["asset_path"].as_str().expect("path"),
            in_named.to_string_lossy().as_ref()
        );
        assert!(in_primary.is_file() && in_named.is_file());

        // The alias concept goes first: the primary one still links the row, so
        // both copies stay.
        crate::purge::soft_delete(&fixture.store, "@named/two").expect("delete the alias concept");
        assert_eq!(fixture.asset_rows(), 1);
        assert!(in_primary.is_file(), "brand/one still links the row");
        assert!(in_named.is_file(), "brand/one still links the row");

        // The last owner goes: the row goes, and so does every root's copy.
        crate::purge::soft_delete(&fixture.store, "brand/one").expect("delete the primary concept");
        assert_eq!(fixture.asset_rows(), 0);
        assert!(!in_primary.exists(), "the primary root's copy went");
        assert!(!in_named.exists(), "the named root's copy went");
    }

    /// `_assets` predates `kind="image"`: a bundle may hold a hand-named file a
    /// user put there for a markdown reference. That file is data, not a cache
    /// of any row, so it stays when its last reference goes — and re-adding the
    /// reference still works.
    #[test]
    fn a_hand_named_asset_file_survives_the_last_reference() {
        let fixture = Fixture::new("text");
        let store = fixture.bundle().join(ASSET_STORE_DIRNAME);
        fs::create_dir_all(&store).expect("asset store");
        let hand_named = store.join("logo.png");
        fs::write(&hand_named, PNG).expect("hand-named asset");
        let with = b"---\ntitle: Ref\n---\n\n![hand placed](okf-asset://logo.png)\n";
        let without = b"---\ntitle: Ref\n---\n\nno image here\n";
        let document = fixture.write("bundle/notes/ref.md", with);
        let import = |path: &String| {
            crate::ingest::import_files(
                &fixture.store,
                &fixture.settings,
                &fixture.embedder,
                &fixture.pools,
                std::slice::from_ref(path),
            )
            .expect("import");
        };

        import(&document);
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(fixture.links("logo.png"), 1);
        assert!(hand_named.is_file());

        // The document drops the reference: the import removes the row, and the
        // file the user placed is none of its business.
        fs::write(&document, without).expect("rewrite the document");
        import(&document);
        assert_eq!(fixture.asset_rows(), 0);
        assert!(
            hand_named.is_file(),
            "a hand-named file is user data, not a cache: {hand_named:?}"
        );

        // Re-adding the reference still works: the bytes are still on disk.
        fs::write(&document, with).expect("rewrite the document");
        import(&document);
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(fixture.links("logo.png"), 1);

        // Deleting the document is the other path that removes the row.
        crate::purge::soft_delete(&fixture.store, "notes/ref").expect("delete the document");
        assert_eq!(fixture.asset_rows(), 0);
        assert!(
            hand_named.is_file(),
            "deleting the document left the user's file alone: {hand_named:?}"
        );
    }

    /// The re-import orphan path is the other way a row loses its last link: a
    /// document that stops referencing the id deletes the row, and the file
    /// that was its copy goes with it.
    #[test]
    fn the_import_orphan_path_removes_the_file_too() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("concept_id", Json::String("brand/one".into())),
            ])
            .expect("ingest");
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        let file = fixture.asset_file(&asset_id);
        let document = fixture.write(
            "notes/ref.md",
            format!("---\ntitle: Ref\n---\n\n![shared](okf-asset://{asset_id})\n").as_bytes(),
        );
        crate::ingest::import_files(
            &fixture.store,
            &fixture.settings,
            &fixture.embedder,
            &fixture.pools,
            std::slice::from_ref(&document),
        )
        .expect("import");
        assert_eq!(fixture.links(&asset_id), 2);

        // The image concept goes first: the document still owns the row.
        crate::purge::soft_delete(&fixture.store, "brand/one").expect("delete");
        assert_eq!(fixture.asset_rows(), 1);
        assert!(file.is_file(), "the document still links the row: {file:?}");

        // The document drops the reference on its next import: the row is
        // orphaned, so the import removes it and its file.
        fixture.write("notes/ref.md", b"---\ntitle: Ref\n---\n\nno image here\n");
        crate::ingest::import_files(
            &fixture.store,
            &fixture.settings,
            &fixture.embedder,
            &fixture.pools,
            &[document],
        )
        .expect("re-import");
        assert_eq!(fixture.asset_rows(), 0);
        assert_eq!(fixture.links(&asset_id), 0);
        assert!(!file.exists(), "the orphan path took the file: {file:?}");
    }

    /// `doctor --fix` sweeps the image rows no concept links: the files of the
    /// rows it removed go with them.
    #[test]
    fn the_doctor_sweep_removes_the_file_of_the_row_it_removes() {
        let fixture = Fixture::new("text");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[("image_path", Json::String(path))])
            .expect("ingest");
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        let file = fixture.asset_file(&asset_id);
        // An older replacement lost the link before the row could be reference
        // counted: the row is still there and nothing links it.
        fixture
            .store
            .write(
                "MATCH (:Concept {id: 'images/logo'})-[r:INCLUDES_ASSET]->(:ImageAsset) DELETE r",
                vec![],
            )
            .expect("unlink");
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(
            fixture
                .store
                .sweep_orphan_image_assets()
                .expect("doctor sweep"),
            1
        );
        assert_eq!(fixture.asset_rows(), 0);
        assert!(!file.exists(), "the sweep took the file: {file:?}");
    }

    /// A commit that fails after the copy leaves nothing behind: the bytes the
    /// concept would have referenced have no row, so the copy this call made is
    /// the only stray thing there is.
    #[test]
    fn a_failed_commit_leaves_no_stray_asset_file() {
        let fixture = Fixture::with_failing_engine("text");
        let path = fixture.write("logo.png", PNG);
        let asset_id = Fixture::asset_id_of(PNG, "image/png");
        let err = fixture
            .ingest(&[("image_path", Json::String(path))])
            .expect_err("no commit without an encode");
        assert_eq!(err.code, "CONVERSION_FAILED", "{}", err.message);
        assert_eq!(fixture.asset_rows(), 0);
        assert_eq!(fixture.count_concepts(), 0);
        assert!(
            !fixture.asset_file(&asset_id).exists(),
            "the failed commit took back the copy it made"
        );
    }

    /// The other half: a file that was already there (a second ingest, or one
    /// the user placed for a markdown reference) is not this call's to remove,
    /// so a commit that fails after reusing it leaves it alone.
    #[test]
    fn a_failed_commit_keeps_the_asset_file_it_found() {
        let fixture = Fixture::with_failing_engine("text");
        let path = fixture.write("logo.png", PNG);
        let asset_id = Fixture::asset_id_of(PNG, "image/png");
        let file = fixture.asset_file(&asset_id);
        fs::create_dir_all(file.parent().expect("asset store")).expect("asset store");
        fs::write(&file, PNG).expect("placed asset");
        let err = fixture
            .ingest(&[("image_path", Json::String(path))])
            .expect_err("no commit without an encode");
        assert_eq!(err.code, "CONVERSION_FAILED", "{}", err.message);
        assert_eq!(fixture.asset_rows(), 0);
        assert_eq!(fs::read(&file).expect("kept asset"), PNG);
    }

    // -----------------------------------------------------------------------
    // `@alias/...` concept ids: the named root owns the asset store
    //
    // `asset_root` sends the bytes to the root the alias names, and refuses an
    // alias no `[[roots]]` entry defines, so a namespaced concept, its asset
    // file and its row all live under that root and never under the primary one.
    // -----------------------------------------------------------------------

    /// Adds a configured second root to the fixture, as a router opened with
    /// `[[roots]]` gives: a sibling of the primary bundle root, so the two
    /// trees do not overlap.
    fn configure_alias_root(fixture: &mut Fixture, alias: &str) -> PathBuf {
        let root = fixture.dir.path().join(alias);
        fs::create_dir_all(&root).expect("alias root");
        fixture
            .settings
            .roots
            .insert(alias.to_string(), root.to_string_lossy().into_owned());
        root
    }

    /// The concepts that link `asset_id`, so a namespaced ingest is shown to
    /// link its own concept and not another one.
    fn linked_concepts(fixture: &Fixture, asset_id: &str) -> Vec<String> {
        fixture
            .store
            .query(
                "MATCH (c:Concept)-[:INCLUDES_ASSET]->(i:ImageAsset {id: $id}) RETURN c.id AS id",
                vec![("id", lbug::Value::String(asset_id.into()))],
            )
            .expect("links")
            .into_iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect()
    }

    #[test]
    fn an_alias_concept_keeps_its_asset_under_the_alias_root() {
        let mut fixture = Fixture::new("text");
        let alias_root = configure_alias_root(&mut fixture, "work");
        let path = fixture.write("logo.png", PNG);
        let params = [
            ("image_path", Json::String(path)),
            ("concept_id", Json::String("@work/pics/logo".into())),
            ("caption", Json::String("the logo".into())),
        ];
        let report = fixture.ingest(&params).expect("ingest");
        assert_eq!(report["concept_id"], "@work/pics/logo");
        assert_eq!(report["title"], "logo");
        assert_eq!(report["route"], "text");
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        // The alias root's store holds the bytes, under the id the body names.
        let alias_asset = alias_root.join(ASSET_STORE_DIRNAME).join(&asset_id);
        assert_eq!(fs::read(&alias_asset).expect("alias asset file"), PNG);
        assert_eq!(report["asset_path"], alias_asset.to_string_lossy().as_ref());
        // The primary root's store was never even created.
        assert!(!fixture.bundle().join(ASSET_STORE_DIRNAME).exists());
        // The concept exists under the namespaced id and owns the row.
        let body = fixture
            .store
            .concept_raw("@work/pics/logo")
            .expect("concept")
            .and_then(|row| row.get("body").and_then(Json::as_str).map(str::to_string))
            .expect("concept exists");
        assert_eq!(
            body,
            format!("![the logo](okf-asset://{asset_id})\n\nthe logo\n")
        );
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(linked_concepts(&fixture, &asset_id), ["@work/pics/logo"]);
        let row = fixture.asset_row(&asset_id);
        assert_eq!(row["caption"], "the logo");
        assert_eq!(row["alt_text"], "the logo");
        assert_eq!(row["mime_type"], "image/png");
        assert_eq!(report["image_count"], 1);
        // Re-ingest: the same concept and row, nothing encoded or written anew.
        let again = fixture.ingest(&params).expect("re-ingest");
        assert_eq!(again["asset_id"], report["asset_id"]);
        assert_eq!(again["concept_id"], "@work/pics/logo");
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(fixture.count_concepts(), 1);
        assert_eq!(linked_concepts(&fixture, &asset_id), ["@work/pics/logo"]);
        assert_eq!(fixture.encodes("the logo"), 1);
        assert!(!fixture.bundle().join(ASSET_STORE_DIRNAME).exists());
    }

    #[test]
    fn materialize_under_an_alias_writes_the_markdown_in_that_root() {
        let mut fixture = Fixture::new("text");
        let alias_root = configure_alias_root(&mut fixture, "work");
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("concept_id", Json::String("@work/pics/logo".into())),
                ("caption", Json::String("the logo".into())),
                ("materialize", Json::Bool(true)),
            ])
            .expect("ingest");
        assert_eq!(report["materialized"], Json::Bool(true));
        assert_eq!(report["concept_id"], "@work/pics/logo");
        let written = PathBuf::from(report["path"].as_str().expect("path"));
        assert_eq!(
            fs::canonicalize(&written).expect("written"),
            fs::canonicalize(alias_root.join("pics").join("logo.md")).expect("expected")
        );
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        let text = fs::read_to_string(&written).expect("materialized file");
        assert!(
            text.contains(&format!("![the logo](okf-asset://{asset_id})")),
            "{text}"
        );
        // The file names the concept the way the graph does: title and type.
        assert!(text.contains("title: logo"), "{text}");
        assert!(text.contains("type: image"), "{text}");
        // The bytes and the markdown are both the alias root's; the primary
        // root got neither.
        assert!(alias_root
            .join(ASSET_STORE_DIRNAME)
            .join(&asset_id)
            .exists());
        assert!(!fixture.bundle().join("pics").exists());
        assert!(!fixture.bundle().join(ASSET_STORE_DIRNAME).exists());
        // One concept, one row, linked to the namespaced concept.
        assert_eq!(fixture.asset_rows(), 1);
        assert_eq!(linked_concepts(&fixture, &asset_id), ["@work/pics/logo"]);
        assert!(fixture
            .store
            .concept_raw("@work/pics/logo")
            .expect("concept")
            .is_some());
    }

    #[cfg(unix)]
    #[test]
    fn materialize_under_a_symlinked_alias_writes_the_markdown_in_that_root() {
        let mut fixture = Fixture::new("text");
        let real_root = fixture.dir.path().join("real-work");
        fs::create_dir_all(&real_root).expect("real alias root");
        let alias_root = fixture.dir.path().join("work-link");
        std::os::unix::fs::symlink(&real_root, &alias_root).expect("alias root symlink");
        fixture.settings.roots.insert(
            "work".to_string(),
            alias_root.to_string_lossy().into_owned(),
        );
        let path = fixture.write("logo.png", PNG);
        let report = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("concept_id", Json::String("@work/pics/logo".into())),
                ("caption", Json::String("the logo".into())),
                ("materialize", Json::Bool(true)),
            ])
            .expect("ingest");
        assert_eq!(report["materialized"], Json::Bool(true));
        assert_eq!(report["concept_id"], "@work/pics/logo");
        let written = PathBuf::from(report["path"].as_str().expect("path"));
        assert_eq!(
            fs::canonicalize(&written).expect("written"),
            fs::canonicalize(real_root.join("pics").join("logo.md")).expect("expected")
        );
        let asset_id = report["asset_id"].as_str().expect("asset id").to_string();
        assert!(real_root.join(ASSET_STORE_DIRNAME).join(&asset_id).exists());
        assert!(!fixture.bundle().join("pics").exists());
    }

    #[test]
    fn an_unknown_alias_is_refused_and_writes_in_neither_root() {
        let mut fixture = Fixture::new("text");
        let alias_root = configure_alias_root(&mut fixture, "work");
        let path = fixture.write("logo.png", PNG);
        let err = fixture
            .ingest(&[
                ("image_path", Json::String(path)),
                ("concept_id", Json::String("@volumes/pics/logo".into())),
            ])
            .expect_err("unknown alias");
        assert_eq!(err.code, "BAD_VALUE");
        assert!(
            err.message.contains("unknown root alias"),
            "{}",
            err.message
        );
        assert!(err.message.contains("@volumes"), "{}", err.message);
        assert_eq!(err.fields["concept_id"], "@volumes/pics/logo");
        // Neither the configured root nor the primary one was touched.
        assert!(!alias_root.join(ASSET_STORE_DIRNAME).exists());
        assert!(!fixture.bundle().join(ASSET_STORE_DIRNAME).exists());
        assert_eq!(fixture.asset_rows(), 0);
        assert_eq!(fixture.count_concepts(), 0);
    }
}
