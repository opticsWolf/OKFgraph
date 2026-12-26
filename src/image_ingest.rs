//! Markdown image extraction and `ImageAsset` ingestion. The text route uses
//! the active text embedder; the vision route uses the paired native vision
//! lane. Asset IDs, captions, hashes, and MIME sniffing follow the Python 0.15
//! `okfgraph.images` contract.

#[cfg(any(feature = "vision", feature = "external"))]
use crate::embed::VisionEncoder;
use crate::embed::{Embedder, Pools, Task};
use crate::error::Result;
use crate::settings::Settings;
use crate::store::{ImageAssetState, Store};
use base64::Engine;
#[cfg(all(test, any(feature = "vision", feature = "external")))]
use lbug::Value;
#[cfg(any(feature = "vision", feature = "external"))]
use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
#[cfg(feature = "external")]
use std::io::Read;
#[cfg(feature = "external")]
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};

#[cfg(any(feature = "vision", feature = "external"))]
const VISION_CONTRACT: &str = "smart32/min262144/max1310720/bicubic-rgb";
/// The directory inside a bundle root that holds the stored asset bytes.
/// `pub(crate)` so `kind="image"` writes into the store this module reads.
pub(crate) const ASSET_STORE_DIRNAME: &str = "_assets";
const NAMESPACE: &str = "6f6b6661-0000-0000-0000-6f6b66617373";

/// Why a markdown image reference was skipped instead of stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageSkipReason {
    OutsideBundleRoot,
    NotFound,
    UnsupportedPath,
    InvalidDataUri,
    ReadError,
}

impl ImageSkipReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OutsideBundleRoot => "outside_bundle_root",
            Self::NotFound => "not_found",
            Self::UnsupportedPath => "unsupported_path",
            Self::InvalidDataUri => "invalid_data_uri",
            Self::ReadError => "read_error",
        }
    }
}

/// One markdown image reference skipped during ingestion.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SkippedImage {
    pub concept_id: String,
    pub src: String,
    pub reason: ImageSkipReason,
    pub detail: String,
}

impl SkippedImage {
    /// Human-readable warning text surfaced in `Envelope.warnings`.
    pub fn warning(&self) -> String {
        format!(
            "skipped image '{}' in '{}': {}",
            self.src, self.concept_id, self.detail
        )
    }
}

/// Result of ingesting the images referenced by one concept.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageIngestReport {
    pub stored: i64,
    pub skipped: Vec<SkippedImage>,
}

enum LoadOutcome {
    Loaded(Vec<u8>),
    Skipped(ImageSkipReason, String),
    RemoteMissing,
}

#[derive(Debug)]
struct Extracted {
    asset_id: String,
    src: String,
    index: usize,
    /// The id came from `okf-asset://`, so every document that references the
    /// same asset writes one row: its fallback caption may not name this
    /// document or the image's position in it.
    shared: bool,
    alt_text: Option<String>,
    filename: String,
    mime_type: String,
    data: Option<Vec<u8>>,
    skip_reason: Option<(ImageSkipReason, String)>,
    remote: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    Text,
    Vision,
}

fn sha256_hex(parts: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update(part);
    }
    format!("{:x}", hash.finalize())
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

pub(crate) fn percent_decode(text: &str) -> String {
    // Decode bytes, never `str` slices: a malformed escape can otherwise split
    // a multi-byte UTF-8 character (for example `%€`).
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(high), Some(low)) = (hex_digit(bytes[i + 1]), hex_digit(bytes[i + 2])) {
                out.push((high << 4) | low);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(crate) fn extract_refs(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cursor = 0;
    while let Some(relative) = body[cursor..].find("![") {
        let start = cursor + relative;
        let Some(close_alt) = body[start + 2..].find(']') else {
            break;
        };
        let close_alt = start + 2 + close_alt;
        let opening = close_alt + 1;
        if body.as_bytes().get(opening) != Some(&b'(') {
            cursor = close_alt + 1;
            continue;
        }
        // Python's image regex is `src=<...>|[^)\s]+` followed by an
        // optional quoted title. A title is not part of the source and must
        // not leak into the asset id or the on-disk lookup.
        let mut p = opening + 1;
        while body.as_bytes().get(p).is_some_and(u8::is_ascii_whitespace) {
            p += 1;
        }
        let src = if body.as_bytes().get(p) == Some(&b'<') {
            let Some(end) = body[p + 1..].find('>') else {
                break;
            };
            let value = body[p + 1..p + 1 + end].trim().to_string();
            p += end + 2;
            value
        } else {
            let begin = p;
            while let Some(byte) = body.as_bytes().get(p) {
                if byte.is_ascii_whitespace() || *byte == b')' {
                    break;
                }
                p += 1;
            }
            body[begin..p].to_string()
        };
        if body.as_bytes().get(p).is_some_and(u8::is_ascii_whitespace) {
            while body.as_bytes().get(p).is_some_and(u8::is_ascii_whitespace) {
                p += 1;
            }
            if let Some(quote @ (b'\'' | b'"')) = body.as_bytes().get(p).copied() {
                p += 1;
                while let Some(byte) = body.as_bytes().get(p) {
                    if *byte == quote {
                        p += 1;
                        break;
                    }
                    p += 1;
                }
                while body.as_bytes().get(p).is_some_and(u8::is_ascii_whitespace) {
                    p += 1;
                }
            }
        }
        if body.as_bytes().get(p) != Some(&b')') {
            cursor = opening + 1;
            continue;
        }
        if !src.is_empty() {
            out.push((body[start + 2..close_alt].trim().to_string(), src));
        }
        cursor = p + 1;
    }
    out
}

/// Accept only a single stored asset name. Python 0.15 trusts whatever
/// follows `okf-asset://`; that permits `..`, absolute paths and Windows
/// drive/colon paths to escape the bundle and read arbitrary local bytes.
/// This is an intentional hardening divergence: those ids are refused here.
fn okf_asset_id(src: &str) -> Option<String> {
    let ident = src.strip_prefix("okf-asset://")?.trim().trim_matches('/');
    if ident.is_empty()
        || ident == "."
        || ident.contains("..")
        || ident.contains(['/', '\\', ':', '%', '\0'])
        || ident.chars().any(char::is_control)
    {
        return None;
    }
    Some(ident.to_string())
}

pub(crate) fn asset_id(concept_id: &str, index: usize, src: &str) -> String {
    if let Some(found) = okf_asset_id(src) {
        return found;
    }
    let namespace = uuid::Uuid::parse_str(NAMESPACE).expect("valid uuid namespace");
    let id = uuid::Uuid::new_v5(&namespace, format!("{concept_id}:{index}:{src}").as_bytes());
    format!("img_{id}")
}

fn filename_from_src(src: &str) -> String {
    if let Some(found) = okf_asset_id(src) {
        return found;
    }
    if let Some(header) = src.strip_prefix("data:") {
        let header = header.split(',').next().unwrap_or("image/png");
        let mime = header.split(';').next().unwrap_or("image/png");
        let extension = match mime {
            "image/gif" => ".gif",
            "image/webp" => ".webp",
            "image/jpeg" => ".jpg",
            _ => ".png",
        };
        return format!("inline{extension}");
    }
    let cleaned = src.split('#').next().unwrap_or(src);
    let cleaned = cleaned.split('?').next().unwrap_or(cleaned);
    let cleaned = cleaned.replace('\\', "/");
    let name = cleaned
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("");
    percent_decode(name).if_empty("image")
}

trait IfEmpty {
    fn if_empty(self, fallback: &str) -> Self;
}

impl IfEmpty for String {
    fn if_empty(self, fallback: &str) -> Self {
        if self.is_empty() {
            fallback.to_string()
        } else {
            self
        }
    }
}

/// The MIME type of an image's leading bytes, or `None` when they are no
/// format this crate stores. `pub(crate)` so `kind="image"` decides what it
/// accepts from the same signature list the import uses: an extension alone
/// never makes a file an image.
pub(crate) fn sniff_signature(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(&[0x89, b'P', b'N', b'G']) {
        return Some("image/png");
    }
    if head.starts_with(&[0xff, 0xd8, 0xff]) {
        return Some("image/jpeg");
    }
    if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}

fn sniff_mime(data: Option<&[u8]>, filename: &str) -> String {
    if let Some(head) = data {
        if let Some(mime) = sniff_signature(head) {
            return mime.into();
        }
    }
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".png") {
        "image/png".into()
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg".into()
    } else if lower.ends_with(".gif") {
        "image/gif".into()
    } else if lower.ends_with(".webp") {
        "image/webp".into()
    } else {
        "application/octet-stream".into()
    }
}

fn remote_src(src: &str) -> bool {
    let lower = src.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

fn decode_data_uri(src: &str) -> Option<Vec<u8>> {
    let (header, payload) = src[5..].split_once(',')?;
    if header.to_ascii_lowercase().contains(";base64") {
        base64::engine::general_purpose::STANDARD
            .decode(payload)
            .ok()
    } else {
        Some(percent_decode(payload).into_bytes())
    }
}

fn within_root(path: &Path, root: Option<&Path>) -> bool {
    let Some(root) = root else {
        return true;
    };
    let Ok(path) = path.canonicalize() else {
        return false;
    };
    let Ok(root) = root.canonicalize() else {
        return false;
    };
    path.starts_with(root)
}

/// One stored asset id as the bare file name it has to be to name a file: no
/// separators, no `..`, no drive colon, no control character. The graph is the
/// only writer of an id, but a hand-edited or older graph is not, and this is
/// what keeps such an id from naming a path outside its own `_assets`
/// directory (the same id rules [`okf_asset_id`] applies to a reference).
pub(crate) fn asset_file_name(asset_id: &str) -> Option<&str> {
    if asset_id.is_empty()
        || asset_id == "."
        || asset_id.contains("..")
        || asset_id.contains(['/', '\\', ':', '\0'])
        || asset_id.chars().any(char::is_control)
    {
        return None;
    }
    Some(asset_id)
}

/// `<root>/_assets/<asset_id>`, the one path a stored asset id may name, or
/// `None` when the id is not a bare file name.
pub(crate) fn asset_file_path(root: &Path, asset_id: &str) -> Option<PathBuf> {
    Some(
        root.join(ASSET_STORE_DIRNAME)
            .join(asset_file_name(asset_id)?),
    )
}

/// The mime types `kind="image"` stores, and the extension each gets in the id
/// it writes. One table, so the file-name shape the delete guard recognises and
/// the names [`content_asset_id_for`] writes cannot drift apart.
pub(crate) const ASSET_EXTENSIONS: [(&str, &str); 4] = [
    ("image/png", "png"),
    ("image/jpeg", "jpg"),
    ("image/gif", "gif"),
    ("image/webp", "webp"),
];

/// Hex characters of a content hash in an asset id: 128 bits, enough that two
/// images in one store never share a name by accident, short enough to read in
/// a `![...](okf-asset://...)` reference.
pub(crate) const ASSET_ID_HEX: usize = 32;

/// The extension a stored image gets in its id. A mime outside the table is a
/// caller bug (`sniff_signature` only returns these four); png is what the old
/// fallback used, so a hand-built `Source` in a test keeps working.
pub(crate) fn asset_extension(mime: &str) -> &'static str {
    ASSET_EXTENSIONS
        .iter()
        .find(|(accepted, _)| *accepted == mime)
        .map(|(_, extension)| *extension)
        .unwrap_or("png")
}

/// The id `kind="image"` writes for these bytes: `<sha256 hex prefix>.<ext>`.
/// The name a content-addressed file has, and the only shape
/// [`remove_asset_file`] will delete.
pub(crate) fn content_asset_id_for(data: &[u8], mime: &str) -> String {
    let digest = Sha256::digest(data);
    let hex = format!("{digest:x}");
    format!("{}.{}", &hex[..ASSET_ID_HEX], asset_extension(mime))
}

/// The hex part of a content-addressed asset name, when the name has exactly the
/// shape [`content_asset_id_for`] writes: `<32 lowercase hex>.<png|jpg|gif|webp>`.
/// `None` for every other name, including the hand-placed `logo.png` a markdown
/// document may reference.
pub(crate) fn content_asset_hex(asset_id: &str) -> Option<&str> {
    let (hex, extension) = asset_id.split_once('.')?;
    if hex.len() != ASSET_ID_HEX
        || !hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return None;
    }
    if !ASSET_EXTENSIONS
        .iter()
        .any(|(_, accepted)| *accepted == extension)
    {
        return None;
    }
    Some(hex)
}

/// Delete the stored copy of one image row's bytes inside one root's `_assets`
/// store, and only that: only `<root>/_assets/<id>`, only a bare file name, and
/// only a *content-addressed* file — the name must have the shape
/// [`content_asset_id_for`] writes **and** the bytes on disk must hash to the
/// hex part of that name.
///
/// `_assets` predates `kind="image"`: a bundle may hold `logo.png` there because
/// a user put it there for a markdown reference, and that is user data, not a
/// cache of any row. Reading the file is what tells the two apart; a name that
/// is not content-shaped is left alone (no warning — most rows never had a
/// file), and so is a content-shaped name whose bytes do not hash to it.
///
/// Returns whether a file was removed. A delete failure is a `warn!`, never an
/// error: this runs after the transaction that removed the row committed, so
/// the graph is already consistent and a stray file is a cleanup problem, not
/// a failed op.
pub(crate) fn remove_asset_file(root: &Path, asset_id: &str) -> bool {
    let Some(path) = asset_file_path(root, asset_id) else {
        tracing::warn!(
            "not removing asset {asset_id:?}: not a bare file name inside {ASSET_STORE_DIRNAME}"
        );
        return false;
    };
    let Some(hex) = content_asset_hex(asset_id) else {
        tracing::debug!("not removing {asset_id:?}: not a content-addressed asset name");
        return false;
    };
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_dir() => {
            tracing::warn!(
                "not removing {}: it is a directory, not the stored asset file",
                path.display()
            );
            return false;
        }
        Ok(_) => {}
        // Already gone (or never there): nothing to do, and not a warning
        // worth a log line on every purge of a document-imported image.
        Err(_) => return false,
    }
    let Ok(data) = fs::read(&path) else {
        return false;
    };
    if !format!("{:x}", Sha256::digest(&data)).starts_with(hex) {
        tracing::debug!(
            "not removing {}: its bytes do not hash to its name",
            path.display()
        );
        return false;
    }
    match fs::remove_file(&path) {
        Ok(()) => true,
        Err(err) => {
            tracing::warn!("cannot remove the asset file {}: {err}", path.display());
            false
        }
    }
}

fn asset_store_bytes(asset_id: &str, search_dirs: &[PathBuf]) -> Option<Vec<u8>> {
    // Defense in depth: every caller validates, but a stored asset id must
    // never become a path outside its own store directory.
    let asset_id = okf_asset_id(&format!("okf-asset://{asset_id}"))?;
    let prefix = format!("{asset_id}.");
    for base in search_dirs {
        for dir in [base.join(ASSET_STORE_DIRNAME), base.clone()] {
            let exact = dir.join(&asset_id);
            if exact.is_file() && within_root(&exact, Some(&dir)) {
                if let Ok(data) = fs::read(&exact) {
                    return Some(data);
                }
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            let mut matches: Vec<PathBuf> = entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| {
                    path.is_file()
                        && path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .is_some_and(|name| name.starts_with(&prefix))
                })
                .collect();
            matches.sort();
            for path in matches {
                if within_root(&path, Some(&dir)) {
                    if let Ok(data) = fs::read(path) {
                        return Some(data);
                    }
                }
            }
        }
    }
    None
}

#[cfg(feature = "external")]
fn domain_allowed(host: &str, patterns: &[String]) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty()
        || host == "localhost"
        || host == "0.0.0.0"
        || host == "::1"
        || host.starts_with("127.")
        || host.starts_with("10.")
        || host.starts_with("192.168.")
        || host.starts_with("169.254.")
        || host
            .strip_prefix("172.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|octet| octet.parse::<u8>().ok())
            .is_some_and(|octet| (16..=31).contains(&octet))
    {
        return false;
    }
    if patterns.is_empty() {
        return true;
    }
    patterns.iter().any(|pattern| {
        let pattern = pattern.trim().to_ascii_lowercase();
        if let Some(base) = pattern.strip_prefix("*.") {
            host == base || host.ends_with(&format!(".{base}"))
        } else {
            host == pattern
        }
    })
}

#[cfg(feature = "external")]
const MAX_IMAGE_BYTES: u64 = 20 * 1024 * 1024;

#[cfg(feature = "external")]
fn v4_blocked(octets: [u8; 4]) -> bool {
    let [a, b, c, _] = octets;
    a == 0
        || a == 10
        || a == 127
        || a >= 224
        || (a == 100 && (64..=127).contains(&b))
        || (a == 169 && b == 254)
        || (a == 172 && (16..=31).contains(&b))
        || (a == 192 && b == 0 && (c == 0 || c == 2))
        || (a == 192 && b == 168)
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
}

#[cfg(feature = "external")]
fn ip_blocked(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4_blocked(v4.octets()),
        IpAddr::V6(v6) => {
            let segments = v6.segments();
            v6.is_unspecified()
                || v6.is_loopback()
                || v6.is_multicast()
                || segments[0] & 0xfe00 == 0xfc00
                || segments[0] & 0xffc0 == 0xfe80
                || v6
                    .to_ipv4()
                    .is_some_and(|mapped| v4_blocked(mapped.octets()))
        }
    }
}

#[cfg(feature = "external")]
fn safe_resolution(host: &str, port: u16) -> Option<SocketAddr> {
    let addresses: Vec<SocketAddr> = (host, port).to_socket_addrs().ok()?.collect();
    let chosen = addresses.first()?.to_owned();
    addresses
        .iter()
        .all(|addr| !ip_blocked(addr.ip()))
        .then_some(chosen)
}

#[cfg(feature = "external")]
fn fetch_validated(url: reqwest::Url, host: &str, addr: SocketAddr) -> Option<Vec<u8>> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .resolve(host, addr)
        .build()
        .ok()?;
    let response = client.get(url).send().ok()?;
    if !response.status().is_success() {
        return None;
    }
    let mut bytes = Vec::new();
    response
        .take(MAX_IMAGE_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() as u64 <= MAX_IMAGE_BYTES).then_some(bytes)
}

#[cfg(feature = "external")]
fn fetch_remote(url: &str, patterns: &[String]) -> Option<Vec<u8>> {
    let parsed = reqwest::Url::parse(url).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let host = parsed.host_str()?.to_string();
    if !domain_allowed(&host, patterns) {
        return None;
    }
    let port = parsed.port_or_known_default()?;
    let addr = safe_resolution(&host, port)?;
    fetch_validated(parsed, &host, addr)
}

#[cfg(not(feature = "external"))]
fn fetch_remote(_url: &str, _patterns: &[String]) -> Option<Vec<u8>> {
    None
}

fn is_windows_drive_path(src: &str) -> bool {
    let bytes = src.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn load_bytes_detailed(
    src: &str,
    search_dirs: &[PathBuf],
    bundle_root: Option<&Path>,
    settings: &Settings,
) -> LoadOutcome {
    if src.starts_with("data:") {
        return match decode_data_uri(src) {
            Some(bytes) => LoadOutcome::Loaded(bytes),
            None => {
                LoadOutcome::Skipped(ImageSkipReason::InvalidDataUri, "invalid data: URI".into())
            }
        };
    }
    if src.starts_with("okf-asset://") {
        let Some(id) = okf_asset_id(src) else {
            return LoadOutcome::Skipped(
                ImageSkipReason::UnsupportedPath,
                "unsupported path (invalid okf-asset:// id)".into(),
            );
        };
        return match asset_store_bytes(&id, search_dirs) {
            Some(bytes) => LoadOutcome::Loaded(bytes),
            None => LoadOutcome::Skipped(
                ImageSkipReason::NotFound,
                "asset not found in _assets".into(),
            ),
        };
    }
    if remote_src(src) {
        if !settings.allow_remote_images {
            return LoadOutcome::RemoteMissing;
        }
        return match fetch_remote(src, &settings.allowed_image_domains) {
            Some(bytes) => LoadOutcome::Loaded(bytes),
            None => LoadOutcome::RemoteMissing,
        };
    }
    let lower = src.to_ascii_lowercase();
    if lower.starts_with("file:") {
        return LoadOutcome::Skipped(
            ImageSkipReason::UnsupportedPath,
            "unsupported path (file: URIs are not supported)".into(),
        );
    }
    if is_windows_drive_path(src) {
        return LoadOutcome::Skipped(
            ImageSkipReason::UnsupportedPath,
            "unsupported path (absolute drive paths are not supported; use a path inside the bundle root)".into(),
        );
    }
    if lower.contains(':') && !lower.starts_with('/') {
        return LoadOutcome::Skipped(
            ImageSkipReason::UnsupportedPath,
            "unsupported path (URI scheme or ':' is not supported)".into(),
        );
    }
    let local = percent_decode(src);
    let candidate = PathBuf::from(&local);
    let candidates: Vec<PathBuf> = if candidate.is_absolute() {
        vec![candidate]
    } else {
        search_dirs
            .iter()
            .map(|base| base.join(&candidate))
            .collect()
    };
    let mut outside_root: Option<PathBuf> = None;
    let mut read_error: Option<std::io::Error> = None;
    for path in candidates {
        if path.is_file() {
            if within_root(&path, bundle_root) {
                match fs::read(&path) {
                    Ok(data) => return LoadOutcome::Loaded(data),
                    Err(err) => {
                        if read_error.is_none() {
                            read_error = Some(err);
                        }
                    }
                }
            } else if outside_root.is_none() {
                outside_root = Some(path);
            }
        }
    }
    if let Some(err) = read_error {
        return LoadOutcome::Skipped(
            ImageSkipReason::ReadError,
            format!("could not read image file: {err}"),
        );
    }
    if outside_root.is_some() {
        let detail = match bundle_root {
            Some(root) => format!("outside the bundle root '{}'", root.display()),
            None => "outside the bundle root".into(),
        };
        return LoadOutcome::Skipped(ImageSkipReason::OutsideBundleRoot, detail);
    }
    LoadOutcome::Skipped(ImageSkipReason::NotFound, "file not found".into())
}

/// Diagnose why an image link in a concept's markdown body has no stored asset.
/// Returns `None` when the image can now be loaded from disk (e.g. added after
/// import and waiting for a re-import).
pub(crate) fn diagnose_unlinked_image(
    src: &str,
    base_dir: Option<&Path>,
    root: Option<&Path>,
    settings: &Settings,
) -> Option<(ImageSkipReason, String)> {
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    for dir in [base_dir, root].into_iter().flatten() {
        let dir = dir.to_path_buf();
        if !search_dirs.contains(&dir) {
            search_dirs.push(dir);
        }
    }
    match load_bytes_detailed(src, &search_dirs, root, settings) {
        LoadOutcome::Loaded(_) => None,
        LoadOutcome::Skipped(reason, detail) => Some((reason, detail)),
        LoadOutcome::RemoteMissing => Some((
            ImageSkipReason::UnsupportedPath,
            "remote image could not be fetched".into(),
        )),
    }
}

fn fallback_caption(img: &Extracted, concept_id: &str) -> String {
    let filename = if img.filename.is_empty() {
        "image"
    } else {
        img.filename.as_str()
    };
    // An `okf-asset://` id is shared: one row holds the one caption every
    // document that links it shows, so it names the asset alone. A document id
    // and an image index would be wrong in all but one of them, and would also
    // hash differently per document, so a second import would try to write the
    // row the first one already created. A path-based id is minted per concept
    // and can never be shared, so its caption keeps the context it always had
    // (changing it would re-encode every existing caption row).
    if img.shared {
        return filename.to_string();
    }
    let where_ = concept_id.split('/').rfind(|part| !part.is_empty());
    format!(
        "{} (image {} in {})",
        filename,
        img.index,
        where_.unwrap_or(if concept_id.is_empty() {
            "document"
        } else {
            concept_id
        })
    )
}

fn extract_images(
    concept_id: &str,
    body: &str,
    base_dir: Option<&Path>,
    root: Option<&Path>,
    settings: &Settings,
) -> Vec<Extracted> {
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    for dir in [base_dir, root].into_iter().flatten() {
        let dir = dir.to_path_buf();
        if !search_dirs.contains(&dir) {
            search_dirs.push(dir);
        }
    }
    extract_refs(body)
        .into_iter()
        .enumerate()
        .map(|(offset, (alt, src))| {
            let index = offset + 1;
            let filename = filename_from_src(&src);
            let (data, skip_reason) = match load_bytes_detailed(&src, &search_dirs, root, settings)
            {
                LoadOutcome::Loaded(bytes) => (Some(bytes), None),
                LoadOutcome::Skipped(reason, detail) => (None, Some((reason, detail))),
                LoadOutcome::RemoteMissing => (None, None),
            };
            let remote = remote_src(&src);
            Extracted {
                asset_id: asset_id(concept_id, index, &src),
                shared: okf_asset_id(&src).is_some(),
                src,
                index,
                alt_text: if alt.is_empty() { None } else { Some(alt) },
                mime_type: sniff_mime(data.as_deref(), &filename),
                filename,
                data,
                skip_reason,
                remote,
            }
        })
        .collect()
}

fn route_and_caption(img: &Extracted, mode: &str, concept_id: &str) -> (Route, String) {
    let fallback = fallback_caption(img, concept_id);
    match mode {
        "optional" if img.alt_text.is_some() => (Route::Text, img.alt_text.clone().unwrap()),
        // The vector comes from the bytes, but the row still keeps a caption:
        // a reembed that demotes vision rows to the text route encodes it.
        "optional" | "omni" if img.data.is_some() => {
            (Route::Vision, img.alt_text.clone().unwrap_or(fallback))
        }
        _ => (Route::Text, img.alt_text.clone().unwrap_or(fallback)),
    }
}

/// Python's `_caption_route`: the fallback for an image whose bytes the
/// vision lane refused to embed (other than a declared host outage).
fn caption_route(img: &Extracted, concept_id: &str) -> (Route, String) {
    let caption = img
        .alt_text
        .clone()
        .unwrap_or_else(|| fallback_caption(img, concept_id));
    (Route::Text, caption)
}

#[cfg(any(feature = "vision", feature = "external"))]
fn is_lane_outage(err: &crate::error::OkfError) -> bool {
    err.code == "EXTERNAL_UNAVAILABLE"
}

/// The content hash of a caption row. `pub(crate)` so a reembed that demotes
/// vision rows writes exactly the hash the next ingest would compute, instead
/// of a copy that can drift.
pub(crate) fn text_hash(caption: &str) -> String {
    sha256_hex(&[b"text", b"|", caption.as_bytes()])
}

/// The content hash of a vision row. `pub(crate)` so `images=reembed` hashes
/// the bytes it re-encodes exactly as the next ingest would.
#[cfg(any(feature = "vision", feature = "external"))]
pub(crate) fn vision_hash(model_id: &str, precision: &str, data: &[u8]) -> String {
    sha256_hex(&[
        b"vision-onnx",
        b"|",
        model_id.as_bytes(),
        b"|",
        precision.as_bytes(),
        b"|",
        VISION_CONTRACT.as_bytes(),
        b"|",
        data,
    ])
}

#[cfg(any(feature = "vision", feature = "external"))]
pub(crate) fn configured_image_model(settings: &Settings) -> String {
    settings
        .image_model_id
        .clone()
        .unwrap_or_else(|| crate::embed::default_image_model_id(&settings.model_id))
}

/// The vision lane the settings name, when the registry pairs it with some
/// other text model: `(model, its text partner)`.
///
/// Native lanes only (`image_backend = "embroider"`): an external host names
/// its own partner over HTTP, so nothing is known before it is open. A model
/// the registry does not partner at all returns `None`: no pairing is
/// claimed, so none is refused. Ingest uses it for the implicit lane only (an
/// explicit mismatch is refused, not routed); a reembed remedy uses it for
/// any configured lane, so it never offers `images=reembed` for a lane that
/// could not pair.
#[cfg(any(feature = "vision", feature = "external"))]
pub(crate) fn settings_vision_mismatch(settings: &Settings) -> Option<(String, String)> {
    if settings.image_backend == "external" {
        return None;
    }
    let model = configured_image_model(settings);
    let partner = crate::embed::builtin_text_partner(&model)?;
    (partner != settings.model_id).then_some((model, partner))
}

/// The same question for the lane an unset `image_model_id` implies: the one
/// ingest and a demote may decide without the user having named it.
#[cfg(any(feature = "vision", feature = "external"))]
pub(crate) fn implicit_vision_mismatch(settings: &Settings) -> Option<(String, String)> {
    if settings.image_model_id.is_some() {
        return None;
    }
    settings_vision_mismatch(settings)
}

/// The `embedding_image_precision` code of a precision label.
pub(crate) fn precision_code(precision: &str) -> i64 {
    match precision {
        "fp16" => 16,
        "int8" => 8,
        _ => 32,
    }
}

/// The label of an `embedding_image_precision` code: the pins store the number,
/// the log line that reports a precision change and the `images=strict` report
/// name both lanes in words.
#[cfg(any(feature = "vision", feature = "external"))]
pub(crate) fn precision_label(code: i64) -> String {
    match code {
        8 => "int8".into(),
        16 => "fp16".into(),
        32 => "fp32".into(),
        other => other.to_string(),
    }
}

/// The way out of a graph whose vision rows may sit at two encodings, as one
/// clause the ingest warning and the `images=strict` report share, so the two
/// cannot promise different remedies.
///
/// `images=reembed` refuses a lane that names no text partner, so such a lane
/// is offered the paired-lane route and `images=demote` instead of a command
/// that would refuse it — the same rule the model refusal follows.
pub(crate) fn mixed_encoding_remedy(paired: bool) -> &'static str {
    if paired {
        "`okf reembed --images reembed` re-encodes the ones that differ and re-pins"
    } else {
        "`okf reembed --images reembed` refuses this lane, which names no text partner: \
         configure a vision model paired with the graph's text model and run it, or move the \
         rows to captions with `okf reembed --images demote`"
    }
}

/// The vector space a builtin vision model writes: the registry's revision for
/// this precision plus the width the graph was built with. Registry and
/// settings only, so a reembed's dry run can name the space it would pin
/// without opening an ONNX session.
#[cfg(feature = "vision")]
pub(crate) fn builtin_image_space(model_id: &str, precision: &str, dim: i64) -> Option<String> {
    let revision = embroider::builtin_models()
        .iter()
        .find(|spec| spec.id == model_id)
        .and_then(|spec| match precision {
            "fp16" => spec.fp16.and_then(|artifact| artifact.revision),
            "int8" => spec.int8.and_then(|artifact| artifact.revision),
            _ => spec.fp32.revision,
        })
        .unwrap_or_default();
    Some(format!(
        "embroider/{model_id}@{revision}:{precision}:{dim}:0:vision:v1"
    ))
}

/// A build without the native vision lane has no registry to read: an
/// external host always names its own space.
#[cfg(all(feature = "external", not(feature = "vision")))]
pub(crate) fn builtin_image_space(_model_id: &str, _precision: &str, _dim: i64) -> Option<String> {
    None
}

/// The image pins one vision encoder implies: the model id a pin carries (the
/// configured id for a native lane, the host's own for an external one), the
/// precision code, the space the vectors land in, and the text model they
/// answer to.
///
/// Ingest pins these set-if-absent, refuses a model mismatch, and repoints the
/// precision and space of a pin the configured lane still owns while no vision
/// row depends on them; `images=reembed` force-writes them after it has
/// re-encoded every vision row. One function builds them, so the paths cannot
/// disagree.
#[cfg(any(feature = "vision", feature = "external"))]
pub(crate) struct ImagePins {
    pub model: String,
    pub precision: i64,
    pub space: Option<String>,
    pub partner: Option<String>,
}

#[cfg(any(feature = "vision", feature = "external"))]
pub(crate) fn image_pins(settings: &Settings, vision: &dyn VisionEncoder) -> ImagePins {
    let model = if settings.image_backend == "external" {
        vision.model_id().to_string()
    } else {
        configured_image_model(settings)
    };
    let space = vision
        .space()
        .or_else(|| builtin_image_space(&model, vision.precision(), settings.embedding_dim));
    let partner = vision
        .text_partner()
        .map(str::to_string)
        .or_else(|| crate::embed::builtin_text_partner(&model));
    ImagePins {
        model,
        precision: precision_code(vision.precision()),
        space,
        partner,
    }
}

/// The refusal a pin the configured lane does not own earns while vision rows
/// still depend on it, with every way out of that state that can actually run.
///
/// `images=reembed` is offered only when the configured lane is paired with the
/// graph's text model, which is the same test `plan_vision_reembed` makes
/// before it re-encodes a row. `images=demote` is offered with the gate it has
/// to pass, and keeping the graph's own vision space is always a way out.
#[cfg(any(feature = "vision", feature = "external"))]
fn stale_pin_refusal(
    pinned: &str,
    pins: &ImagePins,
    vision_rows: i64,
    paired: bool,
) -> crate::error::OkfError {
    crate::error::OkfError::new(
        "IMAGE_PIN_MISMATCH",
        format!(
            "graph is pinned to image model '{pinned}', configured '{}'",
            pins.model
        ),
    )
    .field("pinned_model", Json::String(pinned.into()))
    .field("configured_model", Json::String(pins.model.clone()))
    .field("vision_rows", Json::from(vision_rows))
    .remedy(stale_pin_options(pinned, &pins.model, vision_rows, paired).join("; "))
}

/// Every way out of a pin the configured lane does not own, one option each.
///
/// The refusal above and the `strict` report (`VisionEncodingDiff::note`) both
/// name them, so a graph that will refuse the next import is told the same
/// three things whether it learns that from an import or from a reembed.
pub(crate) fn stale_pin_options(
    pinned: &str,
    configured: &str,
    vision_rows: i64,
    paired: bool,
) -> Vec<String> {
    let mut options = Vec::new();
    if paired {
        options.push(format!(
            "`okf reembed --images reembed`: re-encode the {vision_rows} vision row(s) with \
             '{configured}' and re-pin the graph"
        ));
    }
    options.push(format!(
        "`okf reembed --images demote`: re-encode the {vision_rows} vision row(s) from their \
         captions and clear the image pins (it holds once mode=text, or once ingest routes \
         images to captions)"
    ));
    options.push(format!(
        "set embedding.image_model_id back to '{pinned}' to keep this graph's vision space"
    ));
    options
}

/// Write one vision lane's image pins into the graph, once per graph.
///
/// The pairing check comes first and runs before any write, on every call: a
/// native lane names the registry partner of its model (its vectors only
/// answer that text model's queries), an external host names its own
/// declaration, so one check covers both. A lane that would store
/// unreachable vectors never reaches this function with a mismatch: an
/// implicit fallback is routed to captions in `ingest_concept_images`, an
/// explicit `image_model_id` is refused here.
///
/// A pin the configured lane does not own (a legitimate vision model switch, or
/// a graph an older fallback pinned into a space nothing can read) only
/// constrains the graph while a vision row holds a vector from it: with none,
/// the pins are replaced with the configured lane's. With rows behind them, the
/// switch is refused and the remedy names the reembed policies that move the
/// rows.
///
/// The same lane can land on another precision without changing model (an
/// `image_precision` change, or `auto` resolving differently on this device),
/// and the native space names the precision, so its pin goes stale with the
/// precision pin. Model ids still compare equal, so the stored vectors answer
/// the same queries: nothing is refused. With no vision row stored, both pins
/// are repointed to the configured lane and logged; with rows behind them, the
/// pins keep describing the rows already stored, a warning names the two
/// precisions and the remedy that unifies the graph, and the import proceeds.
///
/// The pins move in one transaction, so no failure can leave a graph pinned
/// to a model whose space or text partner was never recorded.
#[cfg(any(feature = "vision", feature = "external"))]
fn pin_image_graph(
    store: &Store,
    settings: &Settings,
    engine: &dyn Embedder,
    vision: &dyn VisionEncoder,
) -> Result<()> {
    if let Some(text_partner) = vision.text_partner() {
        if text_partner != settings.model_id {
            return Err(crate::error::OkfError::new(
                "IMAGE_PIN_MISMATCH",
                format!(
                    "vision model '{}' answers only '{text_partner}' queries, but the graph uses \
                     '{}'",
                    vision.model_id(),
                    settings.model_id
                ),
            )
            .field("vision_model", Json::String(vision.model_id().into()))
            .field("text_partner", Json::String(text_partner.into()))
            .field("model_id", Json::String(settings.model_id.clone()))
            .remedy(format!(
                "configure a vision model paired with '{}' (embedding.image_model_id), unset \
                 image_model_id to let the graph pick its default lane, or ingest images with \
                 mode=text",
                settings.model_id
            )));
        }
    }
    let pins = image_pins(settings, vision);
    // Whether this lane is known to answer the graph's text model, by the same
    // rule `images=reembed` applies to a loaded lane: only a partner naming the
    // graph's text model makes a re-encode worth offering.
    let paired = pins.partner.as_deref() == Some(settings.model_id.as_str());
    store.with_write_tx(|conn| {
        let pinned = Store::meta_text_on(conn, "embedding_image_model")?;
        // A pin the configured lane does not own is inert unless a vision row
        // still holds a vector from it: no stored vector reads the pins, so a
        // model switch (or a graph an older fallback pinned) replaces them
        // instead of dead-ending every import. With rows behind them, the switch
        // is refused and the user is told how to move them.
        let replace = match pinned.as_deref() {
            Some(pinned) if pinned != pins.model => {
                let vision_rows = Store::vision_rows_on(conn)?;
                if vision_rows > 0 {
                    return Err(stale_pin_refusal(pinned, &pins, vision_rows, paired));
                }
                tracing::info!(
                    "image ingestion: replacing the image pins of '{pinned}' with '{}': no \
                     vision row is stored, so nothing depends on them",
                    pins.model
                );
                true
            }
            _ => false,
        };
        if replace || pinned.is_none() {
            Store::set_meta_text_on(conn, "embedding_image_model", &pins.model)?;
        }
        // Which text model the stored vision vectors answer to. A reembed reads
        // this pin, not a live engine, to decide whether vision rows can stay
        // under a new text model. Set-if-absent backfills older graphs: the
        // model pin above was just checked, so the partner is the stored one's.
        // A replaced pin group takes the configured lane's answer, and a lane
        // that names no partner leaves none behind: the old one was another
        // model's claim.
        if replace {
            match &pins.partner {
                Some(partner) => {
                    Store::set_meta_text_on(conn, "embedding_image_text_partner", partner)?;
                }
                None => Store::delete_meta_text_on(conn, "embedding_image_text_partner")?,
            }
        } else if Store::meta_text_on(conn, "embedding_image_text_partner")?.is_none() {
            if let Some(partner) = &pins.partner {
                Store::set_meta_text_on(conn, "embedding_image_text_partner", partner)?;
            }
        }
        // The pin the configured lane still owns, at another precision: its
        // precision moved, or the space the lane writes moved with it (the
        // native space string names its precision, and an external host may
        // rename the space of an unchanged model). The stored vectors stay in
        // the same space family, so nothing is refused here — what is stored
        // decides whether the pins can follow.
        let pinned_precision = Store::meta_int_on(conn, "embedding_image_precision")?;
        let pinned_space = Store::meta_text_on(conn, "embedding_image_space")?;
        let precision_moved = pinned_precision.is_some_and(|code| code != pins.precision);
        let space_moved = match (pinned_space.as_deref(), pins.space.as_deref()) {
            (Some(pinned), Some(configured)) => pinned != configured,
            _ => false,
        };
        // A replaced pin group is written whole, so only a group the configured
        // lane already owns is asked whether rows depend on it.
        let moved = !replace && (precision_moved || space_moved);
        let vision_rows = if moved {
            Store::vision_rows_on(conn)?
        } else {
            0
        };
        // No row behind the pins: they describe an encoding this graph no longer
        // holds, so they follow the lane. Rows behind them: they describe what
        // is stored, and re-encoding them is the reembed's job, not ingest's.
        let repoint = moved && vision_rows == 0;
        if replace || repoint || pinned_precision.is_none() {
            Store::set_meta_int_on(conn, "embedding_image_precision", pins.precision)?;
        }
        if replace || repoint || pinned_space.is_none() {
            if let Some(space) = &pins.space {
                Store::set_meta_text_on(conn, "embedding_image_space", space)?;
            } else if !repoint {
                // The lane cannot name the space its vectors land in, and the
                // pin it would have written is missing or another model's: an
                // unreachable space is not worth storing rows for.
                return Err(crate::error::OkfError::new(
                    "IMAGE_PIN_MISMATCH",
                    "an external vision host must name its vector space",
                ));
            }
        }
        if moved {
            let pinned_label = precision_label(pinned_precision.unwrap_or(pins.precision));
            let configured_label = precision_label(pins.precision);
            if repoint {
                tracing::info!(
                    "image ingestion: repointing the image pins of '{}' from {pinned_label} \
                     (space {}) to {configured_label} (space {}): no vision row is stored, so \
                     nothing depends on them",
                    pins.model,
                    pinned_space.as_deref().unwrap_or("(unnamed)"),
                    pins.space.as_deref().unwrap_or("(unnamed)")
                );
            } else {
                // The rule the model refusal already follows: name only the
                // policies that can run from this state. `images=reembed`
                // refuses a lane with no text partner, so it is named only for
                // a lane that has one.
                tracing::warn!(
                    "image ingestion: graph is pinned to '{}' at {pinned_label} (space {}), but \
                     this lane now encodes at {configured_label} (space {}); the {vision_rows} \
                     stored vision row(s) keep the pinned encoding, so {}",
                    pins.model,
                    pinned_space.as_deref().unwrap_or("(unnamed)"),
                    pins.space.as_deref().unwrap_or("(unnamed)"),
                    mixed_encoding_remedy(paired)
                );
            }
        }
        // The text space is pinned for every vision lane, native or external: it
        // is the space queries land in, and it belongs to the text engine, not to
        // wherever the vision vectors were encoded. `images=reembed` writes this
        // same pin unconditionally, so returning early here would leave ingest and
        // reembed disagreeing about a graph's image text space.
        if Store::meta_text_on(conn, "embedding_image_text_space")?.is_none() {
            if let Some(space) = engine.space() {
                Store::set_meta_text_on(conn, "embedding_image_text_space", &space)?;
            }
        }
        Ok(())
    })
}

/// `(content_hash, vector-or-None)` for one caption, hashed before anything is
/// encoded — the caption route's half of what the vision route already does
/// with `vision_hash`.
///
/// `text_hash` is a pure function of the caption, so a row already carrying it
/// needs no encode at all: the caller's hash-matched branch links the row and
/// refreshes its text, and returns the `None` this helper hands back there
/// instead of a placeholder vector. Nothing is written on that path, so a
/// text-model change is still the reembed's job, exactly as it was when the
/// vector computed on a matched hash was thrown away.
fn caption_hash_and_vector(
    engine: &dyn Embedder,
    caption: &str,
    known: Option<&ImageAssetState>,
) -> Result<(String, Option<Vec<f32>>)> {
    let hash = text_hash(caption);
    if known.is_some_and(|state| state.content_hash == hash) {
        return Ok((hash, None));
    }
    Ok((hash, Some(engine.encode(caption, Task::Document)?)))
}

/// Ingest the images referenced by one concept. Returns the number of linked
/// assets, matching Python's `stats["total"] - stats["skipped"]`.
#[allow(clippy::too_many_arguments)]
pub fn ingest_concept_images(
    store: &Store,
    settings: &Settings,
    engine: &dyn Embedder,
    pools: &Pools,
    concept_id: &str,
    body: &str,
    base_dir: Option<&Path>,
    root: Option<&Path>,
) -> Result<i64> {
    ingest_concept_images_report(
        store, settings, engine, pools, concept_id, body, base_dir, root,
    )
    .map(|report| report.stored)
}

/// Ingest the images referenced by one concept, returning both the stored count
/// and structured details for every skipped image reference.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(any(feature = "vision", feature = "external")),
    allow(unused_variables)
)]
pub fn ingest_concept_images_report(
    store: &Store,
    settings: &Settings,
    engine: &dyn Embedder,
    pools: &Pools,
    concept_id: &str,
    body: &str,
    base_dir: Option<&Path>,
    root: Option<&Path>,
) -> Result<ImageIngestReport> {
    let images = extract_images(concept_id, body, base_dir, root, settings);
    if images.is_empty() && store.list_images(concept_id)?.is_empty() {
        return Ok(ImageIngestReport::default());
    }
    let total = images.len();
    #[cfg_attr(
        not(any(feature = "vision", feature = "external")),
        allow(unused_variables, unused_mut)
    )]
    let mut vision_unavailable = false;
    #[cfg(any(feature = "vision", feature = "external"))]
    if images.iter().any(|img| img.data.is_some())
        && matches!(settings.mode.as_str(), "optional" | "omni")
    {
        // Every vision model shares an embroider text space. A declared
        // text host (llama.cpp, TEI) writes its own space, so its query
        // vectors could never reach image vectors: captions only.
        let declared_text = engine
            .space()
            .is_some_and(|space| crate::embed::host_kind(&space) != "embroider");
        if declared_text {
            tracing::warn!(
                "image ingestion: the text lane is a declared host, whose queries cannot reach embroider image vectors; using captions"
            );
            vision_unavailable = true;
        } else if let Some((model, partner)) = implicit_vision_mismatch(settings) {
            // The default vision lane of a text model the registry pairs with
            // nobody writes another model's space: a vision vector stored here
            // would answer no query this graph can ask. Decided from settings
            // and the registry, so no ONNX session is opened to fall back.
            tracing::warn!(
                "image ingestion: the implicit vision model '{model}' answers only '{partner}' queries, not '{}'; using captions (set image_model_id to a vision model paired with '{}', or mode=text)",
                settings.model_id,
                settings.model_id
            );
            vision_unavailable = true;
        } else {
            match pools.vision.get(settings) {
                Ok(vision) => pin_image_graph(store, settings, engine, vision.as_ref())?,
                // An external host that cannot be used (down, no image model,
                // wrong model) or a disabled image lane is an error the caller
                // must see, not a silent caption fallback. The native runtime
                // keeps the per-image caption fallback described below.
                Err(err)
                    if settings.image_backend == "external"
                        || settings.image_backend == "none"
                        || is_lane_outage(&err) =>
                {
                    return Err(err);
                }
                Err(err) => {
                    // Missing/incompatible vision runtime is a per-image
                    // problem in Python 0.15: the concept survives on captions.
                    tracing::warn!(
                        "image ingestion: vision lane unavailable, falling back to captions: {}",
                        err.message
                    );
                    vision_unavailable = true;
                }
            }
        }
    }
    let mut planned = BTreeSet::new();
    let mut skipped: Vec<SkippedImage> = Vec::new();
    let mut pending: Vec<(Extracted, Route, String, String, Vec<f32>)> = Vec::new();
    for img in images {
        let known = store.image_asset_fingerprint(&img.asset_id)?;
        // Like Python, a failed remote fetch still creates a caption-row
        // asset so the next import retries instead of forgetting the ref.
        if img.data.is_none() && !img.remote && known.as_ref().is_none_or(|state| !state.has_data) {
            let (reason, detail) = img
                .skip_reason
                .unwrap_or_else(|| (ImageSkipReason::NotFound, "file not found".into()));
            let entry = SkippedImage {
                concept_id: concept_id.to_string(),
                src: img.src,
                reason,
                detail,
            };
            tracing::warn!("{}", entry.warning());
            skipped.push(entry);
            continue;
        }
        let (mut route, mut caption) = route_and_caption(&img, &settings.mode, concept_id);
        if route == Route::Vision && vision_unavailable {
            (route, caption) = caption_route(&img, concept_id);
        }
        #[cfg_attr(
            not(any(feature = "vision", feature = "external")),
            allow(unused_variables)
        )]
        let data = img.data.clone().unwrap_or_default();
        let (content_hash, embedding) = match route {
            Route::Text => caption_hash_and_vector(engine, &caption, known.as_ref())?,
            Route::Vision => {
                #[cfg(any(feature = "vision", feature = "external"))]
                {
                    let encoded = (|| -> crate::error::Result<(String, Option<Vec<f32>>)> {
                        let vision = pools.vision.get(settings)?;
                        // Hash before encoding: a `vision_hash` is a pure
                        // function of the encoder, its precision and the
                        // bytes, so an unchanged image already has the vector
                        // the row carries and a re-import must not pay a full
                        // vision pass for it.
                        let hash = vision_hash(vision.model_id(), vision.precision(), &data);
                        if known
                            .as_ref()
                            .is_some_and(|state| state.content_hash == hash)
                        {
                            return Ok((hash, None));
                        }
                        Ok((hash, Some(vision.encode_image(&data)?)))
                    })();
                    match encoded {
                        // The matched-hash branch below links the row and
                        // refreshes its text; the placeholder is never written.
                        Ok(hash_and_vector) => hash_and_vector,
                        Err(err) if is_lane_outage(&err) => return Err(err),
                        Err(err) => {
                            // Undecodable bytes or a host refusing one image:
                            // keep the document with a caption row.
                            tracing::warn!(
                                "image ingestion: {} image(s) embedded as captions: {}::{}",
                                1,
                                err.code,
                                err.message.chars().take(160).collect::<String>()
                            );
                            (route, caption) = caption_route(&img, concept_id);
                            // Hashed first like the text route: a row already
                            // stored under this caption needs no encode.
                            caption_hash_and_vector(engine, &caption, known.as_ref())?
                        }
                    }
                }
                #[cfg(not(any(feature = "vision", feature = "external")))]
                {
                    return Err(crate::error::OkfError::new(
                        "BAD_VALUE",
                        "vision image ingestion requires a build with --features vision or external",
                    ));
                }
            }
        };
        planned.insert(img.asset_id.clone());
        if known
            .as_ref()
            .is_some_and(|state| state.content_hash == content_hash)
        {
            // The bytes did not change, but the text the row carries may have:
            // a `vision_hash` ignores the caption, and a row imported before
            // captions were kept has none. Refresh it in place — no
            // re-encode, no delete-and-create, and no `write_epoch` bump
            // because no index covers the ImageAsset text columns (they are
            // read from the node at query time).
            if let Some(state) = &known {
                let alt_text = img.alt_text.as_deref().unwrap_or_default();
                if state.alt_text != alt_text || state.caption != caption {
                    store.set_image_asset_text(&img.asset_id, alt_text, &caption)?;
                }
            }
            store.link_image_asset(concept_id, &img.asset_id)?;
            continue;
        }
        // No vector means the stored hash already matched, and that branch
        // returned above: what is queued here always carries a real encode,
        // never the placeholder.
        debug_assert!(
            embedding.is_some(),
            "a hash-matched image returns before it is queued for writing"
        );
        pending.push((
            img,
            route,
            caption,
            content_hash,
            embedding.unwrap_or_default(),
        ));
    }
    for (img, route, caption, content_hash, embedding) in pending {
        let route_name = if route == Route::Text {
            "text"
        } else {
            "vision-onnx"
        };
        let alt_text = img.alt_text.as_deref().unwrap_or_default();
        // One image is one transaction: an upsert writes the row whether or not
        // it exists (a shared `okf-asset://` row is already there), links this
        // document to it, and bumps `write_epoch` once. A failure rolls all
        // three back instead of leaving the image gone until the next import.
        store.with_write_tx(|conn| {
            // A vision row rewritten as a caption row is the graph losing a
            // vision vector: the pins that described the old encoding go with
            // it when this was the last one.
            let was_vision =
                Store::image_asset_route_on(conn, &img.asset_id)?.as_deref() == Some("vision-onnx");
            Store::upsert_image_asset_on(
                conn,
                &img.asset_id,
                &img.filename,
                &img.mime_type,
                alt_text,
                &caption,
                route_name,
                &content_hash,
                img.data.as_deref().unwrap_or_default(),
                &embedding,
            )?;
            Store::link_image_asset_on(conn, concept_id, &img.asset_id)?;
            if was_vision && route_name != "vision-onnx" {
                Store::clear_image_pins_if_unused_on(conn)?;
            }
            Store::bump_write_epoch_on(conn)
        })?;
    }
    // The rows this document stopped referencing go last, after the ones it
    // still references are written: the image pins must be judged on the graph
    // the import leaves behind, and a document that drops one image while
    // adding another (a renamed file is a new asset id) leaves a vision row
    // that still needs them.
    for (asset_id, _) in store.image_asset_fingerprints_for_concept(concept_id)? {
        if !planned.contains(&asset_id) {
            // The row is reference counted across documents, so the unlink and
            // the epoch bump that announces it move together: a half-applied
            // orphan leaves a row no document links. The file goes after that
            // commits, and only when this was the last link to the row.
            let removed = store.with_write_tx(|conn| {
                let removed = Store::delete_image_asset_on(conn, concept_id, &asset_id)?;
                Store::bump_write_epoch_on(conn)?;
                Ok(removed)
            })?;
            if removed {
                store.remove_asset_files(&asset_id);
            }
        }
    }
    Ok(ImageIngestReport {
        stored: (total - skipped.len()) as i64,
        skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::percent_decode;
    #[cfg(any(feature = "vision", feature = "external"))]
    use super::*;

    #[test]
    fn vision_rows_keep_a_caption_for_demotion() {
        use super::{caption_route, route_and_caption, Extracted, Route};
        let img = |alt: Option<&str>, shared: bool| Extracted {
            asset_id: "a".into(),
            src: "chart.png".into(),
            index: 2,
            shared,
            alt_text: alt.map(str::to_string),
            filename: "chart.png".into(),
            mime_type: "image/png".into(),
            data: Some(vec![0x89, b'P', b'N', b'G']),
            skip_reason: None,
            remote: false,
        };
        // omni ignores alt text for the route, but the row keeps it as caption.
        let (route, caption) =
            route_and_caption(&img(Some("sales chart"), false), "omni", "notes/q3");
        assert_eq!(route, Route::Vision);
        assert_eq!(caption, "sales chart");
        // No alt text: the same fallback the caption route would write.
        let (route, caption) = route_and_caption(&img(None, false), "optional", "notes/q3");
        assert_eq!(route, Route::Vision);
        assert_eq!(caption, "chart.png (image 2 in q3)");
        // A shared `okf-asset://` image names the asset alone: the row it
        // writes holds one caption for every document that links it.
        let (route, caption) = route_and_caption(&img(None, true), "optional", "notes/q3");
        assert_eq!(route, Route::Vision);
        assert_eq!(caption, "chart.png");
        let (route, caption) = caption_route(&img(None, true), "notes/q3");
        assert_eq!(route, Route::Text);
        assert_eq!(caption, "chart.png");
    }

    #[test]
    fn percent_decode_is_byte_safe() {
        assert_eq!(percent_decode("%20"), " ");
        assert_eq!(percent_decode("%E2%82%AC"), "€");
        assert_eq!(percent_decode("%€"), "%€");
        assert_eq!(percent_decode("%é"), "%é");
        assert_eq!(percent_decode("%4"), "%4");
        assert_eq!(percent_decode("%GG"), "%GG");
        assert_eq!(percent_decode("100%25"), "100%");
    }

    /// A text engine with a space, for the image-space pins.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct PinText;

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for PinText {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PinText").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl Embedder for PinText {
        fn encode(&self, _text: &str, _task: Task) -> Result<Vec<f32>> {
            Ok(vec![1.0; 3])
        }
        fn encode_many(&self, texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![1.0; 3]).collect())
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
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
        fn space(&self) -> Option<String> {
            Some("text-space".into())
        }
    }

    /// A vision host: `text_partner` is what it declares (a native host may
    /// declare nothing, and then the registry answers instead).
    #[cfg(any(feature = "vision", feature = "external"))]
    struct PinVision {
        model_id: &'static str,
        partner: Option<&'static str>,
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for PinVision {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PinVision").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl VisionEncoder for PinVision {
        fn encode_image(&self, _data: &[u8]) -> Result<Vec<f32>> {
            Ok(vec![1.0; 3])
        }
        fn model_id(&self) -> &str {
            self.model_id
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
            self.partner
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    fn pin_store(dir: &std::path::Path, image_model: Option<&str>) -> (Store, Settings) {
        let path = dir.join("pins.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: "google/embeddinggemma-2".into(),
            image_model_id: image_model.map(str::to_string),
            ..Settings::default()
        };
        let store = Store::open_writable(&settings).expect("store");
        (store, settings)
    }

    /// The pin a reembed reads: which text model the stored vision vectors
    /// answer to. It is written once and never re-pointed.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn pin_image_graph_records_the_text_partner() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings) = pin_store(dir.path(), None);
        let host = PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        };
        pin_image_graph(&store, &settings, &PinText, &host).expect("pins");
        assert_eq!(
            store
                .meta_text("embedding_image_text_partner")
                .expect("pin"),
            Some("google/embeddinggemma-2".into())
        );
        assert_eq!(
            store.meta_text("embedding_image_model").expect("pin"),
            Some("google/embeddinggemma-2-vision".into())
        );

        // A host that later declares someone else cannot move the pin under
        // the vectors already in the graph: the declaration is checked on
        // every ingest, so this one is refused and the pin stands.
        let moved = PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("someone/other-text"),
        };
        let err = pin_image_graph(&store, &settings, &PinText, &moved).expect_err("refuses");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert_eq!(
            store
                .meta_text("embedding_image_text_partner")
                .expect("pin"),
            Some("google/embeddinggemma-2".into())
        );
    }

    /// A native host can name no partner; the registry knows the stored
    /// model's text partner, and knows nothing about an unknown model.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn pin_image_graph_takes_the_partner_from_the_registry() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings) = pin_store(dir.path(), Some("google/embeddinggemma-2-vision"));
        let host = PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: None,
        };
        pin_image_graph(&store, &settings, &PinText, &host).expect("pins");
        assert_eq!(
            store
                .meta_text("embedding_image_text_partner")
                .expect("pin"),
            Some("google/embeddinggemma-2".into())
        );

        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings) = pin_store(dir.path(), Some("acme/mystery-vision"));
        let host = PinVision {
            model_id: "acme/mystery-vision",
            partner: None,
        };
        pin_image_graph(&store, &settings, &PinText, &host).expect("pins");
        assert_eq!(
            store
                .meta_text("embedding_image_text_partner")
                .expect("pin"),
            None
        );
    }

    /// An external host that serves its own space does not end the pinning:
    /// the text space is the one queries land in, so ingest records it exactly
    /// as `images=reembed` does.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn pin_image_graph_pins_the_text_space_for_an_external_host() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings) = pin_store(dir.path(), None);
        let host = PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        };
        assert!(host.space().is_some(), "the host serves its own space");
        pin_image_graph(&store, &settings, &PinText, &host).expect("pins");
        assert_eq!(
            store.meta_text("embedding_image_space").expect("pin"),
            Some("vision-space".into())
        );
        assert_eq!(
            store.meta_text("embedding_image_text_space").expect("pin"),
            Some("text-space".into())
        );
    }

    /// None of the five image pins an ingest writes exists: a refusal must
    /// come before the first one, and leave the graph as it found it.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn assert_no_image_pins(store: &Store) {
        for key in [
            "embedding_image_model",
            "embedding_image_text_partner",
            "embedding_image_space",
            "embedding_image_text_space",
        ] {
            assert_eq!(store.meta_text(key).expect("pin"), None, "{key} was pinned");
        }
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            None,
            "embedding_image_precision was pinned"
        );
    }

    /// A host built against another text model refuses the pin, and records
    /// nothing the graph would then read as a text space it can answer.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn pin_image_graph_refuses_a_host_partner_mismatch() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings) = pin_store(dir.path(), None);
        let host = PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("someone/other-text"),
        };
        let err = pin_image_graph(&store, &settings, &PinText, &host).expect_err("refuses");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert!(
            err.message.contains("someone/other-text"),
            "names the host's partner: {}",
            err.message
        );
        assert_no_image_pins(&store);
    }

    /// The refusal does not depend on a pin still being missing: the second
    /// import of a mismatched host is refused exactly like the first, so a
    /// partial first attempt cannot let vision vectors in on the retry.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn pin_image_graph_refuses_a_host_partner_mismatch_twice() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings) = pin_store(dir.path(), None);
        let host = PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("someone/other-text"),
        };
        for attempt in 1..=2 {
            let err = pin_image_graph(&store, &settings, &PinText, &host).expect_err("refuses");
            assert_eq!(err.code, "IMAGE_PIN_MISMATCH", "attempt {attempt}");
            assert_no_image_pins(&store);
        }
    }

    /// A graph an earlier refused import left pinned (the old bug) is refused
    /// again: the check runs before the pins are read, not only while the
    /// space pin is unset.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn pin_image_graph_refuses_a_host_partner_mismatch_once_pinned() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings) = pin_store(dir.path(), None);
        store
            .set_meta_text("embedding_image_model", "google/embeddinggemma-2-vision")
            .expect("pin");
        store
            .set_meta_text("embedding_image_text_partner", "google/embeddinggemma-2")
            .expect("pin");
        store
            .set_meta_int("embedding_image_precision", 32)
            .expect("pin");
        store
            .set_meta_text("embedding_image_space", "vision-space")
            .expect("pin");
        let host = PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("someone/other-text"),
        };
        let err = pin_image_graph(&store, &settings, &PinText, &host).expect_err("refuses");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert!(
            err.message.contains("someone/other-text"),
            "names the host's partner: {}",
            err.message
        );
        // The pins the earlier import wrote are left exactly as they were.
        assert_eq!(
            store.meta_text("embedding_image_space").expect("pin"),
            Some("vision-space".into())
        );
        assert_eq!(
            store.meta_text("embedding_image_text_space").expect("pin"),
            None
        );
    }

    /// A text engine that names no space: a declared host's queries cannot
    /// reach embroider image vectors, and ingest would then skip the vision
    /// lane entirely.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct IngestText;
    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for IngestText {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("IngestText").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl Embedder for IngestText {
        fn encode(&self, _text: &str, _task: Task) -> Result<Vec<f32>> {
            Ok(vec![2.0; 3])
        }
        fn encode_many(&self, texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![2.0; 3]).collect())
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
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

    /// A text engine that names the graph's text model, so a test can move the
    /// graph between models without changing anything else, and whose space is
    /// an embroider one (queries could reach vision vectors in principle).
    #[cfg(any(feature = "vision", feature = "external"))]
    struct TextLane(&'static str);

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for TextLane {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("TextLane").field("model", &self.0).finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl Embedder for TextLane {
        fn encode(&self, _text: &str, _task: Task) -> Result<Vec<f32>> {
            Ok(vec![3.0; 3])
        }
        fn encode_many(&self, texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![3.0; 3]).collect())
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
        }
        fn dim(&self) -> usize {
            3
        }
        fn model_id(&self) -> &str {
            self.0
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
        fn space(&self) -> Option<String> {
            Some("text-space".into())
        }
    }

    /// A vision host that counts its encodes: a re-import of unchanged bytes
    /// must not reach the encoder at all.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct CountingVision {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for CountingVision {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CountingVision").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl VisionEncoder for CountingVision {
        fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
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

    /// `(route, alt_text, caption, content_hash, embedding)` of one asset.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn asset_row(store: &Store, id: &str) -> (String, String, String, String, Vec<f32>) {
        let rows = store
            .query(
                "MATCH (i:ImageAsset {id: $id}) RETURN i.embed_route AS route, \
                 i.alt_text AS alt_text, i.caption AS caption, \
                 i.content_hash AS hash, i.embedding AS e",
                vec![("id", Value::String(id.into()))],
            )
            .expect("asset row");
        let row = rows.first().expect("one row");
        let text = |name: &str| {
            row.get(name)
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .to_string()
        };
        let vector = row
            .get("e")
            .and_then(|value| value.as_array())
            .expect("vector")
            .iter()
            .filter_map(|value| value.as_f64())
            .map(|value| value as f32)
            .collect();
        (
            text("route"),
            text("alt_text"),
            text("caption"),
            text("hash"),
            vector,
        )
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    fn ingest_store(dir: &std::path::Path) -> (Store, Settings) {
        let path = dir.join("ingest.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: "google/embeddinggemma-2".into(),
            mode: "omni".into(),
            ..Settings::default()
        };
        let store = Store::open_writable(&settings).expect("store");
        (store, settings)
    }

    /// The row keeps its vector and hash when only the alt text changed: a
    /// vision hash ignores the caption, so the text is refreshed in place.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_matching_hash_refreshes_the_image_text() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let (store, settings) = ingest_store(dir.path());
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));

        let ingest = |body: &str| {
            ingest_concept_images(
                &store,
                &settings,
                &IngestText,
                &pools,
                "notes/q3",
                body,
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };
        assert_eq!(ingest("![sales chart](chart.png)"), 1);
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, alt, caption, hash, _) = asset_row(&store, &id);
        assert_eq!(route, "vision-onnx");
        assert_eq!(alt, "sales chart");
        assert_eq!(caption, "sales chart");
        // A vector this test wrote, so a re-encode would overwrite it.
        store
            .set_reembedded_image_vector(&id, &[7.0, 7.0, 7.0])
            .expect("marker vector");

        // Same bytes, new alt text: refresh only.
        assert_eq!(ingest("![sales chart, Q3](chart.png)"), 1);
        let (route, alt, caption, after, vector) = asset_row(&store, &id);
        assert_eq!(route, "vision-onnx");
        assert_eq!(alt, "sales chart, Q3");
        assert_eq!(caption, "sales chart, Q3");
        assert_eq!(after, hash, "the vision hash ignores the caption");
        assert_eq!(vector, vec![7.0, 7.0, 7.0], "the row keeps its vector");

        // A pre-Step-1 row carries no caption: the same refresh backfills it.
        store
            .write(
                "MATCH (i:ImageAsset {id: $id}) SET i.caption = ''",
                vec![("id", Value::String(id.clone()))],
            )
            .expect("blank the caption");
        assert_eq!(ingest("![sales chart, Q3](chart.png)"), 1);
        let (_, alt, caption, backfilled, vector) = asset_row(&store, &id);
        assert_eq!(alt, "sales chart, Q3");
        assert_eq!(caption, "sales chart, Q3");
        assert_eq!(backfilled, hash);
        assert_eq!(vector, vec![7.0, 7.0, 7.0]);
    }

    /// The bytes decide the hash, so an unchanged image never reaches the
    /// encoder: re-importing it must not pay a vision pass.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn an_unchanged_vision_image_is_not_encoded_again() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let (store, settings) = ingest_store(dir.path());
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        let pools = Pools::new();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        pools.vision.preload(std::sync::Arc::new(CountingVision {
            calls: std::sync::Arc::clone(&calls),
        }));
        let ingest = || {
            ingest_concept_images(
                &store,
                &settings,
                &IngestText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };

        assert_eq!(ingest(), 1);
        assert_eq!(calls.load(std::sync::atomic::Ordering::Acquire), 1);
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, _, _, hash, vector) = asset_row(&store, &id);
        assert_eq!(route, "vision-onnx");
        assert_eq!(vector, vec![4.0, 4.0, 4.0]);

        // Same bytes: the stored hash is the one this encoder computes, so the
        // row is linked without an encode.
        assert_eq!(ingest(), 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            1,
            "an unchanged image is not encoded again"
        );
        assert_eq!(asset_row(&store, &id).3, hash);

        // Other bytes: the hash moves and the encoder runs once.
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G', 0x0d]).expect("image");
        assert_eq!(ingest(), 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            2,
            "changed bytes are encoded"
        );
        let (_, _, caption, changed, vector) = asset_row(&store, &id);
        assert_ne!(changed, hash);
        assert_eq!(caption, "sales chart");
        assert_eq!(vector, vec![5.0, 5.0, 5.0]);
    }

    /// A caption-route text lane that counts its encodes, and can answer one
    /// caption with a two-float vector: `FLOAT[3]` refuses it, so the failure
    /// lands in the row write and not in the encoder.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct SharedText {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        short: Option<&'static str>,
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for SharedText {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("SharedText").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl Embedder for SharedText {
        fn encode(&self, text: &str, _task: Task) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            if self.short == Some(text) {
                return Ok(vec![2.0; 2]);
            }
            Ok(vec![2.0; 3])
        }
        fn encode_many(&self, texts: &[String], task: Task) -> Result<Vec<Vec<f32>>> {
            texts.iter().map(|text| self.encode(text, task)).collect()
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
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

    /// A bundle whose `_assets` store holds the shared `logo` asset (and a
    /// `chart` one for the partial-failure test). The bytes matter: a
    /// data-less `okf-asset://` reference with no stored row is skipped, so
    /// only a real asset reaches the caption route.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn shared_bundle(dir: &std::path::Path) -> std::path::PathBuf {
        let bundle = dir.join("bundle");
        std::fs::create_dir_all(bundle.join("_assets")).expect("asset store");
        for name in ["logo.png", "chart.png"] {
            std::fs::write(bundle.join("_assets").join(name), [0x89, b'P', b'N', b'G'])
                .expect("image");
        }
        bundle
    }

    /// A caption-route store: `mode = text` keeps every image on the caption
    /// route, and the search indexes are created as a real import creates them,
    /// so the row writes are exercised with `image_omni_idx` in place.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn shared_store(dir: &std::path::Path) -> (Store, Settings) {
        let (store, mut settings) = ingest_store(dir);
        settings.mode = "text".into();
        store.create_search_indexes().expect("indexes");
        (store, settings)
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    fn create_concepts(store: &Store, ids: &[&str]) {
        for id in ids {
            store
                .write(
                    "CREATE (:Concept {id: $id, type: 'note', title: $id})",
                    vec![("id", Value::String((*id).into()))],
                )
                .expect("concept");
        }
    }

    /// `(id, caption)` of every asset linked from one concept.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn linked_captions(store: &Store, concept_id: &str) -> Vec<(String, String)> {
        store
            .query(
                "MATCH (c:Concept {id: $cid})-[:INCLUDES_ASSET]->(i:ImageAsset) \
                 RETURN i.id AS id, i.caption AS caption ORDER BY i.id",
                vec![("cid", Value::String(concept_id.into()))],
            )
            .expect("links")
            .into_iter()
            .map(|row| {
                let text = |name: &str| {
                    row.get(name)
                        .and_then(|value: &serde_json::Value| value.as_str())
                        .unwrap_or_default()
                        .to_string()
                };
                (text("id"), text("caption"))
            })
            .collect()
    }

    /// Assets no concept links: a failed write must not leave one behind.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn unlinked_assets(store: &Store) -> i64 {
        store
            .query(
                "MATCH (i:ImageAsset) WHERE NOT (i)<-[:INCLUDES_ASSET]-() \
                 RETURN count(i) AS n",
                vec![],
            )
            .expect("orphans")
            .first()
            .and_then(|row| row.get("n"))
            .and_then(|value: &serde_json::Value| value.as_i64())
            .unwrap_or(-1)
    }

    /// The same `okf-asset://` image referenced by two documents with no alt
    /// text: both imports link the one row, which the first one writes and the
    /// second one finds under the caption's hash, so it encodes nothing. The
    /// second import used to fail with a duplicate primary key (`Found
    /// duplicated primary key value logo`), leaving the document without its
    /// image.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_shared_asset_imports_from_a_second_document() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, settings) = shared_store(dir.path());
        create_concepts(&store, &["notes/a", "notes/b"]);
        let pools = Pools::new();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = SharedText {
            calls: std::sync::Arc::clone(&calls),
            short: None,
        };
        let ingest = |concept: &str| {
            ingest_concept_images(
                &store,
                &settings,
                &engine,
                &pools,
                concept,
                "![](okf-asset://logo)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };

        assert_eq!(ingest("notes/a"), 1);
        let (route, alt, caption, hash, _) = asset_row(&store, "logo");
        assert_eq!(route, "text");
        assert_eq!(alt, "");
        // The asset alone: no document and no index, because one row serves
        // every document that links it.
        assert_eq!(caption, "logo");
        // The shared fallback caption is the asset alone, so this import's
        // `text_hash` is the stored one.
        assert_eq!(calls.load(std::sync::atomic::Ordering::Acquire), 1);

        assert_eq!(ingest("notes/b"), 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            1,
            "the caption is stored already: the second import encodes nothing"
        );
        assert_eq!(store.count_image_assets().expect("assets"), 1);
        assert_eq!(asset_row(&store, "logo").3, hash, "the row keeps its hash");
        assert_eq!(
            asset_row(&store, "logo").4,
            vec![2.0, 2.0, 2.0],
            "a matching hash keeps the vector the first import wrote"
        );
        assert_eq!(
            linked_captions(&store, "notes/a"),
            vec![("logo".to_string(), "logo".to_string())]
        );
        assert_eq!(
            linked_captions(&store, "notes/b"),
            vec![("logo".to_string(), "logo".to_string())]
        );
    }

    /// A caption-route text engine that counts its encodes and answers each
    /// caption with a vector derived from it, so a test can tell a re-encode
    /// from the vector the first import wrote. `space` lets it pose as a
    /// declared host (llama.cpp, TEI), whose queries cannot reach image
    /// vectors: ingest then keeps every image on captions and opens no lane.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct CaptionText {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        space: Option<&'static str>,
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for CaptionText {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CaptionText").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl Embedder for CaptionText {
        fn encode(&self, text: &str, _task: Task) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            Ok(vec![text.chars().count() as f32; 3])
        }
        fn encode_many(&self, texts: &[String], task: Task) -> Result<Vec<Vec<f32>>> {
            texts.iter().map(|text| self.encode(text, task)).collect()
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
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
        fn space(&self) -> Option<String> {
            self.space.map(str::to_string)
        }
    }

    /// A vision lane that opens and then refuses the image, so ingest takes
    /// its caption fallback: the route that used to encode the caption before
    /// it compared the hash.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct RefusingVision;

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for RefusingVision {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("RefusingVision").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl VisionEncoder for RefusingVision {
        fn encode_image(&self, _data: &[u8]) -> Result<Vec<f32>> {
            Err(crate::error::OkfError::new(
                "IMAGE_DECODE",
                "not a decodable image",
            ))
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

    /// An unchanged caption is hashed, not encoded: the stored `content_hash`
    /// is the `text_hash` this import computes, so the row is linked and its
    /// text refreshed without a text-model pass.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn an_unchanged_caption_image_is_not_encoded_again() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, settings) = shared_store(dir.path());
        create_concepts(&store, &["notes/a"]);
        let pools = Pools::new();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = CaptionText {
            calls: std::sync::Arc::clone(&calls),
            space: None,
        };
        let ingest = || {
            ingest_concept_images(
                &store,
                &settings,
                &engine,
                &pools,
                "notes/a",
                "![company logo](okf-asset://logo)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };

        assert_eq!(ingest(), 1);
        assert_eq!(calls.load(std::sync::atomic::Ordering::Acquire), 1);
        let (route, alt, caption, hash, vector) = asset_row(&store, "logo");
        assert_eq!(route, "text");
        assert_eq!(alt, "company logo");
        assert_eq!(caption, "company logo");
        assert_eq!(hash, crate::image_ingest::text_hash("company logo"));
        assert_eq!(vector.len(), 3, "the first import encodes the caption");

        // Same caption: the hash matches before anything is encoded, and the
        // placeholder standing in for the skipped encode is never written.
        assert_eq!(ingest(), 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            1,
            "an unchanged caption is not encoded again"
        );
        let (after_route, after_alt, after_caption, after_hash, after_vector) =
            asset_row(&store, "logo");
        assert_eq!(after_route, "text");
        assert_eq!(after_alt, "company logo");
        assert_eq!(after_caption, "company logo");
        assert_eq!(after_hash, hash);
        assert_eq!(after_vector, vector, "the row keeps its vector");
        assert_eq!(
            linked_captions(&store, "notes/a"),
            vec![("logo".to_string(), "company logo".to_string())],
            "the re-import keeps the link"
        );
    }

    /// The same on the caption route `optional` lands on when the text lane is
    /// a declared host: an unchanged alt text needs no second encode either.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn an_unchanged_caption_image_is_not_encoded_again_in_optional_mode() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, mut settings) = shared_store(dir.path());
        settings.mode = "optional".into();
        create_concepts(&store, &["notes/a"]);
        let pools = Pools::new();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = CaptionText {
            calls: std::sync::Arc::clone(&calls),
            space: Some("declared/llama.cpp"),
        };
        let ingest = || {
            ingest_concept_images(
                &store,
                &settings,
                &engine,
                &pools,
                "notes/a",
                "![company logo](okf-asset://logo)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };

        assert_eq!(ingest(), 1);
        assert!(
            !pools.vision.is_loaded(),
            "a declared text host leaves the vision lane closed"
        );
        let (route, alt, caption, hash, vector) = asset_row(&store, "logo");
        assert_eq!(route, "text");
        assert_eq!(alt, "company logo");
        assert_eq!(caption, "company logo");
        assert_eq!(hash, crate::image_ingest::text_hash("company logo"));
        assert_eq!(calls.load(std::sync::atomic::Ordering::Acquire), 1);

        assert_eq!(ingest(), 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            1,
            "an unchanged caption is not encoded again"
        );
        let (_, _, _, after_hash, after_vector) = asset_row(&store, "logo");
        assert_eq!(after_hash, hash);
        assert_eq!(after_vector, vector);
        assert_eq!(
            linked_captions(&store, "notes/a"),
            vec![("logo".to_string(), "company logo".to_string())]
        );
    }

    /// A different alt text is a different caption, hence a different
    /// `text_hash`: the row is encoded once and rewritten with the new vector
    /// and hash.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_changed_caption_is_encoded_once() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, settings) = shared_store(dir.path());
        create_concepts(&store, &["notes/a"]);
        let pools = Pools::new();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = CaptionText {
            calls: std::sync::Arc::clone(&calls),
            space: None,
        };
        let ingest = |body: &str| {
            ingest_concept_images(
                &store,
                &settings,
                &engine,
                &pools,
                "notes/a",
                body,
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };

        assert_eq!(ingest("![company logo](okf-asset://logo)"), 1);
        let (_, _, _, before, vector) = asset_row(&store, "logo");
        assert_eq!(before, crate::image_ingest::text_hash("company logo"));

        assert_eq!(ingest("![our logo](okf-asset://logo)"), 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            2,
            "a changed caption is encoded once"
        );
        let (route, alt, caption, after, changed) = asset_row(&store, "logo");
        assert_eq!(route, "text");
        assert_eq!(alt, "our logo");
        assert_eq!(caption, "our logo");
        assert_eq!(after, crate::image_ingest::text_hash("our logo"));
        assert_ne!(changed, vector, "the new caption's vector is written");
        assert_eq!(changed.len(), 3);
        assert_eq!(
            linked_captions(&store, "notes/a"),
            vec![("logo".to_string(), "our logo".to_string())]
        );
    }

    /// The vision lane refusing the bytes falls back to a caption; that
    /// fallback hashes first too, so a row already stored under the caption's
    /// hash is not encoded again on the next import.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_caption_fallback_for_refused_bytes_is_not_encoded_again() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let (store, settings) = ingest_store(dir.path());
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(RefusingVision));
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = CaptionText {
            calls: std::sync::Arc::clone(&calls),
            space: None,
        };
        let ingest = || {
            ingest_concept_images(
                &store,
                &settings,
                &engine,
                &pools,
                "notes/q3",
                "![](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };

        assert_eq!(ingest(), 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            1,
            "the fallback encodes the caption it falls back to"
        );
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, _, caption, hash, vector) = asset_row(&store, &id);
        assert_eq!(route, "text", "the refused image keeps a caption row");
        assert_eq!(hash, crate::image_ingest::text_hash(&caption));
        assert_eq!(vector.len(), 3);

        assert_eq!(ingest(), 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            1,
            "the stored caption matches: nothing is encoded again"
        );
        let (_, _, after_caption, after_hash, after_vector) = asset_row(&store, &id);
        assert_eq!(after_caption, caption);
        assert_eq!(after_hash, hash);
        assert_eq!(after_vector, vector);
    }

    /// Two documents, one shared asset, different alt text: the second import
    /// rewrites the one row (last import wins) instead of failing on the id the
    /// first one wrote, and neither document loses its link.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_shared_asset_takes_the_last_imports_caption() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, settings) = shared_store(dir.path());
        create_concepts(&store, &["notes/a", "notes/b"]);
        let pools = Pools::new();
        let engine = IngestText;
        let ingest = |concept: &str, body: &str| {
            ingest_concept_images(
                &store,
                &settings,
                &engine,
                &pools,
                concept,
                body,
                Some(&bundle),
                Some(&bundle),
            )
        };

        assert_eq!(
            ingest("notes/a", "![company logo](okf-asset://logo)").expect("first document"),
            1
        );
        assert_eq!(
            ingest("notes/b", "![our logo](okf-asset://logo)").expect("the shared asset"),
            1
        );
        assert_eq!(store.count_image_assets().expect("assets"), 1);
        let (route, alt, caption, _, _) = asset_row(&store, "logo");
        assert_eq!(route, "text");
        assert_eq!(alt, "our logo");
        assert_eq!(caption, "our logo", "the last import wins");
        assert_eq!(
            linked_captions(&store, "notes/a"),
            vec![("logo".to_string(), "our logo".to_string())]
        );
        assert_eq!(
            linked_captions(&store, "notes/b"),
            vec![("logo".to_string(), "our logo".to_string())]
        );
        assert_eq!(unlinked_assets(&store), 0);
    }

    /// Re-importing the first document after the second one linked the shared
    /// asset: the row is rewritten with the first document's new caption, and
    /// both links survive.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_shared_asset_reimports_after_another_document_linked_it() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, settings) = shared_store(dir.path());
        create_concepts(&store, &["notes/a", "notes/b"]);
        let pools = Pools::new();
        let engine = IngestText;
        let ingest = |concept: &str, body: &str| {
            ingest_concept_images(
                &store,
                &settings,
                &engine,
                &pools,
                concept,
                body,
                Some(&bundle),
                Some(&bundle),
            )
        };

        ingest("notes/a", "![company logo](okf-asset://logo)").expect("first document");
        ingest("notes/b", "![our logo](okf-asset://logo)").expect("second document");
        assert_eq!(asset_row(&store, "logo").2, "our logo");

        assert_eq!(
            ingest("notes/a", "![the company logo](okf-asset://logo)")
                .expect("the re-import that used to fail"),
            1
        );
        assert_eq!(store.count_image_assets().expect("assets"), 1);
        let (_, alt, caption, _, _) = asset_row(&store, "logo");
        assert_eq!(alt, "the company logo");
        assert_eq!(caption, "the company logo");
        assert_eq!(
            linked_captions(&store, "notes/a"),
            vec![("logo".to_string(), "the company logo".to_string())]
        );
        assert_eq!(
            linked_captions(&store, "notes/b"),
            vec![("logo".to_string(), "the company logo".to_string())]
        );
        assert_eq!(unlinked_assets(&store), 0);
    }

    /// A shared row is reference counted: it outlives the document that stops
    /// referencing it, and goes only when the last link does.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_shared_asset_outlives_the_first_document_that_drops_it() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, settings) = shared_store(dir.path());
        create_concepts(&store, &["notes/a", "notes/b"]);
        let pools = Pools::new();
        let engine = IngestText;
        let ingest = |concept: &str, body: &str| {
            ingest_concept_images(
                &store,
                &settings,
                &engine,
                &pools,
                concept,
                body,
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };

        ingest("notes/a", "![](okf-asset://logo)");
        ingest("notes/b", "![](okf-asset://logo)");

        // A drops the image: B still links the row, so it stays.
        assert_eq!(ingest("notes/a", "no images here"), 0);
        assert!(linked_captions(&store, "notes/a").is_empty());
        assert_eq!(
            linked_captions(&store, "notes/b"),
            vec![("logo".to_string(), "logo".to_string())]
        );
        assert_eq!(store.count_image_assets().expect("assets"), 1);

        // B drops it too: the row goes with the last link.
        assert_eq!(ingest("notes/b", "no images here"), 0);
        assert_eq!(store.count_image_assets().expect("assets"), 0);
        assert_eq!(unlinked_assets(&store), 0);
    }

    /// A row write that fails inside its transaction rolls back whole: the
    /// earlier images of the import stay committed, the failing asset keeps the
    /// row and the link it had, and nothing is left orphaned. The next import
    /// with a working lane completes the same work.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_failed_shared_asset_write_rolls_back_and_the_next_import_completes() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, settings) = shared_store(dir.path());
        create_concepts(&store, &["notes/a", "notes/b"]);
        let pools = Pools::new();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ingest = |engine: &dyn Embedder, concept: &str, body: &str| {
            ingest_concept_images(
                &store,
                &settings,
                engine,
                &pools,
                concept,
                body,
                Some(&bundle),
                Some(&bundle),
            )
        };

        // The second document gives `chart` the row and the link it keeps.
        let good = SharedText {
            calls: std::sync::Arc::clone(&calls),
            short: None,
        };
        ingest(&good, "notes/b", "![](okf-asset://chart)").expect("the chart row");
        let (_, _, chart_caption, chart_hash, chart_vector) = asset_row(&store, "chart");
        assert_eq!(chart_caption, "chart");
        let epoch_before = store.meta_int("write_epoch").expect("epoch").unwrap_or(0);

        // The first document wants two images: `logo` is new and commits, then
        // `chart`'s row write is refused by the vector's width.
        let broken = SharedText {
            calls: std::sync::Arc::clone(&calls),
            short: Some("broken"),
        };
        let err = ingest(
            &broken,
            "notes/a",
            "![](okf-asset://logo)\n\n![broken](okf-asset://chart)",
        )
        .expect_err("the short vector fails the write");
        assert!(err.message.contains("ARRAY"), "{}", err.message);

        // The earlier image of that import is committed and linked.
        assert_eq!(
            linked_captions(&store, "notes/a"),
            vec![("logo".to_string(), "logo".to_string())]
        );
        // The failed row write rolled back: `chart` is exactly as it was, and
        // still linked to its document only.
        let (_, alt, caption, hash, vector) = asset_row(&store, "chart");
        assert_eq!(alt, "");
        assert_eq!(caption, chart_caption);
        assert_eq!(hash, chart_hash);
        assert_eq!(vector, chart_vector);
        assert_eq!(
            linked_captions(&store, "notes/b"),
            vec![("chart".to_string(), "chart".to_string())]
        );
        assert_eq!(
            unlinked_assets(&store),
            0,
            "a rolled back write leaves no row and no dangling link"
        );

        // The same import with a working lane completes: each asset once, the
        // links as the documents ask for them, and the epoch only forwards.
        let epoch_after_failure = store.meta_int("write_epoch").expect("epoch").unwrap_or(0);
        assert!(
            epoch_after_failure > epoch_before,
            "the logo write committed"
        );
        ingest(
            &good,
            "notes/a",
            "![](okf-asset://logo)\n\n![broken](okf-asset://chart)",
        )
        .expect("the retry");
        let epoch_after = store.meta_int("write_epoch").expect("epoch").unwrap_or(0);
        assert!(epoch_after > epoch_after_failure);
        assert_eq!(store.count_image_assets().expect("assets"), 2);
        assert_eq!(
            linked_captions(&store, "notes/a"),
            vec![
                ("chart".to_string(), "broken".to_string()),
                ("logo".to_string(), "logo".to_string())
            ]
        );
        assert_eq!(
            linked_captions(&store, "notes/b"),
            vec![("chart".to_string(), "broken".to_string())]
        );
        assert_eq!(unlinked_assets(&store), 0);
    }

    /// A path-based image keeps the fallback caption it always had: its id
    /// names the document, so the row is never shared and the document and the
    /// index in the caption cost nothing.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_path_image_keeps_the_document_in_its_fallback_caption() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let (store, settings) = shared_store(dir.path());
        create_concepts(&store, &["notes/a"]);
        let pools = Pools::new();
        assert_eq!(
            ingest_concept_images(
                &store,
                &settings,
                &IngestText,
                &pools,
                "notes/a",
                "![](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest"),
            1
        );
        let images = store.list_images("notes/a").expect("images");
        let id = images[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        assert!(
            id.starts_with("img_"),
            "a path-based id, not a shared okf-asset one: {id}"
        );
        assert_eq!(
            asset_row(&store, &id).2,
            "chart.png (image 1 in a)",
            "the document and the index stay in a path-based caption"
        );
    }

    /// A text model the registry pairs with no vision model: the implicit lane
    /// falls back to nano vision, which answers another text model. Ingest has
    /// to see that from settings and the registry, store captions, write no
    /// pin, and never open the lane to find out.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn an_implicit_fallback_lane_ingests_captions_without_opening_it() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let path = dir.path().join("fallback.db");
        Store::init(&path, 3).expect("init");
        let text_model = "jinaai/jina-embeddings-v5-text-small-retrieval";
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: text_model.into(),
            mode: "omni".into(),
            ..Settings::default()
        };
        assert_eq!(settings.image_model_id, None);
        let store = Store::open_writable(&settings).expect("store");
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        // Nothing preloaded: opening the lane would need the ONNX weights.
        let pools = Pools::new();
        let log = LogCapture::new();
        assert_eq!(
            log.with(|| ingest_concept_images(
                &store,
                &settings,
                &TextLane(text_model),
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            ))
            .expect("caption ingest"),
            1
        );
        // The user has to be able to tell this fallback from a silent one:
        // `with_default` records only on this thread, and the warning is
        // emitted there, in the branch that decides the lane.
        let lines = log.lines();
        let warning = lines
            .iter()
            .find(|line| line.contains("using captions"))
            .unwrap_or_else(|| panic!("the implicit-lane warning is logged: {lines:?}"));
        for mention in [
            "jina-v5-omni-nano-retrieval-vision",
            text_model,
            "using captions",
        ] {
            assert!(
                warning.contains(mention),
                "{mention} is named in: {warning}"
            );
        }
        assert!(
            !pools.vision.is_loaded(),
            "the implicit fallback is decided before the lane is opened"
        );
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, alt, caption, hash, _) = asset_row(&store, &id);
        assert_eq!(route, "text", "captions, not unreachable vision vectors");
        assert_eq!(alt, "sales chart");
        assert_eq!(caption, "sales chart");
        assert_eq!(hash, crate::image_ingest::text_hash("sales chart"));
        assert_no_image_pins(&store);
    }

    /// The default lane of a text model the registry does pair still writes
    /// vision vectors and pins them: the caption route is only for a mismatch.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_matched_implicit_lane_still_encodes_and_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let (store, settings) = ingest_store(dir.path());
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        let pools = Pools::new();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        pools.vision.preload(std::sync::Arc::new(CountingVision {
            calls: std::sync::Arc::clone(&calls),
        }));
        assert_eq!(
            ingest_concept_images(
                &store,
                &settings,
                &TextLane("google/embeddinggemma-2"),
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("vision ingest"),
            1
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            1,
            "the matched lane encodes"
        );
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, _, _, _, vector) = asset_row(&store, &id);
        assert_eq!(route, "vision-onnx");
        assert_eq!(vector, vec![4.0, 4.0, 4.0]);
        for (key, value) in [
            ("embedding_image_model", "google/embeddinggemma-2-vision"),
            ("embedding_image_text_partner", "google/embeddinggemma-2"),
            ("embedding_image_space", "vision-space"),
            ("embedding_image_text_space", "text-space"),
        ] {
            assert_eq!(
                store.meta_text(key).expect("pin"),
                Some(value.into()),
                "{key}"
            );
        }
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(32)
        );
    }

    /// An explicit `image_model_id` naming a lane paired with another text
    /// model is refused, not routed to captions: the user asked for that lane.
    /// The refusal comes before the first pin and holds on the retry.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn an_explicitly_unpaired_lane_is_refused_before_any_pin() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let path = dir.path().join("explicit.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: "google/embeddinggemma-2".into(),
            mode: "omni".into(),
            image_model_id: Some("jina-v5-omni-nano-retrieval-vision".into()),
            ..Settings::default()
        };
        let store = Store::open_writable(&settings).expect("store");
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        // The stub reports the partner the native lane reads from the registry,
        // so the test needs no model files.
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "jina-v5-omni-nano-retrieval-vision",
            partner: Some("jinaai/jina-embeddings-v5-text-nano-retrieval"),
        }));
        for attempt in 1..=2 {
            let err = ingest_concept_images(
                &store,
                &settings,
                &PinText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect_err("refused");
            assert_eq!(err.code, "IMAGE_PIN_MISMATCH", "attempt {attempt}");
            for mention in [
                "jina-v5-omni-nano-retrieval-vision",
                "jinaai/jina-embeddings-v5-text-nano-retrieval",
                "google/embeddinggemma-2",
            ] {
                assert!(err.message.contains(mention), "{}", err.message);
            }
            let remedy = err.remedy.clone().unwrap_or_default();
            for mention in ["image_model_id", "mode=text"] {
                assert!(remedy.contains(mention), "{remedy}");
            }
            assert_no_image_pins(&store);
        }
        assert!(
            store.list_images("notes/q3").expect("images").is_empty(),
            "no asset row was written"
        );
    }

    /// A graph the old fallback pinned into an unreachable space: the next
    /// import routes to captions without refusing, and a re-import moves the
    /// vision row it can no longer query.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_legacy_fallback_graph_moves_to_captions_on_the_next_import() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        let bytes = [0x89u8, b'P', b'N', b'G'];
        std::fs::write(bundle.join("chart.png"), bytes).expect("image");
        let path = dir.path().join("legacy.db");
        Store::init(&path, 3).expect("init");
        // Text-nano: the implicit lane is nano vision, so this is what the old
        // fallback stored before the pairing check existed.
        let nano_text = "jinaai/jina-embeddings-v5-text-nano-retrieval";
        let nano_vision = "jina-v5-omni-nano-retrieval-vision";
        let legacy = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: nano_text.into(),
            mode: "omni".into(),
            ..Settings::default()
        };
        let store = Store::open_writable(&legacy).expect("store");
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        let ingest = |settings: &Settings, engine: &dyn Embedder, pools: &Pools| {
            ingest_concept_images(
                &store,
                settings,
                engine,
                pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };
        let legacy_pools = Pools::new();
        legacy_pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: nano_vision,
            partner: Some(nano_text),
        }));
        assert_eq!(ingest(&legacy, &TextLane(nano_text), &legacy_pools), 1);
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, _, caption, hash, _) = asset_row(&store, &id);
        assert_eq!(route, "vision-onnx");
        assert_eq!(caption, "sales chart");
        assert_eq!(
            hash,
            crate::image_ingest::vision_hash(nano_vision, "fp32", &bytes)
        );
        // The pins the fallback lane wrote.
        assert_eq!(
            store.meta_text("embedding_image_model").expect("pin"),
            Some(nano_vision.into())
        );
        assert_eq!(
            store
                .meta_text("embedding_image_text_partner")
                .expect("pin"),
            Some(nano_text.into())
        );

        // The graph now opens on a text model the fallback cannot answer, with
        // no lane preloaded: the import must not open one.
        let now = Settings {
            db_path: legacy.db_path.clone(),
            embedding_dim: 3,
            model_id: "jinaai/jina-embeddings-v5-text-small-retrieval".into(),
            mode: "omni".into(),
            ..Settings::default()
        };
        let after = Pools::new();
        assert_eq!(
            ingest(
                &now,
                &TextLane("jinaai/jina-embeddings-v5-text-small-retrieval"),
                &after
            ),
            1
        );
        assert!(!after.vision.is_loaded(), "captions, no lane opened");
        let (route, _, caption, hash, vector) = asset_row(&store, &id);
        assert_eq!(route, "text", "the unreachable vision row moved");
        assert_eq!(caption, "sales chart");
        assert_eq!(hash, crate::image_ingest::text_hash("sales chart"));
        assert_eq!(vector, vec![3.0, 3.0, 3.0], "encoded by the text lane");
        // The row that held the fallback's vector is a caption row now, so the
        // import clears the pins that described it: nothing claims a vision
        // encoding this graph no longer holds, and the next import still routes
        // to captions.
        assert!(
            store
                .meta_text("embedding_image_model")
                .expect("pin")
                .is_none(),
            "the last vision row took the pins with it"
        );
        assert!(store
            .meta_int("embedding_image_precision")
            .expect("pin")
            .is_none());
        assert_eq!(
            ingest(
                &now,
                &TextLane("jinaai/jina-embeddings-v5-text-small-retrieval"),
                &Pools::new()
            ),
            1
        );
        assert_eq!(asset_row(&store, &id).0, "text");
    }

    /// The five pins a legacy unpaired fallback lane wrote: the jina nano
    /// vision model, the precision it encoded at, its space and the text model
    /// it answered.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn seed_legacy_pins(store: &Store) {
        for (key, value) in [
            (
                "embedding_image_model",
                "jina-v5-omni-nano-retrieval-vision",
            ),
            ("embedding_image_space", "vision-space-old"),
            (
                "embedding_image_text_partner",
                "jinaai/jina-embeddings-v5-text-nano-retrieval",
            ),
        ] {
            store.set_meta_text(key, value).expect("pin");
        }
        store
            .set_meta_int("embedding_image_precision", 16)
            .expect("pin");
    }

    /// The pins of the configured vision model at the precision and in the
    /// space it encoded the stored rows in, before the precision changed.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn pin_vision_at(store: &Store, precision: i64, space: &str) {
        for (key, value) in [
            ("embedding_image_model", "google/embeddinggemma-2-vision"),
            ("embedding_image_text_partner", "google/embeddinggemma-2"),
            ("embedding_image_space", space),
        ] {
            store.set_meta_text(key, value).expect("pin");
        }
        store
            .set_meta_int("embedding_image_precision", precision)
            .expect("pin");
    }

    /// One ImageAsset on the vision route, as an import of the old fallback
    /// lane left it.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn add_vision_row(store: &Store, id: &str) {
        store
            .write(
                "CREATE (:ImageAsset {id: $id, file_name: 'chart.png', mime_type: \
                 'image/png', caption: 'sales chart', alt_text: 'sales chart', \
                 embed_route: 'vision-onnx', content_hash: 'stale-hash', data: $data})",
                vec![
                    ("id", Value::String(id.into())),
                    ("data", Value::Blob(vec![0x89, b'P', b'N', b'G'])),
                ],
            )
            .expect("vision row");
    }

    /// A thread-scoped `tracing` recorder: `with_default` only affects the
    /// calling thread, so a test can assert a log line without racing the
    /// parallel test threads or installing a global subscriber.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct LogCapture(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    #[cfg(any(feature = "vision", feature = "external"))]
    impl LogCapture {
        fn new() -> Self {
            Self(std::sync::Arc::new(std::sync::Mutex::new(Vec::new())))
        }

        fn with<R>(&self, f: impl FnOnce() -> R) -> R {
            let dispatch = tracing::Dispatch::new(Self(std::sync::Arc::clone(&self.0)));
            tracing::dispatcher::with_default(&dispatch, f)
        }

        fn lines(&self) -> Vec<String> {
            self.0.lock().expect("log").clone()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl tracing::Subscriber for LogCapture {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut message = String::new();
            event.record(&mut MessageField(&mut message));
            if !message.is_empty() {
                self.0.lock().expect("log").push(message);
            }
        }
        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// The `message` field of one `tracing` event.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct MessageField<'a>(&'a mut String);

    #[cfg(any(feature = "vision", feature = "external"))]
    impl tracing::field::Visit for MessageField<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                use std::fmt::Write as _;
                let _ = write!(self.0, "{value:?}");
            }
        }
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                self.0.push_str(value);
            }
        }
    }

    /// A graph an older fallback pinned into an unreachable space, with every
    /// vision row since moved to captions: no stored vector reads the pins, so
    /// a paired explicit `image_model_id` replaces them instead of dead-ending
    /// the import. The replacement happens in the pin transaction and is
    /// logged.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn stale_pins_without_a_vision_row_are_replaced_on_the_next_import() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let path = dir.path().join("stale-pins.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: "google/embeddinggemma-2".into(),
            mode: "omni".into(),
            image_model_id: Some("google/embeddinggemma-2-vision".into()),
            ..Settings::default()
        };
        let store = Store::open_writable(&settings).expect("store");
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        seed_legacy_pins(&store);
        assert_eq!(
            store.count_image_routes().expect("routes"),
            (0, 0),
            "no vision row is behind the stale pins"
        );
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));

        let log = LogCapture::new();
        assert_eq!(
            log.with(|| ingest_concept_images(
                &store,
                &settings,
                &PinText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            ))
            .expect("the stale pins are inert"),
            1
        );
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, _, caption, hash, vector) = asset_row(&store, &id);
        assert_eq!(route, "vision-onnx", "the configured lane encodes");
        assert_eq!(caption, "sales chart");
        assert_eq!(
            hash,
            crate::image_ingest::vision_hash(
                "google/embeddinggemma-2-vision",
                "fp32",
                &[0x89, b'P', b'N', b'G']
            )
        );
        assert_eq!(vector, vec![1.0; 3]);
        // Every pin the lane owns now names the configured lane, not the old
        // fallback's.
        for (key, value) in [
            ("embedding_image_model", "google/embeddinggemma-2-vision"),
            ("embedding_image_text_partner", "google/embeddinggemma-2"),
            ("embedding_image_space", "vision-space"),
            ("embedding_image_text_space", "text-space"),
        ] {
            assert_eq!(
                store.meta_text(key).expect("pin"),
                Some(value.into()),
                "{key}"
            );
        }
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(32),
            "the precision of the lane that now owns the pins"
        );
        let lines = log.lines();
        assert!(
            lines.iter().any(|line| {
                line.contains("replacing the image pins of 'jina-v5-omni-nano-retrieval-vision'")
            }),
            "the replacement is logged: {lines:?}"
        );
    }

    /// The same state with one vision row left: that row's vector was written
    /// by the old lane, so the switch is refused with the facts a client needs
    /// and a remedy naming the policies that can move the row.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn stale_pins_behind_a_vision_row_are_refused_with_a_remedy() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let path = dir.path().join("refused-pins.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: "google/embeddinggemma-2".into(),
            mode: "omni".into(),
            image_model_id: Some("google/embeddinggemma-2-vision".into()),
            ..Settings::default()
        };
        let store = Store::open_writable(&settings).expect("store");
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        seed_legacy_pins(&store);
        add_vision_row(&store, "imgv");
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));

        let err = ingest_concept_images(
            &store,
            &settings,
            &PinText,
            &pools,
            "notes/q3",
            "![sales chart](chart.png)",
            Some(&bundle),
            Some(&bundle),
        )
        .expect_err("a vision row depends on the pins");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        for (key, value) in [
            (
                "pinned_model",
                Json::String("jina-v5-omni-nano-retrieval-vision".into()),
            ),
            (
                "configured_model",
                Json::String("google/embeddinggemma-2-vision".into()),
            ),
            ("vision_rows", Json::from(1)),
        ] {
            assert_eq!(err.fields.get(key), Some(&value), "{key}");
        }
        let remedy = err.remedy.clone().unwrap_or_default();
        for mention in [
            "okf reembed --images reembed",
            "okf reembed --images demote",
            "embedding.image_model_id",
            "jina-v5-omni-nano-retrieval-vision",
        ] {
            assert!(remedy.contains(mention), "{mention} is missing: {remedy}");
        }
        // The refusal rolls the pin group back: the graph an earlier import
        // left is exactly as it was.
        for (key, value) in [
            (
                "embedding_image_model",
                "jina-v5-omni-nano-retrieval-vision",
            ),
            ("embedding_image_space", "vision-space-old"),
            (
                "embedding_image_text_partner",
                "jinaai/jina-embeddings-v5-text-nano-retrieval",
            ),
        ] {
            assert_eq!(
                store.meta_text(key).expect("pin"),
                Some(value.into()),
                "{key} moved"
            );
        }
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(16)
        );
        assert_eq!(
            store.meta_text("embedding_image_text_space").expect("pin"),
            None,
            "the refused import pinned no text space"
        );
        assert!(
            store.list_images("notes/q3").expect("images").is_empty(),
            "no asset row was written"
        );
    }

    /// A configured lane the registry pairs with nobody and that declares no
    /// partner: `images=reembed` would refuse it in turn, so the remedy does not
    /// name a policy that cannot run.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn an_unpaired_configured_lane_is_not_offered_a_vision_reembed() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let path = dir.path().join("unpaired-pins.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: "google/embeddinggemma-2".into(),
            mode: "omni".into(),
            image_model_id: Some("acme/mystery-vision".into()),
            ..Settings::default()
        };
        let store = Store::open_writable(&settings).expect("store");
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        seed_legacy_pins(&store);
        add_vision_row(&store, "imgv");
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "acme/mystery-vision",
            partner: None,
        }));

        let err = ingest_concept_images(
            &store,
            &settings,
            &PinText,
            &pools,
            "notes/q3",
            "![sales chart](chart.png)",
            Some(&bundle),
            Some(&bundle),
        )
        .expect_err("a vision row depends on the pins");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert_eq!(
            err.fields.get("configured_model"),
            Some(&Json::String("acme/mystery-vision".into()))
        );
        assert_eq!(err.fields.get("vision_rows"), Some(&Json::from(1)));
        let remedy = err.remedy.clone().unwrap_or_default();
        assert!(
            !remedy.contains("--images reembed"),
            "a policy that would refuse is not offered: {remedy}"
        );
        for mention in ["okf reembed --images demote", "embedding.image_model_id"] {
            assert!(remedy.contains(mention), "{mention} is missing: {remedy}");
        }
    }

    /// The same vision model at another precision, with no vision row stored:
    /// the precision and space pins describe an encoding the graph no longer
    /// holds, so the import repoints them to the configured lane and logs it.
    /// A precision-only change is no model switch and is never refused.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_new_precision_without_a_vision_row_repoints_the_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let path = dir.path().join("precision-pins.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: "google/embeddinggemma-2".into(),
            mode: "omni".into(),
            image_model_id: Some("google/embeddinggemma-2-vision".into()),
            ..Settings::default()
        };
        let store = Store::open_writable(&settings).expect("store");
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        pin_vision_at(&store, 16, "vision-space-old");
        assert_eq!(
            store.count_image_routes().expect("routes"),
            (0, 0),
            "no vision row is behind the old precision"
        );
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));

        let log = LogCapture::new();
        assert_eq!(
            log.with(|| ingest_concept_images(
                &store,
                &settings,
                &PinText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            ))
            .expect("the old precision is inert"),
            1
        );
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, _, _, hash, _) = asset_row(&store, &id);
        assert_eq!(route, "vision-onnx", "the configured lane encodes");
        assert_eq!(
            hash,
            crate::image_ingest::vision_hash(
                "google/embeddinggemma-2-vision",
                "fp32",
                &[0x89, b'P', b'N', b'G']
            )
        );
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(32),
            "the precision followed the lane"
        );
        assert_eq!(
            store.meta_text("embedding_image_space").expect("pin"),
            Some("vision-space".into()),
            "the space followed the lane, not the old precision"
        );
        assert_eq!(
            store.meta_text("embedding_image_model").expect("pin"),
            Some("google/embeddinggemma-2-vision".into()),
            "the model pin never moved"
        );
        let lines = log.lines();
        assert!(
            lines.iter().any(|line| {
                line.contains("repointing the image pins")
                    && line.contains("from fp16")
                    && line.contains("to fp32")
            }),
            "the repoint is logged: {lines:?}"
        );
    }

    /// The same model at the same precision, but the lane writes another space
    /// (an external host that renamed it, or a native revision bump): the space
    /// pin follows when nothing is stored in the old one.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_new_space_for_the_same_model_repoints_the_space_pin() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings) = pin_store(dir.path(), Some("google/embeddinggemma-2-vision"));
        pin_vision_at(&store, 32, "vision-space-old");
        let host = PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        };
        let log = LogCapture::new();
        log.with(|| pin_image_graph(&store, &settings, &PinText, &host))
            .expect("the old space is inert");
        assert_eq!(
            store.meta_text("embedding_image_space").expect("pin"),
            Some("vision-space".into())
        );
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(32),
            "the precision pin was already the lane's"
        );
        let lines = log.lines();
        assert!(
            lines.iter().any(|line| {
                line.contains("repointing the image pins")
                    && line.contains("vision-space-old")
                    && line.contains("vision-space)")
            }),
            "the repoint is logged: {lines:?}"
        );
    }

    /// The same vision model at another precision with a vision row still
    /// stored: the pins describe that row, so the import keeps them, warns once
    /// per ingest call with the remedy that unifies the graph, and encodes the
    /// new asset at the configured precision.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_new_precision_behind_a_vision_row_warns_and_keeps_the_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = dir.path().join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let path = dir.path().join("mixed-precision-pins.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings {
            db_path: path.to_string_lossy().into_owned(),
            embedding_dim: 3,
            model_id: "google/embeddinggemma-2".into(),
            mode: "omni".into(),
            image_model_id: Some("google/embeddinggemma-2-vision".into()),
            ..Settings::default()
        };
        let store = Store::open_writable(&settings).expect("store");
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        pin_vision_at(&store, 16, "vision-space-old");
        add_vision_row(&store, "imgv");
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));

        let log = LogCapture::new();
        assert_eq!(
            log.with(|| ingest_concept_images(
                &store,
                &settings,
                &PinText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            ))
            .expect("a precision-only change is not refused"),
            1
        );
        let new_id = store
            .list_images("notes/q3")
            .expect("images")
            .iter()
            .filter_map(|row| row.get("id").and_then(|value| value.as_str()))
            .find(|id| *id != "imgv")
            .expect("the imported asset")
            .to_string();
        let (route, _, _, hash, vector) = asset_row(&store, &new_id);
        assert_eq!(route, "vision-onnx", "the import stays on the vision route");
        assert_eq!(
            hash,
            crate::image_ingest::vision_hash(
                "google/embeddinggemma-2-vision",
                "fp32",
                &[0x89, b'P', b'N', b'G']
            ),
            "the new row is encoded at the configured precision"
        );
        assert_eq!(vector, vec![1.0; 3]);
        // The pins still describe the row that is stored, not the lane that
        // just encoded a new one.
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(16)
        );
        assert_eq!(
            store.meta_text("embedding_image_space").expect("pin"),
            Some("vision-space-old".into())
        );
        let warnings: Vec<String> = log
            .lines()
            .into_iter()
            .filter(|line| line.contains("reembed --images reembed"))
            .collect();
        assert_eq!(warnings.len(), 1, "one warning per ingest call");
        for mention in ["fp16", "fp32", "vision-space-old", "vision-space"] {
            assert!(
                warnings[0].contains(mention),
                "{mention} is missing: {}",
                warnings[0]
            );
        }
    }

    #[test]
    fn image_refs_ignore_titles_and_keep_angle_sources() {
        let body = concat!(
            "![fox](pic.png \"A titled fox\")\n",
            "![other](<path with spaces.png> 'single title')\n",
            "![plain](plain.png)\n",
        );
        assert_eq!(
            super::extract_refs(body),
            vec![
                ("fox".to_string(), "pic.png".to_string()),
                ("other".to_string(), "path with spaces.png".to_string()),
                ("plain".to_string(), "plain.png".to_string()),
            ]
        );
    }

    #[test]
    fn asset_ids_refuse_traversal_and_absolute_paths() {
        let valid = "img_01234567-89ab-cdef-0123-456789abcdef";
        assert_eq!(
            super::okf_asset_id(&format!("okf-asset://{valid}")),
            Some(valid.to_string())
        );
        for bad in [
            "okf-asset://../../etc/passwd",
            "okf-asset:///etc/passwd",
            "okf-asset://C:/Users/secret.txt",
            "okf-asset://name:stream",
            "okf-asset://..",
            "okf-asset://.",
            "okf-asset://",
            "okf-asset://%2e%2e%2fsecret",
        ] {
            assert_eq!(super::okf_asset_id(bad), None, "{bad} should be refused");
        }
    }

    #[test]
    fn asset_store_never_reads_outside_the_store_directory() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("bundle");
        let assets = root.join("_assets");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::write(temp.path().join("secret.txt"), b"top secret").unwrap();
        std::fs::write(assets.join("img_ok.png"), b"public").unwrap();
        assert_eq!(
            super::asset_store_bytes("img_ok", std::slice::from_ref(&root)),
            Some(b"public".to_vec())
        );
        assert_eq!(super::asset_store_bytes("../secret", &[root]), None);
    }

    #[cfg(feature = "external")]
    #[test]
    fn remote_domains_are_allowlisted_and_ssrf_safe() {
        let patterns = vec!["*.example.com".to_string(), "cdn.test".to_string()];
        assert!(super::domain_allowed("img.example.com", &patterns));
        assert!(super::domain_allowed("example.com", &patterns));
        assert!(super::domain_allowed("cdn.test", &patterns));
        assert!(!super::domain_allowed("localhost", &patterns));
        assert!(!super::domain_allowed("127.0.0.1", &patterns));
        assert!(!super::domain_allowed("192.168.1.2", &patterns));
        assert!(!super::domain_allowed("172.20.1.2", &patterns));
        assert!(!super::domain_allowed("10.0.0.1", &patterns));
        assert!(!super::domain_allowed("evil.test", &patterns));
        assert!(super::domain_allowed("anything.test", &[]));
    }

    #[cfg(feature = "external")]
    #[test]
    fn resolved_private_and_special_addresses_are_blocked() {
        use std::net::{IpAddr, Ipv4Addr};
        for ip in [
            "0.0.0.0",
            "10.1.2.3",
            "100.64.0.1",
            "127.0.0.1",
            "169.254.1.1",
            "172.16.0.1",
            "192.0.0.1",
            "192.0.2.1",
            "192.168.1.2",
            "198.51.100.7",
            "203.0.113.9",
            "224.0.0.1",
            "240.0.0.1",
        ] {
            let parsed: IpAddr = ip.parse().unwrap();
            assert!(super::ip_blocked(parsed), "{ip} should be blocked");
        }
        assert!(!super::ip_blocked(IpAddr::V4(Ipv4Addr::new(
            93, 184, 216, 34
        ))));
        assert!(super::ip_blocked("::1".parse().unwrap()));
        assert!(super::ip_blocked("fc00::1".parse().unwrap()));
        assert!(super::ip_blocked("fe80::1".parse().unwrap()));
        assert!(super::ip_blocked("ff02::1".parse().unwrap()));
        assert!(!super::ip_blocked("2606:4700:4700::1111".parse().unwrap()));
    }

    /// A second vision lane: another model, another space and another
    /// precision, so the pins it writes differ from the ones a graph carried
    /// before its rows went away.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct NewLaneVision;

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for NewLaneVision {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("NewLaneVision").finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl VisionEncoder for NewLaneVision {
        fn encode_image(&self, _data: &[u8]) -> Result<Vec<f32>> {
            Ok(vec![5.0; 3])
        }
        fn model_id(&self) -> &str {
            "test/vision-new"
        }
        fn dim(&self) -> usize {
            3
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            "fp16"
        }
        fn space(&self) -> Option<String> {
            Some("vision-space-new".into())
        }
        fn text_partner(&self) -> Option<&str> {
            Some("google/embeddinggemma-2")
        }
    }

    /// A bundle with one image, a concept that imports it, and the pinned
    /// vision lane `PinVision` behind a preloaded pool.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn vision_import_store(dir: &std::path::Path) -> (Store, Settings, Pools, std::path::PathBuf) {
        let bundle = dir.join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89, b'P', b'N', b'G']).expect("image");
        let (store, settings) = ingest_store(dir);
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));
        (store, settings, pools, bundle)
    }

    /// The orphan unlink is a removal path: when the document stops referencing
    /// the graph's last vision row, the row and the image pins that described it
    /// go in one transaction, so nothing keeps naming an encoder the graph no
    /// longer holds.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn orphaning_the_last_vision_row_clears_the_image_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings, pools, bundle) = vision_import_store(dir.path());
        let ingest = |body: &str| {
            ingest_concept_images(
                &store,
                &settings,
                &PinText,
                &pools,
                "notes/q3",
                body,
                Some(&bundle),
                Some(&bundle),
            )
            .expect("ingest")
        };
        assert_eq!(ingest("![sales chart](chart.png)"), 1);
        assert_eq!(
            store
                .meta_text("embedding_image_model")
                .expect("pin")
                .as_deref(),
            Some("google/embeddinggemma-2-vision")
        );

        assert_eq!(ingest("the chart is gone"), 0);

        assert_eq!(store.count_image_assets().expect("assets"), 0);
        assert!(
            store
                .meta_text("embedding_image_model")
                .expect("pin")
                .is_none(),
            "the pins went with the last vision row"
        );
        assert!(store
            .meta_text("embedding_image_space")
            .expect("pin")
            .is_none());
        assert!(store
            .meta_text("embedding_image_text_partner")
            .expect("pin")
            .is_none());
        assert!(store
            .meta_int("embedding_image_precision")
            .expect("pin")
            .is_none());
        assert_eq!(
            store.pin_info().expect("pin info")["image"]["pinned_model"],
            Json::Null
        );
    }

    /// An import that routes the rows to captions rewrites a stored vision row
    /// onto the text route. That is the graph losing a vision vector without
    /// deleting a row, so the pins go with it — and the text space pin, which
    /// names the space the caption vector now lives in, stays.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_caption_rewrite_of_the_last_vision_row_clears_the_image_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings, pools, bundle) = vision_import_store(dir.path());
        assert_eq!(
            ingest_concept_images(
                &store,
                &settings,
                &PinText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("vision ingest"),
            1
        );
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        let (route, ..) = asset_row(&store, &id);
        assert_eq!(route, "vision-onnx");
        let text_space = store
            .meta_text("embedding_image_text_space")
            .expect("pin")
            .expect("text space pin");

        let mut caption_settings = settings.clone();
        caption_settings.mode = "text".into();
        assert_eq!(
            ingest_concept_images(
                &store,
                &caption_settings,
                &PinText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("caption ingest"),
            1
        );

        let (route, ..) = asset_row(&store, &id);
        assert_eq!(route, "text", "the row moved off the vision route");
        assert!(store
            .meta_text("embedding_image_model")
            .expect("pin")
            .is_none());
        assert!(store
            .meta_int("embedding_image_precision")
            .expect("pin")
            .is_none());
        assert_eq!(
            store
                .meta_text("embedding_image_text_space")
                .expect("pin")
                .as_deref(),
            Some(text_space.as_str()),
            "the caption vector still lives in the pinned text space"
        );
    }

    /// Once the last vision row is gone, the pins are too, so a vision import of
    /// a lane that differs from them pins itself: no stale-pin refusal, and
    /// `pin_info` names the lane that actually encoded the rows.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_vision_import_re_pins_a_graph_whose_last_vision_row_was_purged() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (store, settings, pools, bundle) = vision_import_store(dir.path());
        assert_eq!(
            ingest_concept_images(
                &store,
                &settings,
                &PinText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("vision ingest"),
            1
        );
        crate::purge::purge_concept(&store, "notes/q3").expect("purge");
        assert_eq!(store.count_image_assets().expect("assets"), 0);
        assert!(store
            .meta_text("embedding_image_model")
            .expect("pin")
            .is_none());

        // Another lane, another space and another precision: the graph holds no
        // vector from the old pins, so nothing may refuse the new ones.
        let mut new_settings = settings.clone();
        new_settings.image_model_id = Some("test/vision-new".into());
        pools.vision.preload(std::sync::Arc::new(NewLaneVision));
        store
            .write(
                "CREATE (:Concept {id: 'notes/q3', type: 'note', title: 'Q3'})",
                vec![],
            )
            .expect("concept");
        assert_eq!(
            ingest_concept_images(
                &store,
                &new_settings,
                &PinText,
                &pools,
                "notes/q3",
                "![sales chart](chart.png)",
                Some(&bundle),
                Some(&bundle),
            )
            .expect("a graph with no vision row refuses no lane"),
            1
        );

        assert_eq!(
            store
                .meta_text("embedding_image_model")
                .expect("pin")
                .as_deref(),
            Some("test/vision-new")
        );
        assert_eq!(
            store
                .meta_text("embedding_image_space")
                .expect("pin")
                .as_deref(),
            Some("vision-space-new")
        );
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(16)
        );
        let info = store.pin_info().expect("pin info");
        assert_eq!(info["image"]["pinned_model"], "test/vision-new");
        assert_eq!(info["image"]["pinned_space"], "vision-space-new");
        assert_eq!(info["image"]["pinned_precision"], "fp16");
    }

    /// A bundle with one file per name, each holding distinct bytes so two
    /// images never share a hash by accident.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn image_bundle(dir: &std::path::Path, names: &[&str]) -> std::path::PathBuf {
        let bundle = dir.join("bundle");
        std::fs::create_dir_all(&bundle).expect("bundle");
        for (index, name) in names.iter().enumerate() {
            let bytes = [0x89, b'P', b'N', b'G', b'-', b'0' + index as u8];
            std::fs::write(bundle.join(name), bytes).expect("image");
        }
        bundle
    }

    /// One document as the importer builds it: a bundle file, a body, a content
    /// signature.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn parsed_doc(
        bundle: &std::path::Path,
        rel: &str,
        body: &str,
        sig: &str,
    ) -> crate::ingest::Parsed {
        crate::ingest::Parsed {
            id: rel.trim_end_matches(".md").to_string(),
            title: rel.to_string(),
            concept_type: "note".into(),
            description: None,
            resource: None,
            tags: Vec::new(),
            timestamp: None,
            authored: std::collections::BTreeMap::new(),
            body: body.into(),
            search_text_override: None,
            extra: std::collections::BTreeMap::new(),
            sig: sig.into(),
            path: bundle.join(rel),
            alias: String::new(),
            source_root: Some(bundle.to_path_buf()),
            synthetic: true,
        }
    }

    /// Import one document through the real path: `commit_parsed` replaces the
    /// concept and then runs the image step, exactly as an import does. A leak
    /// test must go through it, because the replacement is what the image step
    /// reads.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn import_doc(
        store: &Store,
        settings: &Settings,
        engine: &dyn Embedder,
        pools: &Pools,
        bundle: &std::path::Path,
        item: &crate::ingest::Parsed,
    ) {
        crate::ingest::commit_parsed(
            store,
            settings,
            engine,
            pools,
            std::slice::from_ref(item),
            Some(bundle),
            true,
            true,
        )
        .expect("import");
    }

    /// The leak, through the real import path: `import_one` detaches the
    /// concept and recreates it, and the image step finds the images a document
    /// dropped through the concept's `INCLUDES_ASSET` edges. The detach took
    /// them with it, so the dropped row stayed unlinked — with its bytes and its
    /// vector in `image_omni_idx` — forever.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_re_import_drops_the_image_row_the_document_no_longer_references() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = image_bundle(dir.path(), &["chart.png", "chart-old.png"]);
        let (store, settings) = ingest_store(dir.path());
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));
        let first = parsed_doc(
            &bundle,
            "notes/q3.md",
            "![sales chart](chart.png)\n\n![sales chart, last quarter](chart-old.png)",
            "sig-one",
        );
        import_doc(&store, &settings, &PinText, &pools, &bundle, &first);
        assert_eq!(store.count_image_assets().expect("assets"), 2);
        assert_eq!(store.list_images("notes/q3").expect("images").len(), 2);

        let second = parsed_doc(
            &bundle,
            "notes/q3.md",
            "![sales chart](chart.png)",
            "sig-two",
        );
        import_doc(&store, &settings, &PinText, &pools, &bundle, &second);

        assert_eq!(store.list_images("notes/q3").expect("images").len(), 1);
        assert_eq!(
            store.count_image_assets().expect("assets"),
            1,
            "the row the document stopped referencing is deleted, not left unlinked"
        );
        assert_eq!(unlinked_assets(&store), 0, "and nothing is left unlinked");
    }

    /// A shared `okf-asset://` row is reference counted across documents: the
    /// re-import that drops the reference keeps it while another document still
    /// links it, and the re-import that drops the last one deletes it.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_re_import_keeps_a_shared_asset_row_another_document_links() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = shared_bundle(dir.path());
        let (store, settings) = shared_store(dir.path());
        let pools = Pools::new();
        let engine = SharedText {
            calls: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            short: None,
        };
        let with_logo = "![logo](okf-asset://logo)";
        let without = "the logo moved to the cover";
        let a = parsed_doc(&bundle, "notes/a.md", with_logo, "sig-a1");
        let b = parsed_doc(&bundle, "notes/b.md", with_logo, "sig-b1");
        import_doc(&store, &settings, &engine, &pools, &bundle, &a);
        import_doc(&store, &settings, &engine, &pools, &bundle, &b);
        assert_eq!(store.count_image_assets().expect("assets"), 1);
        assert_eq!(store.list_images("notes/a").expect("images").len(), 1);
        assert_eq!(store.list_images("notes/b").expect("images").len(), 1);

        let a2 = parsed_doc(&bundle, "notes/a.md", without, "sig-a2");
        import_doc(&store, &settings, &engine, &pools, &bundle, &a2);
        assert_eq!(
            store.count_image_assets().expect("assets"),
            1,
            "another document still links the shared row"
        );
        assert_eq!(store.list_images("notes/a").expect("images").len(), 0);
        assert_eq!(store.list_images("notes/b").expect("images").len(), 1);
        assert_eq!(unlinked_assets(&store), 0);

        let b2 = parsed_doc(&bundle, "notes/b.md", without, "sig-b2");
        import_doc(&store, &settings, &engine, &pools, &bundle, &b2);
        assert_eq!(
            store.count_image_assets().expect("assets"),
            0,
            "the last document that referenced it stopped doing so"
        );
        assert_eq!(store.list_images("notes/b").expect("images").len(), 0);
    }

    /// The replacement keeps what the document still references: every row, the
    /// link to it, and its hash, so the re-import encodes no image again. With
    /// chunking off the concept embed is the only encode a re-import pays for.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_re_import_that_keeps_every_image_keeps_every_row_and_encodes_nothing() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = image_bundle(dir.path(), &["chart.png", "table.png"]);
        let (store, mut settings) = shared_store(dir.path());
        settings.enable_chunking = false;
        let pools = Pools::new();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = SharedText {
            calls: std::sync::Arc::clone(&calls),
            short: None,
        };
        let body = "![sales chart](chart.png)\n\n![table](table.png)";
        let doc = |sig| parsed_doc(&bundle, "notes/q3.md", body, sig);
        import_doc(&store, &settings, &engine, &pools, &bundle, &doc("sig-one"));
        assert_eq!(store.list_images("notes/q3").expect("images").len(), 2);
        let before = calls.load(std::sync::atomic::Ordering::Acquire);
        assert_eq!(before, 3, "two captions and the concept");

        import_doc(&store, &settings, &engine, &pools, &bundle, &doc("sig-two"));

        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Acquire),
            before + 1,
            "the stored hashes match, so no image is encoded again"
        );
        assert_eq!(store.count_image_assets().expect("assets"), 2);
        assert_eq!(
            store.list_images("notes/q3").expect("images").len(),
            2,
            "both links survive the replacement"
        );
        assert_eq!(unlinked_assets(&store), 0);
    }

    /// 65b514c's rule through the real path: the re-import that drops the
    /// graph's last vision image takes the row, and the pins that described its
    /// vector, in one transaction. The text space pin stays: the caption rows
    /// still live in that space.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_re_import_that_drops_the_last_vision_row_clears_the_image_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = image_bundle(dir.path(), &["chart.png"]);
        let (store, settings) = ingest_store(dir.path());
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));
        let first = parsed_doc(
            &bundle,
            "notes/q3.md",
            "![sales chart](chart.png)",
            "sig-one",
        );
        import_doc(&store, &settings, &PinText, &pools, &bundle, &first);
        let id = store.list_images("notes/q3").expect("images")[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        assert_eq!(asset_row(&store, &id).0, "vision-onnx");
        assert_eq!(
            store
                .meta_text("embedding_image_model")
                .expect("pin")
                .as_deref(),
            Some("google/embeddinggemma-2-vision")
        );
        let text_space = store
            .meta_text("embedding_image_text_space")
            .expect("pin")
            .expect("text space pin");

        let second = parsed_doc(&bundle, "notes/q3.md", "the chart is gone", "sig-two");
        import_doc(&store, &settings, &PinText, &pools, &bundle, &second);

        assert_eq!(store.count_image_assets().expect("assets"), 0);
        assert!(
            store
                .meta_text("embedding_image_model")
                .expect("pin")
                .is_none(),
            "the pins went with the last vision row"
        );
        assert!(store
            .meta_int("embedding_image_precision")
            .expect("pin")
            .is_none());
        assert_eq!(
            store
                .meta_text("embedding_image_text_space")
                .expect("pin")
                .as_deref(),
            Some(text_space.as_str())
        );
        assert_eq!(
            store.pin_info().expect("pin info")["image"]["pinned_model"],
            Json::Null
        );
    }

    /// A document that renames an image keeps the pins the new row needs: the
    /// dropped row goes, but it goes after the replacement was written, because
    /// the image pins are judged on the graph the import leaves behind. Judged
    /// before it, the old row is the last vision row and the import would end
    /// with a `vision-onnx` row and no pin describing it.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_re_import_that_replaces_a_vision_row_keeps_the_image_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let bundle = image_bundle(dir.path(), &["chart.png", "sales.png"]);
        let (store, settings) = ingest_store(dir.path());
        let pools = Pools::new();
        pools.vision.preload(std::sync::Arc::new(PinVision {
            model_id: "google/embeddinggemma-2-vision",
            partner: Some("google/embeddinggemma-2"),
        }));
        let first = parsed_doc(&bundle, "notes/q3.md", "![chart](chart.png)", "sig-one");
        import_doc(&store, &settings, &PinText, &pools, &bundle, &first);

        let second = parsed_doc(&bundle, "notes/q3.md", "![chart](sales.png)", "sig-two");
        import_doc(&store, &settings, &PinText, &pools, &bundle, &second);

        let images = store.list_images("notes/q3").expect("images");
        assert_eq!(images.len(), 1);
        let id = images[0]
            .get("id")
            .and_then(|value| value.as_str())
            .expect("asset id")
            .to_string();
        assert_eq!(asset_row(&store, &id).0, "vision-onnx");
        assert_eq!(
            store.count_image_assets().expect("assets"),
            1,
            "the renamed image's old row is deleted, not leaked"
        );
        assert_eq!(
            store.pin_info().expect("pin info")["image"]["pinned_model"],
            "google/embeddinggemma-2-vision",
            "the row the import left behind still needs its pins"
        );
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(32)
        );
    }

    /// The asset-file guard: an id only names a file when it is a bare name,
    /// so a stored id can never point outside the `_assets` directory it
    /// belongs to — and nothing else in the tree is ever deleted.
    #[test]
    fn an_asset_id_cannot_name_a_file_outside_the_store() {
        use super::{
            asset_file_name, asset_file_path, content_asset_id_for, remove_asset_file,
            ASSET_STORE_DIRNAME,
        };
        assert_eq!(asset_file_name("0f1e2d.png"), Some("0f1e2d.png"));
        for bad in [
            "",
            ".",
            "..",
            "../outside.png",
            "sub/inside.png",
            "sub\\inside.png",
            "C:inside.png",
            "a\0b.png",
            "\n",
        ] {
            assert_eq!(asset_file_name(bad), None, "{bad:?} is not a file name");
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let root = dir.path();
        std::fs::create_dir_all(root.join(ASSET_STORE_DIRNAME).join("sub")).expect("store");
        let kept = root.join("kept.png");
        std::fs::write(&kept, b"bytes").expect("file");
        // `_assets/../kept.png` is a real file, and still not this id's to
        // remove: the guard refuses the id, not the resolution.
        assert_eq!(asset_file_path(root, "../kept.png"), None);
        assert!(!remove_asset_file(root, "../kept.png"));
        assert!(!remove_asset_file(root, "sub/kept.png"));
        assert!(kept.is_file(), "nothing outside _assets was touched");
        // The real thing goes, and a second call finds nothing to remove. Only
        // a content-addressed name is even considered.
        let data = b"one stored image";
        let asset_id = content_asset_id_for(data, "image/png");
        let stored = root.join(ASSET_STORE_DIRNAME).join(&asset_id);
        std::fs::write(&stored, data).expect("stored asset");
        assert!(remove_asset_file(root, &asset_id));
        assert!(!stored.exists());
        assert!(!remove_asset_file(root, &asset_id));
    }

    /// `_assets` predates `kind="image"`, so a file in it is only the graph's to
    /// delete when it *is* a content-addressed copy: a hand-named file the user
    /// put there for a markdown reference is data, and a content-shaped name
    /// whose bytes do not hash to it is not this graph's copy either.
    #[test]
    fn only_a_content_addressed_file_is_removed() {
        use super::{
            content_asset_hex, content_asset_id_for, remove_asset_file, ASSET_ID_HEX,
            ASSET_STORE_DIRNAME,
        };
        let dir = tempfile::tempdir().expect("temp dir");
        let root = dir.path();
        let store = root.join(ASSET_STORE_DIRNAME);
        std::fs::create_dir_all(&store).expect("store");
        // Any bytes will do: the guard hashes them, it never decodes them.
        const STORED: &[u8] = &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 9, 9];
        let write = |name: &str, data: &[u8]| {
            let path = store.join(name);
            std::fs::write(&path, data).expect("asset file");
            path
        };

        // The id shape: 32 lowercase hex, then one stored extension.
        let id = content_asset_id_for(b"chart bytes", "image/jpeg");
        assert!(id.ends_with(".jpg"), "{id}");
        assert_eq!(
            content_asset_hex(&id),
            id.split_once('.').map(|(hex, _)| hex)
        );
        assert_eq!(
            content_asset_hex(&("A".repeat(ASSET_ID_HEX) + ".png")),
            None,
            "uppercase hex is not the shape kind=image writes"
        );
        assert_eq!(content_asset_hex("logo.png"), None);
        assert_eq!(
            content_asset_hex(&("0".repeat(ASSET_ID_HEX) + ".bmp")),
            None,
            "only the extensions content_asset_id_for writes"
        );
        assert_eq!(
            content_asset_hex(&("0".repeat(ASSET_ID_HEX - 1) + ".png")),
            None
        );

        // A hand-named file the user placed, referenced by a markdown document:
        // never a delete target, however its row goes.
        let hand_named = write("logo.png", STORED);
        assert!(!remove_asset_file(root, "logo.png"));
        assert!(hand_named.is_file(), "user data stays");

        // A content-shaped name whose bytes are other bytes: not this graph's
        // copy (the write would have happened under the other name).
        let other = content_asset_id_for(b"a different image", "image/png");
        let mismatched = write(&other, STORED);
        assert!(!remove_asset_file(root, &other));
        assert!(mismatched.is_file(), "a name is not a hash");

        // A directory that happens to carry a content id is not a file.
        std::fs::create_dir_all(store.join(content_asset_id_for(b"dir", "image/png")))
            .expect("directory");
        assert!(!remove_asset_file(
            root,
            &content_asset_id_for(b"dir", "image/png")
        ));

        // The real copy goes.
        let data = b"the stored image";
        let real = content_asset_id_for(data, "image/png");
        let real_path = write(&real, data);
        assert!(remove_asset_file(root, &real));
        assert!(!real_path.exists());
        assert!(hand_named.is_file() && mismatched.is_file());
    }
}
