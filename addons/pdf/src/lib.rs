//! Optional native PDF/Office plugin for OKFgraph.
//!
//! The C ABI is deliberately tiny so the slim core wheel never links bobine:
//!
//! - `okf_pdf_abi_version() -> u32`
//! - `okf_pdf_convert(input, workdir, config_json) -> JSON string`
//! - `okf_pdf_free(ptr)`
//!
//! The JSON result is either `{"md_path", "image_dir", "page_count"}` or
//! `{"error": "..."}`. Strings returned by `convert` must be released with
//! `okf_pdf_free`.

use bobine::config::ConverterConfig;
use bobine::converter::{HybridConverter, ProgressHooks};
use bobine::report::ConversionReport;
use serde_json::{json, Value as Json};
use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_uint};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const ABI_VERSION: c_uint = 1;

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    /// Warm converter: the ONNX sessions are expensive, so repeated PDF
    /// ingests on the same thread reuse them until the idle window expires
    /// or the conversion configuration changes.
    static WARM: RefCell<Option<Warm>> = const { RefCell::new(None) };
}

struct Warm {
    key: String,
    cache: PathBuf,
    last_used: Instant,
    converter: HybridConverter,
}

impl Warm {
    fn close(mut self) {
        self.converter.close();
    }
}

fn take_warm(key: &str, cache: &Path, idle: Duration) -> Option<Warm> {
    WARM.with(|slot| {
        let mut slot = slot.borrow_mut();
        let reusable = slot.as_ref().is_some_and(|warm| {
            warm.key == key && warm.cache == cache && warm.last_used.elapsed() <= idle
        });
        if reusable {
            return slot.take();
        }
        if let Some(stale) = slot.take() {
            stale.close();
        }
        None
    })
}

fn restore_warm(warm: Option<Warm>) {
    WARM.with(|slot| {
        if let Some(previous) = slot.replace(warm) {
            previous.close();
        }
    });
}

#[no_mangle]
pub extern "C" fn okf_pdf_abi_version() -> c_uint {
    ABI_VERSION
}

unsafe fn str_arg(ptr: *const c_char) -> Result<String, String> {
    if ptr.is_null() {
        return Err("null plugin argument".into());
    }
    Ok(CStr::from_ptr(ptr).to_string_lossy().into_owned())
}

fn error_json(message: impl Into<String>) -> CString {
    CString::new(json!({"error": message.into()}).to_string())
        .unwrap_or_else(|_| CString::new("{\"error\":\"plugin error\"}").expect("literal"))
}

/// A bobine failure about one file is a conversion outcome, not a missing
/// add-on. Mirror Python 0.15's typed `CONVERSION_FAILED` envelope so both
/// runners report the same code/fields/remedy for corrupt or unsupported
/// inputs.
fn conversion_error_json(input: &Path, message: impl Into<String>) -> CString {
    let source = input.to_string_lossy();
    let value = json!({
        "error": format!("bobine could not convert {source}: {}", message.into()),
        "fields": {"path": source, "converter": "bobine"},
        "remedy": "check the file opens in another reader, or route it through a different converter",
    });
    CString::new(value.to_string()).unwrap_or_else(|_| error_json("invalid path"))
}

fn default_cache_dir() -> PathBuf {
    if let Ok(cache) = std::env::var("HF_HUB_CACHE") {
        return PathBuf::from(cache);
    }
    if let Ok(home) = std::env::var("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    if let Ok(cache) = std::env::var("XDG_CACHE_HOME") {
        return PathBuf::from(cache).join("huggingface").join("hub");
    }
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home)
        .join(".cache")
        .join("huggingface")
        .join("hub")
}

fn result_json(
    md_path: &Path,
    image_dir: &Path,
    page_count: usize,
    report: &ConversionReport,
) -> CString {
    let value = json!({
        "md_path": md_path.to_string_lossy(),
        "image_dir": image_dir.to_string_lossy(),
        "page_count": page_count as i64,
        "report": report,
    });
    CString::new(value.to_string()).unwrap_or_else(|_| error_json("invalid path"))
}

fn parse_config_json(config: &str) -> Result<(ConverterConfig, PathBuf, Duration, String), String> {
    let config_value: Json =
        serde_json::from_str(config).map_err(|err| format!("bad config: {err}"))?;
    let idle = config_value
        .get("idle_seconds")
        .and_then(Json::as_u64)
        .map(Duration::from_secs)
        .unwrap_or(Duration::from_secs(300));
    // Core sends only the knobs it owns; fill every other required field
    // from bobine's defaults before deserializing. `idle_seconds` is ours,
    // not bobine's.
    let mut core_value = config_value.clone();
    if let Some(object) = core_value.as_object_mut() {
        object.remove("idle_seconds");
    }
    let mut merged = serde_json::to_value(ConverterConfig::default())
        .map_err(|err| format!("bad config defaults: {err}"))?;
    if let (Some(dst), Some(src)) = (merged.as_object_mut(), core_value.as_object()) {
        for (key, value) in src {
            dst.insert(key.clone(), value.clone());
        }
    }
    let parsed: ConverterConfig =
        serde_json::from_value(merged).map_err(|err| format!("bad config: {err}"))?;
    let cache = core_value
        .get("cache_dir")
        .and_then(Json::as_str)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_cache_dir);
    Ok((parsed, cache, idle, config_value.to_string()))
}

/// # Safety
///
/// `input`, `workdir`, and `config_json` must point at NUL-terminated C
/// strings valid for the duration of the call. The returned pointer must be
/// released with [`okf_pdf_free`].
#[no_mangle]
pub unsafe extern "C" fn okf_pdf_convert(
    input: *const c_char,
    workdir: *const c_char,
    config_json: *const c_char,
) -> *mut c_char {
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<CString, String> {
        let input = str_arg(input)?;
        let workdir = str_arg(workdir)?;
        let config = str_arg(config_json)?;
        let (config, cache, idle, key) = parse_config_json(&config)?;
        let input = PathBuf::from(input);
        let workdir = PathBuf::from(workdir);
        std::fs::create_dir_all(&workdir).map_err(|err| err.to_string())?;
        let hooks = ProgressHooks::default();
        let mut warm = take_warm(&key, &cache, idle);
        if warm.is_none() {
            warm = Some(Warm {
                key,
                cache: cache.clone(),
                last_used: Instant::now(),
                converter: HybridConverter::new(config, &cache),
            });
        }
        let (outcome, report) = {
            let current = warm.as_mut().expect("warm converter initialized");
            let outcome = current
                .converter
                .ingest_document(&input, &workdir, None, &hooks);
            let report = current.converter.last_report().clone();
            (outcome, report)
        };
        if let Some(current) = warm.as_mut() {
            current.last_used = Instant::now();
        }
        restore_warm(warm);
        let doc = match outcome {
            Ok(doc) => doc,
            Err(err) => return Ok(conversion_error_json(&input, err.to_string())),
        };
        Ok(result_json(
            &doc.md_path,
            &doc.image_dir,
            doc.page_count,
            &report,
        ))
    }));
    match outcome {
        Ok(Ok(value)) => value.into_raw(),
        Ok(Err(message)) => {
            LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(message.clone()));
            error_json(message).into_raw()
        }
        Err(_) => error_json("PDF converter panicked").into_raw(),
    }
}

/// # Safety
///
/// `ptr` must be null or a pointer previously returned by
/// [`okf_pdf_convert`] that has not been freed yet.
#[no_mangle]
pub unsafe extern "C" fn okf_pdf_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(CString::from_raw(ptr));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bobine::report::{IssueKind, PageIssue, RunStatus};

    #[test]
    fn parse_config_forwards_picture_options_to_bobine() {
        let raw = json!({
            "routing_mode": "always",
            "extract_images": false,
            "render_dpi": 150,
            "min_figure_area_pts": 250.5,
            "append_unreferenced_images": false,
            "device": "cpu",
            "precision": "int8",
            "idle_seconds": 45,
        })
        .to_string();
        let (cfg, _cache, idle, _key) = parse_config_json(&raw).expect("valid config");
        assert_eq!(idle, Duration::from_secs(45));
        assert!(!cfg.render.extract_images);
        assert_eq!(cfg.render.render_dpi, 150);
        assert_eq!(cfg.render.min_figure_area_pts, 250.5);
        assert!(!cfg.render.append_unreferenced_images);
    }

    #[test]
    fn result_json_includes_conversion_report() {
        let mut report = ConversionReport::default();
        report.status = RunStatus::PartialSuccess;
        report.pages_total = 2;
        report.pages_done = 2;
        report.pages_fast = 1;
        report.pages_full_structure = 1;
        report.issues.push(PageIssue::new(
            0,
            IssueKind::ModelFallback,
            "pp_doclayout_plus_l.onnx missing",
        ));
        report.issues.push(PageIssue::new(
            1,
            IssueKind::MissingFigure,
            "figure caption without emitted image",
        ));

        let cstr = result_json(
            Path::new("out/doc.md"),
            Path::new("out/_assets"),
            2,
            &report,
        );
        let parsed: Json = serde_json::from_str(cstr.to_str().unwrap()).expect("json");
        assert_eq!(parsed["md_path"], "out/doc.md");
        assert_eq!(parsed["image_dir"], "out/_assets");
        assert_eq!(parsed["page_count"], 2);
        assert_eq!(parsed["report"]["status"], "partial_success");
        assert_eq!(parsed["report"]["pages_total"], 2);
        assert_eq!(parsed["report"]["pages_done"], 2);
        assert_eq!(parsed["report"]["pages_fast"], 1);
        assert_eq!(parsed["report"]["pages_surgical"], 0);
        assert_eq!(parsed["report"]["pages_full_structure"], 1);
        let issues = parsed["report"]["issues"].as_array().expect("issues array");
        assert_eq!(issues.len(), 2);
        assert_eq!(issues[0]["kind"], "model_fallback");
        assert_eq!(issues[0]["page"], 0);
        assert_eq!(issues[1]["kind"], "missing_figure");
        assert_eq!(issues[1]["page"], 1);
    }

    fn minimal_pdf(text: &str) -> Vec<u8> {
        let body = format!("BT /F1 12 Tf 100 700 Td ({text}) Tj ET");
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_string(),
            format!("<< /Length {} >>\nstream\n{body}\nendstream", body.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        ];
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (idx, obj) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", idx + 1).as_bytes());
        }
        let xref = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for off in offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    #[test]
    fn okf_pdf_convert_forwards_bobine_last_report() {
        let dir = std::env::temp_dir().join(format!(
            "okf_pdf_addon_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let out_dir = dir.join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let pdf_path = dir.join("sample.pdf");
        std::fs::write(&pdf_path, minimal_pdf("Hello OKFgraph")).unwrap();

        let input = CString::new(pdf_path.to_string_lossy().as_bytes()).unwrap();
        let workdir = CString::new(out_dir.to_string_lossy().as_bytes()).unwrap();
        let config = CString::new(
            json!({
                "routing_mode": "never",
                "extract_images": true,
                "render_dpi": 150,
                "min_figure_area_pts": 50.0,
                "append_unreferenced_images": false,
                "idle_seconds": 0,
            })
            .to_string(),
        )
        .unwrap();

        let raw = unsafe { okf_pdf_convert(input.as_ptr(), workdir.as_ptr(), config.as_ptr()) };
        assert!(!raw.is_null());
        let text = unsafe {
            let s = CStr::from_ptr(raw).to_string_lossy().into_owned();
            okf_pdf_free(raw);
            s
        };
        let _ = std::fs::remove_dir_all(&dir);

        let parsed: Json = serde_json::from_str(&text).expect("valid JSON");
        assert!(parsed.get("error").is_none(), "{parsed}");
        assert_eq!(parsed["page_count"], 1);
        assert_eq!(parsed["report"]["status"], "success");
        assert_eq!(parsed["report"]["pages_total"], 1);
        assert_eq!(parsed["report"]["pages_done"], 1);
        assert_eq!(parsed["report"]["pages_fast"], 1);
        assert_eq!(parsed["report"]["pages_surgical"], 0);
        assert_eq!(parsed["report"]["pages_full_structure"], 0);
        assert_eq!(parsed["report"]["issues"], json!([]));
    }
}
