//! Canonical path and entity-id helpers shared by the provenance and
//! annotation write boundaries.
//!
//! The contract is deliberately lexical: no filesystem access, no case
//! folding, no Unicode normalization. Windows and POSIX callers that name
//! the same project file produce the same key.

use crate::error::{OkfError, Result};

fn invalid(message: impl Into<String>, field: &str, value: &str) -> OkfError {
    OkfError::new("BAD_VALUE", message.into())
        .field(field, serde_json::Value::String(value.to_string()))
        .remedy("use a repo-relative path with forward slashes and no '..' segments")
}

/// Normalize a repo-relative file path.
///
/// * `\` becomes `/`, leading `./` is stripped and duplicate `/` collapse.
/// * Absolute paths, Windows drive prefixes, `..` segments, empty paths and
///   newlines/NUL bytes are refused.
/// * Case and Unicode are preserved exactly.
pub fn normalize_file_path(raw: &str) -> Result<String> {
    if raw.is_empty() || raw.trim().is_empty() {
        return Err(invalid("file path must not be empty", "path", raw));
    }
    if raw.contains('\n') || raw.contains('\r') || raw.contains('\0') {
        return Err(invalid(
            "file path must not contain newlines or NUL bytes",
            "path",
            raw,
        ));
    }
    let replaced = raw.replace('\\', "/");
    if replaced.starts_with('/') {
        return Err(invalid(
            format!("file path must be relative, got absolute path '{raw}'"),
            "path",
            raw,
        ));
    }
    // Strip leading `./` segments before looking for a drive prefix so
    // `./C:/x` is refused the same way as `C:/x`.
    let mut rest = replaced.as_str();
    loop {
        if let Some(stripped) = rest.strip_prefix("./") {
            rest = stripped;
        } else if rest == "." {
            rest = "";
        } else {
            break;
        }
    }
    let bytes = rest.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(invalid(
            format!("file path must not carry a drive prefix: '{raw}'"),
            "path",
            raw,
        ));
    }
    let trailing_slash = rest.ends_with('/');
    let mut segments: Vec<&str> = Vec::new();
    for segment in rest.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return Err(invalid(
                format!("file path must not escape its root with '..': '{raw}'"),
                "path",
                raw,
            ));
        }
        segments.push(segment);
    }
    if segments.is_empty() {
        return Err(invalid(
            "file path is empty after normalization",
            "path",
            raw,
        ));
    }
    let mut out = segments.join("/");
    if trailing_slash {
        out.push('/');
    }
    Ok(out)
}

/// Normalize a canonical entity id: `<relative-path>::<Qualified.name>` or a
/// file-only `<relative-path>` anchor.
///
/// Only the path half is normalized; the symbol half is preserved verbatim
/// except that newlines and an empty symbol are refused. The function is
/// idempotent.
pub fn normalize_canonical_id(raw: &str) -> Result<String> {
    if raw.is_empty() || raw.trim().is_empty() {
        return Err(invalid(
            "canonical id must not be empty",
            "canonical_id",
            raw,
        ));
    }
    if raw.contains('\n') || raw.contains('\r') || raw.contains('\0') {
        return Err(invalid(
            "canonical id must not contain newlines or NUL bytes",
            "canonical_id",
            raw,
        ));
    }
    match raw.split_once("::") {
        Some((path, symbol)) => {
            if symbol.is_empty() {
                return Err(invalid(
                    "canonical id has an empty symbol name",
                    "canonical_id",
                    raw,
                ));
            }
            let path = normalize_file_path(path)?;
            Ok(format!("{path}::{symbol}"))
        }
        None => normalize_file_path(raw),
    }
}

/// Normalize an annotation `about` target when it is a canonical entity id;
/// legacy arbitrary targets (commit ids, branch-scoped strings, ...) are
/// preserved verbatim so existing annotation ids stay stable.
#[cfg(any(feature = "store", test))]
pub(crate) fn normalize_about_lenient(raw: &str) -> Result<String> {
    if raw.trim().is_empty() || raw.contains('\n') || raw.contains('\r') {
        return Err(invalid(
            format!("cannot annotate {raw:?}: about must be non-empty and have no newline"),
            "about",
            raw,
        ));
    }
    if raw.starts_with("annotation:") || raw.starts_with("comment:") {
        return Err(invalid(
            format!("cannot annotate {raw:?}: annotations cannot target annotations or comments"),
            "about",
            raw,
        ));
    }
    if raw.starts_with("commit:")
        || raw.starts_with("branch:")
        || raw.starts_with("http:")
        || raw.starts_with("https:")
        || raw.contains("://")
    {
        return Ok(raw.to_string());
    }
    Ok(normalize_canonical_id(raw).unwrap_or_else(|_| raw.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_and_posix_paths_converge() {
        assert_eq!(normalize_file_path("src\\lib.rs").unwrap(), "src/lib.rs");
        assert_eq!(normalize_file_path("src/lib.rs").unwrap(), "src/lib.rs");
        assert_eq!(normalize_file_path("./src//lib.rs").unwrap(), "src/lib.rs");
        assert_eq!(normalize_file_path("././src\\a.py").unwrap(), "src/a.py");
        assert_eq!(normalize_file_path("a//b///c").unwrap(), "a/b/c");
        assert_eq!(normalize_file_path("Café/Ω.py").unwrap(), "Café/Ω.py");
        assert_eq!(normalize_file_path("a/b/").unwrap(), "a/b/");
    }

    #[test]
    fn bad_paths_are_refused() {
        for raw in [
            "",
            "   ",
            "/abs/path",
            "\\\\server\\share",
            "C:\\repo\\a.py",
            "c:/repo/a.py",
            "./C:/repo/a.py",
            "../escape.py",
            "a/../../b",
            "a/../b",
            "a\nb",
            "a\rb",
            "a\0b",
            ".",
            "./",
        ] {
            assert!(
                normalize_file_path(raw).is_err(),
                "{raw:?} should be refused"
            );
        }
    }

    #[test]
    fn canonical_ids_are_idempotent() {
        let cases = [
            ("src\\lib.rs::Foo::bar", "src/lib.rs::Foo::bar"),
            ("./src/lib.rs", "src/lib.rs"),
            ("src//lib.rs::Foo", "src/lib.rs::Foo"),
            ("pkg/Ω.py::Café.método", "pkg/Ω.py::Café.método"),
            ("a.py::C", "a.py::C"),
        ];
        for (raw, want) in cases {
            let once = normalize_canonical_id(raw).unwrap();
            assert_eq!(once, want);
            let twice = normalize_canonical_id(&once).unwrap();
            assert_eq!(twice, once, "not idempotent: {raw:?}");
        }
        for raw in [
            "",
            "::Foo",
            "a.py::",
            "C:\\x.py::f",
            "/x.py",
            "a/../b",
            "a\nb",
        ] {
            assert!(
                normalize_canonical_id(raw).is_err(),
                "{raw:?} should be refused"
            );
        }
    }

    #[test]
    fn annotation_about_keeps_legacy_shapes() {
        assert_eq!(
            normalize_about_lenient("src\\lib.rs::Foo").unwrap(),
            "src/lib.rs::Foo"
        );
        assert_eq!(
            normalize_about_lenient("commit:abc123").unwrap(),
            "commit:abc123"
        );
        assert_eq!(
            normalize_about_lenient("branch:main:content:a.py").unwrap(),
            "branch:main:content:a.py"
        );
        assert!(normalize_about_lenient("").is_err());
        assert!(normalize_about_lenient("a\nb").is_err());
        assert_eq!(
            normalize_about_lenient("https://example.com/a//b").unwrap(),
            "https://example.com/a//b"
        );
        assert!(normalize_about_lenient("annotation:a:1").is_err());
    }
}
