//! Frontmatter, PyYAML-compatible scalars, mordant chunking, and lint.
//!
//! The chunk rules here are the on-disk contract: mordant block offsets,
//! exact-tiling token/word caps, and `+` continuation types.

use mordant::chunker::MarkdownChunker;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub const CONTINUATION_SUFFIX: &str = "+";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    pub parent_doc_id: String,
    pub chunk_text: String,
    pub block_type: String,
    pub start_offset: i64,
    pub end_offset: i64,
    pub chunk_index: i64,
    #[serde(skip)]
    pub heading_context: String,
}

pub fn base_block_type(block_type: &str) -> &str {
    block_type
        .strip_suffix(CONTINUATION_SUFFIX)
        .unwrap_or(block_type)
}

/// Python's `len(text.split())` fallback counter.
pub fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

/// Split a markdown body into dense, byte-offset-tiled chunks.
///
/// `counter` is the token counter in production and the word-count fallback
/// in cold paths/tests. It must match the oracle's counter for exact offsets.
///
/// mordant 0.11.0's chunker panics on some bodies (`byte range starts at 2 but
/// ends at 0`: a node whose end precedes its start, opticsWolf/mordant#1),
/// which used to abort the import of the document carrying them. mordant 0.12
/// fixed that bug; the call stays caught so a future chunker panic degrades to
/// one paragraph over the same offsets instead of aborting the import.
pub fn split_into_chunks(
    body: &str,
    document_id: &str,
    chunk_size: usize,
    counter: impl Fn(&str) -> usize,
) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut current_heading = String::new();
    match mordant_blocks(body, document_id) {
        Some(blocks) => {
            for mordant in blocks {
                let block_type = mordant.block_type.as_str().to_string();
                let is_heading = block_type == "Heading";
                if is_heading {
                    current_heading = mordant.text.clone();
                }
                let base = Chunk {
                    parent_doc_id: document_id.to_string(),
                    chunk_text: mordant.text,
                    block_type,
                    start_offset: mordant.start_offset as i64,
                    end_offset: mordant.end_offset as i64,
                    chunk_index: -1,
                    heading_context: if is_heading {
                        String::new()
                    } else {
                        current_heading.clone()
                    },
                };
                chunks.extend(cap_chunk_budget(&base, chunk_size, &counter));
            }
        }
        // mordant panicked: store the body as one paragraph. A body with no
        // non-space byte has nothing to store, as the chunker itself would say.
        None => {
            if let Some(base) = paragraph_chunk(body, document_id) {
                chunks.extend(cap_chunk_budget(&base, chunk_size, &counter));
            }
        }
    }
    for (index, chunk) in chunks.iter_mut().enumerate() {
        chunk.chunk_index = index as i64;
    }
    chunks
}

/// mordant's blocks for `body`, or `None` when its chunker panicked.
///
/// The chunker is built inside the closure too: `MarkdownChunker::new` runs the
/// parser, which shares the node ranges the chunker walks. The panic hook still
/// prints the panic to stderr — `set_hook` is process-global and would race
/// every other thread in a server — so the warning below is what names the
/// document. The fallback remains after mordant 0.12 fixed opticsWolf/mordant#1
/// as a guard for any other chunker panic.
fn mordant_blocks(body: &str, document_id: &str) -> Option<Vec<mordant::chunker::Chunk>> {
    catch_unwind(AssertUnwindSafe(|| {
        MarkdownChunker::new(body.to_string()).get_all_chunks()
    }))
    .map_err(|panic| {
        tracing::warn!(
            "mordant panicked chunking document '{document_id}' ({}), storing the body as one \
             paragraph chunk",
            panic_message(panic.as_ref())
        );
    })
    .ok()
}

/// The block a body mordant cannot chunk is stored as: a paragraph from byte 0
/// to the body's last non-space byte, which is the range `get_all_chunks` itself
/// reports for a block it reads whole.
fn paragraph_chunk(body: &str, document_id: &str) -> Option<Chunk> {
    let trimmed = body.trim_end();
    if trimmed.is_empty() {
        return None;
    }
    Some(Chunk {
        parent_doc_id: document_id.to_string(),
        chunk_text: trimmed.to_string(),
        block_type: "Paragraph".into(),
        start_offset: 0,
        end_offset: trimmed.len() as i64,
        chunk_index: -1,
        heading_context: String::new(),
    })
}

/// The message a caught panic carries, when it is one a log line can read.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message")
}

/// Subdivide an oversized block. Pieces tile the parent exactly: text, byte
/// offsets and block type continuations all match the Python implementation.
fn cap_chunk_budget(
    chunk: &Chunk,
    max_units: usize,
    counter: &impl Fn(&str) -> usize,
) -> Vec<Chunk> {
    let text = &chunk.chunk_text;
    let limit = max_units.max(1);
    if counter(text) <= limit {
        return vec![chunk.clone()];
    }
    let spans = whitespace_spans(text);
    if spans.is_empty() {
        return vec![chunk.clone()];
    }

    let n = spans.len();
    let mut starts = vec![0usize];
    let mut start = 0usize;
    while start < n {
        let single = &text[spans[start].0..spans[start].1];
        let end = if counter(single) > limit {
            start + 1
        } else {
            let base = if start == 0 { 0 } else { spans[start].0 };
            let mut lo = start + 1;
            let mut hi = n;
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                let cand_end = if mid < n { spans[mid].0 } else { text.len() };
                if counter(&text[base..cand_end]) <= limit {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        };
        starts.push(end);
        start = end;
    }

    let mut bounds = vec![0usize];
    bounds.extend(starts[1..starts.len() - 1].iter().map(|&i| spans[i].0));
    bounds.push(text.len());

    let base_start = chunk.start_offset;
    let mut pieces = Vec::with_capacity(bounds.len() - 1);
    for i in 0..bounds.len() - 1 {
        let piece_text = text[bounds[i]..bounds[i + 1]].to_string();
        let start_byte = text[..bounds[i]].len();
        let end_byte = text[..bounds[i + 1]].len();
        pieces.push(Chunk {
            parent_doc_id: chunk.parent_doc_id.clone(),
            chunk_text: piece_text,
            block_type: if i == 0 {
                chunk.block_type.clone()
            } else {
                format!("{}{}", chunk.block_type, CONTINUATION_SUFFIX)
            },
            start_offset: base_start + start_byte as i64,
            end_offset: base_start + end_byte as i64,
            chunk_index: -1,
            heading_context: chunk.heading_context.clone(),
        });
    }
    pieces
}

/// Byte ranges of `\S+` runs (UTF-8 safe).
fn whitespace_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = None;
    for (index, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(begin) = start.take() {
                spans.push((begin, index));
            }
        } else if start.is_none() {
            start = Some(index);
        }
    }
    if let Some(begin) = start {
        spans.push((begin, text.len()));
    }
    spans
}

/// Rebuild the source markdown from stored chunks. Continuation pieces join
/// with an empty separator; other blocks use mordant's delimiter rules.
pub fn reconstruct_document(chunks: &[Chunk]) -> Option<String> {
    let (first, _) = chunks.split_first()?;
    let mut out = first.chunk_text.clone();
    for i in 1..chunks.len() {
        let prev = base_block_type(&chunks[i - 1].block_type);
        let curr_base = base_block_type(&chunks[i].block_type);
        let sep = if chunks[i].block_type.ends_with(CONTINUATION_SUFFIX) && prev == curr_base {
            String::new()
        } else {
            MarkdownChunker::get_delimiter(prev, curr_base)
        };
        out.push_str(&sep);
        out.push_str(&chunks[i].chunk_text);
    }
    Some(out)
}

/// Parsed python-frontmatter style document.
#[derive(Clone, Debug, PartialEq)]
pub struct Frontmatter {
    pub metadata: Json,
    pub content: String,
    /// PyYAML/Pydantic rejection reason. A non-null value means the file must
    /// be skipped by import, the way Python 0.15 skips a failed parse.
    pub error: Option<String>,
}

/// Parse `---` delimited frontmatter. Closing delimiter may be `---` or `...`.
pub fn parse_frontmatter(text: &str) -> Frontmatter {
    // Python reads bundle files with universal-newline translation: CRLF and
    // lone CR both become LF. Normalize both spellings before splitting.
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let text = normalized.as_str();
    let mut lines = text.split_inclusive('\n');
    let Some(first) = lines.next() else {
        return Frontmatter {
            metadata: Json::Object(Map::new()),
            content: String::new(),
            error: None,
        };
    };
    if first.trim_end() != "---" {
        return Frontmatter {
            metadata: Json::Object(Map::new()),
            // python-frontmatter strips surrounding newlines even when the
            // document has no `---` block (PDF/converter output often ends
            // with one).
            content: text.trim_matches('\n').to_string(),
            error: None,
        };
    }
    let mut yaml = String::new();
    let mut rest = String::new();
    let mut in_front = true;
    for line in lines {
        if in_front && matches!(line.trim_end(), "---" | "...") {
            in_front = false;
            continue;
        }
        if in_front {
            yaml.push_str(line);
        } else {
            rest.push_str(line);
        }
    }
    let content = rest.trim_matches('\n').to_string();
    let (metadata, error) = match validate_yaml(&yaml) {
        Ok(()) => (parse_yaml(&yaml), None),
        Err(message) => (Json::Object(Map::new()), Some(message)),
    };
    Frontmatter {
        metadata,
        content,
        error,
    }
}

/// Fail closed on YAML forms our scoped parser cannot reproduce faithfully.
/// Python 0.15 lets `frontmatter.load` raise and skips that file; guessing a
/// value here would silently change identities/content signatures. This is a
/// structural pre-pass; `parse_yaml` still owns value resolution.
fn validate_yaml(text: &str) -> std::result::Result<(), String> {
    let mut block_indent: Option<usize> = None;
    for (number, raw) in text.lines().enumerate() {
        let line_number = number + 1;
        let indent_len = raw.len() - raw.trim_start_matches(' ').len();
        if let Some(stop) = block_indent {
            if raw.trim().is_empty() || indent_len > stop {
                continue;
            }
            block_indent = None;
        }
        if raw[..indent_len].contains('\t') {
            return Err(format!(
                "yaml at line {line_number}: tabs cannot be used for indentation"
            ));
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut quote: Option<char> = None;
        let mut brackets: Vec<char> = Vec::new();
        let mut seen_colon = false;
        let chars: Vec<char> = raw.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let ch = chars[i];
            if let Some(q) = quote {
                if q == '"' && ch == '\\' {
                    let Some(next) = chars.get(i + 1).copied() else {
                        return Err(format!(
                            "yaml at line {line_number}: unterminated escape sequence"
                        ));
                    };
                    if !matches!(
                        next,
                        '0' | 'a'
                            | 'b'
                            | 't'
                            | 'n'
                            | 'v'
                            | 'f'
                            | 'r'
                            | 'e'
                            | ' '
                            | '"'
                            | '/'
                            | '\\'
                            | 'N'
                            | '_'
                            | 'L'
                            | 'P'
                            | 'x'
                            | 'u'
                            | 'U'
                    ) {
                        return Err(format!(
                            "yaml at line {line_number}: unknown escape \\{next}"
                        ));
                    }
                    i += 2;
                    continue;
                }
                if ch == q {
                    quote = None;
                }
                i += 1;
                continue;
            }
            match ch {
                '\'' | '"' => quote = Some(ch),
                '[' | '{' => brackets.push(ch),
                ']' | '}' => {
                    let expected = if ch == ']' { '[' } else { '{' };
                    if brackets.pop() != Some(expected) {
                        return Err(format!("yaml at line {line_number}: unmatched '{ch}'"));
                    }
                }
                ':' if brackets.is_empty() => seen_colon = true,
                '&' | '*'
                    if (i == 0 || chars[i - 1].is_whitespace())
                        && chars.get(i + 1).is_some_and(|ch| ch.is_alphanumeric()) =>
                {
                    return Err(format!(
                        "yaml at line {line_number}: anchors and aliases are not supported"
                    ));
                }
                _ => {}
            }
            i += 1;
        }
        if quote.is_some() {
            return Err(format!("yaml at line {line_number}: unterminated quote"));
        }
        if !brackets.is_empty() {
            return Err(format!(
                "yaml at line {line_number}: unterminated flow collection"
            ));
        }
        let is_sequence = trimmed == "-" || trimmed.starts_with("- ");
        if !is_sequence && !seen_colon {
            return Err(format!(
                "yaml at line {line_number}: expected 'key: value' mapping entry"
            ));
        }
        if !is_sequence {
            let after_colon = raw
                .split_once(':')
                .map(|(_, value)| value.trim())
                .unwrap_or_default();
            if after_colon.starts_with('|') || after_colon.starts_with('>') {
                block_indent = Some(indent_len);
            }
        }
    }
    Ok(())
}

/// A deliberately scoped PyYAML 1.1 resolver for the scalar forms OKF
/// frontmatter uses. Quoted scalars stay strings; duplicate mapping keys keep
/// the last value, like `yaml.safe_load`.
pub fn parse_yaml(text: &str) -> Json {
    let lines: Vec<&str> = text.lines().collect();
    let mut index = 0;
    skip_ignorable(&lines, &mut index);
    if index >= lines.len() {
        return Json::Object(Map::new());
    }
    let indent = line_indent(lines[index]);
    if is_sequence_line(lines[index]) {
        parse_sequence(&lines, &mut index, indent)
    } else {
        parse_mapping(&lines, &mut index, indent)
    }
}

fn line_indent(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

fn is_ignorable(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.is_empty() || trimmed.starts_with('#')
}

fn skip_ignorable(lines: &[&str], index: &mut usize) {
    while *index < lines.len() && is_ignorable(lines[*index]) {
        *index += 1;
    }
}

fn is_sequence_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed == "-" || trimmed.starts_with("- ")
}

fn strip_inline_comment(text: &str) -> &str {
    let mut quote = None;
    let mut previous_whitespace = true;
    for (index, ch) in text.char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            previous_whitespace = ch.is_whitespace();
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '#' if previous_whitespace => return text[..index].trim_end(),
            _ => {}
        }
        previous_whitespace = ch.is_whitespace();
    }
    text.trim_end()
}

fn parse_mapping(lines: &[&str], index: &mut usize, indent: usize) -> Json {
    let mut map = Map::new();
    loop {
        skip_ignorable(lines, index);
        if *index >= lines.len() {
            break;
        }
        let line = lines[*index];
        let leading = line_indent(line);
        if leading < indent || (leading == indent && is_sequence_line(line)) {
            break;
        }
        if leading > indent {
            // A malformed extra indent: skip rather than mis-nest.
            *index += 1;
            continue;
        }
        let trimmed = strip_inline_comment(line.trim());
        let Some((raw_key, raw_value)) = split_once_outside_quotes(trimmed, ':') else {
            *index += 1;
            continue;
        };
        let key = unquote(raw_key.trim());
        let raw_value = raw_value.trim();
        *index += 1;
        let value = parse_value_after_key(lines, index, indent, raw_value);
        map.insert(key, value);
    }
    Json::Object(map)
}

fn parse_value_after_key(
    lines: &[&str],
    index: &mut usize,
    parent_indent: usize,
    raw_value: &str,
) -> Json {
    if raw_value.starts_with('|') || raw_value.starts_with('>') {
        return parse_block_scalar(lines, index, parent_indent, raw_value);
    }
    if !raw_value.is_empty() {
        return resolve_scalar(raw_value);
    }
    let mut look = *index;
    skip_ignorable(lines, &mut look);
    if look >= lines.len() {
        return Json::Null;
    }
    let child_indent = line_indent(lines[look]);
    if child_indent == parent_indent && is_sequence_line(lines[look]) {
        // PyYAML accepts an "indentless" sequence directly under its key.
        return parse_sequence(lines, index, child_indent);
    }
    if child_indent <= parent_indent {
        return Json::Null;
    }
    if is_sequence_line(lines[look]) {
        parse_sequence(lines, index, child_indent)
    } else {
        parse_mapping(lines, index, child_indent)
    }
}

fn parse_sequence(lines: &[&str], index: &mut usize, indent: usize) -> Json {
    let mut items = Vec::new();
    loop {
        skip_ignorable(lines, index);
        if *index >= lines.len() {
            break;
        }
        let line = lines[*index];
        if line_indent(line) != indent || !is_sequence_line(line) {
            break;
        }
        let trimmed = strip_inline_comment(line.trim_start());
        let content = trimmed[1..].trim_start();
        *index += 1;
        if content.is_empty() {
            let mut look = *index;
            skip_ignorable(lines, &mut look);
            if look < lines.len() && line_indent(lines[look]) > indent {
                let child_indent = line_indent(lines[look]);
                let value = if is_sequence_line(lines[look]) {
                    parse_sequence(lines, index, child_indent)
                } else {
                    parse_mapping(lines, index, child_indent)
                };
                items.push(value);
            } else {
                items.push(Json::Null);
            }
            continue;
        }
        if content.starts_with('|') || content.starts_with('>') {
            items.push(parse_block_scalar(lines, index, indent, content));
            continue;
        }
        if let Some((raw_key, raw_value)) = split_once_outside_quotes(content, ':') {
            let mut map = Map::new();
            let key = unquote(raw_key.trim());
            let value = parse_value_after_key(lines, index, indent, raw_value.trim());
            map.insert(key, value);
            // Additional mapping keys belonging to this sequence item.
            let mut look = *index;
            skip_ignorable(lines, &mut look);
            if look < lines.len() && line_indent(lines[look]) > indent {
                let child_indent = line_indent(lines[look]);
                if !is_sequence_line(lines[look]) {
                    if let Json::Object(extra) = parse_mapping(lines, index, child_indent) {
                        for (key, value) in extra {
                            map.insert(key, value);
                        }
                    }
                }
            }
            items.push(Json::Object(map));
        } else {
            items.push(resolve_scalar(content));
        }
    }
    Json::Array(items)
}

fn parse_block_scalar(
    lines: &[&str],
    index: &mut usize,
    parent_indent: usize,
    indicator: &str,
) -> Json {
    let folded = indicator.starts_with('>');
    let chomp = if indicator.contains('-') {
        '-'
    } else if indicator.contains('+') {
        '+'
    } else {
        ' '
    };
    let mut look = *index;
    skip_ignorable(lines, &mut look);
    let content_indent = if look < lines.len() && line_indent(lines[look]) > parent_indent {
        line_indent(lines[look])
    } else {
        parent_indent + 1
    };
    let mut content: Vec<String> = Vec::new();
    while *index < lines.len() {
        let line = lines[*index];
        if line.trim().is_empty() {
            content.push(String::new());
            *index += 1;
            continue;
        }
        let indent = line_indent(line);
        if indent < content_indent {
            break;
        }
        content.push(line[content_indent..].to_string());
        *index += 1;
    }
    if chomp != '+' {
        while content.last().is_some_and(|line| line.is_empty()) {
            content.pop();
        }
    }
    let body = if folded {
        let mut out = String::new();
        for (i, line) in content.iter().enumerate() {
            if i > 0 {
                if line.is_empty() || content[i - 1].is_empty() {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            out.push_str(line);
        }
        out
    } else {
        content.join("\n")
    };
    let mut value = body;
    match chomp {
        '-' => {}
        '+' => value.push('\n'),
        _ => {
            if !value.is_empty() {
                value.push('\n');
            }
        }
    }
    Json::String(value)
}

fn split_once_outside_quotes(text: &str, delimiter: char) -> Option<(&str, &str)> {
    let mut quote = None;
    let mut depth = 0usize;
    for (index, ch) in text.char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '[' | '{' => depth += 1,
            ']' | '}' => depth = depth.saturating_sub(1),
            c if c == delimiter && depth == 0 => return Some((&text[..index], &text[index + 1..])),
            _ => {}
        }
    }
    None
}

fn unquote(raw: &str) -> String {
    let raw = raw.trim();
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return raw[1..raw.len() - 1].replace("''", "'");
    }
    if raw.len() >= 2 && raw.starts_with('\"') && raw.ends_with('\"') {
        return unescape_double(&raw[1..raw.len() - 1]);
    }
    raw.to_string()
}

fn unescape_double(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '\\' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        let Some(next) = chars.get(i + 1).copied() else {
            out.push('\\');
            break;
        };
        match next {
            '0' => out.push('\0'),
            'a' => out.push('\u{7}'),
            'b' => out.push('\u{8}'),
            't' => out.push('\t'),
            'n' => out.push('\n'),
            'v' => out.push('\u{b}'),
            'f' => out.push('\u{c}'),
            'r' => out.push('\r'),
            'e' => out.push('\u{1b}'),
            ' ' | '"' | '/' | '\\' => out.push(next),
            'N' => out.push('\u{85}'),
            '_' => out.push('\u{a0}'),
            'L' => out.push('\u{2028}'),
            'P' => out.push('\u{2029}'),
            'x' | 'u' | 'U' => {
                let width = match next {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let digits: String = chars.iter().skip(i + 2).take(width).collect();
                if let Ok(code) = u32::from_str_radix(&digits, 16) {
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                        i += width;
                    } else {
                        out.push(next);
                    }
                } else {
                    out.push(next);
                }
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
        i += 2;
    }
    out
}

fn resolve_scalar(raw: &str) -> Json {
    let text = raw.trim();
    if text.is_empty() {
        return Json::Null;
    }
    if (text.starts_with('\'') && text.ends_with('\''))
        || (text.starts_with('\"') && text.ends_with('\"'))
    {
        return Json::String(unquote(text));
    }
    if text.starts_with('[') && text.ends_with(']') {
        let inner = &text[1..text.len() - 1];
        return Json::Array(split_flow(inner).into_iter().map(resolve_scalar).collect());
    }
    if text.starts_with('{') && text.ends_with('}') {
        let inner = &text[1..text.len() - 1];
        let mut map = Map::new();
        for entry in split_flow(inner) {
            if let Some((key, value)) = split_once_outside_quotes(entry, ':') {
                map.insert(unquote(key), resolve_scalar(value));
            }
        }
        return Json::Object(map);
    }
    let lower = text.to_ascii_lowercase();
    if matches!(lower.as_str(), "yes" | "y" | "true" | "on") {
        return Json::Bool(true);
    }
    if matches!(lower.as_str(), "no" | "n" | "false" | "off") {
        return Json::Bool(false);
    }
    if matches!(lower.as_str(), "null" | "~") {
        return Json::Null;
    }
    if let Some(days) = tagged_date(text) {
        return days;
    }
    if let Some(number) = parse_int(text) {
        return number;
    }
    if let Some(number) = parse_float(text) {
        return number;
    }
    Json::String(text.to_string())
}

fn split_flow(inner: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut quote = None;
    let mut depth = 0usize;
    for (index, ch) in inner.char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '\"' => quote = Some(ch),
            '[' | '{' => depth += 1,
            ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(inner[start..index].trim());
                start = index + 1;
            }
            _ => {}
        }
    }
    if !inner[start..].trim().is_empty() {
        parts.push(inner[start..].trim());
    }
    parts
}

fn tagged_date(text: &str) -> Option<Json> {
    let clean = text
        .strip_suffix('Z')
        .map(|s| format!("{s}+00:00"))
        .unwrap_or_else(|| text.to_string());
    let date_only = clean.len() == 10 && clean.as_bytes()[4] == b'-' && clean.as_bytes()[7] == b'-';
    if date_only && clean.chars().all(|c| c.is_ascii_digit() || c == '-') {
        return Some(serde_json::json!({"__type__": "date", "value": clean}));
    }
    if clean.len() >= 19
        && clean.as_bytes().get(4) == Some(&b'-')
        && clean.as_bytes().get(7) == Some(&b'-')
        && matches!(clean.as_bytes().get(10), Some(b'T') | Some(b' '))
    {
        let iso = clean.replacen(' ', "T", 1);
        return Some(serde_json::json!({"__type__": "datetime", "value": iso}));
    }
    None
}

fn parse_int(text: &str) -> Option<Json> {
    let clean = text.replace('_', "");
    let (sign, body) = match clean.as_bytes().first() {
        Some(b'-') => (-1i64, &clean[1..]),
        Some(b'+') => (1i64, &clean[1..]),
        _ => (1i64, clean.as_str()),
    };
    let value = if let Some(hex) = body.strip_prefix("0x") {
        i64::from_str_radix(hex, 16).ok()?
    } else if let Some(binary) = body.strip_prefix("0b") {
        i64::from_str_radix(binary, 2).ok()?
    } else {
        if body.len() > 1 && body.starts_with('0') && body.chars().all(|c| c.is_ascii_digit()) {
            // PyYAML 1.1: a leading zero is octal; `09` is not a number.
            if !body.chars().all(|c| ('0'..='7').contains(&c)) {
                return None;
            }
            i64::from_str_radix(&body[1..], 8).ok()?
        } else {
            if !body.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            body.parse::<i64>().ok()?
        }
    };
    Some(Json::from(value.saturating_mul(sign)))
}

fn parse_float(text: &str) -> Option<Json> {
    let lower = text.to_ascii_lowercase().replace('_', "");
    let special = match lower.as_str() {
        ".inf" | "+.inf" => Some("inf"),
        "-.inf" => Some("-inf"),
        ".nan" => Some("nan"),
        _ => None,
    };
    if let Some(value) = special {
        return Some(serde_json::json!({"__type__": "float", "value": value}));
    }
    // PyYAML 1.1 only resolves floats with a decimal point; `1e3` is a string.
    if !lower.contains('.') {
        return None;
    }
    let value = lower.parse::<f64>().ok()?;
    serde_json::Number::from_f64(value).map(Json::Number)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_offsets_tile_the_source() {
        let body = "# Title\n\nOne two three four five.\n\n- a\n- b\n";
        let chunks = split_into_chunks(body, "doc", 1000, word_count);
        assert!(!chunks.is_empty());
        assert_eq!(chunks[0].start_offset, 0);
        assert!(chunks.last().unwrap().end_offset <= body.len() as i64);
        assert_eq!(
            reconstruct_document(&chunks).as_deref(),
            Some(body.trim_end())
        );
    }

    /// mordant 0.11.0's chunker panicked on this body (`byte range starts at 2
    /// but ends at 0`, opticsWolf/mordant#1), which used to take the whole
    /// import of a document carrying it. mordant 0.12.0 fixes the chunker, so
    /// the body now produces its real blocks with valid offsets; the size cap
    /// still splits them into exact-tiling continuations.
    #[test]
    fn former_mordant_panic_body_chunks_normally() {
        let body = "/\n:\n-:\n- ";
        let chunks = split_into_chunks(body, "doc", 1000, word_count);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].block_type, "Heading");
        assert_eq!(chunks[0].chunk_text, "/");
        assert_eq!((chunks[0].start_offset, chunks[0].end_offset), (0, 1));
        assert_eq!(chunks[1].block_type, "Table");
        assert_eq!(chunks[1].chunk_text, ":\n-:\n-");
        assert_eq!((chunks[1].start_offset, chunks[1].end_offset), (2, 8));
        assert_eq!(chunks[1].heading_context, "/");
        for (index, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.chunk_index, index as i64);
            assert_eq!(
                chunk.chunk_text,
                &body[chunk.start_offset as usize..chunk.end_offset as usize]
            );
        }

        let capped = split_into_chunks(body, "doc", 1, word_count);
        assert!(capped.len() >= chunks.len(), "the word cap still applies");
        for (index, piece) in capped.iter().enumerate() {
            assert_eq!(piece.chunk_index, index as i64);
            assert!(piece.end_offset > piece.start_offset, "{piece:?}");
            assert!(piece.end_offset <= body.len() as i64);
            assert_eq!(
                piece.chunk_text,
                &body[piece.start_offset as usize..piece.end_offset as usize]
            );
        }
    }

    #[test]
    fn yaml_block_scalars_comments_and_nested_indent() {
        assert_eq!(
            parse_yaml(
                "description: |
  line one
  line two
"
            ),
            serde_json::json!({"description": "line one
line two
"})
        );
        assert_eq!(
            parse_yaml(
                "a:
    b: 1
"
            ),
            serde_json::json!({"a": {"b": 1}})
        );
        assert_eq!(
            parse_yaml(
                "title: Foo # comment
"
            ),
            serde_json::json!({"title": "Foo"})
        );
        assert_eq!(
            parse_yaml(
                "a: 010
"
            ),
            serde_json::json!({"a": 8})
        );
        assert_eq!(
            parse_yaml(
                "a:
- x: 1
  y: 2
"
            ),
            serde_json::json!({"a": [{"x": 1, "y": 2}]})
        );
        assert_eq!(
            parse_yaml(
                "a: .inf
b: -.inf
c: .nan
"
            ),
            serde_json::json!({
                "a": {"__type__": "float", "value": "inf"},
                "b": {"__type__": "float", "value": "-inf"},
                "c": {"__type__": "float", "value": "nan"}
            })
        );
        for (indicator, expected) in [
            (
                "|", "x
",
            ),
            ("|-", "x"),
            (
                "|+", "x


",
            ),
            (
                ">", "x
",
            ),
            (">-", "x"),
            (
                ">+", "x


",
            ),
        ] {
            assert_eq!(
                parse_yaml(&format!(
                    "a: {indicator}
  x


b: 1
"
                ))["a"],
                expected,
                "block scalar {indicator}"
            );
        }
    }

    #[test]
    fn continuation_pieces_join_without_delimiter() {
        let body = "one two three four five six seven eight nine ten";
        let chunks = split_into_chunks(body, "doc", 3, word_count);
        assert!(chunks
            .iter()
            .any(|c| c.block_type.ends_with(CONTINUATION_SUFFIX)));
        assert_eq!(reconstruct_document(&chunks).as_deref(), Some(body));
    }

    fn golden() -> Json {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/golden/markdown.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("golden")).expect("json")
    }

    #[test]
    fn matches_python_chunk_golden() {
        let golden = golden();
        for (name, case) in golden["chunks"].as_object().expect("chunk cases") {
            let body = case["body"].as_str().expect("body");
            let size = case["chunk_size"].as_u64().expect("size") as usize;
            let actual = split_into_chunks(body, name, size, word_count);
            let actual = serde_json::to_value(actual).expect("serialize chunks");
            let expected: Vec<Json> = case["chunks"]
                .as_array()
                .expect("expected chunks")
                .iter()
                .map(|chunk| {
                    let mut chunk = chunk.clone();
                    if let Some(obj) = chunk.as_object_mut() {
                        obj.remove("heading_context");
                    }
                    chunk
                })
                .collect();
            assert_eq!(actual, Json::Array(expected), "chunk case {name}");
        }
    }

    #[test]
    fn matches_python_yaml_golden() {
        let golden = golden();
        for (name, case) in golden["yaml"].as_object().expect("yaml cases") {
            let input = case["input"].as_str().expect("input");
            assert_eq!(parse_yaml(input), case["value"], "yaml case {name}");
        }
    }

    #[test]
    fn malformed_yaml_is_rejected_instead_of_guessed() {
        for yaml in [
            r#"title: "unterminated
"#,
            "title: 'still open
",
            "title: [one, two\n",
            "title: &anchor Example\n",
            "title Example\n",
        ] {
            let doc = format!("---\n{yaml}---\nbody\n");
            let parsed = parse_frontmatter(&doc);
            assert!(parsed.error.is_some(), "expected rejection for {yaml:?}");
            assert!(parsed.metadata.as_object().is_some_and(Map::is_empty));
        }
        assert_eq!(
            parse_yaml(
                r#"a: "line\nnext"
"#
            )["a"],
            "line\nnext"
        );
        assert_eq!(
            parse_yaml(
                r#"a: "\u20ac"
"#
            )["a"],
            "€"
        );
    }

    #[test]
    fn frontmatter_without_delimiters_trims_surrounding_newlines() {
        let parsed = parse_frontmatter(
            "
Alpha links to beta.

",
        );
        assert!(parsed.metadata.as_object().unwrap().is_empty());
        assert_eq!(parsed.content, "Alpha links to beta.");
    }

    #[test]
    fn universal_newlines_normalize_lone_carriage_returns() {
        // Fuzz seed: CR-only line endings must behave like Python universal
        // newlines, not leave an embedded CRLF in the markdown body.
        let parsed = parse_frontmatter("\r\r\n\r");
        assert!(parsed.metadata.as_object().unwrap().is_empty());
        assert_eq!(parsed.content, "");

        let parsed = parse_frontmatter("---\r\ntitle: CR Only\r---\rBody one\rBody two");
        assert_eq!(parsed.metadata["title"], "CR Only");
        assert_eq!(parsed.content, "Body one\nBody two");
    }

    #[test]
    fn matches_python_frontmatter_golden() {
        let golden = golden();
        for (name, case) in golden["frontmatter"]
            .as_object()
            .expect("frontmatter cases")
        {
            let input = case["input"].as_str().expect("input");
            let parsed = parse_frontmatter(input);
            assert_eq!(
                parsed.metadata, case["metadata"],
                "frontmatter metadata case {name}"
            );
            assert_eq!(
                parsed.content, case["content"],
                "frontmatter content case {name}"
            );
        }
    }
}
