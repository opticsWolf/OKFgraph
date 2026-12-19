//! Annotation/comment parity with CodeRadar's write boundary and v1 export.

use crate::canonical::normalize_about_lenient;
use crate::error::{OkfError, Result};
use crate::provenance::{attach_about_on, event_row_to_json};
use crate::store::Store;
use lbug::{Connection, LogicalType, Value};
use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};
use std::collections::{BTreeMap, BTreeSet};

/// Concept kind for enforced-list markdown rows.
pub const ANNOTATION_KIND: &str = "annotation";
/// Concept kind for freeform markdown rows.
pub const COMMENT_KIND: &str = "comment";
/// The export document's format name.
pub const EXPORT_FORMAT: &str = "coderadar.annotations.v1";
/// Open interval sentinel matching CodeRadar's timestamp contract.
pub const TS_OPEN: &str = "9999-12-31T23:59:59.999999Z";
pub const TS_OPEN_LEGACY: &str = "9999-12-31T00:00:00.000000Z";

fn parser_options() -> Options {
    Options::ENABLE_TASKLISTS | Options::ENABLE_TABLES
}

/// A linted body: the canonical stored form plus its unchecked-item count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Linted {
    pub body: String,
    pub open: usize,
    pub repaired: bool,
}

/// What Gate 1 / Gate 2 refused, with the offending span cited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LintFault {
    NotAList { line: usize, snippet: String },
    NestedList { line: usize, snippet: String },
    Empty,
}

impl std::fmt::Display for LintFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LintFault::NotAList { line, snippet } => write!(
                f,
                "annotation body must be a markdown list (bullets, numbered, \
                 and/or checkable items) — line {line} is not a list item: {snippet:?}"
            ),
            LintFault::NestedList { line, snippet } => write!(
                f,
                "annotation lists are flat in v1 (nesting deferred) — \
                 line {line} nests a list: {snippet:?}"
            ),
            LintFault::Empty => write!(f, "nothing storable: the body is empty"),
        }
    }
}

/// Parse `raw` markdown, repair deterministic defects, and return the
/// canonical stored form (Gate 1). `kind` selects Gate 2 (annotations).
pub fn lint(kind: &str, raw: &str) -> std::result::Result<Linted, LintFault> {
    let (repaired_text, repaired) = repair(raw);
    if repaired_text.trim().is_empty() {
        return Err(LintFault::Empty);
    }
    let events: Vec<(Event<'_>, std::ops::Range<usize>)> =
        Parser::new_ext(&repaired_text, parser_options())
            .into_offset_iter()
            .collect();
    let analysis = analyze(&events, &repaired_text);
    if kind == ANNOTATION_KIND {
        if let Some(offense) = analysis.offense {
            return Err(offense);
        }
    }
    Ok(Linted {
        body: render_canonical(&events),
        open: if kind == ANNOTATION_KIND {
            analysis.unchecked
        } else {
            0
        },
        repaired,
    })
}

struct Analysis {
    offense: Option<LintFault>,
    unchecked: usize,
}

fn analyze(events: &[(Event<'_>, std::ops::Range<usize>)], source: &str) -> Analysis {
    let mut depth: usize = 0;
    let mut item_depth: usize = 0;
    let mut offense: Option<LintFault> = None;
    let mut unchecked = 0usize;
    for (event, span) in events {
        match event {
            Event::Start(tag) => {
                let is_block = matches!(
                    tag,
                    Tag::Paragraph
                        | Tag::Heading { .. }
                        | Tag::CodeBlock(_)
                        | Tag::List(_)
                        | Tag::Item
                        | Tag::BlockQuote(_)
                        | Tag::HtmlBlock
                        | Tag::Table(_)
                        | Tag::TableHead
                        | Tag::FootnoteDefinition(_)
                );
                if depth == 0 && is_block && !matches!(tag, Tag::List(_)) && offense.is_none() {
                    offense = Some(LintFault::NotAList {
                        line: line_of(source, span.start),
                        snippet: snippet_of(source, span.start),
                    });
                }
                if item_depth > 0 && matches!(tag, Tag::List(_)) && offense.is_none() {
                    offense = Some(LintFault::NestedList {
                        line: line_of(source, span.start),
                        snippet: snippet_of(source, span.start),
                    });
                }
                if is_block {
                    depth += 1;
                }
                if matches!(tag, Tag::Item) {
                    item_depth += 1;
                }
            }
            Event::End(end) => {
                if matches!(end, TagEnd::Item) {
                    item_depth = item_depth.saturating_sub(1);
                }
                if matches!(
                    end,
                    TagEnd::Paragraph
                        | TagEnd::Heading(_)
                        | TagEnd::CodeBlock
                        | TagEnd::List(_)
                        | TagEnd::Item
                        | TagEnd::BlockQuote(_)
                        | TagEnd::HtmlBlock
                        | TagEnd::Table
                        | TagEnd::TableHead
                        | TagEnd::FootnoteDefinition
                ) {
                    depth = depth.saturating_sub(1);
                }
            }
            Event::TaskListMarker(checked) => {
                unchecked += usize::from(!checked);
            }
            _ => {}
        }
    }
    Analysis { offense, unchecked }
}

fn line_of(source: &str, offset: usize) -> usize {
    source[..offset.min(source.len())].matches('\n').count() + 1
}

fn snippet_of(source: &str, offset: usize) -> String {
    let start = source[..offset.min(source.len())]
        .rfind('\n')
        .map(|i| i + 1)
        .unwrap_or(0);
    let end = source[start..]
        .find('\n')
        .map(|i| start + i)
        .unwrap_or(source.len());
    let line: String = source[start..end].chars().take(80).collect();
    line.trim().to_string()
}

fn repair(raw: &str) -> (String, bool) {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut fired = normalized != raw;
    let stripped = normalized.strip_suffix('\n').unwrap_or(&normalized);
    let mut out: Vec<String> = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    for line in stripped.split('\n') {
        if let Some((ch, run)) = fence {
            let trimmed = line.trim_end();
            if trimmed != line {
                fired = true;
            }
            if is_fence_close(trimmed, ch, run) {
                fence = None;
            }
            out.push(trimmed.to_string());
            continue;
        }
        if let Some((ch, run)) = fence_open(line) {
            let trimmed = line.trim_end();
            if trimmed != line {
                fired = true;
            }
            fence = Some((ch, run));
            out.push(trimmed.to_string());
            continue;
        }
        let mut text = line.trim_end().to_string();
        if text != line {
            fired = true;
        }
        if text.contains('\t') {
            text = expand_tabs(&text);
            fired = true;
        }
        let marked = canonical_marker(&text);
        if marked != text {
            fired = true;
            text = marked;
        }
        out.push(text);
    }
    if let Some((ch, run)) = fence {
        out.push(ch.to_string().repeat(run));
        fired = true;
    }
    let mut final_lines: Vec<String> = Vec::with_capacity(out.len());
    let mut open_fence: Option<(char, usize)> = None;
    for line in &out {
        if let Some((ch, run)) = open_fence {
            if is_fence_close(line.trim_end(), ch, run) {
                open_fence = None;
            }
            final_lines.push(line.clone());
            continue;
        }
        if let Some((ch, run)) = fence_open(line) {
            open_fence = Some((ch, run));
            let prev_blank = final_lines
                .last()
                .is_none_or(|p: &String| p.trim().is_empty());
            if !prev_blank && !final_lines.is_empty() {
                final_lines.push(String::new());
                fired = true;
            }
            final_lines.push(line.clone());
            continue;
        }
        let prev_blank = final_lines
            .last()
            .is_none_or(|p: &String| p.trim().is_empty());
        let needs_sep = !prev_blank
            && !final_lines.is_empty()
            && (is_atx_heading(line)
                || (is_ordered_item(line) && !is_list_item(final_lines.last().unwrap())));
        if needs_sep {
            final_lines.push(String::new());
            fired = true;
        }
        final_lines.push(line.clone());
    }
    (final_lines.join("\n"), fired)
}

fn is_fence_close(line: &str, ch: char, run: usize) -> bool {
    let stripped = line.trim_start();
    if !stripped.starts_with(ch) {
        return false;
    }
    let count = stripped.chars().take_while(|&c| c == ch).count();
    count >= run && stripped[count..].trim().is_empty()
}

fn fence_open(line: &str) -> Option<(char, usize)> {
    let spaces = line.chars().take_while(|&c| c == ' ').count();
    if spaces > 3 {
        return None;
    }
    let stripped = &line[spaces..];
    for ch in ['`', '~'] {
        if stripped.starts_with(ch) {
            let run = stripped.chars().take_while(|&c| c == ch).count();
            if run >= 3 {
                return Some((ch, run));
            }
        }
    }
    None
}

fn is_atx_heading(line: &str) -> bool {
    let t = line.trim_start();
    let hashes = t.chars().take_while(|&c| c == '#').count();
    (1..=6).contains(&hashes) && t[hashes..].starts_with(' ')
}

fn is_list_item(line: &str) -> bool {
    is_bullet_item(line) || is_ordered_item(line)
}

fn is_bullet_item(line: &str) -> bool {
    if !indent_ok(line) {
        return false;
    }
    let t = line.trim_start();
    t.starts_with("- ") || t.starts_with("* ") || t.starts_with("+ ")
}

fn is_ordered_item(line: &str) -> bool {
    if !indent_ok(line) {
        return false;
    }
    let t = line.trim_start();
    let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
    digits > 0 && matches!(t[digits..].chars().next(), Some('.' | ')'))
}

fn indent_ok(line: &str) -> bool {
    line.chars().take_while(|&c| c == ' ').count() <= 3
}

fn expand_tabs(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut col = 0usize;
    for c in line.chars() {
        if c == '\t' {
            let spaces = 4 - (col % 4);
            out.push_str(&" ".repeat(spaces));
            col += spaces;
        } else {
            out.push(c);
            col += 1;
        }
    }
    out
}

fn canonical_marker(line: &str) -> String {
    let indent_len = line.chars().take_while(|&c| c == ' ').count();
    if indent_len > 3 {
        return line.to_string();
    }
    let (indent, rest) = line.split_at(indent_len);
    let mut chars = rest.chars();
    match chars.next() {
        Some(m) if m == '*' || m == '+' || m == '-' => {
            let tail: String = chars.collect();
            let spaced = if tail.starts_with(' ') {
                tail
            } else {
                format!(" {tail}")
            };
            format!("{indent}-{spaced}")
        }
        Some(_) if rest.starts_with(|c: char| c.is_ascii_digit()) => {
            let num_end = rest
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(rest.len());
            let (digits, tail) = rest.split_at(num_end);
            match tail.strip_prefix(['.', ')']) {
                Some(body) => {
                    let body = body.strip_prefix(' ').unwrap_or(body);
                    format!("{indent}{digits}. {body}")
                }
                None => line.to_string(),
            }
        }
        _ => line.to_string(),
    }
}

fn render_canonical(events: &[(Event<'_>, std::ops::Range<usize>)]) -> String {
    let mut r = Renderer::new();
    for (event, _) in events {
        r.event(event);
    }
    r.finish()
}

struct TableState {
    rows: Vec<Vec<String>>,
    current_row: Vec<String>,
    current_cell: Option<String>,
    header_done: bool,
}

struct Renderer {
    out: String,
    item_marker: Option<String>,
    ordered_next: Vec<Option<u64>>,
    link_stack: Vec<(String, Option<String>)>,
    pending_heading: Option<u8>,
    blockquote_depth: usize,
    in_item: bool,
    in_code: bool,
    table: Option<TableState>,
    line_start: bool,
}

impl Renderer {
    fn new() -> Self {
        Renderer {
            out: String::new(),
            item_marker: None,
            ordered_next: Vec::new(),
            link_stack: Vec::new(),
            pending_heading: None,
            blockquote_depth: 0,
            in_item: false,
            in_code: false,
            table: None,
            line_start: true,
        }
    }

    fn push(&mut self, s: &str, escape: bool) {
        let mut first = true;
        for chunk in s.split('\n') {
            if !first {
                self.newline();
            }
            first = false;
            if chunk.is_empty() {
                continue;
            }
            if self.line_start {
                if let Some(table) = self.table.as_mut() {
                    if let Some(cell) = table.current_cell.as_mut() {
                        if !cell.is_empty() {
                            cell.push(' ');
                        }
                        cell.push_str(&chunk.replace('|', "\\|"));
                        continue;
                    }
                }
                for _ in 0..self.blockquote_depth {
                    self.out.push_str("> ");
                }
                if let Some(marker) = self.item_marker.take() {
                    self.out.push_str(&marker);
                }
            }
            if escape && self.line_start && needs_escape(chunk) {
                self.out.push('\\');
            }
            self.out.push_str(chunk);
            self.line_start = false;
        }
    }

    fn text(&mut self, s: &str) {
        let escape = !self.in_code;
        self.push(s, escape);
    }

    fn newline(&mut self) {
        self.out.push('\n');
        self.line_start = true;
    }

    fn fresh_line(&mut self) {
        if !self.line_start {
            self.newline();
        }
    }

    fn blank_sep(&mut self) {
        if self.out.is_empty() {
            return;
        }
        while self.out.ends_with('\n') {
            self.out.pop();
        }
        self.out.push_str("\n\n");
        self.line_start = true;
    }

    fn event(&mut self, event: &Event<'_>) {
        match event {
            Event::Start(tag) => match tag {
                Tag::Paragraph => {
                    if !self.in_item {
                        self.blank_sep();
                    }
                }
                Tag::Heading { level, .. } => {
                    self.blank_sep();
                    self.pending_heading = Some(*level as u8);
                }
                Tag::CodeBlock(kind) => {
                    self.blank_sep();
                    let info = match kind {
                        CodeBlockKind::Fenced(info) => info.trim().to_string(),
                        CodeBlockKind::Indented => String::new(),
                    };
                    self.push(&format!("```{info}"), false);
                    let _ = info;
                    self.newline();
                    self.in_code = true;
                }
                Tag::List(start) => {
                    if !self.in_item {
                        self.blank_sep();
                    } else {
                        self.fresh_line();
                    }
                    self.ordered_next.push(*start);
                }
                Tag::Item => {
                    self.fresh_line();
                    self.in_item = true;
                    let n = self.ordered_next.last().copied().flatten();
                    self.item_marker = Some(match n {
                        Some(next) => {
                            let m = format!("{next}. ");
                            if let Some(slot) = self.ordered_next.last_mut() {
                                *slot = Some(next + 1);
                            }
                            m
                        }
                        None => "- ".to_string(),
                    });
                }
                Tag::BlockQuote(_) => {
                    self.blank_sep();
                    self.blockquote_depth += 1;
                }
                Tag::Emphasis => self.text("*"),
                Tag::Strong => self.text("**"),
                Tag::Strikethrough => self.text("~~"),
                Tag::Link {
                    dest_url, title, ..
                } => {
                    self.link_stack.push((
                        dest_url.to_string(),
                        if title.is_empty() {
                            None
                        } else {
                            Some(title.to_string())
                        },
                    ));
                    self.text("[");
                }
                Tag::Image {
                    dest_url, title, ..
                } => {
                    self.link_stack.push((
                        dest_url.to_string(),
                        if title.is_empty() {
                            None
                        } else {
                            Some(title.to_string())
                        },
                    ));
                    self.text("![");
                }
                Tag::Table(_) => {
                    self.blank_sep();
                    self.table = Some(TableState {
                        rows: Vec::new(),
                        current_row: Vec::new(),
                        current_cell: None,
                        header_done: false,
                    });
                }
                Tag::TableHead | Tag::TableRow => {
                    if let Some(table) = self.table.as_mut() {
                        table.current_row = Vec::new();
                    }
                }
                Tag::TableCell => {
                    if let Some(table) = self.table.as_mut() {
                        table.current_cell = Some(String::new());
                    }
                }
                _ => {}
            },
            Event::End(end) => match end {
                TagEnd::Paragraph => {
                    self.fresh_line();
                }
                TagEnd::Heading(_) => {
                    self.pending_heading = None;
                    self.fresh_line();
                }
                TagEnd::CodeBlock => {
                    self.in_code = false;
                    self.fresh_line();
                    self.widen_fence();
                    self.push("```", false);
                    self.newline();
                }
                TagEnd::List(_) => {
                    self.ordered_next.pop();
                    self.fresh_line();
                }
                TagEnd::Item => {
                    self.fresh_line();
                    self.in_item = false;
                }
                TagEnd::BlockQuote(_) => {
                    self.blockquote_depth = self.blockquote_depth.saturating_sub(1);
                    self.fresh_line();
                }
                TagEnd::Emphasis => self.text("*"),
                TagEnd::Strong => self.text("**"),
                TagEnd::Strikethrough => self.text("~~"),
                TagEnd::Link => {
                    self.text("]");
                    if let Some((dest, title)) = self.link_stack.pop() {
                        match title {
                            Some(t) => self.push(&format!("({dest} \"{t}\")"), false),
                            None => self.push(&format!("({dest})"), false),
                        }
                    }
                }
                TagEnd::Image => {
                    self.text("]");
                    if let Some((dest, title)) = self.link_stack.pop() {
                        match title {
                            Some(t) => self.push(&format!("({dest} \"{t}\")"), false),
                            None => self.push(&format!("({dest})"), false),
                        }
                    }
                }
                TagEnd::Table => {
                    self.emit_table();
                    self.table = None;
                    self.fresh_line();
                }
                TagEnd::TableHead | TagEnd::TableRow => {
                    if let Some(table) = self.table.as_mut() {
                        if !table.current_row.is_empty() || !table.header_done {
                            table.rows.push(std::mem::take(&mut table.current_row));
                        }
                        if matches!(end, TagEnd::TableHead) {
                            table.header_done = true;
                        }
                    }
                }
                TagEnd::TableCell => {
                    if let Some(table) = self.table.as_mut() {
                        if let Some(cell) = table.current_cell.take() {
                            table.current_row.push(cell);
                        }
                    }
                }
                _ => {}
            },
            Event::Text(text) => {
                if let Some(level) = self.pending_heading.take() {
                    self.push(&format!("{} ", "#".repeat(level as usize)), false);
                }
                self.text(text);
            }
            Event::Code(code) => {
                self.text("`");
                self.text(&code.replace('`', "\\`"));
                self.text("`");
            }
            Event::Html(html) | Event::InlineHtml(html) => {
                self.text(html);
            }
            Event::SoftBreak => {
                self.newline();
            }
            Event::HardBreak => {
                self.text("\\");
                self.newline();
            }
            Event::Rule => {
                self.blank_sep();
                self.text("---");
                self.newline();
            }
            Event::TaskListMarker(checked) => {
                self.item_marker = self.item_marker.take().map(|_| {
                    if *checked {
                        "- [x] ".to_string()
                    } else {
                        "- [ ] ".to_string()
                    }
                });
            }
            _ => {}
        }
    }

    fn emit_table(&mut self) {
        let rows: Vec<Vec<String>> = match self.table.as_mut() {
            Some(table) => std::mem::take(&mut table.rows),
            None => return,
        };
        if rows.is_empty() {
            return;
        }
        let width = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        for (i, row) in rows.iter().enumerate() {
            let mut cells = row.clone();
            cells.resize(width, String::new());
            self.push(&format!("| {} |", cells.join(" | ")), false);
            self.newline();
            if i == 0 {
                self.push(&format!("|{}|", vec![" --- "; width].join("|")), false);
                self.newline();
            }
        }
    }

    fn widen_fence(&mut self) {
        let Some(open_pos) = self.out.rfind("```") else {
            return;
        };
        let after = &self.out[open_pos..];
        let opener_run = after.chars().take_while(|&c| c == '`').count();
        let literal = &after[opener_run..];
        let mut longest = 0usize;
        let mut run = 0usize;
        for c in literal.chars() {
            if c == '`' {
                run += 1;
                longest = longest.max(run);
            } else {
                run = 0;
            }
        }
        if longest >= opener_run {
            let wider = "`".repeat(longest + 1);
            self.out
                .replace_range(open_pos..open_pos + opener_run, &wider);
        }
    }

    fn finish(mut self) -> String {
        while self.out.ends_with('\n') {
            self.out.pop();
        }
        self.out.push('\n');
        self.out
    }
}

fn needs_escape(chunk: &str) -> bool {
    if chunk.starts_with('\\') || chunk.starts_with('#') || chunk.starts_with('>') {
        return true;
    }
    if chunk.starts_with("- ") || chunk.starts_with("* ") || chunk.starts_with("+ ") {
        return true;
    }
    let digits = chunk.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits > 0 {
        let after = &chunk[digits..];
        if after.starts_with(". ") || after.starts_with(") ") {
            return true;
        }
    }
    chunk.starts_with('[')
}

// ---------------------------------------------------------------------------
// Storage operations
// ---------------------------------------------------------------------------

fn now_iso8601() -> String {
    format!("{}Z", crate::model::utc_now_datetime().isoformat())
}

fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn is_open_end(value: &str) -> bool {
    value == TS_OPEN || value == TS_OPEN_LEGACY
}

fn body_open(body: &str) -> usize {
    body.lines()
        .filter(|l| l.trim_start().starts_with("- [ ]"))
        .count()
}

fn split_id(id: &str) -> Option<(&str, &str, u64)> {
    let (kind, rest) = id
        .strip_prefix("annotation:")
        .map(|rest| (ANNOTATION_KIND, rest))
        .or_else(|| id.strip_prefix("comment:").map(|rest| (COMMENT_KIND, rest)))?;
    let (about, tail) = rest.rsplit_once(':')?;
    if about.is_empty() {
        return None;
    }
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((kind, about, tail.parse::<u64>().ok()?))
}

fn bad(op: &str, message: impl Into<String>) -> OkfError {
    OkfError::new("BAD_VALUE", message).op(op)
}

fn lint_error(op: &str, fault: LintFault) -> OkfError {
    let mut err = bad(op, fault.to_string());
    match &fault {
        LintFault::NotAList { line, snippet } | LintFault::NestedList { line, snippet } => {
            err = err
                .field("line", Json::from(*line as i64))
                .field("snippet", Json::String(snippet.clone()));
        }
        LintFault::Empty => {}
    }
    err
}

fn validate_repo(repo: &str, op: &str) -> Result<()> {
    if repo.trim().is_empty() || repo.contains('\n') || repo.contains('\r') {
        return Err(bad(op, "repo must be a non-empty id without newlines"));
    }
    Ok(())
}

fn required_str<'a>(params: &'a Map<String, Json>, name: &str, op: &str) -> Result<&'a str> {
    match params.get(name) {
        Some(Json::String(value)) if !value.is_empty() => Ok(value),
        Some(Json::String(_)) => Err(bad(op, format!("{name} must not be empty"))),
        Some(_) => Err(bad(op, format!("{name} must be a string"))),
        None => Err(OkfError::new(
            "MISSING_PARAM",
            format!("missing required parameter '{name}'"),
        )
        .op(op)),
    }
}

fn optional_str(params: &Map<String, Json>, name: &str, op: &str) -> Result<Option<String>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(bad(op, format!("{name} must be a string"))),
    }
}

fn optional_bool(params: &Map<String, Json>, name: &str, op: &str) -> Result<Option<bool>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(bad(op, format!("{name} must be a boolean"))),
    }
}

const ANN_RETURN: &str = "RETURN a.key AS key, a.repo AS repo, \
    a.annotation_id AS annotation_id, a.kind AS kind, a.about AS about, a.n AS n, \
    a.branch AS branch, a.version AS version, a.body AS body, \
    a.valid_from AS valid_from, a.valid_to AS valid_to, a.retired AS retired, \
    a.recorded_at AS recorded_at";

fn row_str(row: &Map<String, Json>, name: &str) -> String {
    row.get(name)
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string()
}

fn row_i64(row: &Map<String, Json>, name: &str) -> i64 {
    row.get(name).and_then(Json::as_i64).unwrap_or(0)
}

fn row_bool(row: &Map<String, Json>, name: &str) -> bool {
    row.get(name).and_then(Json::as_bool).unwrap_or(false)
}

fn annotation_json(row: &Map<String, Json>, current: bool) -> Json {
    let body = row_str(row, "body");
    serde_json::json!({
        "id": row.get("annotation_id").cloned().unwrap_or(Json::Null),
        "kind": row.get("kind").cloned().unwrap_or(Json::Null),
        "about": row.get("about").cloned().unwrap_or(Json::Null),
        "n": row.get("n").cloned().unwrap_or(Json::Null),
        "version": row.get("version").cloned().unwrap_or(Json::Null),
        "branch": row.get("branch").cloned().unwrap_or(Json::Null),
        "body": body,
        "open": body_open(&body),
        "valid_from": row.get("valid_from").cloned().unwrap_or(Json::Null),
        "valid_to": row.get("valid_to").cloned().unwrap_or(Json::Null),
        "retired": row.get("retired").cloned().unwrap_or(Json::Bool(false)),
        "current": current,
        "recorded_at": row.get("recorded_at").cloned().unwrap_or(Json::Null),
    })
}

fn query_rows_on(
    conn: &Connection<'_>,
    sql: &str,
    params: Vec<(&str, Value)>,
) -> Result<Vec<Map<String, Json>>> {
    Store::rows_on(conn, sql, params)
}

fn latest_rows_by_id(rows: Vec<Map<String, Json>>) -> BTreeMap<String, Map<String, Json>> {
    let mut latest: BTreeMap<String, Map<String, Json>> = BTreeMap::new();
    for row in rows {
        let id = row_str(&row, "annotation_id");
        let version = row_i64(&row, "version");
        match latest.get(&id) {
            Some(existing) if row_i64(existing, "version") >= version => {}
            _ => {
                latest.insert(id, row);
            }
        }
    }
    latest
}

fn query_all_annotations(
    store: &Store,
    repo: &str,
    kind: Option<&str>,
    about: Option<&str>,
) -> Result<Vec<Map<String, Json>>> {
    let mut sql = "MATCH (a:Annotation {repo: $repo})".to_string();
    let mut clauses = Vec::new();
    if kind.is_some() {
        clauses.push("a.kind = $kind");
    }
    if about.is_some() {
        clauses.push("a.about = $about");
    }
    if !clauses.is_empty() {
        sql.push_str(" WHERE ");
        sql.push_str(&clauses.join(" AND "));
    }
    sql.push(' ');
    sql.push_str(ANN_RETURN);
    let mut params: Vec<(&str, Value)> = vec![("repo", Value::String(repo.to_string()))];
    if let Some(kind) = kind {
        params.push(("kind", Value::String(kind.to_string())));
    }
    if let Some(about) = about {
        params.push(("about", Value::String(about.to_string())));
    }
    store.query(&sql, params)
}

#[allow(clippy::too_many_arguments)]
fn insert_annotation_on(
    conn: &Connection<'_>,
    repo: &str,
    id: &str,
    kind: &str,
    about: &str,
    n: i64,
    branch: &str,
    version: i64,
    body: &str,
    valid_from: &str,
    valid_to: &str,
    retired: bool,
    recorded_at: i64,
) -> Result<String> {
    let key = format!("{repo}|{id}|{version}");
    query_rows_on(
        conn,
        "CREATE (a:Annotation {key: $key, repo: $repo, annotation_id: $id, \
         kind: $kind, about: $about, n: $n, branch: $branch, version: $version, \
         body: $body, valid_from: $vf, valid_to: $vt, retired: $retired, \
         recorded_at: $recorded_at})",
        vec![
            ("key", Value::String(key.clone())),
            ("repo", Value::String(repo.to_string())),
            ("id", Value::String(id.to_string())),
            ("kind", Value::String(kind.to_string())),
            ("about", Value::String(about.to_string())),
            ("n", Value::Int64(n)),
            ("branch", Value::String(branch.to_string())),
            ("version", Value::Int64(version)),
            ("body", Value::String(body.to_string())),
            ("vf", Value::String(valid_from.to_string())),
            ("vt", Value::String(valid_to.to_string())),
            ("retired", Value::Bool(retired)),
            ("recorded_at", Value::Int64(recorded_at)),
        ],
    )?;
    attach_about_on(conn, repo, &key, about)?;
    Ok(key)
}

/// `annotations_create` op.
pub fn annotations_create(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_create";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let kind = required_str(params, "kind", OP)?.to_string();
    if kind != ANNOTATION_KIND && kind != COMMENT_KIND {
        return Err(bad(
            OP,
            format!("kind must be '{ANNOTATION_KIND}' or '{COMMENT_KIND}'"),
        ));
    }
    let about_raw = required_str(params, "about", OP)?;
    let about = normalize_about_lenient(about_raw).map_err(|err| err.op(OP))?;
    let raw_body = match params.get("body") {
        Some(Json::String(body)) => body.clone(),
        Some(_) => return Err(bad(OP, "body must be a string")),
        None => {
            return Err(OkfError::new("MISSING_PARAM", "missing required parameter 'body'").op(OP))
        }
    };
    let linted = lint(&kind, &raw_body).map_err(|fault| lint_error(OP, fault))?;
    let (id, n) = store.with_write_tx(|conn| {
        let rows = query_rows_on(
            conn,
            "MATCH (a:Annotation {repo: $repo, kind: $kind, about: $about}) \
             RETURN a.n AS n",
            vec![
                ("repo", Value::String(repo.clone())),
                ("kind", Value::String(kind.clone())),
                ("about", Value::String(about.clone())),
            ],
        )?;
        let max_n = rows
            .iter()
            .map(|row| row_i64(row, "n"))
            .max()
            .unwrap_or(0)
            .max(0);
        let n = max_n + 1;
        let id = format!("{kind}:{about}:{n}");
        let now_s = now_iso8601();
        let now_i = now_unix_secs();
        insert_annotation_on(
            conn,
            &repo,
            &id,
            &kind,
            &about,
            n,
            "",
            1,
            &linted.body,
            &now_s,
            TS_OPEN,
            false,
            now_i,
        )?;
        Ok((id, n))
    })?;
    Ok(serde_json::json!({
        "id": id,
        "kind": kind,
        "about": about,
        "n": n,
        "body": linted.body,
        "open": linted.open,
        "repaired": linted.repaired,
    }))
}

/// `annotations_revise` op.
pub fn annotations_revise(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_revise";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let id = required_str(params, "id", OP)?.to_string();
    let (kind, _about, _n) = split_id(&id)
        .ok_or_else(|| bad(OP, format!("not an annotation or comment id ({id:?})")))?;
    let kind = kind.to_string();
    let raw_body = match params.get("body") {
        Some(Json::String(body)) => body.clone(),
        Some(_) => return Err(bad(OP, "body must be a string")),
        None => {
            return Err(OkfError::new("MISSING_PARAM", "missing required parameter 'body'").op(OP))
        }
    };
    let linted = lint(&kind, &raw_body).map_err(|fault| lint_error(OP, fault))?;
    let result = store.with_write_tx(|conn| {
        let rows = query_rows_on(
            conn,
            &format!(
                "MATCH (a:Annotation {{repo: $repo, annotation_id: $id}}) {ANN_RETURN} \
                 ORDER BY a.version ASC"
            ),
            vec![
                ("repo", Value::String(repo.clone())),
                ("id", Value::String(id.clone())),
            ],
        )?;
        let Some(latest) = rows.last() else {
            return Err(bad(OP, format!("no annotation or comment row {id:?}")));
        };
        let row_kind = row_str(latest, "kind");
        if row_kind != kind {
            return Err(bad(
                OP,
                format!("{id:?} is a {row_kind} concept, not an annotation or comment"),
            ));
        }
        if row_bool(latest, "retired") {
            return Err(bad(
                OP,
                format!("{id:?} is retired: annotate anew rather than revising a closed row"),
            ));
        }
        let current_version = row_i64(latest, "version");
        let current_body = row_str(latest, "body");
        if current_body == linted.body {
            return Ok(serde_json::json!({
                "id": id,
                "version": current_version,
                "body": linted.body,
                "open": linted.open,
                "repaired": linted.repaired,
                "revised": false,
            }));
        }
        let about = row_str(latest, "about");
        let n = row_i64(latest, "n");
        let branch = row_str(latest, "branch");
        let now_s = now_iso8601();
        let now_i = now_unix_secs();
        let new_version = current_version + 1;
        let old_key = row_str(latest, "key");
        query_rows_on(
            conn,
            "MATCH (a:Annotation {key: $key}) SET a.valid_to = $vt",
            vec![
                ("key", Value::String(old_key)),
                ("vt", Value::String(now_s.clone())),
            ],
        )?;
        let new_key = insert_annotation_on(
            conn,
            &repo,
            &id,
            &kind,
            &about,
            n,
            &branch,
            new_version,
            &linted.body,
            &now_s,
            TS_OPEN,
            false,
            now_i,
        )?;
        query_rows_on(
            conn,
            "MATCH (new:Annotation {key: $new}), (old:Annotation {key: $old}) \
             MERGE (new)-[:SUPERSEDES]->(old)",
            vec![
                ("new", Value::String(new_key)),
                ("old", Value::String(row_str(latest, "key"))),
            ],
        )?;
        Ok(serde_json::json!({
            "id": id,
            "version": new_version,
            "body": linted.body,
            "open": linted.open,
            "repaired": linted.repaired,
            "revised": true,
        }))
    })?;
    Ok(result)
}

/// `annotations_retire` op.
pub fn annotations_retire(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_retire";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let id = required_str(params, "id", OP)?.to_string();
    split_id(&id).ok_or_else(|| bad(OP, format!("not an annotation or comment id ({id:?})")))?;
    let result = store.with_write_tx(|conn| {
        let rows = query_rows_on(
            conn,
            &format!(
                "MATCH (a:Annotation {{repo: $repo, annotation_id: $id}}) {ANN_RETURN} \
                 ORDER BY a.version ASC"
            ),
            vec![
                ("repo", Value::String(repo.clone())),
                ("id", Value::String(id.clone())),
            ],
        )?;
        let Some(latest) = rows.last() else {
            return Ok(serde_json::json!({
                "id": id,
                "retired": false,
                "existed": false,
            }));
        };
        if row_bool(latest, "retired") {
            return Ok(serde_json::json!({
                "id": id,
                "retired": false,
                "existed": true,
            }));
        }
        let now_s = now_iso8601();
        query_rows_on(
            conn,
            "MATCH (a:Annotation {key: $key}) SET a.valid_to = $vt, a.retired = true",
            vec![
                ("key", Value::String(row_str(latest, "key"))),
                ("vt", Value::String(now_s)),
            ],
        )?;
        Ok(serde_json::json!({
            "id": id,
            "retired": true,
            "existed": true,
        }))
    })?;
    Ok(result)
}

fn live_rows_for(
    store: &Store,
    repo: &str,
    kind: &str,
    about: Option<&str>,
    include_retired: bool,
) -> Result<Vec<Map<String, Json>>> {
    let rows = query_all_annotations(store, repo, Some(kind), about)?;
    let latest = latest_rows_by_id(rows);
    let mut out: Vec<Map<String, Json>> = latest
        .into_values()
        .filter(|row| include_retired || !row_bool(row, "retired"))
        .collect();
    out.sort_by(|a, b| {
        row_str(b, "valid_from")
            .cmp(&row_str(a, "valid_from"))
            .then_with(|| row_i64(b, "n").cmp(&row_i64(a, "n")))
            .then_with(|| row_str(b, "annotation_id").cmp(&row_str(a, "annotation_id")))
    });
    Ok(out)
}

/// `annotations_on` op.
pub fn annotations_on(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_on";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let about =
        normalize_about_lenient(required_str(params, "about", OP)?).map_err(|err| err.op(OP))?;
    let include_retired = optional_bool(params, "include_retired", OP)?.unwrap_or(false);
    let rows = live_rows_for(store, &repo, ANNOTATION_KIND, Some(&about), include_retired)?;
    Ok(Json::Array(
        rows.iter().map(|row| annotation_json(row, true)).collect(),
    ))
}

/// `annotations_comments_on` op.
pub fn annotations_comments_on(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_comments_on";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let about =
        normalize_about_lenient(required_str(params, "about", OP)?).map_err(|err| err.op(OP))?;
    let rows = live_rows_for(store, &repo, COMMENT_KIND, Some(&about), false)?;
    Ok(Json::Array(
        rows.iter().map(|row| annotation_json(row, true)).collect(),
    ))
}

fn in_scope(about: &str, scope: &str) -> bool {
    if scope.is_empty() || about == scope {
        return true;
    }
    if scope.ends_with('/') {
        return about.starts_with(scope);
    }
    match about.strip_prefix(scope) {
        Some(rest) => rest.starts_with("::") || (scope.contains("::") && rest.starts_with('.')),
        None => false,
    }
}

fn extract_open_items(body: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (i, line) in body.lines().enumerate() {
        let Some(rest) = line.trim_start().strip_prefix("- [ ]") else {
            continue;
        };
        out.push((i + 1, rest.trim().to_string()));
    }
    out
}

/// `annotations_open_items` op.
pub fn annotations_open_items(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_open_items";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let scope = optional_str(params, "scope", OP)?;
    let rows = live_rows_for(store, &repo, ANNOTATION_KIND, None, false)?;
    let mut items: Vec<(String, i64, usize, String, Json)> = Vec::new();
    for row in rows {
        let about = row_str(&row, "about");
        if let Some(scope) = scope.as_deref().filter(|s| !s.is_empty()) {
            if !in_scope(
                &about,
                &normalize_about_lenient(scope).unwrap_or_else(|_| scope.to_string()),
            ) {
                continue;
            }
        }
        let id = row_str(&row, "annotation_id");
        let n = row_i64(&row, "n");
        let body = row_str(&row, "body");
        for (line, text) in extract_open_items(&body) {
            let json = serde_json::json!({
                "id": id,
                "about": about,
                "n": n,
                "line": line,
                "text": text,
            });
            items.push((about.clone(), n, line, text, json));
        }
    }
    items.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    Ok(Json::Array(
        items.into_iter().map(|(_, _, _, _, j)| j).collect(),
    ))
}

/// `annotations_versions` op.
pub fn annotations_versions(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_versions";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let id = required_str(params, "id", OP)?.to_string();
    let (kind, _about, _n) = split_id(&id)
        .ok_or_else(|| bad(OP, format!("not an annotation or comment id ({id:?})")))?;
    let rows = query_all_annotations(store, &repo, None, None)?;
    let mut mine: Vec<Map<String, Json>> = rows
        .into_iter()
        .filter(|row| row_str(row, "annotation_id") == id && row_str(row, "kind") == kind)
        .collect();
    mine.sort_by_key(|row| row_i64(row, "version"));
    let last_version = mine.last().map(|row| row_i64(row, "version"));
    let out: Vec<Json> = mine
        .iter()
        .map(|row| {
            let version = row_i64(row, "version");
            let retired = row_bool(row, "retired");
            annotation_json(row, Some(version) == last_version && !retired)
        })
        .collect();
    Ok(Json::Array(out))
}

// ---- export / import ------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedVersion {
    pub body: String,
    pub valid_from: String,
    pub valid_to: String,
    #[serde(default)]
    pub retired: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedRow {
    pub id: String,
    pub kind: String,
    pub about: String,
    pub n: u64,
    #[serde(default)]
    pub branch: String,
    pub versions: Vec<ExportedVersion>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportFile {
    pub format: String,
    #[serde(default)]
    pub exported_at: String,
    pub rows: Vec<ExportedRow>,
}

fn validate_export_row(row: &ExportedRow, op: &str) -> Result<()> {
    let (kind, about, n) = split_id(&row.id).ok_or_else(|| {
        bad(
            op,
            format!("row id {:?} is not an annotation or comment id", row.id),
        )
    })?;
    if kind != row.kind || about != row.about || n != row.n {
        return Err(bad(
            op,
            format!(
                "row {:?} disagrees with its own id: kind {:?} / about {:?} / n {}",
                row.id, row.kind, row.about, row.n
            ),
        ));
    }
    normalize_about_lenient(&row.about).map_err(|err| {
        bad(
            op,
            format!("row {:?} has invalid about: {}", row.id, err.message),
        )
    })?;
    if row.versions.is_empty() {
        return Err(bad(op, format!("row {:?} carries no versions", row.id)));
    }
    let mut previous: Option<&str> = None;
    for (i, v) in row.versions.iter().enumerate() {
        let last = i + 1 == row.versions.len();
        if v.body.trim().is_empty() {
            return Err(bad(
                op,
                format!("row {:?} version {} has an empty body", row.id, i + 1),
            ));
        }
        if v.valid_from.trim().is_empty() || v.valid_to.trim().is_empty() {
            return Err(bad(
                op,
                format!(
                    "row {:?} version {} has an empty start or close",
                    row.id,
                    i + 1
                ),
            ));
        }
        if let Some(prev) = previous {
            if v.valid_from.as_str() <= prev {
                return Err(bad(
                    op,
                    format!(
                        "row {:?} version {} starts at {:?}, not after {:?}",
                        row.id,
                        i + 1,
                        v.valid_from,
                        prev
                    ),
                ));
            }
        }
        if !is_open_end(&v.valid_to) && v.valid_to < v.valid_from {
            return Err(bad(
                op,
                format!(
                    "row {:?} version {} closes at {:?}, before its start {:?}",
                    row.id,
                    i + 1,
                    v.valid_to,
                    v.valid_from
                ),
            ));
        }
        if v.retired && !last {
            return Err(bad(
                op,
                format!(
                    "row {:?} version {} is retired but not the last: a chain has one close",
                    row.id,
                    i + 1
                ),
            ));
        }
        previous = Some(v.valid_from.as_str());
    }
    if !row.branch.is_empty()
        && (row.branch.chars().any(char::is_control)
            || row.branch.trim() != row.branch
            || row.branch.len() > 256)
    {
        return Err(bad(
            op,
            format!("row {:?} names invalid branch {:?}", row.id, row.branch),
        ));
    }
    Ok(())
}

fn parse_document(params: &Map<String, Json>, op: &str) -> Result<ExportFile> {
    let raw = params.get("document").ok_or_else(|| {
        OkfError::new("MISSING_PARAM", "missing required parameter 'document'").op(op)
    })?;
    let file: ExportFile = match raw {
        Json::String(text) => serde_json::from_str(text).map_err(|err| {
            bad(
                op,
                format!("the payload is not an annotation export ({err})"),
            )
        })?,
        Json::Object(_) | Json::Array(_) => serde_json::from_value(raw.clone()).map_err(|err| {
            bad(
                op,
                format!("the payload is not an annotation export ({err})"),
            )
        })?,
        _ => return Err(bad(op, "document must be an export object or JSON string")),
    };
    if file.format != EXPORT_FORMAT {
        return Err(bad(
            op,
            format!(
                "export format {:?} is not {EXPORT_FORMAT:?}: refusing a document whose shape \
                 this reader was not written for",
                file.format
            ),
        ));
    }
    Ok(file)
}

/// `annotations_export` op.
pub fn annotations_export(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_export";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let rows = query_all_annotations(store, &repo, None, None)?;
    let mut grouped: BTreeMap<String, Vec<Map<String, Json>>> = BTreeMap::new();
    for row in rows {
        let id = row_str(&row, "annotation_id");
        grouped.entry(id).or_default().push(row);
    }
    let mut exported = Vec::new();
    for (id, mut versions) in grouped {
        let (kind, about, n) =
            split_id(&id).ok_or_else(|| bad(OP, format!("annotation {id:?} has an invalid id")))?;
        let kind = kind.to_string();
        let about = about.to_string();
        versions.sort_by_key(|row| row_i64(row, "version"));
        let branch = versions
            .first()
            .map(|row| row_str(row, "branch"))
            .unwrap_or_default();
        let mut out_versions = Vec::new();
        for row in &versions {
            let row_kind = row_str(row, "kind");
            if row_kind != kind {
                return Err(bad(
                    OP,
                    format!("{id:?} is a {kind} id whose payload says {row_kind:?}"),
                ));
            }
            out_versions.push(ExportedVersion {
                body: row_str(row, "body"),
                valid_from: row_str(row, "valid_from"),
                valid_to: row_str(row, "valid_to"),
                retired: row_bool(row, "retired"),
            });
        }
        exported.push(ExportedRow {
            id,
            kind,
            about,
            n,
            branch,
            versions: out_versions,
        });
    }
    let file = ExportFile {
        format: EXPORT_FORMAT.to_string(),
        exported_at: now_iso8601(),
        rows: exported,
    };
    serde_json::to_value(&file)
        .map_err(|err| OkfError::internal(err.to_string(), "serde_json").op(OP))
}

/// `annotations_import` op.
pub fn annotations_import(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_import";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let on_conflict = required_str(params, "on_conflict", OP)?.to_string();
    if on_conflict != "skip" && on_conflict != "replace" {
        return Err(bad(
            OP,
            format!("on_conflict must be \"skip\" or \"replace\", got {on_conflict:?}"),
        ));
    }
    let file = parse_document(params, OP)?;
    let mut seen = BTreeSet::new();
    for row in &file.rows {
        validate_export_row(row, OP)?;
        if !seen.insert(row.id.clone()) {
            return Err(bad(
                OP,
                format!("row {:?} appears twice in the export", row.id),
            ));
        }
    }
    let total_versions: usize = file.rows.iter().map(|r| r.versions.len()).sum();
    let (imported, skipped, verified) = store.with_write_tx(|conn| {
        let existing_rows = query_rows_on(
            conn,
            "MATCH (a:Annotation {repo: $repo}) RETURN a.annotation_id AS id",
            vec![("repo", Value::String(repo.clone()))],
        )?;
        let existing: BTreeSet<String> =
            existing_rows.iter().map(|row| row_str(row, "id")).collect();
        let conflicts: BTreeSet<String> = file
            .rows
            .iter()
            .filter(|row| existing.contains(&row.id))
            .map(|row| row.id.clone())
            .collect();

        let mut imported = 0usize;
        let mut skipped: Vec<String> = Vec::new();
        let mut written_ids: Vec<String> = Vec::new();
        let now_i = now_unix_secs();
        for row in &file.rows {
            if conflicts.contains(&row.id) {
                if on_conflict == "skip" {
                    skipped.push(row.id.clone());
                    continue;
                }
                query_rows_on(
                    conn,
                    "MATCH (a:Annotation {repo: $repo, annotation_id: $id}) DETACH DELETE a",
                    vec![
                        ("repo", Value::String(repo.clone())),
                        ("id", Value::String(row.id.clone())),
                    ],
                )?;
            }
            for (index, version) in row.versions.iter().enumerate() {
                let version_no = (index + 1) as i64;
                insert_annotation_on(
                    conn,
                    &repo,
                    &row.id,
                    &row.kind,
                    &row.about,
                    row.n as i64,
                    &row.branch,
                    version_no,
                    &version.body,
                    &version.valid_from,
                    &version.valid_to,
                    version.retired,
                    now_i,
                )?;
            }
            imported += 1;
            written_ids.push(row.id.clone());
        }

        // Read back every written row inside the transaction and compare the
        // whole chain; any mismatch rolls the import back.
        let written_set: BTreeSet<&str> = written_ids.iter().map(String::as_str).collect();
        let readback = query_rows_on(
            conn,
            &format!("MATCH (a:Annotation {{repo: $repo}}) {ANN_RETURN}"),
            vec![("repo", Value::String(repo.clone()))],
        )?;
        let mut by_id: BTreeMap<String, Vec<Map<String, Json>>> = BTreeMap::new();
        for row in readback {
            let id = row_str(&row, "annotation_id");
            if written_set.contains(id.as_str()) {
                by_id.entry(id).or_default().push(row);
            }
        }
        for row in &file.rows {
            if skipped.contains(&row.id) {
                continue;
            }
            let Some(mut got) = by_id.remove(&row.id) else {
                return Err(bad(
                    OP,
                    format!("row {:?} reads back missing after import", row.id),
                ));
            };
            got.sort_by_key(|r| row_i64(r, "version"));
            if got.len() != row.versions.len() {
                return Err(bad(
                    OP,
                    format!(
                        "row {:?} reads back {} version(s), the export holds {}",
                        row.id,
                        got.len(),
                        row.versions.len()
                    ),
                ));
            }
            for (i, (g, want)) in got.iter().zip(row.versions.iter()).enumerate() {
                if row_str(g, "body") != want.body
                    || row_str(g, "valid_from") != want.valid_from
                    || row_str(g, "valid_to") != want.valid_to
                    || row_bool(g, "retired") != want.retired
                    || row_str(g, "kind") != row.kind
                    || row_str(g, "about") != row.about
                    || row_i64(g, "n") != row.n as i64
                    || row_str(g, "branch") != row.branch
                {
                    return Err(bad(
                        OP,
                        format!(
                            "row {:?} version {} does not read back as exported",
                            row.id,
                            i + 1
                        ),
                    ));
                }
            }
        }
        let verified = written_ids.len();
        Ok((imported, skipped, verified))
    })?;
    Ok(serde_json::json!({
        "rows": file.rows.len(),
        "versions": total_versions,
        "imported": imported,
        "skipped": skipped,
        "verified": verified,
    }))
}

/// `annotations_enrich` op: batched reads (two queries total, never one per id).
pub fn annotations_enrich(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "annotations_enrich";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let raw_ids = match params.get("canonical_ids") {
        Some(Json::Array(items)) => items.clone(),
        Some(_) => return Err(bad(OP, "canonical_ids must be a list of strings")),
        None => return Ok(serde_json::json!({"by_id": {}})),
    };
    let mut ids: Vec<String> = Vec::new();
    let mut seen = BTreeSet::new();
    for item in &raw_ids {
        let raw = item
            .as_str()
            .ok_or_else(|| bad(OP, "canonical_ids must be a list of strings"))?;
        let id = crate::canonical::normalize_canonical_id(raw).map_err(|err| err.op(OP))?;
        if seen.insert(id.clone()) {
            ids.push(id);
        }
    }
    let mut by_id: BTreeMap<String, Json> = BTreeMap::new();
    type EnrichBucket = (Vec<Json>, Vec<Json>, Vec<Json>, Vec<Json>);
    let mut buckets: BTreeMap<String, EnrichBucket> = BTreeMap::new();
    for id in &ids {
        buckets.insert(id.clone(), (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    }
    if ids.is_empty() {
        return Ok(serde_json::json!({"by_id": {}}));
    }
    let ids_value = Value::List(
        LogicalType::String,
        ids.iter().cloned().map(Value::String).collect(),
    );
    // Query 1: live annotation/comment rows for the requested about ids.
    let ann_rows = store.query(
        &format!("MATCH (a:Annotation {{repo: $repo}}) WHERE a.about IN $ids {ANN_RETURN}"),
        vec![("repo", Value::String(repo.clone())), ("ids", ids_value)],
    )?;
    let mut live_latest: Vec<Map<String, Json>> = latest_rows_by_id(ann_rows)
        .into_values()
        .filter(|row| !row_bool(row, "retired"))
        .collect();
    live_latest.sort_by(|a, b| {
        row_str(b, "valid_from")
            .cmp(&row_str(a, "valid_from"))
            .then_with(|| row_i64(b, "n").cmp(&row_i64(a, "n")))
            .then_with(|| row_str(b, "annotation_id").cmp(&row_str(a, "annotation_id")))
    });
    for row in live_latest {
        let about = row_str(&row, "about");
        let Some(bucket) = buckets.get_mut(&about) else {
            continue;
        };
        let kind = row_str(&row, "kind");
        let json = annotation_json(&row, true);
        if kind == ANNOTATION_KIND {
            let id = row_str(&row, "annotation_id");
            let n = row_i64(&row, "n");
            let body = row_str(&row, "body");
            for (line, text) in extract_open_items(&body) {
                bucket.2.push(serde_json::json!({
                    "id": id,
                    "about": about,
                    "n": n,
                    "line": line,
                    "text": text,
                }));
            }
            bucket.0.push(json);
        } else {
            bucket.1.push(json);
        }
    }
    // Query 2: recent EditEvents joined to the requested targets.
    let event_ids_value = Value::List(
        LogicalType::String,
        ids.iter().cloned().map(Value::String).collect(),
    );
    let event_rows = store.query(
        "MATCH (e:EditEvent {repo: $repo})-[:TARGETS]->(c:CodeEntity) \
         WHERE c.canonical_id IN $ids \
         RETURN c.canonical_id AS target_cid, e.event_id AS event_id, e.repo AS repo, \
         e.seq AS seq, e.session_id AS session_id, e.based_on AS based_on, \
         e.op_kind AS op_kind, e.status AS status, e.rationale AS rationale, \
         e.file_path AS file_path, e.pre_hash AS pre_hash, e.post_hash AS post_hash, \
         e.diff_patch AS diff_patch, e.recorded_at AS recorded_at, \
         e.valid_from AS valid_from, e.valid_to AS valid_to, \
         e.prev_event_id AS prev_event_id, e.prev_hash AS prev_hash, \
         e.entry_hash AS entry_hash ORDER BY e.seq DESC",
        vec![
            ("repo", Value::String(repo.clone())),
            ("ids", event_ids_value),
        ],
    )?;
    let mut per_target: BTreeMap<String, Vec<(i64, Json)>> = BTreeMap::new();
    let mut seen_event_target: BTreeSet<(String, String)> = BTreeSet::new();
    for row in &event_rows {
        let Some(target) = row.get("target_cid").and_then(Json::as_str) else {
            continue;
        };
        let event_id = row_str(row, "event_id");
        if !seen_event_target.insert((target.to_string(), event_id)) {
            continue;
        }
        let seq = row_i64(row, "seq");
        let event = event_row_to_json(row);
        per_target
            .entry(target.to_string())
            .or_default()
            .push((seq, event));
    }
    for (target, mut events) in per_target {
        events.sort_by_key(|a| std::cmp::Reverse(a.0));
        if let Some(bucket) = buckets.get_mut(&target) {
            bucket.3 = events.into_iter().take(5).map(|(_, e)| e).collect();
        }
    }
    for (id, (annotations, comments, open_items, recent_edits)) in buckets {
        let mut open_sorted = open_items;
        open_sorted.sort_by(|a, b| {
            let a_about = a.get("about").and_then(Json::as_str).unwrap_or("");
            let b_about = b.get("about").and_then(Json::as_str).unwrap_or("");
            let a_n = a.get("n").and_then(Json::as_i64).unwrap_or(0);
            let b_n = b.get("n").and_then(Json::as_i64).unwrap_or(0);
            let a_line = a.get("line").and_then(Json::as_i64).unwrap_or(0);
            let b_line = b.get("line").and_then(Json::as_i64).unwrap_or(0);
            a_about
                .cmp(b_about)
                .then(a_n.cmp(&b_n))
                .then(a_line.cmp(&b_line))
        });
        by_id.insert(
            id,
            serde_json::json!({
                "annotations": annotations,
                "comments": comments,
                "open_items": open_sorted,
                "recent_edits": recent_edits,
            }),
        );
    }
    Ok(serde_json::json!({"by_id": by_id}))
}

#[cfg(test)]
mod lint_tests {
    use super::*;

    fn ann(body: &str) -> std::result::Result<Linted, LintFault> {
        lint(ANNOTATION_KIND, body)
    }

    fn com(body: &str) -> std::result::Result<Linted, LintFault> {
        lint(COMMENT_KIND, body)
    }

    #[test]
    fn plain_bullets_pass_unrepaired() {
        let l = ann("- alpha\n- beta\n").unwrap();
        assert_eq!(l.body, "- alpha\n- beta\n");
        assert_eq!(l.open, 0);
        assert!(!l.repaired);
    }

    #[test]
    fn task_counts_and_toggle_shape() {
        let l = ann("- [ ] one\n- [x] two\n- [ ] three\n").unwrap();
        assert_eq!(l.open, 2);
        assert_eq!(l.body, "- [ ] one\n- [x] two\n- [ ] three\n");
    }

    #[test]
    fn marker_canonicalization_repairs() {
        let l = ann("* alpha\n+beta\n1) gamma\n2)delta\n").unwrap();
        assert!(l.repaired);
        assert_eq!(l.body, "- alpha\n- beta\n\n1. gamma\n2. delta\n");
    }

    #[test]
    fn trailing_whitespace_and_tabs_repair() {
        let l = ann("- alpha   \n- b\tc\n").unwrap();
        assert!(l.repaired);
        assert_eq!(l.body, "- alpha\n- b c\n");
    }

    #[test]
    fn unclosed_fence_closes() {
        let l = com("note\n```rust\nlet x = 1;\n").unwrap();
        assert!(l.repaired);
        assert_eq!(l.body, "note\n\n```rust\nlet x = 1;\n```\n");
    }

    #[test]
    fn fence_contents_are_opaque_to_repairs() {
        let l = com("```\n\t-x\n```\n").unwrap();
        assert!(l.body.contains('\t'));
    }

    #[test]
    fn ordered_list_after_text_gets_its_blank_line() {
        let l = com("intro\n1. first\n2. second\n").unwrap();
        assert!(l.repaired);
        assert_eq!(l.body, "intro\n\n1. first\n2. second\n");
        let err = ann("intro\n1. first\n2. second\n").unwrap_err();
        assert!(matches!(err, LintFault::NotAList { line: 1, .. }));
    }

    #[test]
    fn crlf_normalizes() {
        let l = ann("- a\r\n- b\r\n").unwrap();
        assert!(l.repaired);
        assert_eq!(l.body, "- a\n- b\n");
    }

    #[test]
    fn grammar_refuses_prose_with_line_and_snippet() {
        let err = ann("- ok\n\njust a paragraph\n").unwrap_err();
        match err {
            LintFault::NotAList { line, snippet } => {
                assert_eq!(line, 3);
                assert!(snippet.contains("just a paragraph"));
            }
            other => panic!("wrong fault: {other:?}"),
        }
    }

    #[test]
    fn grammar_refuses_headings_and_code() {
        assert!(matches!(
            ann("- ok\n# heading\n"),
            Err(LintFault::NotAList { line: 3, .. })
        ));
        assert!(matches!(
            ann("- ok\n```\nx\n```\n"),
            Err(LintFault::NotAList { .. })
        ));
    }

    #[test]
    fn grammar_refuses_nested_lists() {
        let err = ann("- outer\n  - inner\n").unwrap_err();
        assert!(matches!(err, LintFault::NestedList { line: 2, .. }));
    }

    #[test]
    fn quoted_list_is_not_nesting() {
        let err = ann("> - quoted\n").unwrap_err();
        assert!(matches!(err, LintFault::NotAList { .. }));
    }

    #[test]
    fn comments_take_prose_code_and_headings() {
        let l = com("# Why\n\nBecause reasons.\n\n```py\nx = 1\n```\n").unwrap();
        assert_eq!(l.open, 0);
        assert!(l.body.contains("# Why"));
        assert!(l.body.contains("```py"));
    }

    #[test]
    fn empty_refuses_both_kinds() {
        assert!(matches!(ann("   \n  \n"), Err(LintFault::Empty)));
        assert!(matches!(com(""), Err(LintFault::Empty)));
    }

    #[test]
    fn canonical_is_a_fixpoint() {
        let fixtures = [
            "- [ ] do `code` and *emph* and **strong**\n- [x] done\n",
            "- item with [link](https://example.com/x \"t\") and ![img](i.png)\n",
            "- a <b>tag</b> &amp; entity\n",
            "- hard\\n  break\n",
            "# Head\n\npara with # hash and - dash starts\n",
            "> quoted **bold**\n>\n> - quoted item\n",
            "```rust\nlet tick = \"```\";\n```\n",
            "| a | b |\n|---|---|\n| 1 | 2 |\n",
            "- 1. nested-looking text stays flat\n",
            "- [ ] \\- escaped dash, \\# hash, \\[ bracket\n",
        ];
        for (i, fixture) in fixtures.iter().enumerate() {
            for kind in [ANNOTATION_KIND, COMMENT_KIND] {
                let once = match lint(kind, fixture) {
                    Ok(l) => l,
                    Err(_) => continue,
                };
                let twice = lint(kind, &once.body).unwrap_or_else(|e| {
                    panic!("fixture {i} ({kind}) canonical form refuses: {e}");
                });
                assert_eq!(
                    once.body, twice.body,
                    "fixture {i} ({kind}) is not a fixpoint:\n{:?}\nvs\n{:?}",
                    once.body, twice.body
                );
            }
        }
    }

    #[test]
    fn split_id_shapes() {
        assert_eq!(
            split_id("annotation:a.py::g:2"),
            Some(("annotation", "a.py::g", 2))
        );
        assert_eq!(
            split_id("comment:branch:main:content:a.py:12"),
            Some(("comment", "branch:main:content:a.py", 12))
        );
        assert_eq!(split_id("commit:abc"), None);
        assert_eq!(split_id("annotation:x"), None);
        assert_eq!(split_id("annotation::1"), None);
        assert_eq!(split_id("a.py::g"), None);
    }

    #[test]
    fn scope_prefix_rules_are_exact() {
        assert!(in_scope("a.py::C", "a.py"));
        assert!(in_scope("a.py", "a.py"));
        assert!(in_scope("a.py::C.m", "a.py::C"));
        assert!(!in_scope("a.pyx::z", "a.py"));
        assert!(!in_scope("a.py::C", "a.py/"));
        assert!(in_scope("pkg/a.py", "pkg/"));
    }
}
