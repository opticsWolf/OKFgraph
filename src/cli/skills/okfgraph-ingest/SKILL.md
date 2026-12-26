---
name: okfgraph-ingest
description: >
  Feeding the OKFgraph knowledge graph: what to store, which ingest kind
  to use (md, pdf, thoughts, bib, image), converter modes, and topic discipline. Use
  whenever persisting project knowledge — decisions, docs, papers,
  bibliographies, images, or reasoning — through MCP (ingest) or CLI (okf ingest). Complements the
  okfgraph-mcp and okfgraph-cli skills, which cover finding knowledge.
---

# OKFgraph skill (ingest)

The graph compounds only if sessions deposit what they learn. Feed it
early, feed it structured.

## What to store, and as what

| Situation | Kind | Notes |
|---|---|---|
| Decision, insight, or reasoning from this session | `thoughts` | Cheapest, highest value. Always set `topic`. |
| Existing markdown (docs, notes, ADRs) | `md` | One file per call; bulk dirs via `okf import`. |
| Papers, reports, scans | `pdf` (`--pdf-path` also takes Office: docx/xlsx/pptx, legacy doc/xls/ppt — bobine dispatches on extension; on the CLI also a folder or `*.pdf` pattern) | See converter modes below. |
| Bibliography file | `bib` | One `reference` concept per `@entry` as `refs/<key>` (stable IDs — re-ingesting the same file upserts); malformed entries are reported, never fatal. |
| A standalone image (diagram, screenshot, chart) | `image` | One small concept per file, body `![caption](okf-asset://<hash>)`; the bytes are copied into the bundle's `_assets` store, so the same image twice (or a document referencing it) is one shared row. |
| Whole bundle directory changed | `okf import` (CLI) | Delta-aware: only changed files re-embed. |

Rule of thumb: thoughts > md > pdf. Reasoning you already hold beats
re-extracting it from files.

## MCP: `ingest`

- `kind="thoughts"`: `thoughts` + `topic` (both required). **A thought
  lives in the graph only, no file: that is the default and the normal
  case.** Topic scheme per
  project, e.g. `auth-refactor`, `api-design` — consistency makes search work.
  Generated IDs are namespaced `thoughts/<topic>/<ts>_<id>` (virtual — no
  file needed, exports land there later); explicit `concept_id` may use
  `/` namespaces the same way. Optional `title` / `description`: with no
  title the first sentence becomes it (≤ 72 chars; ` (2)`, ` (3)` on a
  clash in the topic), so `[[that title]]` links reach the thought. An
  explicit title that clashes in its topic is refused (`BAD_VALUE` names
  the existing id).
- **Link every thought.** A thought with no links is invisible to
  `traverse` and loses out under `rank="hub"` / `"ppr"`. Two ways, use
  both:
  - In the text, write `[[Title]]` (or `[[concept/id]]`) for each concept
    you reason about, e.g. "`[[Delta detection]]` re-embeds too much".
    Body links are ordinary `mention` links.
  - Pass `related=[ids]` for the concepts the thought is about, and for
    earlier thoughts it builds on. They become typed `related` links
    (`link_kinds=["related"]` to follow only these). Ids, bundle paths
    and titles resolve; misses come back in `unresolved_related` and are
    linked automatically once the target exists.
  Search first to get the ids; don't invent them.
- **A thought as a file (only when the user asks for one):**
  `folder="decisions/perf"` writes it to `<folder>/<title>.md` in the
  bundle and imports that file, in the same call (an untitled thought
  gets a timestamp name). `"@alias/dir"` targets another root.
  Not together with `concept_id`; the same title in the same folder
  updates that file.
- `kind="md"`: `md_path` (+ optional `concept_id`, `title`, `description`,
  `tags`, `mode`).
- `kind="bib"`: `bib_path` (+ optional `tags`, applied to every entry).
  IDs are `refs/<key>`; `data` → `{concept_ids, entry_count,
  skipped_entries}`.
- `kind="image"`: `image_path` — one png/jpeg/gif/webp file, or a directory
  of them (no recursion; anything else in it is listed in `skipped`). By
  content, not extension: a text file named `.png` is `BAD_VALUE`. ID is
  `images/<slug of the file stem>` (or `<folder>/<slug>`, or `concept_id`);
  `title` defaults to the file stem, `type` to `image`. The bytes are copied
  into `<bundle_root>/_assets/<content hash>.<ext>` and the body references
  them as `![caption](okf-asset://<id>)` — the normal import pipeline writes
  the row, so re-ingesting is idempotent and no re-encode happens. `data` →
  `{concept_id, asset_id, file_name, mime_type, route, image_count,
  chunk_count, title, type, tags, asset_path}`; a directory → `{images,
  skipped}` and refuses `concept_id`/`title`/`caption` (nothing there can be
  per-file). `mode=text` captions the row; `omni` uses the vision lane when
  it is paired with the text model. `materialize=true` also writes
  `<concept_id>.md` under the bundle root.
- `kind="pdf"`: `pdf_path` (+ `routing_mode`, `extract_images`, `render_dpi`,
  `min_figure_area_pts`, `append_unreferenced_images`, `mode`),
  one file per call — folders and patterns are CLI-only, so for many files
  suggest `okf ingest --kind pdf --pdf-path DIR` to the user. A file bobine can't convert is `CONVERSION_FAILED` (that file only:
  tell the user, move on), not a bug to retry. Check `data.report` and
  `warnings` for degraded runs (`partial_success`, `model_fallback`,
  `missing_figure`).
- Omitted `mode` follows the configured `[import] mode` (default `text`).
- `data` per kind: md → `{concept_id, title, chunk_count, image_count,
  skipped_image_count, lint_issues, ...}`; thoughts → `{concept_id, topic, chunk_count, ...}`;
  pdf → `{concept_ids, page_count, md_path, image_dir, report}`;
  bib → `{concept_ids, entry_count, skipped_entries}`; image →
  `{concept_id, asset_id, route, image_count, ...}` (a directory → `{images,
  skipped}`). Params that
  belong to another kind are refused, not ignored.
- md ingest never modifies `md_path`: `lint_issues` (`fixable_count`,
  `unfixable_count`, `error_count`) is a report only. `image_count` counts
  real `![alt](src)` images resolved inside the bundle root (or remote);
  pictures skipped because they lie outside the bundle root, are missing, or
  use an unsupported path (`C:/...`, `file:...`) increment
  `skipped_image_count` and emit one warning each (copy external pictures into
  the bundle root before importing if you want them stored).
- Ingest is not content-idempotent: ingesting the same reasoning under a
  new id mints a new concept. Exception: `kind="bib"` re-imports upsert
  by stable `refs/<key>` IDs — the same file twice is a refresh, not
  a dupe. Wrongly imported? CLI `okf delete ID`
  soft-deletes it (24 h recover window); file-backed concepts must have
  their source removed + `import --all --prune-missing` first (the graph
  never drifts from the bundle).

## CLI: `okf ingest`

- `--kind thoughts --thoughts TEXT --topic TOPIC [--title T] [--tags a,b]
  [--related ID ...] [--folder DIR]` — the last output line is the minted
  id; `--related` is repeatable; `--folder` writes `DIR/<title>.md`
- `okf retitle-thoughts [--topic T] [--apply]` — give thoughts still titled
  `Thought: <topic>` (pre-0.10.3) their first-sentence title; dry run
  unless `--apply`; CLI-only
- `--kind md --md-path F [--concept-id ID] [--title T] [--tags a,b]`
- `--kind bib --bib-path F [--tags a,b]` — one `refs/<key>` concept per entry
- `--kind image --image-path F|DIR [--caption TEXT] [--concept-id ID]
  [--folder DIR] [--materialize]` — one concept per image; the same image
  twice is a refresh, not a dupe
- `--kind pdf --pdf-path F|DIR|PATTERN [...] [--routing-mode ...]
  [--render-dpi DPI] [--min-figure-area-pts PTS]
  [--no-append-unreferenced-images]` — auto-imports by
  default; `--no-auto-import` converts only (next to the source, or
  `--output-dir DIR`), then `okf import --all --bundle-path DIR`. Several
  files run in one process on one loaded model **and one warm converter**
  (0.14.1: bobine's layout/OCR sessions open once; a failed file is
  reported, the rest continue): prefer one call over a loop.
  `--pdf-device auto|cpu|cuda`, `--pdf-precision auto|fp32|fp16|int8`,
  `--pdf-render-dpi`, `--pdf-min-figure-area-pts`, and
  `--no-pdf-append-unreferenced-images` configure the converter globally.
  A folder expands to the convertible files directly inside it (no
  recursion) and `*`/`?` patterns expand in-process — PowerShell does not
  glob for programs, so `--pdf-path 'papers/*.pdf'` works there (0.14.2).
  Word's `~$…` owner files and hidden files are skipped, a file reached
  twice converts once, `[` is literal, and a folder or pattern with no
  matches is `FILE_NOT_FOUND`. For subfolders, pass each folder.
  Bulk markdown (`.md`/`.markdown`/`.txt`): `okf import --all [--bundle-path DIR]`
  (`--prune-missing` drops concepts whose files vanished from disk).
- `--json` prints the same `data` as the MCP tool inside the envelope.

## Namespaced IDs (multi-root graphs)

- A file inside a named root (TOML `[[roots]]` or `--root ALIAS=PATH`,
  repeatable — the primary root is `bundle_root`) mints
  `@alias/rel` instead of the bare id — same stem in two roots no longer
  collides. Omit `--concept-id` to get the resolved id; an explicit
  `--concept-id` always wins.
- PDF auto-imports mint `@pdf-<hash>/...` page ids (stable per source).
- Link across roots with `[[alias/Name]]` (or the exact `[[@alias/Name]]`).

## Converter modes (pdf/office)

`routing_mode` controls when the converter spends ONNX compute. One warm
converter serves a batch, a host keeps it until `pdf_idle_seconds` (default
300; `0` = release after each conversion) and `okf doctor` reports it as the
informational `pdf_converter` line:

- `never` — fast path, text extraction only. Default choice for text PDFs.
- `auto` — ONNX only where the fast path looks insufficient.
- `surgical` / `always` — force heavy passes (scans, complex layouts, tables).

`extract_images=false` skips embedded images (pure-text import). Image
*embedding* depth is separate: `mode=text` (captions) or
`optional`/`omni` (image-content via the vision model paired with the
graph's text model — gemma-2 or text-nano graphs; a GGUF text graph keeps
captions). Converted markdown is
mordant-linted and temp dirs are cleaned automatically.

## Conventions

- Bundle files are source of truth: edit markdown, re-import — never try
  to "edit the graph."
- `[[Wikilinks]]` resolve by name (`id` → `aliases` → `title` → filename),
  so vault notes survive file moves. Ambiguous names never resolve — keep
  titles/`aliases` unique. `aliases: [...]` and `id:` frontmatter are
  honoured (exported back losslessly; `export --flavor obsidian` writes
  `[[Title]]` links with no index files).
- `md_path` in pdf results is transient (temp dir); the content lives in
  the graph — verify with `search`, not by reading the path.
- Verify every ingest: search for something only the new content contains.
- Frontmatter (`title`, `type`, `tags`) on md files beats post-hoc overrides.
