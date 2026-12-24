---
name: okfgraph-mcp
description: >
  Ladybug-backed knowledge graph with local semantic search (default
  engine: EmbeddingGemma 2), via 11 MCP tools — the read/ingest lane
  (search, read, traverse, ingest, export_bundle, export_concept,
  list_images, get_image) plus the write tools (update, supersede,
  delete). Use when the task needs persistent project
  knowledge and okf-mcp is wired: search past decisions and docs,
  navigate concept relationships, read stored documents, or persist new
  knowledge. Prefers graph lookup over re-deriving context the project
  already recorded. For shell-only environments without MCP, use the
  okfgraph-cli skill instead.
---

# OKFgraph skill (MCP)

OKFgraph is a persistent knowledge graph: markdown concepts with semantic
(vector) + keyword (FTS) search and graph traversal, exposed as 11 MCP
tools (8 read/ingest + 3 write).

## Setup (once per project)

1. The harness wires `okf-mcp` with a stable database: `--db-path`,
   `OKFGRAPH_DB_PATH`, or `[database] db_path` in an `okfgraph.toml` in
   the server's CWD. The server refuses to boot (`CONFIG_INVALID`, exit 2)
   when none is set — a temp default would mean an empty graph every
   session. `--bundle-root` is optional (default: `<home>/bundle` for a
   DB inside a `.okfgraph` home such as `<root>/.okfgraph/okfgraph.db`,
   else the DB's parent dir);
   `--root ALIAS=PATH` (repeatable) joins extra named roots.
2. The first boot creates the schema; no init call needed (a graph
   created this way warns while it is empty — see Results). Bulk
   (re)import of a bundle tree is CLI/Python only (`okf import --all`);
   `ingest` adds one file or thought at a time.
3. `ingest`, `export_bundle` and `export_concept` write: they need
   harness approval unless pre-approved. On a detached graph
   (`okf detach`) everything serves, but `ingest` refuses (`DETACHED`).
4. Verify: `search` anything. An empty graph returns `data: []`; on a
   brand-new setup that comes with the "graph created at … still empty"
   warning, which is expected. On a project that should already have
   knowledge, the same warning means the path is wrong.

## Which tool when

| Need | Tool |
|---|---|
| Open-ended question over stored knowledge | `search` |
| Cold / deterministic topic search (no model load) | `search` rank="ppr" |
| Exact passage inside long documents | `search` target="chunks" |
| Exact words only, or no model available | `search` retrieval="keyword" ("vector" = meaning only) |
| Answer + supporting graph neighborhood | `search` target="chunks", expand=true |
| Importance-ranked chunk hits | `search` target="chunks", hub_rerank=true |
| Search one neighbourhood (e.g. the notes around a design doc) | `search` near_id=ID, hops=1–3 (default 2) |
| Next page of results | `search` same args, offset=limit (pages are exact within the first 25 results) |
| Prefer recent knowledge (latest decision, current state) | `search` recency=30 (half-life in days; recency_weight 0–1, default 0.3) |
| A result you expect is missing (vector near miss) | `search` efs=400 (16–1000; wider index search, slower) |
| Same passage keeps showing up from several documents | `search` target="chunks", dedupe=true (dropped copies listed in `collapsed`) |
| Most precise order for a hard question (slower) | `search` target="chunks", rerank=true, or rank="cross" for concepts (a cross-encoder rereads the top hits; `cross_score` is a raw logit) |
| Only a time range | `search` since="2026-01-01", until=... (authored date, else last change) |
| Image assets | `search` target="images"; `list_images` concept_id; `get_image` asset_id |
| Full text / chunks / rebuilt doc of one concept | `read` include="body"\|"chunks"\|"document" |
| Same, capped to a token budget (PPR-ranked neighbours) | `read` max_tokens=N |
| Links + ancestry + siblings | `read` include="context" |
| Follow links | `traverse` start_id, relationship="LINKS_TO", depth 1–3 (the default is CONTAINS: what a directory holds) |
| How two concepts connect | `traverse` start_id, target |
| Browse a directory | `traverse` (empty start_id = root) |
| Store markdown / PDF / reasoning / bibliography / an image | `ingest` kind="md"\|"pdf"\|"thoughts"\|"bib"\|"image" (okfgraph-ingest skill) |
| Export | `export_bundle` output_dir (+ filters, flavor); `export_concept` concept_id, output_dir |
| Edit knowledge in place | `update` concept_id (+ title/description/type/tags/add_tags/remove_tags) — pre-approved or harness-gated |
| Retire a superseded decision | `supersede` old_id, new_id (typed supersedes link + 'superseded' tag; both markdown files rewritten) |
| Remove a wrongly persisted item | `delete` concept_id — soft-delete (24 h recoverable via CLI `okf deleted-recover`; refuses file-backed concepts while their source exists) |

## Results and errors

- Every tool returns the envelope `{ok, op, data, warnings, error}` as
  JSON text. Read `data`; `warnings` carries non-fatal notes.
- **"graph created at … and is still empty" in `warnings`** (0.14.2) means
  the server created the database on this boot: the path it opened was new.
  It rides on every result, failures included. If the user expected
  existing knowledge, stop and tell them the path it names; don't ingest
  until `OKFGRAPH_DB_PATH` / `--db-path` is checked — writing into the
  wrong graph is how knowledge ends up split. The warning stops for good
  at the first concept.
- Failures set `isError: true` and carry the error envelope:
  `error: {code, message, fields, remedy}`. Act on `remedy`:
  `UNKNOWN_CONCEPT` → search first to find IDs; `BAD_VALUE` names the
  offending param in `fields`; `SEARCH_UNAVAILABLE` → the vector/FTS
  extensions failed to load (graph reads still work);
  `EXTERNAL_UNAVAILABLE` → a model host named in `fields` is down (tell
  the user; reads and `rank="ppr"` search still work);
  `CONVERSION_FAILED` → `ingest` kind="pdf" could not convert that one file
  (tell the user, don't retry).
- The server holds the database for its lifetime: a shell `okf` on the
  same db fails with `DB_LOCKED`, so query through these tools instead.
- Params a path ignores are refused, never silently dropped:
  `context_hops` needs `expand`; `hub_weight` needs rank="hub" or
  `hub_rerank`; filters (`concept_type`, `tags`, `parent_id`, `near_id`)
  and `offset`/`recency` apply to concepts and plain chunk search only;
  `hops` needs `near_id`; `recency_weight` needs `recency`; target="images" takes only
  `query`/`limit`; `rank` is concepts-only. `hub_rerank` wins over
  `expand`. `rerank` is for chunks (plain or `hub_rerank`); concepts use
  rank="cross"; neither combines with `recency`. `efs` is not for
  rank="ppr", images, `expand`, `near_id` or retrieval="keyword".
  `retrieval` is not for rank="ppr"; images take only "vector". `dedupe` is for chunks
  (plain or `hub_rerank`) only.

## Conventions

- `search` returns ids; drill in with `read`, pivot with `traverse`.
  Chunk hits carry `parent_doc_id`, so pivots rarely need re-search.
- rank="ppr" answers from the link graph alone (lexical seeds → graph
  walk): use it when the embedder is cold, results must be
  deterministic, or the query names topics rather than phrases. Other
  searches and `ingest` load the ONNX model (~30s once per server).
- Model, precision, dimension and vector space are pinned per graph at
  creation; reopening adopts them (defaults: embeddinggemma-2, 512 dims,
  device/precision auto). A server whose model landed elsewhere (another
  snapshot or precision) refuses with `SPACE_PIN_MISMATCH`. Changing the
  model is CLI-side: `okf reembed` (a new dimension needs a fresh
  rebuild).
- To persist knowledge, follow the okfgraph-ingest skill.
