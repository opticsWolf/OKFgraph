# The external lane API

What an HTTP host must answer for okfgraph's `external` backends
(`backend = "external"`, `image_backend = "external"`,
`rerank_backend = "external"`). The shapes follow the OpenAI embeddings
API and the Cohere/Jina rerank API, so llama-server, TEI, vLLM and the
`embroider` plugin service all fit; this page says exactly which parts
okfgraph reads.

For a host that must not link ONNX Runtime (Brocart, D12), build with the
opt-in `http-embed` feature instead of `embed`:

```toml
okfgraph = { ..., default-features = false, features = ["server", "http-embed"] }
```

`http-embed` implies `external` and links no `ort`. The typed per-graph
selection API is `okfgraph::embed::http`: `HttpBackend::new(HttpEndpoint::new(url))`
plus optional `.with_image(...)` / `.with_rerank(...)`, then `.apply(&settings)`
for that graph (the hosting process supplies the bearer token through the
environment variable named by `.token_env(...)`). Omitting `with_image` or
`with_rerank` sets that lane's backend to `"none"` (disabled), so first use
fails with `CONFIG_INVALID` naming `{lane, model}` rather than falling back to
an in-process engine or captions. `apply` leaves the base
settings' `db_path`, `bundle_root`, `model_id`, `embedding_dim`,
`image_model_id` and `rerank_model_id` in place; set `rerank_model_id` to the
model id the rerank host serves before applying. The same selection can be
written as the flat `Settings` fields above. `Settings.batch_size` (default
32) is the embedding batch size, `Settings.http_timeout_ms` (default
`120000` ms) / `HttpBackend::with_timeout` sets the HTTP request timeout for
all external lanes, and `Settings.http_concurrency` (`1..=16`, default `4`) /
`HttpBackend::with_concurrency` bounds concurrent text and image batch requests
(also overridable through `open_with_options` in Rust).

Open the graph with those returned settings (`Router::open(&configured)`) and
the router uses the HTTP lanes everywhere: `search` embeds its query without
a caller-supplied `query_vector`, `ingest` / `import_*` / `update` embed
documents and images, `reembed` re-encodes concepts, chunks and (with
`images=reembed`) vision rows, and `cross_rerank` (`rank="cross"` on concepts
or `rerank=true` on chunks) scores over `POST /v1/rerank`. The same space-pin
checks apply on every path: search and `embed` validate the graph's text pin
before asking the host for a vector, ingest pins or refuses with
`SPACE_PIN_MISMATCH`, and the image lane refuses a host whose declared
`text_partner` is not the graph's text model (`IMAGE_PIN_MISMATCH`) before
uploading any image. A graph pinned to another vector space is refused before
the first embedding request.

Each lane's endpoint must point at a host (or embroider scoped
`/views/<handle>/v1` view) that serves that lane's model: `GET /v1/models` is
read for the first `engine: "embroider"` row, so use separate hosts or scoped
views when one embroider process serves text, vision and rerank models.
Opening the graph does not open the image or rerank lane: each is resolved
lazily on first use. If the host there has no image model or reranker, that
call fails with `CONFIG_INVALID` naming the lane and configured model (also in
the error's `lane` and `model` fields) instead of failing `Router::open`, and
no embedding or rerank request is sent; the text lane keeps its space-pin
check as before.

Batching and base64 vectors: text and image embedding requests ask for
`encoding_format: "base64"` (little-endian f32 bytes); a host that answers
plain JSON float arrays is accepted and the client falls back to JSON arrays
for subsequent batches. `embroider` 0.2.0 implements `encoding_format: "base64"`
on `/v1/embeddings` and `/v1/images/embeddings` (standard base64 of
little-endian f32 bytes in `data[].embedding`); older 0.1.0 builds ignore the
field and return JSON float arrays, which okfgraph still accepts. Rows in
`data[]` may arrive out of order when they carry `index`; okfgraph orders them
by `index` and rejects missing, duplicate or out-of-range indexes. Non-finite
decoded values (`NaN`, `±Inf`) are refused.

## Endpoints and auth

`endpoint_url`, `image_endpoint_url` and `rerank_endpoint_url` may be
given with or without a route: a trailing `/embeddings`,
`/images/embeddings` or `/rerank` is stripped, and `/v1` is added when
missing. So `http://host:8080`, `http://host:8080/v1` and
`http://host:8080/v1/embeddings` all name the same host.

| Route | Used by |
| --- | --- |
| `GET  /v1/models` | identity probe (`embed_identity = "auto"`, the image lane, `rerank_identity`) |
| `POST /v1/embeddings` | text embeddings |
| `POST /v1/images/embeddings` | image embeddings |
| `POST /v1/rerank` | rerank (standard dialect) |
| `POST /rerank` | rerank (TEI dialect, tried when the standard one fails) |
| `POST /tokenize` | exact token counts (`embed_counter` / `rerank_count = "server-tokenize"`) |

With a scoped view endpoint (`/views/<handle>/v1`), `/tokenize` and the TEI
`/rerank` sit at the view root (`/views/<handle>/tokenize` and
`/views/<handle>/rerank`); on a host-root endpoint they sit at `/tokenize`
and `/rerank` (not under `/v1`).

When `api_key_env`, `image_api_key_env` (or `rerank_api_key_env`) names an
environment variable, every request for that lane carries
`Authorization: Bearer <its value>`. An empty or whitespace-only value is
refused like a missing one. The key itself never appears in settings, logs or
errors.

## Identity: `GET /v1/models`

okfgraph reads `data[]` and takes the row whose `engine` is
`"embroider"` (the `embroider` plugin service). Its
fields pin the embed space; this is what such a host publishes for
EmbeddingGemma 2 at 512 dims (embroider's `docs/serve.md`):

```json
{"data": [{
  "id": "google/embeddinggemma-2", "object": "model", "kind": "embed",
  "engine": "embroider", "engine_version": "0.16.0", "contract": "0.15",
  "revision": "<snapshot sha>", "device": "cpu", "precision": "fp32",
  "max_length": 8192, "family": "embeddinggemma-2",
  "dim": 512, "native_dim": 768, "ladder": [128, 256, 512, 768],
  "tuning": "text_embed",
  "space": "embroider/google/embeddinggemma-2@<sha>:fp32:512:8192:text_embed:v1"
}]}
```

A vision row (`kind = "vision"`, e.g. `google/embeddinggemma-2-vision`)
adds `text_partner` and `text_partner_space`.

- A host that answers 404, 405, 501 or non-JSON here is a plain
  OpenAI-style host: okfgraph keeps the declared settings
  (`embed_family`, `embedding_dim`, `embed_max_tokens`, …).
- HTTP `429`, `502`, `503` or `504`, or an unreachable host, is
  `EXTERNAL_UNAVAILABLE` (transient, retried on the next call); any other
  refusal is `CONFIG_INVALID`.
- The image lane needs the identity row (`kind = "vision"`, with
  `text_partner` / `text_partner_space` naming the text model its vectors
  live beside); the lane is resolved lazily on first use and a host without
  one fails that call with `CONFIG_INVALID` (or `IMAGE_PIN_MISMATCH` when the
  partner or space pins disagree).

The `space` string is what the graph pins (see `/health` → `pins`). A
host whose space differs from the graph's is refused with
`SPACE_PIN_MISMATCH` naming both the graph pin and the session's reported
space, before any embedding request is sent.

A host without an identity row (llama-server, TEI, vLLM) is a *declared*
host. okfgraph gives it the space `declared/<embed_family>@<model_id>:<dim>`,
e.g. `declared/embeddinggemma-2@google/embeddinggemma-2:512`. That space
never equals an embroider one, so a graph embedded by embroider refuses a
declared host and the reverse (`SPACE_PIN_MISMATCH`, `differs: "host"`),
even with the same model id and width: a GGUF and the ONNX export are not
the same vectors. `okf reembed` moves a graph from one to the other.
Within plain declared hosts (TEI, vLLM) the pin covers family, model id and
width only, so serving other weights under the same names is not caught.
Keep one graph per model file.

### GGUF hosts (llama.cpp)

llama-server answers `GET /v1/models` with a `meta` object per model, and
okfgraph uses it to pin the model file itself. The space is
`gguf/<stem>+p<6hex>:<dim>`, for example
`gguf/jina-v5-text-nano-f16+p2514fb:768`:

- `<stem>` is the row's `id` without its folder and `.gguf` (the file
  name, or the `--alias`); a `:` becomes `-`.
- `<6hex>` is the first 6 hex digits of SHA-256 over the UTF-8 text
  `okf-gguf-pin:v1\n` followed by one `key=value\n` line for each of
  `n_vocab`, `n_ctx_train`, `n_embd`, `n_params`, `size` and `ftype`, in
  that order. Numbers are written as JSON writes them. `ftype` is empty
  when the host omits it; a row missing any other field is not used.
- `<dim>` is `embedding_dim`.

So another quantization (another `size` and `ftype`) or another model under
the same file name gets another space and is refused (`differs: "space"`).
A renamed file is refused too: the stem is part of the pin. A gguf space is
its own kind of host, so it never matches an embroider or a plain declared
space (`differs: "host"`).

When the host lists several models, okfgraph uses the one whose `id` or
alias equals `model_id`; with none, it falls back to the declared space.
`embed_family`, `embed_prefixes` and the width are still declared, and a
known family whose native width is not the GGUF's `n_embd` (or an
`embedding_dim` above it) is `CONFIG_INVALID`.

Pooling is a server flag (`--pooling`) that `/v1/models` does not report,
so the pin cannot see it. Keep it fixed per graph.

A graph a llama.cpp host filled under 0.17.0 carries
`declared/<family>@<model_id>:<dim>`. The same host accepts that pin, and
the graph's next write replaces it with the gguf space; no re-embed is
needed.

A declared or GGUF text host also turns the vision route off: image vectors
live in an embroider text space its queries cannot reach, so images are
ingested on captions.

For a declared host, `embed_family` names a family okfgraph knows
(`okfgraph::meta::models::external_families()`), or you declare
`embed_prefixes` and the width yourself. `embed_prefixes = "<family>"`
applies the family's prefixes:

| family | native | ladder | query prefix | document prefix |
|---|---|---|---|---|
| `embeddinggemma-2` | 768 | 128, 256, 512, 768 | `task: search result \| query: ` | `title: none \| text: ` |
| `nomic-v1.5` | 768 | 64, 128, 256, 512, 768 | `search_query: ` | `search_document: ` |

EmbeddingGemma 2 on llama.cpp (text only; mean pooling):

```sh
llama-server -hf ggml-org/embeddinggemma-2-GGUF:BF16 --embeddings --pooling mean
```

```toml
[embedding]
backend = "external"
endpoint_url = "http://127.0.0.1:8080"
model_id = "google/embeddinggemma-2"
embed_family = "embeddinggemma-2"
embed_prefixes = "embeddinggemma-2"
embedding_dim = 512
```

## Text embeddings: `POST /v1/embeddings`

Request:

```json
{"model": "<id>", "input": ["search_query: fox", "..."],
 "task": "query", "dimensions": 256}
```

- `input` is a batch of strings, already prefixed per `embed_prefixes`
  (or the family's defaults).
- `task` is sent only to hosts that published an identity.
- `dimensions` is sent only for a Matryoshka truncation (`embedding_dim`
  below the model's native width). A host that ignores it is fine:
  okfgraph truncates and renormalises the full vector itself.

Response: `data[]` with one `embedding` per input, in input order. Each
`embedding` is an array of numbers, or a base64 string when
`encoding_format: "base64"` is honoured; rows may carry `index` and are
reordered by it when present (missing, duplicate or out-of-range indexes are
rejected). Non-finite values are refused. Any other count is an error.

## Image embeddings: `POST /v1/images/embeddings`

Request: `{"model": "<id>", "image": ["<base64>", ...]}` (standard
base64 of the file bytes). Response: as for text, one `data[].embedding`
per image.

## Rerank

Standard dialect, `POST /v1/rerank`:

```json
{"model": "<id>", "query": "...", "documents": ["...", "..."], "top_n": 2}
```

Response: `results[]` of `{index, relevance_score}` (`score` is accepted
too), one per document; each index exactly once.

TEI dialect, `POST /rerank`: `{"query": "...", "texts": [...],
"truncate": true}`, answered by a bare array (or `results[]`) of the same
rows. The first dialect that works is kept for the session.

## Token counts: `POST /tokenize`

Request: `{"content": "<text>"}`. Response: `{"count": N}` or
`{"tokens": [...]}` (its length is the count). Used only when the counter
is `server-tokenize`; `gguf-meta`, `declared` and `heuristic` need no
route.

## Errors

A non-2xx answer becomes `<url> refused <status>: <detail>`, where the
detail is the first 400 characters of the response body (the status text
when the body is empty). Unreachable hosts are `EXTERNAL_UNAVAILABLE`.
A rerank or image lane whose host becomes transiently unreachable returns
`EXTERNAL_UNAVAILABLE` and retries on the next call (so an `embroider` restart
or brief network blip does not permanently disable the lane). Permanent
configuration or pin failures (`CONFIG_INVALID`, `IMAGE_PIN_MISMATCH`) remain
cached for the session, and non-transport rerank refusals still switch the
rerank lane off for the session.
