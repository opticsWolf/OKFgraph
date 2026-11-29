# The external lane API

What an HTTP host must answer for okfgraph's `external` backends
(`backend = "external"`, `image_backend = "external"`,
`rerank_backend = "external"`). The shapes follow the OpenAI embeddings
API and the Cohere/Jina rerank API, so llama-server, TEI, vLLM and
`python -m embroider.serve` all fit; this page says exactly which parts
okfgraph reads.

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

`/tokenize` and the TEI `/rerank` sit at the host root, not under `/v1`.

When `api_key_env` (or `rerank_api_key_env`) names an environment
variable, every request carries `Authorization: Bearer <its value>`. The
key itself never appears in settings, logs or errors.

## Identity: `GET /v1/models`

okfgraph reads `data[]` and takes the row whose `engine` is
`"embroider"` (`python -m embroider.serve`, or `silk-onnx-serve`). Its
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
- Any other refusal is `CONFIG_INVALID`; an unreachable host is
  `EXTERNAL_UNAVAILABLE`.
- The image lane needs the identity row (`kind = "vision"`, with
  `text_partner` / `text_partner_space` naming the text model its vectors
  live beside); a host without one is refused at boot.

The `space` string is what the graph pins (see `/health` → `pins`). A
host whose space differs from the graph's is refused with
`SPACE_PIN_MISMATCH`.

A host without an identity row (llama-server, TEI, vLLM) has no space:
the graph pins only the model id and `embedding_dim`, so serving another
GGUF of the same name and width is not caught. Keep one graph per model
file. For such a host, `embed_family` names a family okfgraph knows
(`okfgraph::meta::models::external_families()`; today only `nomic-v1.5`,
the GGUF reference model the external lane was built and measured
against), or you declare `embed_prefixes` and the width yourself.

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

Response: `data[]` with one `embedding` (array of numbers) per input, in
input order. Any other count is an error.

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
A rerank or image lane whose host goes away is switched off for the
session and reported, not retried on every call.
