> **Historical (Python 0.15).** This document records the old implementation.
> The shipped 0.18.0 documentation is indexed in [docs/README.md](README.md);
> start with [rust-architecture.md](rust-architecture.md) and
> [quickref.md](quickref.md).

# Compatibility notes

## HTTP owner and 0.18 tokens

0.18's `okf serve` wants the bearer token from `<db>.serve.token` on every
route but `GET /health`, `/mcp` included. A 0.17 client (`OkfClient::at`,
`OpHttpClient::new(url)`, Python `OKFClient(url)`) sends no token and gets 401
`AUTH_REQUIRED` on every op; it cannot read the token file. Three ways to keep
such a client working: give it the token (`with_token`, Python `token=`,
`OKFGRAPH_TOKEN`), let a 0.18 client find it (`OkfClient::connect`,
`okfgraph.connect`, `okf`, `okf-mcp --connect`), or start the owner with
`--no-auth`. The same owner binds loopback only and answers 421
`HOST_REFUSED` to a non-loopback `Host`, so a service that reached it through
another address needs `--allow-remote`. Ops, envelopes and job views are
otherwise unchanged; 0.18 only adds the `AUTH_REQUIRED`, `HOST_REFUSED` and
`JOB_IN_PROGRESS` codes and the `progress`/`cancellable` job fields.

## Image fusion identity and okfgraph 0.15.0

The W3 fusion pin needs `GemmaVision.text_space` from embroider
**0.15.1**. The dependency floor is therefore
`embroider>=0.15.1,<0.16`; 0.15.0 predates the fusion-space
identity and cannot verify that text and image precision match.

## int8-pinned graphs and okfgraph 0.14.2

Checked **2026-11-16**; full record in
[`eg2-int8-gates.md`](eg2-int8-gates.md).

okfgraph 0.14.2 predates the `int8: 8` precision code. Opening a new
int8-pinned graph with it and requesting `fp32` does **not** silently
adopt the graph: the encoder lands fp32, and the space pin refuses the
mismatch with

```
StateError: graph vectors live in another space than this session's
(pinned ... precision=int8, landed fp32).
Vectors from different spaces must never mix.
```

No version/schema floor is needed for this path. The protection is the
space pin, not the old codec; new graphs always write one, and current
builds fail closed on an unknown stored code.

Do not serve int8 graphs to older clients that predate the space pin.
