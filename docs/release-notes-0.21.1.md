# OKFgraph 0.21.1 release notes

## Summary

0.21.1 is a patch release on top of 0.21.0. There is **no public API, router
op, CLI verb, MCP tool, setting, schema or server behavior change**: schema
stays v12, `okf-ops/1` keeps the same 85 graph ops plus session mode, and
`okf serve --mode session` and `canette` are unchanged.

The release moves the `mordant` pin and refreshes the current documentation
and website version.

The 0.21.0 notes remain in
[`release-notes-0.21.0.md`](release-notes-0.21.0.md).

## Changed

- **mordant 0.12.0 → 0.13.0.** The crate is pinned `mordant = "=0.13.0"` with
  the same explicit engine feature set (`default-features = false` plus
  `std`, `html-entities`, `chunker`, `linter`, `meta`, `math`, `footnotes`
  and `emoji`). 0.13.0 adds `highlighter::register_syntect_theme` and
  `diagram::render_mermaid_svg` and routes server/hybrid diagram rendering
  through the panic-safe SVG helper. Existing Rust signatures and Python APIs
  are unchanged; OKFgraph's chunker, linter and parser paths were already
  unaffected, so Markdown chunk offsets and lint output do not move.
- **Version and docs.** Crate, Python binding and PDF addon are `0.21.1`;
  README, quick reference, Rust architecture, migration guide and the website
  carry the patch release and the mordant pin.

## Compatibility

- v10, v11 and v12 databases are unchanged; no migration is needed from
  0.21.0.
- Public Python imports, `OKFRouter`/`OKFClient` methods, models, errors,
  settings constants, console scripts and module entry shims are unchanged.
- One `okfgraph` wheel still carries the facade, the Rust core and the bundled
  PDF/Office plugin. `cpu`/`gpu` still select ONNX Runtime; `pdf` remains a
  no-op alias.

## Verification

- `cargo test --lib markdown::` — 10 passed.
- `cargo test --lib converters::` — 24 passed.
- `cargo clippy --all-targets --features server,client -- -D warnings`,
  `cargo fmt --all -- --check` and `cargo check --workspace
  --no-default-features` pass.

## Upgrade

```bash
pip install --upgrade "okfgraph[cpu,pdf]"   # or [gpu,pdf]
```

No reindex, re-embed or graph migration is required when upgrading from
0.21.0.
