//! OKFgraph Rust core.
//!
//! The Python binding in `bindings/python` is a thin adapter over this crate.
//! All graph, retrieval, ingest, and serialization logic belongs here.
//!
//! `OkfError` is a intentionally value-like public error (code/message/fields/
//! remedy/data); boxing it would hurt every call site for a lint-only win.
#![allow(clippy::result_large_err)]

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const SCHEMA_VERSION: u16 = 12;

pub fn version() -> &'static str {
    VERSION
}

pub fn schema_version() -> u16 {
    SCHEMA_VERSION
}

// `meta`: always compiled. Settings, model and space-pin metadata, the
// op vocabulary, errors, markdown and ranking helpers.
pub mod canonical;
pub mod embed;
pub mod error;
pub mod markdown;
pub mod meta;
pub mod model;
pub mod pdf;
pub mod pycompat;
pub mod roots;
pub mod search;
pub mod settings;
pub mod util;

pub use canonical::{normalize_canonical_id, normalize_file_path};

// `client`: the HTTP client and discovery, without a graph database.
#[cfg(feature = "client")]
pub mod client;

// `store`: the graph database (LadybugDB) and everything that opens it.
#[cfg(feature = "store")]
pub mod annotations;
#[cfg(feature = "store")]
pub mod converters;
#[cfg(feature = "store")]
pub mod detach;
#[cfg(feature = "store")]
pub mod diagnostics;
#[cfg(feature = "store")]
pub mod export;
#[cfg(feature = "store")]
pub mod image_ingest;
#[cfg(feature = "store")]
pub mod ingest;
#[cfg(feature = "store")]
pub mod ops;
#[cfg(feature = "store")]
pub mod provenance;
#[cfg(feature = "store")]
pub mod purge;
#[cfg(feature = "store")]
pub mod session;
#[cfg(feature = "store")]
pub mod store;
// `produce`/`sync` need `producer-sqlite`; without it they refuse.
#[cfg(feature = "store")]
pub mod producers;

#[cfg(feature = "cli")]
pub mod cli;
#[cfg(feature = "mcp")]
pub mod mcp;
#[cfg(feature = "server")]
pub mod server;
