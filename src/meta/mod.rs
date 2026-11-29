//! What a client-only build has: settings and model metadata stay in their
//! own modules; this holds the op vocabulary (0.17, OKF-1), the typed op
//! contract `okf-ops/1` (OKF-3), the settings schema (OKF-8) and the model
//! registry view (`models`, OKF-2).

pub mod contract;
#[cfg(feature = "meta")]
pub mod models;
pub mod ops;

/// The settings schema and settings-file reader, for clients (OKF-8).
pub mod settings {
    pub use crate::settings::schema::{schema, SCHEMA_ID};
    pub use crate::settings::{parse_settings_json, read_settings_file};
}
