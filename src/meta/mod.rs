//! What a client-only build has: settings and model metadata stay in their
//! own modules; this holds the op vocabulary (0.17, OKF-1) and the typed op
//! contract `okf-ops/1` (OKF-3).

pub mod contract;
pub mod ops;
