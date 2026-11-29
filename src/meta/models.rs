//! Model metadata for clients (OKF-2): which models exist, their widths,
//! Matryoshka ladders, precision tiers, vision partners and rerank limits.
//!
//! Read from embroider's registry (`embroider` with only its `registry`
//! feature), so a GUI can list models offline, before any `okf serve`
//! runs, without linking ONNX Runtime. Silk uses this instead of its own
//! copies of the tables.
//!
//! Only builtin models are listed: entries registered at run time live in
//! the process that registered them.

use embroider::acquire::{builtin_models, builtin_tasks, ModelSpec, TaskKind, TaskSpec};
use serde::Serialize;

/// The smallest and largest `embedding_dim` the settings accept.
pub const DIM_RANGE: (usize, usize) = (32, 1024);

/// A text embedding model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct EmbedModelInfo {
    pub id: &'static str,
    pub native_dim: usize,
    /// Positional ceiling of the model.
    pub max_tokens: usize,
    /// Matryoshka widths it may be truncated to, native width included.
    pub ladder: &'static [usize],
    /// Measured weight tiers (`fp32` always). `auto` picks one by device.
    pub precisions: &'static [&'static str],
    /// The image model whose vectors share this model's space, if any.
    pub vision_partner: Option<&'static str>,
}

/// An image embedding model; its vectors compare only with `text_partner`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct VisionModelInfo {
    pub id: &'static str,
    pub text_partner: &'static str,
    pub native_dim: usize,
    pub max_tokens: usize,
    pub ladder: &'static [usize],
    pub precisions: &'static [&'static str],
}

/// A cross-encoder rerank model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RerankModelInfo {
    pub id: &'static str,
    pub max_tokens: usize,
    pub precisions: &'static [&'static str],
}

/// A model family an `external` embed host may declare (`embed_family`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ExternalFamily {
    pub id: &'static str,
    pub native_dim: usize,
    pub ladder: &'static [usize],
    /// Prefixes `embed_prefixes = "<family>"` applies, for queries and
    /// documents.
    pub query_prefix: &'static str,
    pub document_prefix: &'static str,
}

const EXTERNAL_FAMILIES: &[ExternalFamily] = &[
    ExternalFamily {
        id: "nomic-v1.5",
        native_dim: 768,
        ladder: &[64, 128, 256, 512, 768],
        query_prefix: "search_query: ",
        document_prefix: "search_document: ",
    },
    // EmbeddingGemma 2 served as GGUF (llama.cpp `--embeddings --pooling
    // mean`). Width and ladder are embroider's `google/embeddinggemma-2`;
    // the prefixes are the ones embroider's `gemma_prefixed` applies (not
    // public API, so copied here). A GGUF host's vectors are not the ONNX
    // engine's: a declared host gets its own `declared/...` space.
    ExternalFamily {
        id: "embeddinggemma-2",
        native_dim: 768,
        ladder: &[128, 256, 512, 768],
        query_prefix: "task: search result | query: ",
        document_prefix: "title: none | text: ",
    },
];

/// The tier list for a set of present tiers, as a static slice.
fn tiers(fp16: bool, int8: bool, q8: bool) -> &'static [&'static str] {
    match (fp16, int8, q8) {
        (false, false, false) => &["fp32"],
        (true, false, false) => &["fp32", "fp16"],
        (false, true, false) => &["fp32", "int8"],
        (false, false, true) => &["fp32", "q8"],
        (true, true, false) => &["fp32", "fp16", "int8"],
        (true, false, true) => &["fp32", "fp16", "q8"],
        (false, true, true) => &["fp32", "int8", "q8"],
        (true, true, true) => &["fp32", "fp16", "int8", "q8"],
    }
}

fn model_tiers(spec: &ModelSpec) -> &'static [&'static str] {
    tiers(spec.fp16.is_some(), spec.int8.is_some(), false)
}

fn task_tiers(spec: &TaskSpec) -> &'static [&'static str] {
    tiers(spec.fp16.is_some(), spec.int8.is_some(), spec.q8.is_some())
}

/// Text embedding models, in registry order (the default first).
pub fn embed_models() -> Vec<EmbedModelInfo> {
    let models = builtin_models();
    models
        .iter()
        .filter(|spec| spec.text_partner.is_none())
        .map(|spec| EmbedModelInfo {
            id: spec.id,
            native_dim: spec.native_dim,
            max_tokens: spec.max_tokens,
            ladder: spec.ladder,
            precisions: model_tiers(spec),
            vision_partner: models
                .iter()
                .find(|other| other.text_partner == Some(spec.id))
                .map(|other| other.id),
        })
        .collect()
}

/// Image embedding models.
pub fn vision_models() -> Vec<VisionModelInfo> {
    builtin_models()
        .iter()
        .filter_map(|spec| {
            spec.text_partner.map(|text_partner| VisionModelInfo {
                id: spec.id,
                text_partner,
                native_dim: spec.native_dim,
                max_tokens: spec.max_tokens,
                ladder: spec.ladder,
                precisions: model_tiers(spec),
            })
        })
        .collect()
}

/// Rerank models.
pub fn rerank_models() -> Vec<RerankModelInfo> {
    builtin_tasks()
        .iter()
        .filter(|spec| spec.kind == TaskKind::Rerank)
        .map(|spec| RerankModelInfo {
            id: spec.id,
            max_tokens: spec.max_tokens,
            precisions: task_tiers(spec),
        })
        .collect()
}

/// Families an `external` embed host may declare.
pub fn external_families() -> &'static [ExternalFamily] {
    EXTERNAL_FAMILIES
}

/// One text embedding model by id.
pub fn embed_model(id: &str) -> Option<EmbedModelInfo> {
    embed_models().into_iter().find(|model| model.id == id)
}

/// One external family by id.
pub fn external_family(id: &str) -> Option<&'static ExternalFamily> {
    EXTERNAL_FAMILIES.iter().find(|family| family.id == id)
}

/// The Matryoshka ladder of a builtin model or an external family.
pub fn family_ladder(family: &str) -> Option<&'static [usize]> {
    builtin_models()
        .iter()
        .find(|spec| spec.id == family)
        .map(|spec| spec.ladder)
        .or_else(|| external_family(family).map(|family| family.ladder))
}

#[cfg(test)]
mod tests {
    use super::*;
    use embroider::acquire::{model_artifact_precision, task_artifact_precision};
    use embroider::Precision;

    #[test]
    fn every_builtin_model_is_listed_once() {
        let embed = embed_models();
        let vision = vision_models();
        assert_eq!(embed.len() + vision.len(), builtin_models().len());
        for spec in builtin_models() {
            let as_text = embed.iter().filter(|m| m.id == spec.id).count();
            let as_image = vision.iter().filter(|m| m.id == spec.id).count();
            assert_eq!(as_text + as_image, 1, "{}", spec.id);
        }
        let reranks = builtin_tasks()
            .iter()
            .filter(|t| t.kind == TaskKind::Rerank)
            .count();
        assert_eq!(rerank_models().len(), reranks);
    }

    /// Every listed tier is one embroider would really load, not a fallback.
    #[test]
    fn listed_precisions_are_the_tiers_that_load() {
        for model in embed_models() {
            for tier in model.precisions {
                let p = Precision::parse(tier).unwrap();
                assert_eq!(
                    model_artifact_precision(model.id, p),
                    p,
                    "{} {tier}",
                    model.id
                );
            }
        }
        for model in vision_models() {
            for tier in model.precisions {
                let p = Precision::parse(tier).unwrap();
                assert_eq!(
                    model_artifact_precision(model.id, p),
                    p,
                    "{} {tier}",
                    model.id
                );
            }
        }
        for model in rerank_models() {
            for tier in model.precisions {
                let p = Precision::parse(tier).unwrap();
                assert_eq!(
                    task_artifact_precision(model.id, p),
                    p,
                    "{} {tier}",
                    model.id
                );
            }
        }
    }

    #[test]
    fn partners_point_both_ways() {
        let embed = embed_models();
        for image in vision_models() {
            let text = embed
                .iter()
                .find(|m| m.id == image.text_partner)
                .unwrap_or_else(|| panic!("{} has no text partner", image.id));
            assert_eq!(text.vision_partner, Some(image.id));
        }
        let gemma = embed_model("google/embeddinggemma-2").unwrap();
        assert_eq!(gemma.vision_partner, Some("google/embeddinggemma-2-vision"));
        assert_eq!(gemma.ladder, &[128, 256, 512, 768]);
    }

    #[test]
    fn widths_sit_inside_the_settings_range() {
        let ladder = crate::settings::DIM_LADDER;
        assert_eq!(
            DIM_RANGE,
            (ladder[0] as usize, ladder[ladder.len() - 1] as usize)
        );
        let ladders = embed_models()
            .into_iter()
            .map(|m| m.ladder)
            .chain(external_families().iter().map(|f| f.ladder));
        for ladder in ladders {
            for dim in ladder {
                assert!((DIM_RANGE.0..=DIM_RANGE.1).contains(dim), "{dim}");
            }
        }
        assert_eq!(
            family_ladder("nomic-v1.5"),
            Some(&[64, 128, 256, 512, 768][..])
        );
        assert_eq!(family_ladder("unknown"), None);
    }

    /// The GGUF family declares the same widths as embroider's ONNX model.
    #[test]
    fn gemma_family_matches_the_builtin_model() {
        let family = external_family("embeddinggemma-2").unwrap();
        let model = embed_model("google/embeddinggemma-2").unwrap();
        assert_eq!(family.native_dim, model.native_dim);
        assert_eq!(family.ladder, model.ladder);
        assert_eq!(family.query_prefix, "task: search result | query: ");
        assert_eq!(family.document_prefix, "title: none | text: ");
        assert_eq!(
            family_ladder("embeddinggemma-2"),
            Some(&[128, 256, 512, 768][..])
        );
    }
}
