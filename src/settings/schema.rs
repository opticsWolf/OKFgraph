//! The settings as JSON Schema (OKF-8), built from the generated table.
//!
//! A settings file (`okf --settings FILE`) validates against it, and a
//! client (Weave's Knowledge Graph node) builds its form from it, so a new
//! setting shows up without a client release.
//!
//! Standard keywords carry type, default, allowed values and help. Each
//! property also has an `x-okf` object: its `section` (as in
//! `okfgraph.toml`), `env` var, CLI `flag` (when it has one), whether
//! `okf-mcp` accepts it, and `show_when`: the settings it depends on, as
//! `{other_setting: [values]}`, all of which must hold for it to matter.

use super::{DefaultValue, SettingDef, SettingKind, SETTINGS};
use serde_json::{json, Map, Value};

/// The schema's id; the trailing number changes when its shape does.
pub const SCHEMA_ID: &str = "urn:okfgraph:settings:1";

/// One condition: `(other setting, the values that make this one matter)`.
type Condition = (&'static str, &'static [&'static str]);

/// When a setting matters: `(setting, [conditions])`, all of which must hold.
const SHOW_WHEN: &[(&str, &[Condition])] = &[
    ("endpoint_url", &[("backend", &["external"])]),
    ("api_key_env", &[("backend", &["external"])]),
    ("embed_identity", &[("backend", &["external"])]),
    ("embed_family", &[("backend", &["external"])]),
    ("embed_pooling", &[("backend", &["external"])]),
    ("embed_prefixes", &[("backend", &["external"])]),
    ("embed_max_tokens", &[("backend", &["external"])]),
    ("embed_counter", &[("backend", &["external"])]),
    (
        "embed_counter_gguf",
        &[
            ("backend", &["external"]),
            ("embed_counter", &["gguf-meta"]),
        ],
    ),
    (
        "embed_chars_per_token",
        &[("backend", &["external"]), ("embed_counter", &["declared"])],
    ),
    ("image_endpoint_url", &[("image_backend", &["external"])]),
    ("image_api_key_env", &[("image_backend", &["external"])]),
    ("rerank_endpoint_url", &[("rerank_backend", &["external"])]),
    ("rerank_api_key_env", &[("rerank_backend", &["external"])]),
    ("rerank_identity", &[("rerank_backend", &["external"])]),
    ("rerank_family", &[("rerank_backend", &["external"])]),
    ("rerank_max_tokens", &[("rerank_backend", &["external"])]),
    ("rerank_count", &[("rerank_backend", &["external"])]),
];

fn json_type(def: &SettingDef) -> Value {
    let base = match def.kind {
        SettingKind::Str => "string",
        SettingKind::Int => "integer",
        SettingKind::Float => "number",
        SettingKind::Bool => "boolean",
        SettingKind::Csv => "array",
    };
    if matches!(def.default, DefaultValue::Null) {
        json!([base, "null"])
    } else {
        json!(base)
    }
}

fn show_when(name: &str) -> Option<Value> {
    let (_, rules) = SHOW_WHEN.iter().find(|(setting, _)| *setting == name)?;
    let mut out = Map::new();
    for (other, values) in *rules {
        out.insert((*other).to_string(), json!(values));
    }
    Some(Value::Object(out))
}

fn property(def: &SettingDef) -> Value {
    let mut prop = Map::new();
    prop.insert("type".into(), json_type(def));
    if def.kind == SettingKind::Csv {
        prop.insert("items".into(), json!({"type": "string"}));
    }
    prop.insert("default".into(), def.default_value());
    if !def.choices.is_empty() {
        let mut choices: Vec<Value> = def.choices.iter().map(|c| json!(c)).collect();
        if matches!(def.default, DefaultValue::Null) {
            choices.push(Value::Null);
        }
        prop.insert("enum".into(), Value::Array(choices));
    }
    prop.insert("description".into(), json!(def.help));
    let mut okf = Map::new();
    okf.insert("section".into(), json!(def.section));
    okf.insert("env".into(), json!(def.env_name()));
    okf.insert(
        "flag".into(),
        if def.cli {
            json!(def.flag_name())
        } else {
            Value::Null
        },
    );
    okf.insert("mcp".into(), json!(def.mcp));
    if let Some(rule) = show_when(def.name) {
        okf.insert("show_when".into(), rule);
    }
    prop.insert("x-okf".into(), Value::Object(okf));
    Value::Object(prop)
}

/// The JSON Schema (draft 2020-12) for a settings file and for clients.
pub fn schema() -> Value {
    let mut properties = Map::new();
    properties.insert(
        "$schema".into(),
        json!({"type": "string", "description": "Ignored; lets an editor find this schema."}),
    );
    for def in SETTINGS {
        properties.insert(def.name.to_string(), property(def));
    }
    properties.insert(
        "roots".into(),
        json!({
            "type": "object",
            "additionalProperties": {"type": "string"},
            "default": {},
            "description": "Named bundle roots, alias -> path (the CLI's repeatable --root ALIAS=PATH)",
            "x-okf": {"section": "roots", "env": null, "flag": "--root", "mcp": true}
        }),
    );
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "okfgraph settings",
        "description": "Canonical okfgraph settings, as okf --settings FILE reads them. Precedence: okfgraph.toml < OKFGRAPH_* env < settings file < CLI flags.",
        "type": "object",
        "additionalProperties": false,
        "x-okf-version": env!("CARGO_PKG_VERSION"),
        "properties": Value::Object(properties),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_is_described_once() {
        let schema = schema();
        let props = schema["properties"].as_object().unwrap();
        for def in SETTINGS {
            let prop = &props[def.name];
            assert_eq!(prop["default"], def.default_value(), "{}", def.name);
            assert_eq!(prop["x-okf"]["env"], json!(def.env_name()));
        }
        // Every setting, plus `roots` and `$schema`.
        assert_eq!(props.len(), SETTINGS.len() + 2);
        assert_eq!(schema["additionalProperties"], json!(false));
    }

    #[test]
    fn show_when_names_real_settings_and_values() {
        for (name, rules) in SHOW_WHEN {
            assert!(super::super::row(name).is_some(), "{name}");
            for (other, values) in *rules {
                let def = super::super::row(other).unwrap_or_else(|| panic!("{other}"));
                for value in *values {
                    assert!(def.choices.contains(value), "{other} = {value}");
                }
            }
        }
        let schema = schema();
        assert_eq!(
            schema["properties"]["endpoint_url"]["x-okf"]["show_when"],
            json!({"backend": ["external"]})
        );
        assert!(schema["properties"]["db_path"]["x-okf"]
            .get("show_when")
            .is_none());
    }

    #[test]
    fn types_follow_the_table() {
        let schema = schema();
        let p = &schema["properties"];
        assert_eq!(p["embedding_dim"]["type"], "integer");
        assert_eq!(p["max_length"]["type"], json!(["integer", "null"]));
        assert_eq!(p["exclude_tags"]["type"], "array");
        assert_eq!(p["wal_mode"]["type"], "boolean");
        assert_eq!(p["backend"]["enum"], json!(["embroider", "external"]));
    }
}
