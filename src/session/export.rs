//! `session_stats`, `session_export` and `session_import`.
//!
//! The export is every session row, table by table, in the format
//! `okfgraph.session.v1`; blob bytes are base64. Edges are not exported:
//! every edge follows from a column (`Entry.parent`, `Entry.conv_id`, ...),
//! so the import rebuilds them. An import goes into an empty session only
//! and is validated before anything is written.

use super::blob::b64;
use super::{bad, exec, iso, now_us, s, Reader};
use crate::error::Result;
use crate::store::Store;
use base64::Engine;
use lbug::Value;
use serde_json::{json, Map, Value as Json};

pub const EXPORT_FORMAT: &str = "okfgraph.session.v1";

#[derive(Clone, Copy, PartialEq)]
enum Col {
    Str,
    Int,
    Bool,
    Bytes,
}

use Col::{Bool, Bytes, Int, Str};

/// A table: name, key column, columns.
type TableSpec = (&'static str, &'static str, &'static [(&'static str, Col)]);
/// An edge: statement, source table, `(param, column)` pairs.
type EdgeSpec = (
    &'static str,
    &'static str,
    &'static [(&'static str, &'static str)],
);

/// Every session table with its key and columns, in import order.
const TABLES: &[TableSpec] = &[
    ("Agent", "actor", &[("actor", Str), ("first_seen", Str)]),
    (
        "Conversation",
        "conv_id",
        &[
            ("conv_id", Str),
            ("title", Str),
            ("agent", Str),
            ("created_at", Str),
            ("created_us", Int),
            ("parent_conv", Str),
            ("fork_point", Str),
            ("retired", Bool),
        ],
    ),
    (
        "Blob",
        "hash",
        &[
            ("hash", Str),
            ("size", Int),
            ("mime", Str),
            ("data", Bytes),
            ("created_us", Int),
        ],
    ),
    (
        "Run",
        "run_id",
        &[
            ("run_id", Str),
            ("agent", Str),
            ("session", Str),
            ("goal", Str),
            ("started_at", Str),
            ("updated_at", Str),
            ("finished_at", Str),
            ("status", Str),
            ("summary", Str),
            ("owner", Str),
            ("turns", Int),
            ("started_us", Int),
        ],
    ),
    (
        "Entry",
        "id",
        &[
            ("id", Str),
            ("conv_id", Str),
            ("seq", Int),
            ("kind", Str),
            ("parent", Str),
            ("at", Str),
            ("created_us", Int),
            ("role", Str),
            ("message", Str),
            ("text", Str),
            ("run_id", Str),
            ("files", Str),
            ("first_kept", Str),
            ("from_leaf", Str),
            ("meta", Str),
            ("content_blob", Str),
            ("content_size", Int),
            ("preview", Str),
            ("replaces", Str),
            ("redacted", Bool),
        ],
    ),
    (
        "Head",
        "key",
        &[
            ("key", Str),
            ("conv_id", Str),
            ("leaf", Str),
            ("seq", Int),
            ("version", Int),
            ("valid_from", Int),
            ("valid_to", Int),
        ],
    ),
    (
        "Plan",
        "key",
        &[
            ("key", Str),
            ("plan_id", Str),
            ("revision", Int),
            ("goal", Str),
            ("created_at", Str),
            ("updated_at", Str),
            ("valid_from", Int),
            ("valid_to", Int),
        ],
    ),
    (
        "Task",
        "key",
        &[
            ("key", Str),
            ("plan_id", Str),
            ("task_id", Str),
            ("version", Int),
            ("title", Str),
            ("status", Str),
            ("parent", Str),
            ("ord", Int),
            ("note", Str),
            ("origin", Str),
            ("added_by", Str),
            ("claimed_by", Str),
            ("claim_run", Str),
            ("done_by", Str),
            ("created_at", Str),
            ("updated_at", Str),
            ("valid_from", Int),
            ("valid_to", Int),
        ],
    ),
    (
        "TaskRevision",
        "key",
        &[
            ("key", Str),
            ("plan_id", Str),
            ("n", Int),
            ("at", Str),
            ("actor", Str),
            ("op", Str),
            ("args", Str),
            ("rationale", Str),
            ("deviation", Str),
            ("recorded_us", Int),
        ],
    ),
    (
        "Turn",
        "id",
        &[
            ("id", Str),
            ("run_id", Str),
            ("idx", Int),
            ("role", Str),
            ("text", Str),
            ("at", Str),
            ("tools", Str),
            ("files", Str),
        ],
    ),
    (
        "Compaction",
        "id",
        &[
            ("id", Str),
            ("run_id", Str),
            ("n", Int),
            ("dropped", Str),
            ("kept", Int),
            ("rationale", Str),
            ("at", Str),
        ],
    ),
];

/// Edges rebuilt from columns after an import: (sql, table, [(param, column)]).
const EDGES: &[EdgeSpec] = &[
    (
        "MATCH (e:Entry {id: $a}), (c:Conversation {conv_id: $b}) CREATE (e)-[:IN_CONV]->(c)",
        "Entry",
        &[("a", "id"), ("b", "conv_id")],
    ),
    (
        "MATCH (e:Entry {id: $a}), (p:Entry {id: $b}) CREATE (e)-[:PARENT]->(p)",
        "Entry",
        &[("a", "id"), ("b", "parent")],
    ),
    (
        "MATCH (e:Entry {id: $a}), (b:Blob {hash: $b}) CREATE (e)-[:HAS_BLOB]->(b)",
        "Entry",
        &[("a", "id"), ("b", "content_blob")],
    ),
    (
        "MATCH (e:Entry {id: $a}), (r:Run {run_id: $b}) CREATE (e)-[:IN_RUN]->(r)",
        "Entry",
        &[("a", "id"), ("b", "run_id")],
    ),
    (
        "MATCH (c:Conversation {conv_id: $a}), (e:Entry {id: $b}) CREATE (c)-[:FORKED_FROM]->(e)",
        "Conversation",
        &[("a", "conv_id"), ("b", "fork_point")],
    ),
    (
        "MATCH (r:Run {run_id: $a}), (g:Agent {actor: $b}) CREATE (r)-[:BY_AGENT]->(g)",
        "Run",
        &[("a", "run_id"), ("b", "agent")],
    ),
    (
        "MATCH (r:TaskRevision {key: $a}), (g:Agent {actor: $b}) CREATE (r)-[:BY_AGENT]->(g)",
        "TaskRevision",
        &[("a", "key"), ("b", "actor")],
    ),
    (
        "MATCH (t:Turn {id: $a}), (r:Run {run_id: $b}) CREATE (t)-[:IN_RUN]->(r)",
        "Turn",
        &[("a", "id"), ("b", "run_id")],
    ),
    (
        "MATCH (c:Compaction {id: $a}), (r:Run {run_id: $b}) CREATE (c)-[:COMPACTS]->(r)",
        "Compaction",
        &[("a", "id"), ("b", "run_id")],
    ),
];

fn count(r: &dyn Reader, table: &str) -> Result<i64> {
    Ok(
        r.q(&format!("MATCH (n:{table}) RETURN count(*) AS n"), vec![])?
            .first()
            .and_then(|row| row.get("n").and_then(Json::as_i64))
            .unwrap_or(0),
    )
}

/// `session_stats` op: row counts per session table.
pub fn session_stats(store: &Store, _params: &Map<String, Json>) -> Result<Json> {
    let mut counts = Map::new();
    for (table, _, _) in TABLES {
        counts.insert((*table).into(), json!(count(store, table)?));
    }
    Ok(json!({"schema_version": store.schema_version()?, "counts": counts}))
}

/// `session_export` op: the whole session as one `okfgraph.session.v1` document.
pub fn session_export(store: &Store, _params: &Map<String, Json>) -> Result<Json> {
    let mut tables = Map::new();
    for (table, key, cols) in TABLES {
        let plain: Vec<String> = cols
            .iter()
            .filter(|(_, c)| *c != Bytes)
            .map(|(name, _)| format!("n.{name} AS {name}"))
            .collect();
        let mut out = store.query(
            &format!(
                "MATCH (n:{table}) RETURN {} ORDER BY n.{key}",
                plain.join(", ")
            ),
            vec![],
        )?;
        if cols.iter().any(|(_, c)| *c == Bytes) {
            for row in out.iter_mut() {
                let hash = row
                    .get(*key)
                    .and_then(Json::as_str)
                    .unwrap_or_default()
                    .to_string();
                let data = Reader::blob(store, &hash)?.unwrap_or_default();
                row.insert("data".into(), json!(b64().encode(data)));
            }
        }
        tables.insert(
            (*table).into(),
            Json::Array(out.into_iter().map(Json::Object).collect()),
        );
    }
    Ok(json!({
        "format": EXPORT_FORMAT,
        "exported_at": iso(now_us()),
        "schema_version": store.schema_version()?,
        "tables": tables,
    }))
}

/// One validated row: its column values in table order.
type Row = Vec<(&'static str, Value)>;

/// Per table: its name, typed rows and the raw objects (for the edges).
type Validated = Vec<(&'static str, Vec<Row>, Vec<Map<String, Json>>)>;

fn validate(document: &Json, op: &str) -> Result<Validated> {
    if document.get("format").and_then(Json::as_str) != Some(EXPORT_FORMAT) {
        return Err(bad(
            op,
            format!("document.format must be '{EXPORT_FORMAT}'"),
        ));
    }
    let tables = document
        .get("tables")
        .and_then(Json::as_object)
        .ok_or_else(|| bad(op, "document.tables must be an object"))?;
    if let Some(extra) = tables
        .keys()
        .find(|k| !TABLES.iter().any(|(t, _, _)| t == k))
    {
        return Err(bad(
            op,
            format!("document.tables has an unknown table '{extra}'"),
        ));
    }
    let mut out = Vec::new();
    for (table, _, cols) in TABLES {
        let list = match tables.get(*table) {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Array(list)) => list.clone(),
            Some(_) => return Err(bad(op, format!("tables.{table} must be a list"))),
        };
        let mut rows_out = Vec::with_capacity(list.len());
        let mut raw = Vec::with_capacity(list.len());
        for (n, item) in list.iter().enumerate() {
            let obj = item
                .as_object()
                .ok_or_else(|| bad(op, format!("tables.{table}[{n}] must be an object")))?;
            let mut row = Row::new();
            for (name, col) in cols.iter() {
                let v = obj.get(*name).unwrap_or(&Json::Null);
                let value = match (col, v) {
                    (Str, Json::String(t)) => Value::String(t.clone()),
                    (Int, v) if v.is_i64() => Value::Int64(v.as_i64().unwrap_or(0)),
                    (Bool, Json::Bool(b)) => Value::Bool(*b),
                    (Bytes, Json::String(t)) => Value::Blob(b64().decode(t).map_err(|_| {
                        bad(op, format!("tables.{table}[{n}].{name} must be base64"))
                    })?),
                    _ => {
                        return Err(bad(
                            op,
                            format!("tables.{table}[{n}].{name} is missing or has the wrong type"),
                        ))
                    }
                };
                row.push((*name, value));
            }
            rows_out.push(row);
            raw.push(obj.clone());
        }
        out.push((*table, rows_out, raw));
    }
    let convs: std::collections::HashSet<&str> = out[1]
        .2
        .iter()
        .filter_map(|r| r.get("conv_id").and_then(Json::as_str))
        .collect();
    if let Some(orphan) = out[4]
        .2
        .iter()
        .find(|r| !convs.contains(r.get("conv_id").and_then(Json::as_str).unwrap_or_default()))
    {
        return Err(bad(
            op,
            format!(
                "entry {} names an unknown conversation",
                orphan.get("id").cloned().unwrap_or(Json::Null)
            ),
        ));
    }
    Ok(out)
}

/// `session_import` op: `{document}` into an empty session.
pub fn session_import(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "session_import";
    let document = params
        .get("document")
        .ok_or_else(|| super::missing(OP, "document"))?;
    let tables = validate(document, OP)?;
    let imported = super::write(store, |conn| {
        for (table, _, _) in TABLES {
            if count(conn, table)? > 0 {
                return Err(bad(OP, "session_import needs an empty session")
                    .field("table", json!(table))
                    .remedy("import into a new database, or export and clear this one first"));
            }
        }
        let mut imported = Map::new();
        for (table, rows_in, _) in &tables {
            let cols = rows_in
                .first()
                .map(|r| r.iter().map(|(n, _)| *n).collect::<Vec<_>>())
                .unwrap_or_default();
            let sql = format!(
                "CREATE (:{table} {{{}}})",
                cols.iter()
                    .map(|c| format!("{c}: ${c}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            for row in rows_in {
                exec(conn, &sql, row.clone())?;
            }
            imported.insert((*table).into(), json!(rows_in.len()));
        }
        for (sql, table, params) in EDGES {
            let Some((_, _, raw)) = tables.iter().find(|(t, _, _)| t == table) else {
                continue;
            };
            for row in raw {
                let values: Vec<(&str, Value)> = params
                    .iter()
                    .map(|(p, col)| {
                        (
                            *p,
                            s(row.get(*col).and_then(Json::as_str).unwrap_or_default()),
                        )
                    })
                    .collect();
                if values
                    .iter()
                    .any(|(_, v)| matches!(v, Value::String(t) if t.is_empty()))
                {
                    continue;
                }
                exec(conn, sql, values)?;
            }
        }
        // `Entry.replaces` is a JSON list of entry ids.
        if let Some((_, _, raw)) = tables.iter().find(|(t, _, _)| *t == "Entry") {
            for row in raw {
                let id = row.get("id").and_then(Json::as_str).unwrap_or_default();
                let replaces = row
                    .get("replaces")
                    .and_then(Json::as_str)
                    .unwrap_or_default();
                let Ok(Json::Array(list)) = serde_json::from_str::<Json>(replaces) else {
                    continue;
                };
                for r in list.iter().filter_map(Json::as_str) {
                    exec(
                        conn,
                        "MATCH (c:Entry {id: $a}), (r:Entry {id: $b}) CREATE (c)-[:REPLACES]->(r)",
                        vec![("a", s(id)), ("b", s(r))],
                    )?;
                }
            }
        }
        Ok(imported)
    })?;
    Ok(json!({"format": EXPORT_FORMAT, "imported": imported}))
}
