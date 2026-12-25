//! Ladybug wrapper, schema v12, migrations, indexes, and locking.
//!
//! Read queries reuse one owned `Database`/`Connection` pair through
//! `self_cell`; writes still get a dedicated transactional connection and
//! invalidate the read handle so later reads see committed data. The Store
//! remains `Send + Sync` and Clone via `Arc<Mutex<SharedConnection>>`.

use crate::error::{OkfError, Result};
use crate::model::python_datetime_str;
use crate::settings::Settings;
use lbug::{Connection, Database, LogicalType, SystemConfig, Value};
use self_cell::self_cell;
use serde_json::{Map, Value as Json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const SCHEMA_VERSION: u16 = crate::SCHEMA_VERSION;

pub const NODE_TABLES: &[&str] = &[
    "Concept",
    "Directory",
    "ImageAsset",
    "Chunk",
    "BrokenLink",
    "DeletedConcept",
    "Meta",
    "MetaText",
    "FileHash",
    "DirHash",
    "DeletedPath",
    "SourceRoot",
    "ProducerCursor",
    "CodeEntity",
    "Commit",
    "EditEvent",
    "Annotation",
    // v12 session data.
    "Conversation",
    "Entry",
    "Head",
    "Blob",
    "Plan",
    "Task",
    "TaskRevision",
    "Agent",
    "Run",
    "Turn",
    "Compaction",
];

pub const REL_TABLES: &[&str] = &[
    "CONTAINS",
    "LINKS_TO",
    "INCLUDES_ASSET",
    "PART_OF",
    "TRIGGERED",
    "TARGETS",
    "SUPERSEDES",
    "ANCHORED_IN",
    "ABOUT",
    // v12 session data.
    "PARENT",
    "IN_CONV",
    "FORKED_FROM",
    "REPLACES",
    "HAS_BLOB",
    "IN_RUN",
    "BY_AGENT",
    "COMPACTS",
];

/// The v12 session full-text indexes (transcript entries, history turns and
/// run goals). Created with the schema, not by ingest, because a session
/// database never runs an ingest.
const SESSION_FTS: [&str; 3] = [
    "CALL CREATE_FTS_INDEX('Entry', 'entry_fts', ['text'])",
    "CALL CREATE_FTS_INDEX('Turn', 'turn_fts', ['text'])",
    "CALL CREATE_FTS_INDEX('Run', 'run_fts', ['goal'])",
];

/// Concept ids and directed LINKS_TO edges for ranking algorithms.
pub type LinkGraph = (Vec<String>, Vec<(String, String)>);

/// The stored state of one ImageAsset row that a re-ingest compares against:
/// the hash that says whether the bytes changed, whether any are stored, and
/// the text the row carries (an alt-text edit changes no `vision_hash`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageAssetState {
    pub content_hash: String,
    pub has_data: bool,
    pub alt_text: String,
    pub caption: String,
}

/// One ranked search candidate: node id and index score.
pub type RankedHit = (String, f64);

self_cell!(
    struct OwnedLbugConnection {
        owner: Database,

        #[not_covariant]
        dependent: Connection,
    }
);

impl fmt::Debug for OwnedLbugConnection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedLbugConnection")
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Default)]
struct SharedConnection {
    cell: Option<OwnedLbugConnection>,
    extensions_loaded: bool,
}

/// A read/write handle to a Ladybug v10 graph.
#[derive(Debug, Clone)]
pub struct Store {
    path: PathBuf,
    settings: Settings,
    read_only: bool,
    shared: Arc<Mutex<SharedConnection>>,
    /// Committed session writes since this handle opened (checkpoint policy).
    session_writes: Arc<std::sync::atomic::AtomicU64>,
}

impl Store {
    fn new(settings: &Settings, read_only: bool) -> Self {
        Self {
            path: PathBuf::from(&settings.db_path),
            settings: settings.clone(),
            read_only,
            shared: Arc::new(Mutex::new(SharedConnection::default())),
            session_writes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    /// The stored column width is authoritative: a caller that opened the DB
    /// with the wrong `--dim` must still encode/search in the stored space.
    fn adopt_settings(&self, settings: &Settings) -> Result<Settings> {
        let mut settings = settings.clone();
        if let Some(dim) = self.schema_embedding_dim()? {
            settings.embedding_dim = dim;
        } else if let Some(dim) = self.meta_int("embedding_dim")? {
            settings.embedding_dim = dim;
        }
        Ok(settings)
    }

    fn validate_schema(&self) -> Result<()> {
        let version = self.schema_version()?;
        if version > SCHEMA_VERSION {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!("database schema v{version} is newer than this build (v{SCHEMA_VERSION})"),
            )
            .field("schema_version", Json::from(version))
            .remedy("upgrade the okfgraph build, or open the database with the newer release"));
        }
        if version == 0 {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!("database has no v{SCHEMA_VERSION} schema; call okf init first"),
            )
            .field("schema_version", Json::from(0))
            .remedy("run okf init"));
        }
        if version < SCHEMA_VERSION {
            let remedy = if version == 10 || version == 11 {
                format!(
                    "run `okf serve` once (the writable owner migrates v{version} to v{SCHEMA_VERSION}), \
                     or open the database once with a writable okf command"
                )
            } else {
                format!(
                    "this build can only migrate v10 and v11 to v{SCHEMA_VERSION}; recreate the database \
                     or migrate it with a release that supports schema v{version}"
                )
            };
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!("database schema v{version} needs migration to v{SCHEMA_VERSION}"),
            )
            .field("schema_version", Json::from(version))
            .remedy(remedy));
        }
        Ok(())
    }

    /// Open an existing database read-only. A missing file is an error here:
    /// only the public writable surface creates a graph on first use.
    pub fn open(settings: &Settings) -> Result<Self> {
        let path = PathBuf::from(&settings.db_path);
        if settings.db_path != ":memory:" && !path.exists() {
            return Err(OkfError::new(
                "FILE_NOT_FOUND",
                format!("database not found: {}", path.display()),
            )
            .field("path", Json::String(path.to_string_lossy().into_owned())));
        }
        let store = Self::new(settings, true);
        store.validate_schema()?;
        let adopted = store.adopt_settings(settings)?;
        Ok(Self {
            settings: adopted,
            ..store
        })
    }

    /// Open a writable graph, creating the v11 schema and parent folders when
    /// the file (or `:memory:`) does not exist yet. An existing v10 graph is
    /// migrated to v11 before validation. The schema is created on the same
    /// connection that stays open in the returned store, which is essential
    /// for in-memory databases.
    pub fn open_or_create(settings: &Settings) -> Result<Self> {
        let memory = settings.db_path == ":memory:";
        let path = PathBuf::from(&settings.db_path);
        if !memory {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let store = Self::new(settings, false);
        if memory || store.schema_version().unwrap_or(0) == 0 {
            let mut warnings = Vec::new();
            store.create_schema(settings.embedding_dim, &mut warnings)?;
            return Ok(store);
        }
        store.migrate_if_needed()?;
        store.validate_schema()?;
        let adopted = store.adopt_settings(settings)?;
        Ok(Self {
            settings: adopted,
            ..store
        })
    }

    /// Create a v10 database at `path`. Content writes remain disabled in M1.
    pub fn init(path: impl AsRef<Path>, embedding_dim: i64) -> Result<Vec<String>> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if path.exists()
            && path
                .metadata()
                .map(|metadata| metadata.len() > 0)
                .unwrap_or(false)
        {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!("database already exists: {}", path.display()),
            )
            .remedy("open the existing database instead of initializing it"));
        }
        let store = Self {
            path,
            settings: Settings::default(),
            read_only: false,
            shared: Arc::new(Mutex::new(SharedConnection::default())),
            session_writes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        };
        let mut warnings = Vec::new();
        store.create_schema(embedding_dim, &mut warnings)?;
        Ok(warnings)
    }

    /// Open the same database with write permission. Stage B imports use
    /// this only in a process that owns the graph; never mix runtimes. An
    /// existing v10 database is migrated to v11 before validation.
    pub fn open_writable(settings: &Settings) -> Result<Self> {
        let path = PathBuf::from(&settings.db_path);
        if settings.db_path != ":memory:" && !path.exists() {
            return Err(OkfError::new(
                "FILE_NOT_FOUND",
                format!("database not found: {}", path.display()),
            )
            .field("path", Json::String(path.to_string_lossy().into_owned())));
        }
        let store = Self::new(settings, false);
        store.migrate_if_needed()?;
        store.validate_schema()?;
        let adopted = store.adopt_settings(settings)?;
        let store = Self {
            settings: adopted,
            ..store
        };
        // Match the historical open_writable contract: validation leaves no
        // read-only connection open, so callers may reopen or replace the
        // Store without a second in-process handle to the same file.
        if let Ok(mut shared) = store.shared.lock() {
            shared.cell = None;
            shared.extensions_loaded = false;
        }
        Ok(store)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether every write through this store must be refused.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    fn with_shared_conn<T>(
        &self,
        search: bool,
        f: impl for<'a> FnOnce(&Connection<'a>) -> Result<T>,
    ) -> Result<T> {
        let mut shared = self
            .shared
            .lock()
            .map_err(|_| OkfError::internal("connection lock poisoned", "mutex"))?;
        if shared.cell.is_none() {
            let config = SystemConfig::default().read_only(self.read_only);
            let map_err = if search { map_search_lbug } else { map_lbug };
            let db = Database::new(&self.path, config).map_err(map_err)?;
            let cell = OwnedLbugConnection::try_new(db, |db| Connection::new(db).map_err(map_err))?;
            shared.cell = Some(cell);
        }
        if search && !shared.extensions_loaded {
            shared
                .cell
                .as_ref()
                .expect("shared connection initialised")
                .with_dependent(|_, conn| self.load_extensions(conn))?;
            shared.extensions_loaded = true;
        }
        let cell = shared.cell.as_ref().expect("shared connection initialised");
        cell.with_dependent(|_, conn| f(conn))
    }

    fn with_conn<T>(&self, f: impl for<'a> FnOnce(&Connection<'a>) -> Result<T>) -> Result<T> {
        // lbug always journals through its WAL. The 0.15 `wal_mode`
        // setting is therefore accepted for interface compatibility but has
        // no separate mode to switch on (the upstream PRAGMA is not Cypher).
        self.with_shared_conn(false, f)
    }

    /// Writable connection with the index extensions loaded. Ladybug
    /// maintains indexes in place but refuses unindexed writes when the
    /// extension was not loaded in the writing process.
    fn with_write_conn<T>(
        &self,
        f: impl for<'a> FnOnce(&Connection<'a>) -> Result<T>,
    ) -> Result<T> {
        if self.read_only {
            return Err(OkfError::new(
                "DB_LOCKED",
                "this store was opened read-only; writing through it is refused",
            )
            .remedy("reopen the router with write access"));
        }
        // Writable stores own one connection for both reads and writes.
        // Serialising through `shared` keeps the mutex re-entrant for
        // `with_write_tx` callers, which pass that same connection explicitly.
        self.with_shared_conn(true, f)
    }

    pub fn write(&self, sql: &str, params: Vec<(&str, Value)>) -> Result<()> {
        self.with_write_conn(|conn| Self::write_on(conn, sql, params))
    }

    /// Execute one statement on an existing connection. Used by
    /// [`Store::with_write_tx`] so a whole concept replacement commits or
    /// rolls back together.
    pub fn write_on(conn: &Connection<'_>, sql: &str, params: Vec<(&str, Value)>) -> Result<()> {
        if params.is_empty() {
            conn.query(sql).map_err(map_lbug)?;
        } else {
            let mut stmt = conn.prepare(sql).map_err(map_lbug)?;
            conn.execute(&mut stmt, params).map_err(map_lbug)?;
        }
        Ok(())
    }

    /// Read one scalar on an open connection. `with_write_tx` closures must
    /// use this instead of `query`: re-entering the shared mutex would
    /// deadlock, and a read on another handle would not see the transaction.
    pub(crate) fn scalar_on(
        conn: &Connection<'_>,
        sql: &str,
        params: Vec<(&str, Value)>,
    ) -> Result<Option<Json>> {
        let mut result = if params.is_empty() {
            conn.query(sql).map_err(map_lbug)?
        } else {
            let mut stmt = conn.prepare(sql).map_err(map_lbug)?;
            conn.execute(&mut stmt, params).map_err(map_lbug)?
        };
        let first = result
            .next()
            .transpose()
            .map_err(lbug::Error::from)
            .map_err(map_lbug)?;
        Ok(first.and_then(|values| values.into_iter().next().map(value_to_json)))
    }

    /// Read every row on an open connection, the multi-row form of
    /// [`Store::scalar_on`]: a `with_write_tx` closure reads through this, never
    /// through `query`, which would re-enter the shared mutex and deadlock.
    pub(crate) fn rows_on(
        conn: &Connection<'_>,
        sql: &str,
        params: Vec<(&str, Value)>,
    ) -> Result<Vec<Map<String, Json>>> {
        let mut result = if params.is_empty() {
            conn.query(sql).map_err(map_lbug)?
        } else {
            let mut stmt = conn.prepare(sql).map_err(map_lbug)?;
            conn.execute(&mut stmt, params).map_err(map_lbug)?
        };
        let columns = result.get_column_names();
        let mut rows = Vec::new();
        for values in result.by_ref() {
            let values = values.map_err(lbug::Error::from).map_err(map_lbug)?;
            let mut row = Map::new();
            for (name, value) in columns.iter().zip(values) {
                row.insert(name.clone(), value_to_json(value));
            }
            rows.push(row);
        }
        Ok(rows)
    }

    /// Count one committed session write and run `CHECKPOINT` every
    /// `every` of them.
    ///
    /// Ladybug keeps the versions an update leaves until a checkpoint, so
    /// a row updated on every write (a transcript head) reads slower each
    /// time; its automatic checkpoint waits for a large WAL and then takes
    /// seconds. A checkpoint costs about 150 ms whatever the interval, so
    /// the session ops take one every `every` writes. A failed checkpoint
    /// is not an error of the write that already committed.
    pub(crate) fn session_write_done(&self, every: u64) {
        let n = self
            .session_writes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        if every > 0 && n.is_multiple_of(every) {
            let _ = self.with_write_conn(|conn| {
                conn.query("CHECKPOINT").map_err(map_lbug)?;
                Ok(())
            });
        }
    }

    /// Run `f` inside one explicit write transaction.
    ///
    /// Ladybug auto-commits each statement outside `BEGIN`/`COMMIT`, which is
    /// why re-imports used to leave a half-written graph when an encode or a
    /// later statement failed. The closure receives the same connection for
    /// every statement and is rolled back on any error.
    pub fn with_write_tx<T>(
        &self,
        f: impl for<'a> FnOnce(&Connection<'a>) -> Result<T>,
    ) -> Result<T> {
        self.with_write_conn(|conn| {
            conn.query("BEGIN TRANSACTION").map_err(map_lbug)?;
            match f(conn) {
                Ok(value) => {
                    conn.query("COMMIT").map_err(map_lbug)?;
                    Ok(value)
                }
                Err(err) => {
                    // Best effort: preserve the original error if rollback also
                    // fails, but never auto-commit a partially written graph.
                    let _ = conn.query("ROLLBACK");
                    Err(err)
                }
            }
        })
    }

    pub fn bump_write_epoch(&self) -> Result<()> {
        self.write(
            "MERGE (m:Meta {key: 'write_epoch'}) \
             ON CREATE SET m.value = 1 ON MATCH SET m.value = m.value + 1",
            vec![],
        )
    }

    pub(crate) fn bump_write_epoch_on(conn: &Connection<'_>) -> Result<()> {
        Self::write_on(
            conn,
            "MERGE (m:Meta {key: 'write_epoch'}) \
             ON CREATE SET m.value = 1 ON MATCH SET m.value = m.value + 1",
            vec![],
        )
    }

    pub fn set_meta_int(&self, key: &str, value: i64) -> Result<()> {
        self.write(
            "MERGE (m:Meta {key: $k}) SET m.value = $v",
            vec![("k", Value::String(key.into())), ("v", Value::Int64(value))],
        )
    }

    pub fn set_meta_text(&self, key: &str, value: &str) -> Result<()> {
        self.write(
            "MERGE (m:MetaText {key: $k}) SET m.value = $v",
            vec![
                ("k", Value::String(key.into())),
                ("v", Value::String(value.into())),
            ],
        )
    }

    /// Delete one `MetaText` key. A missing pin is "unknown", which is what a
    /// demoted graph needs: nothing names a vision model any more.
    pub fn delete_meta_text(&self, key: &str) -> Result<()> {
        self.write(
            "MATCH (m:MetaText {key: $k}) DELETE m",
            vec![("k", Value::String(key.into()))],
        )
    }

    pub fn delete_meta_int(&self, key: &str) -> Result<()> {
        self.write(
            "MATCH (m:Meta {key: $k}) DELETE m",
            vec![("k", Value::String(key.into()))],
        )
    }

    /// The `*_on` family mirrors the meta pin accessors on an open
    /// [`Store::with_write_tx`] connection, so a group of pins moves in one
    /// transaction: either every pin of the group commits or none does.
    pub fn meta_text_on(conn: &Connection<'_>, key: &str) -> Result<Option<String>> {
        let value = Self::scalar_on(
            conn,
            "MATCH (m:MetaText {key: $key}) RETURN m.value AS v",
            vec![("key", Value::String(key.into()))],
        )?;
        Ok(value.and_then(|v| v.as_str().map(str::to_string)))
    }

    pub fn meta_int_on(conn: &Connection<'_>, key: &str) -> Result<Option<i64>> {
        let value = Self::scalar_on(
            conn,
            "MATCH (m:Meta {key: $key}) RETURN m.value AS v",
            vec![("key", Value::String(key.into()))],
        )?;
        Ok(value.and_then(|v| v.as_i64()))
    }

    pub fn set_meta_text_on(conn: &Connection<'_>, key: &str, value: &str) -> Result<()> {
        Self::write_on(
            conn,
            "MERGE (m:MetaText {key: $k}) SET m.value = $v",
            vec![
                ("k", Value::String(key.into())),
                ("v", Value::String(value.into())),
            ],
        )
    }

    pub fn set_meta_int_on(conn: &Connection<'_>, key: &str, value: i64) -> Result<()> {
        Self::write_on(
            conn,
            "MERGE (m:Meta {key: $k}) SET m.value = $v",
            vec![("k", Value::String(key.into())), ("v", Value::Int64(value))],
        )
    }

    pub fn delete_meta_text_on(conn: &Connection<'_>, key: &str) -> Result<()> {
        Self::write_on(
            conn,
            "MATCH (m:MetaText {key: $k}) DELETE m",
            vec![("k", Value::String(key.into()))],
        )
    }

    pub fn delete_meta_int_on(conn: &Connection<'_>, key: &str) -> Result<()> {
        Self::write_on(
            conn,
            "MATCH (m:Meta {key: $k}) DELETE m",
            vec![("k", Value::String(key.into()))],
        )
    }

    /// Whether any image pin is stored: the model the vision rows answer to, or
    /// the precision its vectors were encoded at. Cheap enough to gate a vision
    /// row probe that has no index behind it.
    fn has_image_pins_on(conn: &Connection<'_>) -> Result<bool> {
        Ok(Self::meta_text_on(conn, "embedding_image_model")?.is_some()
            || Self::meta_int_on(conn, "embedding_image_precision")?.is_some())
    }

    /// Delete the image pins only a vision row can keep true: the model
    /// (`embedding_image_model`), the space its vectors live in
    /// (`embedding_image_space`), the text model those vectors answer to
    /// (`embedding_image_text_partner`) and their precision
    /// (`embedding_image_precision`).
    ///
    /// `embedding_image_text_space` stays: it names the text engine's space,
    /// which the caption rows still hold vectors in, and both writers of it
    /// (ingest's set-if-absent and a reembed) rewrite it from the live lane. A
    /// pin nothing depends on names an encoding the graph no longer holds, so
    /// the next vision import must be free to re-pin from its own lane.
    pub fn clear_image_pins_on(conn: &Connection<'_>) -> Result<()> {
        for key in [
            "embedding_image_model",
            "embedding_image_space",
            "embedding_image_text_partner",
        ] {
            Self::delete_meta_text_on(conn, key)?;
        }
        Self::delete_meta_int_on(conn, "embedding_image_precision")
    }

    /// Clear the image pins when the last vision row is gone. Call it in the
    /// same transaction as the removal: a graph is never left claiming a vision
    /// encoding it does not hold, and a caller that removed a row and then finds
    /// a survivor here leaves the pins alone.
    ///
    /// Caption rows never keep the pins alive — they hold a vector from the text
    /// engine, which the text pins already describe.
    pub fn clear_image_pins_if_unused_on(conn: &Connection<'_>) -> Result<bool> {
        if !Self::has_image_pins_on(conn)? || Self::has_vision_rows_on(conn)? {
            return Ok(false);
        }
        Self::clear_image_pins_on(conn)?;
        tracing::info!(
            "image pins cleared: no vision row holds a vector from them any more, so the next \
             vision import pins its own lane"
        );
        Ok(true)
    }

    pub fn drop_search_indexes(&self) -> Result<()> {
        self.with_write_conn(|conn| {
            for sql in [
                "CALL DROP_VECTOR_INDEX('Concept', 'concept_embedding')",
                "CALL DROP_FTS_INDEX('Concept', 'concept_fts')",
                "CALL DROP_VECTOR_INDEX('ImageAsset', 'image_omni_idx')",
                "CALL DROP_VECTOR_INDEX('Chunk', 'chunk_embedding')",
                "CALL DROP_FTS_INDEX('Chunk', 'chunk_fts')",
                "CALL DROP_VECTOR_INDEX('CodeEntity', 'code_entity_embedding')",
                "CALL DROP_FTS_INDEX('Entry', 'entry_fts')",
                "CALL DROP_FTS_INDEX('Turn', 'turn_fts')",
                "CALL DROP_FTS_INDEX('Run', 'run_fts')",
            ] {
                match conn.query(sql) {
                    Ok(_) => {}
                    Err(err) if benign_index_error(&err) => {}
                    Err(err) => return Err(map_lbug(err)),
                }
            }
            Ok(())
        })
    }

    pub fn create_search_indexes(&self) -> Result<()> {
        self.with_write_conn(|conn| {
            for sql in [
                "CALL CREATE_VECTOR_INDEX('Concept', 'concept_embedding', 'embedding', mu := 30, ml := 60, metric := 'cosine', efc := 200)",
                "CALL CREATE_FTS_INDEX('Concept', 'concept_fts', ['title', 'description', 'body'])",
                "CALL CREATE_VECTOR_INDEX('ImageAsset', 'image_omni_idx', 'embedding', mu := 30, ml := 60, metric := 'cosine', efc := 200)",
                "CALL CREATE_VECTOR_INDEX('Chunk', 'chunk_embedding', 'embedding', mu := 30, ml := 60, metric := 'cosine', efc := 200)",
                "CALL CREATE_FTS_INDEX('Chunk', 'chunk_fts', ['chunk_text'])",
                "CALL CREATE_VECTOR_INDEX('CodeEntity', 'code_entity_embedding', 'embedding', mu := 30, ml := 60, metric := 'cosine', efc := 200)",
                SESSION_FTS[0],
                SESSION_FTS[1],
                SESSION_FTS[2],
            ] {
                match conn.query(sql) {
                    Ok(_) => {}
                    Err(err) if benign_index_error(&err) => {}
                    Err(err) => return Err(map_lbug(err)),
                }
            }
            Ok(())
        })
    }

    /// Whether a Ladybug error means the extension was never installed.
    fn extension_missing(err: &lbug::Error) -> bool {
        let text = err.to_string().to_ascii_lowercase();
        text.contains("has not been installed") || text.contains("not installed")
    }

    /// Ensure `CodeEntity` carries its HNSW index. Idempotent; called by
    /// explicit index rebuilds and lazily by the code-entity ops.
    pub fn ensure_code_entity_index(&self) -> Result<()> {
        self.with_write_conn(|conn| {
            let sql = "CALL CREATE_VECTOR_INDEX('CodeEntity', 'code_entity_embedding', 'embedding', mu := 30, ml := 60, metric := 'cosine', efc := 200)";
            match conn.query(sql) {
                Ok(_) => Ok(()),
                Err(err) if benign_index_error(&err) => Ok(()),
                Err(err) => Err(map_search_lbug(err)),
            }
        })
    }

    fn load_extensions(&self, conn: &Connection<'_>) -> Result<()> {
        // Ladybug 0.23.1's installer races on a cold extension cache: two
        // threads can both download and rename the same file, and the loser's
        // cleanup drops the context needed to remove its temp file (Windows
        // surfaces that as "not within the allowed list of files to be
        // removed"). Serialize extension loading so one thread installs and
        // the rest see the cached file.
        static EXTENSION_LOAD_LOCK: Mutex<()> = Mutex::new(());
        let _load_guard = EXTENSION_LOAD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for extension in ["vector", "fts"] {
            if let Some(dir) = self.settings.extension_dir.as_ref() {
                let dir = PathBuf::from(dir);
                let name = format!("lib{extension}.lbug_extension");
                let path = [dir.join(&name), dir.join(extension).join(&name)]
                    .into_iter()
                    .find(|candidate| candidate.is_file())
                    .ok_or_else(|| {
                        OkfError::new(
                            "CONFIG_INVALID",
                            format!(
                                "lib{extension}.lbug_extension not found in extension_dir                                  {} (run 'okf setup extensions')",
                                dir.display()
                            ),
                        )
                    })?;
                let escaped = path.to_string_lossy().replace('\'', "''");
                conn.query(&format!("LOAD EXTENSION '{escaped}'"))
                    .map_err(map_lbug)?;
            } else {
                // A clean machine has no extension cache: Ladybug's LOAD
                // refuses an extension that was never installed, so install
                // it once and retry. Offline hosts still fail here, and the
                // extension_dir path above is the explicit offline route.
                match conn.query(&format!("LOAD {extension}")) {
                    Ok(_) => {}
                    Err(err) if Self::extension_missing(&err) => {
                        conn.query(&format!("INSTALL {extension}"))
                            .map_err(map_lbug)?;
                        conn.query(&format!("LOAD {extension}")).map_err(map_lbug)?;
                    }
                    Err(err) => return Err(map_lbug(err)),
                }
            }
        }
        Ok(())
    }

    /// Connections used by search must load the index extensions first.
    fn with_search_conn<T>(
        &self,
        f: impl for<'a> FnOnce(&Connection<'a>) -> Result<T>,
    ) -> Result<T> {
        self.with_shared_conn(true, f)
    }

    /// Vector index hits as `(id, 1 - distance)`, one row per node.
    pub fn vector_hits(
        &self,
        table: &str,
        index: &str,
        vector: &[f32],
        k: i64,
        efs: Option<i64>,
    ) -> Result<Vec<(String, f64)>> {
        Ok(self
            .vector_hits_raw(table, index, vector, k, efs)?
            .into_iter()
            .map(|(node, distance)| {
                (
                    node.get("id")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_string(),
                    1.0 - distance,
                )
            })
            .collect())
    }

    /// Index hits with the full node and raw cosine distance, used by image
    /// search which exposes both ``distance`` and ``relevance_score``.
    pub fn vector_hits_raw(
        &self,
        table: &str,
        index: &str,
        vector: &[f32],
        k: i64,
        efs: Option<i64>,
    ) -> Result<Vec<(Json, f64)>> {
        let values = Value::List(
            LogicalType::Float,
            vector.iter().copied().map(Value::Float).collect(),
        );
        let sql = if efs.is_some() {
            format!(
                "CALL QUERY_VECTOR_INDEX('{table}', '{index}', $vec, $k, efs := $efs) \
                 RETURN node, distance"
            )
        } else {
            format!(
                "CALL QUERY_VECTOR_INDEX('{table}', '{index}', $vec, $k) \
                 RETURN node, distance"
            )
        };
        self.with_search_conn(|conn| {
            let mut stmt = conn.prepare(&sql).map_err(map_search_lbug)?;
            let mut params: Vec<(&str, Value)> = vec![("vec", values), ("k", Value::Int64(k))];
            if let Some(efs) = efs {
                params.push(("efs", Value::Int64(efs)));
            }
            let result = conn.execute(&mut stmt, params).map_err(map_search_lbug)?;
            let columns = result.get_column_names();
            let mut hits = Vec::new();
            for row in result {
                let row = row.map_err(lbug::Error::from).map_err(map_search_lbug)?;
                let mut node_json = None;
                let mut distance = 0.0;
                for (name, value) in columns.iter().zip(row) {
                    match name.as_str() {
                        "node" => node_json = Some(value_to_json(value)),
                        "distance" => distance = json_f64(&value_to_json(value)).unwrap_or(0.0),
                        _ => {}
                    }
                }
                if let Some(node) = node_json {
                    hits.push((node, distance));
                }
            }
            Ok(hits)
        })
    }

    /// FTS index hits as `(id, score)`, bounded with `top := k`.
    pub fn fts_hits(
        &self,
        table: &str,
        index: &str,
        query: &str,
        k: i64,
    ) -> Result<Vec<(String, f64)>> {
        self.fts_hits_by(table, index, query, k, "id")
    }

    /// [`Store::fts_hits`] for a table whose key property is not `id`
    /// (the session tables: `Run.run_id`).
    pub(crate) fn fts_hits_by(
        &self,
        table: &str,
        index: &str,
        query: &str,
        k: i64,
        key: &str,
    ) -> Result<Vec<(String, f64)>> {
        let sql = format!(
            "CALL QUERY_FTS_INDEX('{table}', '{index}', $query, top := $k) \
             RETURN node, score"
        );
        self.with_search_conn(|conn| {
            let mut stmt = conn.prepare(&sql).map_err(map_search_lbug)?;
            let result = conn
                .execute(
                    &mut stmt,
                    vec![
                        ("query", Value::String(query.into())),
                        ("k", Value::Int64(k)),
                    ],
                )
                .map_err(map_search_lbug)?;
            let columns = result.get_column_names();
            let mut hits = Vec::new();
            for row in result {
                let row = row.map_err(lbug::Error::from).map_err(map_search_lbug)?;
                let mut node_json = None;
                let mut score = 0.0;
                for (name, value) in columns.iter().zip(row) {
                    match name.as_str() {
                        "node" => node_json = Some(value_to_json(value)),
                        "score" => score = json_f64(&value_to_json(value)).unwrap_or(0.0),
                        _ => {}
                    }
                }
                if let Some(id) = node_json
                    .as_ref()
                    .and_then(|n| n.get(key))
                    .and_then(Json::as_str)
                {
                    hits.push((id.to_string(), score));
                }
            }
            Ok(hits)
        })
    }

    /// Metadata for ranked concept ids, preserving no inherent order.
    /// Lightweight search-result metadata. Avoiding `body` matters: Ladybug
    /// pays per returned property, and search rows never expose the body.
    pub fn concept_meta_by_ids(&self, ids: &[String], include_extra: bool) -> Result<Vec<Json>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let extra = if include_extra {
            ", c.extra AS extra"
        } else {
            ""
        };
        let cypher = format!(
            "MATCH (c:Concept)              WHERE c.id IN $ids              RETURN c.id AS id, c.title AS title, c.type AS type,                     c.description AS description, c.tags AS tags,                     c.effective_at AS effective_at{extra}"
        );
        let rows = self.query(
            &cypher,
            vec![(
                "ids",
                Value::List(
                    LogicalType::String,
                    ids.iter().cloned().map(Value::String).collect(),
                ),
            )],
        )?;
        Ok(rows.into_iter().map(Json::Object).collect())
    }

    pub fn concepts_by_ids(&self, ids: &[String]) -> Result<Vec<Json>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let rows = self.query(
            "MATCH (c:Concept) \
             WHERE c.id IN $ids \
             RETURN c.id AS id, c.title AS title, c.type AS type, \
                    c.description AS description, c.tags AS tags, c.extra AS extra, \
                    c.effective_at AS effective_at, c.body AS body",
            vec![(
                "ids",
                Value::List(
                    LogicalType::String,
                    ids.iter().cloned().map(Value::String).collect(),
                ),
            )],
        )?;
        Ok(rows.into_iter().map(Json::Object).collect())
    }

    /// Chunk rows for ranked chunk ids.
    pub fn chunks_by_ids(&self, ids: &[String]) -> Result<Vec<Json>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let rows = self.query(
            "MATCH (k:Chunk) \
             WHERE k.id IN $ids \
             RETURN k.id AS id, k.parent_doc_id AS parent_doc_id, k.chunk_index AS chunk_index, \
                    k.chunk_text AS chunk_text, k.block_type AS block_type, \
                    k.start_offset AS start_offset, k.end_offset AS end_offset, \
                    k.embedding AS embedding",
            vec![(
                "ids",
                Value::List(
                    LogicalType::String,
                    ids.iter().cloned().map(Value::String).collect(),
                ),
            )],
        )?;
        Ok(rows.into_iter().map(Json::Object).collect())
    }

    /// Concept ids below `parent_id` up to `depth` CONTAINS hops.
    pub fn descendant_concepts(&self, parent_id: &str, depth: i64) -> Result<Vec<String>> {
        let depth = depth.clamp(1, 3);
        let sql = format!(
            "MATCH (:Directory {{id: $id}})-[:CONTAINS*1..{depth}]->(c:Concept) \
             RETURN DISTINCT c.id AS id"
        );
        Ok(self
            .query(&sql, vec![("id", Value::String(parent_id.into()))])?
            .into_iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect())
    }

    /// `near_id` plus every concept within `hops` LINKS_TO edges.
    pub fn near_ids(&self, near_id: &str, hops: i64) -> Result<Vec<String>> {
        let hops = hops.clamp(1, 3);
        let sql = format!(
            "MATCH (s:Concept {{id: $id}})-[:LINKS_TO*1..{hops}]-(c:Concept) \
             RETURN DISTINCT c.id AS id"
        );
        let mut ids: BTreeSet<String> = BTreeSet::new();
        ids.insert(near_id.to_string());
        for row in self.query(&sql, vec![("id", Value::String(near_id.into()))])? {
            if let Some(id) = row.get("id").and_then(Json::as_str) {
                ids.insert(id.to_string());
            }
        }
        Ok(ids.into_iter().collect())
    }

    /// Every concept id plus incoming link counts for hub/PPR ranking.
    pub fn link_graph(&self, link_kinds: Option<&[String]>) -> Result<LinkGraph> {
        let nodes = self
            .query("MATCH (c:Concept) RETURN c.id AS id", vec![])?
            .into_iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();
        let (sql, params) = if let Some(kinds) = link_kinds {
            (
                "MATCH (a:Concept)-[r:LINKS_TO]->(b:Concept) \
                 WHERE r.kind IN $kinds RETURN a.id AS src, b.id AS dst"
                    .to_string(),
                vec![(
                    "kinds",
                    Value::List(
                        LogicalType::String,
                        kinds.iter().cloned().map(Value::String).collect(),
                    ),
                )],
            )
        } else {
            (
                "MATCH (a:Concept)-[:LINKS_TO]->(b:Concept) \
                 RETURN a.id AS src, b.id AS dst"
                    .to_string(),
                vec![],
            )
        };
        let edges = self
            .query(&sql, params)?
            .into_iter()
            .filter_map(|row| {
                let src = row.get("src")?.as_str()?;
                let dst = row.get("dst")?.as_str()?;
                Some((src.to_string(), dst.to_string()))
            })
            .collect();
        Ok((nodes, edges))
    }

    fn create_schema(&self, embedding_dim: i64, _warnings: &mut Vec<String>) -> Result<()> {
        let dim = embedding_dim.max(1) as usize;
        self.with_conn(|conn| {
            for ddl in schema_ddl(dim) {
                conn.query(&ddl).map_err(map_lbug)?;
            }
            conn.query(&format!(
                "MERGE (m:Meta {{key: 'schema_version'}}) SET m.value = {SCHEMA_VERSION}"
            ))
            .map_err(map_lbug)?;
            Ok(())
        })?;
        self.create_session_fts()
    }

    /// Create the v12 session FTS indexes; an existing index is not an error.
    fn create_session_fts(&self) -> Result<()> {
        self.with_write_conn(|conn| {
            for sql in SESSION_FTS {
                match conn.query(sql) {
                    Ok(_) => {}
                    Err(err) if benign_index_error(&err) => {}
                    Err(err) => return Err(map_search_lbug(err)),
                }
            }
            Ok(())
        })
    }

    fn migrate_if_needed(&self) -> Result<()> {
        match self.schema_version()? {
            10 => {
                self.migrate_v10_to_v11()?;
                self.migrate_v11_to_v12()
            }
            11 => self.migrate_v11_to_v12(),
            _ => Ok(()),
        }
    }

    /// Migrate a v10 database to schema v11. Idempotent: an already-v11
    /// database is a no-op. Runs under the process write lock (the same
    /// `<db>.lock` file every writer takes) with every DDL statement using
    /// `IF NOT EXISTS`; the version bump happens only after every table and
    /// the new vector index succeeded, so an interrupted run can be re-run
    /// cleanly.
    pub fn migrate_v10_to_v11(&self) -> Result<()> {
        self.migrate_v10_to_v11_with(|| Ok(()))
    }

    fn migrate_v10_to_v11_with<F>(&self, checkpoint: F) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        if self.schema_version()? != 10 {
            return Ok(());
        }
        if self.read_only {
            return Err(OkfError::new(
                "DB_LOCKED",
                "this store was opened read-only; migration is refused",
            )
            .remedy("open the database writable (run okf serve once) to migrate"));
        }
        let lock_path = if self.path == Path::new(":memory:") {
            None
        } else {
            Some(
                std::path::absolute(format!("{}.lock", self.path.to_string_lossy()))
                    .unwrap_or_else(|_| PathBuf::from(format!("{}.lock", self.path.display()))),
            )
        };
        let mut lock: Option<fd_lock::RwLock<std::fs::File>> = if let Some(lock_path) = lock_path {
            let lock_text = lock_path.to_string_lossy().into_owned();
            let file = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(&lock_path)
                .map_err(|err| {
                    OkfError::internal(
                        format!("cannot open write lock {lock_text}: {err}"),
                        "std::io::Error",
                    )
                })?;
            Some(fd_lock::RwLock::new(file))
        } else {
            None
        };
        let _file_guard = if let Some(lock) = lock.as_mut() {
            match lock.try_write() {
                Ok(guard) => Some(guard),
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    return Err(OkfError::new(
                        "WRITE_LOCK_TIMEOUT",
                        "another process owns the database write lock; v10 to v11 migration refused",
                    )
                    .remedy(
                        "stop the other writer and start okf serve once to migrate the database",
                    ));
                }
                Err(err) => {
                    return Err(OkfError::internal(
                        format!("cannot acquire database write lock: {err}"),
                        "std::io::Error",
                    ));
                }
            }
        } else {
            None
        };
        let dim = self
            .schema_embedding_dim()?
            .unwrap_or(self.settings.embedding_dim)
            .max(1) as usize;
        let migration_ddl = v11_extension_ddl(dim);
        self.with_write_conn(|conn| {
            // Ladybug permits CREATE_VECTOR_INDEX only in auto-commit mode,
            // so every additive DDL/index statement runs auto-committed and
            // is individually idempotent; the version bump below is the
            // commit point of the migration.
            for ddl in &migration_ddl {
                conn.query(ddl).map_err(map_lbug)?;
            }
            checkpoint()?;
            let index_sql = "CALL CREATE_VECTOR_INDEX('CodeEntity', 'code_entity_embedding', 'embedding', mu := 30, ml := 60, metric := 'cosine', efc := 200)";
            match conn.query(index_sql) {
                Ok(_) => {}
                Err(err) if benign_index_error(&err) => {}
                Err(err) => return Err(map_search_lbug(err)),
            }
            conn.query("BEGIN TRANSACTION").map_err(map_lbug)?;
            let committed = (|| -> Result<()> {
                Store::write_on(
                    conn,
                    "MERGE (m:Meta {key: 'schema_version'}) SET m.value = 11",
                    vec![],
                )?;
                let now = format!("{}Z", crate::model::utc_now_datetime().isoformat());
                Store::set_meta_text_on(conn, "provenance.migrated_from", "10")?;
                Store::set_meta_text_on(conn, "provenance.migrated_at", &now)?;
                Ok(())
            })();
            match committed {
                Ok(()) => {
                    conn.query("COMMIT").map_err(map_lbug)?;
                    Ok(())
                }
                Err(err) => {
                    let _ = conn.query("ROLLBACK");
                    Err(err)
                }
            }
        })
    }

    /// Migrate a v11 database to schema v12: the session tables (OKFgraph
    /// 0.20, session data). Additive and idempotent like v10 to v11: every
    /// statement is `IF NOT EXISTS` or a benign duplicate index, and the
    /// version bump is the commit point, so an interrupted run re-runs.
    pub fn migrate_v11_to_v12(&self) -> Result<()> {
        if self.schema_version()? != 11 {
            return Ok(());
        }
        if self.read_only {
            return Err(OkfError::new(
                "DB_LOCKED",
                "this store was opened read-only; migration is refused",
            )
            .remedy("open the database writable (run okf serve once) to migrate"));
        }
        let mut lock = self.migration_lock_file()?;
        let _file_guard = match lock.as_mut() {
            Some(lock) => match lock.try_write() {
                Ok(guard) => Some(guard),
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    return Err(OkfError::new(
                        "WRITE_LOCK_TIMEOUT",
                        "another process owns the database write lock; v11 to v12 migration refused",
                    )
                    .remedy("stop the other writer and start okf serve once to migrate the database"));
                }
                Err(err) => {
                    return Err(OkfError::internal(
                        format!("cannot acquire database write lock: {err}"),
                        "std::io::Error",
                    ));
                }
            },
            None => None,
        };
        self.with_write_conn(|conn| {
            for ddl in v12_extension_ddl() {
                conn.query(&ddl).map_err(map_lbug)?;
            }
            for sql in SESSION_FTS {
                match conn.query(sql) {
                    Ok(_) => {}
                    Err(err) if benign_index_error(&err) => {}
                    Err(err) => return Err(map_search_lbug(err)),
                }
            }
            conn.query("BEGIN TRANSACTION").map_err(map_lbug)?;
            let committed = (|| -> Result<()> {
                Store::write_on(
                    conn,
                    "MERGE (m:Meta {key: 'schema_version'}) SET m.value = 12",
                    vec![],
                )?;
                let now = format!("{}Z", crate::model::utc_now_datetime().isoformat());
                Store::set_meta_text_on(conn, "session.migrated_from", "11")?;
                Store::set_meta_text_on(conn, "session.migrated_at", &now)?;
                Ok(())
            })();
            match committed {
                Ok(()) => {
                    conn.query("COMMIT").map_err(map_lbug)?;
                    Ok(())
                }
                Err(err) => {
                    let _ = conn.query("ROLLBACK");
                    Err(err)
                }
            }
        })
    }

    /// The `<db>.lock` file a migration takes, `None` for `:memory:`.
    fn migration_lock_file(&self) -> Result<Option<fd_lock::RwLock<std::fs::File>>> {
        if self.path == Path::new(":memory:") {
            return Ok(None);
        }
        let lock_path = std::path::absolute(format!("{}.lock", self.path.to_string_lossy()))
            .unwrap_or_else(|_| PathBuf::from(format!("{}.lock", self.path.display())));
        let lock_text = lock_path.to_string_lossy().into_owned();
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|err| {
                OkfError::internal(
                    format!("cannot open write lock {lock_text}: {err}"),
                    "std::io::Error",
                )
            })?;
        Ok(Some(fd_lock::RwLock::new(file)))
    }

    /// The raw bytes of the first row's first column, for `BLOB` reads.
    /// [`Store::rows_on`] turns a `BLOB` into Python's `b'...'` text (four
    /// times the size and slow); session blobs read through this instead.
    pub(crate) fn blob_on(
        conn: &Connection<'_>,
        sql: &str,
        params: Vec<(&str, Value)>,
    ) -> Result<Option<Vec<u8>>> {
        let mut stmt = conn.prepare(sql).map_err(map_lbug)?;
        let mut result = conn.execute(&mut stmt, params).map_err(map_lbug)?;
        let first = result
            .next()
            .transpose()
            .map_err(lbug::Error::from)
            .map_err(map_lbug)?;
        Ok(match first.and_then(|values| values.into_iter().next()) {
            Some(Value::Blob(bytes)) => Some(bytes),
            _ => None,
        })
    }

    /// Read raw blob bytes on the shared read connection.
    pub(crate) fn blob(&self, sql: &str, params: Vec<(&str, Value)>) -> Result<Option<Vec<u8>>> {
        self.with_conn(|conn| Self::blob_on(conn, sql, params))
    }

    /// Width of the stored `Concept.embedding` column, if the table exists.
    ///
    /// `CALL TABLE_INFO` is the only reliable source: older DBs may have no
    /// `Meta.embedding_dim` row, and `CREATE ... IF NOT EXISTS` does not
    /// change an existing column.
    pub fn schema_embedding_dim(&self) -> Result<Option<i64>> {
        let Ok(rows) = self.query("CALL TABLE_INFO('Concept') RETURN *", vec![]) else {
            return Ok(None);
        };
        for row in rows {
            if row.get("name").and_then(Json::as_str) != Some("embedding") {
                continue;
            }
            let Some(text) = row.get("type").and_then(Json::as_str) else {
                continue;
            };
            let Some(start) = text.find('[') else {
                continue;
            };
            let Some(end) = text[start + 1..].find(']') else {
                continue;
            };
            if let Ok(dim) = text[start + 1..start + 1 + end].parse::<i64>() {
                if dim > 0 {
                    return Ok(Some(dim));
                }
            }
        }
        Ok(None)
    }

    pub fn schema_version(&self) -> Result<u16> {
        let rows = self.query(
            "MATCH (m:Meta {key: 'schema_version'}) RETURN m.value AS v",
            vec![],
        )?;
        let version = rows
            .first()
            .and_then(|row| row.get("v"))
            .and_then(Json::as_i64)
            .unwrap_or(0);
        Ok(version as u16)
    }

    /// Query rows as JSON objects with stable column names.
    pub fn query(&self, sql: &str, params: Vec<(&str, Value)>) -> Result<Vec<Map<String, Json>>> {
        self.with_conn(|conn| Self::rows_on(conn, sql, params))
    }

    /// Index inventory for `doctor`. Unlike `query`, this uses a connection
    /// with vector/FTS extensions loaded, so Ladybug reports the real index
    /// definition (the Python oracle does the same via its schema manager).
    pub fn index_inventory(&self) -> Result<Vec<Map<String, Json>>> {
        self.with_search_conn(|conn| {
            let mut result = conn
                .query("CALL SHOW_INDEXES() RETURN *")
                .map_err(map_search_lbug)?;
            let columns = result.get_column_names();
            let mut rows = Vec::new();
            for values in result.by_ref() {
                let values = values.map_err(lbug::Error::from).map_err(map_search_lbug)?;
                let mut row = Map::new();
                for (name, value) in columns.iter().zip(values) {
                    row.insert(name.clone(), value_to_json(value));
                }
                rows.push(row);
            }
            Ok(rows)
        })
    }

    fn scalar(&self, sql: &str, params: Vec<(&str, Value)>) -> Result<Option<Json>> {
        Ok(self
            .query(sql, params)?
            .into_iter()
            .next()
            .and_then(|row| row.into_values().next()))
    }

    /// Full normalized DB dump: all node and relationship tables, sorted.
    pub fn dump_all(&self) -> Result<Json> {
        let mut dump = Map::new();
        for name in NODE_TABLES.iter().chain(REL_TABLES.iter()) {
            let node_sql = format!("MATCH (n:`{name}`) RETURN n");
            let rel_sql = format!("MATCH ()-[r:`{name}`]->() RETURN r");
            let rows = self
                .query(&node_sql, vec![])
                .or_else(|_| self.query(&rel_sql, vec![]))?;
            let mut values: Vec<Json> = rows
                .into_iter()
                .map(|row| row.into_values().next().unwrap_or(Json::Null))
                .collect();
            values.sort_by_key(|value| serde_json::to_string(value).unwrap_or_default());
            dump.insert((*name).to_string(), Json::Array(values));
        }
        Ok(Json::Object(dump))
    }

    pub fn get_by_id(&self, concept_id: &str) -> Result<Option<Json>> {
        let rows = self.query(
            "MATCH (c:Concept {id: $id}) RETURN c.*",
            vec![("id", Value::String(concept_id.into()))],
        )?;
        let Some(row) = rows.into_iter().next() else {
            return Ok(None);
        };
        let mut flat = Map::new();
        for (key, value) in row {
            let key = key.strip_prefix("c.").unwrap_or(&key).to_string();
            if key.starts_with("extra.") {
                continue;
            }
            flat.insert(key, value);
        }
        Ok(Some(public_concept(&flat)))
    }

    pub fn concept_raw(&self, concept_id: &str) -> Result<Option<Map<String, Json>>> {
        let rows = self.query(
            "MATCH (c:Concept {id: $id}) RETURN c.*",
            vec![("id", Value::String(concept_id.into()))],
        )?;
        Ok(rows.into_iter().next().map(|row| {
            row.into_iter()
                .map(|(key, value)| (key.strip_prefix("c.").unwrap_or(&key).to_string(), value))
                .collect()
        }))
    }

    pub fn node_exists(&self, id: &str) -> Result<bool> {
        for label in ["Concept", "Directory"] {
            let sql = format!("MATCH (n:{label} {{id: $id}}) RETURN n.id AS id LIMIT 1");
            if !self
                .query(&sql, vec![("id", Value::String(id.into()))])?
                .is_empty()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn list_directory(&self, directory_id: &str) -> Result<Vec<Json>> {
        let (dir_sql, concept_sql, params): (String, String, Vec<(&str, Value)>) =
            if directory_id.is_empty() {
                (
                    "MATCH (d:Directory) WHERE NOT EXISTS { MATCH (:Directory)-[:CONTAINS]->(d) } \
                     RETURN d.id AS id, 'Directory' AS type, d.id AS title"
                        .into(),
                    "MATCH (c:Concept) WHERE NOT EXISTS { MATCH (:Directory)-[:CONTAINS]->(c) } \
                     RETURN c.id AS id, c.type AS type, c.title AS title"
                        .into(),
                    vec![],
                )
            } else {
                (
                    "MATCH (p:Directory {id: $id})-[:CONTAINS]->(d:Directory) \
                     RETURN d.id AS id, 'Directory' AS type, d.id AS title"
                        .into(),
                    "MATCH (p:Directory {id: $id})-[:CONTAINS]->(c:Concept) \
                     RETURN c.id AS id, c.type AS type, c.title AS title"
                        .into(),
                    vec![("id", Value::String(directory_id.into()))],
                )
            };
        let mut out: Vec<Json> = self
            .query(&dir_sql, params.clone())?
            .into_iter()
            .map(Json::Object)
            .collect();
        out.extend(
            self.query(&concept_sql, params)?
                .into_iter()
                .map(Json::Object),
        );
        Ok(out)
    }

    pub fn get_chunks(&self, concept_id: &str) -> Result<Vec<Json>> {
        let rows = self.query(
            "MATCH (c:Concept {id: $cid})-[:PART_OF]->(k:Chunk)              RETURN k.* ORDER BY k.chunk_index",
            vec![("cid", Value::String(concept_id.into()))],
        )?;
        Ok(rows
            .into_iter()
            .map(|row| {
                let mut chunk = Map::new();
                for (key, value) in row {
                    let key = key.strip_prefix("k.").unwrap_or(&key).to_string();
                    if key != "embedding" {
                        chunk.insert(key, value);
                    }
                }
                chunk.entry("rrf_score").or_insert(Json::Null);
                chunk.entry("hub_score").or_insert(Json::Null);
                chunk.entry("final_score").or_insert(Json::Null);
                chunk.entry("parent_title").or_insert(Json::Null);
                chunk.entry("parent_type").or_insert(Json::Null);
                chunk
                    .entry("parent_tags")
                    .or_insert_with(|| Json::Array(Vec::new()));
                Json::Object(chunk)
            })
            .collect())
    }

    /// Walk `relationship` edges from `start_id`. `relationship` goes into the
    /// query text, so only the names listed here are accepted.
    pub fn traverse(
        &self,
        start_id: &str,
        relationship: &str,
        direction: &str,
        depth: i64,
        node_type: Option<&str>,
        link_kinds: Option<&[String]>,
    ) -> Result<Vec<Json>> {
        let depth = depth.clamp(1, 5);
        let target_label = match relationship {
            "CONTAINS" | "LINKS_TO" => "Concept",
            "PART_OF" => "Chunk",
            "INCLUDES_ASSET" => "ImageAsset",
            other => {
                return Err(
                    OkfError::new("BAD_VALUE", format!("unknown relationship '{other}'"))
                        .op("traverse"),
                );
            }
        };
        let (left, right) = match direction {
            "INCOMING" => ("<-", "-"),
            "BOTH" => ("-", "-"),
            _ => ("-", "->"),
        };
        if let Some(kinds) = link_kinds {
            let hop = format!(
                "MATCH (start){left}[r:{relationship}]{right}(target:{target_label}) \
                 WHERE start.id IN $ids AND r.kind IN $link_kinds RETURN target.*"
            );
            return self.walk_hops(&hop, start_id, depth, node_type, kinds);
        }
        let mut params: Vec<(&str, Value)> = vec![("start_id", Value::String(start_id.into()))];
        // The colon makes the name a relationship type; without it the name is
        // a variable and every relationship matches.
        let pattern = format!("{left}[:{relationship}*1..{depth}]{right}(target:{target_label})");
        let where_clause = if node_type.is_some() {
            "WHERE target.type = $node_type"
        } else {
            ""
        };
        if let Some(node_type) = node_type {
            params.push(("node_type", Value::String(node_type.into())));
        }
        let cypher = format!(
            "MATCH (start {{id: $start_id}}){pattern} {where_clause} RETURN target.* LIMIT 100"
        );
        self.node_rows(&cypher, params)
    }

    /// A walk filtered by edge kind, one hop per query. Ladybug refuses a
    /// parameter inside the edge predicate of a `*1..n` pattern, and the kinds
    /// are caller text that must not be written into the query.
    fn walk_hops(
        &self,
        hop: &str,
        start_id: &str,
        depth: i64,
        node_type: Option<&str>,
        kinds: &[String],
    ) -> Result<Vec<Json>> {
        let list = |items: &[String]| {
            Value::List(
                LogicalType::String,
                items.iter().cloned().map(Value::String).collect(),
            )
        };
        let mut frontier = vec![start_id.to_string()];
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for _ in 0..depth {
            if frontier.is_empty() {
                break;
            }
            let rows = self.node_rows(
                hop,
                vec![("ids", list(&frontier)), ("link_kinds", list(kinds))],
            )?;
            frontier.clear();
            for row in rows {
                let Some(id) = row.get("id").and_then(Json::as_str).map(str::to_string) else {
                    continue;
                };
                // `node_type` picks results, not the nodes walked through.
                let wanted =
                    node_type.is_none_or(|t| row.get("type").and_then(Json::as_str) == Some(t));
                if wanted && seen.insert(id.clone()) {
                    out.push(row);
                }
                frontier.push(id);
            }
        }
        out.truncate(100);
        Ok(out)
    }

    /// Nodes one edge of any relationship away from `start_id`, one label at a
    /// time: the hops a shortest path may take.
    pub(crate) fn neighbours(&self, start_id: &str, label: &str) -> Result<Vec<Json>> {
        let cypher = format!(
            "MATCH (start {{id: $start_id}})-[]-(target:{label}) RETURN target.* LIMIT 100"
        );
        self.node_rows(&cypher, vec![("start_id", Value::String(start_id.into()))])
    }

    /// `RETURN target.*` rows as plain nodes, the first row of each id.
    fn node_rows(&self, cypher: &str, params: Vec<(&str, Value)>) -> Result<Vec<Json>> {
        let rows = self.query(cypher, params)?;
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        for row in rows {
            let mut entry = Map::new();
            for (key, value) in row {
                let prop = key.split('.').next_back().unwrap_or(&key).to_string();
                entry.insert(prop, value);
            }
            if let Some(id) = entry.get("id").and_then(Json::as_str) {
                if !seen.insert(id.to_string()) {
                    continue;
                }
            }
            out.push(Json::Object(entry));
        }
        Ok(out)
    }

    /// Ancestry and sibling summary used by `read(include='context')`.
    pub fn context(&self, concept_id: &str, cap: i64) -> Result<(Vec<Json>, Vec<Json>)> {
        let ancestry = self.query(
            "MATCH (d:Directory)-[:CONTAINS*1..5]->(c:Concept {id: $cid}) \
             RETURN d.id AS id LIMIT 1",
            vec![("cid", Value::String(concept_id.into()))],
        )?;
        let parents = self.query(
            "MATCH (d:Directory)-[:CONTAINS]->(c:Concept {id: $cid}) \
             RETURN d.id AS parent_id",
            vec![("cid", Value::String(concept_id.into()))],
        )?;
        let (sql, params) = if let Some(parent) = parents
            .first()
            .and_then(|row| row.get("parent_id"))
            .and_then(Json::as_str)
        {
            (
                "MATCH (d:Directory {id: $pid})-[:CONTAINS]->(s:Concept) \
                 WHERE s.id <> $cid RETURN s.id AS id, s.title AS title, s.type AS type \
                 LIMIT $cap"
                    .to_string(),
                vec![
                    ("pid", Value::String(parent.to_string())),
                    ("cid", Value::String(concept_id.into())),
                    ("cap", Value::Int64(cap)),
                ],
            )
        } else {
            (
                "MATCH (c:Concept) \
                 WHERE c.id <> $cid \
                   AND NOT EXISTS { MATCH (:Directory)-[:CONTAINS]->(c) } \
                 RETURN c.id AS id, c.title AS title, c.type AS type LIMIT $cap"
                    .to_string(),
                vec![
                    ("cid", Value::String(concept_id.into())),
                    ("cap", Value::Int64(cap)),
                ],
            )
        };
        let siblings = self
            .query(&sql, params)?
            .into_iter()
            .map(Json::Object)
            .collect();
        Ok((ancestry.into_iter().map(Json::Object).collect(), siblings))
    }

    /// What a re-ingest needs about an asset already in the graph, in one
    /// read: the hash that decides whether the bytes changed, whether any are
    /// stored, and the text the row carries now.
    pub fn image_asset_fingerprint(&self, asset_id: &str) -> Result<Option<ImageAssetState>> {
        let rows = self.query(
            "MATCH (i:ImageAsset {id: $iid}) \
             RETURN i.content_hash AS hash, i.data AS data, \
                    i.alt_text AS alt_text, i.caption AS caption",
            vec![("iid", Value::String(asset_id.into()))],
        )?;
        let Some(row) = rows.into_iter().next() else {
            return Ok(None);
        };
        let hash = row
            .get("hash")
            .and_then(Json::as_str)
            .unwrap_or_default()
            .to_string();
        let has_data = match row.get("data") {
            Some(Json::Null) | None => false,
            Some(Json::String(text)) => text != "b''",
            Some(Json::Array(items)) => !items.is_empty(),
            Some(_) => true,
        };
        let text = |name: &str| {
            row.get(name)
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string()
        };
        Ok(Some(ImageAssetState {
            content_hash: hash,
            has_data,
            alt_text: text("alt_text"),
            caption: text("caption"),
        }))
    }

    /// Refresh the text an asset row carries, leaving its vector, hash and
    /// bytes alone: an alt-text edit changes no `vision_hash`, and no index
    /// covers these columns, so no epoch moves.
    pub fn set_image_asset_text(
        &self,
        asset_id: &str,
        alt_text: &str,
        caption: &str,
    ) -> Result<()> {
        self.write(
            "MATCH (i:ImageAsset {id: $iid}) SET i.alt_text = $alt, i.caption = $caption",
            vec![
                ("iid", Value::String(asset_id.into())),
                ("alt", Value::String(alt_text.into())),
                ("caption", Value::String(caption.into())),
            ],
        )
    }

    /// `(id, caption, alt_text, file_name)` of every ImageAsset, ordered by
    /// id. Never selects `data`: a demote re-encodes text, not bytes.
    pub fn image_demote_rows(&self) -> Result<Vec<(String, String, String, String)>> {
        let rows = self.query(
            "MATCH (i:ImageAsset) \
             RETURN i.id AS id, i.caption AS caption, i.alt_text AS alt_text, \
                    i.file_name AS file_name ORDER BY i.id",
            vec![],
        )?;
        Ok(rows
            .into_iter()
            .map(|row| {
                let text = |name: &str| {
                    row.get(name)
                        .and_then(Json::as_str)
                        .unwrap_or_default()
                        .to_string()
                };
                (
                    text("id"),
                    text("caption"),
                    text("alt_text"),
                    text("file_name"),
                )
            })
            .collect())
    }

    /// The lexicographically first concept linked to each ImageAsset. An
    /// asset can be linked from several concepts and the original index is
    /// not stored, so a rebuilt caption names one of them deterministically.
    pub fn first_concept_per_image(&self) -> Result<BTreeMap<String, String>> {
        let rows = self.query(
            "MATCH (c:Concept)-[:INCLUDES_ASSET]->(i:ImageAsset) \
             RETURN i.id AS id, c.id AS concept_id",
            vec![],
        )?;
        let mut first: BTreeMap<String, String> = BTreeMap::new();
        for row in rows {
            let Some(id) = row.get("id").and_then(Json::as_str) else {
                continue;
            };
            let concept = row
                .get("concept_id")
                .and_then(Json::as_str)
                .unwrap_or_default();
            match first.get(id) {
                Some(current) if current.as_str() <= concept => {}
                _ if concept.is_empty() => {}
                _ => {
                    first.insert(id.to_string(), concept.to_string());
                }
            }
        }
        Ok(first)
    }

    /// Write a demoted image row: the new vector, the text route, the caption
    /// it was encoded from and the hash that makes the next ingest skip it.
    pub fn write_demoted_image(
        &self,
        id: &str,
        caption: &str,
        content_hash: &str,
        vector: &[f32],
    ) -> Result<()> {
        let value = Value::List(
            LogicalType::Float,
            vector.iter().copied().map(Value::Float).collect(),
        );
        self.write(
            "MATCH (i:ImageAsset {id: $id}) SET i.embedding = $v, i.caption = $caption, \
             i.embed_route = 'text', i.content_hash = $hash",
            vec![
                ("id", Value::String(id.into())),
                ("v", value),
                ("caption", Value::String(caption.into())),
                ("hash", Value::String(content_hash.into())),
            ],
        )
    }

    /// The asset ids one concept links, read on an open transaction.
    ///
    /// A replacement detaches the concept and recreates it, which takes every
    /// `INCLUDES_ASSET` edge with it; the caller reads them first and links
    /// them back, so the image ingest that follows still sees what the document
    /// used to reference and can drop what it no longer does.
    pub fn linked_image_asset_ids_on(
        conn: &Connection<'_>,
        concept_id: &str,
    ) -> Result<Vec<String>> {
        let rows = Self::rows_on(
            conn,
            "MATCH (c:Concept {id: $cid})-[:INCLUDES_ASSET]->(i:ImageAsset) \
             RETURN i.id AS id ORDER BY i.id",
            vec![("cid", Value::String(concept_id.into()))],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| row.get("id")?.as_str().map(str::to_string))
            .collect())
    }

    pub fn image_asset_fingerprints_for_concept(
        &self,
        concept_id: &str,
    ) -> Result<Vec<(String, String)>> {
        let rows = self.query(
            "MATCH (c:Concept {id: $cid})-[:INCLUDES_ASSET]->(i:ImageAsset) \
             RETURN i.id AS id, i.content_hash AS hash",
            vec![("cid", Value::String(concept_id.into()))],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                Some((
                    row.get("id")?.as_str()?.to_string(),
                    row.get("hash")
                        .and_then(Json::as_str)
                        .unwrap_or_default()
                        .to_string(),
                ))
            })
            .collect())
    }

    pub fn delete_image_asset(&self, concept_id: &str, asset_id: &str) -> Result<()> {
        let removed =
            self.with_write_tx(|conn| Self::delete_image_asset_on(conn, concept_id, asset_id))?;
        if removed {
            self.remove_asset_files(asset_id);
        }
        Ok(())
    }

    /// Unlink one concept from an asset, and drop the asset only when no other
    /// concept still links it. The `*_on` form lets the caller do it in the
    /// same transaction as the `write_epoch` bump it needs.
    ///
    /// A dropped row is the last chance the image pins have: the probe and the
    /// pin deletion run here, inside the caller's transaction, so an unlink that
    /// takes the last vision row away also takes the pins that described it.
    ///
    /// Returns whether the row itself went with the link. The file copy is a
    /// cache of the row's `data` BLOB, so a caller that sees `true` deletes it
    /// — after this transaction committed, never inside it.
    pub fn delete_image_asset_on(
        conn: &Connection<'_>,
        concept_id: &str,
        asset_id: &str,
    ) -> Result<bool> {
        let existed = Self::image_asset_exists_on(conn, asset_id)?;
        Self::write_on(
            conn,
            "MATCH (c:Concept {id: $cid})-[r:INCLUDES_ASSET]->(i:ImageAsset {id: $iid}) \
             DELETE r \
             WITH i OPTIONAL MATCH (i)<-[:INCLUDES_ASSET]-(other:Concept) \
             WITH i, count(other) AS n WHERE n = 0 DELETE i",
            vec![
                ("cid", Value::String(concept_id.into())),
                ("iid", Value::String(asset_id.into())),
            ],
        )?;
        Self::clear_image_pins_if_unused_on(conn)?;
        Self::image_asset_removed_on(conn, existed, asset_id)
    }

    /// Drop one asset that no concept links any more, and the image pins with
    /// it when it held the last vision vector. A purge deletes the concept
    /// first, so the links are gone before the rows are: the guard here is the
    /// only reference count left.
    ///
    /// Returns whether a row was actually removed: another concept may still
    /// link it, and then both the row and its file have to stay.
    pub fn delete_orphan_image_asset_on(conn: &Connection<'_>, asset_id: &str) -> Result<bool> {
        let existed = Self::image_asset_exists_on(conn, asset_id)?;
        Self::write_on(
            conn,
            "MATCH (i:ImageAsset {id: $id}) WHERE NOT (i)<-[:INCLUDES_ASSET]-() DELETE i",
            vec![("id", Value::String(asset_id.into()))],
        )?;
        Self::clear_image_pins_if_unused_on(conn)?;
        Self::image_asset_removed_on(conn, existed, asset_id)
    }

    /// Whether an image row with this id exists, read on an open transaction
    /// (the removal paths ask before and after their own `DELETE`).
    fn image_asset_exists_on(conn: &Connection<'_>, asset_id: &str) -> Result<bool> {
        let stored = Self::scalar_on(
            conn,
            "MATCH (i:ImageAsset {id: $id}) RETURN count(i) AS n",
            vec![("id", Value::String(asset_id.into()))],
        )?
        .and_then(|value| value.as_i64())
        .unwrap_or(0);
        Ok(stored > 0)
    }

    /// The removal paths' answer: the row was there before the `DELETE` and is
    /// gone after it. A row that was never there is not "removed", so its file
    /// (if an older graph left one) is not the business of this call.
    fn image_asset_removed_on(
        conn: &Connection<'_>,
        existed: bool,
        asset_id: &str,
    ) -> Result<bool> {
        Ok(existed && !Self::image_asset_exists_on(conn, asset_id)?)
    }

    /// Delete the `_assets` copies of an image row's bytes in every configured
    /// root, after the transaction that removed the row committed.
    ///
    /// The row keeps its own copy of the bytes in `data`, and the id is the
    /// file name, so no root's file is needed once no row carries the id. Only
    /// a *content-addressed* file is ever removed: `<root>/_assets/<id>` with
    /// the id shape `kind="image"` writes **and** bytes that hash to the hex
    /// part of that name (`remove_asset_file` is the guard). A file a user
    /// placed in `_assets` for a markdown reference is data, not a cache, and
    /// stays even when a row with its name goes. A failed delete is a warning.
    /// Returns how many files it removed.
    pub fn remove_asset_files(&self, asset_id: &str) -> usize {
        crate::roots::Roots::from_settings(&self.settings)
            .all_roots()
            .into_iter()
            .filter(|(_, root)| crate::image_ingest::remove_asset_file(root, asset_id))
            .count()
    }

    /// The ids of every image row no concept links any more: what a graph
    /// keeps after a replacement lost the links before the rows could be
    /// reference counted. Reads ids rather than a count because the sweep has
    /// to know which rows to delete.
    pub fn orphan_image_asset_ids_on(conn: &Connection<'_>) -> Result<Vec<String>> {
        let rows = Self::rows_on(
            conn,
            "MATCH (i:ImageAsset) WHERE NOT (i)<-[:INCLUDES_ASSET]-() RETURN i.id AS id",
            vec![],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| row.get("id")?.as_str().map(str::to_string))
            .collect())
    }

    /// Delete every image row no concept links, and the image pins with the
    /// last vision one.
    ///
    /// One transaction for the whole sweep: a partial sweep must not clear pins
    /// a row it never reached still needs, and the pin rule then runs once,
    /// when the last vision row goes. The `_assets` files of the rows it
    /// removed go after that transaction committed. Returns how many rows it
    /// removed.
    pub fn sweep_orphan_image_assets(&self) -> Result<u64> {
        let removed: Vec<String> = self.with_write_tx(|conn| {
            let mut removed = Vec::new();
            for id in Self::orphan_image_asset_ids_on(conn)? {
                if Self::delete_orphan_image_asset_on(conn, &id)? {
                    removed.push(id);
                }
            }
            Ok(removed)
        })?;
        for id in &removed {
            self.remove_asset_files(id);
        }
        Ok(removed.len() as u64)
    }

    /// The route an image row is stored on, or `None` for a row that does not
    /// exist yet. Ingest asks before it overwrites a row: a vision row rewritten
    /// as a caption row is the last vision vector going away.
    pub fn image_asset_route_on(conn: &Connection<'_>, asset_id: &str) -> Result<Option<String>> {
        Ok(Self::scalar_on(
            conn,
            "MATCH (i:ImageAsset {id: $id}) RETURN i.embed_route AS route",
            vec![("id", Value::String(asset_id.into()))],
        )?
        .and_then(|value| value.as_str().map(str::to_string)))
    }

    pub fn link_image_asset(&self, concept_id: &str, asset_id: &str) -> Result<()> {
        self.with_write_conn(|conn| Self::link_image_asset_on(conn, concept_id, asset_id))
    }

    pub fn link_image_asset_on(
        conn: &Connection<'_>,
        concept_id: &str,
        asset_id: &str,
    ) -> Result<()> {
        Self::write_on(
            conn,
            "MATCH (c:Concept {id: $cid}), (i:ImageAsset {id: $iid}) \
             MERGE (c)-[:INCLUDES_ASSET]->(i)",
            vec![
                ("cid", Value::String(concept_id.into())),
                ("iid", Value::String(asset_id.into())),
            ],
        )
    }

    /// Write one image row whether or not it exists, on an open transaction.
    ///
    /// `MERGE` on the primary key is what makes a shared `okf-asset://` row
    /// writable from a second document: `CREATE` refuses the id the first
    /// document already wrote, and deleting first would leave every importing
    /// document's link (and the row) missing between two auto-committed
    /// statements. Ladybug accepts `SET i.embedding` while `image_omni_idx`
    /// exists and reflects the new vector in the index, so no index dance is
    /// needed here.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_image_asset_on(
        conn: &Connection<'_>,
        id: &str,
        file_name: &str,
        mime_type: &str,
        alt_text: &str,
        caption: &str,
        route: &str,
        content_hash: &str,
        data: &[u8],
        vector: &[f32],
    ) -> Result<()> {
        Self::write_on(
            conn,
            "MERGE (i:ImageAsset {id: $id}) \
             SET i.file_name = $file_name, i.mime_type = $mime_type, \
             i.alt_text = $alt_text, i.caption = $caption, \
             i.embed_route = $route, i.content_hash = $hash, \
             i.data = $data, i.embedding = $embedding",
            vec![
                ("id", Value::String(id.into())),
                ("file_name", Value::String(file_name.into())),
                ("mime_type", Value::String(mime_type.into())),
                ("alt_text", Value::String(alt_text.into())),
                ("caption", Value::String(caption.into())),
                ("route", Value::String(route.into())),
                ("hash", Value::String(content_hash.into())),
                ("data", Value::Blob(data.to_vec())),
                (
                    "embedding",
                    Value::List(
                        LogicalType::Float,
                        vector.iter().copied().map(Value::Float).collect(),
                    ),
                ),
            ],
        )
    }

    pub fn count_image_assets(&self) -> Result<i64> {
        Ok(self
            .scalar("MATCH (i:ImageAsset) RETURN count(i) AS n", vec![])?
            .and_then(|value| value.as_i64())
            .unwrap_or(0))
    }

    pub fn file_hash_keys_for_concept(&self, concept_id: &str) -> Result<Vec<String>> {
        let rows = self.query(
            "MATCH (f:FileHash {concept_id: $cid}) RETURN f.path AS p",
            vec![("cid", Value::String(concept_id.into()))],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| row.get("p").and_then(Json::as_str).map(str::to_string))
            .collect())
    }

    /// Absolute candidates for a FileHash key. Named roots own `@alias/...`
    /// keys; the primary root remains the fallback for bare keys and unknown
    /// aliases, matching Python's `_resolve_file_paths`.
    pub fn resolve_file_paths(&self, key: &str) -> Vec<PathBuf> {
        crate::roots::Roots::from_settings(&self.settings).resolve_key(key)
    }

    pub fn source_file_for_concept(&self, concept_id: &str) -> Result<Option<PathBuf>> {
        for key in self.file_hash_keys_for_concept(concept_id)? {
            if let Some(path) = self
                .resolve_file_paths(&key)
                .into_iter()
                .find(|p| p.is_file())
            {
                return Ok(Some(path));
            }
        }
        Ok(None)
    }

    pub fn reembed_texts(&self, table: &str) -> Result<Vec<(String, String)>> {
        let sql = if table == "concept" {
            "MATCH (c:Concept) RETURN c.id AS id, c.title AS t,              c.description AS d, c.body AS b"
        } else {
            "MATCH (k:Chunk) RETURN k.id AS id, k.chunk_text AS t"
        };
        let rows = self.query(sql, vec![])?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_str()?.to_string();
                let text = if table == "concept" {
                    [
                        row.get("t").and_then(Json::as_str).unwrap_or(""),
                        row.get("d").and_then(Json::as_str).unwrap_or(""),
                        row.get("b").and_then(Json::as_str).unwrap_or(""),
                    ]
                    .join(" ")
                } else {
                    row.get("t")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_string()
                };
                (!text.trim().is_empty()).then_some((id, text))
            })
            .collect())
    }

    pub fn set_reembedded_vector(&self, table: &str, id: &str, vector: &[f32]) -> Result<()> {
        let value = Value::List(
            LogicalType::Float,
            vector.iter().copied().map(Value::Float).collect(),
        );
        let sql = if table == "concept" {
            "MATCH (c:Concept {id: $id}) SET c.embedding = $v"
        } else {
            "MATCH (k:Chunk {id: $id}) SET k.embedding = $v"
        };
        self.write(sql, vec![("id", Value::String(id.into())), ("v", value)])
    }

    /// `(caption, vision)` row counts for the images a reembed has to think
    /// about. It reads routes, never `data` or the vectors: a row on the
    /// `text` route holds a caption encoded by the text engine, and every
    /// other row holds a vector from some vision space.
    pub fn count_image_routes(&self) -> Result<(i64, i64)> {
        let total = self.count_image_assets()?;
        let caption = self
            .scalar(
                "MATCH (i:ImageAsset) WHERE i.embed_route = 'text' RETURN count(i) AS n",
                vec![],
            )?
            .and_then(|value| value.as_i64())
            .unwrap_or(0);
        Ok((caption, total - caption))
    }

    /// Whether one row holds a vector from a vision space. `embed_route` carries
    /// no index, so this asks for one id instead of a count: the scan stops at
    /// the first match.
    pub fn has_vision_rows(&self) -> Result<bool> {
        self.with_conn(Self::has_vision_rows_on)
    }

    /// The [`Store::has_vision_rows`] probe on an open transaction: the pin
    /// writes and every image removal ask it whether the pins still describe a
    /// stored vector before they move or delete them.
    pub fn has_vision_rows_on(conn: &Connection<'_>) -> Result<bool> {
        Ok(Self::scalar_on(
            conn,
            "MATCH (i:ImageAsset) WHERE i.embed_route = 'vision-onnx' \
             RETURN i.id AS id LIMIT 1",
            vec![],
        )?
        .is_some())
    }

    /// How many rows hold a vector from a vision space, counted on an open
    /// connection so a pin write can ask inside its own transaction whether any
    /// stored vector depends on the pins it is about to move.
    pub fn vision_rows_on(conn: &Connection<'_>) -> Result<i64> {
        Ok(Self::scalar_on(
            conn,
            "MATCH (i:ImageAsset) WHERE i.embed_route = 'vision-onnx' RETURN count(i) AS n",
            vec![],
        )?
        .and_then(|value| value.as_i64())
        .unwrap_or(0))
    }

    /// `(id, caption)` of every ImageAsset on the text route. Never selects
    /// `data`: a caption reembed encodes text, not bytes.
    pub fn reembed_image_captions(&self) -> Result<Vec<(String, String)>> {
        let rows = self.query(
            "MATCH (i:ImageAsset) WHERE i.embed_route = 'text' \
             RETURN i.id AS id, i.caption AS caption ORDER BY i.id",
            vec![],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_str()?.to_string();
                let caption = row
                    .get("caption")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_string();
                (!caption.trim().is_empty()).then_some((id, caption))
            })
            .collect())
    }

    /// Write one ImageAsset vector. Vision rows are written by the vision
    /// lane, never here: a reembed only re-encodes captions.
    pub fn set_reembedded_image_vector(&self, id: &str, vector: &[f32]) -> Result<()> {
        let value = Value::List(
            LogicalType::Float,
            vector.iter().copied().map(Value::Float).collect(),
        );
        self.write(
            "MATCH (i:ImageAsset {id: $id}) SET i.embedding = $v",
            vec![("id", Value::String(id.into())), ("v", value)],
        )
    }

    /// One keyset page of vision rows for `images=reembed`: `(id, data,
    /// content_hash)` of the rows after `last`, in id order.
    ///
    /// `query` renders a blob as a Python `bytes` literal, which cannot be
    /// hashed or decoded, so this reads the raw `Value`s. Paging keeps a
    /// graph's worth of images out of memory, and the id cursor keeps it
    /// stable while the page is being rewritten.
    pub fn image_vision_page(
        &self,
        last: &str,
        limit: i64,
    ) -> Result<Vec<(String, Vec<u8>, String)>> {
        self.with_conn(|conn| {
            let mut stmt = conn
                .prepare(
                    "MATCH (i:ImageAsset) WHERE i.embed_route = 'vision-onnx' \
                     AND i.id > $last RETURN i.id AS id, i.data AS data, \
                     i.content_hash AS hash ORDER BY i.id LIMIT $batch",
                )
                .map_err(map_lbug)?;
            let mut result = conn
                .execute(
                    &mut stmt,
                    vec![
                        ("last", Value::String(last.into())),
                        ("batch", Value::Int64(limit)),
                    ],
                )
                .map_err(map_lbug)?;
            let columns = result.get_column_names();
            let mut rows = Vec::new();
            for values in result.by_ref() {
                let values = values.map_err(lbug::Error::from).map_err(map_lbug)?;
                let mut id = String::new();
                let mut data = Vec::new();
                let mut hash = String::new();
                for (name, value) in columns.iter().zip(values) {
                    match name.as_str() {
                        "id" => {
                            if let Value::String(text) = value {
                                id = text;
                            }
                        }
                        "hash" => {
                            if let Value::String(text) = value {
                                hash = text;
                            }
                        }
                        "data" => {
                            if let Value::Blob(bytes) = value {
                                data = bytes;
                            }
                        }
                        _ => {}
                    }
                }
                rows.push((id, data, hash));
            }
            Ok(rows)
        })
    }

    /// The vision rows whose stored bytes are missing: `(ids, total)`, at most
    /// `limit` ids. Such a row can never be re-encoded from its own bytes, so
    /// the reembed planner refuses instead of demoting it.
    pub fn image_vision_missing_blobs(&self, limit: i64) -> Result<(Vec<String>, i64)> {
        let rows = self.query(
            "MATCH (i:ImageAsset) WHERE i.embed_route = 'vision-onnx' \
             AND (i.data IS NULL OR octet_length(i.data) = 0) RETURN i.id AS id ORDER BY i.id",
            vec![],
        )?;
        let ids: Vec<String> = rows
            .iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();
        let total = ids.len() as i64;
        Ok((ids.into_iter().take(limit.max(0) as usize).collect(), total))
    }

    /// Write a re-encoded vision row: the new vector and the hash that tells
    /// the next run its bytes are done.
    pub fn set_reembedded_vision_row(
        &self,
        id: &str,
        content_hash: &str,
        vector: &[f32],
    ) -> Result<()> {
        let value = Value::List(
            LogicalType::Float,
            vector.iter().copied().map(Value::Float).collect(),
        );
        self.write(
            "MATCH (i:ImageAsset {id: $id}) SET i.embedding = $v, i.content_hash = $hash",
            vec![
                ("id", Value::String(id.into())),
                ("v", value),
                ("hash", Value::String(content_hash.into())),
            ],
        )
    }

    pub fn drop_text_vector_indexes(&self) -> Result<()> {
        self.with_write_conn(|conn| {
            for sql in [
                "CALL DROP_VECTOR_INDEX('Concept', 'concept_embedding')",
                "CALL DROP_VECTOR_INDEX('Chunk', 'chunk_embedding')",
            ] {
                let _ = conn.query(sql);
            }
            Ok(())
        })
    }

    /// Drop only the image index: a caption reembed rewrites vectors the
    /// `image_omni_idx` HNSW graph was built from.
    pub fn drop_image_vector_index(&self) -> Result<()> {
        self.with_write_conn(|conn| {
            let _ = conn.query("CALL DROP_VECTOR_INDEX('ImageAsset', 'image_omni_idx')");
            Ok(())
        })
    }

    pub fn diagnostic_concepts(&self) -> Result<Vec<Map<String, Json>>> {
        self.query(
            "MATCH (c:Concept) RETURN c.id AS id, c.title AS title, \
             c.type AS type, c.body AS body",
            vec![],
        )
    }

    pub fn diagnostic_edges(&self) -> Result<Vec<(String, String)>> {
        let rows = self.query(
            "MATCH (a:Concept)-[:LINKS_TO]->(b:Concept) \
             RETURN a.id AS src, b.id AS dst",
            vec![],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                Some((
                    row.get("src")?.as_str()?.to_string(),
                    row.get("dst")?.as_str()?.to_string(),
                ))
            })
            .collect())
    }

    pub fn list_images(&self, concept_id: &str) -> Result<Vec<Json>> {
        let rows = self.query(
            "MATCH (c:Concept {id: $cid})-[:INCLUDES_ASSET]->(i:ImageAsset) \
             RETURN i.id AS id, i.file_name AS file_name, i.mime_type AS mime_type, \
                    i.alt_text AS alt_text, i.embed_route AS embed_route",
            vec![("cid", Value::String(concept_id.into()))],
        )?;
        Ok(rows.into_iter().map(Json::Object).collect())
    }

    pub fn get_image(&self, asset_id: &str) -> Result<Option<Json>> {
        let rows = self.query(
            "MATCH (i:ImageAsset {id: $iid}) \
             RETURN i.id AS id, i.file_name AS file_name, i.mime_type AS mime_type, \
                    i.alt_text AS alt_text, i.embed_route AS embed_route, i.data AS data",
            vec![("iid", Value::String(asset_id.into()))],
        )?;
        let Some(mut row) = rows.into_iter().next() else {
            return Ok(None);
        };
        let data = row.remove("data").unwrap_or(Json::Null);
        let encoded = match data {
            Json::String(s) => parse_python_bytes(&s)
                .map(|raw| base64::Engine::encode(&base64::engine::general_purpose::STANDARD, raw)),
            Json::Array(bytes) => {
                let raw: Vec<u8> = bytes
                    .iter()
                    .filter_map(|v| v.as_u64().map(|n| n as u8))
                    .collect();
                Some(base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    raw,
                ))
            }
            _ => None,
        };
        row.insert("data".into(), encoded.map_or(Json::Null, Json::String));
        Ok(Some(Json::Object(row)))
    }

    pub fn list_deleted(&self) -> Result<Vec<Json>> {
        let rows = self.query(
            "MATCH (d:DeletedConcept) \
             RETURN d.original_id AS id, d.title AS title, d.deleted_at AS deleted_at, \
                    d.type AS type ORDER BY d.deleted_at DESC",
            vec![],
        )?;
        let now = crate::model::local_now_datetime();
        Ok(rows
            .into_iter()
            .map(|row| {
                let deleted_at = row
                    .get("deleted_at")
                    .and_then(Json::as_str)
                    .unwrap_or_default()
                    .to_string();
                let parsed = crate::model::PyDateTime::parse(&deleted_at);
                let age = parsed
                    .map(|value| (now.as_naive() - value.as_naive()).as_seconds_f64())
                    .unwrap_or(0.0);
                serde_json::json!({
                    "concept_id": row.get("id").cloned().unwrap_or(Json::Null),
                    "title": row.get("title").cloned().unwrap_or(Json::Null),
                    "type": row.get("type").cloned().unwrap_or(Json::Null),
                    "deleted_at": deleted_at,
                    "age_seconds": age,
                    "recoverable": age <= 24.0 * 60.0 * 60.0,
                })
            })
            .collect())
    }

    pub fn list_broken_links(&self) -> Result<Vec<Json>> {
        let rows = self.query(
            "MATCH (b:BrokenLink) RETURN b.source_id AS source, b.target_id AS target, \
             b.timestamp AS timestamp, b.kind AS kind, b.reason AS reason, \
             b.candidates AS candidates, b.id AS id, b.raw AS raw \
             ORDER BY b.timestamp, b.id",
            vec![],
        )?;
        Ok(rows
            .into_iter()
            .map(|row| {
                let candidates = row
                    .get("candidates")
                    .and_then(Json::as_str)
                    .and_then(|text| serde_json::from_str::<Vec<Json>>(text).ok())
                    .unwrap_or_default();
                let mut out = Map::new();
                for (key, value) in row {
                    if key != "candidates" {
                        out.insert(key, value);
                    }
                }
                out.insert("candidates".into(), Json::Array(candidates));
                out.insert(
                    "kind".into(),
                    Json::String(
                        out.get("kind")
                            .and_then(Json::as_str)
                            .filter(|value| !value.is_empty())
                            .unwrap_or("mention")
                            .to_string(),
                    ),
                );
                out.insert(
                    "reason".into(),
                    Json::String(
                        out.get("reason")
                            .and_then(Json::as_str)
                            .filter(|value| !value.is_empty())
                            .unwrap_or("missing")
                            .to_string(),
                    ),
                );
                Json::Object(out)
            })
            .collect())
    }

    pub fn clear_broken_from(&self, source: &str) -> Result<()> {
        self.write(
            "MATCH (b:BrokenLink {source_id: $s}) DELETE b",
            vec![("s", Value::String(source.into()))],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_broken_link(
        &self,
        source: &str,
        recorded: &str,
        kind: &str,
        reason: &str,
        candidates_json: &str,
        raw: &str,
        timestamp: Value,
    ) -> Result<()> {
        let mut id = format!("{source}\u{2192}{recorded}");
        if kind != "mention" {
            id.push_str(&format!("#{kind}"));
        }
        self.write(
            "MERGE (b:BrokenLink {id: $id}) SET b.source_id = $s, b.target_id = $t, \
             b.timestamp = $ts, b.kind = $k, b.reason = $r, b.candidates = $c, b.raw = $raw",
            vec![
                ("id", Value::String(id)),
                ("s", Value::String(source.into())),
                ("t", Value::String(recorded.into())),
                ("ts", timestamp),
                ("k", Value::String(kind.into())),
                ("r", Value::String(reason.into())),
                (
                    "c",
                    if candidates_json.is_empty() {
                        Value::Null(LogicalType::String)
                    } else {
                        Value::String(candidates_json.into())
                    },
                ),
                ("raw", Value::String(raw.into())),
            ],
        )
    }

    pub fn update_broken_reason(
        &self,
        id: &str,
        reason: &str,
        candidates_json: &str,
    ) -> Result<()> {
        self.write(
            "MATCH (b:BrokenLink {id: $id}) SET b.reason = $r, b.candidates = $c",
            vec![
                ("id", Value::String(id.into())),
                ("r", Value::String(reason.into())),
                (
                    "c",
                    if candidates_json.is_empty() {
                        Value::Null(LogicalType::String)
                    } else {
                        Value::String(candidates_json.into())
                    },
                ),
            ],
        )
    }

    pub fn delete_broken_link(&self, id: &str) -> Result<()> {
        self.write(
            "MATCH (b:BrokenLink {id: $id}) DELETE b",
            vec![("id", Value::String(id.into()))],
        )
    }

    pub fn link_concepts(&self, source: &str, target: &str, kind: &str) -> Result<()> {
        self.write(
            "MATCH (a:Concept {id: $s}), (b:Concept {id: $t}) \
             MERGE (a)-[:LINKS_TO {kind: $k}]->(b)",
            vec![
                ("s", Value::String(source.into())),
                ("t", Value::String(target.into())),
                ("k", Value::String(kind.into())),
            ],
        )
    }

    pub fn incoming_links(&self, ids: &[&str]) -> Result<Vec<(String, String, String)>> {
        let values = ids.iter().map(|id| Value::String((*id).into())).collect();
        let rows = self.query(
            "MATCH (s:Concept)-[r:LINKS_TO]->(c:Concept) \
             WHERE c.id IN $ids AND NOT s.id IN $ids \
             RETURN s.id AS source, c.id AS target, r.kind AS kind",
            vec![("ids", Value::List(LogicalType::String, values))],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                Some((
                    row.get("source")?.as_str()?.to_string(),
                    row.get("target")?.as_str()?.to_string(),
                    row.get("kind")
                        .and_then(Json::as_str)
                        .filter(|value| !value.is_empty())
                        .unwrap_or("mention")
                        .to_string(),
                ))
            })
            .collect())
    }

    pub fn export_concepts(&self) -> Result<Vec<Json>> {
        let rows = self.query("MATCH (c:Concept) RETURN c.*", vec![])?;
        Ok(rows
            .into_iter()
            .map(|row| {
                let flat: Map<String, Json> = row
                    .into_iter()
                    .map(|(key, value)| (key.strip_prefix("c.").unwrap_or(&key).to_string(), value))
                    .collect();
                public_concept(&flat)
            })
            .collect())
    }

    pub fn link_titles(&self, concept_id: &str, outgoing: bool) -> Result<Vec<(String, String)>> {
        let sql = if outgoing {
            "MATCH (s:Concept {id: $id})-[:LINKS_TO]->(t:Concept) \
             RETURN t.id AS id, t.title AS title ORDER BY t.title"
        } else {
            "MATCH (s:Concept)-[:LINKS_TO]->(t:Concept {id: $id}) \
             RETURN s.id AS id, s.title AS title ORDER BY s.title"
        };
        Ok(self
            .query(sql, vec![("id", Value::String(concept_id.into()))])?
            .into_iter()
            .filter_map(|row| {
                Some((
                    row.get("id")?.as_str()?.to_string(),
                    row.get("title")
                        .and_then(Json::as_str)
                        .unwrap_or_default()
                        .to_string(),
                ))
            })
            .collect())
    }

    pub fn link_index(&self) -> Result<Vec<Json>> {
        Ok(self
            .query(
                "MATCH (c:Concept) RETURN c.id AS id, c.title AS title, c.extra AS extra",
                vec![],
            )?
            .into_iter()
            .map(Json::Object)
            .collect())
    }

    pub fn counts(&self) -> Result<(i64, i64)> {
        let concepts = self
            .scalar("MATCH (c:Concept) RETURN count(c) AS n", vec![])?
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let chunks = self
            .scalar("MATCH (k:Chunk) RETURN count(k) AS n", vec![])?
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        Ok((concepts, chunks))
    }

    /// Persisted directory hashes for delta detection.
    pub fn dir_hashes(&self) -> Result<BTreeMap<String, (String, String)>> {
        let rows = self.query(
            "MATCH (d:DirHash) RETURN d.path AS path, d.hash AS hash, d.files AS files",
            vec![],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                let path = row.get("path")?.as_str()?.to_string();
                let hash = row
                    .get("hash")
                    .and_then(Json::as_str)
                    .unwrap_or_default()
                    .to_string();
                let files = row
                    .get("files")
                    .and_then(Json::as_str)
                    .unwrap_or_default()
                    .to_string();
                Some((path, (hash, files)))
            })
            .collect())
    }

    pub fn set_dir_hash(&self, path: &str, hash: &str, files_json: &str) -> Result<()> {
        self.write(
            "MERGE (d:DirHash {path: $p}) SET d.hash = $h, d.files = $f",
            vec![
                ("p", Value::String(path.into())),
                ("h", Value::String(hash.into())),
                ("f", Value::String(files_json.into())),
            ],
        )
    }

    /// Persisted file hashes for delta detection: path -> (hash, concept id).
    pub fn file_hashes(&self) -> Result<BTreeMap<String, (String, String)>> {
        let rows = self.query(
            "MATCH (f:FileHash) RETURN f.path AS path, f.hash AS hash, f.concept_id AS cid",
            vec![],
        )?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                let path = row.get("path")?.as_str()?.to_string();
                let hash = row
                    .get("hash")
                    .and_then(Json::as_str)
                    .unwrap_or_default()
                    .to_string();
                let cid = row
                    .get("cid")
                    .and_then(Json::as_str)
                    .unwrap_or_default()
                    .to_string();
                Some((path, (hash, cid)))
            })
            .collect())
    }

    pub fn set_file_hash(&self, path: &str, hash: &str, concept_id: &str, dir: &str) -> Result<()> {
        self.write(
            "MERGE (f:FileHash {path: $p}) SET f.hash = $h, f.concept_id = $c, f.dir = $d",
            vec![
                ("p", Value::String(path.into())),
                ("h", Value::String(hash.into())),
                ("c", Value::String(concept_id.into())),
                ("d", Value::String(dir.into())),
            ],
        )
    }

    pub(crate) fn set_file_hash_on(
        conn: &Connection<'_>,
        path: &str,
        hash: &str,
        concept_id: &str,
        dir: &str,
    ) -> Result<()> {
        Self::write_on(
            conn,
            "MERGE (f:FileHash {path: $p}) SET f.hash = $h, f.concept_id = $c, f.dir = $d",
            vec![
                ("p", Value::String(path.into())),
                ("h", Value::String(hash.into())),
                ("c", Value::String(concept_id.into())),
                ("d", Value::String(dir.into())),
            ],
        )
    }

    pub fn dir_hash_files(&self, path: &str) -> Result<Option<String>> {
        Ok(self
            .scalar(
                "MATCH (d:DirHash {path: $p}) RETURN d.files AS f",
                vec![("p", Value::String(path.into()))],
            )?
            .and_then(|value| value.as_str().map(str::to_string)))
    }

    pub fn set_dir_hash_files(&self, path: &str, files_json: &str) -> Result<()> {
        self.write(
            "MATCH (d:DirHash {path: $p}) SET d.files = $f",
            vec![
                ("p", Value::String(path.into())),
                ("f", Value::String(files_json.into())),
            ],
        )
    }

    pub fn delete_dir_hash(&self, path: &str) -> Result<()> {
        self.write(
            "MATCH (d:DirHash {path: $p}) DELETE d",
            vec![("p", Value::String(path.into()))],
        )
    }

    pub fn delete_deleted_path(&self, path: &str) -> Result<()> {
        self.write(
            "MATCH (d:DeletedPath {path: $p}) DELETE d",
            vec![("p", Value::String(path.into()))],
        )
    }

    pub fn live_dir_keys(&self) -> Result<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        for sql in [
            "MATCH (f:FileHash) RETURN f.dir AS dir",
            "MATCH (d:DeletedPath) RETURN d.dir AS dir",
        ] {
            for row in self.query(sql, vec![])? {
                if let Some(dir) = row.get("dir").and_then(Json::as_str) {
                    out.insert(dir.to_string());
                }
            }
        }
        Ok(out)
    }

    pub fn forget_file_hash(&self, path: &str) -> Result<()> {
        self.write(
            "MATCH (f:FileHash {path: $p}) DELETE f",
            vec![("p", Value::String(path.into()))],
        )
    }

    pub fn pending_deletions(&self) -> Result<Vec<String>> {
        Ok(self
            .query(
                "MATCH (d:DeletedPath) RETURN d.path AS p ORDER BY d.path",
                vec![],
            )?
            .into_iter()
            .filter_map(|row| row.get("p").and_then(Json::as_str).map(str::to_string))
            .collect())
    }

    pub fn record_deleted_path(&self, path: &str, detected_at: i64) -> Result<()> {
        let dir = Path::new(path)
            .parent()
            .map(|value| value.to_string_lossy().into_owned())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| ".".into());
        self.write(
            "MERGE (d:DeletedPath {path: $p}) SET d.detected_at = $t, d.dir = $d",
            vec![
                ("p", Value::String(path.into())),
                ("t", Value::Int64(detected_at)),
                ("d", Value::String(dir)),
            ],
        )
    }

    pub fn meta_text(&self, key: &str) -> Result<Option<String>> {
        let value = self.scalar(
            "MATCH (m:MetaText {key: $key}) RETURN m.value AS v",
            vec![("key", Value::String(key.into()))],
        )?;
        Ok(value.and_then(|v| v.as_str().map(str::to_string)))
    }

    pub fn meta_int(&self, key: &str) -> Result<Option<i64>> {
        let value = self.scalar(
            "MATCH (m:Meta {key: $key}) RETURN m.value AS v",
            vec![("key", Value::String(key.into()))],
        )?;
        Ok(value.and_then(|v| v.as_i64()))
    }

    pub fn pin_info(&self) -> Result<Json> {
        let model_id = self.meta_text("embedding_model")?;
        let space = self.meta_text("embedding_space")?;
        let precision = self
            .meta_int("embedding_precision")?
            .and_then(|n| match n {
                8 => Some("int8"),
                16 => Some("fp16"),
                32 => Some("fp32"),
                _ => None,
            })
            .map(str::to_string);
        let (concepts, chunks) = self.counts()?;
        let configured_precision = if self.settings.precision == "auto" {
            None
        } else {
            Some(self.settings.precision.clone())
        };
        // An external vision host names its model over HTTP, so with no
        // explicit image_model_id the configured model is unknown until the
        // lane opens. Reporting a guessed default here would mark a stored
        // host pin as a mismatch before anything asked the host.
        let configured_image_model = if self.settings.image_backend == "none" {
            None
        } else {
            match &self.settings.image_model_id {
                Some(model) => Some(model.clone()),
                None if self.settings.image_backend == "external" => None,
                None => Some(crate::embed::default_image_model_id(
                    &self.settings.model_id,
                )),
            }
        };
        let pinned_image_model = self.meta_text("embedding_image_model")?;
        let pinned_image_precision = match self.meta_int("embedding_image_precision")? {
            Some(8) => Some("int8".to_string()),
            Some(16) => Some("fp16".to_string()),
            Some(32) => Some("fp32".to_string()),
            Some(other) => Some(other.to_string()),
            None => None,
        };
        // Image pins constrain the graph only while a vision row holds a vector
        // from them: ingest replaces a pin nothing depends on, and the reembed
        // planner ignores them with no vision row. So a leftover pin reports no
        // mismatch, while the pinned values stay readable in `image`.
        let vision_rows = self.has_vision_rows()?;
        let image_mismatch = if vision_rows
            && pinned_image_model.is_some()
            && configured_image_model
                .as_deref()
                .is_some_and(|configured| pinned_image_model.as_deref() != Some(configured))
        {
            vec!["model_id"]
        } else {
            vec![]
        };
        let mismatch = if !image_mismatch.is_empty() {
            vec!["image_model_id"]
        } else if model_id.is_some() && model_id.as_deref() != Some(&self.settings.model_id) {
            vec!["model_id"]
        } else {
            vec![]
        };
        Ok(serde_json::json!({
            "pinned": {
                "model_id": model_id,
                "precision": precision,
                "embedding_dim": self.schema_embedding_dim()?.unwrap_or(self.settings.embedding_dim),
                "space": space
            },
            "configured": {
                "model_id": self.settings.model_id,
                "expected_precision": configured_precision,
                "embedding_dim": self.settings.embedding_dim,
                "space": null,
                "backend": self.settings.backend,
                "embedding_family": self.settings.embed_family
            },
            "image": {
                "pinned_model": pinned_image_model,
                "pinned_precision": pinned_image_precision,
                "pinned_space": self.meta_text("embedding_image_space")?,
                "pinned_text_space": self.meta_text("embedding_image_text_space")?,
                "backend": self.settings.image_backend,
                "configured_model": configured_image_model,
                "configured_precision": if self.settings.image_precision == "auto" {
                    None
                } else {
                    Some(self.settings.image_precision.clone())
                },
                "configured_space": null,
                "configured_text_space": null
            },
            "image_mismatch": image_mismatch,
            "mismatch": mismatch,
            "empty": concepts == 0,
            "concepts": concepts,
            "chunks": chunks
        }))
    }

    pub fn lanes(&self) -> Result<Json> {
        Ok(serde_json::json!({
            "embed": {
                "backend": self.settings.backend,
                "model_id": self.settings.model_id,
                "endpoint": if self.settings.backend == "external" { Some(self.settings.endpoint_url.clone()) } else { None },
                "identity": if self.settings.backend == "external" { self.settings.embed_identity.clone() } else { "in-process".into() },
                "family": if self.settings.embed_family.is_empty() { None } else { Some(self.settings.embed_family.clone()) },
                "precision": if self.settings.precision == "auto" { None } else { Some(self.settings.precision.clone()) },
                "space": null,
                "pinned_space": null
            },
            "image": {
                "backend": self.settings.image_backend,
                "endpoint": if self.settings.image_backend == "external" {
                    Some(self.settings.image_endpoint_url.clone())
                } else {
                    None
                },
                "identity": match self.settings.image_backend.as_str() {
                    "external" => "unopened",
                    "none" => "disabled",
                    _ => "in-process",
                },
                "model_id": if self.settings.image_backend == "none" {
                    None
                } else {
                    match &self.settings.image_model_id {
                        Some(model) => Some(model.clone()),
                        None if self.settings.image_backend == "external" => None,
                        None => Some(crate::embed::default_image_model_id(
                            &self.settings.model_id,
                        )),
                    }
                },
                "pinned_space": null,
                "precision": null,
                "space": null,
                "text_partner": null
            },
            "rerank": {
                "backend": self.settings.rerank_backend,
                "model_id": if self.settings.rerank_backend == "none" {
                    None
                } else {
                    Some(self.settings.rerank_model_id.clone())
                },
                "endpoint": if self.settings.rerank_backend == "external" { Some(self.settings.rerank_endpoint_url.clone()) } else { None },
                "identity": match self.settings.rerank_backend.as_str() {
                    "external" => self.settings.rerank_identity.clone(),
                    "none" => "disabled".into(),
                    _ => "in-process".into(),
                },
                "family": if self.settings.rerank_family.is_empty() { None } else { Some(self.settings.rerank_family.clone()) },
                "precision": if self.settings.rerank_backend == "none" || self.settings.rerank_precision == "auto" { None } else { Some(self.settings.rerank_precision.clone()) }
            }
        }))
    }

    /// Vector and FTS candidates from one read-only search connection.
    ///
    /// Opening a Ladybug DB plus its extensions is the dominant cost of a
    /// small-graph search, so the common hybrid path pays it once instead of
    /// once per index. Results match [`Store::vector_hits`] and
    /// [`Store::fts_hits`] shapes exactly.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_hits(
        &self,
        table: &str,
        vector_index: &str,
        fts_index: &str,
        vector: &[f32],
        text: &str,
        k: i64,
        efs: Option<i64>,
    ) -> Result<(Vec<RankedHit>, Vec<RankedHit>)> {
        self.with_search_conn(|conn| {
            let values = Value::List(
                LogicalType::Float,
                vector.iter().copied().map(Value::Float).collect(),
            );
            let vector_sql = if efs.is_some() {
                format!(
                    "CALL QUERY_VECTOR_INDEX('{table}', '{vector_index}', $vec, $k, efs := $efs)                      RETURN node, distance"
                )
            } else {
                format!(
                    "CALL QUERY_VECTOR_INDEX('{table}', '{vector_index}', $vec, $k)                      RETURN node, distance"
                )
            };
            let vec_hits = {
                let mut stmt = conn.prepare(&vector_sql).map_err(map_search_lbug)?;
                let mut params: Vec<(&str, Value)> =
                    vec![("vec", values), ("k", Value::Int64(k))];
                if let Some(efs) = efs {
                    params.push(("efs", Value::Int64(efs)));
                }
                let result = conn.execute(&mut stmt, params).map_err(map_search_lbug)?;
                let columns = result.get_column_names();
                let mut hits = Vec::new();
                for row in result {
                    let row = row.map_err(lbug::Error::from).map_err(map_search_lbug)?;
                    let mut node_json = None;
                    let mut distance = 0.0;
                    for (name, value) in columns.iter().zip(row) {
                        match name.as_str() {
                            "node" => node_json = Some(value_to_json(value)),
                            "distance" => {
                                distance = json_f64(&value_to_json(value)).unwrap_or(0.0)
                            }
                            _ => {}
                        }
                    }
                    if let Some(node) = node_json {
                        let id = node
                            .get("id")
                            .and_then(Json::as_str)
                            .unwrap_or("")
                            .to_string();
                        hits.push((id, 1.0 - distance));
                    }
                }
                hits
            };

            let fts_sql = format!(
                "CALL QUERY_FTS_INDEX('{table}', '{fts_index}', $query, top := $k)                  RETURN node, score"
            );
            let fts_hits = {
                let mut stmt = conn.prepare(&fts_sql).map_err(map_search_lbug)?;
                let result = conn
                    .execute(
                        &mut stmt,
                        vec![
                            ("query", Value::String(text.into())),
                            ("k", Value::Int64(k)),
                        ],
                    )
                    .map_err(map_search_lbug)?;
                let columns = result.get_column_names();
                let mut hits = Vec::new();
                for row in result {
                    let row = row.map_err(lbug::Error::from).map_err(map_search_lbug)?;
                    let mut node_json = None;
                    let mut score = 0.0;
                    for (name, value) in columns.iter().zip(row) {
                        match name.as_str() {
                            "node" => node_json = Some(value_to_json(value)),
                            "score" => score = json_f64(&value_to_json(value)).unwrap_or(0.0),
                            _ => {}
                        }
                    }
                    if let Some(id) = node_json
                        .as_ref()
                        .and_then(|n| n.get("id"))
                        .and_then(Json::as_str)
                    {
                        hits.push((id.to_string(), score));
                    }
                }
                hits
            };
            Ok((vec_hits, fts_hits))
        })
    }
}

fn public_concept(row: &Map<String, Json>) -> Json {
    let mut flat = row.clone();
    let extra = flat.remove("extra").unwrap_or(Json::Null);
    flat.remove("embedding");
    flat.remove("content_sig");
    for key in ["created_at", "updated_at", "effective_at"] {
        if flat.get(key).is_none() || flat.get(key) == Some(&Json::Null) {
            flat.remove(key);
        }
    }
    if let Some(obj) = extra.as_object() {
        for (key, value) in obj {
            let decoded = match value {
                Json::String(s) if s.starts_with('{') || s.starts_with('[') => {
                    serde_json::from_str(s).unwrap_or_else(|_| value.clone())
                }
                other => other.clone(),
            };
            flat.entry(key.clone()).or_insert(decoded);
        }
    }
    let tags = flat.get("tags").cloned().unwrap_or(Json::Array(Vec::new()));
    flat.insert(
        "tags".into(),
        Json::Array(
            crate::model::normalize_tags(&tags)
                .into_iter()
                .map(Json::String)
                .collect(),
        ),
    );
    Json::Object(flat)
}

fn python_bytes_repr(bytes: &[u8]) -> String {
    let mut out = String::from("b'");
    for byte in bytes {
        match *byte {
            b'\\' => out.push_str("\\\\"),
            b'\'' => out.push_str("\\'"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            0x20..=0x7e => out.push(*byte as char),
            other => out.push_str(&format!("\\x{other:02x}")),
        }
    }
    out.push('\'');
    out
}

pub(crate) fn parse_python_bytes(text: &str) -> Option<Vec<u8>> {
    let inner = text.strip_prefix("b'")?.strip_suffix('\'')?;
    let mut out = Vec::new();
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch as u8);
            continue;
        }
        match chars.next()? {
            '\\' => out.push(b'\\'),
            '\'' => out.push(b'\''),
            't' => out.push(b'\t'),
            'n' => out.push(b'\n'),
            'r' => out.push(b'\r'),
            'x' => {
                let hex: String = [chars.next()?, chars.next()?].into_iter().collect();
                out.push(u8::from_str_radix(&hex, 16).ok()?);
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Best-effort absolute path without requiring the leaf to exist.
///
/// `std::path::absolute` normalizes `.`/`..` but does not resolve symlinks,
/// and on Windows it keeps the ordinary `D:\...` spelling instead of the
/// `\?\D:\...` verbatim prefix returned by `canonicalize`.
pub fn absolute_path(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        }
    })
}

fn benign_index_error(err: &lbug::Error) -> bool {
    let text = err.to_string().to_ascii_lowercase();
    text.contains("already exists")
        || text.contains("does not exist")
        || text.contains("not found")
        || text.contains("no such index")
}

fn map_lbug(err: lbug::Error) -> OkfError {
    OkfError::internal(err.to_string(), "lbug::Error")
}

fn map_search_lbug(err: lbug::Error) -> OkfError {
    OkfError::new(
        "SEARCH_UNAVAILABLE",
        format!("vector/fts index query failed: {err}"),
    )
    .remedy("reopen the router so the vector/fts extensions load")
}

fn json_f64(value: &Json) -> Option<f64> {
    match value {
        Json::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// Convert an `lbug::Value` to JSON using Python-facing spellings.
pub fn value_to_json(value: Value) -> Json {
    match value {
        Value::Null(_) => Json::Null,
        Value::Bool(b) => Json::Bool(b),
        Value::Int8(i) => Json::from(i),
        Value::Int16(i) => Json::from(i),
        Value::Int32(i) => Json::from(i),
        Value::Int64(i) => Json::from(i),
        Value::UInt8(i) => Json::from(i),
        Value::UInt16(i) => Json::from(i),
        Value::UInt32(i) => Json::from(i),
        Value::UInt64(i) => Json::from(i),
        Value::Int128(i) => Json::from(i as i64),
        Value::Float(f) => serde_json::json!(f),
        Value::Double(f) => serde_json::json!(f),
        Value::Date(date) => Json::String(format!(
            "{:04}-{:02}-{:02}",
            date.year(),
            date.month() as u8,
            date.day()
        )),
        Value::Timestamp(dt)
        | Value::TimestampTz(dt)
        | Value::TimestampNs(dt)
        | Value::TimestampMs(dt)
        | Value::TimestampSec(dt) => {
            let utc = dt.to_offset(time::UtcOffset::UTC);
            let mut iso = format!(
                "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
                utc.year(),
                utc.month() as u8,
                utc.day(),
                utc.hour(),
                utc.minute(),
                utc.second()
            );
            let micros = utc.nanosecond() / 1000;
            if micros != 0 {
                iso.push_str(&format!(".{micros:06}"));
            }
            Json::String(python_datetime_str(&iso))
        }
        Value::Interval(d) => Json::String(d.to_string()),
        Value::String(s) => Json::String(s),
        Value::Json(v) => v,
        Value::Blob(bytes) => Json::String(python_bytes_repr(&bytes)),
        Value::List(_, items) | Value::Array(_, items) => {
            Json::Array(items.into_iter().map(value_to_json).collect())
        }
        Value::Struct(fields) => Json::Object(
            fields
                .into_iter()
                .map(|(k, v)| (k, value_to_json(v)))
                .collect(),
        ),
        Value::Node(node) => {
            let mut obj = Map::new();
            obj.insert(
                "_ID".into(),
                serde_json::json!({
                    "offset": node.get_node_id().offset,
                    "table": node.get_node_id().table_id
                }),
            );
            obj.insert("_LABEL".into(), Json::String(node.get_label_name().clone()));
            for (key, value) in node.get_properties() {
                obj.insert(key.clone(), value_to_json(value.clone()));
            }
            Json::Object(obj)
        }
        Value::Rel(rel) => {
            let mut obj = Map::new();
            obj.insert("_LABEL".into(), Json::String(rel.get_label_name().clone()));
            for (key, value) in rel.get_properties() {
                obj.insert(key.clone(), value_to_json(value.clone()));
            }
            Json::Object(obj)
        }
        Value::Map(_, entries) => Json::Object(
            entries
                .into_iter()
                .filter_map(|(k, v)| {
                    let key = value_to_json(k);
                    let name = key.as_str().unwrap_or_default().to_string();
                    if name.is_empty() {
                        None
                    } else {
                        Some((name, value_to_json(v)))
                    }
                })
                .collect(),
        ),
        Value::Union { value, .. } => value_to_json(*value),
        Value::UUID(id) => Json::String(id.to_string()),
        Value::Decimal(d) => Json::String(d.to_string()),
        Value::InternalID(id) => serde_json::json!({
            "offset": id.offset,
            "table": id.table_id
        }),
        Value::RecursiveRel { nodes, rels } => serde_json::json!({
            "nodes": nodes.into_iter().map(|n| {
                let mut obj = Map::new();
                for (k, v) in n.get_properties() {
                    obj.insert(k.clone(), value_to_json(v.clone()));
                }
                Json::Object(obj)
            }).collect::<Vec<_>>(),
            "rels": rels.into_iter().map(|r| {
                let mut obj = Map::new();
                for (k, v) in r.get_properties() {
                    obj.insert(k.clone(), value_to_json(v.clone()));
                }
                Json::Object(obj)
            }).collect::<Vec<_>>(),
        }),
    }
}

fn v11_extension_ddl(dim: usize) -> Vec<String> {
    vec![
        format!(
            "CREATE NODE TABLE IF NOT EXISTS CodeEntity (
            key STRING PRIMARY KEY, repo STRING, canonical_id STRING, kind STRING,
            embedding FLOAT[{dim}], embedding_key STRING)"
        ),
        "CREATE NODE TABLE IF NOT EXISTS Commit (
            key STRING PRIMARY KEY, repo STRING, sha STRING,
            committed_at INT64, message STRING)"
            .into(),
        "CREATE NODE TABLE IF NOT EXISTS EditEvent (
            event_id STRING PRIMARY KEY, repo STRING, seq INT64,
            session_id STRING, based_on STRING, op_kind STRING, status STRING,
            rationale STRING, file_path STRING, pre_hash BLOB, post_hash BLOB,
            diff_patch STRING, recorded_at INT64, valid_from INT64,
            valid_to INT64, prev_event_id STRING, prev_hash BLOB,
            entry_hash BLOB)"
            .into(),
        "CREATE NODE TABLE IF NOT EXISTS Annotation (
            key STRING PRIMARY KEY, repo STRING, annotation_id STRING,
            kind STRING, about STRING, n INT64, branch STRING, version INT64,
            body STRING, valid_from STRING, valid_to STRING,
            retired BOOLEAN, recorded_at INT64)"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS TRIGGERED (
            FROM Concept TO EditEvent)"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS TARGETS (
            FROM EditEvent TO CodeEntity)"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS SUPERSEDES (
            FROM EditEvent TO EditEvent, FROM Annotation TO Annotation)"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS ANCHORED_IN (
            FROM EditEvent TO Commit)"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS ABOUT (
            FROM Annotation TO CodeEntity)"
            .into(),
    ]
}

/// The v12 session tables (OKFgraph 0.20). Timestamps a person reads are
/// ISO-8601 strings, as Silk writes them; `valid_from`/`valid_to` and the
/// `*_us` columns are microseconds since the epoch, so versions order and
/// `as_of` compares as integers. An absent optional id is `""`.
fn v12_extension_ddl() -> Vec<String> {
    [
        "CREATE NODE TABLE IF NOT EXISTS Conversation (
            conv_id STRING PRIMARY KEY, title STRING, agent STRING,
            created_at STRING, created_us INT64, parent_conv STRING,
            fork_point STRING, retired BOOLEAN)",
        "CREATE NODE TABLE IF NOT EXISTS Entry (
            id STRING PRIMARY KEY, conv_id STRING, seq INT64, kind STRING,
            parent STRING, at STRING, created_us INT64, role STRING,
            message STRING, text STRING, run_id STRING, files STRING,
            first_kept STRING, from_leaf STRING, meta STRING,
            content_blob STRING, content_size INT64, preview STRING,
            replaces STRING, redacted BOOLEAN)",
        "CREATE NODE TABLE IF NOT EXISTS Head (
            key STRING PRIMARY KEY, conv_id STRING, leaf STRING, seq INT64,
            version INT64, valid_from INT64, valid_to INT64)",
        "CREATE NODE TABLE IF NOT EXISTS Blob (
            hash STRING PRIMARY KEY, size INT64, mime STRING, data BLOB,
            created_us INT64)",
        "CREATE NODE TABLE IF NOT EXISTS Plan (
            key STRING PRIMARY KEY, plan_id STRING, revision INT64,
            goal STRING, created_at STRING, updated_at STRING,
            valid_from INT64, valid_to INT64)",
        "CREATE NODE TABLE IF NOT EXISTS Task (
            key STRING PRIMARY KEY, plan_id STRING, task_id STRING,
            version INT64, title STRING, status STRING, parent STRING,
            ord INT64, note STRING, origin STRING, added_by STRING,
            claimed_by STRING, claim_run STRING, done_by STRING,
            created_at STRING, updated_at STRING, valid_from INT64,
            valid_to INT64)",
        "CREATE NODE TABLE IF NOT EXISTS TaskRevision (
            key STRING PRIMARY KEY, plan_id STRING, n INT64, at STRING,
            actor STRING, op STRING, args STRING, rationale STRING,
            deviation STRING, recorded_us INT64)",
        "CREATE NODE TABLE IF NOT EXISTS Agent (
            actor STRING PRIMARY KEY, first_seen STRING)",
        "CREATE NODE TABLE IF NOT EXISTS Run (
            run_id STRING PRIMARY KEY, agent STRING, session STRING,
            goal STRING, started_at STRING, updated_at STRING,
            finished_at STRING, status STRING, summary STRING, owner STRING,
            turns INT64, started_us INT64)",
        "CREATE NODE TABLE IF NOT EXISTS Turn (
            id STRING PRIMARY KEY, run_id STRING, idx INT64, role STRING,
            text STRING, at STRING, tools STRING, files STRING)",
        "CREATE NODE TABLE IF NOT EXISTS Compaction (
            id STRING PRIMARY KEY, run_id STRING, n INT64, dropped STRING,
            kept INT64, rationale STRING, at STRING)",
        "CREATE REL TABLE IF NOT EXISTS PARENT (FROM Entry TO Entry)",
        "CREATE REL TABLE IF NOT EXISTS IN_CONV (FROM Entry TO Conversation)",
        "CREATE REL TABLE IF NOT EXISTS FORKED_FROM (FROM Conversation TO Entry)",
        "CREATE REL TABLE IF NOT EXISTS REPLACES (FROM Entry TO Entry)",
        "CREATE REL TABLE IF NOT EXISTS HAS_BLOB (FROM Entry TO Blob)",
        "CREATE REL TABLE IF NOT EXISTS IN_RUN (FROM Entry TO Run, FROM Turn TO Run)",
        "CREATE REL TABLE IF NOT EXISTS BY_AGENT (FROM Run TO Agent, FROM TaskRevision TO Agent)",
        "CREATE REL TABLE IF NOT EXISTS COMPACTS (FROM Compaction TO Run)",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn schema_ddl(dim: usize) -> Vec<String> {
    let mut out: Vec<String> = vec![
        format!(
            "CREATE NODE TABLE IF NOT EXISTS Concept (
                id STRING PRIMARY KEY, type STRING, title STRING,
                description STRING, resource STRING, tags STRING[],
                timestamp TIMESTAMP, body STRING, embedding FLOAT[{dim}],
                extra MAP(STRING, STRING), created_at TIMESTAMP,
                updated_at TIMESTAMP, effective_at TIMESTAMP, content_sig STRING)"
        ),
        "CREATE NODE TABLE IF NOT EXISTS Directory (id STRING PRIMARY KEY)".into(),
        format!(
            "CREATE NODE TABLE IF NOT EXISTS ImageAsset (
                id STRING PRIMARY KEY, file_name STRING, mime_type STRING,
                alt_text STRING, caption STRING, embed_route STRING,
                content_hash STRING, data BLOB, embedding FLOAT[{dim}])"
        ),
        format!(
            "CREATE NODE TABLE IF NOT EXISTS Chunk (
                id STRING PRIMARY KEY, parent_doc_id STRING, chunk_index INT64,
                chunk_text STRING, block_type STRING, start_offset INT64,
                end_offset INT64, embedding FLOAT[{dim}])"
        ),
        "CREATE NODE TABLE IF NOT EXISTS BrokenLink (
            id STRING PRIMARY KEY, source_id STRING, target_id STRING,
            timestamp TIMESTAMP, kind STRING, reason STRING,
            candidates STRING, raw STRING)"
            .into(),
        "CREATE NODE TABLE IF NOT EXISTS DeletedConcept (
            id STRING PRIMARY KEY, original_id STRING, title STRING, body STRING,
            deleted_at STRING, type STRING, tags STRING, snapshot STRING)"
            .into(),
        "CREATE NODE TABLE IF NOT EXISTS Meta (key STRING PRIMARY KEY, value INT64)".into(),
        "CREATE NODE TABLE IF NOT EXISTS MetaText (key STRING PRIMARY KEY, value STRING)".into(),
        "CREATE NODE TABLE IF NOT EXISTS FileHash (
            path STRING PRIMARY KEY, hash STRING, concept_id STRING, dir STRING)"
            .into(),
        "CREATE NODE TABLE IF NOT EXISTS DirHash (
            path STRING PRIMARY KEY, hash STRING, files STRING)"
            .into(),
        "CREATE NODE TABLE IF NOT EXISTS DeletedPath (
            path STRING PRIMARY KEY, detected_at INT64, dir STRING)"
            .into(),
        "CREATE NODE TABLE IF NOT EXISTS SourceRoot (
            alias STRING PRIMARY KEY, path STRING, file_count INT64, last_seen INT64)"
            .into(),
        "CREATE NODE TABLE IF NOT EXISTS ProducerCursor (
            name STRING PRIMARY KEY, cursor STRING, updated_at INT64)"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS CONTAINS (
            FROM Directory TO Directory, FROM Directory TO Concept)"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS LINKS_TO (
            FROM Concept TO Concept, kind STRING DEFAULT 'mention')"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS INCLUDES_ASSET (
            FROM Concept TO ImageAsset)"
            .into(),
        "CREATE REL TABLE IF NOT EXISTS PART_OF (FROM Concept TO Chunk)".into(),
    ];
    out.extend(v11_extension_ddl(dim));
    out.extend(v12_extension_ddl());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_table_names() {
        assert_eq!(NODE_TABLES.len(), 28);
        assert_eq!(REL_TABLES.len(), 17);
    }

    #[test]
    fn init_persists_dimension_and_open_adopts_schema() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("dim.db");
        Store::init(&path, 256).expect("init");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        let store = Store::open(&settings).expect("open");
        assert_eq!(store.schema_embedding_dim().expect("schema dim"), Some(256));
        assert_eq!(store.settings().embedding_dim, 256);
    }

    #[test]
    fn write_transaction_rolls_back_on_error() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("tx.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        let store = Store::open_writable(&settings).expect("open");
        let result: Result<()> = store.with_write_tx(|conn| {
            Store::write_on(
                conn,
                "CREATE (:Meta {key: 'rollback_probe', value: 1})",
                vec![],
            )?;
            Err(OkfError::new("INTERNAL", "injected failure"))
        });
        assert!(result.is_err());
        assert_eq!(store.meta_int("rollback_probe").expect("probe"), None);
    }

    /// The pin group of a vision ingest: the `*_on` accessors read their own
    /// writes inside the transaction and roll back together, so no failure
    /// leaves a graph pinned to a model whose space was never recorded.
    #[test]
    fn image_pins_written_in_one_transaction_roll_back_together() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("pins.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        let store = Store::open_writable(&settings).expect("open");
        let result: Result<()> = store.with_write_tx(|conn| {
            Store::set_meta_text_on(conn, "embedding_image_model", "acme/vision")?;
            Store::set_meta_int_on(conn, "embedding_image_precision", 32)?;
            assert_eq!(
                Store::meta_text_on(conn, "embedding_image_model")?.as_deref(),
                Some("acme/vision"),
                "the transaction reads its own writes"
            );
            assert_eq!(
                Store::meta_int_on(conn, "embedding_image_precision")?,
                Some(32)
            );
            Store::delete_meta_text_on(conn, "embedding_image_space")?;
            Err(OkfError::new("INTERNAL", "injected failure"))
        });
        assert!(result.is_err());
        assert_eq!(store.meta_text("embedding_image_model").expect("pin"), None);
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            None
        );
    }

    #[test]
    fn init_refuses_an_existing_database() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("existing.db");
        Store::init(&path, 3).expect("init");
        let err = Store::init(&path, 3).expect_err("must not stamp an existing db");
        assert_eq!(err.code, "BAD_VALUE");
    }

    #[test]
    fn open_refuses_missing_or_old_schema_versions() {
        let dir = tempfile::tempdir().expect("temp dir");

        let missing = dir.path().join("missing-version.db");
        Store::init(&missing, 3).expect("init");
        let settings = Settings::default()
            .with(
                "db_path",
                Json::String(missing.to_string_lossy().into_owned()),
            )
            .expect("settings");
        {
            let store = Store::open_writable(&settings).expect("open");
            store
                .write("MATCH (m:Meta {key: 'schema_version'}) DELETE m", vec![])
                .expect("delete version");
        }
        let err = Store::open(&settings).expect_err("missing version");
        assert_eq!(err.code, "CONFIG_INVALID");

        let old = dir.path().join("old-version.db");
        Store::init(&old, 3).expect("init");
        let old_settings = Settings::default()
            .with("db_path", Json::String(old.to_string_lossy().into_owned()))
            .expect("settings");
        {
            let store = Store::open_writable(&old_settings).expect("open");
            store
                .write(
                    "MERGE (m:Meta {key: 'schema_version'}) SET m.value = 9",
                    vec![],
                )
                .expect("old version");
        }
        let err = Store::open(&old_settings).expect_err("old version");
        assert_eq!(err.code, "CONFIG_INVALID");
    }

    #[test]
    fn image_asset_is_deleted_only_when_unowned() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("images.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        let store = Store::open_writable(&settings).expect("open");
        store
            .write(
                "CREATE (:Concept {id: 'a', type: 'note', title: 'A'})",
                vec![],
            )
            .expect("concept");
        store
            .write(
                "CREATE (:ImageAsset {id: 'img', content_hash: 'x'})",
                vec![],
            )
            .expect("asset");
        store.link_image_asset("a", "img").expect("link");
        store.delete_image_asset("a", "img").expect("unlink");
        assert_eq!(store.count_image_assets().expect("count"), 0);
    }

    #[test]
    fn read_only_store_refuses_writes() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/fixtures/oracle-v10.db");
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("oracle.db");
        std::fs::copy(&source, &path).expect("copy fixture");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        Store::open_writable(&settings).expect("migrate v10");
        let store = Store::open(&settings).expect("open");
        let err = store
            .write("MERGE (:Meta {key: 'x'})", vec![])
            .expect_err("read-only");
        assert_eq!(err.code, "DB_LOCKED");
    }

    #[test]
    fn opens_oracle_fixture() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/fixtures/oracle-v10.db");
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("oracle.db");
        std::fs::copy(&source, &path).expect("copy fixture");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        Store::open_writable(&settings).expect("migrate");
        let store = Store::open(&settings).expect("open");
        assert_eq!(store.schema_version().expect("version"), 12);
        assert!(store.get_by_id("alpha").expect("get").is_some());
    }

    fn v10_fixture(dir: &tempfile::TempDir) -> (PathBuf, Settings) {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/fixtures/oracle-v10.db");
        let path = dir.path().join("oracle-v10-copy.db");
        std::fs::copy(&source, &path).expect("copy fixture");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        (path, settings)
    }

    #[test]
    fn read_only_open_on_v10_refuses_with_serve_remedy() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (_path, settings) = v10_fixture(&dir);
        let err = Store::open(&settings).expect_err("v10 read-only must refuse");
        assert_eq!(err.code, "CONFIG_INVALID");
        assert_eq!(err.fields.get("schema_version"), Some(&Json::from(10)));
        let remedy = err.remedy.as_deref().unwrap_or("");
        assert!(remedy.contains("okf serve"), "remedy was {remedy:?}");
    }

    #[test]
    fn owner_migrates_v10_then_read_only_reopens_and_reopen_is_noop() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (_path, settings) = v10_fixture(&dir);
        let store = Store::open_writable(&settings).expect("owner migration");
        assert_eq!(store.schema_version().expect("version"), 12);
        assert_eq!(
            store
                .meta_text("provenance.migrated_from")
                .expect("migrated_from"),
            Some("10".to_string())
        );
        let migrated_at = store
            .meta_text("provenance.migrated_at")
            .expect("migrated_at")
            .expect("timestamp recorded");
        assert!(!migrated_at.is_empty());
        for table in ["CodeEntity", "Commit", "EditEvent", "Annotation"] {
            store
                .query(&format!("MATCH (n:{table}) RETURN count(n) AS n"), vec![])
                .unwrap_or_else(|err| panic!("table {table}: {err:?}"));
        }
        drop(store);

        let read_only = Store::open(&settings).expect("read-only reopen succeeds");
        assert_eq!(read_only.schema_version().expect("version"), 12);
        assert!(read_only.get_by_id("alpha").expect("get").is_some());
        drop(read_only);

        let reopened = Store::open_writable(&settings).expect("repeated open");
        assert_eq!(reopened.schema_version().expect("version"), 12);
        assert_eq!(
            reopened
                .meta_text("provenance.migrated_at")
                .expect("migrated_at"),
            Some(migrated_at),
            "repeated owner open must not re-run migration"
        );
    }

    #[test]
    fn v11_database_migrates_to_v12_once() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (_path, settings) = v10_fixture(&dir);
        let store = Store::new(&settings, false);
        store.migrate_v10_to_v11().expect("v10 to v11");
        assert_eq!(store.schema_version().expect("version"), 11);
        drop(store);
        let store = Store::open_writable(&settings).expect("v11 to v12");
        assert_eq!(store.schema_version().expect("version"), 12);
        assert_eq!(
            store.meta_text("session.migrated_from").expect("from"),
            Some("11".to_string())
        );
        let at = store.meta_text("session.migrated_at").expect("at");
        assert!(at.is_some());
        for table in [
            "Conversation",
            "Entry",
            "Head",
            "Blob",
            "Plan",
            "Task",
            "Run",
            "Turn",
        ] {
            store
                .query(&format!("MATCH (n:{table}) RETURN count(n) AS n"), vec![])
                .unwrap_or_else(|err| panic!("table {table}: {err:?}"));
        }
        assert!(store.get_by_id("alpha").expect("get").is_some());
        drop(store);
        let again = Store::open_writable(&settings).expect("reopen");
        assert_eq!(again.meta_text("session.migrated_at").expect("at"), at);
    }

    #[test]
    fn interrupted_migration_reruns_cleanly() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (_path, settings) = v10_fixture(&dir);
        let store = Store::new(&settings, false);
        assert_eq!(store.schema_version().expect("version"), 10);
        let injected = store.migrate_v10_to_v11_with(|| {
            Err(OkfError::new(
                "INTERNAL",
                "simulated crash before version bump",
            ))
        });
        assert!(injected.is_err());
        drop(store);

        let migrated = Store::open_writable(&settings).expect("rerun migration");
        assert_eq!(migrated.schema_version().expect("version"), 12);
        assert_eq!(
            migrated
                .meta_text("provenance.migrated_from")
                .expect("migrated_from"),
            Some("10".to_string())
        );
        assert!(migrated
            .meta_text("provenance.migrated_at")
            .expect("at")
            .is_some());
    }

    /// A graph whose image pins name a lane the settings no longer do, with no
    /// vision row behind them: nothing reads the pins, so `pin_info` reports no
    /// image mismatch and an import replaces them instead. The pinned values
    /// stay in the `image` block for a reader. `mode=text` is the same graph
    /// after a caption-only ingest: the pin is older still, and just as inert.
    #[test]
    fn pin_info_ignores_image_pins_no_vision_row_uses() {
        for mode in ["omni", "text"] {
            let dir = tempfile::tempdir().expect("temp dir");
            let path = dir.path().join(format!("leftover-{mode}.db"));
            Store::init(&path, 3).expect("init");
            let settings = Settings::default()
                .with("db_path", Json::String(path.to_string_lossy().into_owned()))
                .and_then(|settings| {
                    settings.with("image_model_id", Json::String("test/vision-new".into()))
                })
                .and_then(|settings| settings.with("mode", Json::String(mode.into())))
                .expect("settings");
            let store = Store::open_writable(&settings).expect("open");
            store
                .set_meta_text("embedding_image_model", "test/vision-old")
                .expect("model pin");
            store
                .set_meta_int("embedding_image_precision", 16)
                .expect("precision pin");
            store
                .set_meta_text("embedding_image_space", "vision-space-old")
                .expect("space pin");

            let info = store.pin_info().expect("pin info");
            assert_eq!(
                info["image"]["pinned_model"], "test/vision-old",
                "{mode}: the pin stays readable"
            );
            assert_eq!(
                info["image"]["configured_model"], "test/vision-new",
                "{mode}: the configured lane is reported"
            );
            assert_eq!(
                info["image_mismatch"],
                Json::Array(Vec::new()),
                "{mode}: no vision row gives the pin nothing to enforce"
            );
            assert_eq!(
                info["mismatch"],
                Json::Array(Vec::new()),
                "{mode}: the text pins still match"
            );
        }
    }

    /// The same leftover pin once one `vision-onnx` row holds a vector from it:
    /// the pin describes a stored vector, so the mismatch is reported as
    /// before — and a pin the configured lane owns is no mismatch, which is the
    /// other half of the gate.
    #[test]
    fn pin_info_reports_an_image_mismatch_a_vision_row_uses() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("vision-rows.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .and_then(|settings| {
                settings.with("image_model_id", Json::String("test/vision-new".into()))
            })
            .expect("settings");
        let store = Store::open_writable(&settings).expect("open");
        store
            .write(
                "CREATE (:ImageAsset {id: 'imgv', embed_route: 'vision-onnx', \
                 content_hash: 'hash-v'})",
                vec![],
            )
            .expect("vision row");
        store
            .set_meta_text("embedding_image_model", "test/vision-old")
            .expect("model pin");

        let info = store.pin_info().expect("pin info");
        assert_eq!(info["image_mismatch"], serde_json::json!(["model_id"]));
        assert_eq!(info["mismatch"], serde_json::json!(["image_model_id"]));

        store
            .set_meta_text("embedding_image_model", "test/vision-new")
            .expect("model pin");
        let info = store.pin_info().expect("pin info");
        assert_eq!(
            info["image_mismatch"],
            Json::Array(Vec::new()),
            "the configured lane owns the pin the row depends on"
        );
    }

    #[test]
    fn none_backends_report_disabled_without_guessed_models() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("none-backends.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .and_then(|s| s.with("image_backend", Json::String("none".into())))
            .and_then(|s| s.with("rerank_backend", Json::String("none".into())))
            .expect("settings");
        let store = Store::open_writable(&settings).expect("open");
        store
            .write(
                "CREATE (:ImageAsset {id: 'imgv', embed_route: 'vision-onnx', \
                 content_hash: 'hash-v'})",
                vec![],
            )
            .expect("vision row");
        store
            .set_meta_text("embedding_image_model", "test/vision-pinned")
            .expect("model pin");

        let lanes = store.lanes().expect("lanes");
        assert_eq!(lanes["image"]["backend"], "none");
        assert_eq!(lanes["image"]["identity"], "disabled");
        assert_eq!(lanes["image"]["model_id"], Json::Null);
        assert_eq!(lanes["rerank"]["backend"], "none");
        assert_eq!(lanes["rerank"]["identity"], "disabled");
        assert_eq!(lanes["rerank"]["model_id"], Json::Null);

        let info = store.pin_info().expect("pin info");
        assert_eq!(info["image"]["backend"], "none");
        assert_eq!(info["image"]["configured_model"], Json::Null);
        assert_eq!(info["image_mismatch"], Json::Array(Vec::new()));
        assert_eq!(info["mismatch"], Json::Array(Vec::new()));
    }

    #[test]
    fn none_backends_suppress_explicit_image_model_and_rerank_precision() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("none-explicit.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .and_then(|s| s.with("image_backend", Json::String("none".into())))
            .and_then(|s| {
                s.with(
                    "image_model_id",
                    Json::String("test/explicit-vision".into()),
                )
            })
            .and_then(|s| s.with("rerank_backend", Json::String("none".into())))
            .and_then(|s| s.with("rerank_precision", Json::String("fp32".into())))
            .expect("settings");
        let store = Store::open_writable(&settings).expect("open");
        store
            .write(
                "CREATE (:ImageAsset {id: 'imgv', embed_route: 'vision-onnx', \
                 content_hash: 'hash-v'})",
                vec![],
            )
            .expect("vision row");
        store
            .set_meta_text("embedding_image_model", "test/vision-pinned")
            .expect("model pin");

        let lanes = store.lanes().expect("lanes");
        assert_eq!(lanes["image"]["model_id"], Json::Null);
        assert_eq!(lanes["rerank"]["model_id"], Json::Null);
        assert_eq!(lanes["rerank"]["precision"], Json::Null);

        let info = store.pin_info().expect("pin info");
        assert_eq!(info["image"]["configured_model"], Json::Null);
        assert_eq!(info["image_mismatch"], Json::Array(Vec::new()));
        assert_eq!(info["mismatch"], Json::Array(Vec::new()));
    }

    /// A writable store with one concept and the image pins a vision ingest
    /// writes, for the sweep tests.
    fn sweep_store(dir: &std::path::Path) -> Store {
        let path = dir.join("sweep.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        let store = Store::open_writable(&settings).expect("open");
        store
            .write("CREATE (:Concept {id: 'notes/a'})", vec![])
            .expect("concept");
        for (key, value) in [
            ("embedding_image_model", "test/vision-old"),
            ("embedding_image_space", "vision-space-old"),
            ("embedding_image_text_partner", "test/text"),
            ("embedding_image_text_space", "text-space"),
        ] {
            store.set_meta_text(key, value).expect("pin");
        }
        store
            .set_meta_int("embedding_image_precision", 32)
            .expect("pin");
        store
    }

    fn image_row(store: &Store, id: &str, route: &str) {
        store
            .write(
                "CREATE (:ImageAsset {id: $id, embed_route: $route, content_hash: $hash})",
                vec![
                    ("id", Value::String(id.into())),
                    ("route", Value::String(route.into())),
                    ("hash", Value::String(format!("hash-{id}"))),
                ],
            )
            .expect("row");
    }

    /// The sweep a graph that already leaked needs: every image row no concept
    /// links goes, the linked ones stay, and the image pins clear with the last
    /// vision row it removed — one transaction, so a partial sweep cannot leave
    /// pins a row it never reached still needs. The second sweep finds nothing.
    #[test]
    fn sweeping_orphan_image_assets_leaves_linked_rows_and_clears_the_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = sweep_store(dir.path());
        image_row(&store, "kept", "text");
        image_row(&store, "leaked-vision", "vision-onnx");
        image_row(&store, "leaked-caption", "text");
        store
            .write(
                "MATCH (c:Concept {id: 'notes/a'}), (i:ImageAsset {id: 'kept'}) \
                 MERGE (c)-[:INCLUDES_ASSET]->(i)",
                vec![],
            )
            .expect("link");

        assert_eq!(store.sweep_orphan_image_assets().expect("sweep"), 2);
        assert_eq!(store.count_image_assets().expect("assets"), 1);
        assert_eq!(
            store.list_images("notes/a").expect("images").len(),
            1,
            "the linked row stays, and stays linked"
        );
        assert_eq!(
            store.meta_text("embedding_image_model").expect("pin"),
            None,
            "the sweep took the last vision row with it"
        );
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            None
        );
        assert_eq!(
            store
                .meta_text("embedding_image_text_space")
                .expect("pin")
                .as_deref(),
            Some("text-space"),
            "the caption row still lives in the text space"
        );
        assert_eq!(
            store.sweep_orphan_image_assets().expect("resweep"),
            0,
            "a second sweep finds nothing"
        );
    }

    /// The other half of the pin rule: a vision row a concept still links keeps
    /// the pins, even while the sweep removes a leaked caption row next to it.
    #[test]
    fn sweeping_orphan_image_assets_keeps_the_pins_a_linked_vision_row_uses() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = sweep_store(dir.path());
        image_row(&store, "kept-vision", "vision-onnx");
        image_row(&store, "leaked-caption", "text");
        store
            .write(
                "MATCH (c:Concept {id: 'notes/a'}), (i:ImageAsset {id: 'kept-vision'}) \
                 MERGE (c)-[:INCLUDES_ASSET]->(i)",
                vec![],
            )
            .expect("link");

        assert_eq!(store.sweep_orphan_image_assets().expect("sweep"), 1);
        assert_eq!(store.count_image_assets().expect("assets"), 1);
        assert_eq!(
            store
                .meta_text("embedding_image_model")
                .expect("pin")
                .as_deref(),
            Some("test/vision-old")
        );
        assert_eq!(
            store.meta_int("embedding_image_precision").expect("pin"),
            Some(32)
        );
    }

    /// The file copy of a removed row goes in every root that holds one: an id
    /// is content-derived, so two roots can carry the same name, and the purge
    /// or sweep that removed the row cannot tell which of them the concept
    /// wrote. Only the content-addressed copy goes: nothing else in either tree
    /// is touched.
    #[test]
    fn removing_a_rows_files_clears_every_root_and_nothing_else() {
        let dir = tempfile::tempdir().expect("temp dir");
        let primary = dir.path().join("primary");
        let named = dir.path().join("named");
        for root in [&primary, &named] {
            std::fs::create_dir_all(root.join(crate::image_ingest::ASSET_STORE_DIRNAME))
                .expect("asset store");
        }
        // A real stored copy: the name is the hash of these bytes, which is what
        // the delete guard checks before removing anything.
        let data = b"one stored image";
        let id = crate::image_ingest::content_asset_id_for(data, "image/png");
        let in_primary = primary
            .join(crate::image_ingest::ASSET_STORE_DIRNAME)
            .join(&id);
        let in_named = named
            .join(crate::image_ingest::ASSET_STORE_DIRNAME)
            .join(&id);
        std::fs::write(&in_primary, data).expect("primary copy");
        std::fs::write(&in_named, data).expect("named copy");
        // A neighbour in the same store that is not this id stays, and so does
        // a hand-named file next to it: user data, not a row's cache.
        let neighbour = primary
            .join(crate::image_ingest::ASSET_STORE_DIRNAME)
            .join("neighbour.png");
        std::fs::write(&neighbour, b"other").expect("neighbour");
        let hand_named = named
            .join(crate::image_ingest::ASSET_STORE_DIRNAME)
            .join("logo.png");
        std::fs::write(&hand_named, b"other").expect("hand-named");

        let path = dir.path().join("roots.db");
        Store::init(&path, 3).expect("init");
        let settings = Settings::from_map(&Map::from_iter([
            (
                "db_path".to_string(),
                Json::String(path.to_string_lossy().into_owned()),
            ),
            (
                "bundle_root".to_string(),
                Json::String(primary.to_string_lossy().into_owned()),
            ),
            (
                "roots".to_string(),
                serde_json::json!({ "other": named.to_string_lossy().into_owned() }),
            ),
        ]))
        .expect("settings");
        let store = Store::open_writable(&settings).expect("open");

        assert_eq!(store.remove_asset_files(&id), 2);
        assert!(!in_primary.exists(), "the primary root's copy went");
        assert!(!in_named.exists(), "the named root's copy went");
        assert!(neighbour.is_file(), "only the removed row's files went");
        assert!(
            hand_named.is_file(),
            "a hand-named file is user data, not a row's cache"
        );
        assert_eq!(
            store.remove_asset_files("logo.png"),
            0,
            "a hand-named file is never a delete target, whatever its row did"
        );
        assert!(hand_named.is_file());
        assert_eq!(store.remove_asset_files(&id), 0, "nothing left to remove");
    }
}
