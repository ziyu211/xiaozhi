"""SQLite persistence for documents, chunks, vectors and GGUF model profiles."""
from __future__ import annotations

import contextlib
import json
import logging
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from . import config

_LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()
# Bumped on every chunk write; rag.py caches the vector matrix by this version.
_VERSION = 0


def vector_version() -> int:
    return _VERSION


SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS collections (
    id          INTEGER PRIMARY KEY,
    name        TEXT UNIQUE NOT NULL,
    description TEXT DEFAULT '',
    is_default  INTEGER DEFAULT 0,
    owner       TEXT,
    created_at  TEXT,
    updated_at  TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    id        INTEGER PRIMARY KEY,
    path      TEXT UNIQUE NOT NULL,
    name      TEXT NOT NULL,
    kind      TEXT,
    size      INTEGER,
    mtime     REAL,
    added_at  TEXT,
    n_chunks  INTEGER DEFAULT 0,
    vec_mode  TEXT,
    collection_id INTEGER DEFAULT 1,
    raw_path  TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id     INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord    INTEGER NOT NULL,
    text   TEXT NOT NULL,
    vec    BLOB,
    dim    INTEGER
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS models (
    id           INTEGER PRIMARY KEY,
    path         TEXT UNIQUE NOT NULL,
    name         TEXT,
    size         INTEGER,
    mtime        REAL,
    version      INTEGER,
    arch         TEXT,
    n_params     INTEGER,
    n_tensors    INTEGER,
    weight_bytes INTEGER,
    quant        TEXT,
    summary      TEXT,
    metadata     TEXT,
    added_at     TEXT,
    error        TEXT
);
CREATE TABLE IF NOT EXISTS model_tensors (
    id          INTEGER PRIMARY KEY,
    model_id    INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    name        TEXT,
    dims        TEXT,
    type        TEXT,
    n_elements  INTEGER,
    bytes       INTEGER,
    offset      INTEGER
);
CREATE INDEX IF NOT EXISTS idx_tensors_model ON model_tensors(model_id);
CREATE TABLE IF NOT EXISTS conversations (
    id         INTEGER PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at TEXT,
    updated_at TEXT,
    collection_id INTEGER,
    owner      TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY,
    conv_id    INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    hits       TEXT,
    mode       TEXT,
    note       TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conv_id);
CREATE TABLE IF NOT EXISTS memory_entries (
    id            INTEGER PRIMARY KEY,
    collection_id INTEGER,
    content       TEXT NOT NULL,
    kind          TEXT DEFAULT 'fact',
    vector        BLOB,
    dim           INTEGER,
    weight        REAL DEFAULT 1.0,
    source_conv   INTEGER,
    created_at    TEXT,
    updated_at    TEXT,
    last_used_at  TEXT,
    deleted       INTEGER DEFAULT 0,
    owner         TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_col ON memory_entries(collection_id);
CREATE INDEX IF NOT EXISTS idx_memories_del ON memory_entries(deleted);
CREATE TABLE IF NOT EXISTS jobs (
    jid           TEXT PRIMARY KEY,
    kind          TEXT,
    label         TEXT,
    collection_id INTEGER,
    status        TEXT DEFAULT 'running',
    logs          TEXT DEFAULT '[]',
    result        TEXT,
    error         TEXT,
    trace         TEXT,
    created_at    TEXT,
    finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT UNIQUE NOT NULL,
    pw_hash       TEXT NOT NULL,
    salt          TEXT NOT NULL,
    role          TEXT DEFAULT 'user',
    enabled       INTEGER DEFAULT 1,
    created_at    TEXT,
    last_login_at TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
    token      TEXT PRIMARY KEY,
    username   TEXT NOT NULL,
    role       TEXT NOT NULL,
    created_at TEXT,
    expires_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_exp ON sessions(expires_at);
"""

# FTS5 trigram index over chunk text. External content keeps one copy of the
# text; triggers follow chunks so ingest/reindex/delete need no extra code.
# Trigram matches CJK substrings without a Chinese dictionary.
FTS_AVAILABLE = True
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='trigram');
CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid,text) VALUES(new.id,new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts,rowid,text) VALUES('delete',old.id,old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts,rowid,text) VALUES('delete',old.id,old.text);
    INSERT INTO chunks_fts(rowid,text) VALUES(new.id,new.text);
END;
"""


def connect() -> sqlite3.Connection:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Real-time scanners (e.g. 360) can hold the DB file without write
    # sharing for tens of seconds; Windows then hands SQLite a read-only
    # handle and the first write fails with "readonly database". Probe
    # writability on open and reopen with backoff to absorb that window.
    deadline = time.time() + 60
    while True:
        con = sqlite3.connect(str(config.DB_PATH), check_same_thread=False, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            con.execute("BEGIN IMMEDIATE")
            con.rollback()
            return con
        except sqlite3.OperationalError as e:
            con.close()
            msg = str(e)
            transient = "readonly" in msg or "locked" in msg
            if not transient or time.time() >= deadline:
                raise
            time.sleep(2.0)
            _LOG.warning("数据库暂时不可写，2 秒后重开连接：%s", msg)


@contextlib.contextmanager
def _conn():
    """Transaction context that ALSO closes the connection.

    ``with connect() as con`` only commits/rolls back — sqlite3's context
    manager never closes, so handles used to linger until GC. Always go
    through ``_conn()`` so every caller deterministically releases the fd.
    """
    con = connect()
    try:
        with con:
            yield con
    finally:
        con.close()


def init_db() -> int:
    """Create/migrate the schema and return the default collection id.

    Existing databases get the new columns via idempotent ALTER TABLE, and all
    pre-existing documents/conversations are attached to the default library.
    """
    global FTS_AVAILABLE
    with _LOCK, _conn() as con:
        con.executescript(SCHEMA)
        try:
            con.executescript(FTS_SCHEMA)
            # count(*) on an external-content table reads the content table and
            # always looks full; docsize has one row per indexed document.
            n_fts = con.execute(
                "SELECT count(*) FROM chunks_fts_docsize").fetchone()[0]
            n_chunks = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
            if n_fts != n_chunks:
                con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        except sqlite3.Error:
            FTS_AVAILABLE = False
        dcols = {r["name"] for r in con.execute("PRAGMA table_info(documents)")}
        if "collection_id" not in dcols:
            con.execute("ALTER TABLE documents ADD COLUMN collection_id INTEGER DEFAULT 1")
        ccols = {r["name"] for r in con.execute("PRAGMA table_info(conversations)")}
        if "collection_id" not in ccols:
            con.execute("ALTER TABLE conversations ADD COLUMN collection_id INTEGER")
        if "raw_path" not in dcols:
            con.execute("ALTER TABLE documents ADD COLUMN raw_path TEXT")
        if "owner" not in ccols:
            con.execute("ALTER TABLE conversations ADD COLUMN owner TEXT")
        mcols = {r["name"] for r in con.execute("PRAGMA table_info(memory_entries)")}
        if "owner" not in mcols:
            con.execute("ALTER TABLE memory_entries ADD COLUMN owner TEXT")
        # Chat attachments (v2.5.57): a message may carry files that ride with
        # it instead of being ingested into a library. Stored as JSON so the
        # history survives restarts without a separate table.
        msgcols = {r["name"] for r in con.execute("PRAGMA table_info(messages)")}
        if "attachments" not in msgcols:
            con.execute("ALTER TABLE messages ADD COLUMN attachments TEXT")
        # Collection-level ownership (v2.5.53): documents/chunks inherit the
        # visibility of the collection they belong to. Existing collections
        # stay owner=NULL = SHARED on purpose — pre-multiuser corpora (the
        # legal library) must remain visible to every account, unlike
        # conversations/memory which were backfilled to 'admin'.
        kcols = {r["name"] for r in con.execute("PRAGMA table_info(collections)")}
        if "owner" not in kcols:
            con.execute("ALTER TABLE collections ADD COLUMN owner TEXT")
        # Pre-multiuser rows belonged to the seeded admin; keep them visible
        # to that account and invisible to newly created members.
        con.execute("UPDATE conversations SET owner='admin' WHERE owner IS NULL")
        con.execute("UPDATE memory_entries SET owner='admin' WHERE owner IS NULL")
        row = con.execute("SELECT id FROM collections WHERE is_default=1").fetchone()
        if row:
            did = int(row["id"])
        else:
            cur = con.execute(
                "INSERT INTO collections(name,description,is_default,created_at,updated_at) "
                "VALUES(?,?,1,?,?)",
                ("默认知识库", "系统自动创建，包含升级前已导入的文档", _now(), _now()))
            did = int(cur.lastrowid)
        con.execute("UPDATE documents SET collection_id=? WHERE collection_id IS NULL", (did,))
        con.execute("UPDATE conversations SET collection_id=? WHERE collection_id IS NULL", (did,))
        # Jobs left "running" by a previous process can never finish: mark
        # them as interrupted so the task centre stops polling them forever.
        con.execute(
            "UPDATE jobs SET status='error', finished_at=?, "
            "error=COALESCE(error,'服务重启，任务被中断') WHERE status='running'",
            (_now(),))
        return did


def backup_db(keep: int = 7) -> str | None:
    """Online backup of the SQLite database into data/backups (rotate keep).

    Uses sqlite3's backup API, so it is safe while other threads write.
    Returns the backup path, or None when skipped/failed (best-effort: a
    failed backup must never block startup).
    """
    try:
        src = Path(str(config.DB_PATH))
        if not src.is_file():
            return None
        bdir = src.parent / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        dst = bdir / ("kb-%s.sqlite3"
                      % time.strftime("%Y%m%d-%H%M%S"))
        with sqlite3.connect(str(src)) as scon, \
                sqlite3.connect(str(dst)) as dcon:
            scon.backup(dcon)
        olds = sorted(bdir.glob("kb-*.sqlite3"))
        for old in olds[:-keep] if keep > 0 else []:
            try:
                old.unlink()
            except OSError:
                pass
        return str(dst)
    except Exception:
        return None


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Collections (first-class knowledge bases)
# ---------------------------------------------------------------------------

def default_collection_id() -> int:
    with _LOCK, _conn() as con:
        row = con.execute("SELECT id FROM collections WHERE is_default=1").fetchone()
        if row:
            return int(row["id"])
        row = con.execute("SELECT id FROM collections ORDER BY id LIMIT 1").fetchone()
        return int(row["id"]) if row else 1


def list_collections(owner: str | None = None,
                     is_admin: bool = True) -> list[dict]:
    with _LOCK, _conn() as con:
        # Non-admin accounts only see shared collections (owner IS NULL)
        # plus their own; admins see everything.
        where = ""
        args: list = []
        if not is_admin and owner is not None:
            where = " WHERE c.owner IS NULL OR c.owner=? "
            args = [owner]
        rows = con.execute(
            "SELECT c.*, "
            "(SELECT COUNT(*) FROM documents d WHERE d.collection_id=c.id) AS n_docs, "
            "(SELECT COUNT(*) FROM chunks k JOIN documents d ON d.id=k.doc_id "
            " WHERE d.collection_id=c.id) AS n_chunks, "
            "(SELECT COUNT(*) FROM chunks k JOIN documents d ON d.id=k.doc_id "
            " WHERE d.collection_id=c.id AND k.vec IS NOT NULL) AS n_vectors, "
            "(SELECT GROUP_CONCAT(DISTINCT d.vec_mode) FROM documents d "
            " WHERE d.collection_id=c.id) AS modes "
            "FROM collections c%s ORDER BY c.is_default DESC, c.id" % where,
            args).fetchall()
        return [dict(r) for r in rows]


def visible_collection_ids(owner: str | None,
                           is_admin: bool) -> list[int] | None:
    """Retrieval scope for the requesting account.

    Returns ``None`` when there is no restriction (admins), otherwise the
    ids of collections the account may search (shared + own).
    """
    if is_admin:
        return None
    with _LOCK, _conn() as con:
        rows = con.execute(
            "SELECT id FROM collections WHERE owner IS NULL OR owner=?",
            (owner,)).fetchall()
    return [int(r["id"]) for r in rows]


def get_collection(cid: int) -> dict | None:
    with _LOCK, _conn() as con:
        row = con.execute("SELECT * FROM collections WHERE id=?", (cid,)).fetchone()
        return dict(row) if row else None


def create_collection(name: str, description: str = "",
                      owner: str | None = None) -> int:
    name = " ".join((name or "").split())[:60]
    if not name:
        raise ValueError("知识库名称不能为空")
    with _LOCK, _conn() as con:
        if con.execute("SELECT 1 FROM collections WHERE name=?", (name,)).fetchone():
            raise ValueError("已存在同名知识库：%s" % name)
        cur = con.execute(
            "INSERT INTO collections(name,description,is_default,owner,"
            "created_at,updated_at) VALUES(?,?,0,?,?,?)",
            (name, description or "", owner, _now(), _now()))
        return int(cur.lastrowid)


def update_collection(cid: int, name: str | None = None,
                      description: str | None = None) -> bool:
    with _LOCK, _conn() as con:
        row = con.execute("SELECT * FROM collections WHERE id=?", (cid,)).fetchone()
        if not row:
            return False
        new_name = " ".join((name or row["name"]).split())[:60]
        if not new_name:
            raise ValueError("知识库名称不能为空")
        dup = con.execute("SELECT 1 FROM collections WHERE name=? AND id<>?",
                          (new_name, cid)).fetchone()
        if dup:
            raise ValueError("已存在同名知识库：%s" % new_name)
        con.execute("UPDATE collections SET name=?,description=?,updated_at=? WHERE id=?",
                    (new_name, row["description"] if description is None else description,
                     _now(), cid))
        return True


def set_default_collection(cid: int) -> bool:
    with _LOCK, _conn() as con:
        if not con.execute("SELECT 1 FROM collections WHERE id=?", (cid,)).fetchone():
            return False
        con.execute("UPDATE collections SET is_default=0")
        con.execute("UPDATE collections SET is_default=1,updated_at=? WHERE id=?",
                    (_now(), cid))
        return True


def delete_collection(cid: int) -> bool:
    global _VERSION
    _VERSION += 1
    with _LOCK, _conn() as con:
        row = con.execute("SELECT is_default FROM collections WHERE id=?", (cid,)).fetchone()
        if not row or row["is_default"]:
            return False
        # Explicit cleanup keeps old databases (created before the FK existed) safe.
        raws = [r["raw_path"] for r in con.execute(
            "SELECT DISTINCT raw_path FROM documents "
            "WHERE collection_id=? AND raw_path IS NOT NULL", (cid,)).fetchall()]
        sources = [r["path"] for r in con.execute(
            "SELECT DISTINCT path FROM documents WHERE collection_id=?", (cid,))]
        con.execute("DELETE FROM chunks WHERE doc_id IN "
                    "(SELECT id FROM documents WHERE collection_id=?)", (cid,))
        con.execute("DELETE FROM documents WHERE collection_id=?", (cid,))
        for raw in raws:
            if not con.execute("SELECT 1 FROM documents WHERE raw_path=? LIMIT 1",
                               (raw,)).fetchone():
                try:
                    Path(raw).unlink(missing_ok=True)
                except OSError:
                    pass
        for src in sources:
            try:
                p = Path(src)
                if p.is_relative_to(config.DATA_DIR) and p.is_file():
                    p.unlink()
            except OSError:
                pass
        con.execute("DELETE FROM memory_entries WHERE collection_id=?", (cid,))
        # Keep chat history: move orphaned conversations to the default library.
        fallback = con.execute("SELECT id FROM collections WHERE is_default=1").fetchone()
        if fallback:
            con.execute("UPDATE conversations SET collection_id=? WHERE collection_id=?",
                        (int(fallback["id"]), cid))
        return con.execute("DELETE FROM collections WHERE id=?", (cid,)).rowcount > 0


def save_document(path: str, name: str, kind: str, size: int, mtime: float,
                  chunks: list[str], vecs: list[bytes | None], dim: int,
                  vec_mode: str, collection_id: int | None = None,
                  raw_path: str | None = None) -> int:
    """Replace a document in place, keeping doc_id AND chunk_ids stable.

    The old implementation deleted the row by path and re-inserted it, which
    (a) broke every citation stored in earlier conversations and (b) silently
    moved a file out of another collection when the same path was ingested
    twice, because documents.path is UNIQUE across all collections.
    """
    global _VERSION
    _VERSION += 1
    cid = collection_id or default_collection_id()
    pairs = list(zip(chunks, vecs))
    with _LOCK, _conn() as con:
        row = con.execute(
            "SELECT id,collection_id FROM documents WHERE path=?", (path,)
        ).fetchone()
        if row:
            old_cid = int(row["collection_id"] or 1)
            if old_cid != cid:
                raise ValueError(
                    "文件已属于知识库 #%d，不能静默搬走：%s" % (old_cid, name))
            doc_id = int(row["id"])
            old = [r["id"] for r in con.execute(
                "SELECT id FROM chunks WHERE doc_id=? ORDER BY ord,id", (doc_id,))]
            for i, (text, vec) in enumerate(pairs):
                if i < len(old):
                    con.execute("UPDATE chunks SET ord=?,text=?,vec=?,dim=? WHERE id=?",
                                (i, text, vec, dim, old[i]))
                else:
                    con.execute("INSERT INTO chunks(doc_id,ord,text,vec,dim) "
                                "VALUES(?,?,?,?,?)", (doc_id, i, text, vec, dim))
            if len(old) > len(pairs):
                con.executemany("DELETE FROM chunks WHERE id=?",
                                [(x,) for x in old[len(pairs):]])
            con.execute(
                "UPDATE documents SET name=?,kind=?,size=?,mtime=?,added_at=?,"
                "n_chunks=?,vec_mode=?,collection_id=?,"
                "raw_path=COALESCE(?,raw_path) WHERE id=?",
                (name, kind, size, mtime, _now(), len(pairs), vec_mode, cid,
                 raw_path, doc_id))
            return doc_id
        cur = con.execute(
            "INSERT INTO documents(path,name,kind,size,mtime,added_at,n_chunks,vec_mode,"
            "collection_id,raw_path) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (path, name, kind, size, mtime, _now(), len(pairs), vec_mode, cid,
             raw_path),
        )
        doc_id = int(cur.lastrowid)
        con.executemany(
            "INSERT INTO chunks(doc_id,ord,text,vec,dim) VALUES(?,?,?,?,?)",
            [(doc_id, i, t, v, dim) for i, (t, v) in enumerate(pairs)],
        )
        return doc_id


def replace_chunks(doc_id: int, chunks: list[str], vecs: list[bytes | None],
                   dim: int, vec_mode: str, size: int | None = None,
                   mtime: float | None = None) -> bool:
    """Re-index in place, keeping both document id and chunk ids stable.

    DELETE+INSERT would allocate fresh chunk ids and break citation lookups
    stored in earlier conversations, so existing rows are UPDATEd instead.
    """
    global _VERSION
    _VERSION += 1
    with _LOCK, _conn() as con:
        if not con.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone():
            return False
        old = [r["id"] for r in con.execute(
            "SELECT id FROM chunks WHERE doc_id=? ORDER BY ord,id", (doc_id,))]
        for i, (text, vec) in enumerate(zip(chunks, vecs)):
            if i < len(old):
                con.execute("UPDATE chunks SET ord=?,text=?,vec=?,dim=? WHERE id=?",
                            (i, text, vec, dim, old[i]))
            else:
                con.execute(
                    "INSERT INTO chunks(doc_id,ord,text,vec,dim) VALUES(?,?,?,?,?)",
                    (doc_id, i, text, vec, dim))
        if len(old) > len(chunks):
            con.executemany("DELETE FROM chunks WHERE id=?",
                            [(x,) for x in old[len(chunks):]])
        con.execute("UPDATE documents SET n_chunks=?,vec_mode=?,added_at=?,"
                    "size=COALESCE(?,size),mtime=COALESCE(?,mtime) WHERE id=?",
                    (len(chunks), vec_mode, _now(), size, mtime, doc_id))
        return True


def list_documents(collection_id: int | None = None,
                   collection_ids: list[int] | None = None) -> list[dict]:
    with _LOCK, _conn() as con:
        frag, sargs = _scope_sql(collection_id, collection_ids)
        return [dict(r) for r in con.execute(
            "SELECT d.id,d.path,d.name,d.kind,d.size,d.mtime,d.added_at,d.n_chunks,"
            "d.vec_mode,d.collection_id,d.raw_path,c.name AS collection_name "
            "FROM documents d LEFT JOIN collections c ON c.id=d.collection_id "
            "WHERE 1=1%s ORDER BY d.id DESC" % frag, tuple(sargs))]


def get_document(doc_id: int) -> dict | None:
    with _LOCK, _conn() as con:
        row = con.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        return dict(row) if row else None


def delete_document(doc_id: int) -> bool:
    global _VERSION
    _VERSION += 1
    with _LOCK, _conn() as con:
        # Explicit cleanup also keeps old databases (created before the FK
        # ON DELETE CASCADE existed) from leaving orphan chunks / FTS rows.
        row = con.execute("SELECT raw_path, path FROM documents WHERE id=?",
                          (doc_id,)).fetchone()
        con.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        cur = con.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        removed = cur.rowcount > 0
        raw = row["raw_path"] if row else None
        if removed and raw and not con.execute(
                "SELECT 1 FROM documents WHERE raw_path=? LIMIT 1", (raw,)).fetchone():
            try:
                Path(raw).unlink(missing_ok=True)
            except OSError:
                pass
        if removed and row and row["path"]:
            # Only remove files we own; /api/ingest may reference outside paths.
            try:
                src = Path(row["path"])
                if src.is_relative_to(config.DATA_DIR) and src.is_file():
                    src.unlink()
            except OSError:
                pass
        return removed


def _scope_sql(collection_id: int | None,
               collection_ids: list[int] | None) -> tuple[str, list]:
    """WHERE fragment restricting a query to the visible collection scope.

    ``collection_ids`` (multi-collection scope, mutually exclusive with
    ``collection_id``) comes from :func:`visible_collection_ids`. An empty
    id list means "nothing visible" and must match no rows at all.
    """
    if collection_ids is not None:
        ids = [int(c) for c in collection_ids]
        if not ids:
            return (" AND 1=0", [])
        marks = ",".join("?" * len(ids))
        return (" AND d.collection_id IN (%s)" % marks, ids)
    if collection_id is not None:
        return (" AND d.collection_id=?", [collection_id])
    return ("", [])


def all_vectors(mode: str | None = None,
                collection_id: int | None = None,
                require_vec: bool = True,
                collection_ids: list[int] | None = None) -> list[sqlite3.Row]:
    with _LOCK, _conn() as con:
        sql = ("SELECT c.id, c.doc_id, c.ord, c.text, c.vec, c.dim, d.name AS doc_name, "
               "d.path AS doc_path, d.vec_mode FROM chunks c "
               "JOIN documents d ON d.id = c.doc_id WHERE 1=1")
        args: list = []
        if require_vec:
            sql += " AND c.vec IS NOT NULL"
        if mode:
            sql += " AND d.vec_mode = ?"
            args.append(mode)
        frag, sargs = _scope_sql(collection_id, collection_ids)
        sql += frag
        args.extend(sargs)
        return con.execute(sql, tuple(args)).fetchall()


def _fts_query(query: str) -> str:
    """Build a trigram phrase query. Parts under 3 chars produce no trigram."""
    clean = re.sub(r"[^\w\u4e00-\u9fff]+", " ", query or "").strip()
    parts = [p.replace('"', "") for p in clean.split()]
    parts = [p for p in parts if len(p) >= 3]
    return " OR ".join('"%s"' % p for p in parts)


def _like_scores(query: str, collection_id: int | None,
                 limit: int, collection_ids: list[int] | None = None
                 ) -> dict[int, float]:
    """Substring fallback for short CJK queries that produce no trigram."""
    clean = re.sub(r"[^\w\u4e00-\u9fff]+", " ", query or "").strip()
    parts = [p for p in clean.split() if p]
    if not parts:
        return {}
    # ESCAPE is required for the backslash escaping below to take effect,
    # otherwise a literal % or _ in the query acts as a wildcard.
    clauses = " OR ".join("c.text LIKE ? ESCAPE '\\'" for _ in parts)
    params = ["%%%s%%" % p.replace("%", "\\%").replace("_", "\\_") for p in parts]
    frag, sargs = _scope_sql(collection_id, collection_ids)
    try:
        with _LOCK, _conn() as con:
            rows = con.execute(
                "SELECT c.id AS cid, c.text AS txt FROM chunks c "
                "JOIN documents d ON d.id=c.doc_id "
                "WHERE (%s)%s LIMIT ?" % (clauses, frag),
                (*params, *sargs, limit * 4)).fetchall()
    except sqlite3.Error:
        return {}
    # Rank by total occurrences of the query parts, then normalise.
    scored = [(int(r["cid"]), sum(r["txt"].count(p) for p in parts))
              for r in rows]
    scored = [x for x in scored if x[1] > 0][:limit]
    if not scored:
        return {}
    hi = max(v for _, v in scored)
    return {cid: (0.5 + 0.5 * v / hi) for cid, v in scored}


def fts_scores(query: str, collection_id: int | None = None,
               limit: int = 40,
               collection_ids: list[int] | None = None) -> dict[int, float]:
    """Return {chunk_id: relevance in [0,1]} ranked by FTS5 trigram bm25.

    Short queries (<3 chars) yield no trigram tokens, so a LIKE substring
    pass keeps Chinese two-character terms searchable.
    """
    q = _fts_query(query)
    if not q:
        return (_like_scores(query, collection_id, limit, collection_ids)
                if FTS_AVAILABLE else {})
    frag, sargs = _scope_sql(collection_id, collection_ids)
    if FTS_AVAILABLE:
        try:
            with _LOCK, _conn() as con:
                rows = con.execute(
                    "SELECT f.rowid AS cid, bm25(chunks_fts) AS s "
                    "FROM chunks_fts f "
                    "JOIN chunks c ON c.id=f.rowid "
                    "JOIN documents d ON d.id=c.doc_id "
                    "WHERE chunks_fts MATCH ?%s "
                    "ORDER BY s LIMIT ?" % frag,
                    (q, *sargs, limit)).fetchall()
            vals = [-float(r["s"]) for r in rows]  # bm25 negative: smaller is better
            if vals:
                lo, hi = min(vals), max(vals)
                return {int(r["cid"]): ((v - lo) / (hi - lo) if hi - lo > 1e-9
                                        else 1.0)
                        for r, v in zip(rows, vals)}
        except sqlite3.Error:
            _LOG.warning("FTS5 query failed; falling back to LIKE for %r",
                         query, exc_info=True)
        # Trigram query valid but no hits (e.g. two-char term inside a
        # longer token): fall back to substring matching as well.
        return _like_scores(query, collection_id, limit, collection_ids)
    return {}


def get_chunks(doc_id: int) -> list[dict]:
    with _LOCK, _conn() as con:
        return [dict(r) for r in con.execute(
            "SELECT id,ord,text FROM chunks WHERE doc_id = ? ORDER BY ord", (doc_id,))]


def get_chunk_context(chunk_id: int, radius: int = 1) -> dict | None:
    """Return neighbouring chunks so a citation can be inspected in context."""
    with _LOCK, _conn() as con:
        row = con.execute(
            "SELECT c.id,c.doc_id,c.ord,d.name AS doc_name,d.path AS doc_path "
            "FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE c.id=?",
            (chunk_id,)).fetchone()
        if not row:
            return None
        lo, hi = row["ord"] - radius, row["ord"] + radius
        parts = [dict(r) for r in con.execute(
            "SELECT id,ord,text FROM chunks WHERE doc_id=? AND ord BETWEEN ? AND ? "
            "ORDER BY ord", (row["doc_id"], lo, hi))]
        return {"chunk_id": chunk_id, "target_ord": row["ord"],
                "doc_id": row["doc_id"], "doc_name": row["doc_name"],
                "doc_path": row["doc_path"], "chunks": parts}


def save_model(rec: dict) -> int:
    with _LOCK, _conn() as con:
        if "error" in rec:
            con.execute(
                "INSERT INTO models(path,name,size,mtime,added_at,error) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(path) DO UPDATE SET error=excluded.error, size=excluded.size, "
                "mtime=excluded.mtime, added_at=excluded.added_at",
                (rec["path"], rec.get("name"), rec.get("size"), rec.get("mtime"),
                 _now(), rec["error"]),
            )
            return 0
        s = rec.get("summary", {})
        cur = con.execute(
            "INSERT INTO models(path,name,size,mtime,version,arch,n_params,n_tensors,"
            "weight_bytes,quant,summary,metadata,added_at,error) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,NULL) "
            "ON CONFLICT(path) DO UPDATE SET name=excluded.name, size=excluded.size, "
            "mtime=excluded.mtime, version=excluded.version, arch=excluded.arch, "
            "n_params=excluded.n_params, n_tensors=excluded.n_tensors, "
            "weight_bytes=excluded.weight_bytes, quant=excluded.quant, "
            "summary=excluded.summary, metadata=excluded.metadata, "
            "added_at=excluded.added_at, error=NULL",
            (rec["path"], rec["name"], rec["size"], rec.get("mtime"), rec["version"],
             str(s.get("architecture", "")), rec["n_params"], rec["n_tensors"],
             rec["weight_bytes"], json.dumps(rec["quant"], ensure_ascii=False),
             json.dumps(s, ensure_ascii=False, default=str),
             json.dumps(rec["metadata"], ensure_ascii=False, default=str), _now()),
        )
        mid = int(cur.lastrowid)
        if not mid:
            row = con.execute("SELECT id FROM models WHERE path=?", (rec["path"],)).fetchone()
            mid = int(row["id"])
        con.execute("DELETE FROM model_tensors WHERE model_id = ?", (mid,))
        con.executemany(
            "INSERT INTO model_tensors(model_id,name,dims,type,n_elements,bytes,offset) "
            "VALUES(?,?,?,?,?,?,?)",
            [(mid, t["name"], json.dumps(t["dims"]), t["type"], t["n_elements"],
              t["bytes"], t["offset"]) for t in rec["tensors"]],
        )
        return mid


def list_models() -> list[dict]:
    with _LOCK, _conn() as con:
        rows = [dict(r) for r in con.execute(
            "SELECT id,path,name,size,version,arch,n_params,n_tensors,weight_bytes,"
            "added_at,error FROM models ORDER BY id DESC")]
    for r in rows:
        r["n_params_label"] = _params(r["n_params"])
    return rows


def get_model(mid: int) -> dict | None:
    with _LOCK, _conn() as con:
        row = con.execute("SELECT * FROM models WHERE id = ?", (mid,)).fetchone()
        if not row:
            return None
        out = dict(row)
        out["tensors"] = [dict(t) for t in con.execute(
            "SELECT name,dims,type,n_elements,bytes,offset FROM model_tensors "
            "WHERE model_id = ? ORDER BY id", (mid,))]
    for key in ("quant", "summary", "metadata"):
        try:
            out[key] = json.loads(out[key]) if out.get(key) else {}
        except (ValueError, TypeError):
            out[key] = {}
    return out


def delete_model(mid: int) -> bool:
    with _LOCK, _conn() as con:
        return con.execute("DELETE FROM models WHERE id = ?", (mid,)).rowcount > 0


def stats() -> dict:
    with _LOCK, _conn() as con:
        d = con.execute("SELECT COUNT(*) n, COALESCE(SUM(n_chunks),0) c FROM documents").fetchone()
        v = con.execute("SELECT COUNT(*) n FROM chunks WHERE vec IS NOT NULL").fetchone()
        m = con.execute("SELECT COUNT(*) n FROM models").fetchone()
        cv = con.execute("SELECT COUNT(*) n FROM conversations").fetchone()
        cl = con.execute("SELECT COUNT(*) n FROM collections").fetchone()
        return {"documents": d["n"], "chunks": d["c"], "vectors": v["n"],
                "models": m["n"], "conversations": cv["n"],
                "collections": cl["n"]}


# ---------------------------------------------------------------------------
# Conversations (persisted chat history for the sidebar)
# ---------------------------------------------------------------------------

def create_conversation(title: str = "新对话",
                        collection_id: int | None = None,
                        owner: str | None = None) -> int:
    cid = collection_id or default_collection_id()
    with _LOCK, _conn() as con:
        cur = con.execute(
            "INSERT INTO conversations(title,created_at,updated_at,collection_id,owner) "
            "VALUES(?,?,?,?,?)",
            (title or "新对话", _now(), _now(), cid, owner or "admin"),
        )
        return int(cur.lastrowid)


def list_conversations(limit: int = 60,
                       collection_id: int | None = None,
                       owner: str | None = None) -> list[dict]:
    with _LOCK, _conn() as con:
        rows = con.execute(
            "SELECT c.id,c.title,c.created_at,c.updated_at,c.collection_id,"
            "(SELECT COUNT(*) FROM messages m WHERE m.conv_id=c.id) AS n_messages, "
            "(SELECT name FROM collections k WHERE k.id=c.collection_id) AS collection_name "
            "FROM conversations c WHERE (? IS NULL OR c.collection_id=?) "
            "AND (? IS NULL OR c.owner=?) "
            "ORDER BY c.updated_at DESC,c.id DESC LIMIT ?",
            (collection_id, collection_id, owner, owner, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def get_conversation(cid: int) -> dict | None:
    with _LOCK, _conn() as con:
        row = con.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
        if not row:
            return None
        out = dict(row)
        msgs = [dict(r) for r in con.execute(
            "SELECT id,role,content,hits,mode,note,attachments,created_at FROM messages "
            "WHERE conv_id = ? ORDER BY id", (cid,))]
    for m in msgs:
        try:
            m["hits"] = json.loads(m["hits"]) if m.get("hits") else []
        except (ValueError, TypeError):
            m["hits"] = []
        try:
            m["attachments"] = (json.loads(m["attachments"])
                                if m.get("attachments") else [])
        except (ValueError, TypeError):
            m["attachments"] = []
    out["messages"] = msgs
    return out


def add_message(cid: int, role: str, content: str,
                hits: list[dict] | None = None, mode: str = "",
                note: str = "",
                attachments: list[dict] | None = None) -> int:
    with _LOCK, _conn() as con:
        cur = con.execute(
            "INSERT INTO messages(conv_id,role,content,hits,mode,note,"
            "attachments,created_at) VALUES(?,?,?,?,?,?,?,?)",
            (cid, role, content, json.dumps(hits or [], ensure_ascii=False),
             mode, note, json.dumps(attachments or [], ensure_ascii=False),
             _now()),
        )
        if role == "user":
            row = con.execute("SELECT title FROM conversations WHERE id=?", (cid,)).fetchone()
            if row and row["title"] in ("", "新对话"):
                title = " ".join(content.split())[:24] or "新对话"
                con.execute("UPDATE conversations SET title=? WHERE id=?", (title, cid))
        con.execute("UPDATE conversations SET updated_at=? WHERE id=?", (_now(), cid))
        return int(cur.lastrowid)


def rename_conversation(cid: int, title: str, owner: str | None = None) -> bool:
    with _LOCK, _conn() as con:
        return con.execute(
            "UPDATE conversations SET title=?,updated_at=? WHERE id=? "
            "AND (? IS NULL OR owner=?)",
            (" ".join((title or "").split())[:60] or "新对话", _now(), cid,
             owner, owner)
        ).rowcount > 0


def delete_conversation(cid: int, owner: str | None = None) -> bool:
    with _LOCK, _conn() as con:
        return con.execute(
            "DELETE FROM conversations WHERE id=? AND (? IS NULL OR owner=?)",
            (cid, owner, owner)).rowcount > 0


def _params(n: Any) -> str:
    from .util import human_params
    return human_params(n or 0)


# ---------------------------------------------------------------------------
# Long-term memory (cross-session preferences / facts, vector recall)
# ---------------------------------------------------------------------------

def add_memory(content: str, kind: str = "fact",
               vector: bytes | None = None, dim: int = 0,
               source_conv: int | None = None,
               collection_id: int | None = None,
               owner: str | None = None) -> int:
    """Store one memory entry. Duplicate (same content) bumps weight instead."""
    content = " ".join((content or "").split())[:500]
    if not content:
        return 0
    cid = collection_id or default_collection_id()
    with _LOCK, _conn() as con:
        dup = con.execute(
            "SELECT id,weight FROM memory_entries "
            "WHERE content=? AND collection_id=? AND deleted=0 "
            "AND (? IS NULL OR owner=?)",
            (content, cid, owner, owner)).fetchone()
        if dup:
            con.execute(
                "UPDATE memory_entries SET weight=MIN(5.0,weight+0.25),"
                "updated_at=?,last_used_at=? WHERE id=?",
                (_now(), _now(), int(dup["id"])))
            return int(dup["id"])
        cur = con.execute(
            "INSERT INTO memory_entries(collection_id,content,kind,vector,dim,"
            "weight,source_conv,created_at,updated_at,last_used_at,deleted,owner) "
            "VALUES(?,?,?,?,?,1.0,?,?,?,?,0,?)",
            (cid, content, kind, vector, dim, source_conv,
             _now(), _now(), _now(), owner or "admin"))
        return int(cur.lastrowid)


def count_memories() -> int:
    """True total (list_memories is capped at 200 for the UI)."""
    with _LOCK, _conn() as con:
        return int(con.execute(
            "SELECT COUNT(*) FROM memory_entries WHERE deleted=0").fetchone()[0])


def list_memories(collection_id: int | None = None,
                  limit: int = 200,
                  include_deleted: bool = False,
                  owner: str | None = None) -> list[dict]:
    with _LOCK, _conn() as con:
        sql = ("SELECT id,collection_id,content,kind,weight,source_conv,owner,"
               "created_at,updated_at,last_used_at FROM memory_entries "
               "WHERE (? IS NULL OR collection_id=?) AND (? IS NULL OR owner=?)"
               + ("" if include_deleted else " AND deleted=0") +
               " ORDER BY weight DESC,last_used_at DESC,id DESC LIMIT ?")
        rows = con.execute(sql, (collection_id, collection_id, owner, owner,
                                 limit)).fetchall()
        return [dict(r) for r in rows]


def get_memory(mid: int) -> dict | None:
    with _LOCK, _conn() as con:
        row = con.execute(
            "SELECT * FROM memory_entries WHERE id=?", (mid,)).fetchone()
        return dict(row) if row else None


def all_memory_vectors(collection_id: int | None = None,
                       min_weight: float = 0.0,
                       owner: str | None = None) -> list[dict]:
    """Rows usable for vector recall (not deleted, has a vector)."""
    with _LOCK, _conn() as con:
        rows = con.execute(
            "SELECT id,content,kind,vector,dim,weight FROM memory_entries "
            "WHERE deleted=0 AND vector IS NOT NULL AND weight>=? "
            "AND (? IS NULL OR collection_id=?) AND (? IS NULL OR owner=?)",
            (min_weight, collection_id, collection_id, owner, owner)).fetchall()
        return [dict(r) for r in rows]


def touch_memory(mid: int, delta: float = 0.0) -> None:
    """Bump last_used_at and optionally shift weight (recall reinforcement)."""
    with _LOCK, _conn() as con:
        if delta:
            con.execute(
                "UPDATE memory_entries SET weight=MAX(0.0,MIN(5.0,weight+?)),"
                "last_used_at=?,updated_at=? WHERE id=? AND deleted=0",
                (delta, _now(), _now(), mid))
        else:
            con.execute(
                "UPDATE memory_entries SET last_used_at=? WHERE id=? AND deleted=0",
                (_now(), mid))


def decay_memories(days: int = 30, factor: float = 0.9) -> int:
    """Age entries unused for >days: weight *= factor (long-term forgetting)."""
    from datetime import datetime, timedelta
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    with _LOCK, _conn() as con:
        cur = con.execute(
            "UPDATE memory_entries SET weight=weight*?,updated_at=? "
            "WHERE deleted=0 AND last_used_at<? AND weight>0.05",
            (factor, _now(), cutoff))
        return cur.rowcount


def delete_memory(mid: int, owner: str | None = None) -> bool:
    with _LOCK, _conn() as con:
        return con.execute(
            "UPDATE memory_entries SET deleted=1,updated_at=? WHERE id=? "
            "AND (? IS NULL OR owner=?)",
            (_now(), mid, owner, owner)).rowcount > 0


def clear_memories(collection_id: int | None = None,
                   owner: str | None = None) -> int:
    with _LOCK, _conn() as con:
        cur = con.execute(
            "UPDATE memory_entries SET deleted=1,updated_at=? "
            "WHERE (? IS NULL OR collection_id=?) AND (? IS NULL OR owner=?)",
            (_now(), collection_id, collection_id, owner, owner))
        return cur.rowcount


# ---------------------------------------------------------------------------
# Async jobs (persisted so history survives a service restart)
# ---------------------------------------------------------------------------

def _jsonable(v: Any) -> Any:
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return v


def create_job(jid: str, kind: str, label: str,
               collection_id: int | None = None) -> None:
    with _LOCK, _conn() as con:
        con.execute(
            "INSERT OR IGNORE INTO jobs(jid,kind,label,collection_id,status,"
            "logs,created_at) VALUES(?,?,?,?,?,?,?)",
            (jid, kind, label, collection_id, "running", "[]", _now()))


def set_job_logs(jid: str, logs: list[str]) -> None:
    with _LOCK, _conn() as con:
        con.execute("UPDATE jobs SET logs=? WHERE jid=?",
                    (json.dumps(logs[-80:], ensure_ascii=False), jid))


def update_job(jid: str, status: str | None = None,
               result: Any = None, error: str | None = None,
               trace: str | None = None,
               finished_at: str | None = None) -> None:
    with _LOCK, _conn() as con:
        sets, vals = [], []
        for col, v in [("status", status), ("result", _jsonable(result)),
                       ("error", error), ("trace", trace),
                       ("finished_at", finished_at)]:
            if v is not None:
                sets.append("%s=?" % col)
                vals.append(v)
        if sets:
            con.execute("UPDATE jobs SET %s WHERE jid=?" % ",".join(sets),
                        vals + [jid])


def get_job(jid: str) -> dict | None:
    with _LOCK, _conn() as con:
        row = con.execute("SELECT * FROM jobs WHERE jid=?", (jid,)).fetchone()
        return dict(row) if row else None


def list_jobs(limit: int = 30) -> list[dict]:
    with _LOCK, _conn() as con:
        rows = con.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC,jid DESC LIMIT ?",
            (limit,)).fetchall()
        return [dict(r) for r in rows]


def job_to_api(r: dict) -> dict:
    """Normalise a DB row to the shape the API / front-end expects."""
    try:
        logs = json.loads(r.get("logs") or "[]")
    except (ValueError, TypeError):
        logs = []
    result = r.get("result")
    if isinstance(result, str) and result:
        try:
            result = json.loads(result)
        except (ValueError, TypeError):
            pass
    return {"id": r["jid"], "kind": r.get("kind"), "label": r.get("label"),
            "collection_id": r.get("collection_id"),
            "created_at": r.get("created_at"),
            "finished_at": r.get("finished_at"),
            "done": r.get("status") in ("done", "error"),
            "logs": logs, "result": result, "error": r.get("error"),
            "trace": r.get("trace")}
