"""Multi-user accounts and cookie sessions.

Stdlib-only: PBKDF2-HMAC-SHA256 for password hashes, SQLite for storage
(users/sessions tables live in store.SCHEMA). Sessions survive service
restarts; expired rows are purged lazily. The legacy single-account
LLAMA_KB_AUTH=user:password env is still accepted as a Basic fallback so
existing HTTP/MCP callers keep working.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timedelta

from . import config, store

SESSION_TTL_DAYS = 7
PBKDF2_ITERS = 120_000
MIN_PASSWORD_LEN = 6
ROLES = ("admin", "user")
ROLE_LABELS = {"admin": "管理员", "user": "成员"}

_LOCK = threading.Lock()

# naive per-username login lockout: 5 failures -> 30 s cooldown
_FAILS: dict[str, list] = {}
LOCKOUT_LIMIT, LOCKOUT_SECONDS = 5, 30


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERS).hex()


@contextlib.contextmanager
def _conn():
    """Commit-and-close transaction scope (sqlite3's CM never closes)."""
    con = store.connect()
    try:
        with con:
            yield con
    finally:
        con.close()


def count() -> int:
    with _LOCK, _conn() as con:
        return con.execute("SELECT count(*) FROM users").fetchone()[0]


def auth_required() -> bool:
    """Auth is on when the legacy env is set or any managed user exists."""
    return bool(config.WEB_AUTH) or count() > 0


def get_by_name(username: str):
    with _LOCK, _conn() as con:
        row = con.execute(
            "SELECT * FROM users WHERE username=?", (username,)).fetchone()
        return dict(row) if row else None


def verify(username: str, password: str):
    """Return the user row on success, None on any failure."""
    u = get_by_name(username)
    if not u or not u["enabled"]:
        return None
    if not hmac.compare_digest(_hash(password, u["salt"]), u["pw_hash"]):
        return None
    return u


# ---------------- account management ----------------

def create(username: str, password: str, role: str = "user") -> int:
    username = (username or "").strip()
    if not username or len(username) > 32:
        raise ValueError("用户名需为 1-32 个字符")
    if not all(c.isalnum() or c in "-_.@" for c in username):
        raise ValueError("用户名仅限字母数字与 -_.@")
    if len(password) < MIN_PASSWORD_LEN:
        raise ValueError("密码至少 %d 位" % MIN_PASSWORD_LEN)
    if role not in ROLES:
        raise ValueError("角色仅限 admin/user")
    salt = secrets.token_hex(16)
    with _LOCK, _conn() as con:
        try:
            cur = con.execute(
                "INSERT INTO users(username,pw_hash,salt,role,enabled,created_at)"
                " VALUES(?,?,?,?,1,?)",
                (username, _hash(password, salt), salt, role, _now()))
        except sqlite3.IntegrityError:
            raise ValueError("用户名已存在")
        return cur.lastrowid


def list_users() -> list[dict]:
    with _LOCK, _conn() as con:
        rows = con.execute(
            "SELECT id,username,role,enabled,created_at,last_login_at"
            " FROM users ORDER BY id").fetchall()
        return [dict(r) for r in rows]


def set_password(uid: int, password: str) -> None:
    if len(password) < MIN_PASSWORD_LEN:
        raise ValueError("密码至少 %d 位" % MIN_PASSWORD_LEN)
    salt = secrets.token_hex(16)
    with _LOCK, _conn() as con:
        con.execute("UPDATE users SET pw_hash=?,salt=? WHERE id=?",
                    (_hash(password, salt), salt, uid))
        con.execute("DELETE FROM sessions WHERE username="
                    "(SELECT username FROM users WHERE id=?)", (uid,))


def set_enabled(uid: int, enabled: bool) -> None:
    with _LOCK, _conn() as con:
        con.execute("UPDATE users SET enabled=? WHERE id=?",
                    (1 if enabled else 0, uid))
        if not enabled:
            con.execute("DELETE FROM sessions WHERE username="
                        "(SELECT username FROM users WHERE id=?)", (uid,))


def set_role(uid: int, role: str) -> None:
    if role not in ROLES:
        raise ValueError("角色仅限 admin/user")
    with _LOCK, _conn() as con:
        n = con.execute(
            "SELECT count(*) FROM users WHERE role='admin' AND enabled=1"
            " AND id<>? AND (SELECT role FROM users WHERE id=?)='admin'",
            (uid, uid)).fetchone()[0]
        if role != "admin" and n == 0:
            raise ValueError("必须保留至少一名启用的管理员")
        con.execute("UPDATE users SET role=? WHERE id=?", (role, uid))
        # Same as set_password / set_enabled: a role change must invalidate
        # existing sessions, otherwise the old role snapshot in sessions
        # keeps admin rights alive for the whole 7-day TTL.
        con.execute("DELETE FROM sessions WHERE username="
                    "(SELECT username FROM users WHERE id=?)", (uid,))


def delete(uid: int, requester: str) -> None:
    with _LOCK, _conn() as con:
        row = con.execute("SELECT username,role FROM users WHERE id=?",
                          (uid,)).fetchone()
        if row and row["username"] == requester:
            raise ValueError("不能删除当前登录账号")
        n = con.execute(
            "SELECT count(*) FROM users WHERE role='admin' AND enabled=1"
            " AND id<>?", (uid,)).fetchone()[0]
        if row and row["role"] == "admin" and n == 0:
            raise ValueError("必须保留至少一名启用的管理员")
        con.execute("DELETE FROM users WHERE id=?", (uid,))
        con.execute("DELETE FROM sessions WHERE username=?",
                    (row["username"],))


def touch_last_login(username: str) -> None:
    with _LOCK, _conn() as con:
        con.execute("UPDATE users SET last_login_at=? WHERE username=?",
                    (_now(), username))


def ensure_admin_count() -> None:
    """Guarantee at least one enabled admin exists (seed path safety)."""
    with _LOCK, _conn() as con:
        row = con.execute(
            "SELECT id FROM users WHERE role='admin' AND enabled=1"
            " ORDER BY id LIMIT 1").fetchone()
        if not row:
            first = con.execute(
                "SELECT id FROM users ORDER BY id LIMIT 1").fetchone()
            if first:
                con.execute("UPDATE users SET role='admin',enabled=1"
                            " WHERE id=?", (first["id"],))


def seed_from_env() -> None:
    """Create the admin account from LLAMA_KB_AUTH=user:password once."""
    expected = config.WEB_AUTH
    if not expected or ":" not in expected:
        return
    username, password = expected.split(":", 1)
    if count() == 0:
        try:
            create(username, password, role="admin")
            print("[users] 已从 LLAMA_KB_AUTH 创建管理员账号 %s" % username,
                  flush=True)
        except ValueError:
            pass
    ensure_admin_count()


# ---------------- sessions ----------------

def create_session(username: str, role: str) -> str:
    token = secrets.token_urlsafe(32)
    exp = (datetime.now() + timedelta(days=SESSION_TTL_DAYS)).isoformat(
        timespec="seconds")
    with _LOCK, _conn() as con:
        con.execute("DELETE FROM sessions WHERE expires_at < ?", (_now(),))
        con.execute("INSERT INTO sessions(token,username,role,created_at,"
                    "expires_at) VALUES(?,?,?,?,?)",
                    (token, username, role, _now(), exp))
    return token


def get_session(token: str):
    if not token or len(token) > 128:
        return None
    with _LOCK, _conn() as con:
        row = con.execute("SELECT * FROM sessions WHERE token=?",
                          (token,)).fetchone()
        if not row or row["expires_at"] < _now():
            return None
        u = con.execute("SELECT enabled FROM users WHERE username=?",
                        (row["username"],)).fetchone()
        if not u or not u["enabled"]:
            con.execute("DELETE FROM sessions WHERE token=?", (token,))
            return None
        return dict(row)


def drop_session(token: str) -> None:
    with _LOCK, _conn() as con:
        con.execute("DELETE FROM sessions WHERE token=?", (token,))


# ---------------- login lockout ----------------

def _lockout_hit(username: str) -> bool:
    rec = _FAILS.get(username)
    if not rec:
        return False
    fails, locked_until = rec
    if locked_until and time.time() < locked_until:
        return True
    if locked_until:
        _FAILS.pop(username, None)
    return False


def verify_with_lockout(username: str, password: str):
    """Verify a password with the same failure lockout as login().

    Used by HTTP Basic auth too: without this, Basic bypasses the lockout
    entirely and allows unlimited online brute force.
    """
    username = (username or "").strip()
    if _lockout_hit(username):
        raise PermissionError("失败次数过多，请 30 秒后再试")
    u = verify(username, password)
    if not u:
        rec = _FAILS.setdefault(username, [0, None])
        rec[0] += 1
        if rec[0] >= LOCKOUT_LIMIT:
            rec[1] = time.time() + LOCKOUT_SECONDS
            rec[0] = 0
        return None
    _FAILS.pop(username, None)
    return u


def login(username: str, password: str):
    """Verify with lockout; on success return (user_row, token)."""
    u = verify_with_lockout(username, password)
    if not u:
        return None
    touch_last_login(u["username"])
    return u, create_session(u["username"], u["role"])
