"""SQLite-backed authentication service using Python stdlib scrypt hashing & hashed session tokens."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

SESSION_COOKIE_NAME = "ss_session"
SESSION_TTL_DAYS = 7
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password using scrypt with a random 16-byte salt."""
    raw_salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=raw_salt,
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )
    salt_b64 = base64.b64encode(raw_salt).decode("ascii")
    hash_b64 = base64.b64encode(digest).decode("ascii")
    return f"scrypt${salt_b64}${hash_b64}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    try:
        algo, salt_b64, hash_b64 = stored_hash.split("$", 2)
        if algo != "scrypt":
            return False
        raw_salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(hash_b64.encode("ascii"))
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=raw_salt,
            n=2**14,
            r=8,
            p=1,
            dklen=len(expected),
        )
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def extract_session_token(request: Request) -> str | None:
    """Extract bearer token from Authorization header or HttpOnly session cookie."""
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    return cookie_token or None


class AuthService:
    """Handles user registration, credential verification, and persistent session tokens."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions (user_id)")
            conn.commit()

    @staticmethod
    def _public_user(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "full_name": row["full_name"],
            "email": row["email"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def register(self, full_name: str, email: str, password: str) -> tuple[dict[str, Any], str]:
        name_clean = " ".join((full_name or "").split()).strip()
        email_clean = (email or "").strip().lower()
        if len(name_clean) < 2:
            raise HTTPException(status_code=400, detail="Full name must be at least 2 characters.")
        if not EMAIL_RE.match(email_clean):
            raise HTTPException(status_code=400, detail="Please enter a valid email address.")
        if len(password or "") < 6:
            raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

        user_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        pw_hash = _hash_password(password)

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (id, full_name, email, password_hash, role, created_at)
                    VALUES (?, ?, ?, ?, 'user', ?)
                    """,
                    (user_id, name_clean, email_clean, pw_hash, now),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="An account with this email already exists.") from exc

        token = self._create_session(user_id)
        user = {
            "id": user_id,
            "full_name": name_clean,
            "email": email_clean,
            "role": "user",
            "created_at": now,
        }
        return user, token

    def login(self, email: str, password: str) -> tuple[dict[str, Any], str]:
        email_clean = (email or "").strip().lower()
        if not email_clean or not password:
            raise HTTPException(status_code=400, detail="Email and password are required.")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, password_hash, role, created_at FROM users WHERE email = ?",
                (email_clean,),
            ).fetchone()

        if row is None or not _verify_password(password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        token = self._create_session(row["id"])
        return self._public_user(row), token

    def _create_session(self, user_id: str) -> str:
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=SESSION_TTL_DAYS)
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(),))
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token_hash, user_id, now.isoformat(), expires.isoformat()),
            )
            conn.commit()
        return raw_token

    def get_user_by_token(self, raw_token: str | None) -> dict[str, Any] | None:
        if not raw_token:
            return None
        token_hash = _hash_token(raw_token)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.full_name, u.email, u.role, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if row["expires_at"] < now_iso:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                conn.commit()
                return None
        return self._public_user(row)

    def revoke_token(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        token_hash = _hash_token(raw_token)
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
            conn.commit()

    def get_current_user_optional(self, request: Request) -> dict[str, Any] | None:
        return self.get_user_by_token(extract_session_token(request))

    def require_user(self, request: Request) -> dict[str, Any]:
        user = self.get_current_user_optional(request)
        if user is None:
            raise HTTPException(
                status_code=401,
                detail="Authentication required. Please log in to continue.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return user
