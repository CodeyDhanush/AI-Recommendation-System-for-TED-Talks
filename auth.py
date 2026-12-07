"""Authentication and user management module for TEDTalks Recommender platform.

Uses SQLite for persistent storage with salted SHA-256 (PBKDF2) password hashing.
No external binary dependencies required, fully compatible with Streamlit Cloud.
"""
from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import html
import io
from pathlib import Path
import re
import secrets
import sqlite3
from typing import Any
from urllib.parse import urlencode

import requests

DB_PATH = Path(__file__).resolve().parent / "data" / "users.db"
SESSION_TTL_DAYS = 7
OAUTH_STATE_TTL_MINUTES = 10
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
_INITIALIZED_DB_PATH: Path | None = None


def _utc_now() -> datetime:
    """Return a naive UTC datetime for timestamp calculations."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _utc_str(dt: datetime | None = None) -> str:
    """Format a UTC timestamp as 'YYYY-MM-DD HH:MM:SS.ffffff' for SQLite storage."""
    target = dt if dt is not None else _utc_now()
    return target.strftime("%Y-%m-%d %H:%M:%S.%f")


def get_db_connection() -> sqlite3.Connection:
    """Get a connection with row factory and foreign keys enabled."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _seed_user_if_missing(conn: sqlite3.Connection, username: str, email: str, password: str) -> None:
    """Seed a default account inside an existing connection if it does not exist."""
    cur = conn.execute("SELECT id FROM users WHERE username = ?", (username,))
    if cur.fetchone() is not None:
        return
    pw_hash, salt = _hash_password(password)
    now_str = _utc_str()
    conn.execute(
        """
        INSERT OR IGNORE INTO users (username, email, password_hash, salt, created_at, last_login)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (username, email.lower(), pw_hash, salt, now_str, now_str),
    )


def _ensure_db_initialized() -> None:
    """Initialize the active database path once per process."""
    global _INITIALIZED_DB_PATH
    resolved = DB_PATH.resolve()
    if _INITIALIZED_DB_PATH != resolved:
        init_db()


def init_db() -> None:
    """Initialize database tables and OAuth schema migrations if they do not exist."""
    global _INITIALIZED_DB_PATH
    conn = get_db_connection()
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    email TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    auth_provider TEXT NOT NULL DEFAULT 'local',
                    oauth_sub TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP
                );
                """
            )
            existing_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(users);").fetchall()
            }
            if "auth_provider" not in existing_cols:
                conn.execute("ALTER TABLE users ADD COLUMN auth_provider TEXT NOT NULL DEFAULT 'local';")
            if "oauth_sub" not in existing_cols:
                conn.execute("ALTER TABLE users ADD COLUMN oauth_sub TEXT;")
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_users_oauth
                ON users(auth_provider, oauth_sub)
                WHERE oauth_sub IS NOT NULL;
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_saved_talks (
                    user_id INTEGER NOT NULL,
                    talk_index INTEGER NOT NULL,
                    saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, talk_index),
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_history (
                    user_id INTEGER NOT NULL,
                    talk_index INTEGER NOT NULL,
                    viewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, talk_index),
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_saved_user ON user_saved_talks(user_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hist_user ON user_history(user_id);")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user ON user_sessions(user_id);")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS oauth_states (
                    state TEXT PRIMARY KEY,
                    code_verifier TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL
                );
                """
            )

        _INITIALIZED_DB_PATH = DB_PATH.resolve()
    finally:
        conn.close()


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Hash password using PBKDF2-HMAC-SHA256 with 100,000 iterations."""
    if salt is None:
        salt = secrets.token_hex(16)
    pw_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    ).hex()
    return pw_hash, salt


def register_user(username: str, email: str, password: str) -> tuple[bool, str, dict[str, Any] | None]:
    """Register a new user account with validation."""
    username = (username or "").strip()
    email = (email or "").strip().lower()

    if not username:
        return False, "Username cannot be empty.", None
    if len(username) < 3 or len(username) > 30:
        return False, "Username must be between 3 and 30 characters.", None
    if not re.match(r"^[a-zA-Z0-9_.-]+$", username):
        return False, "Username can only contain letters, numbers, underscores, and dashes.", None

    if not email:
        return False, "Email cannot be empty.", None
    if not re.match(r"^[^@]+@[^@]+\.[^@]+$", email):
        return False, "Please enter a valid email address.", None

    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters long.", None

    pw_hash, salt = _hash_password(password)
    _ensure_db_initialized()

    conn = get_db_connection()
    try:
        now_dt = _utc_now()
        now_str = _utc_str(now_dt)
        with conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO users (username, email, password_hash, salt, created_at, last_login)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (username, email, pw_hash, salt, now_str, now_str),
            )
            user_id = cur.lastrowid
            user_dict = {
                "id": user_id,
                "username": username,
                "email": email,
                "created_at": now_dt.isoformat(),
            }
            return True, "Account created successfully! Welcome to TEDTalks AI.", user_dict
    except sqlite3.IntegrityError as e:
        err_msg = str(e).lower()
        if "username" in err_msg:
            return False, "Username is already taken. Please choose another.", None
        elif "email" in err_msg:
            return False, "An account with this email already exists.", None
        return False, "Account already exists with these details.", None
    finally:
        conn.close()


def authenticate_user(username_or_email: str, password: str) -> tuple[bool, str, dict[str, Any] | None]:
    """Authenticate user with username or email and password."""
    identifier = (username_or_email or "").strip()
    if not identifier:
        return False, "Please enter your email or username.", None

    if not password:
        return False, "Please enter your password.", None

    _ensure_db_initialized()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, username, email, password_hash, salt, auth_provider, created_at
            FROM users
            WHERE username = ? OR email = ?
            """,
            (identifier, identifier.lower()),
        )
        row = cur.fetchone()
        if not row:
            return False, "Invalid email/username or password.", None

        stored_hash = row["password_hash"]
        salt = row["salt"]
        if not salt or stored_hash == "!oauth":
            return False, "This account uses Google Sign-In. Please click Continue with Google.", None

        calc_hash, _ = _hash_password(password, salt)

        if not secrets.compare_digest(stored_hash, calc_hash):
            return False, "Invalid email/username or password.", None

        # Update last_login
        now_str = _utc_str()
        with conn:
            conn.execute("UPDATE users SET last_login = ? WHERE id = ?", (now_str, row["id"]))

        user_dict = {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "auth_provider": row["auth_provider"] or "local",
            "created_at": str(row["created_at"]),
        }
        return True, f"Welcome back, {row['username']}!", user_dict
    finally:
        conn.close()


def get_user_saved_talks(user_id: int) -> list[int]:
    """Get list of saved talk indices for a user."""
    if user_id <= 0:
        return []
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT talk_index FROM user_saved_talks WHERE user_id = ? ORDER BY saved_at DESC",
            (user_id,),
        )
        return [r["talk_index"] for r in cur.fetchall()]
    finally:
        conn.close()


def add_user_saved_talk(user_id: int, talk_index: int) -> None:
    """Add a talk to user's saved list."""
    if user_id <= 0:
        return
    conn = get_db_connection()
    try:
        with conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO user_saved_talks (user_id, talk_index, saved_at)
                VALUES (?, ?, ?)
                """,
                (user_id, talk_index, _utc_str()),
            )
    finally:
        conn.close()


def remove_user_saved_talk(user_id: int, talk_index: int) -> None:
    """Remove a talk from user's saved list."""
    if user_id <= 0:
        return
    conn = get_db_connection()
    try:
        with conn:
            conn.execute(
                "DELETE FROM user_saved_talks WHERE user_id = ? AND talk_index = ?",
                (user_id, talk_index),
            )
    finally:
        conn.close()


def clear_user_saved_talks(user_id: int) -> None:
    """Clear all saved talks for a user."""
    if user_id <= 0:
        return
    conn = get_db_connection()
    try:
        with conn:
            conn.execute("DELETE FROM user_saved_talks WHERE user_id = ?", (user_id,))
    finally:
        conn.close()


def get_user_history(user_id: int, limit: int = 20) -> list[int]:
    """Get user's recently watched talk indices."""
    if user_id <= 0:
        return []
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT talk_index FROM user_history WHERE user_id = ? ORDER BY viewed_at DESC LIMIT ?",
            (user_id, limit),
        )
        return [r["talk_index"] for r in cur.fetchall()]
    finally:
        conn.close()


def record_user_view(user_id: int, talk_index: int) -> None:
    """Record or update a viewed talk in user history."""
    if user_id <= 0:
        return
    conn = get_db_connection()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO user_history (user_id, talk_index, viewed_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, talk_index) DO UPDATE SET viewed_at = excluded.viewed_at
                """,
                (user_id, talk_index, _utc_str()),
            )
    finally:
        conn.close()


def get_user_stats(user_id: int) -> dict[str, Any]:
    """Get statistics for user dashboard."""
    if user_id <= 0:
        return {
            "saved_count": 0,
            "view_count": 0,
            "created_at": "Guest Session",
            "last_login": "Active now",
        }
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) as cnt FROM user_saved_talks WHERE user_id = ?", (user_id,))
        saved_count = cur.fetchone()["cnt"]

        cur.execute("SELECT COUNT(*) as cnt FROM user_history WHERE user_id = ?", (user_id,))
        view_count = cur.fetchone()["cnt"]

        cur.execute("SELECT created_at, last_login FROM users WHERE id = ?", (user_id,))
        user_row = cur.fetchone()

        return {
            "saved_count": saved_count,
            "view_count": view_count,
            "created_at": str(user_row["created_at"]) if user_row else "",
            "last_login": str(user_row["last_login"]) if user_row else "",
        }
    finally:
        conn.close()


def _parse_db_timestamp(raw: Any) -> datetime | None:
    if not raw:
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=None)
    try:
        return datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def create_session_token(user_id: int) -> str:
    """Create and persist a session token for keeping login across page navigation."""
    if user_id <= 0:
        return ""
    _ensure_db_initialized()
    token = secrets.token_urlsafe(24)
    now_dt = _utc_now()
    now_str = _utc_str(now_dt)
    cutoff_str = _utc_str(now_dt - timedelta(days=SESSION_TTL_DAYS))
    conn = get_db_connection()
    try:
        with conn:
            conn.execute("DELETE FROM user_sessions WHERE created_at < ?", (cutoff_str,))
            conn.execute(
                "INSERT INTO user_sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, now_str),
            )
        return token
    finally:
        conn.close()


def get_user_by_session(token: str) -> dict[str, Any] | None:
    """Resolve a persisted session token back to its user dictionary if unexpired."""
    tok = (token or "").strip()
    if not tok:
        return None
    _ensure_db_initialized()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT u.id, u.username, u.email, u.auth_provider, u.created_at, s.created_at AS session_created_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (tok,),
        )
        row = cur.fetchone()
        if not row:
            return None
        created_dt = _parse_db_timestamp(row["session_created_at"])
        if created_dt is not None and _utc_now() - created_dt > timedelta(days=SESSION_TTL_DAYS):
            with conn:
                conn.execute("DELETE FROM user_sessions WHERE token = ?", (tok,))
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "auth_provider": row["auth_provider"] or "local",
            "created_at": str(row["created_at"]),
        }
    finally:
        conn.close()


def delete_session_token(token: str | None) -> None:
    """Revoke a session token on explicit logout."""
    tok = (token or "").strip()
    if not tok:
        return
    _ensure_db_initialized()
    conn = get_db_connection()
    try:
        with conn:
            conn.execute("DELETE FROM user_sessions WHERE token = ?", (tok,))
    finally:
        conn.close()


def create_oauth_state() -> tuple[str, str]:
    """Generate and persist a short-lived CSRF state and PKCE verifier for OAuth2."""
    _ensure_db_initialized()
    state = secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(48)
    now_dt = _utc_now()
    cutoff_str = _utc_str(now_dt - timedelta(minutes=OAUTH_STATE_TTL_MINUTES))
    conn = get_db_connection()
    try:
        with conn:
            conn.execute("DELETE FROM oauth_states WHERE created_at < ?", (cutoff_str,))
            conn.execute(
                "INSERT INTO oauth_states (state, code_verifier, created_at) VALUES (?, ?, ?)",
                (state, code_verifier, _utc_str(now_dt)),
            )
        return state, code_verifier
    finally:
        conn.close()


def consume_oauth_state(state: str) -> str | None:
    """Validate and consume a one-time OAuth2 CSRF state, returning its PKCE code_verifier."""
    st_val = (state or "").strip()
    if not st_val:
        return None
    _ensure_db_initialized()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT code_verifier, created_at FROM oauth_states WHERE state = ?", (st_val,))
        row = cur.fetchone()
        with conn:
            conn.execute("DELETE FROM oauth_states WHERE state = ?", (st_val,))
        if not row:
            return None
        created_dt = _parse_db_timestamp(row["created_at"])
        if created_dt is not None and _utc_now() - created_dt > timedelta(minutes=OAUTH_STATE_TTL_MINUTES):
            return None
        return str(row["code_verifier"])
    finally:
        conn.close()


def build_google_auth_url(client_id: str, redirect_uri: str) -> str:
    """Build a Google OAuth 2.0 Authorization Code URL with PKCE S256."""
    state, code_verifier = create_oauth_state()
    challenge_bytes = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(challenge_bytes).rstrip(b"=").decode("ascii")
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "online",
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


def _unique_oauth_username(conn: sqlite3.Connection, preferred: str, email: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (preferred or "").strip()).strip("_.-")
    if len(base) < 3:
        base = re.sub(r"[^a-zA-Z0-9_.-]+", "_", email.split("@", 1)[0]).strip("_.-")
    if len(base) < 3:
        base = f"user_{secrets.token_hex(3)}"
    base = base[:24]
    candidate = base
    for _ in range(10):
        cur = conn.execute("SELECT 1 FROM users WHERE username = ?", (candidate,))
        if cur.fetchone() is None:
            return candidate
        candidate = f"{base[:20]}_{secrets.token_hex(2)}"
    return f"user_{secrets.token_hex(4)}"


def get_or_create_oauth_user(
    provider: str,
    sub: str,
    email: str,
    display_name: str = "",
) -> tuple[bool, str, dict[str, Any] | None]:
    """Resolve or provision a local SQLite user record for a verified OAuth2 identity."""
    norm_email = (email or "").strip().lower()
    norm_sub = (sub or "").strip()
    norm_provider = (provider or "google").strip().lower()
    if not norm_email or not norm_sub:
        return False, "Google account did not return an email address and subject ID.", None

    _ensure_db_initialized()
    conn = get_db_connection()
    try:
        now_str = _utc_str()
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, username, email, auth_provider, created_at
            FROM users
            WHERE (auth_provider = ? AND oauth_sub = ?) OR email = ?
            LIMIT 1
            """,
            (norm_provider, norm_sub, norm_email),
        )
        row = cur.fetchone()
        if row is not None:
            with conn:
                conn.execute(
                    "UPDATE users SET oauth_sub = COALESCE(oauth_sub, ?), last_login = ? WHERE id = ?",
                    (norm_sub, now_str, row["id"]),
                )
            user_dict = {
                "id": row["id"],
                "username": row["username"],
                "email": row["email"],
                "auth_provider": norm_provider,
                "created_at": str(row["created_at"]),
            }
            return True, f"Welcome back, {row['username']}!", user_dict

        username = _unique_oauth_username(conn, display_name, norm_email)
        with conn:
            cur = conn.execute(
                """
                INSERT INTO users (username, email, password_hash, salt, auth_provider, oauth_sub, created_at, last_login)
                VALUES (?, ?, '!oauth', '', ?, ?, ?, ?)
                """,
                (username, norm_email, norm_provider, norm_sub, now_str, now_str),
            )
            user_id = cur.lastrowid
        user_dict = {
            "id": user_id,
            "username": username,
            "email": norm_email,
            "auth_provider": norm_provider,
            "created_at": now_str,
        }
        return True, f"Signed in with Google as @{username}!", user_dict
    finally:
        conn.close()


def exchange_google_code(
    code: str,
    state: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate OAuth2 callback state, exchange code for tokens, and load Google profile."""
    verifier = consume_oauth_state(state)
    if not verifier:
        return False, "Google sign-in session expired or invalid. Please try again.", None

    try:
        token_resp = requests.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
                "code_verifier": verifier,
            },
            timeout=10,
        )
        token_data = token_resp.json()
        if not token_resp.ok or "access_token" not in token_data:
            err_desc = token_data.get("error_description") or token_data.get("error") or "Token exchange failed."
            return False, f"Google sign-in failed: {err_desc}", None

        info_resp = requests.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {token_data['access_token']}"},
            timeout=10,
        )
        info = info_resp.json()
        if not info_resp.ok or not info.get("email"):
            return False, "Could not retrieve Google account profile.", None
        if info.get("email_verified") is False:
            return False, "Your Google email address must be verified to sign in.", None

        return get_or_create_oauth_user(
            provider="google",
            sub=str(info.get("sub", "")),
            email=str(info.get("email", "")),
            display_name=str(info.get("name") or info.get("given_name") or ""),
        )
    except requests.RequestException as exc:
        return False, f"Network error contacting Google OAuth: {exc}", None


CAPTCHA_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def generate_captcha_challenge(length: int = 5) -> tuple[str, str]:
    """Generate a visual PNG (or SVG fallback) CAPTCHA image data URI and expected code."""
    code = "".join(secrets.choice(CAPTCHA_ALPHABET) for _ in range(max(4, int(length))))
    width, height = 210, 60

    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont

        img = Image.new("RGB", (width, height), (20, 14, 18))
        draw = ImageDraw.Draw(img)

        # Subtle background gradient tint
        for x in range(width):
            r = int(18 + (x / width) * 18)
            g = int(12 + (x / width) * 6)
            b = int(16 + (x / width) * 10)
            draw.line([(x, 0), (x, height)], fill=(r, g, b))

        # Scatter noise dots and crossing distraction lines
        for _ in range(90):
            nx = secrets.randbelow(width)
            ny = secrets.randbelow(height)
            nr = 120 + secrets.randbelow(100)
            draw.point((nx, ny), fill=(nr, 45 + secrets.randbelow(70), 55 + secrets.randbelow(80)))

        for _ in range(5):
            x1 = secrets.randbelow(30)
            y1 = secrets.randbelow(height)
            x2 = width - 1 - secrets.randbelow(30)
            y2 = secrets.randbelow(height)
            line_col = (185 + secrets.randbelow(60), 40 + secrets.randbelow(70), 55 + secrets.randbelow(80))
            draw.line([(x1, y1), (x2, y2)], fill=line_col, width=1 + secrets.randbelow(2))

        try:
            font = ImageFont.load_default(size=28)
        except TypeError:
            font = ImageFont.load_default()

        char_colors = [
            (255, 255, 255),
            (255, 196, 196),
            (248, 113, 113),
            (229, 231, 235),
        ]
        slot_w = (width - 28) // len(code)
        for idx, ch in enumerate(code):
            glyph = Image.new("RGBA", (42, 46), (0, 0, 0, 0))
            gdraw = ImageDraw.Draw(glyph)
            col = char_colors[idx % len(char_colors)]
            gdraw.text((8, 6), ch, font=font, fill=col + (255,))
            angle = secrets.randbelow(37) - 18  # -18..+18 deg tilt
            rotated = glyph.rotate(angle, resample=Image.BICUBIC, expand=False)
            px = 12 + idx * slot_w + (secrets.randbelow(5) - 2)
            py = 6 + (secrets.randbelow(9) - 4)
            img.paste(rotated, (px, py), rotated)

        img = img.filter(ImageFilter.SMOOTH_MORE)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}", code
    except Exception:
        # Pure-Python distorted SVG fallback when Pillow is unavailable
        lines_svg = "".join(
            f'<line x1="{secrets.randbelow(25)}" y1="{secrets.randbelow(height)}" '
            f'x2="{width - secrets.randbelow(25)}" y2="{secrets.randbelow(height)}" '
            f'stroke="#E50914" stroke-opacity="0.45" stroke-width="1.5"/>'
            for _ in range(5)
        )
        chars_svg = "".join(
            f'<text x="{22 + i * 36}" y="{38 + (secrets.randbelow(9) - 4)}" '
            f'fill="#FFFFFF" font-family="monospace" font-size="26" font-weight="bold" '
            f'transform="rotate({secrets.randbelow(31) - 15} {28 + i * 36} 34)">{html.escape(ch)}</text>'
            for i, ch in enumerate(code)
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
            f'<rect width="{width}" height="{height}" rx="8" fill="#161014"/>'
            f"{lines_svg}{chars_svg}</svg>"
        )
        b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
        return f"data:image/svg+xml;base64,{b64}", code


def verify_captcha_answer(user_input: str | None, expected_answer: str | None) -> bool:
    """Case-insensitive constant-time check for human CAPTCHA verification."""
    u = (user_input or "").strip().upper()
    exp = (expected_answer or "").strip().upper()
    if not u or not exp:
        return False
    return secrets.compare_digest(u, exp)
