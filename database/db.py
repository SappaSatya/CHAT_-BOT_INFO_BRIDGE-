"""
SQLite database helper — no install needed, built into Python.
Stores all chat conversations and messages locally.

Tables:
    conversations  — one row per chat session
    messages       — one row per message (user or assistant)
"""

import sqlite3
import shutil
from pathlib import Path
from datetime import datetime

# DB file lives inside the database/ folder.
# We avoid the original filename because it became unreadable on this machine.
DB_PATH = Path(__file__).parent / "chat_history_v2.db"
JOURNAL_PATH = DB_PATH.with_name(f"{DB_PATH.name}-journal")


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row  # lets us access columns by name
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    # This workspace rejects SQLite's default on-disk journaling on Windows,
    # so keep the journal and temp store in memory instead.
    conn.execute("PRAGMA journal_mode = MEMORY")
    conn.execute("PRAGMA temp_store = MEMORY")
    return conn


def _create_tables(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT    UNIQUE NOT NULL,
            title       TEXT    DEFAULT 'New Conversation',
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS messages (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id   INTEGER NOT NULL
                                REFERENCES conversations(id) ON DELETE CASCADE,
            role              TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content           TEXT NOT NULL,
            created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)


def _backup_broken_db():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if DB_PATH.exists():
        shutil.move(str(DB_PATH), str(DB_PATH.with_name(f"{DB_PATH.stem}.corrupt.{timestamp}.db")))
    if JOURNAL_PATH.exists():
        shutil.move(
            str(JOURNAL_PATH),
            str(JOURNAL_PATH.with_name(f"{DB_PATH.stem}.corrupt.{timestamp}.db-journal")),
        )


def _is_disk_io_error(exc: sqlite3.OperationalError) -> bool:
    return "disk i/o error" in str(exc).lower()


def _rebuild_db():
    _backup_broken_db()
    with get_connection() as conn:
        _create_tables(conn)


def _run_db_operation(operation):
    try:
        return operation()
    except sqlite3.OperationalError as exc:
        if not _is_disk_io_error(exc):
            raise
        _rebuild_db()
        return operation()


def init_db():
    """Create tables if they don't exist. Safe to call every startup."""
    def _init():
        with get_connection() as conn:
            _create_tables(conn)

    _run_db_operation(_init)


def create_conversation(session_id: str, title: str = "New Conversation") -> int:
    """Create a conversation row (or return existing one's id)."""
    def _create():
        with get_connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO conversations (session_id, title) VALUES (?, ?)",
                (session_id, title),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id FROM conversations WHERE session_id = ?", (session_id,)
            ).fetchone()
        return row["id"]

    return _run_db_operation(_create)


def save_message(conversation_id: int, role: str, content: str):
    """Append a message to a conversation."""
    def _save():
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
                (conversation_id, role, content),
            )
            conn.commit()

    _run_db_operation(_save)


def get_messages(conversation_id: int) -> list[dict]:
    """Return all messages in a conversation, oldest first."""
    def _get():
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    return _run_db_operation(_get)


def get_all_conversations() -> list[dict]:
    """Return all conversations, newest first."""
    def _get():
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT id, session_id, title, created_at "
                "FROM conversations ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    return _run_db_operation(_get)


def update_conversation_title(session_id: str, title: str):
    """Update the title of a conversation (use first user message as title)."""
    def _update():
        with get_connection() as conn:
            conn.execute(
                "UPDATE conversations SET title = ? WHERE session_id = ?",
                (title[:80], session_id),
            )
            conn.commit()

    _run_db_operation(_update)


def delete_conversation(session_id: str):
    """Delete a conversation and all its messages (CASCADE)."""
    def _delete():
        with get_connection() as conn:
            conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
            conn.commit()

    _run_db_operation(_delete)
