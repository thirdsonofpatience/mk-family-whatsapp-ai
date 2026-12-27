"""Подключение к SQLite (WAL + FTS5) и инициализация схемы."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config import get_settings


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Создаёт соединение SQLite с безопасными настройками для многопоточного FastAPI."""
    path = db_path or get_settings().db_abs_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextmanager
def transaction(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Контекстный менеджер транзакции с авто-commit / rollback и закрытием."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Применяет db/schema.sql (идемпотентно, не трогает существующие данные)."""
    settings = get_settings()
    schema_sql = settings.schema_abs_path.read_text(encoding="utf-8")
    target = db_path or settings.db_abs_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(target)
    try:
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()


def is_menu_loaded(db_path: Path | None = None) -> bool:
    """Проверяет, загружено ли меню в таблицу menu_items."""
    target = db_path or get_settings().db_abs_path
    if not target.exists():
        return False
    conn = get_connection(target)
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='menu_items';"
        )
        if not cur.fetchone():
            return False
        count = conn.execute("SELECT COUNT(*) FROM menu_items;").fetchone()[0]
        return count > 0
    finally:
        conn.close()
