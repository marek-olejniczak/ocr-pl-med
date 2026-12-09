"""One SQLite connection shared by the web threads and the job worker.

SQLite allows a single writer at a time, and the app has very little traffic,
so a single connection guarded by a lock is the simplest correct choice:
every read or write happens inside `transaction()`.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA = Path(__file__).with_name("schema.sql")


class Database:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.executescript(SCHEMA.read_text(encoding="utf-8"))
        self._add_new_columns()
        self._depth = 0

    def _add_new_columns(self) -> None:
        """Columns added after the first version. CREATE TABLE IF NOT EXISTS does not
        change a table that already exists, so an older database gets them here."""
        columns = []
        for row in self._connection.execute("PRAGMA table_info(lines)"):
            columns.append(row["name"])
        if "ocr_text" not in columns:
            self._connection.execute("ALTER TABLE lines ADD COLUMN ocr_text TEXT NULL")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Lock the connection and run the block as one transaction.

        Nested calls join the outer transaction; only the outermost one
        commits, or rolls back when an exception escapes.
        """
        with self._lock:
            outermost = self._depth == 0
            if outermost:
                self._connection.execute("BEGIN")
            self._depth += 1
            try:
                yield self._connection
            except BaseException:
                self._depth -= 1
                if outermost:
                    self._connection.execute("ROLLBACK")
                raise
            self._depth -= 1
            if outermost:
                self._connection.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._connection.close()
