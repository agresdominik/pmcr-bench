"""SQLite state store. Every stage reads rows in one status and moves them forward,
so any stage can be re-run or resumed after an interruption."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    pmcid        TEXT PRIMARY KEY,
    pmid         TEXT,
    doi          TEXT,
    title        TEXT,
    journal      TEXT,
    license      TEXT,
    epmc         TEXT,      -- raw Europe PMC search record (JSON)
    status       TEXT NOT NULL,   -- found | fetched | parsed | linked | skipped | error
    reason       TEXT,
    version      INTEGER,
    s3           TEXT,      -- PMC metadata JSON
    xml_path     TEXT,
    first_public TEXT,
    dates        TEXT,      -- JSON: every date seen and where it came from
    preprint     TEXT,      -- JSON
    link         TEXT,      -- JSON: verified LLM linking result
    updated_at   TEXT
);
CREATE TABLE IF NOT EXISTS figures (
    key          TEXT PRIMARY KEY,   -- PMCID/fig_id
    pmcid        TEXT NOT NULL,
    fig_id       TEXT NOT NULL,
    ord          INTEGER,
    label        TEXT,
    caption      TEXT,
    graphic      TEXT,
    media_url    TEXT,
    rules        TEXT,      -- JSON: rule-based labels and prefilter details
    status       TEXT NOT NULL,   -- parsed | candidate | downloaded | vision_ok | rejected | error
    reason       TEXT,
    image        TEXT,      -- JSON: path, sha256, phash, w, h
    vision       TEXT,      -- JSON: raw vision-filter output (metadata only)
    distractors  TEXT,      -- JSON: LLM distractor pool (validated)
    updated_at   TEXT
);
CREATE INDEX IF NOT EXISTS fig_pmcid ON figures(pmcid);
CREATE INDEX IF NOT EXISTS fig_status ON figures(status);
CREATE INDEX IF NOT EXISTS art_status ON articles(status);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

JSON_COLS = {"epmc", "s3", "dates", "preprint", "link", "rules", "image", "vision", "distractors"}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    # ---- generic helpers -------------------------------------------------
    @staticmethod
    def _enc(col: str, val: Any) -> Any:
        if col in JSON_COLS and val is not None and not isinstance(val, str):
            return json.dumps(val, ensure_ascii=False)
        return val

    @staticmethod
    def decode(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        out = dict(row)
        for col in JSON_COLS & out.keys():
            if out[col] is not None:
                out[col] = json.loads(out[col])
        return out

    def _upsert(self, table: str, key_col: str, row: dict) -> None:
        row = {**row, "updated_at": now()}
        cols = list(row)
        vals = [self._enc(c, row[c]) for c in cols]
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != key_col)
        self.conn.execute(
            f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
            f"ON CONFLICT({key_col}) DO UPDATE SET {updates}",
            vals,
        )

    def _update(self, table: str, key_col: str, key: str, **fields: Any) -> None:
        fields["updated_at"] = now()
        sets = ", ".join(f"{c}=?" for c in fields)
        self.conn.execute(
            f"UPDATE {table} SET {sets} WHERE {key_col}=?",
            [self._enc(c, v) for c, v in fields.items()] + [key],
        )

    def commit(self) -> None:
        self.conn.commit()

    # ---- articles ----------------------------------------------------------
    def insert_found_article(self, row: dict) -> bool:
        """Insert a search hit unless the article is already known. Returns True if new."""
        cur = self.conn.execute("SELECT 1 FROM articles WHERE pmcid=?", (row["pmcid"],))
        if cur.fetchone():
            return False
        self._upsert("articles", "pmcid", {**row, "status": "found"})
        return True

    def update_article(self, pmcid: str, **fields: Any) -> None:
        self._update("articles", "pmcid", pmcid, **fields)

    def article(self, pmcid: str) -> dict | None:
        return self.decode(self.conn.execute("SELECT * FROM articles WHERE pmcid=?", (pmcid,)).fetchone())

    def articles(self, status: str | None = None, limit: int | None = None) -> list[dict]:
        sql, args = "SELECT * FROM articles", []
        if status:
            sql += " WHERE status=?"
            args.append(status)
        sql += " ORDER BY pmcid"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self.decode(r) for r in self.conn.execute(sql, args)]

    # ---- figures -----------------------------------------------------------
    def upsert_figure(self, row: dict) -> None:
        self._upsert("figures", "key", row)

    def update_figure(self, key: str, **fields: Any) -> None:
        self._update("figures", "key", key, **fields)

    def figures(self, status: str | None = None, pmcid: str | None = None) -> list[dict]:
        sql, args, where = "SELECT * FROM figures", [], []
        if status:
            where.append("status=?")
            args.append(status)
        if pmcid:
            where.append("pmcid=?")
            args.append(pmcid)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY pmcid, ord"
        return [self.decode(r) for r in self.conn.execute(sql, args)]

    def iter_rows(self, sql: str, args: tuple = ()) -> Iterator[sqlite3.Row]:
        yield from self.conn.execute(sql, args)

    # ---- meta --------------------------------------------------------------
    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default
