"""Local SQLite storage for every analysed image (no server needed).

The database file lives in  data/hearthlight.db  – in PyCharm you can open it from the
Database tool window (+ > Data Source > SQLite) to look at the rows yourself.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "hearthlight.db"

SORTS = {
    "newest": "created_at DESC, id DESC",
    "oldest": "created_at ASC, id ASC",
    "damage": "mean_damage DESC, id DESC",
    "uncertainty": "mean_uncertainty DESC, id DESC",
}

LIST_COLUMNS = (
    "id, title, original_name, stored_name, created_at, width, height, severity_label, "
    "mean_damage, mean_uncertainty, people, objects, labels, backend"
)


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                title            TEXT NOT NULL,
                original_name    TEXT NOT NULL,
                stored_name      TEXT NOT NULL,
                created_at       TEXT NOT NULL,
                width            INTEGER,
                height           INTEGER,
                severity_label   TEXT,
                mean_damage      REAL,
                mean_uncertainty REAL,
                people           INTEGER,
                objects          INTEGER,
                labels           TEXT,
                backend          TEXT,
                result_json      TEXT NOT NULL
            )
            """
        )


def insert_analysis(*, title, original_name, stored_name, width, height, result) -> int:
    s = result["summary"]
    labels = ",".join(sorted({d["label"] for d in result["detections"]}))
    with _connect() as con:
        cur = con.execute(
            """
            INSERT INTO analyses (title, original_name, stored_name, created_at, width, height,
                                  severity_label, mean_damage, mean_uncertainty, people, objects,
                                  labels, backend, result_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                title,
                original_name,
                stored_name,
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                width,
                height,
                s["overall_label"],
                s["mean_damage"],
                s["mean_uncertainty"],
                s["people"],
                s["objects"],
                labels,
                result["meta"]["backend"],
                json.dumps(result),
            ),
        )
        return int(cur.lastrowid)


def get_analysis(analysis_id: int):
    with _connect() as con:
        return con.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()


def _like(token: str) -> str:
    escaped = token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def search_analyses(query: str = "", sort: str = "newest", limit: int = 60):
    """Every word in the query must match the title, file name, detected labels,
    severity label, date or #id of a stored analysis."""
    order = SORTS.get(sort, SORTS["newest"])
    sql = f"SELECT {LIST_COLUMNS} FROM analyses"
    params: list = []
    tokens = [t for t in query.lower().split() if t]
    if tokens:
        clauses = []
        for token in tokens:
            clauses.append(
                "(lower(title) LIKE ? ESCAPE '\\' OR lower(original_name) LIKE ? ESCAPE '\\' "
                "OR lower(labels) LIKE ? ESCAPE '\\' OR lower(severity_label) LIKE ? ESCAPE '\\' "
                "OR created_at LIKE ? ESCAPE '\\' OR CAST(id AS TEXT) = ?)"
            )
            params += [_like(token)] * 5 + [token.lstrip("#")]
        sql += " WHERE " + " AND ".join(clauses)
    sql += f" ORDER BY {order} LIMIT ?"
    params.append(limit)
    with _connect() as con:
        return con.execute(sql, params).fetchall()


def count_analyses() -> int:
    with _connect() as con:
        return int(con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0])


def delete_analysis(analysis_id: int):
    """Remove the row and return the stored image name (so the caller can delete the file)."""
    with _connect() as con:
        row = con.execute("SELECT stored_name FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            return None
        con.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        return row["stored_name"]
