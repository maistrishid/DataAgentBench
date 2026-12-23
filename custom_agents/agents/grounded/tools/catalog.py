# Portions adapted from LabRat (https://github.com/esagduyu/labrat, AGPL-3.0,
# Copyright (c) Ege Sagduyu), commit 4223caf. See NOTICE.

"""Catalog access and a uniform SQL runner over the sqlite/duckdb/postgres clients."""
import sqlite3

import duckdb

import common_scaffold.tools.db_utils.duckdb_utils as duckdb_utils
import common_scaffold.tools.db_utils.postgres_utils as postgres_utils
import common_scaffold.tools.db_utils.sqlite_utils as sqlite_utils

SQL_TYPES = ("sqlite", "duckdb", "postgres")
DIALECT = {"sqlite": "sqlite", "duckdb": "duckdb", "postgres": "postgres"}
_TOOLS = {
    "sqlite": sqlite_utils.SqliteQueryDBTool,
    "duckdb": duckdb_utils.DuckdbQueryDBTool,
    "postgres": postgres_utils.PostgresQueryDBTool,
}


def run_sql(db_client: dict, sql: str) -> list[dict]:
    """Execute read-only SQL through the same code path as the query_db tool."""
    tool = _TOOLS[db_client["db_type"]]
    return tool.exec(**tool.check_args(db_client, sql))


def fetch_catalog(db_client: dict) -> dict[str, list[tuple[str, str]]]:
    """{table: [(column, data_type), ...]} for a SQL database ({} if unsupported)."""
    kind = db_client["db_type"]
    if kind == "sqlite":
        with sqlite3.connect(f"file:{db_client['db_path']}?mode=ro", uri=True) as conn:
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%'")]
            return {t: [(r[1], r[2] or "") for r in conn.execute(f'PRAGMA table_info("{t}")')] for t in tables}
    if kind == "duckdb":
        with duckdb.connect(str(db_client["db_path"]), read_only=True) as conn:
            rows = conn.execute(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema NOT IN ('information_schema','pg_catalog') ORDER BY table_name, ordinal_position"
            ).fetchall()
    elif kind == "postgres":
        recs = run_sql(db_client,
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position")
        rows = [(r["table_name"], r["column_name"], r["data_type"]) for r in recs]
    else:
        return {}
    cat: dict[str, list[tuple[str, str]]] = {}
    for t, c, d in rows:
        cat.setdefault(t, []).append((c, d))
    return cat
