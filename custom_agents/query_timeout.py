"""Wall-clock timeout for database queries issued through the stock tools.

The stock `QueryDBTool` has no timeout: a pathological query (a correlated subquery, a cross join,
a recursive CTE) blocks the whole run forever and, with several datasets on one worker, stalls
everything behind it. `install(seconds)` replaces the `exec` static methods of the four
`*QueryDBTool` classes in `common_scaffold/tools/db_utils` (nothing in common_scaffold is edited)
with versions that cancel the query after `seconds` and raise the same `ValueError` the originals
raise on a failed query, so the agent just sees a tool error and carries on.

Everything that goes through those classes is covered: the agent's `query_db`, the validator's
`query_db`, and the `grounded` helpers (`run_sql`, `verify_join`, the data profile).

Engines: sqlite `Connection.interrupt()`, duckdb `Connection.interrupt()` (both from a timer
thread), postgres `statement_timeout`, mongo `maxTimeMS`.
"""
from __future__ import annotations

import sqlite3
import threading

import duckdb
import pandas as pd
import sqlalchemy
from pymongo import MongoClient

from common_scaffold.tools.db_utils import db_config, duckdb_utils, mongo_utils, postgres_utils, sqlite_utils

_INSTALLED: dict = {}
HINT = ("Make the query cheaper: filter early, avoid correlated subqueries and cross joins, "
        "aggregate in SQL, or fetch smaller pieces and combine them in execute_python.")


def _timeout_error(engine: str, seconds: float) -> ValueError:
    return ValueError(f"{engine} query execution error (Timeout): the query ran longer than "
                      f"{seconds:g} s and was cancelled. {HINT}")


def _sqlite_exec(seconds):
    def exec(db_path, sql):
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        fired = threading.Event()
        timer = threading.Timer(seconds, lambda: (fired.set(), conn.interrupt()))
        timer.start()
        try:
            try:
                df = pd.read_sql_query(sql, conn)
            except Exception as e:
                if fired.is_set():
                    raise _timeout_error("SQLite", seconds) from None
                raise ValueError(f"SQLite query execution error ({type(e).__name__}): {str(e)}")
        finally:
            timer.cancel()
            conn.close()
        return db_config.serialize(df)
    return staticmethod(exec)


def _duckdb_exec(seconds):
    def exec(db_path, sql):
        conn = duckdb.connect(database=str(db_path), read_only=True)
        fired = threading.Event()
        timer = threading.Timer(seconds, lambda: (fired.set(), conn.interrupt()))
        timer.start()
        try:
            try:
                df = conn.execute(sql).fetchdf()
            except Exception as e:
                if fired.is_set():
                    raise _timeout_error("DuckDB", seconds) from None
                raise ValueError(f"DuckDB query execution error ({type(e).__name__}): {str(e)}")
        finally:
            timer.cancel()
            conn.close()
        return db_config.serialize(df)
    return staticmethod(exec)


def _postgres_exec(seconds):
    def exec(db_name, sql):
        uri = (f"postgresql+psycopg2://{db_config.PG_USER}:{db_config.PG_PASSWORD}"
               f"@{db_config.PG_HOST}:{db_config.PG_PORT}/{db_name}"
               f"?options=-c default_transaction_read_only=on -c statement_timeout={int(seconds * 1000)}")
        engine = sqlalchemy.create_engine(uri)
        try:
            with engine.connect() as conn:
                try:
                    df = pd.read_sql(sqlalchemy.text(sql), conn)
                except Exception as e:
                    if "statement timeout" in str(e):
                        raise _timeout_error("Postgres", seconds) from None
                    raise ValueError(f"Postgres query exectution error ({type(e).__name__}): {str(e)}")
        finally:
            engine.dispose()
        return db_config.serialize(df)
    return staticmethod(exec)


def _mongo_exec(seconds):
    def exec(db_name, collection, filter, projection, limit):
        with MongoClient(db_config.MONGO_URI) as client:
            db = client[db_name]
            if collection not in db.list_collection_names():
                raise ValueError(f"Collection does not exist: {collection}")
            try:
                cursor = db[collection].find(filter, projection, max_time_ms=int(seconds * 1000))
                if limit is not None:
                    cursor = cursor.limit(limit)
                result = list(cursor)
            except Exception as e:
                if type(e).__name__ == "ExecutionTimeout":
                    raise _timeout_error("MongoDB", seconds) from None
                raise ValueError(f"MongoDB query execution error ({type(e).__name__}): {str(e)}")
        return db_config.serialize(pd.DataFrame(result) if result else pd.DataFrame())
    return staticmethod(exec)


def install(seconds: float) -> None:
    """Idempotent; a later call with another value replaces the limit. seconds <= 0 restores the stock tools."""
    targets = {
        sqlite_utils.SqliteQueryDBTool: _sqlite_exec,
        duckdb_utils.DuckdbQueryDBTool: _duckdb_exec,
        postgres_utils.PostgresQueryDBTool: _postgres_exec,
        mongo_utils.MongoQueryDBTool: _mongo_exec,
    }
    for cls, make in targets.items():
        if cls not in _INSTALLED:
            _INSTALLED[cls] = cls.__dict__["exec"]  # the original staticmethod object
        setattr(cls, "exec", make(seconds) if seconds and seconds > 0 else _INSTALLED[cls])
