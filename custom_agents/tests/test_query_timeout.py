"""python -m custom_agents.tests.test_query_timeout
sqlite/duckdb need nothing; postgres is skipped when the dab-postgres container is not reachable."""
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import duckdb  # noqa: E402

from common_scaffold.tools.db_utils import duckdb_utils, postgres_utils, sqlite_utils  # noqa: E402
from custom_agents import query_timeout  # noqa: E402

INFINITE = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT count(*) FROM r"


def expect_timeout(fn, label, limit=2.0):
    t0 = time.time()
    try:
        fn()
    except ValueError as e:
        dt = time.time() - t0
        assert "Timeout" in str(e), f"{label}: unexpected error {e}"
        assert dt < limit + 3, f"{label}: took {dt:.1f}s"
        print(f"ok  {label}: cancelled after {dt:.1f}s")
        return
    raise AssertionError(f"{label}: no timeout")


def main():
    tmp = Path(tempfile.mkdtemp())
    sq = tmp / "t.db"
    with sqlite3.connect(sq) as c:
        c.execute("create table t(a)")
        c.execute("insert into t values (1)")
    dd = tmp / "t.duckdb"
    duckdb.connect(str(dd)).close()

    stock = sqlite_utils.SqliteQueryDBTool.__dict__["exec"]
    query_timeout.install(2)
    expect_timeout(lambda: sqlite_utils.SqliteQueryDBTool.exec(str(sq), INFINITE), "sqlite")
    expect_timeout(lambda: duckdb_utils.DuckdbQueryDBTool.exec(
        str(dd), "SELECT count(*) FROM range(1000000000000) a, range(1000000000000) b"), "duckdb")
    assert sqlite_utils.SqliteQueryDBTool.exec(str(sq), "select a from t") is not None
    assert duckdb_utils.DuckdbQueryDBTool.exec(str(dd), "select 1 as x") is not None
    try:
        sqlite_utils.SqliteQueryDBTool.exec(str(sq), "select nope from t")
        raise AssertionError("expected an error")
    except ValueError as e:
        assert "SQLite query execution error (" in str(e) and "Timeout" not in str(e)
        print("ok  sqlite ordinary error keeps its message")
    try:
        expect_timeout(lambda: postgres_utils.PostgresQueryDBTool.exec("postgres", "select pg_sleep(30)"), "postgres")
    except AssertionError:
        raise
    except Exception as e:  # container not running
        print("skip postgres:", type(e).__name__, str(e)[:80])
    query_timeout.install(0)
    assert sqlite_utils.SqliteQueryDBTool.__dict__["exec"] is stock
    print("ok  install(0) restores the stock tools")


if __name__ == "__main__":
    main()
