"""Data map: a compact, LLM-free profile of every database, built once per dataset.

For each table / collection: row count, columns with type, null share and example values. Then
join candidates across ALL tables of ALL databases: columns whose value sets overlap, found on the
exact values and, if that fails, after normalisation (case/whitespace). The planner and
the executor read this instead of discovering the schema by trial and error.
Everything is best-effort: a failing query only removes that piece of the map.
"""
from __future__ import annotations

import json
import re
import time

SAMPLE_ROWS = 500
DISTINCT_LIMIT = 20000
MAX_KEY_COLS = 60
MAX_COLS_SHOWN = 60
KEYISH = re.compile(r"(^id$|_id$|id$|key$|code$|name$|ref$|uuid$|number$)", re.I)

_TABLES_SQL = {
    "sqlite": "SELECT name AS t FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%'",
    "duckdb": "SELECT table_name AS t FROM information_schema.tables WHERE table_schema = 'main'",
    "postgres": "SELECT table_name AS t FROM information_schema.tables WHERE table_schema = 'public'",
}


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _short(v, n=48) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[:n - 1] + "…"


def _norm(v) -> str:
    return str(v).strip().lower()


class _Col:
    __slots__ = ("db", "table", "name", "values")

    def __init__(self, db, table, name, values):
        self.db, self.table, self.name, self.values = db, table, name, values

    @property
    def label(self):
        return f"{self.db}.{self.table}.{self.name}"


def build(qtool, budget_s: float = 150.0) -> str:
    """`qtool` is a loaded QueryDBTool; its exec() gives uniform access to all engines."""
    t0 = time.time()
    out: list[str] = []
    keycols: list[_Col] = []

    def run(db, query):
        r = qtool.exec({"db_name": db, "query": query})
        if not r["success"]:
            raise RuntimeError(r["result"])
        return r["result"]

    def left():
        return budget_s - (time.time() - t0)

    for db, client in qtool.db_clients.items():
        typ = client["db_type"]
        out.append(f"## database `{db}` ({typ})")
        try:
            if typ == "mongo":
                from pymongo import MongoClient
                from common_scaffold.tools.db_utils import db_config
                with MongoClient(db_config.MONGO_URI) as mc:
                    tables = sorted(mc[client["db_name"]].list_collection_names())
                    counts = {t: mc[client["db_name"]][t].estimated_document_count() for t in tables}
            else:
                tables = [r["t"] for r in run(db, _TABLES_SQL[typ])]
                counts = {}
        except Exception as e:  # noqa: BLE001
            out.append(f"(could not list tables: {_short(str(e), 120)})")
            continue

        for t in tables:
            if left() <= 0:
                out.append(f"- {t}: (skipped, profiling budget exhausted)")
                continue
            try:
                if typ == "mongo":
                    rows = run(db, json.dumps({"collection": t, "limit": SAMPLE_ROWS}))
                    n = counts.get(t)
                else:
                    rows = run(db, f"SELECT * FROM {_q(t)} LIMIT {SAMPLE_ROWS}")
                    try:
                        n = run(db, f"SELECT COUNT(*) AS n FROM {_q(t)}")[0]["n"]
                    except Exception:  # noqa: BLE001
                        n = None
            except Exception as e:  # noqa: BLE001
                out.append(f"- {t}: (could not read: {_short(str(e), 120)})")
                continue

            cols: dict[str, list] = {}
            for r in rows:
                for k, v in r.items():
                    cols.setdefault(k, []).append(v)
            out.append(f"- **{t}** — {n if n is not None else '?'} rows")
            for i, (c, vals) in enumerate(cols.items()):
                if i >= MAX_COLS_SHOWN:
                    out.append(f"    … {len(cols) - MAX_COLS_SHOWN} more columns")
                    break
                nn = [v for v in vals if v is not None and v != ""]
                nulls = 100 * (1 - len(nn) / max(len(vals), 1))
                kinds = sorted({type(v).__name__ for v in nn}) or ["?"]
                try:
                    distinct = len({json.dumps(v, sort_keys=True, default=str) for v in nn})
                except Exception:  # noqa: BLE001
                    distinct = -1
                ex = ", ".join(_short(v) for v in nn[:3])
                out.append(f"    {c} [{'/'.join(kinds)}] null={nulls:.0f}% distinct(sample)={distinct} e.g. {ex}")
                scalar = nn and all(isinstance(v, (str, int)) and not isinstance(v, bool) for v in nn[:20])
                if scalar and (KEYISH.search(c) or (distinct > 0.9 * len(nn) and len(nn) >= 20)):
                    keycols.append((db, typ, t, c))

    # ---- join candidates -------------------------------------------------------------------
    cols: list[_Col] = []
    for db, typ, t, c in keycols[:MAX_KEY_COLS]:
        if left() <= 0:
            break
        try:
            if typ == "mongo":
                rows = run(db, json.dumps({"collection": t, "projection": {c: 1, "_id": 0}, "limit": DISTINCT_LIMIT}))
                vals = {r[c] for r in rows if r.get(c) not in (None, "")}
            else:
                rows = run(db, f"SELECT DISTINCT {_q(c)} AS v FROM {_q(t)} WHERE {_q(c)} IS NOT NULL LIMIT {DISTINCT_LIMIT}")
                vals = {r["v"] for r in rows}
        except Exception:  # noqa: BLE001
            continue
        if len(vals) >= 5:
            cols.append(_Col(db, t, c, vals))

    found = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            if (a.db, a.table) == (b.db, b.table):
                continue
            small = min(len(a.values), len(b.values))
            best = None
            for how, f in (("exact", lambda v: v), ("trim+lower", _norm)):
                A = {f(v) for v in a.values} - {""}
                B = {f(v) for v in b.values} - {""}
                if len(A) < 5 or len(B) < 5:
                    continue
                ov = len(A & B) / min(len(A), len(B))
                if ov >= 0.2 and (best is None or ov > best[0] + 0.15):
                    best = (ov, how, len(A & B))
                    if how == "exact" and ov >= 0.9:
                        break
            if best:
                found.append((best[0], a, b, best[1], best[2]))
    found.sort(key=lambda x: -x[0])
    out.append("\n## join candidates (distinct-value overlap, sample ≤ %d distinct values per column)" % DISTINCT_LIMIT)
    if not found:
        out.append("(none detected; keys may be embedded in text or need transformation)")
    for ov, a, b, how, k in found[:30]:
        note = "" if how == "exact" else f"  ← only after {how} normalisation, raw values differ"
        out.append(f"- {a.label} ~ {b.label}: overlap {ov:.0%} ({k} common values){note}")
    text = "\n".join(out)
    return text if len(text) < 24000 else text[:24000] + "\n… (truncated)"
