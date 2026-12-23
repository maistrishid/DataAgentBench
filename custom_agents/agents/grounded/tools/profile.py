# Portions adapted from LabRat (https://github.com/esagduyu/labrat, AGPL-3.0,
# Copyright (c) Ege Sagduyu), commit 4223caf: maze/cartographer.py (build_quick_reference,
# build_dimensions, build_code_name_notes, build_key_tables, candidate joins) and
# maze/semantic_claims.py (code-shape regex). See NOTICE.
"""Deterministic data profile for the SQL databases of a task (no LLM, read-only probes).

Per table: row count, columns, low-cardinality values, numeric/date ranges, odd string formats,
code-vs-name columns, and verified join keys (within and across databases). Bounded by a
per-database time budget and a total character cap.
"""
import re
import time
from collections import defaultdict

from custom_agents.agents.grounded.tools.catalog import SQL_TYPES, fetch_catalog, run_sql
from custom_agents.agents.grounded.tools.joins import analyze_join, fetch_keys

_STRINGY = ("CHAR", "TEXT", "STRING", "VARCHAR")
_NUMDATE = ("int", "float", "double", "decimal", "numeric", "real", "date", "time")
_CODE_SHAPE = re.compile(r"^\[.*\]$|^(?=.*\d)[A-Za-z0-9/\-._]{1,12}$")
_UNUSUAL = (">", "::", "|")
_COMPACT_THRESHOLD = 8
_SAMPLE = 2000


def _stringy(t: str) -> bool:
    return any(k in t.upper() for k in _STRINGY)


def _numdate(t: str) -> bool:
    return any(k in t.lower() for k in _NUMDATE)


def _q(x: str) -> str:
    return f'"{x}"'


def _one(db, sql):
    rows = run_sql(db, sql)
    return list(rows[0].values()) if rows else []


def _format_note(vals: list[str]) -> str:
    """One short note about an unusual string format; "" for ordinary columns and free text.

    - JSON-like text; - short values with separators such as `>`, `::`, `|`.
    """
    vals = [" ".join(v.split()) for v in vals]
    n = len(vals)
    lens = sorted(len(v) for v in vals)
    if lens[n // 2] > 40:  # free text (titles, descriptions): not a format problem
        if sum(v.lstrip()[:1] in "[{" for v in vals) > n * 0.5:
            return f"JSON-like text, e.g. `{vals[0][:70]}`"
        return ""
    odd = [v for v in vals if any(ch in v for ch in _UNUSUAL)]
    if odd:
        return f"contains separators, e.g. `{odd[0][:60]}`"
    return ""


def _looks_like_code(vals: list[str]) -> float:
    return sum(1 for v in vals if _CODE_SHAPE.search(v.strip())) / len(vals) if vals else 0.0


def _candidate_joins(tables):  # tables: [(db_name, table, [cols])]
    """Same-named *_id columns (and <base>_id -> <base>.id) across all tables, incl. other DBs."""
    by_col = defaultdict(list)
    for db, t, cols in tables:
        for c in cols:
            by_col[c.lower()].append((db, t, c))
    out, seen = [], set()

    def add(a, b):
        key = (a, b)
        if a[:2] != b[:2] and key not in seen and (b, a) not in seen:
            seen.add(key)
            out.append(key)

    for cname, owners in by_col.items():
        if cname.endswith("_id") and 2 <= len(owners) <= 6:
            for i in range(len(owners)):
                for j in range(i + 1, len(owners)):
                    add(owners[i], owners[j])
    # differently named *_id columns in different databases (e.g. purchase_id vs book_id):
    # candidates only; analyze_join decides from the actual values (often a shared numeric suffix)
    idcols = [(db, t, c) for db, t, cols in tables for c in cols if c.lower().endswith("_id")]
    for i in range(len(idcols)):
        for j in range(i + 1, len(idcols)):
            if idcols[i][0] != idcols[j][0]:
                add(idcols[i], idcols[j])
    for db, t, cols in tables:
        for c in cols:
            cl = c.lower()
            if cl.endswith("_id") and cl != "id":
                base = cl[:-3]
                for db2, t2, cols2 in tables:
                    if t2.lower() in (base, base + "s") and "id" in [x.lower() for x in cols2]:
                        add((db, t, c), (db2, t2, next(x for x in cols2 if x.lower() == "id")))
    return out[:30]


def build_profile(db_clients: dict, *, budget_s: float = 60.0, table_budget: int = 40,
                  distinct_cap: int = 25, max_chars: int = 14000) -> str:
    sql_dbs = {n: c for n, c in db_clients.items() if c["db_type"] in SQL_TYPES}
    if not sql_dbs:
        return ""
    lines: list[str] = []
    if len(sql_dbs) > 1:
        lines.append("Each database is queried separately (query_db takes one db_name); combine databases by "
                     "joining the stored results in execute_python.")
    all_tables = []  # (db, table, cols)
    for dbn, db in sql_dbs.items():
        t0 = time.time()
        try:
            cat = fetch_catalog(db)
        except Exception as e:  # profile must never break a run
            lines.append(f"### {dbn}: profile unavailable ({type(e).__name__})")
            continue
        names = list(cat)[:table_budget]
        lines.append(f"### Database `{dbn}` ({db['db_type']}): {len(cat)} tables")
        groups = defaultdict(list)
        for t in names:
            groups[tuple(cat[t])].append(t)
        rowcount: dict[str, int] = {}
        for sig, group in groups.items():
            if len(group) >= _COMPACT_THRESHOLD:
                lines.append(f"- ⚠ {len(group)} tables share one structure ({', '.join(group[:6])}, ...): "
                             f"columns {', '.join(c for c, _ in sig)}")
                continue
            for t in group:
                try:
                    rowcount[t] = int(_one(db, f"SELECT COUNT(*) AS n FROM {_q(t)}")[0])
                except Exception:
                    rowcount[t] = -1
                cols = ", ".join(f"{c} ({d})" for c, d in cat[t])
                lines.append(f"- `{t}` ({rowcount[t]} rows): {cols}")
        for t in names:
            all_tables.append((dbn, t, [c for c, _ in cat[t]]))
        # categorical values / ranges / formats / code-name notes
        dims, ranges, fmts, codes = [], [], [], []
        for t in names:
            if time.time() - t0 > budget_s or rowcount.get(t, 0) <= 0:
                continue
            code_scores = {}
            for c, d in cat[t]:
                try:
                    if _numdate(d) and not _stringy(d):
                        r = _one(db, f"SELECT MIN({_q(c)}) AS lo, MAX({_q(c)}) AS hi FROM {_q(t)}")
                        if r and r[0] is not None:
                            ranges.append(f"- `{t}.{c}`: {r[0]} .. {r[1]}")
                    elif _stringy(d) or d == "":
                        sample = [str(v) for row in run_sql(db, f"SELECT {_q(c)} FROM {_q(t)} "
                                                                 f"WHERE {_q(c)} IS NOT NULL LIMIT {_SAMPLE}") for v in row.values()]
                        vals = list(dict.fromkeys(sample))
                        if not vals:
                            continue
                        code_scores[c] = _looks_like_code(vals[:200])
                        if len(vals) <= distinct_cap and rowcount[t] > len(vals):
                            # plausible categorical: confirm cardinality on the full table
                            full = [str(v) for row in run_sql(db, f"SELECT DISTINCT {_q(c)} FROM {_q(t)} "
                                                                  f"WHERE {_q(c)} IS NOT NULL LIMIT {distinct_cap + 1}")
                                    for v in row.values()]
                            if len(full) <= distinct_cap:
                                dims.append(f"- `{t}.{c}`: {', '.join(sorted(full))[:300]}")
                                continue
                        note = _format_note(vals)
                        if note:
                            fmts.append(f"- `{t}.{c}`: {note}")
                except Exception:
                    continue
            # code vs display-name: one code -> at most one name, and names collapse codes
            for cc in [c for c, s in code_scores.items() if s >= 0.6]:
                for nc in [c for c, s in code_scores.items() if s <= 0.4 and re.fullmatch(r'(.*_)?(name|title|label|description)', c, re.I)]:
                    try:
                        multi = _one(db, f"SELECT COUNT(*) AS n FROM (SELECT {_q(cc)} FROM {_q(t)} WHERE {_q(cc)} IS NOT NULL "
                                         f"AND {_q(nc)} IS NOT NULL GROUP BY {_q(cc)} HAVING COUNT(DISTINCT {_q(nc)}) > 1) q")[0]
                        n_code, n_name = _one(db, f"SELECT COUNT(DISTINCT {_q(cc)}) AS n_code, COUNT(DISTINCT {_q(nc)}) AS n_name FROM {_q(t)} "
                                                  f"WHERE {_q(cc)} IS NOT NULL AND {_q(nc)} IS NOT NULL")
                    except Exception:
                        continue
                    if int(multi) == 0 and 0.8 * int(n_code) <= int(n_name) < int(n_code):
                        codes.append(f"- In `{t}`, group/filter by `{cc}` (code); `{nc}` is a display label - "
                                     f"grouping by the name merges distinct codes.")
                        break
        for title, items in (("Low-cardinality values", dims), ("Ranges", ranges),
                             ("Unusual string formats", fmts), ("Code vs name columns", codes)):
            if items:
                lines.append(f"{title} in `{dbn}`:")
                lines.extend(items[:40])
    # join keys (verified by comparing the actual key sets)
    jl = []
    clients = db_clients
    for (adb, at, ac), (bdb, bt, bc) in _candidate_joins(all_tables):
        try:
            lk, ltr = fetch_keys(clients[adb], at, ac)
            rk, rtr = fetch_keys(clients[bdb], bt, bc)
        except Exception:
            continue
        r = analyze_join(lk, rk, ltr, rtr)
        if ac.lower() != bc.lower() and "best_normalisation" not in r:
            continue  # differently named columns: only interesting when the keys match after normalisation
        jl.append(f"- `{adb}.{at}.{ac}` -> `{bdb}.{bt}.{bc}`: {r['verdict']}")
    if jl:
        lines.append("Candidate join keys (checked on actual values; re-check with verify_join if unsure):")
        lines.extend(jl)
    text = "\n".join(lines)
    return text[:max_chars] + ("\n...[profile truncated]" if len(text) > max_chars else "")

