# Portions adapted from LabRat (https://github.com/esagduyu/labrat, AGPL-3.0,
# Copyright (c) Ege Sagduyu), commit 4223caf: agent/tools/check_sql.py. See NOTICE.
"""Schema-aware hints for failed SQL (a deterministic "did you mean").

The query has already failed in the database; we parse it with sqlglot, resolve every table and
column against the real catalog, and report unknown names with the closest real ones. For
Postgres we additionally flag unquoted identifiers whose real name is mixed-case.
"""
import difflib

import sqlglot
from sqlglot import exp

from custom_agents.agents.grounded.tools.catalog import DIALECT

_SUGGEST_N = 3
_SUGGEST_CUTOFF = 0.6


def _suggest(ref: str, candidates: list[str]) -> list[str]:
    return difflib.get_close_matches(ref.lower(), candidates, n=_SUGGEST_N, cutoff=_SUGGEST_CUTOFF)


def _quoted(node) -> bool:
    ident = node.args.get("this")
    return bool(isinstance(ident, exp.Identifier) and ident.args.get("quoted"))


def schema_hints(sql: str, catalog: dict[str, list[tuple[str, str]]], db_type: str,
                 others: dict[str, dict] | None = None) -> list[str]:
    """Human-readable hints; [] when nothing is wrong with names or the SQL cannot be parsed.

    `others` maps the names of the task's other databases to their catalogs: a table that exists
    there is reported as living in another database (query_db runs on one database at a time).
    """
    if not catalog:
        return []
    real_tables = {t.lower(): t for t in catalog}
    cols = {t.lower(): {c.lower(): c for c, _ in cs} for t, cs in catalog.items()}
    try:
        tree = sqlglot.parse_one(sql, dialect=DIALECT.get(db_type))
    except Exception:
        return []
    if tree is None:
        return []

    cte_names = {c.alias.lower() for c in tree.find_all(exp.CTE) if c.alias}
    # SELECT-list aliases and subquery aliases are derived names: never flag them (fail-open).
    derived = {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    derived |= {s.alias.lower() for s in tree.find_all(exp.Subquery) if s.alias}

    hints: list[str] = []
    unknown_table = False
    alias_map: dict[str, str] = {}
    in_scope: list[str] = []
    for tbl in tree.find_all(exp.Table):
        name = tbl.name
        if not name or name.lower() in cte_names:
            continue
        alias_map[(tbl.alias or name).lower()] = name.lower()
        if name.lower() in real_tables:
            in_scope.append(name.lower())
            real = real_tables[name.lower()]
            if db_type == "postgres" and real != real.lower() and not _quoted(tbl):
                hints.append(f'table {name}: real name is mixed-case, write it as "{real}" (double quotes)')
        else:
            unknown_table = True
            elsewhere = [d for d, cat in (others or {}).items() if name.lower() in {t.lower() for t in cat}]
            if elsewhere:
                hints.append(f"table `{name}` is not in this database; it lives in {', '.join(f'`{d}`' for d in elsewhere)}. "
                             "query_db runs on one database at a time: query each database separately and join "
                             "the stored results in execute_python")
                continue
            sug = _suggest(name, list(real_tables))
            hints.append(f"unknown table `{name}`" + (f"; did you mean: {', '.join(real_tables[s] for s in sug)}" if sug else ""))

    if unknown_table:
        return hints  # column names cannot be resolved reliably without the tables
    nested = len(list(tree.find_all(exp.Select))) > 1  # subqueries: unqualified columns may come from them
    seen: set[tuple] = set()
    for col in tree.find_all(exp.Column):
        cname = col.name
        if not cname or cname == "*":
            continue
        qual = (col.table or "").lower()
        if qual:
            if qual in cte_names or qual in derived:
                continue
            tname = alias_map.get(qual)
            pool = {tname: cols[tname]} if tname in cols else {}
        else:
            if cname.lower() in derived:
                continue
            pool = {t: cols[t] for t in set(in_scope)}
            if cte_names or nested:
                pool = {}  # unqualified columns may come from a CTE projection: fail-open
        if not pool:
            continue
        key = (qual, cname)
        if key in seen:
            continue
        seen.add(key)
        match = [(t, m[cname.lower()]) for t, m in pool.items() if cname.lower() in m]
        if not match:
            names = sorted({real for m in pool.values() for real in m.values()})
            sug = _suggest(cname, [n.lower() for n in names])
            real_by_low = {n.lower(): n for n in names}
            where = f" in `{next(iter(pool))}`" if len(pool) == 1 else ""
            hints.append(f"unknown column `{cname}`{where}" +
                         (f"; did you mean: {', '.join(real_by_low[s] for s in sug)}" if sug else ""))
        elif db_type == "postgres" and not _quoted(col.this if isinstance(col.this, exp.Identifier) else col):
            real = match[0][1]
            if real != real.lower() and cname != real:
                hints.append(f'column `{cname}`: real name is `{real}`; in PostgreSQL write "{real}" with double quotes')
            elif real != real.lower():
                hints.append(f'column {real} is mixed-case: wrap it in double quotes ("{real}")')
    return hints
