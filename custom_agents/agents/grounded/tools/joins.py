# Portions adapted from LabRat (https://github.com/esagduyu/labrat, AGPL-3.0,
# Copyright (c) Ege Sagduyu), commit 4223caf: agent/tools/verify_join.py and the join-key
# normalisation in maze/cartographer.py. See NOTICE.
"""Join probing that works within one database or across databases (incl. MongoDB).

Key sets are pulled with bounded queries and compared in Python, so the same code serves
sqlite / duckdb / postgres / mongo. When the raw keys barely match, a few deterministic
normalisations (digits only, lower+trim, ...) are tried and the best one is reported.
"""
import re
from collections import Counter

import common_scaffold.tools.db_utils.mongo_utils as mongo_utils
from custom_agents.agents.grounded.tools.catalog import SQL_TYPES, run_sql

KEY_CAP = 300_000
_XFORM_MIN = 0.5
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")

# (label, python function) -- deterministic, applied symmetrically to both sides
TRANSFORMS = [
    ("extract-digits", lambda v: re.sub(r"[^0-9]", "", v)),
    ("lower-trim", lambda v: v.strip().lower()),
    ("strip-leading-number-prefix", lambda v: re.sub(r"^[0-9]+[-.]", "", v)),
    ("numeric-id (digits, no leading zeros)", lambda v: str(int(d)) if (d := re.sub(r"[^0-9]", "", v)) else ""),
]


def _norm(v) -> str:
    """Canonical string for a key value (so 4, 4.0 and '4' agree)."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


def _ident(x: str) -> str:
    if not _IDENT.match(x):
        raise ValueError(f"Invalid identifier: {x!r}")
    return x


def _dig(doc: dict, path: str):
    cur = doc
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def fetch_keys(db_client: dict, table: str, column: str) -> tuple[Counter, bool]:
    """Return ({key: rows_with_key}, truncated). Counts are exact unless truncated."""
    table, column = _ident(table), _ident(column)
    if db_client["db_type"] == "mongo":
        docs = mongo_utils.MongoQueryDBTool.exec(
            db_name=db_client["db_name"], collection=table,
            filter={column: {"$ne": None}}, projection={column: 1, "_id": 0}, limit=KEY_CAP)
        keys = Counter(_norm(v) for d in docs if (v := _dig(d, column)) is not None and not isinstance(v, (list, dict)))
        return keys, len(docs) >= KEY_CAP
    if db_client["db_type"] not in SQL_TYPES:
        raise ValueError(f"Unsupported db_type: {db_client['db_type']}")
    rows = run_sql(db_client,
        f'SELECT "{column}" AS k, COUNT(*) AS c FROM "{table}" WHERE "{column}" IS NOT NULL GROUP BY "{column}" LIMIT {KEY_CAP}')
    return Counter({_norm(r["k"]): int(r["c"]) for r in rows}), len(rows) >= KEY_CAP


def analyze_join(left: Counter, right: Counter, l_trunc=False, r_trunc=False) -> dict:
    """Match rate of left distinct keys in right, fan-out on each side, best normalisation."""
    def rate(a, b):
        return (len(set(a) & set(b)) / len(a)) if a else 0.0

    raw = rate(left, right)
    out = {
        "left_distinct_keys": len(left),
        "right_distinct_keys": len(right),
        "left_keys_found_in_right": round(raw, 4),
        "right_keys_found_in_left": round(rate(right, left), 4),
        "left_max_rows_per_key": max(left.values(), default=0),
        "right_max_rows_per_key": max(right.values(), default=0),
        "left_examples": sorted(left)[:3],
        "right_examples": sorted(right)[:3],
    }
    if l_trunc or r_trunc:
        out["warning"] = f"key sets truncated at {KEY_CAP} distinct values; rates are approximate"
    best = None
    if raw < 0.95:
        for label, fn in TRANSFORMS:
            lt, rt = {fn(k) for k in left if fn(k)}, {fn(k) for k in right if fn(k)}
            r = (len(lt & rt) / len(lt)) if lt else 0.0
            if r >= _XFORM_MIN and r > raw and (best is None or r > best[1]):
                best = (label, r)
    if best:
        out["best_normalisation"] = {"transform": best[0], "left_keys_found_in_right": round(best[1], 4)}

    parts = []
    if not left or not right:
        parts.append("One side has no non-null keys - nothing to join.")
    elif raw >= 0.99:
        parts.append(f"{round(raw*100,1)}% of left keys exist on the right - strong key.")
    elif raw >= 0.5:
        parts.append(f"Only {round(raw*100,1)}% of left keys exist on the right - partial; check value types, filters, case.")
    else:
        parts.append(f"Only {round(raw*100,1)}% of left keys exist on the right - likely the wrong key or a format mismatch.")
    if best:
        parts.append(f"Keys match after '{best[0]}' ({round(best[1]*100,1)}%): normalise both sides before joining.")
    if out["right_max_rows_per_key"] > 1:
        parts.append(f"Right side is NOT unique on the key (up to {out['right_max_rows_per_key']} rows/key): "
                     "joining fans out; aggregate with DISTINCT or pre-aggregate.")
    if out["left_max_rows_per_key"] > 1 and out["right_max_rows_per_key"] > 1:
        parts.append("Both sides are non-unique: many-to-many join, row counts will multiply.")
    out["verdict"] = " ".join(parts)
    return out
