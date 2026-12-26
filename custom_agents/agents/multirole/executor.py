"""Executor role: a tool-calling loop (cheap model) with named results, a sandboxed Python and a bulk LLM extractor."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common_scaffold.tools.ExecTool import ExecTool

from . import prompts
from .llm import LLM, extract_json

PREVIEW_CHARS = 5000
PREVIEW_ROWS = 15
PY_OUT_CHARS = 8000
MAP_BATCH = 20
MAP_WORKERS = 8
MAP_MAX_ROWS = 500
MAP_CELL_CHARS = 1500
MAP_ESCALATE_BELOW = 0.6
MAP_ESCALATE_MAX = 150

RUNNER = '''import json, io, contextlib, traceback
import pandas as pd
FS = "file_storage"
def load(name):
    with open(FS + "/" + name + ".json", encoding="utf-8") as f:
        return json.load(f)
def load_df(name):
    return pd.DataFrame(load(name))
def save(name, obj):
    if hasattr(obj, "to_dict") and hasattr(obj, "columns"):
        obj = obj.to_dict(orient="records")
    with open(FS + "/" + name + ".json", "w", encoding="utf-8") as f:
        json.dump(obj, f, default=str)
buf, err = io.StringIO(), None
g = {"load": load, "load_df": load_df, "save": save, "pd": pd, "json": json, "__name__": "__main__"}
with contextlib.redirect_stdout(buf):
    try:
        exec(compile(open(STEP, encoding="utf-8").read(), STEP, "exec"), g)
    except BaseException:
        err = traceback.format_exc()
out = buf.getvalue()
if len(out) > %(n)d:
    out = out[:%(n)d] + "\\n... [output truncated]"
print("__RESULT__:")
print(json.dumps({"stdout": out, "error": err[-3000:] if err else None}))
''' % {"n": PY_OUT_CHARS}

SPECS = [
    {"type": "function", "function": {
        "name": "query_db",
        "description": "Run a SQL query or a MongoDB query on one database. The full result is saved in file storage under save_as; a preview is returned.",
        "parameters": {"type": "object", "properties": {
            "db_name": {"type": "string", "description": "Logical database name from the DATABASE DESCRIPTION."},
            "query": {"type": "string", "description": "SQL string, or for MongoDB a JSON string with collection, filter, projection, limit (limit defaults to 5!)."},
            "save_as": {"type": "string", "description": "Name to store the full result under (letters, digits, underscore). Reuse it in run_python via load(name)."}},
            "required": ["db_name", "query", "save_as"]}}},
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Run Python (pandas available, no network). Helpers: load(name), load_df(name), save(name, obj). Variables do not persist between calls. print() what you need to see.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "llm_map",
        "description": "Let a language model read EVERY row of a saved result and extract structured fields from its text. For facts that exist only as free text.",
        "parameters": {"type": "object", "properties": {
            "source": {"type": "string", "description": "Name of a saved result (list of records)."},
            "instruction": {"type": "string", "description": "What to extract/decide for each row, precisely."},
            "fields": {"type": "object", "description": "Output fields: name -> description incl. allowed values/type, e.g. {\"city\": \"city name or null\"}."},
            "columns": {"type": "array", "items": {"type": "string"}, "description": "Columns of the source the model may read and that are copied to the output (include the key columns)."},
            "save_as": {"type": "string"}},
            "required": ["source", "instruction", "fields", "columns", "save_as"]}}},
    {"type": "function", "function": {
        "name": "return_answer",
        "description": "Finish with the final answer (only what the question asks).",
        "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}},
]


def _name(s) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(s or "")).strip("_")
    return s[:60] or "result"


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + f"\n... [{len(s) - n} more chars]"


class Executor:
    def __init__(self, tag: str, llm: LLM, qtool, work_dir: Path, model: str, strong_model: str,
                 first_user_message: str, max_iters: int):
        self.tag, self.llm, self.qtool = tag, llm, qtool
        self.model, self.strong_model, self.max_iters = model, strong_model, max_iters
        self.work_dir = work_dir
        self.fs = work_dir / "file_storage"
        (work_dir / "steps").mkdir(parents=True, exist_ok=True)
        self.fs.mkdir(parents=True, exist_ok=True)
        (work_dir / "runner.py").write_text(RUNNER, encoding="utf-8")
        self.py = ExecTool(log_path=work_dir / "tool_calls.jsonl", name="execute_python",
                           work_dir=work_dir, timeout=600)
        self.messages = [{"role": "system", "content": prompts.EXECUTOR},
                         {"role": "user", "content": first_user_message}]
        self.answer: str | None = None
        self.reason: str | None = None
        self.iters = 0
        self._step = 0
        self._cache: dict[str, dict] = {}
        self._cache_lock = threading.Lock()

    # ---- tool handlers -------------------------------------------------------------------
    def _query_db(self, a: dict) -> str:
        warn = ""
        q = a.get("query")
        try:
            qj = json.loads(q) if isinstance(q, str) and q.lstrip().startswith("{") else None
        except json.JSONDecodeError:
            qj = None
        if isinstance(qj, dict) and "collection" in qj and "limit" not in qj:
            qj["limit"] = None  # the tool would silently default to 5 documents; no limit here
            q = json.dumps(qj)
            warn = "(no `limit` given: returned ALL matching documents)\n"
        r = self.qtool.exec({"db_name": a.get("db_name"), "query": q})
        if not r["success"]:
            return "ERROR: " + _clip(str(r["result"]), 2000)
        rows = r["result"]
        name = _name(a.get("save_as") or f"r{len(list(self.fs.glob('*.json'))) + 1}")
        (self.fs / f"{name}.json").write_text(json.dumps(rows, default=str), encoding="utf-8")
        cols = list(rows[0].keys()) if rows else []
        head = _clip(json.dumps(rows[:PREVIEW_ROWS], ensure_ascii=False, default=str), PREVIEW_CHARS)
        return (warn + f"saved as '{name}': {len(rows)} rows, columns={cols}\n"
                f"first {min(len(rows), PREVIEW_ROWS)} rows: {head}")

    def _run_python(self, a: dict) -> str:
        code = a.get("code")
        if not isinstance(code, str) or not code.strip():
            return "ERROR: `code` must be a non-empty string"
        self._step += 1
        step = f"steps/step_{self._step}.py"
        (self.work_dir / step).write_text(code, encoding="utf-8")
        r = self.py.exec({"code": f"STEP = '{step}'\nexec(open('runner.py', encoding='utf-8').read())", "env": {}})
        if not r["success"]:
            return "ERROR: " + _clip(str(r["result"]), 3000)
        res = r["result"]
        text = res.get("stdout") or ""
        if res.get("error"):
            text += "\n--- Python error ---\n" + res["error"]
        return text.strip() or "(no output; use print())"

    def _llm_map(self, a: dict) -> str:
        src = self.fs / f"{_name(a.get('source'))}.json"
        if not src.exists():
            return f"ERROR: no saved result named '{a.get('source')}'"
        records = json.loads(src.read_text(encoding="utf-8"))
        fields = a.get("fields")
        cols = a.get("columns") or (list(records[0].keys()) if records else [])
        if not isinstance(fields, dict) or not fields or not a.get("instruction"):
            return "ERROR: `fields` (non-empty object) and `instruction` are required"
        if len(records) > MAP_MAX_ROWS:
            return f"ERROR: {len(records)} rows exceed the limit of {MAP_MAX_ROWS}; filter the source first (SQL / pandas)."
        system = prompts.LLM_MAP.format(instruction=a["instruction"], fields=json.dumps(fields, ensure_ascii=False))

        def payload(idx):
            return [{"_i": i, **{c: _clip(str(records[i].get(c)), MAP_CELL_CHARS) for c in cols}} for i in idx]

        def call(idx, model):
            body = json.dumps(payload(idx), ensure_ascii=False)
            key = hashlib.sha1((model + system + body).encode()).hexdigest()
            with self._cache_lock:
                if key in self._cache:
                    return self._cache[key]
            try:
                msg = self.llm.chat(model, [{"role": "system", "content": system},
                                            {"role": "user", "content": body}], role=f"llm_map_{self.tag}")
                rows = extract_json(msg.get("content")).get("rows") or []
                out = {int(x["_i"]): x for x in rows if isinstance(x, dict) and "_i" in x}
            except Exception:  # noqa: BLE001
                out = {}
            with self._cache_lock:
                self._cache[key] = out
            return out

        def run_all(indices, model):
            batches = [indices[i:i + MAP_BATCH] for i in range(0, len(indices), MAP_BATCH)]
            res: dict[int, dict] = {}
            with ThreadPoolExecutor(MAP_WORKERS) as ex:
                for part in ex.map(lambda b: call(b, model), batches):
                    res.update(part)
            return res

        res = run_all(list(range(len(records))), self.model)

        def weak(i):
            r = res.get(i)
            try:
                return r is None or float(r.get("confidence", 1)) < MAP_ESCALATE_BELOW
            except (TypeError, ValueError):
                return True

        todo = [i for i in range(len(records)) if weak(i)][:MAP_ESCALATE_MAX]
        escalated = 0
        if todo and self.strong_model != self.model:
            better = run_all(todo, self.strong_model)
            for i, r in better.items():
                res[i] = r
            escalated = len(todo)
        out_rows, missing = [], 0
        for i, rec in enumerate(records):
            r = res.get(i)
            if r is None:
                missing += 1
            row = {c: rec.get(c) for c in cols}
            row.update({f: (r or {}).get(f) for f in fields})
            out_rows.append(row)
        name = _name(a.get("save_as"))
        (self.fs / f"{name}.json").write_text(json.dumps(out_rows, default=str), encoding="utf-8")
        summ = []
        for f in fields:
            vals = [r[f] for r in out_rows]
            try:
                distinct = {json.dumps(v, sort_keys=True, default=str) for v in vals}
            except Exception:  # noqa: BLE001
                distinct = set()
            if 0 < len(distinct) <= 15:
                counts: dict[str, int] = {}
                for v in vals:
                    k = json.dumps(v, ensure_ascii=False, default=str)
                    counts[k] = counts.get(k, 0) + 1
                summ.append(f"  {f}: {counts}")
        return (f"saved as '{name}': {len(out_rows)} rows; low-confidence rows re-run on the stronger model: {escalated}; "
                f"rows with no result: {missing}\nvalue counts:\n" + "\n".join(summ) +
                f"\nfirst rows: {_clip(json.dumps(out_rows[:6], ensure_ascii=False, default=str), 2500)}")

    # ---- loop ----------------------------------------------------------------------------
    def _dispatch(self, call: dict) -> str:
        name = call["function"]["name"]
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError as e:
            return f"ERROR: arguments are not valid JSON ({e})"
        if not isinstance(args, dict):
            return "ERROR: arguments must be a JSON object"
        try:
            if name == "query_db":
                return self._query_db(args)
            if name == "run_python":
                return self._run_python(args)
            if name == "llm_map":
                return self._llm_map(args)
            if name == "return_answer":
                self.answer = str(args.get("answer", ""))
                self.reason = "return_answer"
                return "answer recorded"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {type(e).__name__}: {e}"
        return f"ERROR: unknown tool {name}"

    def run(self, budget: int | None = None) -> str | None:
        budget = budget or self.max_iters
        self.answer, self.reason = None, None
        nudges = 0
        for _ in range(budget):
            self.iters += 1
            msg = self.llm.chat(self.model, self.messages, SPECS, role=f"exec_{self.tag}")
            self.messages.append(msg)
            calls = msg.get("tool_calls")
            if not calls:
                if nudges < 2:
                    nudges += 1
                    self.messages.append({"role": "user", "content": "Act through tool calls only. When finished call return_answer."})
                    continue
                self.answer, self.reason = (msg.get("content") or "").strip(), "no_tool_call"
                break
            for c in calls:
                out = self._dispatch(c)
                self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": _clip(out, PREVIEW_CHARS + 1500)})
            if self.reason == "return_answer":
                break
        else:
            self.reason = "max_iterations"
        return self.answer

    def resume(self, feedback: str, budget: int = 20) -> str | None:
        self.messages.append({"role": "user", "content": feedback + "\nFix the problem with tool calls, then call return_answer again."})
        return self.run(budget)

    # ---- helpers -------------------------------------------------------------------------
    def condensed_trace(self, limit: int = 24000) -> str:
        lines, names = [], {}
        for m in self.messages[2:]:
            if m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    names[c["id"]] = c["function"]["name"]
                    lines.append(f"[call {c['function']['name']}] {_clip(c['function']['arguments'], 1500)}")
            elif m["role"] == "tool":
                lines.append(f"[result {names.get(m['tool_call_id'], '?')}] {_clip(m['content'], 900)}")
        text = "\n".join(lines)
        if len(text) > limit:
            text = text[:limit // 2] + "\n... [middle omitted] ...\n" + text[-limit // 2:]
        return text

    def close(self):
        try:
            (self.work_dir / "messages.json").write_text(json.dumps(self.messages, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        finally:
            try:
                self.py.clean_up()
            finally:
                for f in self.fs.glob("*.json"):
                    f.unlink(missing_ok=True)
