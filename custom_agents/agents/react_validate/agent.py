"""react_validate: DataAgent + clarification step + adversarial validation with restart.

Flow (one cycle):
  1. clarifier (<= clarifier_steps)  list_db/query_db read-only -> submit_brief -> TASK BRIEF
     (what the question asks, how ambiguous phrases are read, what the data looks like; no solution method)
  2. main loop (stock DataAgent tools, brief appended to the query) -> return_answer
  3. validator (<= validator_steps)  gets the ORIGINAL question (+ brief as non-binding context), the answer and a
     digest of the work; tries to COMPROMISE the answer with list_db/query_db/execute_python.
     verdict ok | compromised (claim + concrete evidence; without evidence it is downgraded to ok)
  compromised -> the whole cycle restarts from the clarifier with a fresh main conversation; only the reviewer's
  findings (claim + evidence, not the previous answer) are carried over. At most max_restarts restarts; the last
  attempt's answer is returned without further validation.

Config (--config key=value): clarifier_steps=5 validator_steps=8 max_restarts=2 use_clarifier=1 use_validator=1 lenient_exec=1
The task's max_iterations caps the main loop of every cycle; clarifier/validator have their own step limits.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime

from custom_agents.base import ROOT, Agent, AgentResult, Task
from custom_agents.agents.react_validate import prompts as P

sys.path.insert(0, str(ROOT))
from common_scaffold.DataAgent import DataAgent  # noqa: E402
from common_scaffold.tools.BaseTool import BaseTool  # noqa: E402

_STR = {"type": "string"}
_STR_LIST = {"type": "array", "items": _STR}

BRIEF_PARAMS = {
    "type": "object",
    "properties": {
        "requirements": {**_STR_LIST, "description": "What the question literally asks for, as the question phrases it."},
        "interpretations": {
            "type": "array",
            "description": "Phrases whose meaning is not fixed by the schema: the chosen (most literal) reading and the alternatives.",
            "items": {"type": "object", "properties": {"phrase": _STR, "reading": _STR, "alternatives": _STR, "evidence": _STR},
                      "required": ["phrase", "reading"]},
        },
        "data_facts": {**_STR_LIST, "description": "Facts about the data context that were verified with probes."},
        "output_form": {**_STR, "description": "What the answer must contain and in what form, as asked."},
    },
    "required": ["requirements"],
}

VERDICT_PARAMS = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["ok", "compromised"]},
        "claim": {**_STR, "description": "The defect, in one or two sentences."},
        "evidence": {**_STR, "description": "The exact query/code you ran and the result that contradicts the answer."},
        "checks": {**_STR_LIST, "description": "Hypotheses you tested."},
    },
    "required": ["verdict"],
}

RESULT_MARKER = "__RESULT__:"
EXEC_SPEC_HINT = (" Large stored results are available as a relative file path in the variable: open it directly with "
                  "open(var) (the working directory is the current directory).")


def _lenient_output(output: str) -> str:
    """Make the stdout of an execute_python call acceptable to the harness's strict `__RESULT__:` + JSON parser.
    Valid output is returned unchanged; otherwise the raw text is wrapped as a JSON string."""
    m = re.search(re.escape(RESULT_MARKER) + r"(.*)$", output, re.DOTALL)
    if m:
        body = m.group(1).strip()
        try:
            json.loads(body)
            return output
        except json.JSONDecodeError:
            return f"{RESULT_MARKER}\n{json.dumps(body)}"
    return f"{RESULT_MARKER}\n{json.dumps(output.strip())}"


def make_exec_lenient(tool) -> None:
    """Instance-level wrap of the stock ExecTool (common_scaffold is not modified): successful runs whose output
    lacks the marker / is not JSON are returned as plain text instead of failing; the spec gets a file-path hint."""
    orig_run, orig_spec = tool.run_python, tool.get_spec

    def run_python(code):
        res = orig_run(code)
        if getattr(res, "exit_code", None) == 0 and isinstance(getattr(res, "output", None), str):
            res.output = _lenient_output(res.output)
        return res

    def get_spec():
        spec = orig_spec()
        spec["function"]["description"] += EXEC_SPEC_HINT
        return spec

    tool.run_python, tool.get_spec = run_python, get_spec


_READONLY_FIRST = {"select", "with", "show", "describe", "desc", "explain", "values", "pragma", "summarize", "from"}


class SubmitTool(BaseTool):
    """Terminal tool of a sub-phase; the agent intercepts it, nothing is executed."""

    def __init__(self, log_path, name, description, parameters):
        super().__init__(log_path, name)
        self._desc, self._params = description, parameters

    def get_spec(self):
        return {"type": "function", "function": {"name": self.name, "description": self._desc, "parameters": self._params}}

    def _check_args(self, args):
        return args

    def _exec(self, args):
        return "recorded"

    def clean_up(self):
        pass


class Thread:
    """One conversation (messages + Responses API state)."""

    def __init__(self, messages):
        self.messages = messages
        self.prev_id = None
        self.sent_idx = 0


class Phase:
    def __init__(self, name, submit_name=None, readonly=False):
        self.name, self.submit_name, self.readonly = name, submit_name, readonly


class ReactAgent(DataAgent):
    def __init__(self, *, clarifier_steps=5, validator_steps=8, max_restarts=2,
                 use_clarifier=True, use_validator=True, lenient_exec=True, **kw):
        self.main_cap = kw["max_iterations"]      # cap of the main loop in every cycle
        kw["max_iterations"] = 10 ** 9            # global cap is not used: phases have their own step limits
        super().__init__(**kw)
        self.clarifier_steps, self.validator_steps, self.max_restarts = clarifier_steps, validator_steps, max_restarts
        self.use_clarifier, self.use_validator = use_clarifier, use_validator
        self.lenient_exec = lenient_exec
        if lenient_exec:
            make_exec_lenient(self.tools["execute_python"])
        self.all_tools = dict(self.tools)
        self.phase: Phase | None = None
        self.task_text = self.messages[1]["content"]       # "QUERY: ... DATABASE DESCRIPTION: ..."
        self.base_system = self.messages[0]["content"]
        self.events: list[dict] = []                       # clarifier / validator trace
        self.threads: dict[str, list] = {}
        self._counters: dict[str, int] = {}

    # ---- phase machinery -------------------------------------------------------------
    def _tools_for(self, kind):
        t = self.all_tools
        if kind == "main":
            return dict(t)
        if kind == "clarifier":
            return {"list_db": t["list_db"], "query_db": t["query_db"],
                    "submit_brief": SubmitTool(self.tool_log_path, "submit_brief", P.BRIEF_TOOL_DESC, BRIEF_PARAMS)}
        return {"list_db": t["list_db"], "query_db": t["query_db"], "execute_python": t["execute_python"],
                "submit_verdict": SubmitTool(self.tool_log_path, "submit_verdict", P.VERDICT_TOOL_DESC, VERDICT_PARAMS)}

    def _register(self, kind, thread: Thread) -> None:
        n = self._counters.get(kind, 0)
        self._counters[kind] = n + 1
        self.threads[f"{kind}_{n}"] = thread.messages

    def _activate(self, thread: Thread, tools, phase: Phase, log_name: str):
        self.messages = thread.messages
        self._prev_response_id, self._responses_sent_idx = thread.prev_id, thread.sent_idx
        self.tools, self.phase = tools, phase
        self.llm_log_path = self.root_dir / log_name
        self.final_result, self.terminate_reason = None, None

    def _save(self, thread: Thread):
        thread.prev_id, thread.sent_idx = self._prev_response_id, self._responses_sent_idx
        self.tools, self.phase = self.all_tools, None

    def _run_steps(self, thread, tools, phase, log_name, steps, last_note=None):
        """Run LLM steps until the phase's terminal tool / return_answer or the step budget ends.
        Returns self.final_result (None if the budget ran out)."""
        self._activate(thread, tools, phase, log_name)
        used = 0
        try:
            while self.final_result is None and used < steps:
                if last_note and used == steps - 1 and used > 0:
                    self.messages.append({"role": "user", "content": last_note})
                self.handle_reponse(self.call_llm())
                used += 1
            return self.final_result
        finally:
            self._save(thread)

    def _handle_tool_call(self, tool_call):
        ph = self.phase
        name = tool_call.function.name
        if ph is not None and ph.submit_name and name == ph.submit_name:
            try:
                args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                args = None
            if isinstance(args, dict):
                self.final_result = json.dumps(args)
                self.terminate_reason = "submit"
                self.messages.append({"role": "tool", "tool_call_id": tool_call.id, "name": name, "content": "recorded"})
                return
        if ph is not None and ph.readonly and name == "query_db":
            try:
                q = str(json.loads(tool_call.function.arguments).get("query", ""))
            except Exception:
                q = ""
            body = re.sub(r"(--[^\n]*|/\*.*?\*/)", " ", q, flags=re.S).strip().lstrip("(")
            first = (re.split(r"\W+", body, maxsplit=1)[0] or "").lower()
            if body and not body.startswith("{") and first not in _READONLY_FIRST:
                self.messages.append({"role": "tool", "tool_call_id": tool_call.id, "name": name,
                                      "content": "Rejected: this phase is read-only (SELECT/WITH/SHOW/DESCRIBE/EXPLAIN only)."})
                return
        super()._handle_tool_call(tool_call)

    # ---- clarifier --------------------------------------------------------------------
    @staticmethod
    def render_brief(c: dict | None) -> str:
        if not c:
            return ""
        out = ["TASK BRIEF:"]
        if c.get("requirements"):
            out += ["Requirements (as asked):"] + [f"  - {r}" for r in c["requirements"]]
        if c.get("interpretations"):
            out.append("Interpretations:")
            for a in c["interpretations"]:
                if isinstance(a, dict):
                    out.append(f"  - \"{a.get('phrase')}\": {a.get('reading')}"
                               + (f" [other readings: {a['alternatives']}]" if a.get("alternatives") else "")
                               + (f" (evidence: {a['evidence']})" if a.get("evidence") else ""))
        if c.get("data_facts"):
            out += ["Data facts:"] + [f"  - {f}" for f in c["data_facts"]]
        if c.get("output_form"):
            out.append(f"Expected output: {c['output_form']}")
        return "\n".join(out)

    def clarify(self, findings: list[str]) -> dict | None:
        user = self.task_text
        if findings:
            user += "\n\nREVIEWER FINDINGS FROM EARLIER ATTEMPTS:\n" + "\n".join(findings)
        th = Thread([{"role": "system", "content": P.CLARIFIER_SYSTEM}, {"role": "user", "content": user}])
        self._register("clarifier", th)
        t0 = time.time()
        res = self._run_steps(th, self._tools_for("clarifier"), Phase("clarifier", "submit_brief", True),
                              "llm_calls_clarifier.jsonl", self.clarifier_steps,
                              last_note="This is your last step: call submit_brief now with what you have.")
        brief = None
        if res:
            try:
                brief = json.loads(res)
            except json.JSONDecodeError:
                brief = {"requirements": [res]}   # plain-text fallback
        self.events.append({"phase": "clarifier", "duration": round(time.time() - t0, 1),
                            "with_findings": bool(findings), "brief": brief, "terminated": self.terminate_reason})
        return brief

    # ---- validator --------------------------------------------------------------------
    def _digest(self, messages, limit=14000) -> str:
        lines, n = [], 0
        for m in messages[2:]:
            if m["role"] == "assistant":
                for tc in m.get("tool_calls") or []:
                    n += 1
                    lines.append(f"[{n}] {tc['function']['name']}: {tc['function']['arguments'][:900]}")
            elif m["role"] == "tool":
                c = m["content"]
                key = re.search(r"var_[\w\-\.:]+", c)
                i = c.find("The result is")
                body = c[i + 14: i + 14 + 450].replace("\n", " ") if i >= 0 else c[:450].replace("\n", " ")
                lines.append(f"    -> {'[key ' + key.group(0) + '] ' if key else ''}{body}")
        text = "\n".join(lines)
        if len(text) > limit:
            text = text[: limit // 2] + "\n... (middle omitted) ...\n" + text[-limit // 2:]
        return text

    def validate_answer(self, answer: str, brief: dict | None, main_messages) -> dict:
        user = (f"ORIGINAL QUESTION AND DATABASE DESCRIPTION:\n{self.task_text}\n\n"
                f"AGENT'S WORKING UNDERSTANDING (non-binding, may be wrong):\n{self.render_brief(brief) or '(none)'}\n\n"
                f"AGENT'S FINAL ANSWER:\n{answer}\n\nDIGEST OF THE AGENT'S WORK "
                f"(tool calls and result previews; [key var_...] names can be read in execute_python):\n{self._digest(main_messages)}")
        th = Thread([{"role": "system", "content": P.VALIDATOR_SYSTEM}, {"role": "user", "content": user}])
        self._register("validator", th)
        t0 = time.time()
        res = self._run_steps(th, self._tools_for("validator"), Phase("validator", "submit_verdict", True),
                              "llm_calls_validator.jsonl", self.validator_steps,
                              last_note="This is your last step: call submit_verdict now. Without concrete evidence the verdict must be ok.")
        v = {"verdict": "ok"}
        if res:
            try:
                v = json.loads(res)
            except json.JSONDecodeError:
                v["parse_error"] = True
        raw = dict(v)
        if v.get("verdict") == "compromised" and (len(str(v.get("claim", ""))) < 5 or len(str(v.get("evidence", ""))) < 20):
            v.update(verdict="ok", downgraded="no concrete claim/evidence")
        self.events.append({"phase": "validator", "duration": round(time.time() - t0, 1), "verdict": v,
                            "raw_verdict": raw, "terminated": self.terminate_reason})
        return v

    # ---- main control flow ------------------------------------------------------------
    def _main_thread(self, brief, findings) -> Thread:
        content, system = self.task_text, self.base_system
        if brief:
            content += "\n\n" + self.render_brief(brief)
            system += P.MAIN_ADDENDUM
        if findings:
            content += P.FINDINGS_FOR_MAIN.format(findings="\n".join(findings))
        th = Thread([{"role": "system", "content": system}, {"role": "user", "content": content}])
        self._register("main", th)
        return th

    def run(self):
        self.logger.info("🚀 Starting react_validate...")
        run_start = time.time()
        stats = {"restarts": 0, "validations": 0, "cycles": 0}
        last_answer, main_reason, findings = None, None, []
        try:
            for cycle in range(self.max_restarts + 1):
                stats["cycles"] += 1
                brief = self.clarify(findings) if self.use_clarifier else None
                main = self._main_thread(brief, findings)
                res = self._run_steps(main, self._tools_for("main"), Phase("main"), "llm_calls.jsonl", self.main_cap)
                main_reason = self.terminate_reason
                if not res:                               # no answer in this cycle: keep the previous one
                    break
                last_answer = res
                if not self.use_validator or cycle == self.max_restarts:
                    break
                v = self.validate_answer(res, brief, main.messages)
                stats["validations"] += 1
                if v.get("verdict") != "compromised":
                    break
                findings.append(f"- {v.get('claim')} | evidence: {v.get('evidence')}")
                stats["restarts"] += 1
            if last_answer:
                self.final_result, self.terminate_reason = last_answer, "return_answer"
            else:
                self.final_result = ""
                self.terminate_reason = ("max_iterations" if main_reason is None else main_reason)
            run_end = time.time()
        except Exception as e:
            run_end = time.time()
            self.final_result = last_answer or ""
            self.terminate_reason = f"agent_run_failed ({type(e).__name__}): {e}"
            self.logger.info(f"🛑 Terminating ({self.terminate_reason})...")
        finally:
            self.tools, self.phase = self.all_tools, None

        trace = {"timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"), "start_time": run_start, "end_time": run_end,
                 "duration": run_end - run_start, "stats": stats, "findings": findings, "events": self.events,
                 "config": {"clarifier_steps": self.clarifier_steps, "validator_steps": self.validator_steps,
                            "max_restarts": self.max_restarts, "use_clarifier": self.use_clarifier,
                            "use_validator": self.use_validator, "lenient_exec": self.lenient_exec},
                 "threads": self.threads}
        try:
            trace.update(self.to_dict())
        except Exception:
            pass
        (self.root_dir / "final_agent.json").write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")
        self.react_stats = stats
        for tool in self.all_tools.values():
            tool.clean_up()
        if self.file_storage_dir.exists():
            for f in self.file_storage_dir.iterdir():
                if f.is_file():
                    f.unlink()
        return self.final_result


def _b(v, default):
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes")


class ReactValidateAgent(Agent):
    name = "react_validate"

    def solve(self, task: Task) -> AgentResult:
        c = self.config
        root_name = f"custom_{task.run}_{next(tempfile._get_candidate_names())}"
        agent = ReactAgent(
            clarifier_steps=int(c.get("clarifier_steps", 5)),
            validator_steps=int(c.get("validator_steps", 8)),
            max_restarts=int(c.get("max_restarts", 2)),
            use_clarifier=_b(c.get("use_clarifier"), True),
            use_validator=_b(c.get("use_validator"), True),
            lenient_exec=_b(c.get("lenient_exec"), True),
            query_dir=task.query_dir,
            db_description=task.db_description,
            db_config_path=task.db_config_path,
            deployment_name=task.llm,
            exec_python_timeout=600,
            max_iterations=task.max_iterations,
            root_name=root_name,
        )
        try:
            agent.run()
        finally:
            src = task.query_dir / "logs" / "data_agent" / root_name
            if task.trace_dir and src.exists():
                shutil.copytree(src, task.trace_dir, dirs_exist_ok=True)
                shutil.rmtree(src, ignore_errors=True)
        return AgentResult(answer=agent.final_result or "", llm_calls=agent.llm_call_count,
                           terminate_reason=agent.terminate_reason,
                           meta=getattr(agent, "react_stats", {}))


Agent_ = ReactValidateAgent  # entry point looked up by the runner
