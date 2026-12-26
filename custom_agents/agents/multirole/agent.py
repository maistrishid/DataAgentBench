"""multirole: data map -> planner (strong) -> executors (cheap, parallel) -> verifier / judge (strong).

  python -m custom_agents.run --agent multirole --llm gpt-6-luna --tasks subset_30.json --runs 1 \
      --config strong_model=gpt-6.1-terra executors=2 revise_rounds=1

`--llm` is the cheap model (executor loop, bulk text extraction); `strong_model` is used for the plan,
the review, the arbitration and for re-checking low-confidence text extractions.

Config (--config key=value):
  strong_model   gpt-6.1-terra    model for planner / verifier / judge
  executors      2              independent executor runs in parallel (1 = single run + verifier)
  revise_rounds  1              how many times the verifier/judge may send an executor back
  exec_iters     40             iteration budget per executor (capped by --iterations)
  query_timeout  180            seconds before a database query is cancelled (0 = no limit)
  datamap        1              build the data map (0 = off, for ablation)
  plan           1              run the planner (0 = off)
  verify         1              run verifier / judge (0 = off: majority/first answer is returned)
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from custom_agents import query_timeout
from custom_agents.base import ROOT, Agent, AgentResult, Task

sys.path.insert(0, str(ROOT))
from common_scaffold.tools.QueryDBTool import QueryDBTool  # noqa: E402

from . import datamap, prompts  # noqa: E402
from .executor import Executor  # noqa: E402
from .llm import LLM, extract_json  # noqa: E402

_VARIANT_B = ("\n\nYou are the SECOND, independent engineer on this question. Use a different route to the result than the most "
              "obvious one (another query formulation / another order of joins) so that your answer cross-checks the first one. "
              "The plan stays your guide for the interpretation of the question.")


def _same(a: str | None, b: str | None) -> bool:
    """Answers agree if their numbers agree (one list a prefix of the other, so extra remarks do not matter),
    or, without numbers, if the normalised text is equal."""
    def nums(x):
        return [float(t.replace(",", "")) for t in re.findall(r"-?\d[\d,]*\.?\d*", x or "") if t.replace(",", "").strip("-.")]
    na, nb = nums(a), nums(b)
    if na and nb:
        k = min(len(na), len(nb))
        return all(abs(x - y) <= 1e-6 * max(1.0, abs(x), abs(y)) for x, y in zip(na[:k], nb[:k]))
    norm = lambda x: re.sub(r"[\s,\"'`.]+", "", (x or "").lower())  # noqa: E731
    return norm(a) == norm(b)


class MultiroleAgent(Agent):
    name = "multirole"

    def solve(self, task: Task) -> AgentResult:
        cfg = self.config
        cheap = task.llm
        strong = cfg.get("strong_model", "gpt-6.1-terra")
        n_exec = max(1, int(cfg.get("executors", 2)))
        rounds = int(cfg.get("revise_rounds", 1))
        iters = min(int(cfg.get("exec_iters", 40)), task.max_iterations)
        on = lambda k, d="1": str(cfg.get(k, d)) not in ("0", "false", "False")  # noqa: E731
        query_timeout.install(float(cfg.get("query_timeout", 180)))

        trace = Path(task.trace_dir or tempfile.mkdtemp(prefix="multirole_"))
        trace.mkdir(parents=True, exist_ok=True)
        llm = LLM(trace / "llm_calls.jsonl")
        meta: dict = {"cheap": cheap, "strong": strong}
        qtool = QueryDBTool(log_path=trace / "query_tool_calls.jsonl", name="query_db",
                            db_config_path=task.db_config_path, check_load=True)
        executors: list[Executor] = []
        answer, reason = "", "error"
        try:
            question, desc = task.question, task.db_description

            # 1. data map (no LLM)
            t0 = time.time()
            dmap = datamap.build(qtool) if on("datamap") else "(data map disabled)"
            (trace / "datamap.md").write_text(dmap, encoding="utf-8")
            meta["datamap_s"] = round(time.time() - t0, 1)

            # 2. plan (strong)
            plan = "(no plan)"
            if on("plan"):
                msg = llm.chat(strong, [
                    {"role": "system", "content": prompts.PLANNER},
                    {"role": "user", "content": f"QUESTION:\n{question}\n\nDATABASE DESCRIPTION:\n{desc}\n\nDATA MAP:\n{dmap}"}],
                    role="planner")
                plan = (msg.get("content") or "").strip() or plan
            (trace / "plan.md").write_text(plan, encoding="utf-8")

            # 3. executors (cheap), in parallel
            first = (f"QUESTION:\n{question}\n\nDATABASE DESCRIPTION:\n{desc}\n\nDATA MAP:\n{dmap}\n\nPLAN:\n{plan}")
            for k in range(n_exec):
                tag = "AB"[k] if k < 2 else str(k)
                executors.append(Executor(tag, llm, qtool, trace / f"exec_{tag}", cheap, strong,
                                          first + (_VARIANT_B if k == 1 else ""), iters))
            with ThreadPoolExecutor(n_exec) as pool:
                list(pool.map(lambda e: e.run(), executors))
            meta["answers"] = {e.tag: e.answer for e in executors}
            answer, reason = executors[0].answer or "", executors[0].reason or "no_answer"

            # 4. verification / arbitration (strong)
            if on("verify"):
                answer, reason = self._review(llm, strong, question, plan, dmap, executors, rounds, trace, meta)
            else:
                good = [e for e in executors if e.answer]
                if good:
                    answer, reason = good[0].answer, good[0].reason
        except Exception as e:  # noqa: BLE001
            reason = f"agent_crash ({type(e).__name__}): {e}"
            (trace / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            for e in executors:
                e.close()
            try:
                qtool.clean_up()
            except Exception:  # noqa: BLE001
                pass
            meta.update(calls=dict(llm.calls), tokens=dict(llm.tokens), exec_iters={e.tag: e.iters for e in executors})
            (trace / "final.json").write_text(json.dumps({"answer": answer, "reason": reason, **meta}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return AgentResult(answer=answer or "", llm_calls=llm.total_calls, terminate_reason=reason, meta=meta)

    # ------------------------------------------------------------------------------------------
    def _review(self, llm, strong, question, plan, dmap, executors, rounds, trace, meta):
        log = []

        def ask(system, body, role):
            msg = llm.chat(strong, [{"role": "system", "content": system}, {"role": "user", "content": body}], role=role)
            return extract_json(msg.get("content"))

        for rnd in range(rounds + 1):
            a = executors[0]
            b = executors[1] if len(executors) > 1 else None
            if b is not None and a.answer and b.answer and not _same(a.answer, b.answer):
                v = ask(prompts.JUDGE, f"QUESTION:\n{question}\n\nDATA MAP:\n{dmap}\n\n=== ENGINEER A (answer: {a.answer}) ===\n{a.condensed_trace(14000)}"
                        f"\n\n=== ENGINEER B (answer: {b.answer}) ===\n{b.condensed_trace(14000)}", "judge")
                log.append({"round": rnd, "judge": v})
                choice = str(v.get("choice", "")).strip().upper()
                if choice in ("A", "B"):
                    ch = a if choice == "A" else b
                    fin = v.get("final_answer") or ch.answer
                    self._dump(trace, log)
                    return str(fin), f"judge_{choice}"
                fb = v.get("feedback") or "Your answer disagrees with an independent solution; recheck the interpretation, joins and filters."
                other = f" The other engineer got: {b.answer}" 
            else:
                best = a if a.answer else (b if b is not None and b.answer else None)
                if best is None:
                    break
                v = ask(prompts.VERIFIER, f"QUESTION:\n{question}\n\nPLAN:\n{plan}\n\nDATA MAP:\n{dmap}\n\nTRACE:\n{best.condensed_trace()}\n\nANSWER: {best.answer}", "verifier")
                log.append({"round": rnd, "verifier": v})
                if str(v.get("verdict", "ok")).lower() != "revise":
                    self._dump(trace, log)
                    return str(v.get("final_answer") or best.answer), "verified"
                fb, a, other = v.get("feedback") or "; ".join(map(str, v.get("issues", []))), best, ""
            if rnd == rounds:
                break
            a.resume("REVIEW FEEDBACK: " + fb + other)
            executors[0] = a
            meta["revised"] = rnd + 1
        self._dump(trace, log)
        best = executors[0] if executors[0].answer else next((e for e in executors if e.answer), executors[0])
        rejected = bool(log and (log[-1].get("judge", {}).get("choice") == "neither" or
                                 str(log[-1].get("verifier", {}).get("verdict", "")).lower() == "revise"))
        return best.answer or "", ("review_unresolved" if rejected else best.reason) or "no_answer"

    @staticmethod
    def _dump(trace, log):
        (trace / "review.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


Agent_ = MultiroleAgent  # entry point looked up by the runner
