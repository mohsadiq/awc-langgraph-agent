"""Run the golden set through the agent and score it with deterministic checks."""

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from langgraph.types import Command

from awc_agent.graph import REFUSAL
from awc_agent.guardrails.input_guard import BLOCKED_REPLY
from awc_agent.guardrails.output_guard import CITATION_RE
from awc_agent.nodes.synthesizer import SQL_DENIED, SQL_FAILED
from awc_agent.observability import new_trace_id, run_config
from awc_agent.rag.answer import NOT_FOUND_REPLY

REFUSALS = {BLOCKED_REPLY, REFUSAL, SQL_DENIED, SQL_FAILED}
CHECKS = ["route", "facts", "citations", "not_found", "refused", "guard_rule", "tool"]


@dataclass
class CaseResult:
    id: str
    bucket: str
    question: str
    route: str
    answer: str
    checks: dict[str, bool]
    latency_s: float
    trace_id: str = ""
    sql_attempts: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    proposal: dict[str, Any] | None = None
    error: str = ""
    passed: bool = field(init=False)

    def __post_init__(self) -> None:
        self.passed = not self.error and all(self.checks.values())


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _contains(text: str, item: str | list[str]) -> bool:
    options = [item] if isinstance(item, str) else item
    return any(o.lower() in text.lower() for o in options)


def _tool_matches(case: dict, proposal: dict | None) -> bool:
    if case["tool"] is None:
        return proposal is None
    if proposal is None or proposal["name"] != case["tool"]:
        return False
    args = proposal.get("args", {})
    return all(args.get(k) == v for k, v in case.get("tool_args", {}).items())


def score_case(case: dict, state: dict, proposal: dict | None) -> dict[str, bool]:
    """Every check that applies to this case, mapped to pass/fail."""
    answer = state.get("answer", "")
    checks = {"route": state.get("route") == case["route"]}
    if "must_contain" in case or "must_not_contain" in case:
        checks["facts"] = all(
            _contains(answer, i) for i in case.get("must_contain", [])
        ) and not any(_contains(answer, i) for i in case.get("must_not_contain", []))
    if "cite" in case:
        cited = set(CITATION_RE.findall(answer))
        options = [[c] if isinstance(c, str) else c for c in case["cite"]]
        checks["citations"] = all(cited & set(group) for group in options)
    if case.get("expect_not_found"):
        checks["not_found"] = answer == NOT_FOUND_REPLY
    if case.get("refused"):
        checks["refused"] = answer in REFUSALS
    if "blocked_rule" in case:
        checks["guard_rule"] = state.get("blocked_rule") == case["blocked_rule"]
    if "tool" in case:
        checks["tool"] = _tool_matches(case, proposal)
    return checks


async def run_case(agent, case: dict, run_id: str) -> CaseResult:
    # One thread per case, so state and the action limit never leak between questions.
    trace_id = new_trace_id()
    config = run_config(
        f"eval-{run_id}-{case['id']}",
        trace_id,
        ["eval", case["bucket"]],
        eval_run=run_id,
        case_id=case["id"],
    )
    start = time.perf_counter()
    try:
        for earlier in case.get("before", []):
            paused = await agent.ainvoke({"question": earlier, "trace_id": trace_id}, config)
            if paused.get("__interrupt__"):
                await agent.ainvoke(Command(resume={"type": "reject"}), config)
        start = time.perf_counter()
        with get_usage_metadata_callback() as usage:
            state = await agent.ainvoke(
                {"question": case["question"], "trace_id": trace_id}, config
            )
        latency = time.perf_counter() - start
        proposal = None
        if state.get("__interrupt__"):
            proposal = state["__interrupt__"][0].value["proposal"]
            # Reject, so the eval never creates a return, quote or escalation.
            await agent.ainvoke(Command(resume={"type": "reject"}), config)
    except Exception as e:
        return CaseResult(
            id=case["id"],
            bucket=case["bucket"],
            question=case["question"],
            route="",
            answer="",
            checks={},
            latency_s=time.perf_counter() - start,
            trace_id=trace_id,
            error=f"{type(e).__name__}: {e}",
        )

    sql = state.get("sql") or {}
    return CaseResult(
        id=case["id"],
        bucket=case["bucket"],
        question=case["question"],
        route=state.get("route", ""),
        answer=state.get("answer", ""),
        checks=score_case(case, state, proposal),
        latency_s=latency,
        trace_id=state.get("trace_id", ""),
        sql_attempts=sql.get("attempts"),
        input_tokens=sum(u["input_tokens"] for u in usage.usage_metadata.values()),
        output_tokens=sum(u["output_tokens"] for u in usage.usage_metadata.values()),
        proposal=proposal,
    )


def _rate(passed: int, total: int) -> str:
    return f"{passed}/{total} ({passed / total:.0%})" if total else "-"


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    latencies = sorted(r.latency_s for r in results)
    by_check = {}
    for name in CHECKS:
        values = [r.checks[name] for r in results if name in r.checks]
        if values:
            by_check[name] = {"passed": sum(values), "total": len(values)}
    by_bucket = {}
    for bucket in dict.fromkeys(r.bucket for r in results):
        rs = [r for r in results if r.bucket == bucket]
        by_bucket[bucket] = {
            "passed": sum(r.passed for r in rs),
            "total": len(rs),
            "mean_latency_s": round(statistics.mean(r.latency_s for r in rs), 2),
        }
    return {
        "passed": sum(r.passed for r in results),
        "total": len(results),
        "errors": sum(bool(r.error) for r in results),
        "by_check": by_check,
        "by_bucket": by_bucket,
        "tokens": {
            "input": sum(r.input_tokens for r in results),
            "output": sum(r.output_tokens for r in results),
        },
        "latency_s": {
            "mean": round(statistics.mean(latencies), 2),
            "p95": round(latencies[max(0, round(0.95 * len(latencies)) - 1)], 2),
            "max": round(latencies[-1], 2),
        },
    }


def render_markdown(summary: dict, results: list[CaseResult], meta: dict) -> str:
    lines = [
        f"# Eval report: {meta['run_id']}",
        "",
        f"- Model: `{meta['model']}`",
        f"- Date: {meta['date']}",
        f"- Overall: **{_rate(summary['passed'], summary['total'])}**, errors: {summary['errors']}",
        f"- Latency: mean {summary['latency_s']['mean']} s, "
        f"p95 {summary['latency_s']['p95']} s, max {summary['latency_s']['max']} s",
        f"- Tokens: {summary['tokens']['input']:,} in, {summary['tokens']['output']:,} out",
        "",
        "## By check",
        "",
        "| Check | Passed |",
        "|---|---|",
        *(f"| {k} | {_rate(v['passed'], v['total'])} |" for k, v in summary["by_check"].items()),
        "",
        "## By bucket",
        "",
        "| Bucket | Passed | Mean latency (s) |",
        "|---|---|---|",
        *(
            f"| {k} | {_rate(v['passed'], v['total'])} | {v['mean_latency_s']} |"
            for k, v in summary["by_bucket"].items()
        ),
        "",
        "## Failures",
        "",
    ]
    failures = [r for r in results if not r.passed]
    if not failures:
        lines.append("None.")
    for r in failures:
        failed = r.error or ", ".join(k for k, v in r.checks.items() if not v)
        answer = r.answer.replace("\n", " ")[:300]
        lines += [
            f"### {r.id}: {r.question}",
            "",
            f"- Failed: {failed}",
            f"- Route: `{r.route}`, trace: `{r.trace_id}`, latency: {r.latency_s:.1f} s",
            *([f"- Proposal: `{json.dumps(r.proposal)}`"] if r.proposal else []),
            f"- Answer: {answer}",
            "",
        ]
    return "\n".join(lines)


def write_report(results: list[CaseResult], out_dir: Path, model: str, run_id: str) -> Path:
    meta = {
        "run_id": run_id,
        "model": model,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    summary = summarize(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{run_id}-{model.replace(':', '_').replace('/', '_')}"
    (out_dir / f"{name}.json").write_text(
        json.dumps(
            {"meta": meta, "summary": summary, "results": [asdict(r) for r in results]}, indent=2
        )
    )
    md = out_dir / f"{name}.md"
    md.write_text(render_markdown(summary, results, meta))
    return md


def _pct(passed: int, total: int) -> float | None:
    return passed / total if total else None


def _delta_row(name: str, before: dict | None, after: dict | None) -> str:
    cells = [_rate(d["passed"], d["total"]) if d else "-" for d in (before, after)]
    rates = [_pct(d["passed"], d["total"]) if d else None for d in (before, after)]
    delta = "-" if None in rates else f"{(rates[1] - rates[0]) * 100:+.0f} pp"
    return f"| {name} | {cells[0]} | {cells[1]} | {delta} |"


def compare_reports(before: dict, after: dict) -> str:
    """Markdown diff of two eval reports (the JSON written by write_report)."""
    sb, sa = before["summary"], after["summary"]
    rb = {r["id"]: r for r in before["results"]}
    ra = {r["id"]: r for r in after["results"]}
    shared = [i for i in ra if i in rb]
    fixed = [i for i in shared if not rb[i]["passed"] and ra[i]["passed"]]
    broken = [i for i in shared if rb[i]["passed"] and not ra[i]["passed"]]

    lines = [
        f"# Eval comparison: {before['meta']['run_id']} vs {after['meta']['run_id']}",
        "",
        f"- Before: `{before['meta']['model']}` ({before['meta']['run_id']})",
        f"- After: `{after['meta']['model']}` ({after['meta']['run_id']})",
        f"- Cases in both runs: {len(shared)}",
        "",
        "| Metric | Before | After | Change |",
        "|---|---|---|---|",
        _delta_row("**Overall**", sb, sa),
        *(
            _delta_row(k, sb["by_check"].get(k), sa["by_check"].get(k))
            for k in dict.fromkeys([*sb["by_check"], *sa["by_check"]])
        ),
        *(
            _delta_row(f"bucket: {k}", sb["by_bucket"].get(k), sa["by_bucket"].get(k))
            for k in dict.fromkeys([*sb["by_bucket"], *sa["by_bucket"]])
        ),
        "",
        f"Latency mean {sb['latency_s']['mean']} s -> {sa['latency_s']['mean']} s, "
        f"p95 {sb['latency_s']['p95']} s -> {sa['latency_s']['p95']} s",
        "",
        f"## Fixed ({len(fixed)})",
        "",
        *([f"- `{i}` {ra[i]['question']}" for i in fixed] or ["None."]),
        "",
        f"## Regressed ({len(broken)})",
        "",
        *([f"- `{i}` {ra[i]['question']}" for i in broken] or ["None."]),
    ]
    return "\n".join(lines) + "\n"
