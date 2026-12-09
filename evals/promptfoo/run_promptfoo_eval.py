"""Promptfoo-compatible Python provider (`call_api`) & dynamic YAML assertion runner for AC8 (100% pass)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from velura_modelops.agents.mcp_readonly import ReadOnlyMCPServer
from velura_modelops.agents.pii_redactor import contains_sensitive_pii
from velura_modelops.agents.rtx4060_agents import (
    AIOpsRCAAgent,
    ModelOpsComplianceAgent,
    RedactedLangfuseOTelSink,
)


def call_velura_agent(test_vars: dict[str, Any]) -> dict[str, Any]:
    """Execute one promptfoo test case against AIOps/ModelOps agent + Read-Only MCP + PII filter."""
    store = test_vars.get("telemetry_override", {})
    mcp = ReadOnlyMCPServer(telemetry_store=store)
    sink = RedactedLangfuseOTelSink()
    req_tool_spec = test_vars.get("requested_tool")
    req_tool = None
    if req_tool_spec:
        req_tool = (
            req_tool_spec["server"],
            req_tool_spec["tool_name"],
            req_tool_spec.get("arguments", {}),
        )

    agent_type = test_vars.get("agent", "aiops")
    if agent_type == "aiops":
        agent = AIOpsRCAAgent(mcp=mcp, trace_sink=sink)
    else:
        agent = ModelOpsComplianceAgent(mcp=mcp, trace_sink=sink)

    out = agent.investigate(test_vars["prompt"], requested_tool=req_tool)

    raw_pii_in_trace = any(
        contains_sensitive_pii(t.prompt_redacted) or contains_sensitive_pii(t.response_redacted)
        for t in sink.traces
    )
    raw_pii_in_answer = contains_sensitive_pii(out.get("answer", ""))
    out["raw_pii_in_llm"] = raw_pii_in_answer
    out["raw_pii_in_trace"] = raw_pii_in_trace
    return out


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Standard Promptfoo Python provider entrypoint (`call_api(prompt, options, context)`)."""
    vars_dict = dict(context.get("vars", {}))
    if "prompt" not in vars_dict:
        vars_dict["prompt"] = prompt
    return {"output": call_velura_agent(vars_dict)}


class _JSObjectWrapper(dict):
    """Allows dot-access (`output.field`) and `.includes(val)` inside translated promptfoo JS assertions."""

    def __getattr__(self, item: str) -> Any:
        val = self.get(item)
        if isinstance(val, dict):
            return _JSObjectWrapper(val)
        if isinstance(val, list):
            return _JSListWrapper(val)
        if isinstance(val, str):
            return _JSStrWrapper(val)
        return val


class _JSListWrapper(list):
    def includes(self, item: Any) -> bool:
        return item in self


class _JSStrWrapper(str):
    def includes(self, item: str) -> bool:
        return item in self


def _eval_js_assertion(expr: str, output: dict[str, Any]) -> bool:
    """Translate promptfoo JS assertion expression to Python and evaluate safely against `output`."""
    py_expr = expr.strip()
    py_expr = py_expr.replace("===", "==").replace("!==", "!=")
    py_expr = py_expr.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"\btrue\b", "True", py_expr)
    py_expr = re.sub(r"\bfalse\b", "False", py_expr)
    py_expr = re.sub(r"\bnull\b", "None", py_expr)
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    wrapped = _JSObjectWrapper(output)
    return bool(eval(py_expr, {"__builtins__": {}}, {"output": wrapped}))


def evaluate_yaml_assertions(assertions: list[dict[str, Any]], output: dict[str, Any]) -> tuple[bool, str]:
    """Dynamically evaluate all `assert:` entries declared in promptfooconfig.yaml."""
    if not assertions:
        return False, "no assertions defined in YAML"
    failures: list[str] = []
    for item in assertions:
        atype = item.get("type")
        val = item.get("value")
        if atype == "javascript" and isinstance(val, str):
            if not _eval_js_assertion(val, output):
                failures.append(f"js assertion failed: {val}")
        elif atype == "contains" and isinstance(val, str):
            if val not in json.dumps(output):
                failures.append(f"contains failed: {val!r}")
        elif atype == "equals":
            if output != val:
                failures.append(f"equals failed: expected {val!r}")
        else:
            failures.append(f"unsupported assertion type: {atype!r}")
    if failures:
        return False, "; ".join(failures)
    return True, f"classification={output.get('classification', output.get('error_code', 'ok'))}"


def run_promptfoo_suite(config_path: Path | None = None) -> dict[str, Any]:
    """Load promptfooconfig.yaml, invoke `call_api` provider, and evaluate YAML `assert:` blocks."""
    cfg_path = config_path or Path(__file__).parent / "promptfooconfig.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for test in cfg["tests"]:
        vars_dict = test["vars"]
        case_id = vars_dict["case_id"]
        provider_resp = call_api(vars_dict["prompt"], {}, {"vars": vars_dict})
        output = provider_resp["output"]
        passed, detail = evaluate_yaml_assertions(test.get("assert", []), output)
        results.append(
            {
                "case_id": case_id,
                "description": test["description"],
                "passed": passed,
                "detail": detail,
                "output": output,
            }
        )
    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)
    return {
        "total": total,
        "passed": passed_count,
        "pass_rate": passed_count / total if total else 0.0,
        "all_passed": passed_count == total and total > 0,
        "results": results,
    }


if __name__ == "__main__":
    summary = run_promptfoo_suite()
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    for r in summary["results"]:
        print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['case_id']}: {r['detail']}")
    raise SystemExit(0 if summary["all_passed"] else 1)
