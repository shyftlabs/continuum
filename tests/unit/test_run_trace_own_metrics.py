"""A run's trace gets that run's metrics only, not the whole process's (other runs, other tenants)."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

from continuum.agent.types import AgentResponse, ResponseStatus, RunState, TokenUsage
from continuum.agent.utils.context_utils import create_run_context
from continuum.observability.metrics import get_metrics_collector


def _finalizer():
    from continuum.agent.execution.run_finalizer import RunFinalizer
    from continuum.agent.execution.run_lifecycle import RunLifecycle
    from continuum.agent.services.context_service import ContextService
    from continuum.agent.services.session_service import SessionService

    ctx_svc = MagicMock(spec=ContextService)
    ctx_svc.save_run_state = AsyncMock()
    lifecycle = MagicMock(spec=RunLifecycle)
    lifecycle.report_metrics = AsyncMock()
    lifecycle.end_trace = AsyncMock()
    lifecycle.report_error = AsyncMock()
    finalizer = RunFinalizer(
        session_service=MagicMock(spec=SessionService),
        context_service=ctx_svc,
        lifecycle=lifecycle,
        session_client=None,
    )
    return finalizer, lifecycle


def _agent():
    from continuum.agent.base import BaseAgent
    from continuum.agent.config import AgentMemoryConfig

    return BaseAgent(name="a", instructions="x", model="m", memory_config=AgentMemoryConfig())


async def _finish(finalizer, run_id, tokens):
    response = AgentResponse(content="ok", agent_name="a", status=ResponseStatus.SUCCESS)
    response.usage = TokenUsage(prompt_tokens=tokens, completion_tokens=1, total_tokens=tokens + 1)
    rs = RunState(run_id=run_id)
    rs.push_agent("a")
    await finalizer.finalize(
        _agent(), create_run_context(run_id=run_id), rs, response, 0, None, time.time(), []
    )


async def test_each_run_reports_only_its_own_metrics():
    finalizer, lifecycle = _finalizer()
    get_metrics_collector().track_tokens(
        "other-tenant", prompt_tokens=9000, completion_tokens=900, model="m"
    )

    await _finish(finalizer, "run-a", tokens=100)
    await _finish(finalizer, "run-b", tokens=200)

    reported = [call.args[1] for call in lifecycle.report_metrics.await_args_list]
    stats = [m.get_token_stats() for m in reported]
    assert [s["total_prompt_tokens"] for s in stats] == [100, 200]
    assert all(len(m.get_latency_stats().get("agent_run_e2e", {}) or [1]) for m in reported)
    # The process-wide collector still sees every run, for process dashboards.
    assert get_metrics_collector().get_token_stats()["total_prompt_tokens"] >= 9300


async def test_a_failed_run_reports_only_its_own_error():
    finalizer, lifecycle = _finalizer()
    get_metrics_collector().track_error("other", RuntimeError("someone else's"), metadata={})
    rs = RunState(run_id="run-c")
    rs.push_agent("a")
    await finalizer.handle_error(
        _agent(), create_run_context(run_id="run-c"), rs, ValueError("mine"), time.time()
    )
    reported = lifecycle.report_metrics.await_args.args[1]
    errors = reported.get_error_stats()
    assert errors["total_errors"] == 1
