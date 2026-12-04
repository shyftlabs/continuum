"""The in-process metrics collector keeps at most max_samples per list (newest kept)."""

from __future__ import annotations

from unittest.mock import patch

from continuum.observability.metrics import MetricsCollector


def test_each_list_keeps_only_the_newest_samples():
    mc = MetricsCollector(max_samples=3)
    for i in range(10):
        mc.record_latency("op", float(i))
        mc.track_tokens("op", prompt_tokens=i, completion_tokens=0, model="m")
        mc.track_error("op", ValueError(str(i)))
        mc.record_metric("score", float(i))
    assert mc.get_latency_stats()["count"] == 3
    assert mc.get_latency_stats()["min_ms"] == 7.0  # the oldest seven were dropped
    assert mc.get_token_stats()["total_prompt_tokens"] == 7 + 8 + 9
    assert mc.get_error_stats()["total_errors"] == 3
    assert mc.get_summary()["custom"]["score"]["count"] == 3


def test_default_comes_from_settings():
    with patch("continuum.config.settings.metrics_max_samples", 2):
        mc = MetricsCollector()
    for i in range(5):
        mc.record_latency("op", float(i))
    assert mc.get_latency_stats()["count"] == 2


def test_reset_still_clears():
    mc = MetricsCollector(max_samples=5)
    mc.record_latency("op", 1.0)
    mc.reset()
    assert mc.get_latency_stats() == {"count": 0}


def test_switched_off_the_process_wide_collector_keeps_nothing():
    from continuum.observability.metrics import get_metrics_collector

    with patch("continuum.config.settings.metrics_in_process", False):
        mc = get_metrics_collector()
        mc.record_latency("op", 5.0)
        mc.track_tokens("op", prompt_tokens=100, completion_tokens=1, model="m")
        mc.track_error("op", ValueError("x"))
        mc.record_metric("score", 1.0)
        with mc.track_latency("timed"):
            pass
        assert mc.get_latency_stats() == {"count": 0}
        assert mc.get_token_stats()["total_tokens"] == 0
        assert mc.get_error_stats() == {"total_errors": 0}
    # Switched back on, the real process-wide collector is used again.
    assert get_metrics_collector() is not mc


async def test_a_runs_trace_metrics_still_work_with_it_off():
    import time
    from unittest.mock import AsyncMock, MagicMock

    from continuum.agent.base import BaseAgent
    from continuum.agent.config import AgentMemoryConfig
    from continuum.agent.execution.run_finalizer import RunFinalizer
    from continuum.agent.execution.run_lifecycle import RunLifecycle
    from continuum.agent.services.context_service import ContextService
    from continuum.agent.services.session_service import SessionService
    from continuum.agent.types import AgentResponse, ResponseStatus, RunState, TokenUsage
    from continuum.agent.utils.context_utils import create_run_context

    ctx_svc = MagicMock(spec=ContextService)
    ctx_svc.save_run_state = AsyncMock()
    lifecycle = MagicMock(spec=RunLifecycle)
    lifecycle.report_metrics = AsyncMock()
    lifecycle.end_trace = AsyncMock()
    finalizer = RunFinalizer(
        session_service=MagicMock(spec=SessionService),
        context_service=ctx_svc,
        lifecycle=lifecycle,
        session_client=None,
    )
    response = AgentResponse(content="ok", agent_name="a", status=ResponseStatus.SUCCESS)
    response.usage = TokenUsage(prompt_tokens=40, completion_tokens=2, total_tokens=42)
    rs = RunState(run_id="r")
    rs.push_agent("a")
    agent = BaseAgent(name="a", instructions="x", model="m", memory_config=AgentMemoryConfig())
    with patch("continuum.config.settings.metrics_in_process", False):
        await finalizer.finalize(
            agent, create_run_context(run_id="r"), rs, response, 0, None, time.time(), []
        )
    reported = lifecycle.report_metrics.await_args.args[1]
    assert reported.get_token_stats()["total_prompt_tokens"] == 40
