"""Run lifecycle management -- trace creation, ending, error reporting, and metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from continuum.logging import get_logger
from continuum.observability.decorators import observe
from continuum.observability.error_reporter import report_error
from continuum.observability.trace_context import (
    apply_trace_context,
    clear_trace_context,
    get_current_trace_client,
    get_current_trace_id,
    set_trace_context,
    snapshot_trace_context,
    truncate_data,
)

if TYPE_CHECKING:
    from continuum.agent.base import BaseAgent
    from continuum.agent.types import AgentResponse, RunContext, RunState
    from continuum.observability.metrics import MetricsCollector

logger = get_logger(__name__)


class RunLifecycle:
    """Manages the lifecycle of an agent run (trace start/end, metrics)."""

    async def start_trace(
        self,
        agent: BaseAgent,
        context: RunContext,
        run_state: RunState | None,
        input_preview: str = "",
    ) -> bool:
        """Create trace and set trace context for the run.

        Returns True if this call put the run's trace into an empty trace
        context: it CREATED a new trace, or the caller passed ``trace_id=``
        with no trace open around the run. The run then owns that context and
        must restore the caller's when it ends. Returns False when it reused an
        existing parent trace, so a nested run (e.g. a workflow step) does not
        clear the shared trace mid-run. On failure, returns False (nothing to
        tear down).
        """
        owns_trace = False
        try:
            existing_trace_id = get_current_trace_id()
            if existing_trace_id:
                context.trace_id = existing_trace_id
                trace_client = get_current_trace_client()
                if trace_client:
                    context._langfuse_trace = trace_client
                logger.debug("Using existing trace context: %s", existing_trace_id)
            elif context.trace_id:
                # The caller named the trace (trace_id=) and none is open: the
                # run sets it in the task's context, so it must also take it
                # out again, or the next run's own trace_id= is ignored.
                context.trace_context_snapshot = snapshot_trace_context()
                owns_trace = True
            else:
                from continuum.observability import TracingManager

                # Taken only here, where this run creates the trace: workflow
                # steps reuse the parent's RunContext and the branch above, so
                # they never overwrite the owner's snapshot.
                context.trace_context_snapshot = snapshot_trace_context()
                from continuum.observability.data_redaction import redact_for_telemetry

                tracing_manager = TracingManager()
                trace = tracing_manager.create_trace(
                    name=f"agent-run-{agent.name}",
                    user_id=context.user_id,
                    session_id=context.session_id,
                    input=truncate_data(
                        redact_for_telemetry(
                            {"query": input_preview[:500]},
                            policy_store=getattr(agent, "policy_store", None),
                            subject=agent.name,
                            labels=context.data_labels,
                        )
                    ),
                    metadata={
                        "run_id": context.run_id,
                        "agent_name": agent.name,
                        "model": agent.model,
                        "max_turns": context.max_turns,
                    },
                    tags=context.tags + agent.tags,
                )
                if trace:
                    context.trace_id = trace.id
                    context._langfuse_trace = trace.langfuse_trace
                    owns_trace = True

            set_trace_context(
                trace_id=context.trace_id,
                trace_client=getattr(context, "_langfuse_trace", None),
                user_id=context.user_id,
                session_id=context.session_id,
                agent_name=agent.name,
                run_id=context.run_id,
            )

            logger.debug("Trace context set: trace_id=%s (owns=%s)", context.trace_id, owns_trace)

        except Exception as e:
            logger.warning("Failed to set trace context: %s", e)

        return owns_trace

    async def end_trace(
        self,
        agent: BaseAgent,
        context: RunContext,
        response: AgentResponse,
        owns_trace: bool = True,
    ) -> None:
        """Update trace with final output and restore the caller's trace context.

        Only the run that owns the trace updates its final output and puts back
        the trace context it found (``restore_caller_context``). A nested run
        (owns_trace=False) leaves the shared parent trace intact so
        sibling/subsequent steps stay grouped under it.

        The restore happens here, outside the ``trace_run_end`` span: a span
        puts back the context it was opened in when it closes, so a change made
        inside it was undone, and every later run in the same task joined this
        trace.
        """
        if not owns_trace:
            return
        try:
            await self._finish_trace(agent, context, response)
        finally:
            self.restore_caller_context(context)

    @staticmethod
    def restore_caller_context(context: RunContext) -> None:
        """Put back the trace context from before this run created its trace.

        The run's trace id goes away, but the caller's ambient values (user_id,
        session_id set with ``set_trace_context``) survive, so a later
        ``llm_client.chat()`` in the same task still finds its session. With no
        snapshot (the run never created a trace) the context is cleared.
        Safe to call more than once: the snapshot is kept, not consumed.
        """
        snapshot = context.trace_context_snapshot
        if snapshot is None:
            clear_trace_context()
        else:
            apply_trace_context(snapshot)
        logger.debug("Trace context restored after trace_id=%s", context.trace_id)

    @observe(name="trace_run_end", capture_output=False)
    async def _finish_trace(
        self,
        agent: BaseAgent,
        context: RunContext,
        response: AgentResponse,
    ) -> None:
        try:
            trace = getattr(context, "_langfuse_trace", None)
            if trace:
                try:
                    from continuum.observability.data_redaction import redact_for_telemetry

                    trace.update(
                        output=truncate_data(
                            redact_for_telemetry(
                                {
                                    "response": response.content[:1000]
                                    if response.content
                                    else None,
                                    "status": response.status.value,
                                },
                                policy_store=getattr(agent, "policy_store", None),
                                subject=agent.name,
                                labels=context.data_labels,
                            )
                        ),
                        metadata={
                            "run_id": context.run_id,
                            "agent_name": agent.name,
                            "status": response.status.value,
                            "turn_count": response.turn_count,
                            "latency_ms": response.latency_ms,
                            "agents_used": response.agents_used,
                            "handoff_chain": response.handoff_chain,
                            "usage": response.usage.to_dict() if response.usage else {},
                        },
                    )
                except Exception as e:
                    logger.debug("Failed to update trace: %s", e)

        except Exception as e:
            logger.warning("Failed to trace run end: %s", e)

    async def report_error(
        self,
        agent: BaseAgent,
        context: RunContext,
        error: Exception,
        run_state: RunState | None = None,
        owns_trace: bool = True,
    ) -> None:
        """Report the error, then (owner only) restore the caller's trace context
        outside the ``trace_run_error`` span, for the reason given in
        ``end_trace``."""
        try:
            await self._report_error(agent, context, error, run_state, owns_trace)
        finally:
            if owns_trace:
                self.restore_caller_context(context)

    @observe(name="trace_run_error", capture_output=False)
    async def _report_error(
        self,
        agent: BaseAgent,
        context: RunContext,
        error: Exception,
        run_state: RunState | None = None,
        owns_trace: bool = True,
    ) -> None:
        """Report error to trace (``report_error`` restores the context).

        The error is always attached to the current trace (as an event when a
        trace already exists, via ``context.trace_id``) so a failing workflow
        step surfaces on the request trace instead of spawning an orphan
        ``error-*`` trace. Only the run that owns the trace marks the whole
        trace ERROR.
        """
        try:
            error_metadata: dict[str, Any] = {
                "run_id": context.run_id,
                "agent_name": agent.name,
                "error_type": type(error).__name__,
                "error_message": str(error)[:500],
                "session_id": context.session_id,
                "user_id": context.user_id,
            }

            if run_state:
                error_metadata.update(
                    {
                        "current_turn": run_state.turn_count,
                        "agent_stack": run_state.agent_stack,
                        "handoff_chain": [h.get("to_agent") for h in run_state.handoff_chain],
                        "status": run_state.status.value if run_state.status else "unknown",
                    }
                )

            if agent.tools:
                error_metadata["available_tools"] = [
                    t.function.name
                    if hasattr(t, "function")
                    else t.get("function", {}).get("name", "")
                    for t in agent.tools[:10]
                ]

            report_error(
                error,
                context="agent_run",
                trace_id=context.trace_id,
                user_id=context.user_id,
                session_id=context.session_id,
                metadata=error_metadata,
            )

            # Only the trace owner marks the whole trace ERROR and tears it
            # down. A nested run leaves the shared parent trace intact (its
            # failure is already recorded as the event above) so the workflow's
            # remaining steps and the owner's teardown stay correct.
            if owns_trace:
                trace = getattr(context, "_langfuse_trace", None)
                if trace:
                    try:
                        trace.update(
                            output={"error": str(error)[:500]},
                            level="ERROR",
                            status_message=str(error)[:200],
                        )
                    except Exception:
                        pass

        except Exception as e:
            logger.warning("Failed to trace run error: %s", e)

    @observe(name="report_metrics", capture_output=False)
    async def report_metrics(
        self,
        context: RunContext,
        metrics: MetricsCollector,
    ) -> None:
        """Report collected metrics to the Langfuse trace."""
        try:
            trace = getattr(context, "_langfuse_trace", None)
            if trace:
                metrics.report_to_trace(trace)
                logger.debug("Metrics reported to trace: %s", context.trace_id)
        except Exception as e:
            logger.warning("Failed to report metrics to trace: %s", e)
