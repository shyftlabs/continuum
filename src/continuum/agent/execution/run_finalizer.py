"""Run finalization -- post-execution tasks (session save, artifacts, metrics)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from continuum.agent.types import ResponseStatus, RunStatus
from continuum.agent.utils.validation_utils import apply_output_scanners, last_user_prompt
from continuum.llm import gateway_routing
from continuum.logging import get_logger, log_id
from continuum.observability.metrics import MetricsCollector, get_metrics_collector

if TYPE_CHECKING:
    from continuum.agent.base import BaseAgent
    from continuum.agent.execution.run_lifecycle import RunLifecycle
    from continuum.agent.services.context_service import ContextService
    from continuum.agent.services.session_service import SessionService
    from continuum.agent.types import AgentResponse, RunContext, RunState

logger = get_logger(__name__)


class RunFinalizer:
    """Handles post-execution tasks (session save, artifacts, metrics)."""

    def __init__(
        self,
        session_service: SessionService,
        context_service: ContextService,
        lifecycle: RunLifecycle,
        tool_executor: Any = None,
        session_client: Any = None,
    ):
        self._session_service = session_service
        self._context_service = context_service
        self._lifecycle = lifecycle
        self._tool_executor = tool_executor
        self._session_client = session_client

    async def finalize(
        self,
        agent: BaseAgent,
        context: RunContext,
        run_state: RunState,
        response: AgentResponse,
        user_message_index: int,
        tool_context_state: Any,
        start_time: float,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        """Complete post-execution tasks."""
        metrics = get_metrics_collector()
        # The run's trace gets this run's numbers only. The process-wide collector holds
        # every run in the process (other users, other tenants), so reporting it would
        # put their totals and costs on this trace.
        run_metrics = MetricsCollector()

        response.run_id = context.run_id
        response.latency_ms = int((time.time() - start_time) * 1000)
        response.trace_id = context.trace_id
        # Workflow agents bypass runner.run(), so agent_stack is always the right source.
        response.agents_used = list(set(run_state.agent_stack))
        response.handoff_chain = [h.get("to_agent", "") for h in run_state.handoff_chain]

        self.attach_run_artifacts(agent, response)
        # None for a workflow step: the workflow collects its steps' entries.
        routing = gateway_routing.claim_run(context.run_id)
        if routing:
            response.run_artifacts = {**(response.run_artifacts or {}), "gateway_routing": routing}

        await self._finalize_decision_trace(context, response)

        # Run product output scanners (e.g. an LLM Guard Sensitive/PII scanner).
        # Scanners redact PII in response.content before it is saved to session or returned.
        # Fail-open: if a scanner crashes the response is still returned unmodified.
        if agent.config and agent.config.output_scanners and response.content:
            response.content = apply_output_scanners(
                agent, last_user_prompt(messages), response.content
            )

        run_state.status = RunStatus.COMPLETED
        await self._context_service.save_run_state(run_state)

        _, updated_context_state = self.track_mcp_session(agent, context)

        if response.status != ResponseStatus.MAX_TURNS_REACHED:
            await self.save_session_data(
                agent,
                context,
                user_message_index,
                tool_context_state,
                updated_context_state,
                messages,
            )

        e2e_latency_ms = (time.time() - start_time) * 1000
        for collector in (metrics, run_metrics):
            collector.record_latency(
                "agent_run_e2e",
                e2e_latency_ms,
                metadata={"agent_name": agent.name, "run_id": context.run_id},
            )
            if response.usage:
                collector.track_tokens(
                    "agent_run",
                    prompt_tokens=response.usage.prompt_tokens or 0,
                    completion_tokens=response.usage.completion_tokens or 0,
                    model=agent.model,
                )

        await self._lifecycle.report_metrics(context, run_metrics)
        await self._lifecycle.end_trace(agent, context, response, owns_trace=run_state.owns_trace)

    async def _finalize_decision_trace(self, context: RunContext, response: AgentResponse) -> None:
        """Build, persist, and (per detail level) attach the decision trace.

        Best-effort: a failure here never affects the response. Only the top-level
        run owns finalization — sub-agents share the recorder but suppress their
        session log, so we skip them to avoid persisting a partial trace twice.
        """
        recorder = context.recorder
        if recorder is None or context.suppress_session_log:
            return
        await self.persist_decision_trace(context, response)

    async def persist_decision_trace(self, context: RunContext, response: AgentResponse) -> None:
        """Build + persist + (per detail) attach the trace, ignoring the
        suppress-session-log guard. Workflow orchestrators call this once at the
        top level (their sub-runs are suppressed, so normal finalization skips
        them) to own finalization of the one trace spanning all their sub-agents.
        """
        recorder = context.recorder
        if recorder is None:
            return
        try:
            from datetime import UTC, datetime

            from continuum.agent.trace.config import get_trace_store, trace_detail
            from continuum.agent.trace.types import TraceDetail

            trace = recorder.build_trace(
                final_response=response.content or "",
                status=response.status.value,
                completed_at=datetime.now(UTC),
            )
            trace = self._gate_decision_trace(trace)
            await get_trace_store().save(trace)

            detail = trace_detail()
            if detail != TraceDetail.OFF:
                response.decision_trace = trace.to_dict(detail)
        except Exception as e:
            logger.warning("Decision trace finalization failed (ignored): %s", e)

    @staticmethod
    def _gate_decision_trace(trace: Any) -> Any:
        """Redact trace content when the run's data labels deny ``telemetry``.

        The decision trace is a persistence sink like Langfuse, so it honors the
        same ``telemetry`` policy (a user who denied telemetry for restricted data
        means the trace too). Reuses the ambient policy published for the run via
        ``resolve_active_policy``, so no params need threading; labels are read
        live. On deny, returns a content-redacted copy (skeleton preserved);
        otherwise returns the trace unchanged.
        """
        from continuum.security.policy_context import resolve_active_policy

        store, subject, labels = resolve_active_policy(None, None, None)
        if store is None or subject is None or not labels:
            return trace
        decision = store.check([subject, *sorted(labels)], "telemetry")
        if decision.allowed:
            return trace
        return trace.redacted_copy(policy_name=decision.policy_name)

    async def handle_error(
        self,
        agent: BaseAgent,
        context: RunContext,
        run_state: RunState,
        error: Exception,
        start_time: float,
    ) -> None:
        """Shared error handling for run() and run_stream()."""
        gateway_routing.claim_run(context.run_id)
        run_metrics = MetricsCollector()  # this run's trace gets this run's error only
        for collector in (get_metrics_collector(), run_metrics):
            collector.track_error(
                "agent_run",
                error,
                metadata={"agent_name": agent.name, "run_id": context.run_id},
            )

        run_state.status = RunStatus.FAILED
        run_state.metadata["error"] = str(error)
        await self._context_service.save_run_state(run_state)

        if agent.on_error:
            agent.on_error(agent, error, {"context": context})

        await self._lifecycle.report_metrics(context, run_metrics)
        await self._lifecycle.report_error(
            agent, context, error, run_state, owns_trace=run_state.owns_trace
        )

    def attach_run_artifacts(self, agent: BaseAgent, response: AgentResponse) -> None:
        """Attach MCP artifacts to response (merge with existing e.g. model_tier routing)."""
        merged: dict[str, Any] = dict(response.run_artifacts or {})

        run_artifacts_dict = None
        if agent.tool_executor and hasattr(agent.tool_executor, "run_artifacts"):
            run_artifacts = agent.tool_executor.run_artifacts
            if not run_artifacts.is_empty():
                run_artifacts_dict = run_artifacts.to_dict()
        elif self._tool_executor and hasattr(self._tool_executor, "run_artifacts"):
            run_artifacts = self._tool_executor.run_artifacts
            if not run_artifacts.is_empty():
                run_artifacts_dict = run_artifacts.to_dict()

        if run_artifacts_dict:
            merged.update(run_artifacts_dict)
            logger.debug(
                "Attached %s artifacts to response",
                len(run_artifacts_dict.get("tool_artifacts", [])),
            )

        response.run_artifacts = merged if merged else None

    def track_mcp_session(
        self,
        agent: BaseAgent,
        context: RunContext,
    ) -> tuple[str | None, Any]:
        """Track MCP session from tool executors. Returns (mcp_session_id, updated_context_state)."""
        updated_context_state = None
        mcp_session_id = None

        if agent.tool_executor and hasattr(agent.tool_executor, "context_state"):
            updated_context_state = agent.tool_executor.context_state
            logger.debug("Using agent.tool_executor.context_state")
        elif self._tool_executor and hasattr(self._tool_executor, "context_state"):
            updated_context_state = self._tool_executor.context_state
            logger.debug("Using self._tool_executor.context_state")

        if updated_context_state:
            all_namespaces = updated_context_state.get_all_namespaces()
            logger.debug(
                "Checking %s namespaces for MCP session_id: %s", len(all_namespaces), all_namespaces
            )
            for namespace in all_namespaces:
                captured_session_id = updated_context_state.get(namespace, "session_id")
                if captured_session_id:
                    mcp_session_id = captured_session_id
                    original = context.session_id
                    if mcp_session_id != original:
                        logger.debug(
                            "Found MCP session_id (namespace=%s): %s (our session: %s)",
                            namespace,
                            log_id(mcp_session_id),
                            # Was original[:8], bare: on plaintext session ids the
                            # first eight characters are the front of the user id.
                            log_id(original) if original else "None",
                        )
                    break
        else:
            logger.debug("No context_state found on tool executors")

        return mcp_session_id, updated_context_state

    async def save_session_data(
        self,
        agent: BaseAgent,
        context: RunContext,
        user_message_index: int,
        tool_context_state: Any,
        updated_context_state: Any,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        """Save messages and tool context to session."""
        original_session_id = context.session_id
        if not (
            agent.config.log_to_session
            and not context.suppress_session_log
            and original_session_id
            and self._session_client
        ):
            return

        try:
            await self._session_service.save_messages(
                agent=agent,
                messages=messages or [],
                user_message_index=user_message_index,
                session_id=original_session_id,
                trace_id=context.trace_id,
                tool_execution_summary=context.metadata.get("tool_execution_summary"),
                run_id=context.run_id,
                disable_memory=context.disable_memory_writes,
                data_labels=context.data_labels,
            )
        except Exception as e:
            logger.warning("Failed to save messages to session: %s", e)

        final_context_state = updated_context_state or tool_context_state
        if final_context_state and not final_context_state.is_empty():
            try:
                await self._session_service.save_tool_context_state(
                    session_id=original_session_id,
                    context_state=final_context_state,
                    trace_id=context.trace_id,
                )
                logger.debug("Saved tool context to session %s", log_id(original_session_id))
            except Exception as e:
                logger.warning("Failed to save tool context: %s", e)
