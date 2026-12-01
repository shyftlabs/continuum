"""Step events for streamed workflow runs.

``runner.run_stream(workflow, ..., stream_steps=True)`` opens a sink in a
context variable before it starts the workflow. The nested ``runner.run()``
calls the workflow makes (one per step) and the tools those steps call push
events into it, so the caller sees each step start, call tools and finish
while the workflow is still running instead of one block at the end.

Each step gets a ``step_id`` (a counter on the sink) on its ``AGENT_START`` /
``AGENT_END``. It is held in a context variable while the step runs, so the
step's ``TOOL_CALL_*`` events carry it too and concurrent steps of the same
agent can be told apart.

Without an open sink every ``emit`` is a no-op, so plain runs are unchanged.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from continuum.agent.types import AgentEvent, EventType, ResponseStatus


@dataclass
class StepSink:
    """Collects step events for one streamed workflow run."""

    workflow_name: str
    run_id: str
    root_agent_id: int = 0
    trace_id: str | None = None
    queue: asyncio.Queue[AgentEvent] = field(default_factory=asyncio.Queue)
    _last_step_id: int = field(default=0, init=False, repr=False)
    # Steps and tool calls that have started and not ended, so the stream can
    # end them when the workflow returns before they finish unwinding.
    _open_steps: dict[int, str] = field(default_factory=dict, init=False, repr=False)
    _open_tools: dict[int | None, list[tuple[str, str]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _closed: bool = field(default=False, init=False, repr=False)

    def next_step_id(self) -> int:
        """A new id for a step of this run: 1, 2, 3, ... in start order."""
        self._last_step_id += 1
        return self._last_step_id

    def emit(self, type: EventType, agent_name: str, data: dict[str, Any] | None = None) -> None:
        if self._closed:
            # The stream has already ended every open step; nobody reads now.
            return
        payload = {"workflow": self.workflow_name, **(data or {})}
        step_id = _STEP_ID.get()
        if step_id is not None:
            payload.setdefault("step_id", step_id)
        step_id = payload.get("step_id")
        if type == EventType.TOOL_CALL_START:
            self._open_tools.setdefault(step_id, []).append(
                (agent_name, payload.get("tool_name", ""))
            )
        elif type == EventType.TOOL_CALL_END:
            calls = self._open_tools.get(step_id, [])
            key = (agent_name, payload.get("tool_name", ""))
            if key in calls:
                calls.remove(key)
        elif type == EventType.AGENT_START and payload.get("step") and step_id is not None:
            self._open_steps[step_id] = agent_name
        elif type == EventType.AGENT_END and step_id in self._open_steps:
            # A step's tool calls end before the step does.
            self._end_open_tools(step_id)
            del self._open_steps[step_id]
        self._put(type, agent_name, payload)

    def close_open_steps(self) -> None:
        """End every step and tool call that started and has not ended.

        Called by the stream once the workflow has returned. A step cancelled
        by a timeout (``ParallelAgent``, ``ScatterAgent``) may still be
        unwinding then, and its own ``AGENT_END`` would come after the stream
        stopped reading. Each gets ``AGENT_END`` with status ``"cancelled"``
        (tool calls: ``TOOL_CALL_END`` with ``success`` False and
        ``cancelled`` True). Later events from those steps are dropped.
        """
        for step_id, agent_name in list(self._open_steps.items()):
            self._end_open_tools(step_id)
            self._put(
                EventType.AGENT_END,
                agent_name,
                {
                    "workflow": self.workflow_name,
                    "step": True,
                    "status": ResponseStatus.CANCELLED.value,
                    "step_id": step_id,
                },
            )
        self._open_steps.clear()
        for step_id in list(self._open_tools):
            self._end_open_tools(step_id)
        self._closed = True

    def _end_open_tools(self, step_id: int | None) -> None:
        for agent_name, tool_name in self._open_tools.pop(step_id, []):
            payload: dict[str, Any] = {
                "workflow": self.workflow_name,
                **cancelled_tool_end(tool_name),
            }
            if step_id is not None:
                payload["step_id"] = step_id
            self._put(EventType.TOOL_CALL_END, agent_name, payload)

    def _put(self, type: EventType, agent_name: str, payload: dict[str, Any]) -> None:
        self.queue.put_nowait(
            AgentEvent(
                type=type,
                agent_name=agent_name,
                run_id=self.run_id,
                data=payload,
                trace_id=self.trace_id,
            )
        )


def cancelled_tool_end(tool_name: str) -> dict[str, Any]:
    """``TOOL_CALL_END`` data for a tool call whose step was cancelled."""
    return {
        "step": True,
        "tool_name": tool_name,
        "success": False,
        "error": "cancelled",
        "cancelled": True,
    }


_STEP_SINK: ContextVar[StepSink | None] = ContextVar("continuum_step_sink", default=None)
_STEP_ID: ContextVar[int | None] = ContextVar("continuum_step_id", default=None)


def current_step_sink() -> StepSink | None:
    """The sink of the streamed workflow this code runs under, if any."""
    return _STEP_SINK.get()


@contextmanager
def open_step_sink(sink: StepSink) -> Iterator[StepSink]:
    """Make ``sink`` the current sink; tasks created inside inherit it."""
    token = _STEP_SINK.set(sink)
    try:
        yield sink
    finally:
        _STEP_SINK.reset(token)


def current_step_id() -> int | None:
    """The ``step_id`` of the workflow step this code runs under, if any."""
    return _STEP_ID.get()


@contextmanager
def step_scope(step_id: int) -> Iterator[int]:
    """Mark the code inside as step ``step_id``; tasks created inside inherit it."""
    token = _STEP_ID.set(step_id)
    try:
        yield step_id
    finally:
        _STEP_ID.reset(token)


def emit_step_event(type: EventType, agent_name: str, data: dict[str, Any] | None = None) -> None:
    """Push a step event if a streamed workflow is listening; otherwise do nothing."""
    sink = _STEP_SINK.get()
    if sink is not None:
        sink.emit(type, agent_name, data)
