"""
Async-Safe Trace Context - Foundation for observability tracing.

Provides async-safe context propagation using contextvars for:
- Trace ID propagation
- Span hierarchy management
- User/session context
- Automatic parent-child span relationships

This replaces global mutable state with async-safe context variables
that work correctly with concurrent async operations.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, TypeVar

from continuum.logging import get_logger

if TYPE_CHECKING:
    from langfuse.client import StatefulSpanClient, StatefulTraceClient

logger = get_logger(__name__)

# Type variable for generic return types
T = TypeVar("T")

# =============================================================================
# Context Variables (Async-Safe)
# =============================================================================

# Current trace context
_trace_id: ContextVar[str | None] = ContextVar("observability_trace_id", default=None)
_trace_client: ContextVar[StatefulTraceClient | None] = ContextVar(
    "observability_trace_client", default=None
)

# Current span context (for parent-child relationships)
_span_id: ContextVar[str | None] = ContextVar("observability_span_id", default=None)
_span_client: ContextVar[StatefulSpanClient | None] = ContextVar(
    "observability_span_client", default=None
)

# User/session context
_user_id: ContextVar[str | None] = ContextVar("observability_user_id", default=None)
_session_id: ContextVar[str | None] = ContextVar("observability_session_id", default=None)

# Agent context
_agent_name: ContextVar[str | None] = ContextVar("observability_agent_name", default=None)
_run_id: ContextVar[str | None] = ContextVar("observability_run_id", default=None)

# Sampling control
_sampling_enabled: ContextVar[bool] = ContextVar("observability_sampling", default=True)

# Maximum size for trace data (bytes)
MAX_TRACE_DATA_SIZE = 10 * 1024  # 10KB


# =============================================================================
# Context Token for Restoration
# =============================================================================


@dataclass
class TraceContextToken:
    """Token for restoring previous trace context."""

    trace_id_token: Token[str | None]
    trace_client_token: Token[StatefulTraceClient | None]
    span_id_token: Token[str | None]
    span_client_token: Token[StatefulSpanClient | None]
    user_id_token: Token[str | None]
    session_id_token: Token[str | None]
    agent_name_token: Token[str | None]
    run_id_token: Token[str | None]


# =============================================================================
# Context Getters
# =============================================================================


def get_current_trace_id() -> str | None:
    """Get current trace ID (async-safe)."""
    return _trace_id.get()


def get_current_trace_client() -> StatefulTraceClient | None:
    """Get current Langfuse trace client (async-safe)."""
    return _trace_client.get()


def get_current_span_id() -> str | None:
    """Get current span ID (async-safe)."""
    return _span_id.get()


def get_current_span_client() -> StatefulSpanClient | None:
    """Get current Langfuse span client (async-safe)."""
    return _span_client.get()


def get_current_user_id() -> str | None:
    """Get current user ID (async-safe)."""
    return _user_id.get()


def get_current_session_id() -> str | None:
    """Get current session ID (async-safe)."""
    return _session_id.get()


def get_current_agent_name() -> str | None:
    """Get current agent name (async-safe)."""
    return _agent_name.get()


def get_current_run_id() -> str | None:
    """Get current run ID (async-safe)."""
    return _run_id.get()


def is_sampling_enabled() -> bool:
    """Check if sampling is enabled for current context."""
    return _sampling_enabled.get()


def get_parent_observation_id() -> str | None:
    """
    Get the parent observation ID for creating child spans.

    Returns span_id if in a span context, otherwise trace_id.
    """
    span_id = _span_id.get()
    if span_id:
        return span_id
    return _trace_id.get()


def get_parent_client() -> StatefulSpanClient | StatefulTraceClient | None:
    """
    Get the parent client for creating child spans.

    Returns span client if in a span context, otherwise trace client.
    """
    span_client = _span_client.get()
    if span_client:
        return span_client
    return _trace_client.get()


# =============================================================================
# Context Setters
# =============================================================================


def set_trace_context(
    trace_id: str | None = None,
    trace_client: StatefulTraceClient | None = None,
    span_id: str | None = None,
    span_client: StatefulSpanClient | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    agent_name: str | None = None,
    run_id: str | None = None,
) -> TraceContextToken:
    """
    Set trace context values and return token for restoration.

    This is async-safe and works correctly with concurrent operations.

    Args:
        trace_id: Trace ID for observability
        trace_client: Provider trace client
        span_id: Current span ID
        span_client: Provider span client
        user_id: User identifier
        session_id: Session identifier
        agent_name: Current agent name
        run_id: Current run ID

    Returns:
        Token that can be used to restore previous context
    """
    tokens = TraceContextToken(
        trace_id_token=_trace_id.set(trace_id)
        if trace_id is not None
        else _trace_id.set(_trace_id.get()),
        trace_client_token=_trace_client.set(trace_client)
        if trace_client is not None
        else _trace_client.set(_trace_client.get()),
        span_id_token=_span_id.set(span_id)
        if span_id is not None
        else _span_id.set(_span_id.get()),
        span_client_token=_span_client.set(span_client)
        if span_client is not None
        else _span_client.set(_span_client.get()),
        user_id_token=_user_id.set(user_id)
        if user_id is not None
        else _user_id.set(_user_id.get()),
        session_id_token=_session_id.set(session_id)
        if session_id is not None
        else _session_id.set(_session_id.get()),
        agent_name_token=_agent_name.set(agent_name)
        if agent_name is not None
        else _agent_name.set(_agent_name.get()),
        run_id_token=_run_id.set(run_id) if run_id is not None else _run_id.set(_run_id.get()),
    )
    return tokens


def restore_trace_context(token: TraceContextToken) -> None:
    """Restore previous trace context from token."""
    _trace_id.reset(token.trace_id_token)
    _trace_client.reset(token.trace_client_token)
    _span_id.reset(token.span_id_token)
    _span_client.reset(token.span_client_token)
    _user_id.reset(token.user_id_token)
    _session_id.reset(token.session_id_token)
    _agent_name.reset(token.agent_name_token)
    _run_id.reset(token.run_id_token)


def clear_trace_context() -> None:
    """Clear all trace context values."""
    _trace_id.set(None)
    _trace_client.set(None)
    _span_id.set(None)
    _span_client.set(None)
    _user_id.set(None)
    _session_id.set(None)
    _agent_name.set(None)
    _run_id.set(None)


def snapshot_trace_context() -> dict[str, Any]:
    """Return the current trace context values, for ``apply_trace_context``.

    Unlike a ``TraceContextToken`` this holds plain values, so it can be put
    back from a different context (a token only resets in the context that
    made it).
    """
    return {
        "trace_id": _trace_id.get(),
        "trace_client": _trace_client.get(),
        "span_id": _span_id.get(),
        "span_client": _span_client.get(),
        "user_id": _user_id.get(),
        "session_id": _session_id.get(),
        "agent_name": _agent_name.get(),
        "run_id": _run_id.get(),
    }


def apply_trace_context(snapshot: dict[str, Any]) -> None:
    """Set every trace context value from ``snapshot_trace_context()`` output.

    Missing keys are set to None, so ``apply_trace_context({})`` is the same as
    ``clear_trace_context()``.
    """
    _trace_id.set(snapshot.get("trace_id"))
    _trace_client.set(snapshot.get("trace_client"))
    _span_id.set(snapshot.get("span_id"))
    _span_client.set(snapshot.get("span_client"))
    _user_id.set(snapshot.get("user_id"))
    _session_id.set(snapshot.get("session_id"))
    _agent_name.set(snapshot.get("agent_name"))
    _run_id.set(snapshot.get("run_id"))


def set_sampling_enabled(enabled: bool) -> Token[bool]:
    """Set sampling enabled state."""
    return _sampling_enabled.set(enabled)


# =============================================================================
# Context Managers
# =============================================================================


class TraceScope:
    """
    Context manager for trace scope.

    Automatically sets up trace context and restores on exit.

    Example:
        ```python
        with TraceScope(trace_id="trace-123", user_id="user-456") as ctx:
            # All operations in this scope will use this trace context
            await some_operation()
        # Context automatically restored
        ```
    """

    def __init__(
        self,
        trace_id: str | None = None,
        trace_client: StatefulTraceClient | None = None,
        span_id: str | None = None,
        span_client: StatefulSpanClient | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        run_id: str | None = None,
    ):
        self._trace_id = trace_id
        self._trace_client = trace_client
        self._span_id = span_id
        self._span_client = span_client
        self._user_id = user_id
        self._session_id = session_id
        self._agent_name = agent_name
        self._run_id = run_id
        self._token: TraceContextToken | None = None

    def __enter__(self) -> TraceScope:
        self._token = set_trace_context(
            trace_id=self._trace_id,
            trace_client=self._trace_client,
            span_id=self._span_id,
            span_client=self._span_client,
            user_id=self._user_id,
            session_id=self._session_id,
            agent_name=self._agent_name,
            run_id=self._run_id,
        )
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._token:
            restore_trace_context(self._token)

    async def __aenter__(self) -> TraceScope:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


class SpanScope:
    """
    Context manager for creating a child span.

    Automatically creates a span as child of current context and updates context.

    Example:
        ```python
        async with SpanScope("session.add_message", input={"content": msg}) as span:
            result = await do_work()
            span.set_output(result)
        ```
    """

    def __init__(
        self,
        name: str,
        *,
        input: Any | None = None,
        metadata: dict[str, Any] | None = None,
        level: str = "DEFAULT",
        as_type: str = "span",
    ):
        self.name = name
        self.input = input
        self.metadata = metadata or {}
        self.level = level
        # "generation" records a model call: Langfuse prices it from model + usage.
        self.as_type = as_type
        # Whether the observation was actually created as a generation; a backend
        # that has no generations gets a plain span and plain end() fields.
        self._is_generation = False
        self._token: TraceContextToken | None = None
        self._span_client: StatefulSpanClient | None = None
        self._span_id: str | None = None
        self._start_time: float = 0
        self._output: Any = None
        self._error: str | None = None
        self._model: str | None = None
        self._usage: dict[str, int] | None = None
        self._cache_usage: dict[str, int] = {}
        self._completion_start: datetime | None = None

    def _create_span(self) -> None:
        """Create the span using provider manager or parent client."""
        import uuid

        parent = get_parent_client()
        self._span_id = str(uuid.uuid4())
        self._start_time = time.time()

        try:
            # Truncate input if too large, then apply label-aware redaction
            # (ambient run policy). SpanScope is the single chokepoint every span
            # passes through — @observe, tool calls, workflow stages, executor —
            # so redacting here covers them all uniformly. mask_secrets=False:
            # span payloads are arbitrary structured data (a deny -> placeholder;
            # otherwise pass through, so token-usage fields aren't masked).
            from continuum.observability.data_redaction import redact_for_telemetry

            truncated_input = redact_for_telemetry(truncate_data(self.input), mask_secrets=False)

            # If we have a parent client, use it directly
            if parent is not None:
                create = parent.span
                if self.as_type == "generation" and hasattr(parent, "generation"):
                    create = parent.generation
                    self._is_generation = True
                self._span_client = create(
                    id=self._span_id,
                    name=self.name,
                    input=truncated_input,
                    metadata=self.metadata,
                    level=self.level,
                )

                # Update context with new span
                self._token = set_trace_context(
                    span_id=self._span_id,
                    span_client=self._span_client,
                )
            else:
                # No parent client, use ProviderManager
                # CRITICAL: Spans require a parent trace. Never create a trace here.
                from continuum.observability.provider_manager import get_provider_manager
                from continuum.observability.providers.base import ProviderCapabilities

                manager = get_provider_manager()
                trace_id = get_current_trace_id()

                if not trace_id:
                    # No trace context exists - cannot create span without parent trace
                    # This is expected for operations that happen before trace creation
                    # (e.g., session creation in API layer, initial setup)
                    logger.debug(
                        "Skipping span '%s' - no trace context exists yet. This is normal for operations that occur before trace creation.",
                        self.name,
                    )
                    self._span_client = None
                    return

                if manager.is_enabled:
                    parent_obs_id = get_parent_observation_id()

                    # Create span via provider manager (under existing trace)
                    # Providers without generations (e.g. a custom TRACE + SPAN
                    # provider) keep getting the call as a span, as before.
                    self._is_generation = self.as_type == "generation" and (
                        manager.supports_feature(ProviderCapabilities.GENERATION)
                    )
                    create_obs = manager.generation if self._is_generation else manager.span
                    span_result = create_obs(
                        trace_id=trace_id,
                        parent_observation_id=parent_obs_id,
                        name=self.name,
                        input=truncated_input,
                        metadata=self.metadata,
                        level=self.level,
                    )

                    # Store the result (may be a provider client or None)
                    self._span_client = span_result

                    # Update context if we got a client back
                    if span_result is not None:
                        self._token = set_trace_context(
                            span_id=self._span_id,
                            span_client=span_result,
                        )
                        logger.debug(
                            "Created span '%s' under trace %s (parent_obs_id=%s)",
                            self.name,
                            trace_id,
                            parent_obs_id,
                        )
                    else:
                        logger.debug(
                            "No provider created span '%s' (may be disabled or not sampled)",
                            self.name,
                        )
                else:
                    logger.debug("Provider manager not enabled, skipping span '%s'", self.name)

        except Exception as e:
            logger.warning("Failed to create span '%s': %s", self.name, e)

    def _end_span(self, error: Exception | None = None) -> None:
        """End the span."""
        if self._span_client is None:
            # Restore previous context even if no client
            if self._token:
                restore_trace_context(self._token)
            return

        try:
            latency_ms = (time.time() - self._start_time) * 1000

            # Truncate output if too large
            truncated_output = truncate_data(self._output)

            fields: dict[str, Any] = {
                "output": truncated_output,
                "metadata": {**self.metadata, "latency_ms": round(latency_ms, 2)},
                "level": "ERROR" if error else self.level,
                "status_message": str(error) if error else None,
            }
            # The plain span fields, kept for a backend whose end() takes no
            # generation fields (see below).
            plain_fields = {**fields, "metadata": dict(fields["metadata"])}
            if self._is_generation:
                # Model and token counts let Langfuse price the call; the first
                # output time gives time-to-first-token for streamed calls.
                if self._usage:
                    # Langfuse v3 reads usage_details; a v2 server ignores it and
                    # reads only usage (then estimates tokens from the truncated
                    # input instead). Send both.
                    # usage_details splits the prompt-cache tokens out of input,
                    # so each is priced at its own rate. A v2 server has no such
                    # split: usage keeps the whole prompt as input.
                    fields["usage_details"] = _usage_details(self._usage, self._cache_usage)
                    fields["usage"] = {**self._usage, "unit": "TOKENS"}
                    if self._model:
                        fields["model"] = self._model
                elif self._model:
                    # No usage (stream closed early, or a provider that does not
                    # report it): a model without usage makes a v2 server estimate
                    # tokens from the truncated input and store a wrong cost, so
                    # the model goes in metadata instead.
                    fields["metadata"]["model"] = self._model
                if self._completion_start:
                    fields["completion_start_time"] = self._completion_start

            # Try to call end() on the client (works for Langfuse clients)
            if hasattr(self._span_client, "end"):
                close = self._span_client.end
            # If it doesn't have end(), it might be a different provider type
            # Try to update it if it has an update method
            elif hasattr(self._span_client, "update"):
                close = self._span_client.update
            else:
                close = None
            if close is not None:
                try:
                    close(**fields)
                except TypeError:
                    # A custom backend that declares generations but whose end()
                    # takes only span fields: end it as a span rather than
                    # leaving it open.
                    if fields.keys() == plain_fields.keys():
                        raise
                    close(**plain_fields)

        except Exception as e:
            logger.warning("Failed to end span '%s': %s", self.name, e)

        # Restore previous context
        if self._token:
            restore_trace_context(self._token)

    def set_output(self, output: Any) -> None:
        """Set span output (label-aware redaction applied — see _create_span)."""
        try:
            from continuum.observability.data_redaction import redact_for_telemetry

            self._output = redact_for_telemetry(output, mask_secrets=False)
        except Exception:
            # Fail safe: never let a redaction error leak raw output to telemetry.
            self._output = {"_redacted": "redaction error"}

    def set_generation(self, *, model: str | None = None, usage: Any | None = None) -> None:
        """Record the model and token usage of a model call (generation only).

        ``usage`` is anything with prompt_tokens / completion_tokens / total_tokens.
        """
        if model:
            self._model = model
        if usage is not None:
            prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion = int(getattr(usage, "completion_tokens", 0) or 0)
            total = int(getattr(usage, "total_tokens", 0) or 0) or prompt + completion
            if prompt or completion:
                self._usage = {"input": prompt, "output": completion, "total": total}
                # Prompt-cache tokens (part of prompt_tokens) are priced apart.
                cache_read = _token_count(getattr(usage, "cache_read_tokens", 0))
                cache_write = _token_count(getattr(usage, "cache_write_tokens", 0))
                self._cache_usage = {}
                if cache_read:
                    self._cache_usage["input_cache_read"] = cache_read
                if cache_write:
                    self._cache_usage["input_cache_creation"] = cache_write

    def mark_first_output(self) -> None:
        """Note when a streamed call produced its first output (once)."""
        if self._completion_start is None:
            self._completion_start = datetime.now(UTC)

    def set_error(self, error: str) -> None:
        """Set span error."""
        self._error = error

    def add_metadata(self, key: str, value: Any) -> None:
        """Add metadata to span."""
        self.metadata[key] = value

    def __enter__(self) -> SpanScope:
        self._create_span()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._end_span(self._span_error(exc_type, exc_val))

    async def __aenter__(self) -> SpanScope:
        self._create_span()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._end_span(self._span_error(exc_type, exc_val))

    @staticmethod
    def _span_error(exc_type: Any, exc_val: Any) -> Any:
        """The exception to flag this span with — or None.

        An EXPECTED access-control denial (``PolicyDeniedError`` — a data-label
        gate) is propagating by design, not failing: the span is NOT marked
        ERROR for it (it flushes at its normal/declared level, e.g. the WARNING
        set by the observe decorator). Every other exception marks the span
        ERROR as before.
        """
        if not exc_type:
            return None
        from continuum.exceptions import PolicyDeniedError

        if isinstance(exc_val, PolicyDeniedError):
            return None
        return exc_val


# =============================================================================
# Utility Functions
# =============================================================================


def _token_count(value: Any) -> int:
    """A token count: a non-negative int, else 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _usage_details(usage: dict[str, int], cache: dict[str, int]) -> dict[str, int]:
    """Langfuse usage_details: input without the cached prompt tokens, plus those apart.

    The cache keys are the ones Langfuse prices prompt-cache tokens by
    (``input_cache_read``, ``input_cache_creation``).
    """
    if not cache:
        return dict(usage)
    details = {**usage, "input": max(0, usage["input"] - sum(cache.values()))}
    details.update(cache)
    return details


def truncate_data(data: Any, max_size: int = MAX_TRACE_DATA_SIZE) -> Any:
    """
    Truncate data to fit within size limits for Langfuse.

    Args:
        data: Data to truncate
        max_size: Maximum size in bytes

    Returns:
        Truncated data
    """
    if data is None:
        return None

    import json

    try:
        # Convert to JSON string to measure size
        json_str = json.dumps(data, default=str)

        if len(json_str) <= max_size:
            # Return what was MEASURED, not the original. `default=str` renders
            # anything json cannot encode as a short repr, so a live object
            # measures ~50 bytes and clears the limit — while the object itself
            # goes on to be expanded by the backend's serializer, which walks
            # __dict__ recursively (93 KB from one ToolExecutor, then OOMKill).
            # Round-tripping returns the flattened form the check actually
            # validated, so nothing reaches telemetry that was never weighed.
            # Note this normalises as JSON does: tuples become lists, non-string
            # dict keys become strings — which is what the wire carries anyway.
            return json.loads(json_str)

        # Truncate string representation
        truncated = json_str[: max_size - 50]  # Leave room for truncation message
        return {
            "_truncated": True,
            "_original_size": len(json_str),
            "preview": truncated + "...[TRUNCATED]",
        }

    except (TypeError, ValueError):
        # Can't serialize, return string representation
        str_data = str(data)
        if len(str_data) <= max_size:
            return str_data
        return str_data[: max_size - 20] + "...[TRUNCATED]"


def get_trace_metadata() -> dict[str, Any]:
    """
    Get current trace metadata for Langfuse calls.

    Returns metadata dict with all current context values.
    """
    return {
        "trace_id": get_current_trace_id(),
        "parent_observation_id": get_parent_observation_id(),
        "user_id": get_current_user_id(),
        "session_id": get_current_session_id(),
        "agent_name": get_current_agent_name(),
        "run_id": get_current_run_id(),
    }


def build_langfuse_metadata(
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build metadata dict for Langfuse operations.

    Combines current context with extra metadata.
    """
    metadata = get_trace_metadata()
    if extra:
        metadata.update(extra)
    return {k: v for k, v in metadata.items() if v is not None}


# =============================================================================
# Decorator for Automatic Span Creation
# =============================================================================


def traced_operation(
    name: str | None = None,
    *,
    capture_input: bool = True,
    capture_output: bool = True,
    level: str = "DEFAULT",
):
    """
    Decorator for automatic span creation around operations.

    Args:
        name: Span name (defaults to function name)
        capture_input: Whether to capture function arguments
        capture_output: Whether to capture return value
        level: Span level (DEFAULT, DEBUG, WARNING, ERROR)

    Example:
        ```python
        @traced_operation("memory.search")
        async def search_memories(query: str, limit: int):
            return await mem0.search(query, limit=limit)
        ```
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        operation_name = name or f"{func.__module__}.{func.__name__}"

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> T:
            # Build input
            input_data = None
            if capture_input:
                input_data = {
                    "args": str(args)[:500],
                    "kwargs": {k: str(v)[:200] for k, v in kwargs.items()},
                }

            async with SpanScope(operation_name, input=input_data, level=level) as span:
                result = await func(*args, **kwargs)
                if capture_output:
                    span.set_output(result)
                return result

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> T:
            # Build input
            input_data = None
            if capture_input:
                input_data = {
                    "args": str(args)[:500],
                    "kwargs": {k: str(v)[:200] for k, v in kwargs.items()},
                }

            with SpanScope(operation_name, input=input_data, level=level) as span:
                result = func(*args, **kwargs)
                if capture_output:
                    span.set_output(result)
                return result

        import asyncio

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
