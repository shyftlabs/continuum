"""
Progressive Context Management - Advanced dynamic context compression.

Provides intelligent context management with:
- Proactive summarization when approaching context limits
- Async summarization for scalability
- Fallback to truncation on failure
- Full observability and metrics
- Multi-agent workflow support
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from continuum.config import settings
from continuum.llm.client import LLMClient
from continuum.llm.context_window import (
    ContextWindowManager,
    TruncationStrategy,
    get_context_window_manager,
)
from continuum.llm.types import ChatMessage
from continuum.logging import get_logger, log_id
from continuum.observability.metrics import get_metrics_collector
from continuum.observability.trace_context import SpanScope, get_current_run_id, truncate_data

logger = get_logger(__name__)

# Message fields that make up a summary cache key.
_KEY_FIELDS = ("role", "content", "tool_calls", "tool_call_id", "name")

# A reused summary and the messages kept after it must fit under this share of
# the compression threshold. Fitting just under the threshold left no room for
# the next tool step of the same turn, which then summarized the reused summary.
_REUSE_BUDGET_RATIO = 0.75


class _SummaryStatus:
    """Set by _summarize_with_status for the _compress_summarize call around it."""

    __slots__ = ("used_fallback",)

    def __init__(self) -> None:
        self.used_fallback = False


# Lets _compress_summarize go through _summarize_messages (which subclasses and
# tests override) and still learn whether the text fallback was used.
_summary_status: ContextVar[_SummaryStatus | None] = ContextVar(
    "continuum_summary_status", default=None
)


# After a summary call fails with reuse on, the same older history (or, within
# the same run, one that starts with it, as in the next tool step) gets the text
# fallback without a new call for this long. Its fallback is not cached, so
# without this every tool step of a turn waited out the summarizer again during
# an outage. Another run that starts with the same messages is not covered.
_FAILED_SUMMARY_TTL_SECONDS = 60.0


def _reuse_budget(config: ContextManagementConfig, threshold_tokens: int) -> dict[str, int]:
    """``threshold_tokens=`` for _compress_summarize, only when summary reuse is on.

    A subclass that overrides _compress_summarize with the older
    ``(messages, model, config)`` signature keeps working with reuse off (the
    default): passing the keyword always made it raise TypeError, which the
    callers catch and answer with truncation, so summarization was lost.
    """
    if config.summary_reuse_messages > 0:
        return {"threshold_tokens": threshold_tokens}
    return {}


def _key_part(value: Any) -> bytes:
    """One newline-terminated line of canonical JSON for the summary cache key."""
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, default=str) + "\n").encode()


def _carries_tool_io(msg: dict[str, Any]) -> bool:
    """True if the message is part of a tool call/result exchange.

    Recognises both formats: OpenAI (``role == "tool"`` results, assistant
    ``tool_calls``) and Anthropic (``tool_use`` / ``tool_result`` blocks inside
    a ``content`` list). The summarize cut point must not land on such a
    message, or a ``tool_use`` could be summarized away from its matching
    ``tool_result`` (or vice versa) — which the provider rejects with a 400.
    """
    if msg.get("role") == "tool":
        return True
    if msg.get("tool_calls"):
        return True
    content = msg.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result"):
                return True
    return False


class CompressionStrategy(str, Enum):
    """Strategy for compressing context when approaching limits."""

    # Summarize older messages, keep recent intact
    SUMMARIZE_OLD = "summarize_old"

    # Truncate oldest messages (fallback)
    TRUNCATE_OLDEST = "truncate_oldest"

    # Smart: Try summarization, fallback to truncation
    SMART = "smart"


@dataclass
class ContextManagementConfig:
    """Configuration for context management."""

    # Enable/disable
    enabled: bool = field(default_factory=lambda: settings.context_management_enabled)

    # Thresholds
    compression_threshold: float = field(
        default_factory=lambda: settings.context_compression_threshold
    )  # 0.0-1.0

    # Summarization settings
    summarization_model: str = field(default_factory=lambda: settings.context_summarization_model)
    summarization_temperature: float = field(
        default_factory=lambda: settings.context_summarization_temperature
    )
    summarization_timeout: int = field(
        default_factory=lambda: settings.context_summarization_timeout
    )
    summarization_max_retries: int = field(
        default_factory=lambda: settings.context_summarization_max_retries
    )
    # max_tokens for the summary call. None = the normal LLM default
    # (DEFAULT_LLM_MAX_TOKENS): on a reasoning model hidden reasoning counts
    # against the cap, and a small one cuts the summary mid-sentence. The
    # prompt asks for a concise summary; this is a guard, not the length control.
    summarization_max_tokens: int | None = None

    # Compression settings
    keep_recent_messages: int = field(default_factory=lambda: settings.context_keep_recent_messages)
    compression_strategy: CompressionStrategy = CompressionStrategy.SMART

    # Caching
    enable_caching: bool = field(default_factory=lambda: settings.context_enable_caching)
    cache_ttl_seconds: int = field(default_factory=lambda: settings.context_cache_ttl_seconds)
    # Reuse the summary cached for an earlier turn and keep the messages added
    # since word for word, until there are more than this many of them; then
    # summarize the whole older history afresh. Saves a summary call on most
    # turns, but the model sees those messages verbatim. Only when the result
    # fits under three quarters of the compression threshold. 0 (default) = off, summarize every
    # turn the older history changes. Needs enable_caching.
    summary_reuse_messages: int = field(
        default_factory=lambda: settings.context_summary_reuse_messages
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "compression_threshold": self.compression_threshold,
            "summarization_model": self.summarization_model,
            "summarization_temperature": self.summarization_temperature,
            "summarization_timeout": self.summarization_timeout,
            "summarization_max_retries": self.summarization_max_retries,
            "summarization_max_tokens": self.summarization_max_tokens,
            "keep_recent_messages": self.keep_recent_messages,
            "compression_strategy": self.compression_strategy.value,
            "enable_caching": self.enable_caching,
            "cache_ttl_seconds": self.cache_ttl_seconds,
            "summary_reuse_messages": self.summary_reuse_messages,
        }


# The running agent's context settings, published by the executor and by
# run_stream for the duration of the run so the compression pass in
# LLMClient.chat()/chat_stream() follows that agent's config rather than the
# process-wide manager's. Same ambient pattern as
# continuum.security.policy_context.
_active_context_config: ContextVar[ContextManagementConfig | None] = ContextVar(
    "continuum_active_context_config", default=None
)


def get_active_context_config() -> ContextManagementConfig | None:
    """The context settings of the agent currently executing, if one published them."""
    return _active_context_config.get()


def set_active_context_config(
    config: ContextManagementConfig | None,
) -> Token[ContextManagementConfig | None]:
    """Publish ``config`` as the active context settings; returns the token for
    :func:`reset_active_context_config`. For use with try/finally where a context
    manager does not fit (a streaming generator)."""
    return _active_context_config.set(config)


def reset_active_context_config(token: Token[ContextManagementConfig | None]) -> None:
    """Restore the previous active context settings."""
    _active_context_config.reset(token)


@contextmanager
def use_context_config(config: ContextManagementConfig | None) -> Iterator[None]:
    """Publish ``config`` as the active context settings for the enclosed block.

    ``None`` publishes nothing new: calls inside fall back to the process-wide
    manager's config, as before.
    """
    token = set_active_context_config(config)
    try:
        yield
    finally:
        reset_active_context_config(token)


def agent_context_config(agent: Any) -> ContextManagementConfig | None:
    """The agent's own ``ContextManagementConfig``, or None when it sets none."""
    agent_config = getattr(agent, "config", None)
    return getattr(agent_config, "context_management", None) if agent_config else None


@dataclass
class CompressionResult:
    """Result of context compression operation."""

    original_token_count: int
    compressed_token_count: int
    messages_before: int
    messages_after: int
    was_compressed: bool
    strategy_used: str
    compression_ratio: float
    latency_ms: float
    summarization_used: bool = False
    truncation_used: bool = False
    cache_hit: bool = False
    summary_reused: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "original_token_count": self.original_token_count,
            "compressed_token_count": self.compressed_token_count,
            "messages_before": self.messages_before,
            "messages_after": self.messages_after,
            "was_compressed": self.was_compressed,
            "strategy_used": self.strategy_used,
            "compression_ratio": round(self.compression_ratio, 3),
            "latency_ms": round(self.latency_ms, 2),
            "summarization_used": self.summarization_used,
            "truncation_used": self.truncation_used,
            "cache_hit": self.cache_hit,
            "summary_reused": self.summary_reused,
        }


class SummaryCache:
    """Simple in-memory LRU cache for summaries with bounded size."""

    # Default max cache entries to prevent unbounded memory growth
    DEFAULT_MAX_SIZE = 128

    def __init__(self, ttl_seconds: int = 3600, max_size: int = DEFAULT_MAX_SIZE):
        self._cache: dict[str, tuple[list[dict[str, Any]], float]] = {}
        # Keys of older histories whose summary call failed: (time, run id).
        self._failed: dict[str, tuple[float, str | None]] = {}
        self._lock = threading.Lock()
        self._ttl = ttl_seconds
        self._max_size = max_size

    def _generate_key(self, messages: list[dict[str, Any]], namespace: str = "") -> str:
        """Generate cache key from messages and the settings that shaped the summary."""
        # Create hash of message content (excluding timestamps/metadata).
        # Non-security cache key for summary dedup only — no trust boundary.
        # It is logged through log_id(), not sliced: an unkeyed digest of the
        # conversation is a confirmation oracle -- anyone with log access who
        # suspects a conversation can hash their guess and compare -- and eight
        # characters of it gave them 32 bits to compare against. The keyed
        # pseudonym still lets a cache hit be matched to its store.
        # Uses sha256 (not md5) so static analysis never flags a weak-hash finding here.
        # Each message is hashed whole: keying on a prefix let two conversations
        # that start alike (a shared template, a pasted document) share a summary.
        # Each part is one line of canonical JSON (JSON escapes newlines inside
        # strings), so message boundaries are unambiguous, and
        # tool_calls / tool_call_id / name are included so the same text with a
        # different tool exchange is a different key. The namespace keeps agents
        # with different summarization settings apart.
        digest = hashlib.sha256(_key_part(namespace))
        for msg in messages:
            digest.update(_key_part({f: msg.get(f) for f in _KEY_FIELDS}))
        return digest.hexdigest()

    def _prefix_keys(self, messages: list[dict[str, Any]], namespace: str = "") -> list[str]:
        """Keys of ``messages[:1]``, ``messages[:2]``, ... — each equal to ``_generate_key``."""
        digest = hashlib.sha256(_key_part(namespace))
        keys = []
        for msg in messages:
            digest.update(_key_part({f: msg.get(f) for f in _KEY_FIELDS}))
            keys.append(digest.copy().hexdigest())
        return keys

    def get_longest_prefix(
        self, messages: list[dict[str, Any]], namespace: str = ""
    ) -> tuple[int, list[dict[str, Any]]] | None:
        """The summary cached for the longest proper prefix of ``messages``.

        Returns ``(n, summary)`` where the summary covers ``messages[:n]``, or
        None. In a chat the older part grows by a few messages a turn, so the
        previous turn's summary is usually here.
        """
        keys = self._prefix_keys(messages[:-1], namespace)
        now = time.time()
        with self._lock:
            for n in range(len(keys), 0, -1):
                entry = self._cache.get(keys[n - 1])
                if entry is not None and now - entry[1] < self._ttl:
                    self._cache[keys[n - 1]] = (entry[0], now)
                    return n, entry[0]
        return None

    def mark_failed(self, messages: list[dict[str, Any]], namespace: str = "") -> None:
        """Record that summarizing ``messages`` just failed (see failed_recently)."""
        key = self._generate_key(messages, namespace)
        now = time.time()
        with self._lock:
            self._failed = {
                k: v for k, v in self._failed.items() if now - v[0] < _FAILED_SUMMARY_TTL_SECONDS
            }
            self._failed.pop(key, None)
            self._failed[key] = (now, get_current_run_id())
            while len(self._failed) > self._max_size:
                self._failed.pop(next(iter(self._failed)))

    def failed_recently(self, messages: list[dict[str, Any]], namespace: str = "") -> bool:
        """True when summarizing ``messages`` failed in the last
        ``_FAILED_SUMMARY_TTL_SECONDS``, or a prefix of them did in the same run
        (the run's next tool step). A prefix that failed in another run, or
        outside a run, does not count: another conversation can start with the
        same messages. The time is not refreshed, so the summarizer is tried
        again after that."""
        if not self._failed:
            return False
        keys = self._prefix_keys(messages, namespace)
        run_id = get_current_run_id()
        now = time.time()
        with self._lock:
            for i, k in enumerate(keys):
                record = self._failed.get(k)
                if record is None or now - record[0] >= _FAILED_SUMMARY_TTL_SECONDS:
                    continue
                if i == len(keys) - 1 or (run_id is not None and record[1] == run_id):
                    return True
            return False

    def _evict_expired_and_lru(self) -> None:
        """Evict expired entries, then oldest if still over max_size. Must be called under lock."""
        now = time.time()
        # Remove expired entries first
        expired_keys = [k for k, (_, ts) in self._cache.items() if now - ts >= self._ttl]
        for k in expired_keys:
            del self._cache[k]

        # If still over limit, evict oldest entries (LRU by timestamp)
        while len(self._cache) > self._max_size:
            oldest_key = min(self._cache, key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]

    def get(
        self, messages: list[dict[str, Any]], namespace: str = ""
    ) -> list[dict[str, Any]] | None:
        """Get cached summary if available and not expired."""
        key = self._generate_key(messages, namespace)
        with self._lock:
            if key in self._cache:
                cached_messages, timestamp = self._cache[key]
                if time.time() - timestamp < self._ttl:
                    # Refresh timestamp for LRU behavior
                    self._cache[key] = (cached_messages, time.time())
                    logger.debug("Cache hit for summary key: %s", log_id(key))
                    return cached_messages
                else:
                    # Expired, remove
                    del self._cache[key]
        return None

    def set(
        self,
        messages: list[dict[str, Any]],
        summary: list[dict[str, Any]],
        namespace: str = "",
    ) -> None:
        """Cache a summary."""
        key = self._generate_key(messages, namespace)
        with self._lock:
            self._cache[key] = (summary, time.time())
            self._evict_expired_and_lru()
            logger.debug("Cached summary key: %s (cache size: %s)", log_id(key), len(self._cache))

    def clear(self) -> None:
        """Clear all cached summaries."""
        with self._lock:
            self._cache.clear()


class ProgressiveContextManager:
    """
    Progressive context manager with intelligent compression.

    Features:
        - Proactive compression when approaching context limits
        - Async summarization for scalability
        - Fallback to truncation on failure
        - Caching to avoid re-summarization
        - Full observability

    Example:
        ```python
        from continuum.llm.context_management import ProgressiveContextManager

        manager = ProgressiveContextManager()

        # Compress messages if needed
        compressed, result = await manager.compress_if_needed(
            messages=messages,
            model="gpt-4o",
            config=ContextManagementConfig()
        )
        ```
    """

    def __init__(
        self,
        config: ContextManagementConfig | None = None,
        llm_client: LLMClient | None = None,
        context_window_manager: ContextWindowManager | None = None,
    ):
        """
        Initialize progressive context manager.

        Args:
            config: Context management configuration
            llm_client: LLM client for summarization (uses global if not provided)
            context_window_manager: Context window manager (uses global if not provided)
        """
        self._config = config or ContextManagementConfig()
        self._llm_client = llm_client
        self._context_window_manager = context_window_manager or get_context_window_manager()
        # One cache per TTL. Whether a call uses it follows that call's config,
        # not the config of whichever agent created this (process-wide) manager.
        self._caches: dict[int, SummaryCache] = {}
        self._caches_lock = threading.Lock()
        self._cache = self._cache_for(self._config)
        self._metrics = get_metrics_collector()

    @property
    def config(self) -> ContextManagementConfig:
        """Get current configuration."""
        return self._config

    def _cache_for(self, config: ContextManagementConfig) -> SummaryCache | None:
        """The summary cache a call with this config may use, or None when it opts out."""
        if not config.enable_caching:
            return None
        with self._caches_lock:
            cache = self._caches.get(config.cache_ttl_seconds)
            if cache is None:
                cache = SummaryCache(ttl_seconds=config.cache_ttl_seconds)
                self._caches[config.cache_ttl_seconds] = cache
            return cache

    @staticmethod
    def _cache_namespace(config: ContextManagementConfig) -> str:
        return (
            f"{config.summarization_model}|{config.summarization_temperature}"
            f"|{config.summarization_max_tokens}"
        )

    def _get_llm_client(self) -> LLMClient | None:
        """Get LLM client for summarization."""
        if self._llm_client:
            return self._llm_client

        # Create a new LLMClient instance for summarization if needed
        # This avoids circular dependencies and ensures we have a client
        try:
            return LLMClient(enable_langfuse=True)
        except Exception as e:
            logger.warning("Failed to create LLM client for summarization: %s", e)
            return None

    async def compress_if_needed(
        self,
        messages: list[dict[str, Any]],
        model: str,
        config: ContextManagementConfig | None = None,
    ) -> tuple[list[dict[str, Any]], CompressionResult]:
        """
        Compress messages if they exceed the compression threshold.

        This is the main method to use for automatic context management.
        Trace context is automatically captured from contextvars.

        Args:
            messages: Messages to check/compress
            model: Model name for context limit checking
            config: Optional config override

        Returns:
            Tuple of (compressed_messages, compression_result)
        """
        effective_config = config or self._config

        if not effective_config.enabled:
            return messages, CompressionResult(
                original_token_count=0,
                compressed_token_count=0,
                messages_before=len(messages),
                messages_after=len(messages),
                was_compressed=False,
                strategy_used="disabled",
                compression_ratio=1.0,
                latency_ms=0.0,
            )

        start_time = time.time()
        original_count = len(messages)

        # Get model limits
        limits = self._context_window_manager.get_model_limits(model)
        current_tokens = self._context_window_manager.count_tokens(messages, model)
        # With Headroom on, this manager is a rare last-resort safety net behind
        # Headroom's cache-friendly per-turn compression: raise the trigger so
        # the (cache-hostile, history-rewriting) summarization only fires near
        # the true limit. max() — never lowers a user's higher threshold. The
        # seam runs Headroom BEFORE this check, so `current_tokens` is already
        # the post-Headroom count.
        threshold_ratio = effective_config.compression_threshold
        if settings.headroom_enabled:
            threshold_ratio = max(threshold_ratio, settings.headroom_context_threshold)
        threshold_tokens = int(limits.effective_input_limit * threshold_ratio)

        # Check if compression needed
        if current_tokens <= threshold_tokens:
            return messages, CompressionResult(
                original_token_count=current_tokens,
                compressed_token_count=current_tokens,
                messages_before=original_count,
                messages_after=original_count,
                was_compressed=False,
                strategy_used="none",
                compression_ratio=1.0,
                latency_ms=(time.time() - start_time) * 1000,
            )

        logger.info(
            "Context compression needed: %s tokens (threshold: %s, limit: %s)",
            current_tokens,
            threshold_tokens,
            limits.effective_input_limit,
        )

        # Create span for compression operation (uses contextvars)
        async with SpanScope(
            "context.compression",
            input=truncate_data(
                {
                    "message_count": len(messages),
                    "current_tokens": current_tokens,
                    "threshold_tokens": threshold_tokens,
                    "strategy": effective_config.compression_strategy.value,
                    "model": model,
                }
            ),
            metadata={
                "compression": True,
                "strategy": effective_config.compression_strategy.value,
                "model": model,
            },
        ) as compression_span:
            try:
                # Compress based on strategy
                if effective_config.compression_strategy == CompressionStrategy.SMART:
                    compressed, result = await self._compress_smart(
                        messages=messages,
                        model=model,
                        config=effective_config,
                        current_tokens=current_tokens,
                        threshold_tokens=threshold_tokens,
                        limits=limits,
                    )
                elif effective_config.compression_strategy == CompressionStrategy.SUMMARIZE_OLD:
                    compressed, result = await self._compress_summarize(
                        messages=messages,
                        model=model,
                        config=effective_config,
                        **_reuse_budget(effective_config, threshold_tokens),
                    )
                else:  # TRUNCATE_OLDEST
                    compressed, result = await self._compress_truncate(
                        messages=messages,
                        model=model,
                        config=effective_config,
                        limits=limits,
                    )

                result.latency_ms = (time.time() - start_time) * 1000
                result.original_token_count = current_tokens
                result.messages_before = original_count
                result.messages_after = len(compressed)

                # Record metrics
                self._metrics.record_latency(
                    "context_compression",
                    result.latency_ms,
                    metadata={
                        "strategy": result.strategy_used,
                        "compression_ratio": result.compression_ratio,
                        "summarization_used": result.summarization_used,
                        "cache_hit": result.cache_hit,
                        "summary_reused": result.summary_reused,
                    },
                )

                # Update span with results
                compression_span.set_output(
                    truncate_data(
                        {
                            "compressed_token_count": result.compressed_token_count,
                            "compression_ratio": result.compression_ratio,
                            "strategy_used": result.strategy_used,
                            "messages_before": result.messages_before,
                            "messages_after": result.messages_after,
                        }
                    )
                )
                compression_span.add_metadata("compression_ratio", result.compression_ratio)
                compression_span.add_metadata("strategy_used", result.strategy_used)

                logger.info(
                    "Context compressed: %s → %s tokens (%s ratio, %sms)",
                    current_tokens,
                    result.compressed_token_count,
                    format(result.compression_ratio, ".1%"),
                    format(result.latency_ms, ".1f"),
                )

                return compressed, result

            except Exception as e:
                # Track error in metrics
                self._metrics.track_error(
                    "context_compression",
                    e,
                    metadata={
                        "strategy": effective_config.compression_strategy.value,
                        "model": model,
                        "current_tokens": current_tokens,
                    },
                )
                compression_span.set_error(str(e))
                logger.error("Context compression failed: %s, falling back to truncation", e)

                # Fallback to truncation on any error
                try:
                    compressed, result = await self._compress_truncate(
                        messages=messages,
                        model=model,
                        config=effective_config,
                        limits=limits,
                    )
                    result.latency_ms = (time.time() - start_time) * 1000
                    result.original_token_count = current_tokens
                    result.messages_before = original_count
                    result.messages_after = len(compressed)
                    result.strategy_used = "fallback_truncate"

                    compression_span.add_metadata("fallback_used", True)
                    return compressed, result
                except Exception as fallback_error:
                    # Even truncation failed - return original messages
                    logger.error("Fallback truncation also failed: %s", fallback_error)
                    compression_span.set_error(f"Compression and fallback failed: {fallback_error}")
                    return messages, CompressionResult(
                        original_token_count=current_tokens,
                        compressed_token_count=current_tokens,
                        messages_before=original_count,
                        messages_after=original_count,
                        was_compressed=False,
                        strategy_used="error_no_compression",
                        compression_ratio=1.0,
                        latency_ms=(time.time() - start_time) * 1000,
                    )

    async def _compress_smart(
        self,
        messages: list[dict[str, Any]],
        model: str,
        config: ContextManagementConfig,
        current_tokens: int,
        threshold_tokens: int,
        limits: Any,
    ) -> tuple[list[dict[str, Any]], CompressionResult]:
        """Smart compression: try summarization, fallback to truncation."""
        # Try summarization first
        try:
            compressed, result = await self._compress_summarize(
                messages=messages,
                model=model,
                config=config,
                **_reuse_budget(config, threshold_tokens),
            )

            # Check if summarization was sufficient
            compressed_tokens = self._context_window_manager.count_tokens(compressed, model)
            if compressed_tokens <= threshold_tokens:
                result.strategy_used = "smart_summarize"
                result.compressed_token_count = compressed_tokens
                result.compression_ratio = (
                    compressed_tokens / current_tokens if current_tokens > 0 else 1.0
                )
                return compressed, result

            # Summarization wasn't enough, also truncate
            logger.debug("Summarization insufficient, applying truncation as well")
            truncated, trunc_result = await self._compress_truncate(
                messages=compressed,
                model=model,
                config=config,
                limits=limits,
            )
            result.truncation_used = True
            result.strategy_used = "smart_summarize_truncate"
            result.compressed_token_count = trunc_result.compressed_token_count
            result.compression_ratio = (
                trunc_result.compressed_token_count / current_tokens if current_tokens > 0 else 1.0
            )
            return truncated, result

        except Exception as e:
            logger.warning("Summarization failed, falling back to truncation: %s", e)
            # Fallback to truncation
            return await self._compress_truncate(
                messages=messages,
                model=model,
                config=config,
                limits=limits,
            )

    async def _compress_summarize(
        self,
        messages: list[dict[str, Any]],
        model: str,
        config: ContextManagementConfig,
        threshold_tokens: int | None = None,
    ) -> tuple[list[dict[str, Any]], CompressionResult]:
        """Compress by summarizing older messages.

        ``threshold_tokens`` is the budget an earlier turn's reused summary must
        fit under, with the messages kept after it; without one, no summary is
        reused. The callers pass it only when ``summary_reuse_messages`` is above
        0, so an override with the ``(messages, model, config)`` signature still
        works with reuse off.
        """
        if not messages:
            return [], CompressionResult(
                original_token_count=0,
                compressed_token_count=0,
                messages_before=0,
                messages_after=0,
                was_compressed=False,
                strategy_used="summarize_old",
                compression_ratio=1.0,
                latency_ms=0.0,
            )

        # Separate system messages, older messages, and recent messages
        system_messages = [m for m in messages if m.get("role") == "system"]
        conversation_messages = [m for m in messages if m.get("role") != "system"]

        if len(conversation_messages) <= config.keep_recent_messages:
            # Not enough messages to compress
            return messages, CompressionResult(
                original_token_count=0,
                compressed_token_count=0,
                messages_before=len(messages),
                messages_after=len(messages),
                was_compressed=False,
                strategy_used="summarize_old",
                compression_ratio=1.0,
                latency_ms=0.0,
            )

        # Split into older and recent, ensuring the cut never falls inside a tool
        # call pair. Walk the cut backward until it lands on a clean user/assistant
        # text message that carries no tool I/O (OpenAI tool_calls / tool role, or
        # Anthropic tool_use / tool_result blocks) — so a tool_use is never
        # summarized away from its matching tool_result (provider 400).
        cut = max(0, len(conversation_messages) - config.keep_recent_messages)
        while cut > 0:
            msg = conversation_messages[cut]
            role = msg.get("role")
            if role in ("user", "assistant") and not _carries_tool_io(msg):
                break
            cut -= 1

        if cut == 0:
            # No safe cut point found — entire conversation is tool calls, skip compression
            return messages, CompressionResult(
                original_token_count=0,
                compressed_token_count=0,
                messages_before=len(messages),
                messages_after=len(messages),
                was_compressed=False,
                strategy_used="summarize_old",
                compression_ratio=1.0,
                latency_ms=0.0,
            )

        older_messages = conversation_messages[:cut]
        recent_messages = conversation_messages[cut:]

        # Check cache
        summary_messages = None
        cache_hit = False
        cache = self._cache_for(config)
        namespace = self._cache_namespace(config)
        if cache:
            summary_messages = cache.get(older_messages, namespace)
            if summary_messages:
                cache_hit = True
                logger.debug("Using cached summary")

        # Reuse an earlier turn's summary while few messages were added since:
        # those stay word for word after it, and no summary call is made. Only
        # when the result fits the token budget with headroom
        # (_REUSE_BUDGET_RATIO): over it, a later truncation would drop the
        # summary first (it is the oldest message), and a second compression
        # would summarize the summary. Never when the kept messages
        # would start inside a tool exchange, which providers reject.
        reused = False
        if (
            not summary_messages
            and cache
            and config.summary_reuse_messages > 0
            and threshold_tokens is not None
        ):
            earlier = cache.get_longest_prefix(older_messages, namespace)
            if earlier is not None:
                covered, previous = earlier
                tail = older_messages[covered:]
                if len(tail) <= config.summary_reuse_messages and not _carries_tool_io(tail[0]):
                    candidate = system_messages + previous + tail + recent_messages
                    if self._context_window_manager.count_tokens(candidate, model) <= int(
                        threshold_tokens * _REUSE_BUDGET_RATIO
                    ):
                        summary_messages = previous + tail
                        reused = True

        # Summarize if not cached
        summarized = False
        if (
            not summary_messages
            and cache
            and config.summary_reuse_messages > 0
            and cache.failed_recently(older_messages, namespace)
        ):
            # The summarizer failed on this history (or, in this run, the start of
            # it) moments ago, e.g. in the previous tool step: use the text
            # fallback, uncached, instead of calling it again.
            logger.debug("Summary call failed recently for this history, using text fallback")
            summary_messages = self._text_summary(older_messages)

        if not summary_messages:
            status = _SummaryStatus()
            token = _summary_status.set(status)
            try:
                summary_messages = await self._summarize_messages(
                    messages=older_messages,
                    model=model,
                    config=config,
                )
            finally:
                _summary_status.reset(token)
            summarized = not status.used_fallback

            # Cache a new summary. With reuse on, not the text fallback used when
            # the summary call failed: a later turn would reuse it instead of
            # trying the model again. With reuse off the fallback is cached, as
            # before, so the same history does not wait out the summarizer again.
            if cache and summary_messages and (summarized or config.summary_reuse_messages <= 0):
                cache.set(older_messages, summary_messages, namespace)
            elif cache and not summarized:
                cache.mark_failed(older_messages, namespace)

        # Combine: system + summary + recent
        compressed = system_messages + summary_messages + recent_messages

        compressed_tokens = self._context_window_manager.count_tokens(compressed, model)
        original_tokens = self._context_window_manager.count_tokens(messages, model)

        return compressed, CompressionResult(
            original_token_count=original_tokens,
            compressed_token_count=compressed_tokens,
            messages_before=len(messages),
            messages_after=len(compressed),
            was_compressed=True,
            strategy_used="summarize_old",
            compression_ratio=compressed_tokens / original_tokens if original_tokens > 0 else 1.0,
            latency_ms=0.0,  # Will be set by caller
            summarization_used=True,
            cache_hit=cache_hit,
            summary_reused=reused,
        )

    async def _compress_truncate(
        self,
        messages: list[dict[str, Any]],
        model: str,
        config: ContextManagementConfig,
        limits: Any,
    ) -> tuple[list[dict[str, Any]], CompressionResult]:
        """Compress by truncating oldest messages."""
        # truncate_messages() repairs the truncation boundary itself — dropping
        # any tool result orphaned from its call, in both OpenAI and Anthropic
        # formats (see ContextWindowManager.truncate_messages) — so no extra
        # tool-pair cleanup is needed here.
        truncated, trunc_result = self._context_window_manager.truncate_messages(
            messages=messages,
            model=model,
            strategy=TruncationStrategy.KEEP_SYSTEM_AND_RECENT,
            response_buffer_percent=0.25,
        )

        compressed_tokens = self._context_window_manager.count_tokens(truncated, model)
        original_tokens = self._context_window_manager.count_tokens(messages, model)

        return truncated, CompressionResult(
            original_token_count=original_tokens,
            compressed_token_count=compressed_tokens,
            messages_before=len(messages),
            messages_after=len(truncated),
            was_compressed=trunc_result.was_truncated,
            strategy_used="truncate_oldest",
            compression_ratio=compressed_tokens / original_tokens if original_tokens > 0 else 1.0,
            latency_ms=0.0,  # Will be set by caller
            truncation_used=True,
        )

    async def _summarize_messages(
        self,
        messages: list[dict[str, Any]],
        model: str,
        config: ContextManagementConfig,
    ) -> list[dict[str, Any]]:
        """Summarize a list of messages using LLM."""
        summary, summarized = await self._summarize_with_status(messages, model, config)
        status = _summary_status.get()
        if status is not None and not summarized:
            status.used_fallback = True
        return summary

    async def _summarize_with_status(
        self,
        messages: list[dict[str, Any]],
        model: str,
        config: ContextManagementConfig,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Summarize with the LLM. The flag is False when the text fallback was used."""
        llm_client = self._get_llm_client()
        if not llm_client:
            logger.warning("No LLM client available for summarization, using text fallback")
            return self._text_summary(messages), False

        # Build summarization prompt
        conversation_text = self._format_messages_for_summary(messages)
        summary_prompt = f"""Summarize the following conversation concisely, preserving:
- Key decisions and outcomes
- Important facts and information
- User preferences and context
- Any critical details needed to continue the conversation

CONVERSATION:
{conversation_text}

SUMMARY:"""

        # Create span for summarization with full observability (uses contextvars)
        async with SpanScope(
            "context.summarization",
            input=truncate_data(
                {
                    "message_count": len(messages),
                    "model": config.summarization_model,
                    "original_model": model,
                }
            ),
            metadata={
                "compression": True,
                "original_model": model,
                "summarization_model": config.summarization_model,
            },
        ) as span:
            try:
                # Summarize with timeout
                from continuum.llm.config import LLMConfig

                summary_llm_config = LLMConfig(
                    model=config.summarization_model,
                    temperature=config.summarization_temperature,
                    max_tokens=(
                        settings.default_llm_max_tokens
                        if config.summarization_max_tokens is None
                        else config.summarization_max_tokens
                    ),
                )

                summary_response = await asyncio.wait_for(
                    llm_client.chat(
                        messages=[ChatMessage(role="user", content=summary_prompt)],
                        config=summary_llm_config,
                        auto_session=False,  # Don't save summarization to session
                    ),
                    timeout=config.summarization_timeout,
                )

                summary_content = summary_response.content or ""
                if not summary_content.strip() and config.summary_reuse_messages > 0:
                    # With reuse on, an empty reply is no summary: use the text
                    # fallback, which is then neither cached nor reused. With
                    # reuse off the empty summary is kept and cached, as before.
                    logger.warning("Summarization returned no text, using text fallback")
                    span.set_error("Empty summary")
                    return self._text_summary(messages), False

                # Create summary message
                summary_message = {
                    "role": "assistant",
                    "content": f"[Previous conversation summary: {summary_content}]",
                }

                span.set_output(truncate_data({"summary_length": len(summary_content)}))

                return [summary_message], True

            except TimeoutError:
                logger.warning("Summarization timed out, using text fallback")
                span.set_error("Timeout")
                # Track timeout in metrics
                self._metrics.track_error(
                    "context_summarization",
                    TimeoutError("Summarization timed out"),
                    metadata={
                        "model": config.summarization_model,
                        "timeout": config.summarization_timeout,
                    },
                )
                return self._text_summary(messages), False
            except Exception as e:
                logger.warning("Summarization failed: %s, using text fallback", e)
                span.set_error(str(e))
                # Track error in metrics
                self._metrics.track_error(
                    "context_summarization",
                    e,
                    metadata={
                        "model": config.summarization_model,
                        "original_model": model,
                    },
                )
                return self._text_summary(messages), False

    def _format_messages_for_summary(self, messages: list[dict[str, Any]]) -> str:
        """Format messages for summarization prompt."""
        formatted = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content") or ""
            if content:
                formatted.append(f"{role.upper()}: {content[:500]}")  # Truncate long messages
        return "\n".join(formatted)

    def _text_summary(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Create a simple text-based summary without LLM."""
        summary_lines = [f"Previous conversation ({len(messages)} messages):"]
        for i, msg in enumerate(messages[:10], 1):  # First 10 messages
            role = msg.get("role", "unknown")
            content = (msg.get("content") or "")[:100]
            if content:
                summary_lines.append(f"{i}. {role}: {content}...")
        if len(messages) > 10:
            summary_lines.append(f"... and {len(messages) - 10} more messages")

        return [
            {
                "role": "assistant",
                "content": "\n".join(summary_lines),
            }
        ]


# Global context manager instance
_global_context_manager: ProgressiveContextManager | None = None
_global_lock = threading.Lock()


def get_progressive_context_manager(
    config: ContextManagementConfig | None = None,
) -> ProgressiveContextManager:
    """
    Get the global progressive context manager.

    One manager serves the process. Pass each agent's own config to
    ``compress_if_needed``: thresholds, summarization settings and whether the
    summary cache is used all follow that per-call config.

    Args:
        config: Defaults for calls that pass no config (first call only)

    Returns:
        ProgressiveContextManager instance
    """
    global _global_context_manager

    if _global_context_manager is None:
        with _global_lock:
            if _global_context_manager is None:
                _global_context_manager = ProgressiveContextManager(config=config)

    return _global_context_manager
