"""
Provider router — selects the right LLM provider based on model name.

Routing is an open registry rather than a hardcoded chain: built-in providers
register their model-name prefixes at import, and third parties can add their own
backend without editing this module:

    from continuum.llm.providers import register_provider, BaseProvider

    class MyProvider(BaseProvider): ...

    register_provider("myco/", lambda config, settings: MyProvider(api_key=...))
    # now any model named "myco/..." routes to MyProvider

Resolution order in get_provider():
    1. Smart Gateway short-circuit — if SMART_GATEWAY_URL is set, ALL models go
       through GatewayProvider (registry is bypassed by design).
    2. First registered prefix whose lowercased model name matches (longest
       prefix wins, so more specific registrations take precedence).
    3. The default factory (OpenAI) — handles gpt-*, azure/, openai/, etc.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from continuum.llm.config import LLMConfig
from continuum.llm.providers.base import BaseProvider

if TYPE_CHECKING:
    from continuum.config import Settings

_log = logging.getLogger(__name__)

# A factory takes the per-call LLMConfig and the global Settings and returns a
# ready provider. Keeping construction in the factory lets each provider pull the
# exact args it needs (api_base/version for OpenAI, just api_key for the others)
# without get_provider knowing those details.
ProviderFactory = Callable[[LLMConfig, "Settings"], BaseProvider]

# prefix (lowercased) -> factory. Order is not relied upon; longest-prefix match
# wins in get_provider so a more specific prefix beats a more general one.
_PROVIDERS: dict[str, ProviderFactory] = {}
_default_factory: ProviderFactory | None = None

# Set after the built-in registrations at the bottom of this module; anything
# registered beyond these is a deliberate custom provider. Used to warn (once)
# when the Smart Gateway short-circuit silently shadows custom registrations.
_BUILTIN_PREFIXES: frozenset[str] = frozenset()
_gateway_shadow_warned = False


# Built-in providers are reused, not rebuilt per call. Each one owns SDK clients
# with their own connection pools, so a new provider per call meant a new TCP
# and TLS handshake to the provider or gateway on every model call (~0.5 s to
# the gateway, measured). Async SDK clients belong to the event loop they were
# first used on, so there is one store per running loop. Keyed by the provider
# class and its constructor arguments, so a changed key or setting gets a new
# provider.
#
# Only calls inside a running loop reuse. A provider built outside one is new
# each time, as before: its async client would be bound to whichever loop used
# it first, so the next asyncio.run() would fail with "Event loop is closed",
# and a cached one would be shared by processes forked after it was built.
_MAX_PROVIDERS_PER_LOOP = 32
# Stores are dropped once their loop can no longer use them. A provider's
# pooled connections hold its loop, so a loop that finished but was never
# closed (new_event_loop() + run_until_complete() per request, without close())
# would otherwise never be freed, and each would keep a selector, a self-pipe
# and a socket open. A store is dropped, by whichever thread asks next, when
# its loop is closed or freed, or when the thread that last used it has ended.
# A loop that is merely idle is dropped only by its own thread: when that
# thread asks from another loop, the idle one is finished and goes to the
# garbage collector after one request, as before reuse. Another thread never
# drops it, since a thread that keeps its own loop and calls
# run_until_complete() per request leaves it idle between requests. A loop run
# again later simply builds new providers. _MAX_LOOPS bounds the stores kept at
# once, least recently used dropped.
_MAX_LOOPS = 64


class _LoopStore:
    """One event loop's providers, with a weak reference to the loop (to tell a
    live loop from a freed one whose id was reused) and the thread that last
    asked for a provider in it."""

    __slots__ = ("loop", "providers", "thread")

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = weakref.ref(loop)
        self.providers: OrderedDict[tuple[Any, ...], BaseProvider] = OrderedDict()
        self.thread = threading.current_thread()


# id(loop) -> its store.
_loop_providers: OrderedDict[int, _LoopStore] = OrderedDict()
_providers_lock = threading.Lock()


def _is_finished(store: _LoopStore, me: threading.Thread) -> bool:
    loop = store.loop()
    if loop is None or loop.is_closed():
        return True
    if loop.is_running():
        return False
    return store.thread is me or not store.thread.is_alive()


def _store_for(loop: asyncio.AbstractEventLoop) -> _LoopStore:
    """This loop's store, created if needed. Call with _providers_lock held."""
    me = threading.current_thread()
    for loop_id, other in list(_loop_providers.items()):
        if other.loop() is not loop and _is_finished(other, me):
            del _loop_providers[loop_id]
    store = _loop_providers.get(id(loop))
    if store is None or store.loop() is not loop:
        store = _loop_providers[id(loop)] = _LoopStore(loop)
    store.thread = me
    _loop_providers.move_to_end(id(loop))
    while len(_loop_providers) > _MAX_LOOPS:
        _loop_providers.popitem(last=False)
    return store


def _reuse(cls: Callable[..., BaseProvider], **kwargs: Any) -> BaseProvider:
    """The provider ``cls(**kwargs)`` already built for this event loop, or a new one."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return cls(**kwargs)
    key = (cls, tuple(sorted(kwargs.items())))
    with _providers_lock:
        store = _store_for(loop).providers
        provider = store.get(key)
        if provider is not None:
            store.move_to_end(key)
            return provider
    # Built outside the lock, so other threads' get_provider() does not wait
    # on it. Only this loop's thread can add this loop's key, so no other
    # thread builds the same one meanwhile.
    provider = cls(**kwargs)
    with _providers_lock:
        store = _store_for(loop).providers
        provider = store.setdefault(key, provider)
        store.move_to_end(key)
        # Many distinct keys or bases would otherwise each keep a provider and
        # a socket for the life of the loop. Least recently used goes first.
        while len(store) > _MAX_PROVIDERS_PER_LOOP:
            store.popitem(last=False)
        return provider


def clear_provider_cache() -> None:
    """Forget reused providers (tests, or after rotating credentials in place)."""
    with _providers_lock:
        _loop_providers.clear()


def _forget_providers_after_fork() -> None:
    # A forked child must not share the parent's providers: both processes
    # would read from the same sockets and could get each other's responses.
    # Rebind rather than clear, since another parent thread may have held the
    # lock at the moment of the fork.
    global _loop_providers, _providers_lock
    _loop_providers = OrderedDict()
    _providers_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_providers_after_fork)


def register_provider(prefix: str, factory: ProviderFactory) -> None:
    """Register a provider factory for model names starting with ``prefix``.

    ``prefix`` is matched case-insensitively against the model name (e.g.
    ``"claude/"``, ``"gemini/"``, or a bare vendor tag like ``"claude-"``).
    Re-registering an existing prefix overrides it, so projects can swap a
    built-in provider for their own implementation. The Smart Gateway, when
    configured, takes precedence over every registration.
    """
    _PROVIDERS[prefix.lower()] = factory


def register_default_provider(factory: ProviderFactory) -> None:
    """Set the fallback factory used when no registered prefix matches."""
    global _default_factory
    _default_factory = factory


def get_provider(config: LLMConfig) -> BaseProvider:
    """
    Return the appropriate provider for a given LLMConfig.

    Routing rules (checked in order):
      - SMART_GATEWAY_URL set → GatewayProvider (all models route through gateway)
      - longest registered model-name prefix that matches → its provider
      - no match → the default provider (OpenAI: gpt-*, azure/, openai/, etc.)
    """
    from continuum.config import settings

    if settings.smart_gateway_url:
        from continuum.llm.providers.gateway_provider import _MODE_TO_TIER, GatewayProvider

        # The gateway short-circuit shadows every registration. Built-ins are
        # expected to be shadowed (that's the feature), but a CUSTOM provider a
        # developer registered deliberately going silently inert is a footgun —
        # say so once, loudly.
        global _gateway_shadow_warned
        custom = set(_PROVIDERS) - _BUILTIN_PREFIXES
        if custom and not _gateway_shadow_warned:
            _gateway_shadow_warned = True
            _log.warning(
                "SMART_GATEWAY_URL is set: ALL models route through the Smart "
                "Gateway, so custom provider registrations %s are bypassed. "
                "Unset SMART_GATEWAY_URL (set it to '') to use them.",
                sorted(custom),
            )

        mode = config.gateway_router_mode or settings.smart_gateway_default_mode
        tier = _MODE_TO_TIER.get(mode, "mid")
        routed_model = (
            config.model
            if ("/" in config.model or config.model.startswith("auto"))
            else f"auto/{tier}"
        )
        _log.info(
            "🔀 Smart Gateway routing: model=%s mode=%s url=%s",
            routed_model,
            mode,
            settings.smart_gateway_url,
        )
        return _reuse(
            GatewayProvider,
            gateway_url=settings.smart_gateway_url,
            api_key=settings.smart_gateway_api_key,
            router_mode=mode,
            max_retries=config.max_retries,
        )

    model = config.model.lower()

    # Longest matching prefix wins so a specific registration ("claude-3-5/")
    # beats a broad one ("claude-") if both are present.
    match = max(
        (p for p in _PROVIDERS if model.startswith(p)),
        key=len,
        default=None,
    )
    if match is not None:
        return _PROVIDERS[match](config, settings)

    if _default_factory is not None:
        return _default_factory(config, settings)

    # Should never happen — the default is registered at import below.
    raise RuntimeError(f"No provider registered for model '{config.model}' and no default set.")


# ---------------------------------------------------------------------------
# Built-in registrations — identical routing/behavior to the previous hardcoded
# chain. Imports are deferred inside the factories so importing this module does
# not pull in every provider SDK eagerly.
# ---------------------------------------------------------------------------


def _make_gemini(config: LLMConfig, settings: Settings) -> BaseProvider:
    from continuum.llm.providers.gemini_provider import GeminiProvider

    return _reuse(GeminiProvider, api_key=settings.gemini_api_key, max_retries=config.max_retries)


def _make_anthropic(config: LLMConfig, settings: Settings) -> BaseProvider:
    from continuum.llm.providers.anthropic_provider import AnthropicProvider

    return _reuse(
        AnthropicProvider, api_key=settings.anthropic_api_key, max_retries=config.max_retries
    )


def _make_openai(config: LLMConfig, settings: Settings) -> BaseProvider:
    from continuum.llm.providers.openai_provider import OpenAIProvider

    return _reuse(
        OpenAIProvider,
        api_key=config.api_key or settings.openai_api_key,
        organization=settings.openai_organization,
        api_base=config.api_base,
        api_version=config.api_version,
        max_retries=config.max_retries,
    )


register_provider("gemini/", _make_gemini)
register_provider("google/", _make_gemini)
register_provider("claude/", _make_anthropic)
register_provider("anthropic/", _make_anthropic)
register_provider("claude-", _make_anthropic)
register_default_provider(_make_openai)

# Everything registered above is a built-in; later registrations are custom.
_BUILTIN_PREFIXES = frozenset(_PROVIDERS)


__all__ = [
    "BaseProvider",
    "ProviderFactory",
    "clear_provider_cache",
    "get_provider",
    "register_provider",
    "register_default_provider",
]
