"""
OpenAI provider — direct openai SDK.

Handles: gpt-4o, gpt-4o-mini, gpt-3.5-turbo, gpt-4o-turbo, the GPT-5 family,
the o-series reasoning models, and Azure OpenAI.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from copy import deepcopy
from typing import Any, ClassVar

import openai
from openai import AsyncOpenAI, OpenAI

from continuum.llm import gateway_routing
from continuum.llm.config import LLMConfig
from continuum.llm.exceptions import (
    LLMAuthenticationError,
    LLMContextLengthError,
    LLMError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMServiceUnavailableError,
    LLMTimeoutError,
)
from continuum.llm.providers.base import BaseProvider
from continuum.llm.structured_output import (
    forces_structured_tool,
    unwrap_structured_tool_call,
)
from continuum.llm.timing_probe import build_async_http_client, build_sync_http_client
from continuum.llm.types import (
    FunctionCall,
    LLMResponse,
    StreamChunk,
    ToolCall,
    Usage,
    provider_extras,
)
from continuum.logging import get_logger

logger = get_logger(__name__)

_PROVIDER = "openai"

# Model-name prefixes for the GPT-5 family and the o-series reasoning models.
# `gpt-5` covers every point release and suffix (gpt-5-mini, gpt-5.4-nano,
# gpt-5.2-chat-latest, the gpt-5.6-<codename> line, dated snapshots, ...) —
# verified against the live model list, where all of them reject `max_tokens`.
_REASONING_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")

# Chat Completions parameters these models reject outright (400). Verified live
# against gpt-5-mini: each returns `unsupported_parameter` — except temperature,
# which returns `unsupported_value` ("only the default (1) is supported").
# `seed` and `user` ARE accepted and must not be stripped.
_REASONING_UNSUPPORTED_PARAMS = frozenset(
    {"temperature", "top_p", "frequency_penalty", "presence_penalty", "stop"}
)

# Renamed rather than dropped: the caller's output limit is preserved, since
# dropping it would silently uncap the response.
_RENAMED_PARAMS = {"max_tokens": "max_completion_tokens"}

# Error codes that mean "this model does not accept that parameter". The body's
# `param` field names the offending kwarg, so no message parsing is needed.
_UNSUPPORTED_PARAM_CODES = frozenset({"unsupported_parameter", "unsupported_value"})

# Sent by Continuum on every stream to ask for the usage chunk, so a server that
# rejects it in any shape must not break streaming.
_STREAM_OPTIONS = "stream_options"

# How long a server and model that rejected stream_options are streamed without
# it before the field is tried again, so a server that later gains support gets
# its usage back without a restart.
_STREAM_OPTIONS_MEMO_SECONDS = 3600.0

# Upper bound on adaptation retries for one call. Each 400 names a single
# parameter, so an unrecognised reasoning model needs one round trip per
# rejected parameter — at most every param we know how to drop, plus the rename
# and stream_options.
_MAX_PARAM_ADAPT_ATTEMPTS = len(_REASONING_UNSUPPORTED_PARAMS) + len(_RENAMED_PARAMS) + 2


def _mentions_stream_options(e: Exception) -> bool:
    """True if the error body or the raw response text contains ``stream_options``."""
    return _STREAM_OPTIONS in f"{getattr(e, 'body', '')} {_response_text(e)}"


def _stream_usage(raw: Any) -> Usage:
    """Usage from a stream's usage chunk; a missing total is prompt + completion."""
    prompt = getattr(raw, "prompt_tokens", None) or 0
    completion = getattr(raw, "completion_tokens", None) or 0
    total = getattr(raw, "total_tokens", None) or (prompt + completion)
    fields: dict[str, int] = {}
    # Cached prompt tokens (already inside prompt_tokens) are kept apart where
    # Usage has the field (#118), so a streamed call is priced like a plain one.
    cached = getattr(getattr(raw, "prompt_tokens_details", None), "cached_tokens", None)
    if "cache_read_tokens" in Usage.model_fields and isinstance(cached, int) and cached > 0:
        fields["cache_read_tokens"] = cached
    return Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total, **fields)


def _response_text(e: Exception) -> str:
    """The raw response body of an API error, or "" if there is none to read.

    Some servers' bodies reach the SDK in a shape it reduces to just the status
    text (``e.body`` is ``Internal Server Error``), so the field name is only in
    the raw response.
    """
    try:
        return getattr(getattr(e, "response", None), "text", "") or ""
    except Exception:  # an unread streamed response raises on .text
        return ""


def _is_reasoning_model(model: str) -> bool:
    """Whether `model` belongs to a family that rejects the legacy chat params.

    Any provider qualifier is stripped first, so a gateway-pinned
    ``openai/gpt-5-mini`` (which GatewayProvider passes through verbatim) is
    matched as well as a bare ``gpt-5-mini``. A gateway tier like ``auto/mid``
    resolves upstream and cannot be classified here — the error-driven path
    below covers it.
    """
    bare = model.rsplit("/", 1)[-1]
    return bare.startswith(_REASONING_MODEL_PREFIXES)


class OpenAIProvider(BaseProvider):
    """Calls OpenAI (or Azure OpenAI) directly via the openai SDK."""

    # Read the gateway's routing headers into gateway_routing (GatewayProvider).
    _records_gateway_routing: ClassVar[bool] = False

    # Parameters each model has been observed to reject, keyed by normalized
    # model name. Seeded by the static prefix match above; extended at runtime
    # when an unrecognised model returns an unsupported-parameter 400, so a
    # future model id costs one retry instead of blocking every call.
    #
    # CLASS-level on purpose: get_provider() reuses a provider only within one
    # event loop and builds a new one for sync calls, so an instance-level cache
    # would be lost between loops and sync calls and each would re-pay the retry. A class attribute persists
    # for the process lifetime and is shared across all instances (the rejection
    # is a property of the model, not of the client/key). Mirrors
    # AnthropicProvider._temp_unsupported.
    _unsupported_params: dict[str, set[str]] = {}

    # (base URL, model) pairs whose server rejected ``stream_options``. Kept
    # apart from _unsupported_params and keyed by server too: whether the field
    # is accepted is a property of the server, so one strict proxy must not turn
    # usage off for the same model name on every other backend.
    # Value: time.monotonic() when the rejection was remembered; an entry older
    # than _STREAM_OPTIONS_MEMO_SECONDS is dropped and the field is sent again.
    _stream_options_rejected: dict[tuple[str, str], float] = {}

    def __init__(
        self,
        api_key: str | None = None,
        organization: str | None = None,
        api_base: str | None = None,
        api_version: str | None = None,
        extra_headers: dict[str, str] | None = None,
        max_retries: int | None = None,
    ):
        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        if organization:
            kwargs["organization"] = organization
        if api_base:
            kwargs["base_url"] = api_base
        # Wire the configured retry budget into the SDK client. Without this the
        # SDK falls back to its own default (2), so llm_max_retries did nothing
        # and a hanging call retried uncontrollably (the per-attempt timeout is
        # not a total ceiling). None → leave the SDK default untouched.
        if max_retries is not None:
            kwargs["max_retries"] = max_retries

        default_headers: dict[str, str] = {}
        if api_version:
            default_headers["api-version"] = api_version
        if extra_headers:
            default_headers.update(extra_headers)
        if default_headers:
            kwargs["default_headers"] = default_headers

        # Client-side latency probe. Both builders return None unless
        # CONTINUUM_TIMING_LOG is set, in which case the two constructions below
        # are exactly what they were before it existed.
        #
        # Applied per-client rather than folded into `kwargs`: the sync and async
        # SDK clients need a sync and an async httpx client respectively, so one
        # shared dict cannot carry both.
        sync_kwargs = dict(kwargs)
        async_kwargs = dict(kwargs)
        sync_http = build_sync_http_client()
        async_http = build_async_http_client()
        if self._records_gateway_routing:
            # The gateway says which model it ran in response headers; keep them.
            sync_http = gateway_routing.with_sync_hook(sync_http)
            async_http = gateway_routing.with_async_hook(async_http)
        if sync_http is not None:
            sync_kwargs["http_client"] = sync_http
        if async_http is not None:
            async_kwargs["http_client"] = async_http

        self._client = OpenAI(**sync_kwargs)
        self._async_client = AsyncOpenAI(**async_kwargs)
        self._base_url = str(self._client.base_url)

    @staticmethod
    def supports_native_schema() -> bool:
        """Yes — response_format json_schema constrains decoding natively."""
        return True

    def _normalize_model(self, model: str) -> str:
        return model.removeprefix("openai/").removeprefix("azure/")

    def _unsupported_for(self, model: str) -> set[str]:
        """Parameters to omit/rename for `model` — static family match plus
        anything learned from a previous 400."""
        unsupported = set(self._unsupported_params.get(model, ()))
        if _is_reasoning_model(model):
            unsupported |= _REASONING_UNSUPPORTED_PARAMS
            unsupported |= set(_RENAMED_PARAMS)
        return unsupported

    def _schema_delivery(
        self,
        config: LLMConfig,
        tools: list[dict[str, Any]] | None,
        *,
        enforce_schema: bool,
    ) -> dict[str, Any] | None:
        """Extra kwargs that carry the output schema, when response_format won't.

        None (the default) means "send response_format as usual" — correct for
        OpenAI itself, which honours it natively and constrains decoding.
        Overridden by GatewayProvider, whose upstream may drop the parameter
        before it reaches the real backend.
        """
        return None

    def _build_kwargs(
        self,
        config: LLMConfig,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        *,
        enforce_schema: bool = False,
    ) -> dict[str, Any]:
        """Build the request.

        ``enforce_schema`` opts into an alternative way of delivering the output
        schema (see _schema_delivery). It is off by default because the streaming
        paths cannot use it: a forced tool streams tool-call deltas and no text,
        so the runner would accumulate an empty answer. complete()/acomplete()
        turn it on.
        """
        model = self._normalize_model(config.model)
        kwargs: dict[str, Any] = {"model": model}

        # GPT-5 / o-series reject several legacy chat params. Omit them up front
        # (or send the renamed equivalent) so a known reasoning model never pays
        # a failed request. `skip` also carries anything learned at runtime.
        skip = self._unsupported_for(model)

        def put(name: str, value: Any) -> None:
            if value is None or name in skip:
                return
            kwargs[name] = value

        put("temperature", config.temperature)
        put("top_p", config.top_p)
        put("frequency_penalty", config.frequency_penalty)
        put("presence_penalty", config.presence_penalty)
        put("stop", config.stop)
        put("seed", config.seed)
        put("user", config.user)

        if config.max_tokens is not None:
            # Reasoning models take the same limit under a different name.
            token_param = _RENAMED_PARAMS["max_tokens"] if "max_tokens" in skip else "max_tokens"
            kwargs[token_param] = config.max_tokens

        if config.timeout:
            kwargs["timeout"] = config.timeout

        # Response format. A provider that cannot receive it says so by
        # returning an alternative delivery, and then response_format is left
        # off entirely — sending both would be dead weight at best.
        schema_delivery = self._schema_delivery(config, tools, enforce_schema=enforce_schema)
        if schema_delivery is not None:
            kwargs.update(schema_delivery)
        elif config.response_format is not None:
            kwargs["response_format"] = config.response_format
        elif config.json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        if tools:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if config.extra_body is not None:
            # deepcopy: this handed the SDK the config's own dict, and one
            # LLMConfig serves many calls. Same treatment as the Gemini provider,
            # which speaks the same wire protocol.
            kwargs["extra_body"] = deepcopy(config.extra_body)

        return kwargs

    # Overridden by subclasses that speak the OpenAI wire protocol to a
    # different upstream (e.g. GatewayProvider → "gateway"), so errors are
    # attributed to the system that actually served the request.
    _provider_label: str = _PROVIDER

    def _warn_if_budget_consumed(
        self, model: str, finish_reason: str | None, has_content: bool
    ) -> None:
        """Warn when a response was truncated before producing any visible text.

        On reasoning models ``max_completion_tokens`` is a COMBINED budget —
        internal reasoning tokens plus the visible answer — so a limit that was
        adequate as ``max_tokens`` on a legacy model can be spent entirely on
        reasoning, yielding ``finish_reason='length'`` and empty content. That
        would otherwise be a silent empty response, so name the cause.
        """
        if finish_reason != "length" or has_content:
            return
        if _is_reasoning_model(model):
            logger.warning(
                "Model '%s' returned no content: the whole max_completion_tokens "
                "budget was consumed by reasoning tokens. This budget covers "
                "reasoning AND visible output, so it must be set higher than the "
                "max_tokens you would use on a non-reasoning model — raise it.",
                model,
            )
        else:
            logger.warning(
                "Model '%s' returned no content — the output token limit was "
                "reached before any text was produced. Raise max_tokens.",
                model,
            )

    def _check_response_content(self, model: str, response: Any) -> None:
        """Extract finish_reason/content from a completion and warn if empty."""
        try:
            choice = response.choices[0]
            finish_reason, content = choice.finish_reason, choice.message.content
        except (AttributeError, IndexError):  # non-standard response shape
            return
        self._warn_if_budget_consumed(model, finish_reason, bool(content))

    @staticmethod
    def _coded_param(e: Exception) -> str | None:
        """Return the parameter an OpenAI-coded 400 rejected, or None.

        OpenAI reports these in structured form — ``code`` is
        ``unsupported_parameter``/``unsupported_value`` and ``param`` names the
        kwarg — so this reads the body instead of pattern-matching the message.
        A param under ``stream_options`` (``stream_options.include_usage``) is
        reported as ``stream_options``, the kwarg that can be dropped.
        """
        if not isinstance(e, openai.BadRequestError):
            return None
        body = e.body if isinstance(e.body, dict) else {}
        if body.get("code") not in _UNSUPPORTED_PARAM_CODES:
            return None
        param = body.get("param")
        if not isinstance(param, str) or not param:
            return None
        if param.split(".", 1)[0] == _STREAM_OPTIONS:
            return _STREAM_OPTIONS
        return param

    @staticmethod
    def _may_reject_stream_options(e: Exception) -> bool:
        """True if a stream-open error may be the server refusing ``stream_options``.

        Servers word this in too many ways to recognise (and some never name the
        field), so any 400 or 422 counts. A 501 counts too, and a 500 only when
        its body or raw response text names the field (a shim that crashes on
        the unknown kwarg). Other 5xx, 429, auth, timeouts and connection errors
        never do. A yes only earns one retry without the field; it is remembered
        only if that stream then opens (see _call_adapting).
        """
        if isinstance(e, (openai.BadRequestError, openai.UnprocessableEntityError)):
            return True
        if isinstance(e, openai.InternalServerError):
            status = getattr(e, "status_code", None)
            return status == 501 or (status == 500 and _mentions_stream_options(e))
        return False

    def _call_adapting(self, make_call: Callable[[], Any], kwargs: dict[str, Any]) -> Any:
        """Run `make_call`, adapting away rejected parameters and retrying.

        A model can reject several parameters, but each 400 names only one — so
        one retry is not enough for an unrecognised reasoning model (it reports
        `max_tokens`, then `temperature`, then `top_p`, ...). Loop until the call
        succeeds or nothing further can be adapted. Bounded by the number of
        parameters we could ever drop, so a persistently failing call cannot spin.
        `kwargs` is mutated in place, so `make_call` sees each adaptation.

        A dropped ``stream_options`` is remembered for the server and model only
        once a call without it succeeds, so a call that fails either way (a
        context-length or moderation error) leaves the memo untouched.
        """
        sent_stream_options = _STREAM_OPTIONS in kwargs
        for attempt in range(_MAX_PARAM_ADAPT_ATTEMPTS):
            try:
                result = make_call()
            except Exception as e:
                if attempt == _MAX_PARAM_ADAPT_ATTEMPTS - 1 or not self._adapt_after_rejection(
                    kwargs, e
                ):
                    raise
            else:
                self._remember_stream_options_rejection(kwargs, sent_stream_options)
                return result
        raise AssertionError("unreachable")  # pragma: no cover

    async def _acall_adapting(
        self, make_call: Callable[[], Awaitable[Any]], kwargs: dict[str, Any]
    ) -> Any:
        """Async counterpart of `_call_adapting`."""
        sent_stream_options = _STREAM_OPTIONS in kwargs
        for attempt in range(_MAX_PARAM_ADAPT_ATTEMPTS):
            try:
                result = await make_call()
            except Exception as e:
                if attempt == _MAX_PARAM_ADAPT_ATTEMPTS - 1 or not self._adapt_after_rejection(
                    kwargs, e
                ):
                    raise
            else:
                self._remember_stream_options_rejection(kwargs, sent_stream_options)
                return result
        raise AssertionError("unreachable")  # pragma: no cover

    def _remember_stream_options_rejection(
        self, kwargs: dict[str, Any], sent_stream_options: bool
    ) -> None:
        """After a successful call, remember a ``stream_options`` that had to be dropped."""
        if sent_stream_options and _STREAM_OPTIONS not in kwargs:
            model = kwargs.get("model", "")
            self._remember_stream_options_skip(model)

    def _remember_stream_options_skip(self, model: str) -> None:
        """Stream to this server and model without ``stream_options`` for a while."""
        self._stream_options_rejected[self._server_key(model)] = time.monotonic()
        logger.warning(
            "Server rejected 'stream_options' for model '%s'; streaming without token "
            "usage for this server and model for the next %d seconds.",
            model,
            int(_STREAM_OPTIONS_MEMO_SECONDS),
        )

    def _skips_stream_options(self, model: str) -> bool:
        """True if this server and model rejected ``stream_options`` recently."""
        key = self._server_key(model)
        remembered_at = self._stream_options_rejected.get(key)
        if remembered_at is None:
            return False
        if time.monotonic() - remembered_at >= _STREAM_OPTIONS_MEMO_SECONDS:
            self._stream_options_rejected.pop(key, None)
            return False
        return True

    def _retry_mid_stream(self, kwargs: dict[str, Any], e: Exception) -> bool:
        """Drop ``stream_options`` after an error event in an opened stream.

        Some servers accept the request (200) and reject the field in an SSE
        error event, which the SDK raises as a bare ``openai.APIError`` while the
        stream is read. The caller only asks before it has yielded a chunk, so a
        retry cannot emit anything twice. One retry: the field is gone after it.
        """
        if _STREAM_OPTIONS not in kwargs or not isinstance(e, openai.APIError):
            return False
        if isinstance(
            e, (openai.APIStatusError, openai.APIConnectionError, openai.APIResponseValidationError)
        ):
            return False
        kwargs.pop(_STREAM_OPTIONS)
        logger.info(
            "Stream for model '%s' failed before its first chunk (%s); retrying once "
            "without 'stream_options'.",
            kwargs.get("model", ""),
            e,
        )
        return True

    def _remember_mid_stream_rejection(self, kwargs: dict[str, Any], e: Exception) -> None:
        """After a retried stream completes, remember the skip if the error named the field.

        An error event carries no status code, so unlike a stream-open rejection a
        transient failure (overload, a moderation stop) looks the same. Only an
        event that names ``stream_options`` or ``include_usage`` is remembered;
        any other one just cost this call one retry.
        """
        text = f"{getattr(e, 'body', '')} {getattr(e, 'message', '')}"
        if _STREAM_OPTIONS in text or "include_usage" in text:
            self._remember_stream_options_skip(kwargs.get("model", ""))

    def _adapt_after_rejection(self, kwargs: dict[str, Any], e: Exception) -> bool:
        """Drop (or rename) the parameter a 400 rejected and remember the model.

        Returns True if `kwargs` changed, so a retry is worth attempting; False
        otherwise (nothing to adjust — let the error surface).
        """
        model = kwargs.get("model", "")
        param = self._coded_param(e)
        if param is None or param not in kwargs:
            # Not an OpenAI-coded rejection of a parameter we sent. If we sent
            # stream_options, retry once without it; _call_adapting remembers
            # that only if the retry succeeds.
            if _STREAM_OPTIONS in kwargs and self._may_reject_stream_options(e):
                kwargs.pop(_STREAM_OPTIONS)
                logger.info(
                    "Stream open for model '%s' failed (%s); retrying once without "
                    "'stream_options'.",
                    model,
                    type(e).__name__,
                )
                return True
            return False
        if param == _STREAM_OPTIONS:
            kwargs.pop(param)
            logger.info("Model '%s' rejected 'stream_options'; retrying without it.", model)
            return True

        self._unsupported_params.setdefault(model, set()).add(param)

        value = kwargs.pop(param)
        renamed = _RENAMED_PARAMS.get(param)
        if renamed:
            # Preserve the caller's intent rather than uncapping the response.
            kwargs[renamed] = value
            logger.warning(
                "Model '%s' rejected '%s'; retrying with '%s' and using it for this "
                "model for the rest of this process.",
                model,
                param,
                renamed,
            )
        else:
            logger.warning(
                "Model '%s' rejected parameter '%s'; retrying without it and omitting "
                "it for this model for the rest of this process.",
                model,
                param,
            )
        return True

    def _server_key(self, model: str) -> tuple[str, str]:
        """Key for the stream_options memo: the server this provider calls, and the model."""
        return (getattr(self, "_base_url", ""), model)

    def _handle_exception(self, e: Exception, model: str) -> None:
        provider = self._provider_label
        ctx: dict[str, Any] = {"model": model, "provider": provider}
        gateway_url = getattr(self, "_gateway_url", None)
        if gateway_url:
            ctx["gateway_url"] = gateway_url
        if isinstance(e, openai.AuthenticationError):
            raise LLMAuthenticationError(
                str(e), model=model, provider=provider, original_error=e, context=ctx
            ) from e
        if isinstance(e, openai.RateLimitError):
            raise LLMRateLimitError(
                str(e), model=model, provider=provider, original_error=e, context=ctx
            ) from e
        if isinstance(e, openai.APITimeoutError):
            raise LLMTimeoutError(
                str(e), model=model, provider=provider, original_error=e, context=ctx
            ) from e
        if isinstance(e, openai.BadRequestError):
            msg = str(e)
            # An unsupported-parameter 400 is NOT a context-length problem, but
            # its message contains "token" (e.g. "'max_tokens' is not supported
            # with this model"), which the substring check below would otherwise
            # misclassify — hiding the real cause behind a context-length error.
            if self._coded_param(e) is None and (
                "context" in msg.lower() or "token" in msg.lower()
            ):
                raise LLMContextLengthError(
                    msg, model=model, provider=provider, original_error=e, context=ctx
                ) from e
            raise LLMInvalidRequestError(
                msg, model=model, provider=provider, original_error=e, context=ctx
            ) from e
        if isinstance(e, (openai.APIConnectionError, openai.InternalServerError)):
            raise LLMServiceUnavailableError(
                str(e), model=model, provider=provider, original_error=e, context=ctx
            ) from e
        raise LLMError(str(e), model=model, provider=provider, original_error=e, context=ctx) from e

    @staticmethod
    def _to_response(raw: Any, kwargs: dict[str, Any]) -> LLMResponse:
        """Build the LLMResponse, undoing the forced-tool delivery if used."""
        response = LLMResponse.from_openai_response(raw)
        if forces_structured_tool(kwargs):
            return unwrap_structured_tool_call(response)
        return response

    def complete(
        self,
        messages: list[dict[str, Any]],
        config: LLMConfig,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        kwargs = self._build_kwargs(config, tools, tool_choice, enforce_schema=True)
        try:
            response = self._call_adapting(
                lambda: self._client.chat.completions.create(messages=messages, **kwargs), kwargs
            )
            self._check_response_content(kwargs["model"], response)
            return self._to_response(response, kwargs)
        except Exception as e:
            self._handle_exception(e, config.model)
            raise

    async def acomplete(
        self,
        messages: list[dict[str, Any]],
        config: LLMConfig,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        kwargs = self._build_kwargs(config, tools, tool_choice, enforce_schema=True)
        try:
            response = await self._acall_adapting(
                lambda: self._async_client.chat.completions.create(messages=messages, **kwargs),
                kwargs,
            )
            self._check_response_content(kwargs["model"], response)
            return self._to_response(response, kwargs)
        except Exception as e:
            self._handle_exception(e, config.model)
            raise

    @staticmethod
    def _accumulate_tool_call(acc: dict[int, dict[str, Any]], raw_tc: Any) -> None:
        """Merge one raw OpenAI tool-call delta into the accumulator dict."""
        idx = raw_tc.index
        if idx not in acc:
            acc[idx] = {"id": "", "name": "", "arguments": "", "extras": {}}
        if raw_tc.id:
            acc[idx]["id"] = raw_tc.id
        if raw_tc.function:
            if raw_tc.function.name:
                acc[idx]["name"] += raw_tc.function.name
            if raw_tc.function.arguments:
                acc[idx]["arguments"] += raw_tc.function.arguments
            # Provider state (e.g. Gemini's thought_signature) rides on whichever
            # delta carries it — usually the first — while later deltas stream
            # only argument text. Merge rather than overwrite so it isn't lost.
            acc[idx]["extras"].update(provider_extras(raw_tc.function))

    @staticmethod
    def _build_tool_calls_from_acc(acc: dict[int, dict[str, Any]]) -> list[ToolCall]:
        return [
            ToolCall(
                id=acc[i]["id"],
                type="function",
                function=FunctionCall(
                    name=acc[i]["name"],
                    arguments=acc[i]["arguments"],
                    **acc[i].get("extras", {}),
                ),
            )
            for i in sorted(acc)
        ]

    def stream(
        self,
        messages: list[dict[str, Any]],
        config: LLMConfig,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        kwargs = self._build_kwargs(config, tools, tool_choice)
        kwargs["stream"] = True
        # Ask for the usage chunk OpenAI-compatible servers send last; see
        # _call_adapting and _retry_mid_stream for servers that reject it.
        if config.stream_include_usage and not self._skips_stream_options(kwargs["model"]):
            kwargs["stream_options"] = {"include_usage": True}
        try:
            # Only the stream *open* is retried by _call_adapting — nothing has been
            # yielded yet, so a retry there cannot emit a chunk twice. An error event
            # read before the first chunk is yielded gets one retry without
            # stream_options (_retry_mid_stream); after that, errors surface.
            mid_stream_error: Exception | None = None
            while True:
                response = self._call_adapting(
                    lambda: self._client.chat.completions.create(messages=messages, **kwargs),
                    kwargs,
                )
                tc_acc: dict[int, dict[str, str]] = {}
                finish_reason: str | None = None
                emitted_content = False
                usage: Usage | None = None
                stream_model: str | None = None  # a tool-call-only turn has no content chunk
                try:
                    for chunk in response:
                        stream_model = chunk.model or stream_model
                        if getattr(chunk, "usage", None):
                            usage = _stream_usage(chunk.usage)
                        choice = chunk.choices[0] if chunk.choices else None
                        delta = choice.delta if choice else None
                        if choice and choice.finish_reason:
                            finish_reason = choice.finish_reason
                        if delta and delta.tool_calls:
                            for raw_tc in delta.tool_calls:
                                self._accumulate_tool_call(tc_acc, raw_tc)
                        if delta and delta.content:
                            emitted_content = True
                            yield StreamChunk(
                                id=chunk.id,
                                model=chunk.model,
                                content=delta.content,
                                role=delta.role,
                                is_finished=False,
                            )
                except Exception as e:
                    if emitted_content or not self._retry_mid_stream(kwargs, e):
                        raise
                    mid_stream_error = e
                    continue
                finally:
                    # Also when the stream ends early or fails mid-body: the chunks
                    # read so far may already name the model. The hook does not read
                    # a streamed body. Each attempt is its own HTTP response and entry.
                    if self._records_gateway_routing:
                        gateway_routing.note_streamed_model(
                            getattr(response, "response", None), stream_model
                        )
                break
            if mid_stream_error is not None:
                self._remember_mid_stream_rejection(kwargs, mid_stream_error)
            if tc_acc:
                yield StreamChunk(
                    model=stream_model,
                    tool_calls=self._build_tool_calls_from_acc(tc_acc),
                    finish_reason=finish_reason or "tool_calls",
                    is_finished=True,
                    usage=usage,
                )
            elif finish_reason:
                # Same silent-empty case as the non-streaming path.
                self._warn_if_budget_consumed(kwargs["model"], finish_reason, emitted_content)
                yield StreamChunk(
                    model=stream_model, finish_reason=finish_reason, is_finished=True, usage=usage
                )
            elif usage:
                yield StreamChunk(model=stream_model, is_finished=True, usage=usage)
        except Exception as e:
            self._handle_exception(e, config.model)
            raise

    async def astream(
        self,
        messages: list[dict[str, Any]],
        config: LLMConfig,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        kwargs = self._build_kwargs(config, tools, tool_choice)
        kwargs["stream"] = True
        # Ask for the usage chunk OpenAI-compatible servers send last; see
        # _call_adapting and _retry_mid_stream for servers that reject it.
        if config.stream_include_usage and not self._skips_stream_options(kwargs["model"]):
            kwargs["stream_options"] = {"include_usage": True}
        try:
            # Retries as in the sync `stream` above.
            mid_stream_error: Exception | None = None
            while True:
                response = await self._acall_adapting(
                    lambda: self._async_client.chat.completions.create(messages=messages, **kwargs),
                    kwargs,
                )
                tc_acc: dict[int, dict[str, str]] = {}
                finish_reason: str | None = None
                emitted_content = False
                usage: Usage | None = None
                stream_model: str | None = None  # a tool-call-only turn has no content chunk
                try:
                    async for chunk in response:
                        stream_model = chunk.model or stream_model
                        if getattr(chunk, "usage", None):
                            usage = _stream_usage(chunk.usage)
                        choice = chunk.choices[0] if chunk.choices else None
                        delta = choice.delta if choice else None
                        if choice and choice.finish_reason:
                            finish_reason = choice.finish_reason
                        if delta and delta.tool_calls:
                            for raw_tc in delta.tool_calls:
                                self._accumulate_tool_call(tc_acc, raw_tc)
                        if delta and delta.content:
                            emitted_content = True
                            yield StreamChunk(
                                id=chunk.id,
                                model=chunk.model,
                                content=delta.content,
                                role=delta.role,
                                is_finished=False,
                            )
                except Exception as e:
                    if emitted_content or not self._retry_mid_stream(kwargs, e):
                        raise
                    mid_stream_error = e
                    continue
                finally:
                    # Also when the stream ends early or fails mid-body: the chunks
                    # read so far may already name the model. The hook does not read
                    # a streamed body. Each attempt is its own HTTP response and entry.
                    if self._records_gateway_routing:
                        gateway_routing.note_streamed_model(
                            getattr(response, "response", None), stream_model
                        )
                break
            if mid_stream_error is not None:
                self._remember_mid_stream_rejection(kwargs, mid_stream_error)
            if tc_acc:
                yield StreamChunk(
                    model=stream_model,
                    tool_calls=self._build_tool_calls_from_acc(tc_acc),
                    finish_reason=finish_reason or "tool_calls",
                    is_finished=True,
                    usage=usage,
                )
            elif finish_reason:
                # Same silent-empty case as the non-streaming path.
                self._warn_if_budget_consumed(kwargs["model"], finish_reason, emitted_content)
                yield StreamChunk(
                    model=stream_model, finish_reason=finish_reason, is_finished=True, usage=usage
                )
            elif usage:
                yield StreamChunk(model=stream_model, is_finished=True, usage=usage)
        except Exception as e:
            self._handle_exception(e, config.model)
            raise
