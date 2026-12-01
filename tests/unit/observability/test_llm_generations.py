"""Model calls are traced as generations with model and usage, so Langfuse can price them.

Before this, every LLM call was a plain span: Langfuse showed the call but no
model, no token counts and therefore no cost.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from continuum.llm.types import StreamChunk
from continuum.observability.decorators import observe
from continuum.observability.trace_context import restore_trace_context, set_trace_context


def _trace():
    trace = MagicMock(name="trace")
    obs = MagicMock(name="observation")
    trace.generation.return_value = obs
    trace.span.return_value = obs
    token = set_trace_context(trace_id="t1", trace_client=trace)
    return trace, obs, token


def _response():
    return SimpleNamespace(
        model="gpt-4o-mini-2024-07-18",
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150),
        content="ok",
    )


async def test_async_call_is_a_generation_with_model_and_usage():
    @observe(name="llm_chat", as_type="generation")
    async def chat():
        return _response()

    trace, obs, token = _trace()
    try:
        await chat()
    finally:
        restore_trace_context(token)

    trace.generation.assert_called_once()
    trace.span.assert_not_called()
    end = obs.end.call_args.kwargs
    assert end["model"] == "gpt-4o-mini-2024-07-18"
    assert end["usage_details"] == {"input": 120, "output": 30, "total": 150}
    # Langfuse v2 servers read only `usage`
    assert end["usage"] == {"input": 120, "output": 30, "total": 150, "unit": "TOKENS"}


def test_sync_call_is_a_generation():
    @observe(name="llm_chat_sync", as_type="generation")
    def chat():
        return _response()

    trace, obs, token = _trace()
    try:
        chat()
    finally:
        restore_trace_context(token)
    assert obs.end.call_args.kwargs["usage_details"]["total"] == 150


async def test_stream_records_usage_from_closing_chunk_and_first_token_time():
    # The closing chunk's usage comes with the streamed-usage fix (StreamChunk.usage);
    # any chunk object carrying .usage / .model is read the same way.
    @observe(name="llm_chat_stream", capture_output=False, as_type="generation")
    async def stream():
        yield SimpleNamespace(content="He", model="gpt-4o-mini-2024-07-18", usage=None)
        yield SimpleNamespace(content="llo", model=None, usage=None)
        yield SimpleNamespace(
            content=None,
            model=None,
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )

    trace, obs, token = _trace()
    try:
        assert [c.content async for c in stream()] == ["He", "llo", None]
    finally:
        restore_trace_context(token)

    end = obs.end.call_args.kwargs
    assert end["model"] == "gpt-4o-mini-2024-07-18"
    assert end["usage_details"] == {"input": 10, "output": 2, "total": 12}
    assert end["completion_start_time"] is not None
    assert "output" in end and end["output"] is None  # stream content still not captured


async def test_stream_without_usage_names_the_model_in_metadata_only():
    # A model without usage makes a Langfuse v2 server estimate tokens from the
    # truncated input and store a wrong cost, so the model goes in metadata.
    @observe(name="llm_chat_stream", capture_output=False, as_type="generation")
    async def stream():
        yield StreamChunk(content="x", model="m-1")

    trace, obs, token = _trace()
    try:
        [c async for c in stream()]
    finally:
        restore_trace_context(token)
    end = obs.end.call_args.kwargs
    assert "model" not in end
    assert "usage_details" not in end and "usage" not in end
    assert end["metadata"]["model"] == "m-1"


async def test_stream_closed_before_usage_chunk_has_no_model():
    @observe(name="llm_chat_stream", capture_output=False, as_type="generation")
    async def stream():
        yield StreamChunk(content="He", model="m-1")
        yield StreamChunk(content="llo", model="m-1")
        # The closing chunk with usage, never reached here.
        yield SimpleNamespace(
            content=None,
            model="m-1",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )

    trace, obs, token = _trace()
    try:
        gen = stream()
        assert (await gen.__anext__()).content == "He"
        await gen.aclose()  # consumer stops before the usage chunk
    finally:
        restore_trace_context(token)
    obs.end.assert_called_once()
    end = obs.end.call_args.kwargs
    assert "model" not in end and "usage_details" not in end
    assert end["metadata"]["model"] == "m-1"


async def test_plain_spans_are_unchanged():
    @observe(name="tool")
    async def tool():
        return _response()

    trace, obs, token = _trace()
    try:
        await tool()
    finally:
        restore_trace_context(token)
    trace.span.assert_called_once()
    trace.generation.assert_not_called()
    end = obs.end.call_args.kwargs
    assert "model" not in end and "usage_details" not in end


def test_llm_client_calls_are_generations():
    import inspect

    from continuum.llm import client

    source = inspect.getsource(client)
    for name in ("llm_chat", "llm_chat_sync", "llm_chat_stream", "llm_chat_stream_sync"):
        assert f'name="{name}"' in source
    assert source.count('as_type="generation"') == 4


def test_tracing_failure_never_breaks_the_call():
    @observe(name="llm_chat_sync", as_type="generation")
    def chat():
        return SimpleNamespace(model=None, usage=object())

    trace, obs, token = _trace()
    try:
        assert chat().model is None
    finally:
        restore_trace_context(token)


def test_provider_without_generations_still_gets_a_span():
    # A custom provider that declares only TRACE and SPAN got llm_chat_sync as a
    # span before; it keeps getting it, with plain end() fields.
    from continuum.observability.provider_manager import ProviderManager
    from continuum.observability.providers.base import ProviderCapabilities

    obs = MagicMock(name="span")
    provider = MagicMock(name="provider")
    provider.supports_feature.side_effect = lambda f: f in {
        ProviderCapabilities.TRACE,
        ProviderCapabilities.SPAN,
    }
    provider.span.return_value = obs
    registry = MagicMock()
    registry.get_enabled.return_value = {"custom": provider}

    @observe(name="llm_chat_sync", as_type="generation")
    def chat():
        return _response()

    token = set_trace_context(trace_id="t1")
    try:
        with patch(
            "continuum.observability.provider_manager.get_provider_manager",
            return_value=ProviderManager(registry=registry),
        ):
            chat()
    finally:
        restore_trace_context(token)
    provider.span.assert_called_once()
    provider.generation.assert_not_called()
    end = obs.end.call_args.kwargs
    assert "model" not in end and "usage_details" not in end


# --- Prompt caching, API keys and span-style backends (final review round) ---
#
# These run the real LLMClient.chat_sync and the real provider; the SDK parses
# the provider's own JSON (OpenAI: only the HTTP transport is replaced).


def _http(payload: dict, seen: list | None = None):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(200, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _anthropic_provider(payload: dict):
    # The SDK's own Message type, parsed from the API's JSON; only the network
    # call is replaced (the SDK's HTTP client class differs across versions).
    from anthropic.types import Message

    from continuum.llm.providers.anthropic_provider import AnthropicProvider

    provider = AnthropicProvider(api_key="test-key")
    provider._client = MagicMock()
    provider._client.messages.create.return_value = Message.model_validate(payload)
    return provider


def _openai_provider(payload: dict, seen: list | None = None):
    from openai import OpenAI

    from continuum.llm.providers.openai_provider import OpenAIProvider

    provider = OpenAIProvider(api_key="test-key")
    provider._client = OpenAI(api_key="test-key", http_client=_http(payload, seen))
    return provider


def _chat_sync(provider, config):
    from continuum.llm.client import LLMClient

    with patch("continuum.llm.client.setup_langfuse"):
        client = LLMClient(enable_langfuse=False)
    trace, obs, token = _trace()
    try:
        with patch("continuum.llm.client.get_provider", return_value=provider):
            response = client.chat_sync([{"role": "user", "content": "hi"}], config=config)
    finally:
        restore_trace_context(token)
    return response, trace, obs


_ANTHROPIC_CACHED = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-3-5-haiku-20241022",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 20,
        "output_tokens": 5,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 300,
    },
}


def test_anthropic_cache_tokens_are_counted_and_priced_apart():
    # Anthropic's input_tokens excludes cache reads and writes, so they were not
    # counted at all and the cost was understated.
    from continuum.llm.config import LLMConfig

    response, _, obs = _chat_sync(
        _anthropic_provider(_ANTHROPIC_CACHED), LLMConfig(model="claude-3-5-haiku-20241022")
    )
    assert response.usage.prompt_tokens == 1320
    assert response.usage.total_tokens == 1325
    assert response.usage.cache_read_tokens == 1000
    assert response.usage.cache_write_tokens == 300

    end = obs.end.call_args.kwargs
    assert end["usage_details"] == {
        "input": 20,
        "input_cache_read": 1000,
        "input_cache_creation": 300,
        "output": 5,
        "total": 1325,
    }
    # A v2 server reads only `usage`, which has no cache split: whole prompt as input.
    assert end["usage"] == {"input": 1320, "output": 5, "total": 1325, "unit": "TOKENS"}


def test_anthropic_without_cache_is_unchanged():
    from continuum.llm.config import LLMConfig

    payload = {**_ANTHROPIC_CACHED, "usage": {"input_tokens": 20, "output_tokens": 5}}
    response, _, obs = _chat_sync(_anthropic_provider(payload), LLMConfig(model="claude-x"))
    assert response.usage.prompt_tokens == 20
    assert obs.end.call_args.kwargs["usage_details"] == {"input": 20, "output": 5, "total": 25}


_OPENAI_CACHED = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o-mini-2024-07-18",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 1200,
        "completion_tokens": 10,
        "total_tokens": 1210,
        "prompt_tokens_details": {"cached_tokens": 1024},
    },
}


def test_openai_cached_tokens_are_split_out_of_input():
    # OpenAI counts cached tokens inside prompt_tokens; with no breakdown they
    # were all priced at the full input rate (overstated).
    from continuum.llm.config import LLMConfig

    response, _, obs = _chat_sync(_openai_provider(_OPENAI_CACHED), LLMConfig(model="gpt-4o-mini"))
    assert response.usage.prompt_tokens == 1200
    assert response.usage.cache_read_tokens == 1024

    end = obs.end.call_args.kwargs
    assert end["usage_details"] == {
        "input": 176,
        "input_cache_read": 1024,
        "output": 10,
        "total": 1210,
    }
    assert end["usage"] == {"input": 1200, "output": 10, "total": 1210, "unit": "TOKENS"}


def test_per_call_api_key_never_reaches_the_trace():
    # The observation input renders LLMConfig with str(), which included
    # api_key='...' when a per-call key was set.
    from continuum.llm.config import LLMConfig

    secret = "sk-per-call-secret-0123456789"
    seen: list = []
    config = LLMConfig(model="gpt-4o-mini", api_key=secret)
    _, trace, obs = _chat_sync(_openai_provider(_OPENAI_CACHED, seen), config)

    sent_to_trace = repr(trace.generation.call_args_list) + repr(obs.end.call_args_list)
    assert secret not in sent_to_trace
    assert "gpt-4o-mini" in repr(trace.generation.call_args.kwargs["input"])  # config is there
    assert secret not in str(config) and secret not in repr(config)
    assert config.api_key == secret  # still usable by the provider


def test_backend_with_span_style_end_still_gets_its_observation_ended():
    # A custom backend that declares generations but whose end() takes only span
    # fields raised TypeError on every model call and was never ended.
    class SpanStyleObservation:
        def __init__(self):
            self.ended: list[dict] = []

        def end(self, *, output=None, metadata=None, level=None, status_message=None):
            self.ended.append({"output": output, "metadata": metadata, "level": level})

    trace = MagicMock(name="trace")
    obs = SpanStyleObservation()
    trace.generation.return_value = obs

    @observe(name="llm_chat_sync", as_type="generation")
    def chat():
        return _response()

    token = set_trace_context(trace_id="t1", trace_client=trace)
    try:
        chat()
    finally:
        restore_trace_context(token)
    assert len(obs.ended) == 1
    assert obs.ended[0]["level"] == "DEFAULT"
