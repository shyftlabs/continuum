# LLM Module

Unified interface for LLM completions across **OpenAI**, **Anthropic**,
and **Google Gemini**. Calls the provider SDKs directly — **LiteLLM has
been removed** as of commit `657607a`.

What this module gives you:

- A single `LLMClient` with sync, async, streaming, and tool-calling APIs
- Provider routing by model-string prefix
- Automatic structured outputs (JSON mode + Pydantic schemas)
- Proactive context-window compression
- Token-bucket rate limiting
- Automatic Langfuse tracing via the `@observe` decorator
- Auto-load and auto-save conversation history when a `session_id` is in scope

> Most application code never touches `LLMClient` directly — `AgentRunner`
> uses it under the hood. Reach for it directly when you need raw
> completions outside the agent abstraction.

---

## 1 · Provider routing

`from continuum.llm.providers import get_provider`

The router picks a provider purely from the **model string prefix**, in
this order:

| Prefix | Provider | SDK |
|---|---|---|
| `gemini/`, `google/` | `GeminiProvider` | OpenAI SDK against the Gemini OpenAI-compat endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`) |
| `claude/`, `anthropic/`, or starts with `claude-` | `AnthropicProvider` | Anthropic SDK |
| anything else (`gpt-*`, `azure/...`, `openai/...`, …) | `OpenAIProvider` | OpenAI SDK |

Each provider implements:

```python
class BaseProvider(ABC):
    def complete(messages, config, tools=None, tool_choice=None) -> LLMResponse
    async def acomplete(messages, config, tools=None, tool_choice=None) -> LLMResponse
    def stream(messages, config, tools=None, tool_choice=None) -> Iterator[StreamChunk]
    async def astream(messages, config, tools=None, tool_choice=None) -> AsyncIterator[StreamChunk]
```

### Smart Gateway (`SMART_GATEWAY_URL`)

When `SMART_GATEWAY_URL` is set, **every** model routes through the Smart
Gateway (the prefix table above is bypassed, and custom `register_provider()`
entries are shadowed — a one-time warning is logged when that happens). The
gateway is OpenAI-compatible, so the model string must use **the gateway's
own provider ids**, not Continuum's routing prefixes:

- Use `anthropic/…`, `openai/…`, `google/…` — e.g. `anthropic/claude-opus-4-8`.
  Continuum's `claude/…` prefix is **not** a gateway provider id and returns
  `400 model provider is not supported`.
- Provider-qualified names (`anthropic/claude-opus-4-8`) and explicit tiers
  (`auto/<tier>`) pass through **verbatim** — you get exactly that model/tier.
- A **bare** single-segment name (`gpt-4o-mini`) is treated as a routable
  placeholder and replaced with `auto/<tier>` (tier from the router mode); the
  substitution is logged as a `WARNING` so it is never silent.

To disable the gateway (direct provider calls), set `SMART_GATEWAY_URL=`
(empty) in your environment — an empty value is falsy, so routing falls back
to the prefix table. Deleting the var from a shell after it was exported is
not enough if it's still exported elsewhere; prefer the empty value.

Each agent model call carries `body.metadata` for the gateway's cost and
budget reports: `session_id`, `trace_id`, the run's `tags`, and any labels
passed under `gateway_metadata` (sent as strings; the ids win over a label of
the same name). An agent's own `extra_body["metadata"]` is kept and counts as
labels; the caller's labels get the free keys first, and a caller label of the
same name wins over the agent's:

```python
await runner.run(agent, question, metadata={"gateway_metadata": {"org_id": org.id, "fund_id": fund.id}})
```

A handoff target's calls carry the same labels and tags. Nested values are sent
as JSON, or as text when JSON cannot encode them (keys that are not strings, a
value that contains itself). At most 16 keys are sent in all (the ids, tags and
the agent's own metadata count), with keys cut to 64 characters and values to
512; extra labels are dropped. When keys are the same in their first 64
characters, the caller's label is sent; between two of the agent's own keys,
the last one. Tags are sent comma-joined, whole tags only:
tags that would take the value past 512 characters are dropped, and a tag that
contains a comma is skipped. A label named `tags` is never sent for a run that
has tags, even when every tag was dropped. Each of these, and a `gateway_metadata` that is
not a mapping (ignored), is logged as a warning once per run. Labels and
tags leave the process, so keep personal data (names, emails, free text) out of
them; use opaque ids.

Only agent model calls are labelled. Internal model calls carry neither the
labels nor the session or trace id, so per-tenant cost and budgets miss them:
context summaries, handoff history summaries, the parallel merge, the tier
classifier and model-tier fallback, and the planner, router, scatter, debate,
supervised, loop, reflection and memory calls. A forked run
(`runner.fork(...)`, including a workflow's `resume_from`) starts from a fresh
context, so its model calls carry its own run id but no labels or tags.

#### Which model the gateway ran

Each agent or workflow run through the gateway lists what the gateway did in
`response.run_artifacts["gateway_routing"]` (and in the streamed `RUN_END`
event's `data["gateway_routing"]`). There is one entry per HTTP attempt, not
per model call: when the SDK retries (a 503, then a 200), each attempt has its
own entry. A workflow run through `runner.run` or `run_stream` lists its
steps' calls and its own (a merge, a completion check); the steps' own
responses do not repeat them. For `runner.fork` of a workflow, and for a
built-in workflow's `execute()` called directly on a new context, only the
steps' calls are listed, not the workflow's own. A custom workflow's result is attached to only when it is an
`AgentResponse` (on a copy); any other result is returned unchanged. A failed
or cancelled run returns no response, so it lists nothing, and its entries are
removed when it ends. Nothing more is filed under a run that has ended: not a
call whose HTTP response arrives after the run (a step of a cancelled
`ParallelAgent` still in flight), and not, with an application trace context
set, a direct `LLMClient.chat()` after `runner.run()` in the same task, where
the finished run's id is still the current one. A reply that lands while the
run is still going (a branch cut off by a `ParallelAgent` timeout inside a
longer workflow) is listed with that run. A run that starts again with the
same id records again.
Give concurrent runs their own ids: if two runs outside a workflow share one
id at the same time, the first to end stops the other's later calls from
being listed.

```python
resp = await runner.run(agent, "What is NAV?")
for call in (resp.run_artifacts or {}).get("gateway_routing", []):
    print(call.get("served_model"), call.get("router_attempts"), call.get("request_id"))
```

Each entry has whichever of these the gateway sent: `router_mode`,
`router_complexity`, `router_domain`, `router_attempts` (served
`model@provider:status` per attempt, so failovers show), `cache_status`,
`timing` (the gateway's per-phase milliseconds), `ratelimit`, `request_id`
(to find the call in gateway logs) and `status`. `served_model` is the model
named in the reply: read from a non-streamed body, or, for a streamed reply,
from that stream's chunks (tool-call turns and the model-tier router included),
so streams that overlap under one run each name their own model. A stream
that is closed early or fails mid-body still gets the model its chunks named
up to that point.
Timing values that are not finite numbers are dropped.
Nothing is recorded for direct provider calls.

### Provider quirks (handled for you)

- **Gemini** does not support tools and JSON mode simultaneously — the
  framework auto-disables JSON mode when tools are present.
- **Anthropic** uses a different message format (`system` is a top-level
  parameter, tool results are wrapped in user-role messages) — the
  provider transparently translates.
- **Anthropic** requires `max_tokens` — defaults to `4096` if you don't
  set one.

---

## 2 · `LLMClient`

`from continuum.llm import LLMClient`

```python
client = LLMClient(
    config=None,                  # default LLMConfig() if None
    enable_langfuse=True,         # auto-trace via @observe
)
```

### Async API (primary)

```python
response: LLMResponse = await client.chat(
    messages,                     # list[ChatMessage] | list[dict]
    config=None,                  # override default LLMConfig
    tools=None,                   # list[ToolDefinition] | list[dict]
    tool_choice=None,             # "auto" | "required" | "none" | {"function": {"name": ...}}
    *,
    session_id=None,              # auto-load history & save messages
    trace_metadata=None,          # forwarded to Langfuse
    auto_session=True,            # set False to skip session integration
)
```

```python
async for chunk in client.chat_stream(messages, config=None, tools=None, tool_choice=None):
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

### Sync API

```python
response = client.chat_sync(messages, config=None, tools=None, tool_choice=None, trace_metadata=None)

for chunk in client.chat_stream_sync(messages, config=None, tools=None, tool_choice=None):
    print(chunk.content, end="")
```

### Aliases (legacy / convenience)

| Alias | Equivalent |
|---|---|
| `complete()` | `chat_sync()` |
| `stream()` | `chat_stream_sync()` |
| `acomplete()` | `chat()` |

### Utility methods

- `get_model_info(model=None) -> dict` — context-window info (`max_tokens`, `max_input_tokens`, `max_output_tokens`, `effective_input_limit`)
- `get_supported_models() -> list[str]` — known-good model names
- `count_tokens(messages, model=None) -> int` — tiktoken-backed count

### Auto-session behaviour

When `auto_session=True` (the default) **and** a `session_id` is
available (either passed explicitly or set via `trace_context`), the
client:

1. Loads the conversation history from Redis and prepends it to your
   `messages` list.
2. After the response completes, persists both the user input and the
   assistant output back to the session.

Set `auto_session=False` to opt out of this for a specific call.

---

## 3 · `LLMConfig`

`from continuum.llm import LLMConfig`

A Pydantic model with full provider-agnostic settings.

| Field | Type | Default | Notes |
|---|---|---|---|
| `model` | `str` | `settings.default_llm_model` | Routes to provider by prefix |
| `fallback_models` | `list[str]` | `[]` | Tried in order if primary fails (when `enable_fallback=True`) |
| `temperature` | `float` | `settings.default_llm_temperature` | |
| `max_tokens` | `int \| None` | `settings.default_llm_max_tokens` | |
| `top_p` | `float \| None` | `None` | |
| `frequency_penalty` | `float \| None` | `None` | OpenAI-only |
| `presence_penalty` | `float \| None` | `None` | OpenAI-only |
| `stop` | `list[str] \| str \| None` | `None` | Stop sequences |
| `seed` | `int \| None` | `None` | Determinism |
| `timeout` | `int` | `settings.llm_request_timeout` | Per-attempt seconds (not total). The whole call is hard-bounded at ~`timeout × (max_retries + 1)` + backoff via an overall deadline. |
| `max_retries` | `int` | `settings.llm_max_retries` | SDK-level retries per call (wired into the provider client). Set `0` to make `timeout` a true single-attempt ceiling. |
| `enable_fallback` | `bool` | `settings.llm_enable_fallback` | |
| `stream_include_usage` | `bool` | `settings.llm_stream_include_usage` | Send `stream_options.include_usage` on OpenAI-compatible streams. `False` for a server that fails on the field. For agents, set `BaseAgent(stream_include_usage=False)`; `LLMConfig.from_agent_config` carries it (unset follows `LLM_STREAM_INCLUDE_USAGE`) |
| `response_format` | `dict \| type[BaseModel] \| None` | `None` | Structured output |
| `json_mode` | `bool` | `False` | Simple `json_object` mode |
| `user` | `str \| None` | `None` | Forwarded for billing |
| `metadata` | `dict[str, Any]` | `{}` | Trace metadata |
| `api_base` | `str \| None` | `None` | Custom endpoint |
| `api_key` | `str \| None` | `None` | Override env-supplied key |
| `api_version` | `str \| None` | `None` | Azure |
| `custom_llm_provider` | `str \| None` | `None` | Override prefix-based routing |
| `rate_limit_rpm` | `int \| None` | `None` | Activates token-bucket limiter |
| `cache` | `bool` | `False` | Provider-side cache hint |
| `cache_ttl` | `int \| None` | `None` | |

### Methods

- `with_overrides(**kwargs) -> LLMConfig` — copy with patches
- `LLMConfig.from_agent_config(agent) -> LLMConfig` — derive from a `BaseAgent`, including JSON-mode setup

### Rate limiting

```python
LLMConfig(model="gpt-4o-mini", rate_limit_rpm=60)   # ≤ 60 RPM
```

Internally `_LLMRateLimiter` does token-bucket math; if the bucket is
empty, `client.chat()` blocks until a token frees up. Useful for
respecting tier limits without trial-and-error 429s.

---

## 4 · Types

`from continuum.llm import ChatMessage, LLMResponse, StreamChunk, Usage,
                              FunctionCall, FunctionDefinition,
                              ToolCall, ToolDefinition`

### `ChatMessage`
```python
ChatMessage(
    role="system" | "user" | "assistant" | "tool" | "function",
    content: str | None = None,
    name: str | None = None,
    tool_calls: list[ToolCall] | None = None,
    tool_call_id: str | None = None,
    function_call: FunctionCall | None = None,
)
```

### `LLMResponse`
- `id`, `model`, `content`, `role`
- `tool_calls: list[ToolCall] | None`
- `function_call: FunctionCall | None`
- `usage: Usage | None`
- `finish_reason: str | None`
- `raw_response: dict | None` — provider-native payload

### `StreamChunk`
- `id`, `model`, `content`, `role`
- `tool_calls: list[ToolCall] | None`
- `finish_reason: str | None`
- `is_finished: bool`
- `usage: Usage | None` — on the closing chunk of an OpenAI-compatible stream

OpenAI-compatible providers send `stream_options.include_usage` on every stream so the
closing chunk carries token usage. If the stream fails to open with a 400, 422 or 501
(or a 500 that names `stream_options`), the call is retried once without the field. If
that retry opens, the server and model are remembered for the rest of the process and
later streams to them skip the field (and report no usage) for one hour, after which it
is sent again, so a server that gains support gets usage back without a restart. If the
retry fails too, its error is raised and nothing is remembered.

A server that accepts the request and rejects the field in an error event (a 200, then
an SSE error) is retried once without the field if the event arrives before the first
chunk is yielded; the skip is remembered only if that retry completes and the event named
`stream_options` or `include_usage`. Once a chunk has been yielded, a retry could repeat
output, so the error is raised. For such a server set `LLM_STREAM_INCLUDE_USAGE=false`,
`BaseAgent(stream_include_usage=False)` or `LLMConfig(stream_include_usage=False)`.

### `ToolDefinition`
```python
ToolDefinition(
    type="function",
    function=FunctionDefinition(name=..., description=..., parameters={...}),
)
```

### `Usage`
`prompt_tokens`, `completion_tokens`, `total_tokens`, `cache_read_tokens`,
`cache_write_tokens`. The two cache counts are prompt tokens read from and
written to the provider's prompt cache; both are part of `prompt_tokens` (for
Anthropic too, whose own `input_tokens` leaves them out).

---

## 5 · Structured outputs

Three ways to ask for structured output, in increasing strictness:

### 5.1 Plain JSON mode
```python
config = LLMConfig(model="gpt-4o-mini", json_mode=True)
resp = await client.chat(messages, config=config)
# resp.content is valid JSON; you parse it.
```

### 5.2 JSON Schema (dict)
```python
schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
config = LLMConfig(model="gpt-4o-mini", response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}})
resp = await client.chat(messages, config=config)
```

### 5.3 Pydantic model (recommended)
```python
from pydantic import BaseModel

class Result(BaseModel):
    sentiment: str
    confidence: float
    topics: list[str]

config = LLMConfig(model="gpt-4o-mini", response_format=Result)
resp = await client.chat(messages, config=config)
parsed = Result.model_validate_json(resp.content)
```

When using `BaseAgent`, `output_schema=Result` is the equivalent —
`AgentRunner` parses the response for you and returns it on
`response.structured_output`.

### 5.4 How the schema is enforced, per provider

`response_format` is OpenAI's parameter. Providers that cannot accept it are
sent the same requirement in their own dialect, so a schema means the same
thing everywhere:

| Provider | How the schema travels |
|---|---|
| OpenAI | `response_format: json_schema` — constrains decoding |
| Gemini | the same, via its OpenAI-compatible endpoint |
| Anthropic | a forced tool call whose `input_schema` is your schema |
| Bedrock (through the gateway) | a forced tool call — the gateway's Converse translation has no `response_format` entry, so a schema sent that way never reaches AWS |

Anything else falls back to the universal floor: the shape is described in the
prompt and parsed back out of the reply, with retries. That is weaker — retried,
not prevented — so every call logs which of the two applies.

Two cases keep the prompt floor even on a provider that could enforce:

- **The agent has tools.** Forcing the synthetic tool would take the caller's
  own tools off the table.
- **Streaming.** A forced tool streams tool-call deltas and no text.

The gateway's forced-tool path applies only to a model pinned as
`bedrock/…`. With `auto/<tier>` the gateway picks the model *after* the request
is built, so the target provider is unknowable in advance.

### Capability checks

```python
from continuum.llm.utils import supports_tools_with_json_mode
```

- `supports_tools_with_json_mode(model, custom_llm_provider=None)` — `False` for Gemini and Vertex (mutually exclusive features).
- `provider.supports_native_schema()` — whether that provider can enforce a schema at all. Ask the provider; the model-name allowlists that used to live in `llm.utils` are gone (nothing consulted them and they went stale).

---

## 6 · Context window management

`from continuum.llm import (
    ContextWindowManager, ModelLimits, TruncationStrategy,
    get_context_window_manager,
)`

### `ContextWindowManager`

Hardcoded limits per model. Usage:

```python
mgr = get_context_window_manager()
limits = mgr.get_model_limits("gpt-4o-mini")          # ModelLimits
mgr.count_tokens(messages, "gpt-4o-mini")             # int
mgr.will_exceed_limit(messages, "gpt-4o-mini")        # bool
truncated, result = mgr.truncate_messages(messages, "gpt-4o-mini",
                                          strategy=TruncationStrategy.SMART)
```

Strategies: `OLDEST_FIRST`, `KEEP_SYSTEM_AND_RECENT`, `SMART`, `NONE`.

Built-in limits include GPT-4o (128K), Claude Sonnet/Opus/Haiku (200K),
Gemini 2.5 family (1M), older Gemini Pro (32K), GPT-3.5 (16K), GPT-4
(8K). 25% of the window is reserved for the response by default
(`response_buffer_percent=0.25`).

### Proactive compression — `ProgressiveContextManager`

`from continuum.llm import (
    ContextManagementConfig, ProgressiveContextManager,
    CompressionStrategy, CompressionResult,
    get_progressive_context_manager,
)`

The agent runner automatically calls `compress_if_needed()` before each
LLM call when context approaches the threshold.

```python
from continuum.llm.context_management import ContextManagementConfig

cfg = ContextManagementConfig(
    enabled=True,
    compression_threshold=0.8,           # at 80% of window
    summarization_model="gpt-4o-mini",
    summarization_temperature=0.1,
    summarization_timeout=30,
    summarization_max_retries=2,
    summarization_max_tokens=None,       # None = DEFAULT_LLM_MAX_TOKENS
    keep_recent_messages=10,
    compression_strategy=CompressionStrategy.SMART,   # SUMMARIZE_OLD | TRUNCATE_OLDEST | SMART
    enable_caching=True,
    cache_ttl_seconds=3600,
)

mgr = get_progressive_context_manager(config=cfg)
new_messages, result = await mgr.compress_if_needed(messages, model="gpt-4o-mini")
```

`CompressionResult` reports `original_token_count`,
`compressed_token_count`, `was_compressed`, `strategy_used`,
`compression_ratio`, `latency_ms`, `cache_hit`, etc.

To override per-agent: set `agent.config.context_management = cfg`. The
runner applies it both when it builds the agent's messages and in the
compression pass inside `LLMClient.chat()` / `chat_stream()` on each turn.
`get_progressive_context_manager()` returns one manager per process, and
`compress_if_needed(config=None)` falls back to that manager's config, and so
do both passes for an agent that sets no `context_management`. A direct
`LLMClient.chat()` / `chat_stream()` call can pass `context_config=cfg`.

### Headroom compression (optional)

Headroom is an optional, **per-turn** compression engine that shrinks
bulky tool output — logs, tables, search / RAG dumps, prose — *before*
it reaches the model, and collapses stale or redundant file reads.
Unlike the summarizer above, it never rewrites earlier messages, so the
provider's prompt cache stays warm. It compresses tool results (and,
opt-in, assistant text); system and user messages are left intact. Off
by default.

It **complements** the `ProgressiveContextManager` rather than replacing
it: Headroom runs every turn (cheap, cache-friendly), while
`HEADROOM_CONTEXT_THRESHOLD` (default `0.92`) raises the summarizer's
trigger so the heavier, history-rewriting summarizer fires only as a
last resort behind Headroom.

Two modes via `HEADROOM_MODE`:

- **`local`** (default) — in-process (`import headroom`); install the
  `[headroom-local]` extra (add `-ml` for prose / Kompress).
- **`endpoint`** — HTTP to a `headroom proxy` sidecar (one engine serves
  many workers); set `HEADROOM_MODE=endpoint` + `HEADROOM_API_BASE`.

Enable with `HEADROOM_ENABLED=true`. See
[`installation.md`](installation.md) for the full `HEADROOM_*` env-var
reference, and `docs/index.html` (Run Agents → Headroom Compression) for
the sidecar walkthrough and the transform reference.

---

## 7 · Tracing & callbacks

`from continuum.llm.callbacks import (
    setup_langfuse, get_langfuse_callback, get_langfuse_metadata,
    trace_context, set_trace_context, get_trace_context, clear_trace_context,
    flush_langfuse, shutdown_langfuse,
    LangfuseTraceContext,
)`

Every LLM call is wrapped in `@observe(name="llm_chat")` and
automatically nests under any active span. To explicitly scope a series
of calls to a single trace:

```python
from continuum.llm.callbacks import trace_context

with trace_context(trace_id="my-trace-id"):
    a = await client.chat(messages_a)
    b = await client.chat(messages_b)
```

`LangfuseTraceContext` wraps a higher-level Langfuse trace:

```python
with LangfuseTraceContext(name="customer-support-flow",
                          user_id="u1", session_id="s1",
                          metadata={"tier": "pro"}):
    ...
```

`flush_langfuse()` and `shutdown_langfuse()` are normally handled by
`OrchestratorLifecycle.shutdown()` — call them yourself only if you
manage observability outside the lifecycle manager.

---

## 8 · Exception hierarchy

`from continuum.llm import (
    LLMError, LLMAuthenticationError, LLMRateLimitError,
    LLMTimeoutError, LLMContextLengthError, LLMInvalidRequestError,
    LLMServiceUnavailableError, LLMFallbackExhaustedError,
    LLMToolCallError, LLMStreamingError, LLMContentFilterError,
)`

Each provider maps native SDK exceptions into this hierarchy, so your
error-handling code is provider-agnostic.

---

## 9 · Examples

### 9.1 Direct chat (no agent)

```python
import asyncio
from continuum.llm import LLMClient, LLMConfig, ChatMessage

async def main():
    client = LLMClient()
    resp = await client.chat(
        [ChatMessage(role="user", content="Capital of France?")],
        config=LLMConfig(model="gpt-4o-mini", temperature=0.1),
    )
    print(resp.content, "—", resp.usage.total_tokens, "tokens")

asyncio.run(main())
```

### 9.2 Tool calling

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}]

resp = await client.chat(messages, tools=tools, tool_choice="auto")
if resp.tool_calls:
    for tc in resp.tool_calls:
        print(tc.function.name, tc.function.arguments)
```

### 9.3 Streaming

```python
async for chunk in client.chat_stream(messages):
    if chunk.content:
        print(chunk.content, end="", flush=True)
    if chunk.is_finished:
        print()
```

### 9.4 Per-call rate limit

```python
cfg = LLMConfig(model="gpt-4o-mini", rate_limit_rpm=10)
for prompt in big_batch:
    await client.chat([ChatMessage(role="user", content=prompt)], config=cfg)
```

---

## 10 · Gotchas

- **No LiteLLM imports anywhere** — searches like `from litellm import ...`
  will fail. Use `LLMClient` (or call the provider SDKs directly if you
  must).
- **`OPENAI_API_KEY` is required by default** even when using Anthropic or
  Gemini, because mem0's default embedder *and* fact-extraction LLM are
  OpenAI. To avoid it, switch `EMBEDDER_PROVIDER` to non-OpenAI for embeddings
  and route memory's LLM through the Smart Gateway (mem0's fact-extraction call
  shape is reliably accepted only by OpenAI-family, so a bare non-OpenAI
  `MEMORY_LLM_MODEL` may `400`), or disable long-term memory: see
  [`memory.md`](memory.md).
- **Anthropic + JSON mode**: Claude has no native `response_format`, so a
  schema is sent as a forced tool call instead (see 5.4) — you get the same
  guarantee, and `resp.content` still holds the JSON. Bare `json_mode=True`
  names no shape, so it stays a system-prompt instruction.
- **Gemini + tools + JSON**: not supported simultaneously; the framework
  drops `json_mode` automatically when `tools` are present.
- **Built-in providers are reused within an event loop.** Inside a running
  loop, `get_provider()` returns the same OpenAI, Anthropic, Gemini or Smart
  Gateway provider for the same client settings, so calls keep their
  connections. Calls outside a loop get a new provider each time. A loop's
  providers are dropped when the loop is closed, when its thread asks for a
  provider from another loop (so a loop that is finished and never closed
  does not hold them), or when that thread has ended. A thread that keeps its
  own loop and calls `run_until_complete()` per request keeps its providers
  between requests. Providers are built outside the internal lock, so one
  thread building a provider does not hold up `get_provider()` in others.
  Consequences:
  - Everything read when a provider is built stays fixed in it until the
    provider is dropped or `clear_provider_cache()` is called: a key read from
    the environment, `CONTINUUM_TIMING_LOG`, the proxy variables
    (`HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`) and the SDK's own defaults such
    as `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL`. After changing any of them in
    a running process, call `clear_provider_cache()`.
  - Calls in one loop with the same client settings share one SDK client, so
    they share its connection pool: at most 1,000 requests in flight at once
    (the OpenAI and Anthropic SDK default); more wait for a free connection.
    Before, each call had its own client, so there was no shared limit. To
    allow more, use more client settings or loops, or build your own client
    with a larger `httpx` limit.
  - A test that patches `OpenAI` / `AsyncOpenAI` (or the Anthropic client)
    can get a provider an earlier test built in the same loop, with that
    test's mock. Clear the cache around each test:

    ```python
    import pytest
    from continuum.llm.providers import clear_provider_cache

    @pytest.fixture(autouse=True)
    def _fresh_providers():
        clear_provider_cache()
        yield
        clear_provider_cache()
    ```
- **`session_id` in `chat()`** triggers automatic Redis history loading
  *and* persistence. Pass `auto_session=False` if you want to manage
  history yourself.
