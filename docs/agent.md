# Agent Module

The agent module is the heart of Continuum. It defines the `BaseAgent`
abstraction, the `AgentRunner` execution engine, all nine workflow
patterns (Router/Sequential/Parallel/Loop/Reflection/Planner/Debate/
Scatter/SupervisedSequential), agent-to-agent **handoffs** with
history summarization, durable run state, and the lifecycle hooks that
let you observe or extend everything.

---

## 1 · Quick start

```python
import asyncio
from continuum.agent import BaseAgent, AgentRunner

async def main():
    agent = BaseAgent(
        name="hello-agent",
        instructions="You are a friendly assistant.",
        model="gpt-4o-mini",
    )
    runner = AgentRunner()
    response = await runner.run(agent, "Hi!")
    print(response.content)

asyncio.run(main())
```

`AgentRunner.run()` returns an `AgentResponse` containing `content`,
`structured_output` (if you set `output_schema`), `usage`, `tool_calls`,
`run_artifacts`, `latency_ms`, and the full handoff chain.

---

## 2 · `BaseAgent`

`from continuum.agent import BaseAgent`

A `@dataclass` describing an agent. Every parameter has a sensible
default — only `name` is required.

| Field | Type | Default | Purpose |
|---|---|---|---|
| `name` | `str` | required | Unique id; matches `[A-Za-z0-9_-]+` |
| `instructions` | `str` | `""` | System prompt; supports `{slot}` template variables |
| `description` | `str` | `""` | Short blurb shown when this agent is referenced as a tool/route |
| `model` | `str` | `settings.default_llm_model` | LLM model — provider routing is by prefix (see [`llm.md`](llm.md)) |
| `temperature` | `float` | `0.7` | Sampling temperature |
| `max_tokens` | `int \| None` | `None` | Response cap |
| `tools` | `list[ToolDefinition] \| list[dict]` | `[]` | Pre-shaped tool definitions for the LLM |
| `tool_executor` | `ToolExecutor \| None` | `None` | Override the runner's executor for this agent |
| `mcp_servers` | `list[MCPServer]` | `[]` | MCP servers — tools are auto-discovered |
| `policy_store` | `PolicyStore \| None` | `None` | Access-control policies for tool/memory calls. `None` = no authorization (fail-open); wire `PolicyStore.default_deny([...])` to fail closed. See [Security](#security-posture) |
| `handoffs` | `list[Handoff]` | `[]` | Allowed agent-to-agent transitions |
| `memory_config` | `AgentMemoryConfig` | `AgentMemoryConfig()` | Memory search/store behavior |
| `config` | `AgentConfig` | `AgentConfig()` | Run-level config (max_turns, ReAct, scanners, …) |
| `output_schema` | `type[BaseModel] \| None` | `None` | Pydantic model for validated structured output |
| `enable_json_mode` | `bool` | `False` | **Deprecated** — use `output_schema`. Requests JSON without validating it |
| `json_schema` | `dict \| type[BaseModel] \| None` | `None` | **Deprecated** — use `output_schema` |
| `json_strict` | `bool` | `True` | Strict JSON validation (applies to the deprecated `json_schema`) |
| `input_schema` | `type[BaseModel] \| None` | `None` | Validate user input against this schema |
| `template_vars` | `dict[str, Any]` | `{}` | Static slots resolved into `instructions` (e.g. `{company}`) |
| `examples` | `list[dict[str, str]]` | `[]` | Few-shot pairs `[{"input": ..., "output": ...}]` |
| `instruction_modifiers` | `list[Callable[[str, RunContext], str]]` | `[]` | Dynamic prompt rewrites at runtime |
| `on_start` | `Callable[[BaseAgent, dict], None] \| None` | `None` | Hook before run |
| `on_end` | `Callable[[BaseAgent, dict], None] \| None` | `None` | Hook after run |
| `on_error` | `Callable[[BaseAgent, Exception, dict], None] \| None` | `None` | Hook on error |
| `on_tool_call` | `Callable[[BaseAgent, str, dict], None] \| None` | `None` | Hook before each tool call |
| `on_handoff` | `Callable[[BaseAgent, str, dict], None] \| None` | `None` | Hook when handing off |
| `metadata` | `dict[str, Any]` | `{}` | Free-form metadata (forwarded to traces) |
| `tags` | `list[str]` | `[]` | Tags forwarded to traces |

### Methods

| Method | Returns | Description |
|---|---|---|
| `system_prompt` *(property)* | `str` | Resolved prompt without runtime context |
| `resolve_system_prompt(context=None)` | `str` | Resolves with template vars + few-shot + modifiers |
| `get_tools_for_llm()` | `list[dict]` | All tools (incl. handoffs and `think`) shaped for the LLM |
| `get_handoff(target_name)` | `Handoff \| None` | Lookup handoff by target |
| `can_handoff_to(target_name)` | `bool` | True if a matching handoff is configured |
| `is_handoff_tool_call(tool_name)` | `tuple[bool, str \| None]` | Detect if a tool call is actually a handoff |
| `clone(**overrides)` | `BaseAgent` | Deep copy with overrides |
| `to_dict()` | `dict` | Serializable representation |
| `to_tool_definition(description=None)` | `dict` | Wrap this agent so another agent can call it as a tool |

### `create_agent` factory

Sugar for the common case:

```python
from continuum.agent import create_agent, MemoryScope

agent = create_agent(
    name="support",
    instructions="Help the customer.",
    model="gpt-4o-mini",
    tools=[...],
    handoffs=[...],
    memory_scope=MemoryScope.USER,
    store_memories=True,
    search_memories=True,
    output_schema=None,
)
```

### `agent_as_tool`

Wrap one agent as a callable tool for another agent (multi-agent
delegation without explicit handoffs):

```python
from continuum.agent import agent_as_tool

researcher_tool = agent_as_tool(researcher, description="Research a topic")
writer = BaseAgent(name="writer", tools=[researcher_tool], ...)
```

---

## 3 · `AgentRunner`

`from continuum.agent import AgentRunner`

```python
runner = AgentRunner(
    container=None,                  # DI container; defaults to global
    llm_client=None,                 # Override LLM client
    memory_client=None,              # Override memory
    session_client=None,             # Override session
    tool_executor=None,              # Override tool executor
    tracing_manager=None,            # Override tracing
    state_manager=None,              # Override RunStateManager (durable runs)
    config=None,                     # RunnerConfig() — see below
    agent_registry=None,             # {name: BaseAgent} for handoff resolution
)
```

### `run()` (non-streaming)

```python
response: AgentResponse = await runner.run(
    agent,
    input,                           # str | list[dict] | list[ChatMessage]
    *,
    session_id=None,                 # Redis history key
    user_id=None,                    # Memory scoping
    context=None,                    # Pre-built RunContext
    max_turns=None,                  # Override agent.config.max_turns
    trace_id=None,                   # Pre-existing trace
    metadata=None,                   # Forwarded to traces
    tags=None,                       # Forwarded to traces
)
```

### `run_stream()`

```python
from continuum.agent import EventType

async for event in runner.run_stream(agent, "Tell me a story"):
    if event.type == EventType.CONTENT_DELTA:
        print(event.data["content"], end="", flush=True)
    elif event.type == EventType.TOOL_CALL_START:
        ...
```

> **Close the stream if you stop early.** `run_stream()` makes the agent's
> `context_management` the active one for the compression pass inside
> `LLMClient.chat()` / `chat_stream()`, and restores the previous one when the
> stream ends. If you `break` out of the loop, the stream ends only when it is
> closed; left to garbage collection, the restore cannot run in your task, so
> the agent's config stays active there and a later direct `LLMClient.chat()`
> in the same task (a CLI loop, a queue worker) uses it. Wrap the stream in
> `contextlib.aclosing()`:
>
> ```python
> from contextlib import aclosing
>
> async with aclosing(runner.run_stream(agent, "Tell me a story")) as stream:
>     async for event in stream:
>         if event.type == EventType.CONTENT_COMPLETE:
>             break
> ```
>
> Known limits, none of which raises; the compression pass then uses another
> context config: driving the stream with a new task per `__anext__()` (for
> example a heartbeat with `asyncio.wait`) makes `chat_stream()` see no agent
> config, so the process-wide one is used; two streams advanced alternately in
> one task see each other's config; and your own `LLMClient.chat()` call
> between events runs with the streaming agent's config. Pass
> `context_config=` to such a call to choose its config.

> Workflow agents (Sequential, Reflection, …) have no token-level stream — their
> orchestration runs in `execute()` and returns a complete result. `run_stream()`
> runs them to completion and emits the final result as a single
> `CONTENT_DELTA` + `CONTENT_COMPLETE`, still wrapped in the normal
> `RUN_START … RUN_END` events, so streaming callers keep working.

Pass `stream_steps=True` to see a workflow's progress while it runs. Each step
then sends `AGENT_START`, its tool calls (`TOOL_CALL_START` / `TOOL_CALL_END`
with `tool_name` and `success`) and `AGENT_END` (with the step's `content` and
`status`) as it happens, ahead of the final result. Step events carry
`data["step"] = True` and `data["workflow"]` (the workflow's name), and use the
workflow's `run_id`; `event.agent_name` is the step's agent. The final answer
still arrives as the workflow's own `CONTENT_DELTA` / `CONTENT_COMPLETE`, so a UI
that shows text should skip step events or show them as progress:

```python
async for event in runner.run_stream(pipeline, "Analyse fund X", stream_steps=True):
    if event.data.get("step"):
        if event.type == EventType.AGENT_START:
            show_progress(f"{event.agent_name} working…")
        elif event.type == EventType.TOOL_CALL_START:
            show_progress(f"{event.agent_name}: {event.data['tool_name']}")
    elif event.type == EventType.CONTENT_DELTA:
        print(event.data["content"], end="")
```

Each step also has a `data["step_id"]` (1, 2, 3, ... in start order) on its
`AGENT_START` / `AGENT_END` and on its tool events, so two steps of the same
agent running at once (for example in a `ParallelAgent` or `DAGAgent`) can be
told apart. A step that is cancelled (for example by a `ParallelAgent` or
`ScatterAgent` timeout) still sends its `AGENT_END`, with `status`
`"cancelled"`. If the workflow returns while such a step is still unwinding,
the stream sends that `AGENT_END` itself before the final result. A tool call
that is cancelled the same way gets a `TOOL_CALL_END` with `success: False`
and `cancelled: True`, before its step's `AGENT_END`.

A tool's `success` says whether the call returned a result. It is `False` when
the call raised or the tool was not available to the step. It is `True` when
an executor returned a result, even if that result reports a failure: the
executor turns a tool's own error, or a policy or approval denial, into
content for the model. A call that failed on the agent's executor and then ran
on the global one also reports `success: True`.

If the workflow raises, the stream sends `RUN_ERROR` and `RUN_END` with the
same `run_id`, then raises the error.

Closing or cancelling the stream early cancels the workflow task and stops
reading its events. Work the workflow has already started can still finish:
for example, a `ParallelAgent` cancels its branches without waiting for them,
so a branch's in-flight LLM call can complete after the stream has closed. A
plain `break` out of the `async for` does not close the stream while it is
still referenced, so the workflow keeps running. Wrap the stream in
`contextlib.aclosing` to close it when you leave the loop:

```python
from contextlib import aclosing

async with aclosing(runner.run_stream(pipeline, "Analyse fund X", stream_steps=True)) as events:
    async for event in events:
        if event.type == EventType.AGENT_END and event.data.get("step"):
            break  # aclosing closes the stream here and cancels the workflow task
```

### Runner methods

- `register_agent(agent)` — required for handoff targets
- `get_agent(name) -> BaseAgent | None`
- `llm_client` / `memory_client` / `session_client` / `state_manager` *(properties)*

### Execution flow (what `run()` does)

1. Validate input against `agent.input_schema` (if any)
2. Build `RunContext` and `RunState`; start trace span
3. Load `tool_context_state` from session (carries MCP `session_id` etc.)
4. **`MessageBuilder.prepare_messages`** assembles:
   - System prompt → ReAct scaffold (if enabled)
   - Tool-context injection
   - Long-term memory facts (Qdrant search) as a system message
   - Session history (Redis)
   - Optional `rag_context`
   - Sanitize user input → run `input_scanners`
   - Append user message
   - Proactive context compression if near token limit
5. Optional silent **reasoning pass** if `agent.config.reasoning_mode=True`
6. **`Executor.execute_loop`** repeats up to `max_turns`:
   - Call LLM with tools
   - If tool calls → `ToolHandler` runs them, results fed back as messages
   - If a handoff tool was returned → `HandoffExecutor` summarizes history and recursively runs the target
7. **`RunFinalizer`** persists session, stores memories, cleans up
8. Return `AgentResponse`

A circuit breaker guards the loop (`circuit_breaker_threshold` /
`circuit_breaker_cooldown` on `RunnerConfig`).

---

## 4 · Configuration dataclasses

All importable from `continuum.agent`.

### `AgentMemoryConfig`

| Field | Type | Default | Notes |
|---|---|---|---|
| `search_memories` | `bool` | `True` | Retrieve long-term memories before LLM call |
| `search_scope` | `MemoryScope` | `USER` | Where to search |
| `search_limit` | `int` | `5` | Top-K |
| `search_threshold` | `float` | `0.0` | Min similarity |
| `store_memories` | `bool` | `True` | Run mem0 fact extraction after the turn |
| `store_scope` | `MemoryScope` | `USER` | Where to write |
| `store_assistant_messages` | `bool` | `True` | Store LLM outputs |
| `store_user_messages` | `bool` | `True` | Store user inputs |
| `extraction_prompt` | `str \| None` | `None` | Custom prompt for fact extraction |
| `pre_store_filter` | `Callable \| None` | `None` | PII filter `(text) -> text` |
| `on_stored` | `Callable \| None` | `None` | Side-effect callback after store |
| `broadcast_learnings` | `bool` | `False` | Share high-importance memories |
| `broadcast_to` | `list[str] \| None` | `None` | Target agent names |
| `broadcast_threshold` | `float` | `0.8` | Importance threshold for broadcast |

### `AgentConfig`

| Field | Type | Default | Notes |
|---|---|---|---|
| `model` | `str` | `settings.default_llm_model` | |
| `temperature` | `float` | `0.7` | |
| `max_tokens` | `int \| None` | `None` | |
| `max_turns` | `int` | `25` | LLM/tool turn cap |
| `timeout` | `int` | `300` | Seconds per turn |
| `retry_count` | `int` | `3` | LLM call retries |
| `max_consecutive_handoffs` | `int` | `3` | How many times in a row this agent may send the **same** request (`reason` + `context`) to the **same** target before `HandoffLoopError`. Handing one target *different* requests — fan-out over N items — is never blocked at any N. Raise it only for a dispatcher that means to repeat one request; `max_turns` stays the backstop |
| `memory` | `AgentMemoryConfig` | default | |
| `handoff` | `HandoffConfig` | default | |
| `context_management` | `ContextManagementConfig \| None` | `None` | Per-agent compression override |
| `input_sanitization` | `bool` | `True` | Strip control chars from input |
| `injection_detection` | `bool` | `False` | **Advisory only** — logs suspected prompt-injection patterns and nothing acts on the result. Six literal patterns that paraphrase defeats; treat it as telemetry, not a control. `input_scanners` is what refuses |
| `strict_security` | `bool` | `False` | If `True`, agent construction raises `AgentConfigurationError` when it has side-effectful tools but no `policy_store`. If `False`, the same case logs a warning. See [Security](#security-posture) |
| `output_type` | `Literal["text","json","structured"]` | `"text"` | |
| `reasoning_mode` | `bool` | `False` | Silent think-first pass before main loop |
| `react_mode` | `bool` | `False` | Inject the `think` tool with ReAct scaffold |
| `session_history_turns` | `int \| None` | `None` | Cap history pulled from Redis (None = 20 turns) |
| `require_context` | `bool` | `False` | Fail if no `rag_context` provided |
| `retrieval_top_k` | `int \| None` | `None` | RAG hook |
| `rerank_enabled` | `bool \| None` | `None` | RAG hook |
| `rag_context` | `str \| None` | `None` | Inject as a "PROVIDED CONTEXT" system message |
| `input_scanners` | `list[Callable]` | `[]` | `(text) -> (text, is_safe, reason)`. The only input control that can refuse. `is_safe=False` raises `InputBlockedError`; **a scanner that raises also blocks** (fail-closed — a crashed scanner has not approved anything). To accept that risk, catch inside your scanner and return `(text, True, None)` |
| `output_scanners` | `list[Callable]` | `[]` | Same shape, applied to model output |
| `trace_all_turns` | `bool` | `True` | |
| `log_to_session` | `bool` | `True` | Persist tool summaries into session metadata |
| `tool_approval` | `set[str]` | `set()` | fnmatch patterns naming tools that need a **person** before they run. Empty = the gate never fires. See [Tool approval](tools.md#66--tool-approval-human-in-the-loop) |
| `approval_handler` | `ToolApprovalHandler \| None` | `None` | `async (ToolApprovalRequest) -> ToolApprovalDecision`. A tool named in `tool_approval` with no handler here is **denied**, not silently allowed |
| `approval_timeout` | `float` | `30.0` | Seconds to wait for the handler. On expiry the call is denied. The default is browser/proxy-safe because a blocking handler holds the caller's connection open; a wait measured in hours needs Temporal or a refuse-and-resume handler |

### `HandoffConfig`

| Field | Type | Default |
|---|---|---|
| `transfer_history` | `bool` | `True` |
| `summarize_history` | `bool` | `True` |
| `summarization_mode` | `HistorySummarizationMode` | `HYBRID` |
| `recent_turns` | `int` | `3` |
| `summary_model` | `str \| None` | `None` |
| `return_to_parent` | `bool` | `True` |
| `max_handoff_depth` | `int` | `10` |

### `RunnerConfig`

| Field | Type | Default |
|---|---|---|
| `default_max_turns` | `int` | `25` |
| `default_timeout` | `int` | `300` |
| `persist_state` | `bool` | `False` (env `PERSIST_RUN_STATE`) |
| `state_ttl` | `int` | `86400` |
| `parallel_tool_calls` | `bool` | `True` |
| `max_parallel_tools` | `int` | `5` |
| `tool_timeout` | `int` | `60` |
| `retry_on_error` | `bool` | `True` |
| `max_retries` | `int` | `3` |
| `circuit_breaker_threshold` | `int` | `5` |
| `circuit_breaker_cooldown` | `int` | `60` |
| `trace_enabled` | `bool` | `True` |

---

## Security posture

Authorization in Continuum is **opt-in and fail-open by default**: `BaseAgent.policy_store`
is `None`, so an agent whose `policy_store` is unset
runs **every tool call unauthorized**. The access-control engine itself is solid
(deny-overrides, glob subjects/resources) — it just isn't wired unless you wire it.

Two mechanisms make this safe:

**1. Construction-time visibility.** If an agent has side-effectful tools (names matching
`delete`, `send`, `pay`, `transfer`, `shell`, `exec`, `write_file`, … ) but no authorization
configured, construction logs a warning. Set `AgentConfig(strict_security=True)` to turn that
warning into an `AgentConfigurationError` — recommended for production.

**2. Fail-closed policies.** `PolicyStore` evaluates unmatched resources against
`default_effect` (`"allow"` by default, preserving historical behavior). Use the
`default_deny()` constructor so anything not explicitly allowed is blocked:

```python
from continuum.agent import BaseAgent, AgentConfig
from continuum.security.policy import AccessPolicy, PolicyStore

store = PolicyStore.default_deny([
    AccessPolicy(name="reads", subjects=["support"],
                 resources=["tool:get_*"], effect="allow"),
])
# `get_order` / `refund_order` below are local function tools, which keep bare
# names. MCP tools are namespaced by default (`tool:<server>__<name>`), so a
# rule covering those needs `tool:*__get_*` — see docs/tools.md §6.5.

agent = BaseAgent(
    name="support",
    instructions="...",
    tools=[get_order, refund_order],   # refund_order is NOT allowed → blocked
    policy_store=store,
    config=AgentConfig(strict_security=True),
)
```

Resource prefixes: `tool:<name>`, `memory:<scope>`, `data:<label>`. Deny always overrides
allow. `RunContext.data_labels` (e.g. `"pii"`) are passed as extra subjects, so a policy can
gate access based on data tainting the run.

---

## 5 · Types

All importable from `continuum.agent`.

### Enums

```python
class EventType(str, Enum):
    RUN_START / RUN_END / RUN_ERROR
    AGENT_START / AGENT_END
    CONTENT_DELTA / CONTENT_COMPLETE
    ROUTING
    TOOL_CALL_START / TOOL_CALL_END / TOOL_CALL_ERROR
    HANDOFF_START / HANDOFF_END / HANDOFF_RETURN
    MEMORY_RETRIEVAL / MEMORY_STORAGE
    WORKFLOW_STEP / LOOP_ITERATION

class ResponseStatus(str, Enum):
    SUCCESS / ERROR / HANDOFF / TOOL_CALL / MAX_TURNS_REACHED / CANCELLED

class RunStatus(str, Enum):
    PENDING / RUNNING / WAITING_FOR_INPUT / WAITING_FOR_TOOL
    HANDOFF_PENDING / PAUSED / COMPLETED / FAILED / CANCELLED

class MemoryScope(str, Enum):           # NB: this is the enum re-exported from `continuum.agent`
    SHARED / USER / AGENT / CONVERSATION # `continuum.memory.scopes.MemoryScope` is a dataclass — different type

class MergeStrategy(str, Enum):
    CONCATENATE / LLM_SUMMARIZE / STRUCTURED / FIRST_SUCCESS

class FailStrategy(str, Enum):
    FAIL_FAST / CONTINUE_ON_ERROR / REQUIRE_ALL

class TerminationType(str, Enum):
    LLM_DECISION / TOOL_CALL / OUTPUT_MATCH / CUSTOM / SYSTEM_ONE_CLASSIFIER

class HistorySummarizationMode(str, Enum):
    FULL / SUMMARY / RECENT_N / HYBRID
```

### Key dataclasses

#### `Handoff`
```python
Handoff(
    target_agent: str,
    description: str,
    condition: str | Callable | None = None,
    transfer_history: bool = True,
    summarize_history: bool = True,
    summarization_mode: HistorySummarizationMode = HYBRID,
    recent_turns: int = 3,
    return_to_parent: bool = True,
)
```

#### `Route` (used by `RouterAgent`)
```python
Route(agent_name: str, description: str, condition=None, priority: int = 0)
```

#### `RunContext`
Carries `run_id`, `session_id`, `user_id`, `trace_id`, `parent_span_id`,
`agent_stack`, `handoff_chain`, `retrieved_memories`, `max_turns`,
`metadata`, `tags`, `usage`. The runner constructs one for you, but you
can pass a pre-built `RunContext` to `runner.run(context=...)`.

#### `AgentResponse`
What `runner.run()` returns. Notable fields:

- `content: str` — final assistant message
- `structured_output: BaseModel | None` — populated if `output_schema` is set
- `tool_calls: list[ToolCall] | None`
- `tool_results: list[dict] | None`
- `run_artifacts: dict | None` — UI widgets / structured tool data
- `handoff: HandoffData | None` and `handoff_result: HandoffResult | None`
- `messages: list[ChatMessage]` — full message tape
- `usage: TokenUsage` — `prompt_tokens`/`completion_tokens`/`total_tokens`/`model_usage`
- `latency_ms: int`, `turn_count: int`, `agents_used: list[str]`,
  `handoff_chain: list[str]`
- `trace_id: str | None`, `span_id: str | None`
- `error: str | None`, `error_type: str | None`

#### `AgentEvent` (streaming)
`type: EventType`, `agent_name`, `run_id`, `data: dict`, `timestamp`,
`trace_id`, `span_id`.

#### `RunState` (durable; stored by `RunStateManager`)
`run_id`, `session_id`, `user_id`, `current_agent`, `agent_stack`,
`entry_agent`, `messages`, `pending_tool_calls`, `handoff_chain`,
`current_handoff`, `status`, `turn_count`, `max_turns`, `metadata`,
`trace_id`, `parent_span_id`, `usage`.

#### `TokenUsage`
`prompt_tokens`, `completion_tokens`, `total_tokens`,
`model_usage: dict[str, dict[str, int]]`.

### ID generators

```python
generate_run_id()      # "run_<16-hex>"
generate_handoff_id()  # "handoff_<12-hex>"
```

---

## 6 · Workflow agents

All workflow agents are themselves `BaseAgent` subclasses, so they nest
arbitrarily. Each ships with a `create_*` factory plus a config
dataclass.

### `SequentialAgent`

Pipe agents — each one's output feeds the next.

```python
from continuum.agent import create_sequential_agent, FailStrategy

pipeline = create_sequential_agent(
    name="content-pipeline",
    agents=[researcher, writer, editor],
    pass_full_history=False,                  # default: only last output forwards
    fail_strategy=FailStrategy.FAIL_FAST,
)
```

### `ParallelAgent`

Run agents concurrently, merge results.

```python
from continuum.agent import create_parallel_agent, MergeStrategy, FailStrategy

fanout = create_parallel_agent(
    name="fanout",
    agents=[a, b, c],
    merge_strategy=MergeStrategy.LLM_SUMMARIZE,   # also CONCATENATE / STRUCTURED / FIRST_SUCCESS
    fail_strategy=FailStrategy.CONTINUE_ON_ERROR,
    timeout=300,
)
```

### `LoopAgent`

Run an inner agent in a loop until a termination condition fires.

```python
from continuum.agent import create_loop_agent, TerminationType

iterate = create_loop_agent(
    name="iterate-until-done",
    agent=worker,
    termination_type=TerminationType.LLM_DECISION,
    max_iterations=10,
    termination_prompt="Reply COMPLETE if done, CONTINUE otherwise.",
    # …or termination_tool="finish" / termination_pattern="^DONE" / termination_condition=fn
)
```

The `LLM_DECISION` check is shown the original task, the last three
iterations and the current output. It stops only when the reply opens
with the word `COMPLETE` (markdown or a bullet before it is fine);
`INCOMPLETE`, `NOT COMPLETE` or anything else runs another iteration, up
to `max_iterations`. Its `max_tokens` is set on `TerminationConfig`:

```python
from continuum.agent import LoopAgent, TerminationConfig, TerminationType

iterate = LoopAgent(
    name="iterate-until-done",
    agent=worker,
    termination=TerminationConfig(
        type=TerminationType.LLM_DECISION,
        max_iterations=10,
        decision_max_tokens=None,             # None = DEFAULT_LLM_MAX_TOKENS
    ),
)
```

With `TerminationType.SYSTEM_ONE_CLASSIFIER`, a System One classifier is
asked instead whether the task is complete, and the loop stops at
P(complete) ≥ `system_one_threshold` (default 0.5). See
[system-one.md §5.2](system-one.md#52--loopagent).

> **Judging calls and `max_tokens`.** Every judging call in these
> workflows (loop check, critique, supervisor score, LLM route) defaults to
> `DEFAULT_LLM_MAX_TOKENS`. On a reasoning model the hidden reasoning is
> counted against `max_tokens`, and a small cap returns an empty or cut
> reply: measured on `gemini-2.5-flash`, a cap of 20 left the loop check
> empty every time. If you set a cap, leave room for the reasoning.

### `ReflectionAgent`

Run, critique, retry — until a critic agent passes the output.

```python
from continuum.agent import create_reflection_agent

self_improving = create_reflection_agent(
    name="self-improving",
    agent=writer,
    critique_prompt=None,                     # uses default
    max_reflections=2,
    reflection_model=None,                    # defaults to writer's model
)
```

The critic is sent the original request, then the draft, then the
critique prompt. A reply that opens with `PASS` passes; anything else is
treated as `NEEDS IMPROVEMENT` and retried with the feedback. If the
critique call fails or comes back empty, the draft is returned
unverified, with a `WARNING`, and not retried.

The critique call's `max_tokens` is set on `ReflectionConfig`:

```python
from continuum.agent import ReflectionAgent, ReflectionConfig

self_improving = ReflectionAgent(
    name="self-improving",
    agent=writer,
    reflection_config=ReflectionConfig(
        max_reflections=2,
        reflection_max_tokens=None,           # None = DEFAULT_LLM_MAX_TOKENS
    ),
)
```

With `ReflectionConfig(verdict_mode="system_one_classifier")`, a System
One classifier is asked first and may only pass a draft, at P(pass) ≥
`system_one_pass_threshold` (default 0.9); anything else goes to the
critic as before. See [system-one.md §5.3](system-one.md#53--reflectionagent-and-supervisedsequentialagent).

`generate_critique_prompt(user_query, llm_client, model=None,
temperature=None, max_tokens=None)` produces a query-specific critique
prompt programmatically. `max_tokens=None` uses `DEFAULT_LLM_MAX_TOKENS`.

### `RouterAgent`

LLM-driven routing to one of several specialists.

```python
from continuum.agent import create_router_agent

router = create_router_agent(
    name="triage",
    routes=[
        ("billing-agent", "Billing & payment issues"),
        ("technical-agent", "Technical support"),
        ("sales-agent", "Sales / pricing inquiries"),
    ],
    fallback="general-agent",
    strategy="hybrid",                        # "llm" | "rule_based" | "hybrid" | "system_one_classifier"
    model=None,
)
```

With `"llm"` or `"hybrid"`, the LLM's reply selects a route only when it
names exactly one route by its whole name. Markdown, quotes and a short
explanation around the name are fine. A plain `none` selects no route.
An empty reply, a fragment such as `technical`, or a reply naming
several routes also selects no route, and logs a `WARNING`. With no
route, the request goes to `fallback`.

The routing call's `max_tokens` is set on `RouterConfig`:

```python
from continuum.agent import Route, RouterAgent, RouterConfig

router = RouterAgent(
    name="triage",
    routes=[
        Route(agent_name="billing-agent", description="Billing & payment issues"),
        Route(agent_name="technical-agent", description="Technical support"),
    ],
    fallback_agent_name="general-agent",
    router_config=RouterConfig(
        routing_strategy="hybrid",
        routing_max_tokens=None,              # None = DEFAULT_LLM_MAX_TOKENS
    ),
)
```

With `routing_strategy="system_one_classifier"`, a System One classifier
picks the route instead of the LLM; `system_one_min_confidence` sends a
low-confidence route to `fallback_agent_name`. See
[system-one.md §5.1](system-one.md#51--routeragent).

`router.add_route(Route(...))` / `router.remove_route("billing-agent")`
manage routes at runtime. You can also pass `custom_router=callable` to
override the LLM with deterministic logic.

### `PlannerAgent`

Decompose a goal into steps and execute them. Two modes:

- **Single-agent**: one `agent` plays every step
- **Agent-pool**: an LLM picks a specialist from `agents=[...]` for each step

```python
from continuum.agent import create_planner_agent, FailStrategy

planner = create_planner_agent(
    name="planner",
    agents=[researcher, coder, reviewer],
    instructions="You are a planning agent.",
    max_steps=10,
    enable_replanning=False,
    replan_on_failure=True,
    planning_model=None,
    fail_strategy=FailStrategy.FAIL_FAST,
    strict_agent_pool=False,                  # raise if the LLM picks a non-pool agent
)
```

### `DebateAgent`

Pro / con / judge synthesis pattern.

```python
from continuum.agent import create_debate_agent

debate = create_debate_agent(
    name="debate",
    topic_description="…",
    pro_stance="Argue in favor.",
    con_stance="Argue against.",
    judge_instructions=None,                  # default judge prompt
    summarise_arguments=False,
    summarise_model=None,
    truncate_chars=2000,
)
```

Pro and con run in parallel; the judge synthesizes a verdict.

The judge receives an excerpt of each side, not necessarily the whole
argument, and `truncate_chars` sets the limit. What happens to a side
over the limit depends on `summarise_arguments`:

| `summarise_arguments` | a side over `truncate_chars` | cost |
|---|---|---|
| `False` (default) | cut to its first `truncate_chars` characters | none |
| `True` | condensed by its own side into 3-5 bullet points | one LLM call per side over the limit, run in parallel |

A side within the limit reaches the judge verbatim in both modes, and
`truncate_chars=None` removes the limit (with `summarise_arguments=True`,
it summarises every side).

The default cut is a plain character slice, so it drops the *end* of each
argument, which is usually where a case lands its conclusion. In a live
run the judge saw 49% of one side and 58% of the other. When the cut
removes anything it is logged at `INFO`:

```
DebateAgent 'debate': judge sees pro 2000 of 4056 chars, con 2000 of 3436 chars (truncate_chars=2000; ...)
```

When the verdict matters, use `summarise_arguments=True`: each side keeps
what it considers its strongest points, rather than whatever fits in the
first 2000 characters. `summarise_model` picks a cheaper model for it,
and defaults to the debate's own. With no LLM client available it falls
back to the cut, and logs a warning.

### `ScatterAgent`

LLM splits the input into N focused sub-tasks (one per branch),
runs all branches concurrently, merges results.

```python
from continuum.agent import create_scatter_agent, MergeStrategy

scatter = create_scatter_agent(
    name="scatter",
    agents=[a, b, c],
    input_slices=None,                        # let the LLM split, or pass pre-cut slices
    merge_strategy=MergeStrategy.LLM_SUMMARIZE,
    fail_strategy=FailStrategy.CONTINUE_ON_ERROR,
    split_model=None,
    timeout=300,
)
```

### `SupervisedSequentialAgent`

Sequential pipeline with an LLM quality gate per step. If a step scores
below `quality_threshold` it retries up to `max_retries`.

```python
from continuum.agent import create_supervised_agent

supervised = create_supervised_agent(
    name="supervised",
    agents=[step1, step2, step3],
    quality_threshold=0.7,
    max_retries=2,
    supervisor_model=None,
    pass_full_history=False,
)
```

If the supervisor can't score a step (the call fails, there's no LLM
client, or the reply has no readable `SCORE`), the output is kept and
not retried. It's logged as unscored at `WARNING`, and the step span
records `scored: False`. `Score: 0.8`, `**SCORE:** 0.8` and similar
formats are all read.

The scoring call's `max_tokens` is set on `SupervisedConfig`:

```python
from continuum.agent.workflow import SupervisedSequentialAgent
from continuum.agent.workflow.supervised import SupervisedConfig

supervised = SupervisedSequentialAgent(
    name="supervised",
    agents=[step1, step2, step3],
    supervised_config=SupervisedConfig(
        quality_threshold=0.7,
        max_retries=2,
        supervisor_max_tokens=None,           # None = DEFAULT_LLM_MAX_TOKENS
    ),
)
```

`SupervisedConfig(verdict_mode="system_one_classifier")` adds the same
System One fast path as `ReflectionAgent`: a step is accepted without a
supervisor call at P(pass) ≥ `system_one_pass_threshold` (default 0.9),
and scored by the supervisor otherwise.

---

## 7 · Handoffs

Define them on the source agent:

```python
from continuum.agent import Handoff, HistorySummarizationMode

triage = BaseAgent(
    name="triage",
    instructions="Route customer requests.",
    handoffs=[
        Handoff(
            target_agent="billing",
            description="Anything about invoices, refunds, payments.",
            transfer_history=True,
            summarize_history=True,
            summarization_mode=HistorySummarizationMode.HYBRID,
            recent_turns=3,
            return_to_parent=True,
        ),
        Handoff(target_agent="technical", description="Bugs, errors, outages."),
    ],
)
```

Then **register both source and target** with the runner:

```python
runner = AgentRunner(agent_registry={"billing": billing, "technical": technical})
runner.register_agent(triage)
await runner.run(triage, "I want a refund for invoice 1234")
```

The framework injects a hidden `handoff_to_<target>` tool per handoff,
detects when the LLM invokes it, summarizes history per the
`summarization_mode`, and recursively runs the target. Cycles, depth
overflow, missing targets, and disallowed handoffs all raise typed
exceptions (see Section 9).

`HandoffManager` (`from continuum.agent import HandoffManager`)
exposes `validate_handoff()`, `detect_cycle()`, and `prepare_handoff()`
if you want to drive handoffs manually.

---

## 8 · State persistence

`from continuum.agent import RunStateManager,
get_global_state_manager, initialize_global_state_manager`

If `RunnerConfig.persist_state=True`, `RunState` is written to Redis with
TTL `state_ttl`. This is intended to support pause/resume of long runs
(e.g. a workflow waiting on tool output) across processes. The default
state manager uses the same Redis instance configured for sessions.

Disabled by default (`persist_state=False`) — enable it globally with the
`PERSIST_RUN_STATE` env flag, or per-runner by passing `persist_state=True`.
Leaving it off avoids a Redis write (and a connection attempt when Redis is
unavailable) on every run.

---

## 9 · Exception hierarchy

All inherit from `OrchestratorError`. Importable from
`continuum.agent`.

```
AgentError                                    # base for agent errors
├── AgentNotFoundError(agent_name, ...)
├── AgentConfigurationError(message, config_key=None, ...)
├── AgentExecutionError(message, turn=None, ...)
├── AgentTimeoutError(message, timeout=None, ...)
├── MaxTurnsExceededError(max_turns, current_turn, ...)
└── AgentToolError(message, tool_name=None, tool_args=None, ...)

HandoffError(message, from_agent, to_agent, handoff_id, ...)
├── HandoffNotAllowedError
├── HandoffDepthExceededError(current_depth, max_depth, ...)
├── HandoffTargetNotFoundError(from_agent, to_agent, ...)
└── HandoffCycleDetectedError(from_agent, to_agent, agent_stack, ...)
   # NOTE: HandoffCycleDetectedError is not re-exported from
   # continuum.agent — import it from continuum.agent.exceptions.

WorkflowError(message, workflow_type, step, ...)
├── SequentialWorkflowError(failed_agent=None, ...)
├── ParallelWorkflowError(failed_agents=None, ...)
├── LoopWorkflowError(iteration=None, ...)
├── LoopMaxIterationsError(max_iterations, ...)
├── RouterError(message, input_text=None, ...)
└── NoRouteFoundError(available_routes=None, ...)

RunStateError
├── RunStateNotFoundError(run_id, ...)
└── RunStatePersistenceError
```

---

## 10 · Hooks & lifecycle

```python
def on_start(agent, ctx):       print(f"start {agent.name}")
def on_tool_call(agent, name, args): print(f"tool {name}")
def on_handoff(agent, target, data): print(f"-> {target}")
def on_end(agent, ctx):         print(f"end {agent.name}")
def on_error(agent, exc, ctx):  print(f"err {exc}")

agent = BaseAgent(
    name="my-agent",
    instructions="…",
    on_start=on_start, on_tool_call=on_tool_call,
    on_handoff=on_handoff, on_end=on_end, on_error=on_error,
)
```

Hooks run synchronously inside the runner. Keep them lightweight; for
heavy work use `@observe` or push to a queue.

### Steering after tool calls

`AgentConfig.after_tool_round` runs after each round of tool calls with what
the tools returned (`ToolRound`: this round's results, the run's history,
`tools_used`). Return a string to add it as a system message before the next
model call (at most `after_tool_round_max_nudges` times a run, default 1), or
`None` to carry on. Once that many have gone in, the rule is still called after
every round, but what it returns is ignored; `ToolRound.nudges_sent` says how
many went in. System messages are not saved to the session.

```python
from continuum.agent.execution.tool_round import ToolRound

def dead_end(r: ToolRound) -> str | None:
    if all(x.is_empty(["no_results_found"]) for x in r.history):
        unused = {"vector_search", "sql_query"} - r.tools_used
        if unused:
            return f"Those lookups returned nothing. Call {', '.join(sorted(unused))} now."
    return None

AgentConfig(after_tool_round=dead_end)
```

`think`, Headroom retrieve and handoff calls are left out of a round, so the
rule sees the same rounds in `run` and `run_stream`; a round made only of
them does not call it. A result that is not a string reaches the rule as JSON
text; one that cannot be turned into text at all arrives as
`<unprintable TypeName>`, so a strange tool result never fails the run.

Like the hooks above, keep the rule lightweight. An async rule is awaited with
no timeout, so a rule that hangs holds up the run; put your own
`asyncio.wait_for` around slow work. Write the nudge yourself rather than
pasting raw tool output into it: it goes in as a system message on every
provider, and the direct Anthropic provider merges system messages into the
top-level system prompt, so tool text there would carry system-level weight.

---

## 11 · Common patterns

**Structured output**

```python
from pydantic import BaseModel
class Plan(BaseModel):
    intent: str
    steps: list[str]

agent = BaseAgent(name="planner", instructions="…", output_schema=Plan)
resp = await runner.run(agent, "…")
plan = resp.structured_output         # Plan instance
```

How the schema is held depends on the provider: OpenAI and Gemini receive it as a
native `response_format`, and Anthropic gets it as a forced tool call. Providers
that can express neither fall back to asking for the shape in the prompt and
parsing the answer back out — which is retried, not guaranteed. Each LLM call
logs which of the two is in force, and `output_schema_strict=True` turns a
failure to produce a valid instance into a `StructuredOutputError` instead of a
`None` in `structured_output`.

**RAG injection**

```python
from continuum.agent.config import AgentConfig

agent = BaseAgent(
    name="rag-agent",
    instructions="Answer using PROVIDED CONTEXT only.",
    config=AgentConfig(rag_context=retrieved_docs, require_context=True),
)
```

**Per-tier instruction modifier**

```python
def upgrade_for_enterprise(prompt, ctx):
    if ctx.metadata.get("tier") == "enterprise":
        return prompt + "\nThis is an enterprise account. SLA priority."
    return prompt

agent = BaseAgent(
    name="adaptive",
    instructions="You are helping {user_name}.",
    template_vars={"user_name": "Alice"},
    instruction_modifiers=[upgrade_for_enterprise],
)
await runner.run(agent, "...", metadata={"tier": "enterprise"})
```

**Streaming with tool events**

```python
async for ev in runner.run_stream(agent, "..."):
    if ev.type == EventType.CONTENT_DELTA:
        print(ev.data["content"], end="", flush=True)
    elif ev.type == EventType.TOOL_CALL_START:
        print(f"\n[tool: {ev.data['tool_name']}]")
```

---

## 12 · Gotchas

- **Agent registry**: handoff targets must be registered with the runner
  (`runner.register_agent(target)` or via `agent_registry={...}`),
  otherwise you get `HandoffTargetNotFoundError`.
- **`MemoryScope` namespace**: the enum exported from
  `continuum.agent` is the one you pass to `AgentMemoryConfig`. The
  *dataclass* `MemoryScope` lives in `continuum.memory.scopes` and
  isn't interchangeable.
- **Hook signatures**: hooks are sync-style callables. Async hooks are
  not awaited.
- **Streaming + tools**: tool calls in streaming mode emit
  `TOOL_CALL_START` / `_END` events but the `CONTENT_DELTA` stream
  pauses while a tool runs.
- **`AgentMemoryConfig()` defaults to `search_memories=True` /
  `store_memories=True`** — disable explicitly if you don't have
  Qdrant/mem0 running.
