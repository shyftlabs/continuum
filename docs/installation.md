# Installation & Configuration

Continuum is distributed as `shyftlabs-continuum` on PyPI and
importable as `continuum`. This doc covers both **library
consumers** (who `pip install` the package) and **framework
contributors** (working in this repository).

---

## 1 · Prerequisites

- **Python 3.13** — the framework requires it. Use `pyenv`, `uv`, or
  a system 3.13.
- **Docker + Docker Compose** — for Redis, Milvus (default vector store), and (optionally) Langfuse.
- **An LLM provider key** — by default `OPENAI_API_KEY`, because mem0's
  default embedder (`text-embedding-3-small`) *and* fact-extraction LLM are
  OpenAI, so it is required at startup *even if* you only call Anthropic or
  Gemini for chat. Avoidable — set `EMBEDDER_PROVIDER` to a non-OpenAI
  provider (e.g. `ollama`, keyless) for embeddings, and route the
  fact-extraction LLM through the Smart Gateway (a bare non-OpenAI
  `MEMORY_LLM_MODEL` may fail — mem0's fact-extraction is reliably served only
  by OpenAI-family), or set `MEMORY_ENABLED=false`.

---

## 2 · Install paths

### As a library (consumer)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install shyftlabs-continuum            # latest release
# or for a specific extra:
# pip install "shyftlabs-continuum[temporal,eval]"
```

### From source (contributor / development)

```bash
git clone https://github.com/bhavik-shyftlabs/continuum.git
cd continuum

cp .env.template .env                      # add OPENAI_API_KEY
continuum up full                          # Redis · Qdrant · Langfuse · Temporal · Milvus (all tiers)

python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,temporal,eval]"     # editable install with all extras

# Smoke-test against a runnable example
python -m playground.sdk_feature_test
```

---

## 3 · The package

```bash
$ pip show shyftlabs-continuum
Name: shyftlabs-continuum
```

Importable as `continuum`:

```python
from continuum.agent import BaseAgent, AgentRunner
```

Runtime dependencies (declared in `pyproject.toml`):

- `aiohttp >= 3.13.2`
- `openai >= 1.50.0`
- `anthropic >= 0.40.0`
- `google-genai >= 1.0.0`
- `tiktoken >= 0.7.0`
- `langfuse >= 2.57.0, < 3.0.0`
- `pydantic >= 2.10.0`, `pydantic-settings >= 2.6.0`
- `python-dotenv >= 1.0.1`
- `mem0ai >= 1.0.0, < 2.0.0`
- `qdrant-client >= 1.16.0`
- `pymilvus >= 2.4.0`
- `redis >= 5.0.0`
- `mcp >= 1.23.0`

Optional extras (declared but not installed by default):

| Extra | Adds | Use when |
|---|---|---|
| `[temporal]` | `temporalio >= 1.23.0` | Building durable workflows |
| `[embeddings]` | `sentence-transformers >= 2.2.0` | Local embeddings |
| `[cohere]` | `cohere >= 5.0.0` | Cohere embeddings |
| `[eval]` | `deepeval`, `ragas` | Evaluation framework |
| `[headroom-local]` | `headroom-ai` | In-process Headroom compression (logs / tables / search) |
| `[headroom-local-ml]` | `headroom-ai`, `onnxruntime`, `transformers` | Adds in-process prose compression (Kompress ML) |
| `[laya]` | `laya` | The `laya:` System One backend, in-process ([system-one.md](system-one.md)) |
| `[laya-mlx]` | `laya-mlx` (Apple Silicon only) | The `laya-mlx:` System One backend |
| `[dev]` | `pytest`, `ruff`, `mypy`, `respx`, `fakeredis` | Tests & linting |

Install on demand:

```bash
pip install "shyftlabs-continuum[temporal]"
```

---

## 4 · Environment variables

The framework reads everything via pydantic-settings from
`os.environ`, which is populated from `.env` by `load_dotenv()` at
import time. **Restart your shell or re-`source` the venv after editing
`.env`.**

### LLM provider keys

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | OpenAI; **required by default** for mem0's embedder + fact-extraction LLM (avoidable via `EMBEDDER_PROVIDER` + Smart Gateway, or `MEMORY_ENABLED=false`) |
| `OPENAI_ORGANIZATION` | Optional OpenAI organization id |
| `ANTHROPIC_API_KEY` | Anthropic |
| `GEMINI_API_KEY` | Google Gemini |
| `GOOGLE_APPLICATION_CREDENTIALS` | Vertex AI |
| `VERTEX_PROJECT`, `VERTEX_LOCATION` | Vertex AI |
| `AZURE_API_KEY`, `AZURE_API_BASE`, `AZURE_API_VERSION` | Azure OpenAI |

### Default LLM

| Variable | Default | Description |
|---|---|---|
| `DEFAULT_LLM_MODEL` | provider-aware | If unset, the chat default is derived from the configured key: OpenAI → `gpt-4o-mini`, Anthropic → `ANTHROPIC_DEFAULT_MODEL`, Gemini → `GEMINI_DEFAULT_MODEL` (fallback `gpt-4o-mini`). So chat + framework meta-operations need no OpenAI key on an Anthropic-/Gemini-only setup. (The mem0 embedder still defaults to OpenAI — see `EMBEDDER_PROVIDER`.) |
| `ANTHROPIC_DEFAULT_MODEL` | `claude-haiku-4-5` | Default when only an Anthropic key is set |
| `GEMINI_DEFAULT_MODEL` | `gemini/gemini-2.5-flash` | Default when only a Gemini key is set |
| `FALLBACK_LLM_MODEL` | `gemini/gemini-1.5-flash` | Used when the primary fails (and `LLM_ENABLE_FALLBACK=true`) |
| `DEFAULT_LLM_TEMPERATURE` | `0.7` | |
| `DEFAULT_LLM_MAX_TOKENS` | `4096` | |
| `LLM_REQUEST_TIMEOUT` | `60` | Seconds |
| `LLM_MAX_RETRIES` | `3` | |
| `LLM_ENABLE_FALLBACK` | `true` | |
| `LLM_STREAM_INCLUDE_USAGE` | `true` | Ask OpenAI-compatible servers for token usage on streams. Set `false` for a server that fails on `stream_options` |

### Memory (mem0 + Qdrant / Milvus)

| Variable | Default | Description |
|---|---|---|
| `MEMORY_ENABLED` | `true` | Master switch |
| `VECTOR_STORE_PROVIDER` | `milvus` | `qdrant` or `milvus` |
| `QDRANT_HOST` | `localhost` | Used when `VECTOR_STORE_PROVIDER=qdrant` |
| `QDRANT_PORT` | `6333` | |
| `QDRANT_API_KEY` | unset | Qdrant Cloud |
| `QDRANT_COLLECTION` | `orchestrator_memories` | |
| `MILVUS_HOST` | `localhost` | Used when `VECTOR_STORE_PROVIDER=milvus` |
| `MILVUS_PORT` | `19530` | |
| `MILVUS_TOKEN` | unset | Zilliz Cloud |
| `MILVUS_COLLECTION` | `orchestrator_memories` | |
| `MEMORY_LLM_MODEL` | `gpt-4o-mini` | LLM for fact extraction |
| `MEMORY_LLM_TEMPERATURE` | `0.1` | |
| `EMBEDDER_PROVIDER` | `openai` | `openai` / `azure_openai` / `huggingface` / `ollama` / `gemini` / `vertexai` / `cohere` |
| `EMBEDDER_MODEL` | `text-embedding-3-small` | |
| `EMBEDDING_DIMS` | `1536` | Must match the embedder output |
| `EMBEDDER_API_KEY` | unset | Override env-supplied key |
| `EMBEDDER_API_BASE` | unset | Self-hosted / Azure |
| `MEMORY_HISTORY_DB_PATH` | `~/.orchestrator/memory_history.db` | SQLite history |
| `MEMORY_ISOLATION` | `user` | `shared` / `user` / `agent` / `conversation` |
| `MEMORY_SEARCH_LIMIT` | `5` | Default top-K |
| `MEMORY_MAX_QUERY_CHARS` | `8000` | Truncate search queries to this many chars before embedding; blank disables |

### Session (Redis)

| Variable | Default | Description |
|---|---|---|
| `SESSION_ENABLED` | `true` | |
| `SESSION_REDIS_HOST` | `localhost` | |
| `SESSION_REDIS_PORT` | `6380` | **6380, not 6379** |
| `SESSION_REDIS_PASSWORD` | unset | |
| `SESSION_REDIS_DB` | `0` | |
| `SESSION_REDIS_SSL` | `false` | |
| `SESSION_TTL_SECONDS` | `604800` | 7 days |
| `SESSION_MAX_MESSAGES` | `1000` | Sliding-window trim above this |
| `SESSION_KEY_PREFIX` | `orchestrator:session` | |

### Observability (Langfuse)

| Variable | Default | Description |
|---|---|---|
| `LANGFUSE_ENABLED` | `true` | Set to `false` to disable tracing entirely |
| `LANGFUSE_PUBLIC_KEY` | unset | |
| `LANGFUSE_SECRET_KEY` | unset | |
| `LANGFUSE_HOST` | `http://localhost:3000` | |
| `LANGFUSE_SAMPLE_RATE` | `1.0` | 0.0–1.0 |
| `LANGFUSE_FLUSH_INTERVAL` | `1` | Seconds |
| `LANGFUSE_FLUSH_AT` | `15` | Event-count threshold |
| `LANGFUSE_DEBUG` | `false` | Verbose tracing logs |
| `LANGFUSE_RELEASE` | unset | Tag for releases |
| `ENVIRONMENT` | `development` | Tagged on traces |

### Context management

| Variable | Default | Description |
|---|---|---|
| `CONTEXT_MANAGEMENT_ENABLED` | `true` | |
| `CONTEXT_COMPRESSION_THRESHOLD` | `0.8` | Compress at 80 % of model window |
| `CONTEXT_SUMMARIZATION_MODEL` | `gpt-4o-mini` | |
| `CONTEXT_SUMMARIZATION_TEMPERATURE` | `0.1` | |
| `CONTEXT_SUMMARIZATION_TIMEOUT` | `30` | Seconds |
| `CONTEXT_SUMMARIZATION_MAX_RETRIES` | `2` | |
| `CONTEXT_KEEP_RECENT_MESSAGES` | `10` | Always keep the N most recent |
| `CONTEXT_ENABLE_CACHING` | `true` | |
| `CONTEXT_SUMMARY_REUSE_MESSAGES` | `0` | Off by default. Set it (e.g. `10`) to switch reuse on: with caching on, a long chat reuses its last summary and keeps the messages added since word for word, until more than this many were added or the result no longer fits under three quarters of the compression threshold; then it summarizes afresh. Fewer summary calls, but more of the chat reaches the model verbatim. This setting is the switch: it covers every compression pass, while a per-agent `summary_reuse_messages` does not reach `LLMClient.chat()` calls made outside an agent run |
| `CONTEXT_CACHE_TTL_SECONDS` | `3600` | 1 hour |

### Headroom compression *(optional, requires `[headroom-local]` extra)*

Per-turn compression that shrinks bulky tool output before it reaches
the model. Off by default; sits in front of the summarizer above (raises
its trigger via `HEADROOM_CONTEXT_THRESHOLD`). See `docs/index.html`
(Run Agents → Headroom Compression) for the full walkthrough.

| Variable | Default | Description |
|---|---|---|
| `HEADROOM_ENABLED` | `false` | Master switch |
| `HEADROOM_MODE` | `local` | `local` (in-process) or `endpoint` (sidecar) |
| `HEADROOM_FAIL_OPEN` | `true` | On a compression error, forward uncompressed |
| `HEADROOM_TIMEOUT_SECONDS` | `30.0` | Compress timeout |
| `HEADROOM_CONTEXT_THRESHOLD` | `0.92` | Raises the summarizer trigger so it fires only behind Headroom |
| `HEADROOM_API_BASE` | `http://127.0.0.1:8787` | Sidecar URL (endpoint mode; ignored in local) |
| `HEADROOM_API_KEY` | unset | Bearer token, only if the sidecar sets one (endpoint) |
| `HEADROOM_KOMPRESS_LOCAL` | `false` | In-process prose (Kompress ML); needs `[headroom-local-ml]` |
| `HEADROOM_KOMPRESS_EXECUTION_TIMEOUT_MS` | `5000` | Per-call ML budget (local, only when Kompress on) |

The CCR store (local mode) is configured via headroom-ai's own env vars:
`HEADROOM_CCR_BACKEND` (`memory` default; set `sqlite` for multi-worker)
and `HEADROOM_CCR_SQLITE_PATH`.

### System One *(optional)*

A fast typed-decision classifier that routing, loop termination, quality gates
and tool approval can opt into. Setting a backend enables nothing by itself.
See [system-one.md](system-one.md).

| Variable | Default | Description |
|---|---|---|
| `SYSTEM_ONE_BACKEND` | unset | Default backend spec, e.g. `openrouter:typesafe/jev-1.13` |
| `SYSTEM_ONE_DISABLED` | `false` | Kill switch: every opted-in seam returns to its previous behaviour |
| `SYSTEM_ONE_TIMEOUT_SECONDS` | `10.0` | Per backend call |
| `TYPESAFE_API_KEY` | unset | The `jev:` backend |
| `TYPESAFE_BASE_URL` | `https://api.typesafe.ai` | |
| `OPENROUTER_API_KEY` | unset | The `openrouter:` backend |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api` | |

### Temporal *(optional, requires `[temporal]` extra)*

| Variable | Default | Description |
|---|---|---|
| `TEMPORAL_ENABLED` | `false` | |
| `TEMPORAL_HOST` | `localhost:7233` | |
| `TEMPORAL_NAMESPACE` | `default` | |
| `TEMPORAL_TASK_QUEUE` | `orchestrator-agents` | |
| `TEMPORAL_ENABLE_HUMAN_IN_LOOP` | `true` | |
| `TEMPORAL_APPROVAL_TIMEOUT_SECONDS` | `86400` | 24 h |
| `TEMPORAL_WORKFLOW_EXECUTION_TIMEOUT` | `604800` | 7 days |
| `TEMPORAL_ACTIVITY_START_TO_CLOSE_TIMEOUT` | `300` | 5 min |
| `TEMPORAL_ACTIVITY_RETRY_MAX_ATTEMPTS` | `3` | |

### Lifecycle / logging

| Variable | Default | Description |
|---|---|---|
| `SHARED_SERVICES_ENABLED` | `true` | If `true`, `Container.shutdown()` does not close Redis or flush Langfuse |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| `LOG_PROMPT_CONTENT` | `false` | Whether log lines may carry the content they describe |

### `LOG_PROMPT_CONTENT`

Off, a log line says which agent, which tool, and how much — not what.
The `FINAL PROMPT` line still appears, with `<1843 chars>` where the
prompt was:

```
===== FINAL PROMPT [clinic] =====
<1843 chars>
========================
```

On, you get the assembled prompt itself: the system instructions, the
retrieved memories, the session history, the RAG context and the user's
input. That is the whole point when you are debugging why an agent
ignored a memory or a RAG chunk — and the reason to keep it off anywhere
the logs are shipped off the machine.

It is enforced by `PromptContentFilter` in `continuum/logging.py`, which
sits on the handlers rather than in the call sites, so one rule covers
every `continuum.*` logger. The rule itself is narrow and worth knowing
before you add a log line:

- an argument wrapped in `log_content()` or `log_id()` is withheld
- **nothing else is** — in particular, content built into the message by
  an f-string is not withheld, because by the time `logging` sees an
  f-string the message is one finished string and the structure can no
  longer be told from the data

A length threshold sat here briefly and was removed. It was wrong in both
directions: 46 characters of PHI passed it, while a 65-character
pasteable `continuum mcp diff … --pins PATH` command did not. Length does
not distinguish a medical note from a file path.

### Adding a log line

Pass values as arguments, never as an f-string:

```python
logger.info("TOOL RESULT: %s -> %s", tool_name, log_content(result))
#                                    └ label ┘  └── content ───┘
```

**Ruff enforces the shape.** `G004` is enabled for all of `src/`, with no
exemption, so an f-string in a logging call fails lint. That is not a
style preference here: an f-string site cannot be redacted at all, and
the rule is what stops new ones appearing.

Then decide, per value, what it is. The question is not *"does this look
sensitive?"* but *"whose data is it?"*:

| value | wrapper |
|---|---|
| a prompt, a memory, a tool argument or result, model output | `log_content()` |
| `user_id`, `session_id`, `memory_id`, an approver's name | `log_id()` |
| agent and tool names, tool parameter schemas, model ids, counts, `trace_id`, paths, commands | bare |

**Exceptions stay bare**: an exception's text is the system's account of
what failed, and it is usually what the line exists to show. The
exception to that is an error that quotes its input. A pydantic
`ValidationError` prints the offending value (`input_value='…'`), so
input-validation and structured-output errors are wrapped in
`log_content()`, as is `e.errors()`. The test is the same: does the text
contain someone's data?

One deliberate exception, in `temporal/workflows/agent_workflow.py`: an
unauthorized tool-approval attempt names the actor rather than
pseudonymising them, because identifying them is what a security audit
line is for. The same line withholds the approver roster — not for
privacy, but because publishing who *could* have approved, on the line
that fires when someone is probing the gate, hands over the list of
people to impersonate.

Pass the whole value — no `[:200]` slicing. Truncating at the call site
leaks a prefix *and* throws the rest away; the wrappers give the operator
nothing by default and everything when they ask.

The same rules apply to values passed in `extra={...}`. Continuum's
formatters do not print `extra`, but third-party handlers such as
Datadog, `python-json-logger` or structlog serialise every field on the
record, so `extra={"preview": log_content(text)}`, never the bare text.

Nothing forces you to wrap. The net for that is
`tests/unit/test_log_canary.py`, which drives the real paths with a
sentinel string and fails by name when one of them logs it — so a
forgotten wrapper is a red build rather than a silent leak. A path with
no canary test has no net, so add one when you add a path.

### Identity: `log_id()`

The user's *words* and the user's *identity* are different data and get
different treatment:

```python
logger.info("Session ready: %s", log_id(session_id))
```

`<31 chars>` would be the wrong redaction for an identifier — every
session would render the same and you could no longer tell whether two
lines belong to one user. `log_id()` gives a **stable pseudonym**
instead:

```
LOG_PROMPT_CONTENT unset  →  Session ready: id#4f2a9c1e8b3d7a05
LOG_PROMPT_CONTENT=true   →  Session ready: c:conv-1:u:alice@clinic.example
```

The same id renders to the same pseudonym every time, so incidents stay
groupable while the person stays unidentifiable.

Two consequences for call sites:

- **Pass the id whole, never a prefix.** `log_id(session_id[:8])` is the
  pseudonym of a different string, so one session appears under two ids
  and the lines no longer join. A bare `session_id[:8]` is worse: a
  prefix of an email address.
- **Wrap the value, not its fallback.** Write
  `log_id(x) if x else "none"`, not `log_id(x or "none")`, which gives
  every missing id the same pseudonym, one that looks like a real user.

A mapping is pseudonymised value by value, and its keys are kept, because
they name fields rather than people:

```python
logger.info("Scope: %s", log_id({"user_id": user_id, "session_id": sid}))
# Scope: {'user_id': 'id#4f2a9c1e8b3d7a05', 'session_id': 'id#91c0…'}
```

The `user_id` inside the mapping gets the same pseudonym as `user_id`
logged alone, so a scope and a plain id join up. `None` values stay
`None`, and `log_id(None)` is `None`.

It is keyed by **`SESSION_ID_SECRET`**. With no secret configured it
withholds outright (`<31 chars>`) rather than falling back to a bare
hash: user ids are guessable — an email, a customer number — so an
unkeyed digest of one is reversible with a word list. Correlation is what
degrades, not privacy.

This also applies to the `user_id` and `session_id` fields that
`JSONFormatter` stamps on **every** structured line from the logging
context. `trace_id` and `span_id` are left whole: Continuum generates
them, they are derived from nobody, and they are the remaining
correlation thread.

> **Why `session_id` is identity, not a label.** With
> `SESSION_HASH_IDS=false` (the default) a session id is derived in
> plaintext from the user id, so it *is* the user id:
> `c:conv-1:u:alice@clinic.example`. Where you can set it,
> **`SESSION_HASH_IDS=true` is the better fix** — it makes the id opaque
> at the source, so Redis keys and dashboards benefit too, not just the
> log. `log_id()` covers the deployments that cannot.

### What this does not cover

Two limits, stated so they are not mistaken for solved:

- **Telemetry.** `redact_for_telemetry` withholds a span payload only
  when a policy denies the run's data labels, and the two `SpanScope`
  call sites pass `mask_secrets=False` deliberately (`redact_dict`
  matches keys by substring and would mask `prompt_tokens`, destroying
  cost observability). On an unlabelled run, or with no `PolicyStore`
  configured, span content reaches Langfuse in full. Error reports are
  the exception: their `user_id`/`session_id` are pseudonymised.
- **Forgetting still leaks.** Nothing forces a call site to declare its
  content. `tests/unit/test_log_canary.py` drives the real paths with a
  sentinel and fails the build when a covered one leaks — but a path
  without a canary test has no net.

> **Replaces `LOG_FULL_PROMPT`.** That variable was read directly from
> `os.environ` in `message_builder.py` and only lifted a 2000-character
> per-message cap — the prompt was logged by default either way. It no
> longer exists; `LOG_PROMPT_CONTENT=true` is the equivalent, and there is
> no longer a cap to lift.

---

## 5 · Verifying installation

```bash
python -c "import continuum; print('continuum imports OK')"
python -c "from continuum.agent import BaseAgent, AgentRunner; print('agent imports OK')"
python -c "from continuum.llm.providers import get_provider; print('providers OK')"
```

Smoke-test with infra:

```bash
continuum up
python -m playground.sdk_feature_test
```

Expected: agent prints a one-line greeting. A clean `OpenAIError:
Missing credentials` means infra is fine but `OPENAI_API_KEY` isn't set
(check `.env` and re-source).

---

## 6 · Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: continuum` | venv not active | `source .venv/bin/activate` |
| `Failed to initialize mem0: Missing credentials` | mem0's default embedder/LLM are OpenAI | set `OPENAI_API_KEY`, or use `EMBEDDER_PROVIDER` + Smart Gateway, or `MEMORY_ENABLED=false` |
| `redis.exceptions.ConnectionError` | Redis not running / wrong port | `continuum status`; check `SESSION_REDIS_PORT=6380` |
| Vector store collection not found | Stale volume after schema change | `continuum down -v && continuum up` |
| `aiohttp` deprecation warnings | Older aiohttp | `pip install "aiohttp>=3.13.2" --upgrade` |
| Imports work but tools never fire | Forgot `await server.connect()` or `executor.initialize()` | Add the missing `await` |
| `add_message() got an unexpected keyword argument 'role'` | Old API | Pass a `ChatMessage` object — see [`session.md`](session.md) |
| Python version error during install | System Python too old | `python3.13 -m venv .venv` |
