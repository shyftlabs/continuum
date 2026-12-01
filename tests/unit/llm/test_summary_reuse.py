"""A long chat reuses its last summary instead of summarizing again every turn.

Each turn, the "older" part of a chat (everything before the kept recent
messages) grows by a turn, so its cache key changed and the whole older history
was summarized again: one extra model call per turn, with a prompt that grew
with the chat. Measured on a 12-turn chat, summarizing cost more than sending
the full history.

Now, on a cache miss, the summary cached for the longest earlier prefix is
reused and the messages added since follow it word for word, until more than
``summary_reuse_messages`` were added; then the older history is summarized
afresh (a full summary, so facts are not lost by rewriting a summary of a
summary).

Covers:
- prefix keys equal the full-content key of each prefix
- turns within the limit make no summary call and keep new messages verbatim
- past the limit, one fresh full summary, which later turns reuse
- an edited history, summary_reuse_messages=0 and another config namespace
  summarize in full
- reuse is off by default and without a token budget
- a reused summary must fit under the threshold (small windows summarize afresh)
- a reused summary leaves headroom under the threshold
- a failed summary call's text fallback is not cached or reused (but is cached,
  as before, with reuse off); an empty reply counts as failed only with reuse
  on, and a tool-call message with ``content: None`` does not break the fallback
- compression goes through _summarize_messages, so overrides apply
- one agent's setting does not become the process-wide fallback
- with reuse on, a summary call that just failed is not repeated for the same
  older history, or, in the same run, one that starts with it, for
  _FAILED_SUMMARY_TTL_SECONDS: a tool loop during a summarizer outage makes no
  more calls than with reuse off; another run (conversation) that starts with
  the same messages still calls the summarizer
- with reuse off, an override of _compress_summarize with the older
  ``(messages, model, config)`` signature still summarizes
- the kept messages never start inside a tool exchange
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from continuum.config import Settings, settings
from continuum.llm.context_management import (
    _FAILED_SUMMARY_TTL_SECONDS,
    CompressionStrategy,
    ContextManagementConfig,
    ProgressiveContextManager,
    SummaryCache,
)
from continuum.observability.trace_context import clear_trace_context, set_trace_context


def _chat(turns: int) -> list[dict]:
    msgs = []
    for i in range(1, turns + 1):
        msgs.append({"role": "user", "content": f"question {i}"})
        msgs.append({"role": "assistant", "content": f"answer {i}"})
    return msgs


def _manager(config: ContextManagementConfig):
    llm = MagicMock()
    counter = {"n": 0}

    async def chat(messages, config, auto_session):
        counter["n"] += 1
        return MagicMock(content=f"summary v{counter['n']}", usage=None)

    llm.chat = AsyncMock(side_effect=chat)
    manager = ProgressiveContextManager(config=config, llm_client=llm)
    manager._context_window_manager = MagicMock(count_tokens=MagicMock(return_value=10))
    return manager, llm


def _prompt(llm, call: int) -> str:
    return llm.chat.await_args_list[call].kwargs["messages"][0].content


async def _turn(manager, config, turns: int, chat=None, threshold_tokens=1000):
    messages = (chat or _chat(turns)) + [{"role": "user", "content": "latest"}]
    return await manager._compress_summarize(
        messages, "gpt-4o-mini", config, threshold_tokens=threshold_tokens
    )


def test_prefix_keys_match_full_keys():
    cache = SummaryCache()
    msgs = _chat(3)
    keys = cache._prefix_keys(msgs, "ns")
    assert keys == [cache._generate_key(msgs[:n], "ns") for n in range(1, len(msgs) + 1)]


async def test_turns_within_the_limit_reuse_the_summary_without_a_call():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)

    _, first = await _turn(manager, config, 3)
    compressed, second = await _turn(manager, config, 4)
    compressed3, third = await _turn(manager, config, 5)

    assert llm.chat.await_count == 1
    assert not first.summary_reused
    assert second.summary_reused and third.summary_reused
    assert compressed[0]["content"] == "[Previous conversation summary: summary v1]"
    # turn 4 follows the summary word for word, then the latest message
    assert [m["content"] for m in compressed[1:]] == ["question 4", "answer 4", "latest"]
    assert [m["content"] for m in compressed3[1:5]] == [
        "question 4",
        "answer 4",
        "question 5",
        "answer 5",
    ]


async def test_past_the_limit_summarizes_afresh_and_reuses_that():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)

    await _turn(manager, config, 3)  # v1 covers turns 1-3
    await _turn(manager, config, 5)  # 4 new messages: reuse
    _, sixth = await _turn(manager, config, 6)  # 6 new: fresh summary v2
    compressed, seventh = await _turn(manager, config, 7)  # reuse v2

    assert llm.chat.await_count == 2
    assert not sixth.summary_reused
    full = _prompt(llm, 1)
    assert "question 1" in full and "answer 6" in full  # a full summary, not of v1
    assert "summary v1" not in full
    assert seventh.summary_reused
    assert compressed[0]["content"] == "[Previous conversation summary: summary v2]"
    assert [m["content"] for m in compressed[1:3]] == ["question 7", "answer 7"]


async def test_same_history_is_still_a_plain_cache_hit():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)

    await _turn(manager, config, 3)
    _, again = await _turn(manager, config, 3)

    assert llm.chat.await_count == 1
    assert again.cache_hit and not again.summary_reused


async def test_edited_history_is_summarized_in_full():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)

    await _turn(manager, config, 3)
    edited = _chat(4)
    edited[0]["content"] = "question 1, edited"
    _, result = await _turn(manager, config, 4, chat=edited)

    assert not result.summary_reused
    assert "question 1, edited" in _prompt(llm, 1)


async def test_reuse_off_summarizes_every_turn():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=0)
    manager, llm = _manager(config)

    await _turn(manager, config, 3)
    _, result = await _turn(manager, config, 4)

    assert llm.chat.await_count == 2
    assert not result.summary_reused


async def test_other_settings_never_reuse_a_summary():
    a = ContextManagementConfig(
        summarization_model="model-a", keep_recent_messages=1, summary_reuse_messages=4
    )
    b = ContextManagementConfig(
        summarization_model="model-b", keep_recent_messages=1, summary_reuse_messages=4
    )
    manager, llm = _manager(a)

    await _turn(manager, a, 3)
    _, result = await _turn(manager, b, 4)

    assert not result.summary_reused
    assert llm.chat.await_count == 2


def test_reuse_is_off_by_default(monkeypatch):
    # The shipped default, whatever CONTEXT_SUMMARY_REUSE_MESSAGES is set to here.
    assert Settings.model_fields["context_summary_reuse_messages"].default == 0
    monkeypatch.setattr(settings, "context_summary_reuse_messages", 0)
    assert ContextManagementConfig().summary_reuse_messages == 0


async def test_default_config_summarizes_every_turn(monkeypatch):
    monkeypatch.setattr(settings, "context_summary_reuse_messages", 0)
    config = ContextManagementConfig(keep_recent_messages=1)
    manager, llm = _manager(config)

    await _turn(manager, config, 3)
    _, result = await _turn(manager, config, 4)

    assert llm.chat.await_count == 2
    assert not result.summary_reused


async def test_no_token_budget_means_no_reuse():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)

    await _turn(manager, config, 3)
    _, result = await _turn(manager, config, 4, threshold_tokens=None)

    assert llm.chat.await_count == 2
    assert not result.summary_reused


async def test_small_window_summarizes_afresh_when_reuse_would_not_fit():
    """On an 8k-class window the reused tail can push the result over the threshold.

    Then a later truncation would drop the summary first (it is the oldest
    message) and a second compression would summarize the summary. Reuse is
    skipped and the older history is summarized afresh, as before.
    """
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)
    manager._context_window_manager = MagicMock(
        count_tokens=MagicMock(side_effect=lambda msgs, _model: 1000 * len(msgs))
    )

    await _turn(manager, config, 3, threshold_tokens=3000)
    # summary + 2 reused + latest = 4 messages = 4000 tokens > 3000
    compressed, result = await _turn(manager, config, 4, threshold_tokens=3000)

    assert not result.summary_reused
    assert llm.chat.await_count == 2
    assert compressed[0]["content"] == "[Previous conversation summary: summary v2]"
    assert len(compressed) == 2

    # with room for the tail, the same turn reuses
    _, roomy = await _turn(manager, config, 5, threshold_tokens=10_000)
    assert roomy.summary_reused


async def test_compress_if_needed_on_a_small_window_keeps_the_summary():
    """End to end through compress_if_needed: the summary is never truncated away."""
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=10)
    manager, llm = _manager(config)
    window = MagicMock()
    window.count_tokens = MagicMock(side_effect=lambda msgs, _model: 1000 * len(msgs))
    # threshold 0.8 * 7000 = 5600; a reused summary must fit under 0.75 of that
    window.get_model_limits = MagicMock(return_value=MagicMock(effective_input_limit=7000))
    manager._context_window_manager = window

    reused = 0
    for turns in range(3, 9):
        messages = _chat(turns) + [{"role": "user", "content": "latest"}]
        out, result = await manager.compress_if_needed(messages, "gpt-4", config)
        reused += result.summary_reused
        assert result.was_compressed
        assert out[0]["content"].startswith("[Previous conversation summary:")
        assert not result.truncation_used
        assert window.count_tokens(out, "gpt-4") <= 5600
        if result.summary_reused:
            assert window.count_tokens(out, "gpt-4") <= 4200
    assert reused  # reuse still happens when it fits


def _expire_failures(manager) -> None:
    """Age the recorded summary failures past _FAILED_SUMMARY_TTL_SECONDS."""
    for cache in manager._caches.values():
        cache._failed = {
            k: (t - _FAILED_SUMMARY_TTL_SECONDS - 1, run) for k, (t, run) in cache._failed.items()
        }


async def test_failed_summary_is_not_cached_or_reused():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)
    llm.chat = AsyncMock(side_effect=RuntimeError("summarizer down"))

    first, _ = await _turn(manager, config, 3)
    assert first[0]["content"].startswith("Previous conversation (")  # text fallback

    # same history again, after the failure window: no cache hit, the model is tried again
    _expire_failures(manager)
    _, again = await _turn(manager, config, 3)
    assert not again.cache_hit
    assert llm.chat.await_count == 2

    # next turn: nothing to reuse, the model is tried again
    _expire_failures(manager)
    _, later = await _turn(manager, config, 4)
    assert not later.summary_reused
    assert llm.chat.await_count == 3


async def test_reuse_never_starts_the_kept_messages_inside_a_tool_exchange():
    """The kept messages would start with a tool result, cut off from the call
    that the cached summary covers. Providers reject that with a 400, so the
    older history is summarized afresh instead."""
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=6)
    manager, llm = _manager(config)

    await _turn(manager, config, 3)  # summary of q1..a3
    history = _chat(3) + [
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "assistant", "content": "answer 4"},
        {"role": "user", "content": "question 5"},
        {"role": "assistant", "content": "answer 5"},
    ]
    compressed, result = await _turn(manager, config, 0, chat=history)

    assert not result.summary_reused
    assert llm.chat.await_count == 2
    assert all(m.get("role") != "tool" for m in compressed)


async def test_a_reused_summary_leaves_headroom_under_the_threshold():
    """Reuse that lands just under the threshold left no room for the next tool
    step of the same turn, which then summarized the reused summary again."""
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)
    manager._context_window_manager = MagicMock(
        count_tokens=MagicMock(side_effect=lambda msgs, _model: 1000 * len(msgs))
    )

    await _turn(manager, config, 3, threshold_tokens=4000)
    # summary + 2 reused + latest = 4000 tokens: under the threshold, but no headroom
    _, tight = await _turn(manager, config, 4, threshold_tokens=4000)
    assert not tight.summary_reused
    assert llm.chat.await_count == 2

    # next turn reuses v2: summary + 2 reused + latest = 4000, under 0.75 * 5400
    _, roomy = await _turn(manager, config, 5, threshold_tokens=5400)
    assert roomy.summary_reused
    assert llm.chat.await_count == 2


async def test_failed_summary_is_cached_when_reuse_is_off():
    """With reuse off (the default) the fallback is cached, as before: the same
    history does not call the summarizer, and wait out its timeout, again."""
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=0)
    manager, llm = _manager(config)
    llm.chat = AsyncMock(side_effect=TimeoutError())

    first, _ = await _turn(manager, config, 3)
    assert first[0]["content"].startswith("Previous conversation (")
    again, result = await _turn(manager, config, 3)

    assert result.cache_hit
    assert again[0] == first[0]
    assert llm.chat.await_count == 1


async def test_an_empty_summary_reply_is_not_cached_or_reused():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)
    llm.chat = AsyncMock(return_value=MagicMock(content="  ", usage=None))

    first, _ = await _turn(manager, config, 3)
    assert first[0]["content"].startswith("Previous conversation (")  # text fallback

    _expire_failures(manager)
    _, again = await _turn(manager, config, 3)
    _expire_failures(manager)
    _, later = await _turn(manager, config, 4)
    assert not again.cache_hit
    assert not later.summary_reused
    assert llm.chat.await_count == 3


def _chat_with_a_tool_call(turns: int) -> list[dict]:
    """A chat whose first turn is a tool-call message with no text, as the
    executor writes it (``content: None``)."""
    return [
        {"role": "user", "content": "look it up"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        *_chat(turns),
    ]


async def test_an_empty_summary_reply_with_reuse_off_is_kept_and_cached():
    """At the default (0) an empty reply gives what it always gave: an empty
    summary, cached, so repeated passes call the summarizer once."""
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=0)
    manager, llm = _manager(config)
    llm.chat = AsyncMock(return_value=MagicMock(content="", usage=None))
    chat = _chat_with_a_tool_call(3)

    first, _ = await _turn(manager, config, 0, chat=chat)
    for _ in range(3):
        again, result = await _turn(manager, config, 0, chat=chat)
        assert result.cache_hit
        assert again == first

    assert first[0]["content"] == "[Previous conversation summary: ]"
    assert llm.chat.await_count == 1


async def test_an_empty_summary_reply_with_reuse_on_falls_back_to_text():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)
    llm.chat = AsyncMock(return_value=MagicMock(content="  ", usage=None))

    first, _ = await _turn(manager, config, 0, chat=_chat_with_a_tool_call(3))

    text = first[0]["content"]
    assert text.startswith("Previous conversation (")
    assert "1. user: look it up..." in text
    assert "assistant: None" not in text


async def test_a_failed_summary_over_a_tool_call_message_is_cached_with_reuse_off():
    """The text fallback used to raise on ``content: None``, so the history was
    truncated instead and the summarizer was tried again on every pass."""
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=0)
    manager, llm = _manager(config)
    llm.chat = AsyncMock(side_effect=TimeoutError())
    chat = _chat_with_a_tool_call(3)

    first, _ = await _turn(manager, config, 0, chat=chat)
    _, again = await _turn(manager, config, 0, chat=chat)

    assert first[0]["content"].startswith("Previous conversation (")
    assert again.cache_hit
    assert llm.chat.await_count == 1


async def test_compression_goes_through_summarize_messages():
    """A subclass override, or a test patch, of _summarize_messages applies to
    compression again; it is cached and reused like a model summary."""

    class Custom(ProgressiveContextManager):
        calls = 0

        async def _summarize_messages(self, messages, model, config):
            Custom.calls += 1
            return [{"role": "assistant", "content": "[custom summary]"}]

    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager = Custom(config=config, llm_client=MagicMock())
    manager._context_window_manager = MagicMock(count_tokens=MagicMock(return_value=10))

    first, _ = await _turn(manager, config, 3)
    _, again = await _turn(manager, config, 3)
    _, later = await _turn(manager, config, 4)

    assert first[0]["content"] == "[custom summary]"
    assert again.cache_hit and later.summary_reused
    assert Custom.calls == 1

    plain, _ = _manager(config)
    with patch.object(
        plain,
        "_summarize_messages",
        AsyncMock(return_value=[{"role": "assistant", "content": "p"}]),
    ) as patched:
        out, _ = await _turn(plain, config, 3)
    patched.assert_awaited_once()
    assert out[0]["content"] == "p"


async def test_one_agents_reuse_setting_is_not_the_process_wide_fallback(monkeypatch):
    """The first agent through the message builder created the process-wide
    manager with its own config, so LLMClient's pass for agents with no config
    of their own reused summaries with that agent's summary_reuse_messages."""
    import continuum.llm.context_management as cm
    from continuum.agent.base import BaseAgent
    from continuum.agent.config import AgentConfig, AgentMemoryConfig
    from continuum.agent.execution.message_builder import MessageBuilder
    from continuum.agent.utils.context_utils import create_run_context

    monkeypatch.setattr(settings, "context_summary_reuse_messages", 0)
    monkeypatch.setattr(cm, "_global_context_manager", None)
    agent = BaseAgent(
        name="reuser",
        instructions="You are helpful.",
        config=AgentConfig(
            input_sanitization=False,
            injection_detection=False,
            context_management=ContextManagementConfig(summary_reuse_messages=5),
        ),
        memory_config=AgentMemoryConfig(search_memories=False),
    )
    builder = MessageBuilder(
        memory_service=MagicMock(retrieve_memories=AsyncMock(return_value=[])),
        session_service=MagicMock(get_conversation_history=AsyncMock(return_value=[])),
    )
    await builder.prepare_messages(agent, "hello", create_run_context())

    assert cm.get_progressive_context_manager().config.summary_reuse_messages == 0


def _tool_loop_step(step: int) -> list[dict]:
    """A chat of 4 turns, then the current turn's question and ``step`` tool exchanges."""
    msgs = _chat(4) + [{"role": "user", "content": "current question"}]
    for i in range(1, step + 1):
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "t"}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"})
    return msgs


async def _tool_loop_summary_calls(reuse: int) -> int:
    config = ContextManagementConfig(
        keep_recent_messages=2,
        summary_reuse_messages=reuse,
        compression_strategy=CompressionStrategy.SUMMARIZE_OLD,
    )
    manager, llm = _manager(config)
    llm.chat = AsyncMock(side_effect=TimeoutError())
    manager._context_window_manager.count_tokens = MagicMock(return_value=10_000)
    manager._context_window_manager.get_model_limits = MagicMock(
        return_value=MagicMock(effective_input_limit=10_000)
    )
    set_trace_context(run_id=f"tool-loop-{reuse}")  # one run, as under the runner
    try:
        for step in range(1, 7):
            await manager.compress_if_needed(_tool_loop_step(step), "gpt-4o-mini", config=config)
    finally:
        clear_trace_context()
    return llm.chat.await_count


async def test_a_failing_summarizer_is_not_called_on_every_tool_step_with_reuse_on():
    """6-step tool loop while the summarizer times out: with reuse on, the failed
    history is not summarized again within the turn, so it makes no more calls
    than with reuse off (each call can wait out summarization_timeout)."""
    with_reuse = await _tool_loop_summary_calls(4)
    without_reuse = await _tool_loop_summary_calls(0)
    assert with_reuse <= without_reuse
    assert with_reuse == 1


async def test_a_recent_failure_covers_longer_histories_until_it_expires():
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)
    llm.chat = AsyncMock(side_effect=RuntimeError("summarizer down"))
    set_trace_context(run_id="run-1")

    first, _ = await _turn(manager, config, 3)
    _, same = await _turn(manager, config, 3)
    longer, _ = await _turn(manager, config, 4)
    assert llm.chat.await_count == 1
    assert longer[0]["content"].startswith("Previous conversation (")  # text fallback

    # another config namespace is not covered
    other = ContextManagementConfig(
        keep_recent_messages=1, summary_reuse_messages=4, summarization_model="other-model"
    )
    await _turn(manager, other, 3)
    assert llm.chat.await_count == 2

    _expire_failures(manager)
    await _turn(manager, config, 4)
    assert llm.chat.await_count == 3
    clear_trace_context()


async def test_a_failure_in_another_run_does_not_cover_a_longer_history():
    """Another conversation that starts with the same messages as one whose
    summary just failed still calls the summarizer; the same history does not."""
    config = ContextManagementConfig(keep_recent_messages=1, summary_reuse_messages=4)
    manager, llm = _manager(config)
    llm.chat = AsyncMock(side_effect=RuntimeError("summarizer down"))
    try:
        set_trace_context(run_id="run-a")
        await _turn(manager, config, 3)
        assert llm.chat.await_count == 1

        set_trace_context(run_id="run-b")  # another conversation, same start
        await _turn(manager, config, 4)
        assert llm.chat.await_count == 2
        await _turn(manager, config, 3)  # exactly the history that just failed
        assert llm.chat.await_count == 2

        clear_trace_context()  # outside a run: only the same history counts
        await _turn(manager, config, 5)
        assert llm.chat.await_count == 3
    finally:
        clear_trace_context()


def test_failure_records_are_bounded():
    cache = SummaryCache(max_size=3)
    try:
        set_trace_context(run_id="run-1")
        for i in range(10):
            cache.mark_failed([{"role": "user", "content": f"m{i}"}])
        assert len(cache._failed) == 3
        assert cache.failed_recently(
            [{"role": "user", "content": "m9"}, {"role": "user", "content": "x"}]
        )
        assert not cache.failed_recently([{"role": "user", "content": "m0"}])
    finally:
        clear_trace_context()


class _DevSignature(ProgressiveContextManager):
    """Overrides _compress_summarize with the signature it has on dev."""

    calls = 0

    async def _compress_summarize(self, messages, model, config):
        _DevSignature.calls += 1
        return await super()._compress_summarize(messages, model, config)


async def test_an_override_with_the_dev_signature_still_summarizes_at_default_settings():
    for strategy in (CompressionStrategy.SMART, CompressionStrategy.SUMMARIZE_OLD):
        _DevSignature.calls = 0
        config = ContextManagementConfig(
            keep_recent_messages=1, summary_reuse_messages=0, compression_strategy=strategy
        )
        llm = MagicMock()
        llm.chat = AsyncMock(return_value=MagicMock(content="the summary", usage=None))
        manager = _DevSignature(config=config, llm_client=llm)
        manager._context_window_manager = MagicMock(
            count_tokens=MagicMock(side_effect=lambda msgs, _model: 1000 * len(msgs)),
            get_model_limits=MagicMock(return_value=MagicMock(effective_input_limit=10_000)),
        )

        compressed, result = await manager.compress_if_needed(
            _chat(6) + [{"role": "user", "content": "latest"}], "gpt-4o-mini", config=config
        )

        assert _DevSignature.calls == 1, strategy
        assert result.summarization_used, strategy
        assert "the summary" in compressed[0]["content"], strategy
