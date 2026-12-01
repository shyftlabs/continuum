"""
Shared types for the evaluation module.

EvalCase     — one test case (input + optional expected output + optional retrieved context)
CriterionScore — score for one criterion (0–1 float + reasoning)
EvalResult   — aggregate result for one EvalCase (list of CriterionScores + overall)
EvalStatus   — outcome enum
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any


class EvalStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"


@dataclass
class EvalCase:
    """
    A single evaluation test case.

    input_text:      The user question / prompt sent to the agent.
    expected_output: Optional gold-standard reference answer.
    context:         Retrieved document chunks — required for RAGAS metrics,
                     optional (empty list) for generation-only evaluation.
    metadata:        Arbitrary key-value pairs (dataset item IDs, tags, etc.).
    case_id:         Stable identifier — auto-generated UUID fragment if not provided.
    """

    input_text: str
    expected_output: str | None = None
    context: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    case_id: str = field(default_factory=lambda: f"case_{uuid.uuid4().hex[:12]}")

    def __post_init__(self) -> None:
        # Coerce context to list[str] if a single string is passed
        if isinstance(self.context, str):
            object.__setattr__(self, "context", [self.context])
        elif not isinstance(self.context, list):
            raise TypeError(
                f"EvalCase.context must be a list of strings, got {type(self.context).__name__}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "input_text": self.input_text,
            "expected_output": self.expected_output,
            "context": self.context,
            "metadata": self.metadata,
        }

    @classmethod
    def from_run(
        cls,
        input_text: str,
        run: Any,
        *,
        tools: list[str] | tuple[str, ...] | set[str] | None = None,
        expected_output: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EvalCase:
        """A case whose context is what the agent's tools actually returned.

        RAGAS faithfulness and context metrics need the retrieved text. Filling it
        in by hand meant re-running the retrieval outside the agent, which can
        return something different from what the agent saw. Pass the run's
        ``AgentResponse`` or its messages (``AgentResponse.messages``); ``tools``
        keeps only those tools' results (matched on the tool name or its last
        ``__`` segment, so ``"vector_search"`` matches ``"docs__vector_search"``).
        See ``contexts_from_messages`` for what is skipped and what is covered.

        Covers a non-streamed ``run()``: ``run_stream()`` returns no messages.
        Tool output is copied verbatim, with no redaction or data-label check, so
        a case passed to ``LangfuseDatasetClient.add_case`` or ``RagasEvaluator``
        sends it as-is to Langfuse or the judge model.
        """
        return cls(
            input_text=input_text,
            expected_output=expected_output,
            context=contexts_from_messages(run, tools=tools),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        return cls(
            input_text=data.get("input_text", ""),
            expected_output=data.get("expected_output"),
            context=data.get("context", []),
            metadata=data.get("metadata", {}),
            case_id=data.get("case_id", f"case_{uuid.uuid4().hex[:12]}"),
        )


@dataclass
class CriterionScore:
    """
    Score for a single evaluation criterion.

    criterion: Human-readable label, e.g. "correctness", "faithfulness".
    score:     Numeric value in [0.0, 1.0].
    passed:    True when score >= the configured pass_threshold.
    reasoning: Verbatim LLM explanation — key for debugging low scores.
    metadata:  Provider-specific extras (metric threshold, etc.).
    """

    criterion: str
    score: float
    passed: bool
    reasoning: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion": self.criterion,
            "score": self.score,
            "passed": self.passed,
            "reasoning": self.reasoning,
            "metadata": self.metadata,
        }


@dataclass
class EvalResult:
    """
    Aggregate result for one EvalCase evaluated by one evaluator.

    scores:            Per-criterion CriterionScore list.
    overall_score:     Mean of all criterion scores (None if scores is empty).
    overall_passed:    True only when all criteria pass.
    status:            EvalStatus enum.
    evaluator_name:    Name of the agent / evaluator that produced this result.
    case_id:           Back-reference to EvalCase.case_id.
    agent_response:    The agent output that was judged.
    latency_ms:        Wall-clock time to produce the evaluation (milliseconds).
    langfuse_trace_id: Set by LangfuseDatasetClient when linked to a run.
    created_at:        UTC timestamp.
    metadata:          Arbitrary extras (raw token usage, error messages, etc.).
    """

    scores: list[CriterionScore] = field(default_factory=list)
    overall_score: float | None = None
    overall_passed: bool = False
    status: EvalStatus = EvalStatus.SKIPPED
    evaluator_name: str = ""
    case_id: str = ""
    agent_response: str = ""
    latency_ms: int = 0
    langfuse_trace_id: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = field(default_factory=dict)

    def compute_overall(self, pass_threshold: float = 0.7) -> None:
        """
        Recompute overall_score and overall_passed from self.scores in place.

        Called after the scores list is fully populated. Sets status to
        PASSED or FAILED based on whether every criterion passes.
        """
        if not self.scores:
            self.overall_score = None
            self.overall_passed = False
            self.status = EvalStatus.SKIPPED
            return

        self.overall_score = sum(s.score for s in self.scores) / len(self.scores)

        # Mark each criterion passed/failed against the threshold
        for s in self.scores:
            s.passed = s.score >= pass_threshold

        self.overall_passed = all(s.passed for s in self.scores)
        self.status = EvalStatus.PASSED if self.overall_passed else EvalStatus.FAILED

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "evaluator_name": self.evaluator_name,
            "overall_score": self.overall_score,
            "overall_passed": self.overall_passed,
            "status": self.status.value,
            "scores": [s.to_dict() for s in self.scores],
            "agent_response": self.agent_response,
            "latency_ms": self.latency_ms,
            "langfuse_trace_id": self.langfuse_trace_id,
            "created_at": self.created_at.isoformat(),
            "metadata": {k: v for k, v in self.metadata.items() if not k.startswith("_")},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalResult:
        scores = [
            CriterionScore(
                criterion=s["criterion"],
                score=s["score"],
                passed=s["passed"],
                reasoning=s.get("reasoning", ""),
                metadata=s.get("metadata", {}),
            )
            for s in data.get("scores", [])
        ]
        return cls(
            scores=scores,
            overall_score=data.get("overall_score"),
            overall_passed=data.get("overall_passed", False),
            status=EvalStatus(data.get("status", EvalStatus.SKIPPED)),
            evaluator_name=data.get("evaluator_name", ""),
            case_id=data.get("case_id", ""),
            agent_response=data.get("agent_response", ""),
            latency_ms=data.get("latency_ms", 0),
            langfuse_trace_id=data.get("langfuse_trace_id"),
            metadata=data.get("metadata", {}),
        )


# Tool results that are not retrieved content: the think tool's acknowledgement
# and a handoff's result (the child's answer, or "Handoff failed: ...").
_NON_CONTEXT_TOOLS = ("think",)
_HANDOFF_TOOL_PREFIX = "handoff_to_"


def contexts_from_messages(
    messages: Any, *, tools: list[str] | tuple[str, ...] | set[str] | None = None
) -> list[str]:
    """Tool results from a run's messages, in order, as eval context strings.

    ``messages`` is a list of messages or an ``AgentResponse``. Each tool result is
    paired with the assistant tool call that asked for it (by ``tool_call_id``) to
    know which tool produced it. ``tools=None`` keeps every tool's results; a list
    keeps only those tools (``[]`` keeps none).

    Whatever the filter, skipped are empty results, the ``think`` tool's,
    ``handoff_to_*`` results and tool-error envelopes (a JSON object with an
    ``error_type`` key and no keys besides ``error``, ``error_type`` and
    ``is_error``), which are not retrieved content and would skew the scores.
    Other tool-error, approval and refusal strings are kept.

    Only the top-level agent's own tool results are covered. Given an
    ``AgentResponse`` from a handoff with ``return_to_parent=False``, the handed-off
    agent's results (``handoff_result.response.messages``) are included too; with
    the default ``return_to_parent=True`` the parent keeps only the child's
    answer, so the child's tool results are not available. The child's messages
    repeat the parent's history, so a result seen twice (same ``tool_call_id``
    and content) is kept once.

    Raises ``TypeError`` for anything else (a ``str``, a dict such as
    ``AgentResponse.to_dict()``, a generator, a list whose items are not
    messages such as ``["a", "b"]``), rather than returning an empty context
    that would read as "no retrieval".
    """
    if isinstance(tools, str):
        raise TypeError("tools must be a list of tool names, not a str")
    if not isinstance(messages, (list, tuple)) and (
        isinstance(messages, (str, bytes, Mapping)) or not hasattr(messages, "messages")
    ):
        raise TypeError(
            "messages must be a list of messages or an AgentResponse, "
            f"not {type(messages).__name__}"
        )
    wanted = None if tools is None else set(tools)
    names: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()
    contexts: list[str] = []
    for message in _run_messages(messages):
        if not isinstance(message, dict) and not hasattr(message, "role"):
            raise TypeError(
                "messages must be message dicts or message objects with a role, "
                f"not {type(message).__name__}"
            )
        m = message if isinstance(message, dict) else _message_dict(message)
        if m.get("role") == "assistant":
            for call in m.get("tool_calls") or []:
                call = call if isinstance(call, dict) else _message_dict(call)
                fn = call.get("function") or {}
                fn = fn if isinstance(fn, dict) else _message_dict(fn)
                names[call.get("id") or ""] = fn.get("name") or ""
        elif m.get("role") == "tool":
            call_id = m.get("tool_call_id") or ""
            name = names.get(call_id, "")
            short = name.split("__")[-1]
            if short in _NON_CONTEXT_TOOLS or short.startswith(_HANDOFF_TOOL_PREFIX):
                continue
            if wanted is not None and name not in wanted and short not in wanted:
                continue
            content = m.get("content")
            if not isinstance(content, str):
                content = "" if content is None else str(content)
            if not content.strip() or _is_error_envelope(content):
                continue
            if call_id:
                if (call_id, content) in seen:
                    continue
                seen.add((call_id, content))
            contexts.append(content)
    return contexts


def _run_messages(run: Any, _depth: int = 0) -> list[Any]:
    """The messages of a run: a message list, or an AgentResponse and its handoff child."""
    if isinstance(run, (list, tuple)):
        return list(run)
    messages = list(getattr(run, "messages", None) or [])
    handoff = getattr(run, "handoff_result", None)
    child = getattr(handoff, "response", None)
    # Bounded: a handoff chain is limited by the runner's max depth anyway.
    if child is not None and child is not run and _depth < 32:
        messages.extend(_run_messages(child, _depth + 1))
    return messages


_ERROR_ENVELOPE_KEYS = frozenset({"error", "error_type", "is_error"})


def _is_error_envelope(content: str) -> bool:
    """A tool-error result such as ``{"error": "...", "error_type": "TimeoutError"}``.

    Only an object made of the SDK's envelope keys counts; a record that carries
    ``error_type`` next to other fields (a log or incident entry) is data.
    """
    text = content.lstrip()
    if not text.startswith("{"):
        return False
    try:
        data = json.loads(text)
    except ValueError:
        return False
    return isinstance(data, dict) and "error_type" in data and set(data) <= _ERROR_ENVELOPE_KEYS


def _message_dict(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(getattr(obj, "__dict__", {}))
