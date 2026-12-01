"""
Type definitions for the LLM module.

Provides Pydantic models for structured data handling with LLM responses.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# Type alias for tool call input (can be ToolCall object or dict)
# Used throughout the SDK for flexible tool call handling
ToolCallDict = dict[str, Any]


# NOTE: FunctionCall and ToolCall must be defined BEFORE ChatMessage
# because ChatMessage references them. This ensures Pydantic can properly
# deserialize nested models when loading from dict/JSON.


def provider_extras(function: Any) -> dict[str, Any]:
    """Provider-specific fields an upstream attached to a tool call's function.

    Tool calls are not always pure data: some providers attach state that must
    come back unchanged on the next turn. Gemini 3.x signs each function call
    with a ``thought_signature`` and rejects the whole request (400) if the
    replayed call lacks it — which only bites from turn 2 onward.

    Reads the extras the SDK already parsed rather than naming fields, so a
    provider adding one costs no change here. Accepts SDK models (Pydantic,
    ``extra="allow"``) and plain dicts alike.
    """
    if isinstance(function, dict):
        return {k: v for k, v in function.items() if k not in ("name", "arguments")}
    extras = getattr(function, "model_extra", None)
    return dict(extras) if isinstance(extras, dict) else {}


class FunctionCall(BaseModel):
    """Represents a function call in a message.

    Accepts unknown fields so provider-specific state (Gemini's
    ``thought_signature``, and whatever comes next) survives the round trip
    instead of being silently dropped between the response and the replay.
    """

    model_config = ConfigDict(extra="allow")

    name: str
    arguments: str  # JSON string of arguments

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format, including any provider extras.

        Extras are emitted only when present, so a provider that sends none
        still receives exactly the OpenAI shape it expects.
        """
        return {"name": self.name, "arguments": self.arguments, **(self.model_extra or {})}


class ToolCall(BaseModel):
    """Represents a tool call in a message."""

    id: str
    type: Literal["function"] = "function"
    function: FunctionCall

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "id": self.id,
            "type": self.type,
            "function": self.function.to_dict(),
        }


# Union type for flexible tool call handling
# Accepts either a ToolCall Pydantic model or a raw dictionary
ToolCallInput = ToolCall | ToolCallDict


class ChatMessage(BaseModel):
    """Represents a chat message in a conversation."""

    role: Literal["system", "user", "assistant", "tool", "function"]
    content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    function_call: FunctionCall | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format for LLM provider APIs."""
        result: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            result["content"] = self.content
        if self.name is not None:
            result["name"] = self.name
        if self.tool_calls is not None:
            result["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            result["tool_call_id"] = self.tool_call_id
        if self.function_call is not None:
            result["function_call"] = self.function_call.to_dict()
        return result


class FunctionDefinition(BaseModel):
    """Defines a function that can be called by the model."""

    name: str
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format."""
        result: dict[str, Any] = {"name": self.name}
        if self.description:
            result["description"] = self.description
        if self.parameters:
            result["parameters"] = self.parameters
        return result


class ToolDefinition(BaseModel):
    """Defines a tool that can be used by the model."""

    type: Literal["function"] = "function"
    function: FunctionDefinition

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format."""
        return {"type": self.type, "function": self.function.to_dict()}


class Usage(BaseModel):
    """Token usage statistics for a completion.

    ``cache_read_tokens`` and ``cache_write_tokens`` are the prompt tokens read
    from and written to the provider's prompt cache. Both are part of
    ``prompt_tokens``; they are priced differently from the other input tokens.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def _count(value: Any) -> int:
    """A token count from an SDK usage field: an int, else 0 (missing or None)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


class LLMResponse(BaseModel):
    """Represents a complete response from an LLM."""

    id: str | None = None
    model: str
    content: str | None = None
    role: str = "assistant"
    tool_calls: list[ToolCall] | None = None
    function_call: FunctionCall | None = None
    usage: Usage | None = None
    finish_reason: str | None = None
    raw_response: dict[str, Any] | None = None

    @classmethod
    def from_openai_response(cls, response: Any) -> "LLMResponse":
        """Create LLMResponse from an OpenAI SDK response (also used for Gemini compat)."""
        choice = response.choices[0] if response.choices else None
        message = choice.message if choice else None

        tool_calls = None
        if message and message.tool_calls:
            tool_calls = [
                ToolCall(
                    id=tc.id,
                    type=tc.type,
                    function=FunctionCall(
                        name=tc.function.name,
                        arguments=tc.function.arguments,
                        **provider_extras(tc.function),
                    ),
                )
                for tc in message.tool_calls
            ]

        function_call = None
        if message and hasattr(message, "function_call") and message.function_call:
            function_call = FunctionCall(
                name=message.function_call.name,
                arguments=message.function_call.arguments,
            )

        usage = None
        if response.usage:
            # Cached prompt tokens are already counted in prompt_tokens.
            details = getattr(response.usage, "prompt_tokens_details", None)
            usage = Usage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
                cache_read_tokens=_count(getattr(details, "cached_tokens", None)),
            )

        return cls(
            id=response.id,
            model=response.model,
            content=message.content if message else None,
            role=message.role if message else "assistant",
            tool_calls=tool_calls,
            function_call=function_call,
            usage=usage,
            finish_reason=choice.finish_reason if choice else None,
            raw_response=response.model_dump() if hasattr(response, "model_dump") else None,
        )

    @classmethod
    def from_anthropic_response(cls, response: Any, model: str) -> "LLMResponse":
        """Create LLMResponse from an Anthropic SDK response."""
        import json as _json

        text_content: str | None = None
        tool_calls: list[ToolCall] | None = None

        for block in response.content:
            if block.type == "text":
                text_content = block.text
            elif block.type == "tool_use":
                if tool_calls is None:
                    tool_calls = []
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        type="function",
                        function=FunctionCall(
                            name=block.name,
                            arguments=_json.dumps(block.input),
                        ),
                    )
                )

        usage = None
        if response.usage:
            # Anthropic's input_tokens excludes the prompt-cache reads and
            # writes; they are added so prompt_tokens counts the whole prompt,
            # as it does for OpenAI-compatible responses.
            cache_read = _count(getattr(response.usage, "cache_read_input_tokens", None))
            cache_write = _count(getattr(response.usage, "cache_creation_input_tokens", None))
            prompt_tokens = response.usage.input_tokens + cache_read + cache_write
            completion_tokens = response.usage.output_tokens
            usage = Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )

        finish_reason_map = {
            "end_turn": "stop",
            "tool_use": "tool_calls",
            "max_tokens": "length",
            "stop_sequence": "stop",
        }
        finish_reason = finish_reason_map.get(response.stop_reason or "", response.stop_reason)

        return cls(
            id=response.id,
            model=model,
            content=text_content,
            role="assistant",
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
        )


class StreamChunk(BaseModel):
    """Represents a single chunk from a streaming response."""

    id: str | None = None
    model: str | None = None
    content: str | None = None
    role: str | None = None
    tool_calls: list[ToolCall] | None = None
    finish_reason: str | None = None
    is_finished: bool = False
    # Token usage for the whole call, on the closing chunk only (when the provider reports it).
    usage: Usage | None = None

    @classmethod
    def from_openai_chunk(cls, chunk: Any) -> "StreamChunk":
        """Create StreamChunk from an OpenAI SDK streaming chunk (also used for Gemini compat)."""
        choice = chunk.choices[0] if chunk.choices else None
        delta = choice.delta if choice else None

        tool_calls = None
        if delta and delta.tool_calls:
            tool_calls = [
                ToolCall(
                    id=tc.id or "",
                    type=tc.type or "function",
                    function=FunctionCall(
                        name=tc.function.name or "",
                        arguments=tc.function.arguments or "",
                        **provider_extras(tc.function),
                    ),
                )
                for tc in delta.tool_calls
                if tc.function
            ]

        return cls(
            id=chunk.id,
            model=chunk.model,
            content=delta.content if delta else None,
            role=delta.role if delta else None,
            tool_calls=tool_calls if tool_calls else None,
            finish_reason=choice.finish_reason if choice else None,
            is_finished=choice.finish_reason is not None if choice else False,
        )

    @classmethod
    def from_anthropic_response(cls, response: Any, model: str) -> "StreamChunk":
        """Create a final StreamChunk from a completed Anthropic message (end of stream)."""
        import json as _json

        tool_calls: list[ToolCall] | None = None
        for block in response.content:
            if block.type == "tool_use":
                if tool_calls is None:
                    tool_calls = []
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        type="function",
                        function=FunctionCall(
                            name=block.name,
                            arguments=_json.dumps(block.input),
                        ),
                    )
                )

        finish_reason_map = {
            "end_turn": "stop",
            "tool_use": "tool_calls",
            "max_tokens": "length",
        }
        finish_reason = finish_reason_map.get(response.stop_reason or "", response.stop_reason)

        return cls(
            model=model,
            content=None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            is_finished=True,
        )
