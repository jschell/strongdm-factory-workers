from dataclasses import dataclass


@dataclass
class Message:
    """A message in a conversation with an LLM."""

    role: str
    content: str


@dataclass
class Request:
    """A request to an LLM provider."""

    model: str
    messages: list[Message]
    temperature: float = 0.3
    max_tokens: int = 4096
    provider_options: dict[str, object] | None = None


@dataclass
class Completion:
    """A completion response from an LLM provider."""

    content: str
    model: str
    usage: dict[str, int] | None = None


@dataclass
class CompletionChunk:
    """A chunk of a streaming completion response."""

    content: str
    finish_reason: str | None = None
