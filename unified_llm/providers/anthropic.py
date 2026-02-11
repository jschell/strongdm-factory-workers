# In unified_llm/providers/anthropic.py
"""
Anthropic LLM provider - supports Claude 4.6, Sonnet 4.5, and Haiku 4.5
"""

import anthropic
import os
from typing import Iterator

from ..types import Completion, CompletionChunk, Request
from .base import Provider


class AnthropicProvider(Provider):
    """Anthropic LLM provider."""

    def __init__(self, api_key: str | None = None) -> None:
        self.client = anthropic.Anthropic(
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY")
        )

    def complete(self, request: Request) -> Completion:
        """Generate a blocking completion using Anthropic."""
        try:
            system = next(
                (m.content for m in request.messages if m.role == "system"),
                None,
            )
            messages = [
                {"role": m.role, "content": m.content}
                for m in request.messages
                if m.role != "system"
            ]

            kwargs = {
                "model": request.model,
                "messages": messages,
                "max_tokens": request.max_tokens,
            }
            if system:
                kwargs["system"] = system

            response = self.client.messages.create(**kwargs)
            return Completion(content=response.content[0].text, model=response.model)
        except (ConnectionError, TimeoutError) as e:
            raise RuntimeError(f"Anthropic connection failed: {e}") from e

    def stream(self, request: Request) -> Iterator[CompletionChunk]:
        """Generate a streaming completion using Anthropic."""
        try:
            system = next(
                (m.content for m in request.messages if m.role == "system"),
                None,
            )
            messages = [
                {"role": m.role, "content": m.content}
                for m in request.messages
                if m.role != "system"
            ]

            kwargs = {
                "model": request.model,
                "messages": messages,
                "max_tokens": request.max_tokens,
            }
            if system:
                kwargs["system"] = system

            with self.client.messages.stream(**kwargs) as stream:
                for text in stream.text_stream:
                    yield CompletionChunk(content=text)
        except (ConnectionError, TimeoutError) as e:
            raise RuntimeError(f"Anthropic connection failed: {e}") from e

    def is_available(self) -> bool:
        """Check if Anthropic API key is configured."""
        return os.getenv("ANTHROPIC_API_KEY") is not None
