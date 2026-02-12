"""
Base class for OpenAI-compatible providers (Groq, xAI, Ollama, etc.).
"""

import os
from typing import ClassVar, Iterator

import openai

from ..types import Completion, CompletionChunk, Request
from .base import Provider


class OpenAICompatibleProvider(Provider):
    """Base class for providers that implement the OpenAI Chat Completions API."""

    base_url: ClassVar[str]
    env_var: ClassVar[str]
    provider_name: ClassVar[str]

    def __init__(self, api_key: str | None = None) -> None:
        self.client = openai.OpenAI(
            base_url=self.base_url,
            api_key=api_key or os.getenv(self.env_var, ""),
        )

    def complete(self, request: Request) -> Completion:
        """Generate a blocking completion."""
        try:
            response = self.client.chat.completions.create(
                model=request.model,
                messages=[{"role": m.role, "content": m.content} for m in request.messages],
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
            return Completion(
                content=response.choices[0].message.content,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                },
            )
        except (ConnectionError, TimeoutError) as e:
            raise RuntimeError(f"{self.provider_name} connection failed: {e}") from e

    def stream(self, request: Request) -> Iterator[CompletionChunk]:
        """Generate a streaming completion."""
        try:
            stream = self.client.chat.completions.create(
                model=request.model,
                messages=[{"role": m.role, "content": m.content} for m in request.messages],
                stream=True,
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield CompletionChunk(content=chunk.choices[0].delta.content)
        except (ConnectionError, TimeoutError) as e:
            raise RuntimeError(f"{self.provider_name} connection failed: {e}") from e

    def is_available(self) -> bool:
        """Check if the provider API key is configured."""
        return bool(os.getenv(self.env_var))
