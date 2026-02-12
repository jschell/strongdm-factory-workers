import os
from typing import Iterator

import openai

from ..types import Completion, CompletionChunk, Request
from .base import Provider


class OpenAIProvider(Provider):
    """OpenAI LLM provider."""

    def __init__(self, api_key: str | None = None) -> None:
        self.client = openai.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def complete(self, request: Request) -> Completion:
        """Generate a blocking completion using OpenAI."""
        try:
            response = self.client.chat.completions.create(
                model=request.model,
                messages=[
                    {"role": m.role, "content": m.content} for m in request.messages
                ],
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
            raise RuntimeError(f"OpenAI connection failed: {e}") from e

    def stream(self, request: Request) -> Iterator[CompletionChunk]:
        """Generate a streaming completion using OpenAI."""
        try:
            stream = self.client.chat.completions.create(
                model=request.model,
                messages=[
                    {"role": m.role, "content": m.content} for m in request.messages
                ],
                stream=True,
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield CompletionChunk(content=chunk.choices[0].delta.content)
        except (ConnectionError, TimeoutError) as e:
            raise RuntimeError(f"OpenAI connection failed: {e}") from e

    def is_available(self) -> bool:
        """Check if OpenAI API key is configured."""
        return os.getenv("OPENAI_API_KEY") is not None
