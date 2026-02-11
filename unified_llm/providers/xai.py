import openai
import os
from typing import Iterator

from unified_llm.base import Provider
from unified_llm.types import Completion, CompletionChunk, Request


class XAIProvider(Provider):
    """xAI LLM provider (OpenAI-compatible API)."""

    def __init__(self, api_key: str | None = None) -> None:
        self.client = openai.OpenAI(
            base_url="https://api.x.ai/v1",
            api_key=api_key or os.getenv("XAI_API_KEY"),
        )

    def complete(self, request: Request) -> Completion:
        """Generate a blocking completion using xAI."""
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
            raise RuntimeError(f"xAI connection failed: {e}") from e

    def stream(self, request: Request) -> Iterator[CompletionChunk]:
        """Generate a streaming completion using xAI."""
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
            raise RuntimeError(f"xAI connection failed: {e}") from e

    def is_available(self) -> bool:
        """Check if xAI API key is configured."""
        return os.getenv("XAI_API_KEY") is not None
