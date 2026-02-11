import openai
import os
from typing import Iterator

from unified_llm.base import Provider
from unified_llm.types import Completion, CompletionChunk, Request


class OllamaProvider(Provider):
    """Ollama LLM provider (OpenAI-compatible API)."""

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.client = openai.OpenAI(
            base_url=base_url,
            api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
        )

    def complete(self, request: Request) -> Completion:
        """Generate a blocking completion using Ollama."""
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
            )
        except (ConnectionError, TimeoutError) as e:
            raise RuntimeError(f"Ollama connection failed: {e}") from e

    def stream(self, request: Request) -> Iterator[CompletionChunk]:
        """Generate a streaming completion using Ollama."""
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
            raise RuntimeError(f"Ollama connection failed: {e}") from e

    def is_available(self) -> bool:
        """Check if Ollama is configured (checks if localhost is accessible)."""
        try:
            import requests

            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            return response.status_code == 200
        except Exception:
            return False
