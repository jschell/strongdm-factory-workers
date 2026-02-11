import google.generativeai as genai
import os
from typing import Iterator

from ..types import Completion, CompletionChunk, Request
from .base import Provider


class GoogleProvider(Provider):
    """Google Gemini LLM provider."""

    def __init__(
        self, api_key: str | None = None, credentials: object | None = None
    ) -> None:
        if credentials:
            genai.configure(credentials=credentials)
        else:
            genai.configure(api_key=api_key or os.getenv("GOOGLE_API_KEY"))
        self.genai = genai

    def complete(self, request: Request) -> Completion:
        """Generate a blocking completion using Google Gemini."""
        try:
            model = self.genai.GenerativeModel(request.model)

            contents = [
                {
                    "role": "user" if m.role == "user" else "model",
                    "parts": [m.content],
                }
                for m in request.messages
                if m.role != "system"
            ]

            system = next(
                (m.content for m in request.messages if m.role == "system"),
                None,
            )

            response = model.generate_content(
                contents,
                generation_config=self.genai.types.GenerationConfig(
                    temperature=request.temperature,
                    max_output_tokens=request.max_tokens,
                ),
                system_instruction=system,
            )

            return Completion(
                content=response.text,
                model=request.model,
                usage={
                    "prompt_tokens": response.usage_metadata.prompt_token_count,
                    "completion_tokens": response.usage_metadata.candidates_token_count,
                },
            )
        except (ConnectionError, TimeoutError) as e:
            raise RuntimeError(f"Google connection failed: {e}") from e

    def stream(self, request: Request) -> Iterator[CompletionChunk]:
        """Generate a streaming completion using Google Gemini."""
        try:
            model = self.genai.GenerativeModel(request.model)

            contents = [
                {
                    "role": "user" if m.role == "user" else "model",
                    "parts": [m.content],
                }
                for m in request.messages
                if m.role != "system"
            ]

            system = next(
                (m.content for m in request.messages if m.role == "system"),
                None,
            )

            response = model.generate_content(
                contents,
                generation_config=self.genai.types.GenerationConfig(
                    temperature=request.temperature,
                    max_output_tokens=request.max_tokens,
                ),
                system_instruction=system,
                stream=True,
            )

            for chunk in response:
                if chunk.text:
                    yield CompletionChunk(content=chunk.text)
        except (ConnectionError, TimeoutError) as e:
            raise RuntimeError(f"Google connection failed: {e}") from e

    def is_available(self) -> bool:
        """Check if Google API key is configured."""
        try:
            model = self.genai.GenerativeModel("gemini-1.5-flash")
            return True
        except Exception:
            return False
