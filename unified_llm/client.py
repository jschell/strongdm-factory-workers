import os
from typing import Iterator

from .middleware.logging import Middleware
from .providers.anthropic import AnthropicProvider
from .providers.base import Provider
from .providers.google import GoogleProvider
from .providers.groq import GroqProvider
from .providers.ollama import OllamaProvider
from .providers.openai import OpenAIProvider
from .providers.xai import XAIProvider
from .types import Completion, CompletionChunk, Message, Request


class Client:
    """Unified client for LLM providers."""

    MODEL_PROVIDERS = {
        "gpt-4": "openai",
        "gpt-4o-mini": "openai",
        "llama-3.1-70b": "ollama",
        "llama-3.2": "ollama",
        "llama-3.3": "ollama",
        "claude-opus-4.6": "anthropic",
        "claude-3.5-sonnet-20250929": "anthropic",
        "claude-3.5-haiku-20251001": "anthropic",
        "claude-sonnet-4.5": "anthropic",
        "claude-3.5-haiku-4.5": "anthropic",
        "claude-3-haiku-3.5": "anthropic",
        "gemini-1.5-flash": "google",
        "gemini-1.5-pro": "google",
        "groq-llama-3.1-70b-70b8": "groq",
        "xai-gpt-4.1-nor": "xai",
    }

    def __init__(
        self,
        providers: dict[str, Provider],
        middleware: list[Middleware] | None = None,
    ) -> None:
        self.providers = providers
        self.middleware: list[Middleware] = middleware or []

    @classmethod
    def from_env(cls, middleware: list[Middleware] | None = None) -> "Client":
        """Create a client from environment variables."""
        providers = {}

        if os.getenv("OPENAI_API_KEY"):
            providers["openai"] = OpenAIProvider()

        if os.getenv("ANTHROPIC_API_KEY"):
            providers["anthropic"] = AnthropicProvider()

        if os.getenv("GOOGLE_API_KEY"):
            providers["google"] = GoogleProvider()

        if os.getenv("GROQ_API_KEY"):
            providers["groq"] = GroqProvider()

        if os.getenv("XAI_API_KEY"):
            providers["xai"] = XAIProvider()

        if os.getenv("OLLAMA_API_KEY"):
            providers["ollama"] = OllamaProvider()

        return cls(providers, middleware)

    def complete(self, model: str, messages: list[Message], **kwargs) -> Completion:
        """Generate a blocking completion."""
        request = Request(model=model, messages=messages, **kwargs)

        for mw in self.middleware:
            if hasattr(mw, "before_request"):
                request = mw.before_request(request)

        provider = self._get_provider(model)
        response = provider.complete(request)

        for mw in self.middleware:
            if hasattr(mw, "after_response"):
                response = mw.after_response(response)

        return response

    def stream(
        self, model: str, messages: list[Message], **kwargs
    ) -> Iterator[CompletionChunk]:
        """Generate a streaming completion."""
        request = Request(model=model, messages=messages, **kwargs)

        for mw in self.middleware:
            if hasattr(mw, "before_request"):
                request = mw.before_request(request)

        provider = self._get_provider(model)
        yield from provider.stream(request)

    def _get_provider(self, model: str) -> Provider:
        provider_name = self.MODEL_PROVIDERS.get(model, self._infer_provider(model))
        if provider_name not in self.providers:
            raise ValueError(
                f"Provider '{provider_name}' not configured for model '{model}'"
            )
        return self.providers[provider_name]

    def _infer_provider(self, model: str) -> str:
        if model.startswith("gpt"):
            return "openai"
        if model.startswith("llama"):
            return "ollama"
        if model.startswith("claude"):
            return "anthropic"
        if model.startswith("gemini"):
            return "google"
        if model.startswith("groq"):
            return "groq"
        if model.startswith("xai"):
            return "xai"
        raise ValueError(f"Cannot infer provider for model '{model}'")
