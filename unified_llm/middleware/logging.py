import logging
from typing import Protocol

from ..types import Completion, Request


class Middleware(Protocol):
    """Protocol for middleware that wraps LLM requests."""

    def before_request(self, request: Request) -> Request:
        """Called before sending request to provider."""
        ...

    def after_response(self, response: Completion) -> Completion:
        """Called after receiving response from provider."""
        ...


class LoggingMiddleware:
    """Middleware that logs LLM requests and responses."""

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger

    def before_request(self, request: Request) -> Request:
        self.logger.info(f"→ {request.model} ({len(request.messages)} messages)")
        return request

    def after_response(self, response: Completion) -> Completion:
        tokens = response.usage.get("completion_tokens", 0) if response.usage else 0
        self.logger.info(f"← {tokens} tokens")
        return response
