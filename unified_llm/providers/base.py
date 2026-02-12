from abc import ABC, abstractmethod
from typing import Iterator

from ..types import Completion, CompletionChunk, Request


class Provider(ABC):
    """Abstract base class for LLM providers."""

    supports_streaming: bool = True
    """Whether this provider supports true HTTP streaming. Subprocess-based providers set this to False."""

    @abstractmethod
    def complete(self, request: Request) -> Completion:
        """Generate a blocking completion."""
        pass

    @abstractmethod
    def stream(self, request: Request) -> Iterator[CompletionChunk]:
        """Generate a streaming completion."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider is configured and available."""
        pass
