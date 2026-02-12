import urllib.error
import urllib.request

from .openai_compatible import OpenAICompatibleProvider


class OllamaProvider(OpenAICompatibleProvider):
    """Ollama LLM provider (OpenAI-compatible API, local)."""

    base_url = "http://localhost:11434"
    env_var = "OLLAMA_API_KEY"
    provider_name = "Ollama"

    def __init__(self, base_url: str = "http://localhost:11434", api_key: str | None = None) -> None:
        self._base_url = base_url
        super().__init__(api_key=api_key or "ollama")

    @property  # type: ignore[override]
    def base_url(self) -> str:  # type: ignore[override]
        """Instance-level base URL, overriding the class-level default."""
        return self._base_url

    def is_available(self) -> bool:
        """Check if Ollama is running by probing the local API."""
        try:
            urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=2)  # noqa: S310
            return True
        except (urllib.error.URLError, OSError):
            return False
