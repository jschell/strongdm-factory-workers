from .openai_compatible import OpenAICompatibleProvider


class GroqProvider(OpenAICompatibleProvider):
    """Groq LLM provider (OpenAI-compatible API)."""

    base_url = "https://api.groq.com/openai/v1"
    env_var = "GROQ_API_KEY"
    provider_name = "Groq"
