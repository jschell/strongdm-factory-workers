from .openai_compatible import OpenAICompatibleProvider


class XAIProvider(OpenAICompatibleProvider):
    """xAI LLM provider (OpenAI-compatible API)."""

    base_url = "https://api.x.ai/v1"
    env_var = "XAI_API_KEY"
    provider_name = "xAI"
