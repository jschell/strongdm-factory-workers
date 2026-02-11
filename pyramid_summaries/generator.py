from unified_llm import Client, Message


class PyramidGenerator:
    """Generate pyramid summaries of code at multiple detail levels."""

    def __init__(self, model: str = "claude-3-5-sonnet-20250929") -> None:
        self.client = Client.from_env()
        self.model = model

    def generate_summary(self, code: str, word_count: int) -> str:
        """Generate a summary of code with a specific word count."""
        messages = [
            Message("system", "You are a code summarization assistant."),
            Message("user", f"Summarize in exactly {word_count} words:\n{code}"),
        ]

        response = self.client.complete(self.model, messages, temperature=0.3)
        return response.content

    def generate_pyramid(
        self, code: str, word_counts: list[int] | None = None
    ) -> dict[int, str]:
        """Generate pyramid summaries at multiple word counts."""
        if word_counts is None:
            word_counts = [4, 8, 16, 32, 64]

        pyramid: dict[int, str] = {}
        for word_count in word_counts:
            pyramid[word_count] = self.generate_summary(code, word_count)
        return pyramid

    def generate_pyramid_streaming(
        self, code: str, word_counts: list[int] | None = None
    ) -> None:
        """Generate and print pyramid summaries with streaming output."""
        if word_counts is None:
            word_counts = [4, 8, 16, 32, 64]

        for word_count in word_counts:
            messages = [
                Message("system", "You are a code summarization assistant."),
                Message("user", f"Summarize in exactly {word_count} words:\n{code}"),
            ]

            print(f"\n{word_count} words: ", end="", flush=True)
            for chunk in self.client.stream(self.model, messages, temperature=0.3):
                print(chunk.content, end="", flush=True)
            print()
