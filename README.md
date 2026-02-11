# StrongDM Factory Workers

A collection of modular, reusable factory workers for software development tasks.

## Components

### 1. Unified LLM

Provider-agnostic interface for LLM interactions supporting OpenAI, Anthropic, and Google.

**Installation:**
```bash
uv pip install -e .
```

**Setup:**
```bash
# Set API keys for desired providers
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AIza..."
```

**Usage:**
```python
from unified_llm import Client, Message

client = Client.from_env()

# Blocking completion
response = client.complete("claude-3-5-sonnet-20241022", [
    Message("user", "Explain quantum computing")
])
print(response.content)

# Streaming
for chunk in client.stream("gpt-4o", [Message("user", "Write a story")]):
    print(chunk.content, end='', flush=True)

# Switch providers by changing model
client.complete("gemini-1.5-flash", messages)  # Google
client.complete("gpt-4o-mini", messages)       # OpenAI
```

**With middleware:**
```python
import logging
from unified_llm.middleware.logging import LoggingMiddleware

client = Client.from_env(middleware=[
    LoggingMiddleware(logging.getLogger())
])
```

### 2. Pyramid Summaries

Generate multi-level code summaries (4, 8, 16, 32, 64 words) using any LLM provider.

**CLI Usage:**
```bash
# Basic usage (uses default Claude model)
pyramid mycode.py

# Use different model
pyramid mycode.py --model gpt-4o-mini

# Custom word counts
pyramid mycode.py --words 4 8 16 32

# Stream output
pyramid mycode.py --stream

# Save to JSON
pyramid mycode.py --output pyramid.json
```

**Python API:**
```python
from pyramid_summaries import PyramidGenerator

with open("mycode.py", "r") as f:
    code = f.read()

generator = PyramidGenerator(model="claude-3-5-sonnet-20241022")

# Generate pyramid
pyramid = generator.generate_pyramid(code)
print(pyramid[4])   # 4-word summary
print(pyramid[32])  # 32-word summary

# Streaming output
generator.generate_pyramid_streaming(code)
```

## Architecture

```
Application Code (pyramid CLI, etc.)
    ↓
Unified Client (3 methods: complete, stream, from_env)
    ↓
Middleware Stack (logging, retries, caching)
    ↓
Provider Interface (abstract)
    ↓
Concrete Providers (OpenAI, Anthropic, Google)
```

## Switching Providers

Change providers by changing a single string:

```python
# Anthropic
generator = PyramidGenerator("claude-3-5-sonnet-20241022")

# OpenAI
generator = PyramidGenerator("gpt-4o-mini")

# Google
generator = PyramidGenerator("gemini-1.5-flash")
```

No application code changes needed!

## Supported Models

- **OpenAI**: gpt-4, gpt-4o-mini
- **Anthropic (Claude 4.x - Latest)**: 
  - claude-opus-4-6 (most intelligent)
  - claude-3-5-sonnet-20250929 (balanced)
  - claude-3-5-haiku-20251001 (fastest)
- **Anthropic (Claude 3.x - Legacy)**: 
  - claude-3-5-sonnet-20241022
  - claude-3-5-haiku-20241022
- **Google**: gemini-1.5-flash, gemini-1.5-pro

## License

See LICENSE file.
