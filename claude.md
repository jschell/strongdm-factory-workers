# Development Guidelines

This document contains critical information about working with this codebase. Follow these guidelines precisely.

## Core Development Rules

1. Package Management
   - ONLY use uv, NEVER pip
   - Installation: `uv add <package>`
   - Running tools: `uv run <tool>`
   - Upgrading: `uv lock --upgrade-package <package>`
   - FORBIDDEN: `uv pip install`, `@latest` syntax

2. Code Quality
   - Type hints required for all code
   - Public APIs must have docstrings
   - Functions must be focused and small
   - Follow existing patterns exactly
   - Line length: 120 chars maximum
   - FORBIDDEN: imports inside functions. THEY SHOULD BE AT THE TOP OF THE FILE.

3. Testing Requirements
   - Framework: `uv run --frozen pytest`
   - Async testing: use anyio, not asyncio
   - Do not use `Test` prefixed classes, use functions
   - Coverage: test edge cases and errors
   - New features require tests
   - Bug fixes require regression tests
   - IMPORTANT: The `tests/client/test_client.py` is the most well designed test file. Follow its patterns.
   - IMPORTANT: Be minimal, and focus on E2E tests: Use the `mcp.client.Client` whenever possible.

Test files mirror the source tree: `src/mcp/client/streamable_http.py` → `tests/client/test_streamable_http.py`
Add tests to the existing file for that module.

- For commits fixing bugs or adding features based on user reports add:

  ```bash
  git commit --trailer "Reported-by:<name>"
  ```

  Where `<name>` is the name of the user.

- For commits related to a Github issue, add

  ```bash
  git commit --trailer "Github-Issue:#<number>"
  ```

- NEVER ever mention a `co-authored-by` or similar aspects. In particular, never
  mention the tool used to create the commit message or PR.

## Pull Requests

- Create a detailed message of what changed. Focus on the high level description of
  the problem it tries to solve, and how it is solved. Don't go into the specifics of the
  code unless it adds clarity.

- NEVER ever mention a `co-authored-by` or similar aspects. In particular, never
  mention the tool used to create the commit message or PR.

## Breaking Changes

When making breaking changes, document them in `docs/migration.md`. Include:

- What changed
- Why it changed
- How to migrate existing code

Search for related sections in the migration guide and group related changes together
rather than adding new standalone sections.

## Python Tools

## Code Formatting

1. Ruff
   - Format: `uv run --frozen ruff format .`
   - Check: `uv run --frozen ruff check .`
   - Fix: `uv run --frozen ruff check . --fix`
   - Critical issues:
     - Line length (88 chars)
     - Import sorting (I001)
     - Unused imports
   - Line wrapping:
     - Strings: use parentheses
     - Function calls: multi-line with proper indent
     - Imports: try to use a single line

2. Type Checking
   - Tool: `uv run --frozen pyright`
   - Requirements:
     - Type narrowing for strings
     - Version warnings can be ignored if checks pass

3. Pre-commit
   - Config: `.pre-commit-config.yaml`
   - Runs: on git commit
   - Tools: Prettier (YAML/JSON), Ruff (Python)
   - Ruff updates:
     - Check PyPI versions
     - Update config rev
     - Commit config first

## Error Resolution

1. CI Failures
   - Fix order:
     1. Formatting
     2. Type errors
     3. Linting
   - Type errors:
     - Get full line context
     - Check Optional types
     - Add type narrowing
     - Verify function signatures

2. Common Issues
   - Line length:
     - Break strings with parentheses
     - Multi-line function calls
     - Split imports
   - Types:
     - Add None checks
     - Narrow string types
     - Match existing patterns

3. Best Practices
   - Check git status before commits
   - Run formatters before type checks
   - Keep changes minimal
   - Follow existing patterns
   - Document public APIs
   - Test thoroughly

## Exception Handling

- **Always use `logger.exception()` instead of `logger.error()` when catching exceptions**
  - Don't include the exception in the message: `logger.exception("Failed")` not `logger.exception(f"Failed: {e}")`
- **Catch specific exceptions** where possible:
  - File ops: `except (OSError, PermissionError):`
  - JSON: `except json.JSONDecodeError:`
  - Network: `except (ConnectionError, TimeoutError):`
- **FORBIDDEN** `except Exception:` - unless in top-level handlers

## Unified LLM Provider Implementation Guidelines

### Core Principles

1. **Honest About Capabilities**
   - `supports_streaming` must accurately reflect whether provider supports TRUE streaming
   - Subprocess providers (CLI-based) typically do NOT support true streaming
   - API providers (HTTP-based) typically DO support true streaming
   - NEVER fake streaming - users expect either real streaming or no streaming

2. **Be Predictable and Learnable**
   - `complete()`: Always returns full `Completion` object
   - `stream()`: For API providers, yields real chunks; for subprocess providers, yields ONE chunk after completion
   - Clear distinction between "one-chunk streaming" vs "true streaming"
   - Documentation must explain what to expect

3. **Minimal Surface Area**
   - Only 3 public methods: `complete()`, `stream()`, `is_available()`
   - Provider metadata clearly states capabilities
   - No hidden behaviors or surprises

4. **Provider Types**

   **HTTP-based APIs (OpenAI, Anthropic API, Z.ai, Groq, etc.):**
   - `supports_streaming=True`
   - `stream()` yields chunks as they arrive via HTTP
   - `complete()` returns full response
   - Use `stream()` for real-time feedback
   - Use `complete()` for one-time results

   **Subprocess-based CLIs (Claude Code, Gemini CLI, VS Code LM):**
   - `supports_streaming=False`  # HONEST: CLI cannot stream in real-time
   - `stream()` yields ONE chunk (complete response) for API compatibility
   - `complete()` is PRIMARY method (waits for subprocess to complete)
   - CLI must complete before any content is available
   - Use `complete()` for normal operations
   - True streaming not possible through CLI subprocess
   - Users should prefer `complete()` for subprocess providers

### Implementation Pattern

```python
# CORRECTED: Subprocess Provider Pattern
class SubprocessProvider(Provider):
    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="my_cli",
            pricing_model=PricingModel.SUBSCRIPTION,
            supports_streaming=False,  # HONEST: CLI cannot stream in real-time
        )
    
    def complete(self, request: Request) -> Completion:
        """Primary method - waits for CLI to complete"""
        # Execute CLI, wait for completion, return response
        result = subprocess.run([self.cli, "complete", ...])
        return Completion(content=result.stdout, ...)
    
    def stream(self, request: Request) -> Iterator[CompletionChunk]:
        """
        Yields ONE chunk after CLI completes.
        
        Implemented for API compatibility only.
        Users should use complete() for subprocess providers.
        """
        completion = self.complete(request)
        yield CompletionChunk(content=completion.content)
```

### Golden Rules

1. **NEVER fake streaming**: If CLI doesn't support true streaming, don't simulate it
2. **Be honest in metadata**: Set `supports_streaming=False` for CLI providers
3. **Document expectations**: Tell users `stream()` works differently for subprocess vs API
4. **Simplicity over cleverness**: One clear chunk beats 50 fake chunks

### Usage Recommendation

```python
client = Client.from_env()

# For subprocess providers (Claude Code, Gemini CLI)
# - Use complete() for normal operations
# - stream() exists for API compatibility but yields one chunk
response = client.complete("claude-code", messages)

# For API providers (OpenAI, Anthropic, Z.ai, etc.)
# - Use stream() for real-time feedback as chunks arrive
for chunk in client.stream("gpt-4", messages):
    print(chunk.content, end="", flush=True)
```
