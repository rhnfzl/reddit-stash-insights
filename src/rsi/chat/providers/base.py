"""Base protocol and types for LLM providers."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


class StructuredOutputError(ValueError):
    """The requested response schema could not be enforced or the output failed it."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """A single message in a chat conversation."""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        """Serialize to the ``{"role": ..., "content": ...}`` format expected by LLM APIs."""
        return {"role": self.role, "content": self.content}


def estimate_tokens(messages: list[ChatMessage]) -> int:
    """Count UTF-8 bytes, plus 128 tokens per message and 256 for reply framing.

    shortcut: remote tokenizers/templates are unknown; this overcounts typical
    byte-level text models, but custom templates can exceed the framing reserve.
    Use a server-specific counter before supporting such templates.
    """
    return 256 + sum(len(m.content.encode("utf-8")) + len(m.role.encode("utf-8")) + 128 for m in messages)


@runtime_checkable
class LLMProvider(Protocol):
    """Interface that every LLM backend must satisfy."""

    @property
    def context_window(self) -> int:
        """Maximum token context length supported by the loaded model."""
        ...

    @property
    def max_output_tokens(self) -> int:
        """Configured generation limit, reserved before packing input."""
        ...

    def count_tokens(self, messages: list[ChatMessage]) -> int:
        """Count input tokens including chat template and reply framing."""
        ...

    def generate(self, messages: list[ChatMessage], *, response_schema: dict | None = None) -> str:
        """Return a complete response for the given conversation."""
        ...

    def stream(self, messages: list[ChatMessage]) -> Iterator[str]:
        """Yield response tokens incrementally."""
        ...


def create_provider(provider: str, model: str, **kwargs: Any) -> LLMProvider:
    """Instantiate an :class:`LLMProvider` by name.

    Parameters
    ----------
    provider:
        Backend identifier, one of ``"llama-cpp"``, ``"ollama"``, ``"openai"``.
    model:
        Model path (llama-cpp GGUF), model tag (ollama), or model name (openai).
    **kwargs:
        Extra keyword arguments forwarded to the provider constructor.

    Raises
    ------
    ValueError
        If *provider* is not a recognised backend name.
    """
    name = provider.lower().strip()

    if name == "llama-cpp":
        from rsi.chat.providers.llama_cpp_provider import LlamaCppProvider
        return LlamaCppProvider(model=model, **kwargs)

    if name == "ollama":
        from rsi.chat.providers.ollama_provider import OllamaProvider
        return OllamaProvider(model=model, **kwargs)

    if name == "openai":
        from rsi.chat.providers.openai_provider import OpenAIProvider
        return OpenAIProvider(model=model, **kwargs)

    msg = f"Unknown LLM provider: {provider!r}. Supported: 'llama-cpp', 'ollama', 'openai'."
    raise ValueError(msg)
