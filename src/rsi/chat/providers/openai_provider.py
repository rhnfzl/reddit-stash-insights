"""OpenAI-compatible LLM provider -- works with OpenAI, vLLM, LM Studio."""
from __future__ import annotations

import os
from typing import Iterator

from rsi.chat.providers.base import ChatMessage, estimate_tokens
from rsi.chat.schemas import check_schema, validate_response


class OpenAIProvider:
    """LLM provider using the OpenAI chat completions API."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        context_window: int = 8192,
    ):
        if not 0 < max_tokens < context_window:
            raise ValueError("max_tokens must be positive and smaller than context_window")
        from openai import OpenAI

        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
            base_url=base_url,
        )
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._context_window = context_window

    def generate(self, messages: list[ChatMessage], *, response_schema: dict | None = None) -> str:
        """Return a complete response for the given conversation."""
        options = {}
        if response_schema is not None:
            check_schema(response_schema)
            options["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "rsi_response", "strict": True, "schema": response_schema,
            }}
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[m.to_dict() for m in messages],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            **options,
        )
        content = response.choices[0].message.content
        return validate_response(content, response_schema) if response_schema is not None else content

    def stream(self, messages: list[ChatMessage]) -> Iterator[str]:
        """Yield response tokens incrementally."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[m.to_dict() for m in messages],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            stream=True,
        )
        for chunk in response:
            content = chunk.choices[0].delta.content
            if content:
                yield content

    @property
    def context_window(self) -> int:
        """Maximum token context length supported by the loaded model."""
        return self._context_window

    @property
    def max_output_tokens(self) -> int:
        return self._max_tokens

    def count_tokens(self, messages: list[ChatMessage]) -> int:
        return estimate_tokens(messages)
