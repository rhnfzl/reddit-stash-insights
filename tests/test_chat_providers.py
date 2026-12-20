"""Tests for chat provider protocol and ChatMessage types."""
from __future__ import annotations

import importlib
import copy
import json
import os
import sys
import types
import unittest
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestChatMessage(unittest.TestCase):
    """Tests for the ChatMessage dataclass."""

    def test_create_message(self):
        from rsi.chat.providers.base import ChatMessage

        msg = ChatMessage(role="user", content="Hello, world!")
        self.assertEqual(msg.role, "user")
        self.assertEqual(msg.content, "Hello, world!")

    def test_message_to_dict(self):
        from rsi.chat.providers.base import ChatMessage

        msg = ChatMessage(role="assistant", content="Hi there!")
        result = msg.to_dict()
        self.assertEqual(result, {"role": "assistant", "content": "Hi there!"})
        self.assertIsInstance(result, dict)


class TestLLMProviderProtocol(unittest.TestCase):
    """Tests for the LLMProvider protocol definition."""

    def test_protocol_defines_methods(self):
        from rsi.chat.providers.base import ChatMessage, LLMProvider

        # Create a concrete class that satisfies the protocol
        class FakeProvider:
            @property
            def context_window(self) -> int:
                return 4096

            @property
            def max_output_tokens(self) -> int:
                return 512

            def count_tokens(self, messages: list[ChatMessage]) -> int:
                return sum(len(message.content.encode()) for message in messages)

            def generate(self, messages: list[ChatMessage], *, response_schema: dict | None = None) -> str:
                return "response"

            def stream(self, messages: list[ChatMessage]) -> Iterator[str]:
                yield "chunk"

        provider = FakeProvider()
        self.assertIsInstance(provider, LLMProvider)

    def test_non_conforming_class_fails_isinstance(self):
        from rsi.chat.providers.base import LLMProvider

        class NotAProvider:
            pass

        obj = NotAProvider()
        self.assertNotIsInstance(obj, LLMProvider)


class TestNativeDraftGrammar(unittest.TestCase):
    def test_claim_grammar_copies_evidence_before_forming_claim_text(self):
        from rsi.chat.schemas import CLARITY_SCHEMA, DRAFT_SCHEMA, VERIFICATION_SCHEMA

        try:
            from llama_cpp import LlamaGrammar
        except ImportError:
            if os.environ.get("RSI_REQUIRE_LLAMA_GRAMMAR"):
                raise
            self.skipTest("Optional llama-cpp-python is not installed")

        grammars = {name: LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)._grammar
                    for name, schema in (("clarity", CLARITY_SCHEMA), ("draft", DRAFT_SCHEMA),
                                         ("verification", VERIFICATION_SCHEMA))}
        self.assertIn(
            'claims-item ::= "{" space claims-item-evidence-kv "," space claims-item-text-kv "}" space',
            grammars["draft"],
        )
        for name, grammar in grammars.items():
            with self.subTest(schema=name):
                self.assertIn("root ::=", grammar)


class TestStructuredOutput(unittest.TestCase):
    def setUp(self):
        from rsi.chat.providers.llama_cpp_provider import LlamaCppProvider
        from rsi.chat.providers.ollama_provider import OllamaProvider
        from rsi.chat.providers.openai_provider import OpenAIProvider
        from rsi.chat.schemas import DRAFT_SCHEMA

        self.schema = DRAFT_SCHEMA
        self.valid = json.dumps({"status": "answered", "claims": [{"text": "A claim", "evidence": [
            {"source": 1, "quote": "A quote"}]}], "question": None})
        self.grammar = MagicMock()
        native_module = types.ModuleType("llama_cpp")
        native_module.LlamaGrammar = self.grammar  # type: ignore[attr-defined]
        native_patch = patch.dict(sys.modules, {"llama_cpp": native_module})
        native_patch.start()
        self.addCleanup(native_patch.stop)
        self.providers = []
        for cls in (LlamaCppProvider, OllamaProvider, OpenAIProvider):
            provider = cls.__new__(cls)
            provider._max_tokens = 512
            provider._temperature = 0.3
            provider._model = "model"
            if cls is LlamaCppProvider:
                provider._llm = MagicMock()
                call = provider._llm.create_chat_completion
                call.return_value = {"choices": [{"message": {"content": self.valid}}]}
            elif cls is OllamaProvider:
                provider._base_url = "http://localhost:11434"
                provider._context_window = 4096
                provider._requests = MagicMock()
                call = provider._requests.post
                call.return_value.json.return_value = {"message": {"content": self.valid}}
            else:
                provider._client = MagicMock()
                call = provider._client.chat.completions.create
                call.return_value.choices[0].message.content = self.valid
            self.providers.append((provider, call))

    def _reply(self, provider, call, content):
        if hasattr(provider, "_llm"):
            call.return_value = {"choices": [{"message": {"content": content}}]}
        elif hasattr(provider, "_requests"):
            call.return_value.json.return_value = {"message": {"content": content}}
        else:
            call.return_value.choices[0].message.content = content

    def test_exact_schema_forwarding_and_raw_generation_unchanged(self):
        for provider, call in self.providers:
            with self.subTest(provider=type(provider).__name__):
                self.assertEqual(provider.generate([], response_schema=self.schema), self.valid)
                kwargs = call.call_args.kwargs
                if hasattr(provider, "_llm"):
                    self.grammar.from_json_schema.assert_called_once_with(json.dumps(self.schema), verbose=False)
                    self.assertIs(kwargs["grammar"], self.grammar.from_json_schema.return_value)
                    self.assertNotIn("response_format", kwargs)
                elif hasattr(provider, "_requests"):
                    self.assertEqual(kwargs["json"]["format"], self.schema)
                else:
                    self.assertEqual(kwargs["response_format"], {"type": "json_schema", "json_schema": {
                        "name": "rsi_response", "strict": True, "schema": self.schema}})
                self._reply(provider, call, "Plain text still works")
                self.assertEqual(provider.generate([]), "Plain text still works")
                kwargs = call.call_args.kwargs
                self.assertNotIn("grammar", kwargs)
                self.assertNotIn("response_format", kwargs)
                self.assertNotIn("format", kwargs.get("json", {}))

    def test_invalid_outputs_fail_even_when_server_ignores_schema(self):
        from rsi.chat.providers.base import StructuredOutputError

        missing = json.loads(self.valid)
        missing.pop("question")
        extra = json.loads(self.valid)
        extra["claims"][0]["evidence"][0]["extra"] = True
        wrong = json.loads(self.valid)
        wrong["claims"][0]["evidence"][0]["source"] = True
        bad_enum = json.loads(self.valid)
        bad_enum["status"] = "unknown"
        for provider, call in self.providers:
            for raw in ("plain text", None, "[]", json.dumps(missing), json.dumps(extra), json.dumps(wrong),
                        json.dumps(bad_enum), self.valid.replace('"question": null', '"question": NaN'),
                        self.valid.replace('"question": null', '"question": null, "question": null')):
                with self.subTest(provider=type(provider).__name__, raw=raw):
                    self._reply(provider, call, raw)
                    with self.assertRaises(StructuredOutputError):
                        provider.generate([], response_schema=self.schema)

    def test_unsupported_schemas_fail_before_generation(self):
        from rsi.chat.providers.base import StructuredOutputError

        schemas = [{**self.schema, "oneOf": [{"type": "object"}]}, {**self.schema, "additionalProperties": True},
                   {**self.schema, "required": []}, {"type": "object", "properties": {}, "additionalProperties": False,
                    "items": {"type": "string"}}]
        bounded = copy.deepcopy(self.schema)
        bounded["properties"]["claims"]["items"]["properties"]["evidence"]["items"]["properties"]["source"]["minimum"] = 1
        schemas.append(bounded)
        for provider, call in self.providers:
            for schema in schemas:
                with self.subTest(provider=type(provider).__name__, schema=schema):
                    with self.assertRaises(StructuredOutputError):
                        provider.generate([], response_schema=schema)
                    call.assert_not_called()
        self.grammar.from_json_schema.assert_not_called()

    def test_native_grammar_compile_failure_never_falls_back(self):
        from rsi.chat.providers.base import StructuredOutputError

        self.grammar.from_json_schema.side_effect = RuntimeError("bad grammar")
        provider, call = self.providers[0]
        with self.assertRaises(StructuredOutputError):
            provider.generate([], response_schema=self.schema)
        call.assert_not_called()

    def test_transport_and_budget_errors_propagate(self):
        from rsi.chat.providers.base import StructuredOutputError

        for provider, call in self.providers:
            for error in (ConnectionError("offline"), ValueError("budget")):
                with self.subTest(provider=type(provider).__name__, error=error):
                    call.side_effect = error
                    with self.assertRaises(type(error)) as caught:
                        provider.generate([], response_schema=self.schema)
                    self.assertIs(caught.exception, error)
                    self.assertNotIsInstance(caught.exception, StructuredOutputError)


class TestCreateProvider(unittest.TestCase):
    """Tests for the create_provider factory function."""

    def test_unknown_provider_raises(self):
        from rsi.chat.providers.base import create_provider

        with self.assertRaises(ValueError) as ctx:
            create_provider(provider="nonexistent", model="some-model")
        self.assertIn("nonexistent", str(ctx.exception))


class TestLlamaCppProvider(unittest.TestCase):
    """Tests for the LlamaCppProvider."""

    def _make_provider(self, mock_llama_cls: MagicMock, **kwargs):
        """Instantiate LlamaCppProvider with the real llama_cpp module replaced by a fake."""
        fake_mod = types.ModuleType("llama_cpp")
        fake_mod.Llama = mock_llama_cls  # type: ignore[attr-defined]
        fake_format = types.ModuleType("llama_cpp.llama_chat_format")
        fake_format.format_llama2 = lambda **kw: types.SimpleNamespace(prompt="<s>user:Hi</s>", added_special=True)  # type: ignore[attr-defined]
        fake_format.chat_formatter_to_chat_completion_handler = MagicMock()  # type: ignore[attr-defined]
        fake_format.Jinja2ChatFormatter = MagicMock(  # type: ignore[attr-defined]
            return_value=lambda **kw: types.SimpleNamespace(prompt="<eos>user:Hi<eos>", added_special=True))
        mock_llama_cls.return_value.metadata = kwargs.pop("metadata", {})
        mock_llama_cls.return_value.n_ctx.return_value = kwargs.get("n_ctx", 4096)
        with patch.dict(sys.modules, {"llama_cpp": fake_mod, "llama_cpp.llama_chat_format": fake_format}):
            mod = importlib.import_module("rsi.chat.providers.llama_cpp_provider")
            importlib.reload(mod)
            return mod.LlamaCppProvider(model="/tmp/fake.gguf", **kwargs)

    def test_generate(self):
        mock_llama_cls = MagicMock()
        mock_llm = MagicMock()
        mock_llama_cls.return_value = mock_llm
        mock_llm.create_chat_completion.return_value = {
            "choices": [{"message": {"content": "Hello from llama-cpp!"}}],
        }

        from rsi.chat.providers.base import ChatMessage

        provider = self._make_provider(mock_llama_cls)
        result = provider.generate([ChatMessage(role="user", content="Hi")])

        self.assertEqual(result, "Hello from llama-cpp!")
        mock_llm.create_chat_completion.assert_called_once()

    def test_stream(self):
        mock_llama_cls = MagicMock()
        mock_llm = MagicMock()
        mock_llama_cls.return_value = mock_llm
        mock_llm.create_chat_completion.return_value = iter([
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " world"}}]},
            {"choices": [{"delta": {}}]},
        ])

        from rsi.chat.providers.base import ChatMessage

        provider = self._make_provider(mock_llama_cls)
        tokens = list(provider.stream([ChatMessage(role="user", content="Hi")]))

        self.assertEqual(tokens, ["Hello", " world"])

    def test_context_window(self):
        mock_llama_cls = MagicMock()
        provider = self._make_provider(mock_llama_cls, n_ctx=8192)
        self.assertEqual(provider.context_window, 8192)

    def test_counts_rendered_prompt_with_loaded_tokenizer(self):
        from rsi.chat.providers.base import ChatMessage

        llama = MagicMock()
        llama.return_value.tokenize.return_value = [1, 2, 3, 4, 5]
        provider = self._make_provider(llama, max_tokens=123)
        self.assertEqual(provider.count_tokens([ChatMessage("user", "Hi")]), 5)
        llama.return_value.tokenize.assert_called_once_with(b"<s>user:Hi</s>", add_bos=False, special=True)
        self.assertEqual(provider.max_output_tokens, 123)

    def test_invalid_output_reserve_rejected_before_loading(self):
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            self._make_provider(MagicMock(), n_ctx=512, max_tokens=512)

    def test_gguf_template_handles_missing_bos_and_uses_special_tokens(self):
        from rsi.chat.providers.base import ChatMessage

        llama = MagicMock()
        llama.return_value.token_eos.return_value = 2
        llama.return_value.token_bos.return_value = -1
        llama.return_value.detokenize.return_value = b"<eos>"
        llama.return_value.tokenize.return_value = [2, 4, 5, 2]
        provider = self._make_provider(llama, metadata={"tokenizer.chat_template": "synthetic template"})
        self.assertEqual(provider.count_tokens([ChatMessage("user", "Hi")]), 4)
        llama.return_value.tokenize.assert_called_once_with(b"<eos>user:Hi<eos>", add_bos=False, special=True)
        self.assertNotIn([-1], [call.args[0] for call in llama.return_value.detokenize.call_args_list])

    def test_gguf_template_rejects_missing_eos_before_empty_stop(self):
        llama = MagicMock()
        llama.return_value.token_eos.return_value = -1
        llama.return_value.token_bos.return_value = -1
        with self.assertRaisesRegex(ValueError, "EOS"):
            self._make_provider(llama, metadata={"tokenizer.chat_template": "synthetic template"})

    def test_satisfies_protocol(self):
        mock_llama_cls = MagicMock()
        provider = self._make_provider(mock_llama_cls)

        from rsi.chat.providers.base import LLMProvider

        self.assertIsInstance(provider, LLMProvider)


class TestOllamaProvider(unittest.TestCase):
    """Tests for the OllamaProvider."""

    def _make_provider(self, mock_requests: MagicMock, **kwargs):
        """Instantiate OllamaProvider with the ``requests`` module mocked."""
        fake_mod = types.ModuleType("requests")
        fake_mod.post = mock_requests.post  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"requests": fake_mod}):
            mod = importlib.import_module("rsi.chat.providers.ollama_provider")
            importlib.reload(mod)
            provider = mod.OllamaProvider(model="llama3", **kwargs)
        # The provider captured the fake module as self._requests — methods work outside the ctx.
        return provider

    def test_generate(self):
        mock_requests = MagicMock()
        mock_response = MagicMock()
        mock_response.json.return_value = {"message": {"content": "Hello from Ollama!"}}
        mock_requests.post.return_value = mock_response

        from rsi.chat.providers.base import ChatMessage

        provider = self._make_provider(mock_requests)
        result = provider.generate([ChatMessage(role="user", content="Hi")])

        self.assertEqual(result, "Hello from Ollama!")
        mock_requests.post.assert_called_once()

    def test_stream(self):
        mock_requests = MagicMock()
        mock_response = MagicMock()
        # iter_lines returns bytes that json.loads can parse
        mock_response.iter_lines.return_value = [
            b'{"message":{"content":"Hello"},"done":false}',
            b'{"message":{"content":" world"},"done":false}',
            b'{"done":true}',
        ]
        mock_requests.post.return_value = mock_response

        from rsi.chat.providers.base import ChatMessage

        provider = self._make_provider(mock_requests)
        tokens = list(provider.stream([ChatMessage(role="user", content="Hi")]))

        self.assertEqual(tokens, ["Hello", " world"])

    def test_satisfies_protocol(self):
        mock_requests = MagicMock()
        provider = self._make_provider(mock_requests)

        from rsi.chat.providers.base import LLMProvider

        self.assertIsInstance(provider, LLMProvider)

    def test_payload_enforces_context_and_output_reserve(self):
        from rsi.chat.providers.base import ChatMessage

        requests = MagicMock()
        provider = self._make_provider(requests, context_window=2048, max_tokens=321)
        provider.generate([ChatMessage("user", "Hi")])
        options = requests.post.call_args.kwargs["json"]["options"]
        self.assertEqual(options["num_ctx"], 2048)
        self.assertEqual(options["num_predict"], 321)
        self.assertEqual(provider.max_output_tokens, 321)

    def test_counter_reserves_unicode_bytes_and_template_framing(self):
        from rsi.chat.providers.base import ChatMessage

        provider = self._make_provider(MagicMock())
        self.assertGreater(provider.count_tokens([ChatMessage("user", "🦄")]), 4)
        self.assertGreater(provider.count_tokens([ChatMessage("user", "🦄")]),
                           provider.count_tokens([ChatMessage("user", "x")]))

    def test_invalid_output_reserve_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            self._make_provider(MagicMock(), max_tokens=0)


class TestOpenAIProvider(unittest.TestCase):
    """Tests for the OpenAIProvider."""

    def _make_provider(self, mock_openai_cls: MagicMock, **kwargs):
        """Instantiate OpenAIProvider with the ``openai`` module mocked."""
        fake_mod = types.ModuleType("openai")
        fake_mod.OpenAI = mock_openai_cls  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"openai": fake_mod}):
            mod = importlib.import_module("rsi.chat.providers.openai_provider")
            importlib.reload(mod)
            return mod.OpenAIProvider(model="gpt-4o-mini", api_key="test-key", **kwargs)

    def test_generate(self):
        mock_openai_cls = MagicMock()
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "Hello from OpenAI!"
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        from rsi.chat.providers.base import ChatMessage

        provider = self._make_provider(mock_openai_cls)
        result = provider.generate([ChatMessage(role="user", content="Hi")])

        self.assertEqual(result, "Hello from OpenAI!")
        mock_client.chat.completions.create.assert_called_once()

    def test_stream(self):
        mock_openai_cls = MagicMock()
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        # Build streaming chunks
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta.content = "Hello"

        chunk2 = MagicMock()
        chunk2.choices = [MagicMock()]
        chunk2.choices[0].delta.content = " world"

        chunk3 = MagicMock()
        chunk3.choices = [MagicMock()]
        chunk3.choices[0].delta.content = None

        mock_client.chat.completions.create.return_value = iter([chunk1, chunk2, chunk3])

        from rsi.chat.providers.base import ChatMessage

        provider = self._make_provider(mock_openai_cls)
        tokens = list(provider.stream([ChatMessage(role="user", content="Hi")]))

        self.assertEqual(tokens, ["Hello", " world"])

    def test_satisfies_protocol(self):
        mock_openai_cls = MagicMock()
        provider = self._make_provider(mock_openai_cls)

        from rsi.chat.providers.base import LLMProvider

        self.assertIsInstance(provider, LLMProvider)

    def test_remote_counter_includes_framing_and_output_reserve(self):
        from rsi.chat.providers.base import ChatMessage

        provider = self._make_provider(MagicMock(), max_tokens=123)
        self.assertGreater(provider.count_tokens([ChatMessage("user", "🦄")]), 4)
        self.assertEqual(provider.max_output_tokens, 123)

    def test_invalid_output_reserve_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            self._make_provider(MagicMock(), context_window=512, max_tokens=513)


class TestCheckProvider(unittest.TestCase):
    """Tests for provider availability checking."""

    def test_check_ollama_unavailable(self):
        """Ollama check returns error when server is not reachable."""
        mock_requests = MagicMock()
        mock_requests.get.side_effect = ConnectionError("Connection refused")
        with patch.dict(sys.modules, {"requests": mock_requests}):
            from rsi.chat.providers.availability import _check_ollama

            result = _check_ollama()
        assert result is not None
        self.assertIn("not reachable", result)

    def test_check_ollama_available(self):
        """Ollama check returns None when server responds."""
        mock_requests = MagicMock()
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_requests.get.return_value = mock_resp
        with patch.dict(sys.modules, {"requests": mock_requests}):
            from rsi.chat.providers.availability import _check_ollama

            result = _check_ollama()
        self.assertIsNone(result)

    def test_check_llama_cpp_no_model(self):
        """llama-cpp check returns error for nonexistent model path."""
        fake_llama = types.ModuleType("llama_cpp")
        with patch.dict(sys.modules, {"llama_cpp": fake_llama}):
            from rsi.chat.providers import availability

            with patch.object(availability, "_MODELS_DIR", Path("/tmp/nonexistent_rsi_models_dir")):
                result = availability.check_provider("llama-cpp", "/tmp/nonexistent.gguf")
        assert result is not None
        self.assertIn("No GGUF model found", result)

    def test_check_openai_no_key(self):
        """OpenAI check returns error when API key is not set."""
        fake_openai = types.ModuleType("openai")
        with patch.dict(sys.modules, {"openai": fake_openai}), patch.dict(os.environ, {}, clear=True):
            from rsi.chat.providers.availability import _check_openai

            result = _check_openai()
        assert result is not None
        self.assertIn("OPENAI_API_KEY", result)


class TestFindAvailableProvider(unittest.TestCase):
    """Tests for the fallback logic in find_available_provider."""

    def test_provider_destination_reports_endpoint_without_credentials(self):
        from rsi.chat.providers.availability import provider_destination

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(provider_destination("openai"), "openai at https://api.openai.com/v1")
            self.assertEqual(provider_destination(" OpEnAI "), "openai at https://api.openai.com/v1")
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://user:password@localhost:1234/v1?key=secret#secret"}):
            self.assertEqual(provider_destination("openai"), "openai at http://localhost:1234/v1")
        self.assertEqual(provider_destination("ollama"), "ollama at http://localhost:11434")
        self.assertEqual(provider_destination("llama-cpp"), "llama-cpp (in process)")

    def test_local_failure_does_not_probe_cloud_without_consent(self):
        from rsi.chat.providers import availability

        with patch.object(availability, "check_provider", side_effect=lambda p, m: None if p == "openai" else "offline") as check:
            provider, _, note = availability.find_available_provider("ollama", "test")
        self.assertIsNone(provider)
        self.assertNotIn("openai", [call.args[0] for call in check.call_args_list])
        assert note is not None
        self.assertIn("cloud fallback disabled", note.lower())

    def test_cloud_fallback_requires_opt_in(self):
        from rsi.chat.providers import availability

        with patch.object(availability, "check_provider", side_effect=lambda p, m: None if p == "openai" else "offline"):
            provider, model, note = availability.find_available_provider("ollama", "test", allow_cloud_fallback=True)
        self.assertEqual((provider, model), ("openai", "test"))
        assert note is not None
        self.assertIn("openai", note)

    def test_explicit_cloud_selection_is_supported_without_fallback_consent(self):
        from rsi.chat.providers import availability

        with patch.object(availability, "check_provider", return_value=None):
            self.assertEqual(availability.find_available_provider("openai", "test"), ("openai", "test", None))


    def test_fallback_to_alternative(self):
        """When selected provider is unavailable, falls back to an alternative."""
        from rsi.chat.providers import availability

        with (
            patch.object(availability, "check_provider", side_effect=lambda p, m: "unavailable" if p == "ollama" else None),
            patch.object(availability, "_resolve_model", side_effect=lambda p, m: m),
        ):
            provider, model, note = availability.find_available_provider("ollama", "qwen2.5:7b")

        self.assertIsNotNone(provider)
        self.assertNotEqual(provider, "ollama")
        assert note is not None
        self.assertIn("ollama", note.lower())

    def test_all_unavailable(self):
        """When no provider is available, returns None with error."""
        from rsi.chat.providers import availability

        with patch.object(availability, "check_provider", return_value="unavailable"):
            provider, model, note = availability.find_available_provider("ollama", "qwen2.5:7b")

        self.assertIsNone(provider)
        self.assertIsNone(model)
        assert note is not None
        self.assertIn("No LLM provider available", note)

    def test_gguf_auto_detect(self):
        """_resolve_gguf_path finds GGUF files in the models directory."""
        from rsi.chat.providers import availability

        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a fake GGUF file
            gguf_file = Path(tmpdir) / "test-model.gguf"
            gguf_file.touch()
            with patch.object(availability, "_MODELS_DIR", Path(tmpdir)):
                result = availability._resolve_gguf_path("not-a-real-path")
        assert result is not None
        self.assertTrue(result.endswith(".gguf"))


if __name__ == "__main__":
    unittest.main()
