"""Tests for CLI chat command and chat-related config."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from rsi.chat.engine import ChatResponse

try:
    import lancedb  # noqa: F401
    HAS_SEARCH_DEPS = True
except ImportError:
    HAS_SEARCH_DEPS = False


class TestChatConfigDefaults(unittest.TestCase):
    """Test chat-specific settings in config.py."""

    def test_default_chat_settings(self):
        from rsi.config import Settings

        s = Settings()
        self.assertEqual(s.chat_context_docs, 5)
        self.assertEqual(s.chat_search_mode, "hybrid")
        self.assertEqual(s.chat_max_history, 10)

    def test_chat_settings_from_toml(self):
        from rsi.config import Settings

        toml_content = (
            b'[chat]\ncontext_docs = 8\nsearch_mode = "semantic"\nmax_history = 20\n'
        )
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".toml", delete=False) as f:
            f.write(toml_content)
            config_path = Path(f.name)

        try:
            s = Settings.load(config_path=config_path)
            self.assertEqual(s.chat_context_docs, 8)
            self.assertEqual(s.chat_search_mode, "semantic")
            self.assertEqual(s.chat_max_history, 20)
        finally:
            config_path.unlink()

    def test_chat_env_var_overrides(self):
        from rsi.config import Settings

        toml_content = b'[chat]\ncontext_docs = 8\nsearch_mode = "semantic"\n'
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".toml", delete=False) as f:
            f.write(toml_content)
            config_path = Path(f.name)

        try:
            os.environ["RSI_CHAT_CONTEXT_DOCS"] = "12"
            os.environ["RSI_CHAT_SEARCH_MODE"] = "keyword"
            s = Settings.load(config_path=config_path)
            self.assertEqual(s.chat_context_docs, 12)
            self.assertEqual(s.chat_search_mode, "keyword")
        finally:
            config_path.unlink()
            del os.environ["RSI_CHAT_CONTEXT_DOCS"]
            del os.environ["RSI_CHAT_SEARCH_MODE"]


class TestChatCommandSingleTurn(unittest.TestCase):
    """Test `rsi chat "question"` single-turn mode."""

    @patch("rsi.cli._build_chat_engine")
    def test_partial_answer_shows_limits_and_exact_supporting_quote(self, build):
        from rsi.cli import app

        engine = MagicMock()
        engine.chat.return_value = ChatResponse("Supported part [1]", [{
            "text": "first paragraph", "supporting_quotes": ["A later fact.", "safe\x1b[31m"],
            "file_path": "saved.md",
        }], "partial", ["No evidence for the second part."])
        build.return_value = engine
        result = CliRunner().invoke(app, ["chat", "two questions", "--no-stream"])
        self.assertEqual(result.exit_code, 0, result.output)
        for text in ("Answer status: partial", "No evidence for the second part.", "Evidence: A later fact."):
            self.assertIn(text, result.output)
        self.assertNotIn("\x1b", result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_terminal_output_shows_exact_quotes_without_markdown_escapes(self, build):
        from rsi.chat.support import render_claims
        from rsi.cli import app

        quote = "max_workers: 4 *always* [docs]"
        answer = render_claims([{"text": "Set max_workers to 4 [docs].", "evidence": [{"source": 1, "quote": quote}]}])
        engine = MagicMock()
        engine.chat.return_value = ChatResponse(answer, [{"text": quote, "supporting_quotes": [quote],
                                                          "file_path": "saved.md"}])
        engine.last_response = engine.chat.return_value
        engine.chat_stream.side_effect = lambda *args, **kwargs: (iter([answer]), engine.chat.return_value.sources)
        build.return_value = engine
        for args in (["chat", "q", "--no-stream"], ["chat", "q"]):
            with self.subTest(args=args):
                result = CliRunner().invoke(app, args)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn("Set max_workers to 4 [docs]. [1]", result.output)
                self.assertIn(f"Evidence: {quote}", result.output)
                self.assertNotIn("\\", result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_single_turn_prints_answer_and_sources(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_engine.chat.return_value = ChatResponse(
            answer="The answer is 42.",
            sources=[
                {"subreddit": "Python", "text": "some context", "file_path": "/test.md",
                 "evidence_id": "comment:answer", "chunk_id": "post:thread:4",
                 "source_start": 600, "source_end": 612, "permalink": "https://reddit.com/evidence"},
            ],
        )
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "What is the answer?", "--no-stream"])
        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertIn("The answer is 42.", result.output)
        self.assertIn("r/Python", result.output)
        self.assertIn("comment:answer", result.output)
        self.assertIn("post:thread:4", result.output)
        self.assertIn("600:612", result.output)
        self.assertIn("https://reddit.com/evidence", result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_single_turn_streaming(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_engine.chat_stream.return_value = (
            iter(["The ", "answer ", "is ", "42."]),
            [{"subreddit": "Python", "text": "ctx", "file_path": "/t.md"}],
        )
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "What is the answer?"])
        self.assertEqual(result.exit_code, 0, msg=result.output)
        # Streaming output should contain the full answer
        self.assertIn("The answer is 42.", result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_single_turn_no_results(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_engine.chat.return_value = ChatResponse(
            answer="I don't have relevant information.",
            sources=[],
        )
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "obscure question", "--no-stream"])
        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertIn("I don't have relevant information.", result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_cli_options_forwarded(self, mock_build):
        """CLI --mode, --limit options are respected."""
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_engine.chat.return_value = ChatResponse(answer="ok", sources=[])
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, [
            "chat", "test", "--no-stream", "--mode", "semantic", "--limit", "3",
        ])
        self.assertEqual(result.exit_code, 0, msg=result.output)
        mock_engine.chat.assert_called_once_with("test", limit=3)

    @patch("rsi.cli._build_chat_engine")
    def test_provider_and_model_options(self, mock_build):
        """CLI --provider and --model are passed to engine builder."""
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_engine.chat.return_value = ChatResponse(answer="ok", sources=[])
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, [
            "chat", "test", "--no-stream",
            "--provider", "openai", "--model", "gpt-4o",
        ])
        self.assertEqual(result.exit_code, 0, msg=result.output)
        mock_build.assert_called_once()
        call_kwargs = mock_build.call_args
        # _build_chat_engine(provider, model, db_path, mode, max_history)
        self.assertEqual(call_kwargs[1]["provider"], "openai")
        self.assertEqual(call_kwargs[1]["model"], "gpt-4o")


class TestChatCommandREPL(unittest.TestCase):
    """Test `rsi chat` interactive REPL mode."""

    @patch("rsi.cli._build_chat_engine")
    def test_repl_quit_command(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "--no-stream"], input="/quit\n")
        self.assertEqual(result.exit_code, 0, msg=result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_repl_help_command(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "--no-stream"], input="/help\n/quit\n")
        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertIn("/quit", result.output)
        self.assertIn("/clear", result.output)
        self.assertIn("/sources", result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_repl_clear_command(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "--no-stream"], input="/clear\n/quit\n")
        self.assertEqual(result.exit_code, 0, msg=result.output)
        mock_engine.clear_history.assert_called_once()
        self.assertIn("cleared", result.output.lower())

    @patch("rsi.cli._build_chat_engine")
    def test_repl_sources_command_no_history(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_engine.history = MagicMock()
        mock_engine.history.last_sources.return_value = []
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "--no-stream"], input="/sources\n/quit\n")
        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertIn("no sources", result.output.lower())

    @patch("rsi.cli._build_chat_engine")
    def test_repl_sources_command_with_history(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_engine.history = MagicMock()
        mock_engine.history.last_sources.return_value = [
            {"subreddit": "Python", "text": "context text", "file_path": "/a.md"},
        ]
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "--no-stream"], input="/sources\n/quit\n")
        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertIn("r/Python", result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_repl_question_and_quit(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_engine.chat.return_value = ChatResponse(
            answer="Paris is the capital.",
            sources=[{"subreddit": "france", "text": "Paris", "file_path": "/f.md"}],
        )
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(
            app, ["chat", "--no-stream"],
            input="What is the capital of France?\n/quit\n",
        )
        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertIn("Paris is the capital.", result.output)

    @patch("rsi.cli._build_chat_engine")
    def test_repl_empty_input_ignored(self, mock_build):
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "--no-stream"], input="\n\n/quit\n")
        self.assertEqual(result.exit_code, 0, msg=result.output)
        mock_engine.chat.assert_not_called()

    @patch("rsi.cli._build_chat_engine")
    def test_repl_exit_alias(self, mock_build):
        """Both /quit and /exit should terminate the REPL."""
        from rsi.cli import app

        mock_engine = MagicMock()
        mock_engine.last_response = None
        mock_build.return_value = mock_engine

        runner = CliRunner()
        result = runner.invoke(app, ["chat", "--no-stream"], input="/exit\n")
        self.assertEqual(result.exit_code, 0, msg=result.output)


@unittest.skipUnless(HAS_SEARCH_DEPS, "requires search dependencies (lancedb)")
class TestBuildChatEngine(unittest.TestCase):
    """Test the _build_chat_engine helper (integration of components)."""

    @patch("rsi.chat.providers.availability.find_available_provider", return_value=("ollama", "qwen2.5:7b", None))
    @patch("rsi.chat.providers.base.create_provider")
    @patch("rsi.indexer.search.SearchEngine")
    def test_build_creates_direct_engine(self, mock_search_cls, mock_create, _mock_find):
        from rsi.cli import _build_chat_engine

        mock_search_cls.return_value = MagicMock()
        mock_create.return_value = MagicMock()

        engine = _build_chat_engine(
            provider="ollama",
            model="qwen2.5:7b",
            db_path=Path("/tmp/test.lance"),
            mode="hybrid",
            max_history=10,
        )

        mock_search_cls.assert_called_once()
        self.assertEqual(mock_search_cls.call_args.kwargs["db_path"], Path("/tmp/test.lance"))
        self.assertIsNotNone(mock_search_cls.call_args.kwargs["settings"])
        mock_create.assert_called_once_with(provider="ollama", model="qwen2.5:7b")
        _mock_find.assert_called_once_with("ollama", "qwen2.5:7b", allow_cloud_fallback=False)

        # Engine should be a DirectEngine
        from rsi.chat.engine import DirectEngine
        self.assertIsInstance(engine, DirectEngine)

    @patch("rsi.chat.providers.availability.find_available_provider", return_value=("ollama", "test", None))
    @patch("rsi.chat.providers.base.create_provider")
    @patch("rsi.indexer.search.SearchEngine")
    def test_build_passes_search_mode(self, mock_search_cls, mock_create, _mock_find):
        from rsi.cli import _build_chat_engine

        mock_search_cls.return_value = MagicMock()
        mock_create.return_value = MagicMock()

        engine = _build_chat_engine(
            provider="ollama",
            model="test",
            db_path=Path("/tmp/test.lance"),
            mode="semantic",
            max_history=5,
        )

        from rsi.indexer.search import SearchMode
        self.assertEqual(engine._search_mode, SearchMode.SEMANTIC)


if __name__ == "__main__":
    unittest.main()
