"""Tests for search orchestrator."""
import unittest
import os
from typing import Any

SKIP_SLOW = os.environ.get("RSI_SKIP_SLOW_TESTS", "0") == "1"


class TestSearchOrchestrator(unittest.TestCase):
    @unittest.skipIf(SKIP_SLOW, "Skipping slow model test")
    def test_search_returns_results(self):
        import tempfile
        from pathlib import Path
        from rsi.indexer.search import SearchEngine

        with tempfile.TemporaryDirectory() as tmpdir:
            engine = SearchEngine(db_path=Path(tmpdir) / "test.lance")
            engine.index_texts(
                texts=["Python async await tutorial", "Rust memory safety"],
                ids=["abc", "def"],
                metadata=[
                    {
                        "subreddit": "Python",
                        "score": 10,
                        "timestamp": "2024-01-01",
                        "file_path": "Python/POST_abc.md",
                        "content_type": "post",
                    },
                    {
                        "subreddit": "rust",
                        "score": 25,
                        "timestamp": "2024-02-01",
                        "file_path": "rust/POST_def.md",
                        "content_type": "post",
                    },
                ],
            )
            results = engine.search("Python async", limit=2)
            self.assertGreater(len(results), 0)

    @unittest.skipIf(SKIP_SLOW, "Skipping slow model test")
    def test_keyword_search(self):
        import tempfile
        from pathlib import Path
        from rsi.indexer.search import SearchEngine, SearchMode

        with tempfile.TemporaryDirectory() as tmpdir:
            engine = SearchEngine(db_path=Path(tmpdir) / "test.lance")
            engine.index_texts(
                texts=["Python async await tutorial", "Rust memory safety"],
                ids=["abc", "def"],
                metadata=[
                    {
                        "subreddit": "Python",
                        "score": 10,
                        "timestamp": "2024-01-01",
                        "file_path": "Python/POST_abc.md",
                        "content_type": "post",
                    },
                    {
                        "subreddit": "rust",
                        "score": 25,
                        "timestamp": "2024-02-01",
                        "file_path": "rust/POST_def.md",
                        "content_type": "post",
                    },
                ],
            )
            results = engine.search("Python", limit=2, mode=SearchMode.KEYWORD)
            self.assertGreater(len(results), 0)
            self.assertEqual(results[0]["id"], "abc")

    @unittest.skipIf(SKIP_SLOW, "Skipping slow model test")
    def test_semantic_search(self):
        import tempfile
        from pathlib import Path
        from rsi.indexer.search import SearchEngine, SearchMode

        with tempfile.TemporaryDirectory() as tmpdir:
            engine = SearchEngine(db_path=Path(tmpdir) / "test.lance")
            engine.index_texts(
                texts=["Python async await tutorial", "Rust memory safety"],
                ids=["abc", "def"],
                metadata=[
                    {
                        "subreddit": "Python",
                        "score": 10,
                        "timestamp": "2024-01-01",
                        "file_path": "Python/POST_abc.md",
                        "content_type": "post",
                    },
                    {
                        "subreddit": "rust",
                        "score": 25,
                        "timestamp": "2024-02-01",
                        "file_path": "rust/POST_def.md",
                        "content_type": "post",
                    },
                ],
            )
            results = engine.search(
                "asynchronous programming in Python",
                limit=2,
                mode=SearchMode.SEMANTIC,
            )
            self.assertGreater(len(results), 0)

    @unittest.skipIf(SKIP_SLOW, "Skipping slow model test")
    def test_subreddit_filter(self):
        import tempfile
        from pathlib import Path
        from rsi.indexer.search import SearchEngine, SearchMode

        with tempfile.TemporaryDirectory() as tmpdir:
            engine = SearchEngine(db_path=Path(tmpdir) / "test.lance")
            engine.index_texts(
                texts=["Python async await tutorial", "Rust memory safety"],
                ids=["abc", "def"],
                metadata=[
                    {
                        "subreddit": "Python",
                        "score": 10,
                        "timestamp": "2024-01-01",
                        "file_path": "Python/POST_abc.md",
                        "content_type": "post",
                    },
                    {
                        "subreddit": "rust",
                        "score": 25,
                        "timestamp": "2024-02-01",
                        "file_path": "rust/POST_def.md",
                        "content_type": "post",
                    },
                ],
            )
            results = engine.search(
                "programming tutorial",
                limit=10,
                mode=SearchMode.KEYWORD,
                subreddit="Python",
            )
            # Should only return Python subreddit results
            for r in results:
                self.assertEqual(r["subreddit"], "Python")


class TestSearchMode(unittest.TestCase):
    def test_search_mode_enum(self):
        from rsi.indexer.search import SearchMode

        self.assertEqual(SearchMode.HYBRID.value, "hybrid")
        self.assertEqual(SearchMode.SEMANTIC.value, "semantic")
        self.assertEqual(SearchMode.KEYWORD.value, "keyword")

    def test_search_mode_from_string(self):
        from rsi.indexer.search import SearchMode

        self.assertEqual(SearchMode("hybrid"), SearchMode.HYBRID)
        self.assertEqual(SearchMode("semantic"), SearchMode.SEMANTIC)
        self.assertEqual(SearchMode("keyword"), SearchMode.KEYWORD)


if __name__ == "__main__":
    unittest.main()

class TestUniqueThreads(unittest.TestCase):
    def test_all_modes_overfetch_duplicates_and_preserve_best_passage(self):
        from unittest.mock import Mock, patch
        from rsi.config import Settings
        from rsi.indexer.search import SearchEngine, SearchMode
        rows = [{'id': 'a', 'content_type': 'post', 'parent_doc_id': 'post:a', 'text': f'passage {i}'}
                for i in range(10)]
        rows += [{'id': 'c', 'content_type': 'comment', 'permalink': '/r/x/comments/a/title/c/'},
                 {'id': 'b', 'content_type': 'post', 'text': 'other thread'}]
        engine = object.__new__(SearchEngine)
        engine._settings = Settings()
        engine._store = Mock()
        embedder = Mock(embed_query=Mock(return_value={"dense": [0.1]}))
        with patch.object(engine, "_get_embedder", return_value=embedder):
            for mode, method in [(SearchMode.KEYWORD, 'fts_search'), (SearchMode.SEMANTIC, 'vector_search'),
                                 (SearchMode.HYBRID, 'hybrid_search')]:
                with self.subTest(mode=mode):
                    search = getattr(engine._store, method)
                    search.return_value = rows
                    results = engine.search('query', limit=2, mode=mode)
                    self.assertEqual([r['id'] for r in results], ['a', 'b'])
                    self.assertEqual(results[0]['text'], 'passage 0')
                    self.assertEqual(search.call_args.kwargs['limit'], 50)


class TestBoundedOverfetch(unittest.TestCase):
    def test_expands_to_100_then_200_and_stops(self):
        from unittest.mock import Mock
        from rsi.indexer.search import SearchEngine, SearchMode
        engine = object.__new__(SearchEngine)
        engine._store = Mock()
        duplicate = {"id": "p", "content_type": "post", "text": "best passage"}
        def candidates(query, *, limit, subreddit, exclude_parents=()):
            return [duplicate] * limit
        engine._store.fts_search.side_effect = candidates
        self.assertEqual(engine.search("query", limit=10, mode=SearchMode.KEYWORD), [duplicate])
        self.assertEqual([call.kwargs["limit"] for call in engine._store.fts_search.call_args_list], [50, 100, 200])

class TestLegacyWriteBoundary(unittest.TestCase):
    def test_raw_text_writer_refuses_existing_index(self):
        from unittest.mock import Mock, patch
        from rsi.config import Settings
        from rsi.indexer.index_meta import IndexConfigMismatch
        from rsi.indexer.search import SearchEngine
        engine = object.__new__(SearchEngine)
        engine._settings = Settings()
        engine._store = Mock(has_table=Mock(return_value=True))
        with patch.object(engine, "_get_embedder") as get_embedder:
            with self.assertRaises(IndexConfigMismatch):
                engine.index_texts(['new text'], ['p'], [{'content_type': 'post'}])
            get_embedder.assert_not_called()

class TestRequestedLimit(unittest.TestCase):
    def test_three_hundred_unique_threads_are_returned(self):
        from unittest.mock import Mock
        from rsi.indexer.search import SearchEngine, SearchMode
        engine = object.__new__(SearchEngine)
        engine._store = Mock()
        rows = [{"id": f"p{i}", "content_type": "post"} for i in range(300)]
        engine._store.fts_search.side_effect = lambda query, *, limit, subreddit: rows[:limit]
        self.assertEqual(len(engine.search("query", limit=300, mode=SearchMode.KEYWORD)), 300)

    def test_limit_requires_positive_integer(self):
        from unittest.mock import Mock
        from rsi.indexer.search import SearchEngine, SearchMode
        engine = object.__new__(SearchEngine)
        engine._store = Mock()
        invalid_limits: tuple[Any, ...] = (0, -1, True, 1.5)
        for limit in invalid_limits:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                engine.search("query", limit=limit, mode=SearchMode.KEYWORD)
        engine._store.fts_search.assert_not_called()


class TestParentCrowding(unittest.TestCase):
    def test_parent_exclusion_reaches_threads_beyond_two_hundred_dominant_chunks(self):
        import tempfile
        from pathlib import Path
        from rsi.config import Settings
        from rsi.indexer.search import SearchEngine, SearchMode

        class QueryEncoder:
            calls = 0

            def embed_query(self, query):
                self.calls += 1
                return {"dense": [1.0, 0.0]}

        with tempfile.TemporaryDirectory() as directory:
            encoder = QueryEncoder()
            engine = SearchEngine(Path(directory), embedder=encoder, settings=Settings(), verify=False)
            records = [
                {"id": "a", "content_type": "post", "parent_doc_id": "post:a", "chunk_id": f"a-{i:03}",
                 "text": "recovery recovery", "vector": [1.0, 0.0], "subreddit": "systems"}
                for i in range(250)
            ]
            records += [
                {"id": identity, "content_type": "post", "parent_doc_id": f"post:{identity}",
                 "chunk_id": identity, "text": "recovery", "vector": [0.9, 0.1], "subreddit": "systems"}
                for identity in ("b", "c")
            ]
            engine.store.add_records(records)
            engine.store.create_fts_index()
            for mode in SearchMode:
                encoder.calls = 0
                with self.subTest(mode=mode):
                    rows = engine.search("recovery", limit=3, mode=mode, subreddit="systems")
                    self.assertEqual([row["parent_doc_id"] for row in rows], ["post:a", "post:b", "post:c"])
                    self.assertEqual(encoder.calls, 0 if mode == SearchMode.KEYWORD else 1)


class TestComplementaryContext(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        from rsi.config import Settings
        from rsi.indexer.search import SearchEngine

        class QueryEncoder:
            calls = 0

            def embed_query(self, query):
                self.calls += 1
                return {"dense": [1.0, 0.0]}

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.encoder = QueryEncoder()
        self.engine = SearchEngine(Path(self.directory.name), embedder=self.encoder, settings=Settings(), verify=False)

    @staticmethod
    def passage(chunk, parent, source, start, body, vector):
        return {"id": source.split(":")[1], "content_type": source.split(":")[0], "chunk_id": chunk,
                "parent_doc_id": parent, "source_doc_id": source, "source_start": start,
                "source_end": start + len(body), "source_offset_basis": "body", "subreddit": "systems",
                "text": f"Thread: Cache recovery\n\n{body}", "vector": vector,
                "file_path": "posts/POST_a.md", "permalink": "/comments/a/thread/",
                "evidence_refs": [{"evidence_id": source, "permalink": "/comments/a/thread/", "parent_id": "",
                                   "source_start": start, "source_end": start + len(body)}]}

    def index_passages(self):
        primary = "cache recovery uses snapshots."
        self.companion = self.passage("a-next", "post:a", "post:a", 200,
                                     "cache recovery can restore the archived generation.", [0.99, 0.01])
        rows = [self.passage("a-primary", "post:a", "post:a", 0, primary, [1.0, 0.0]),
                self.passage("a-overlap", "post:a", "post:a", 1,
                             "cache recovery with obsolete retry.", [0.999, 0.001]),
                self.passage("a-context-copy", "post:a", "comment:c", 1000, primary, [0.998, 0.002]),
                self.companion,
                self.passage("b-primary", "post:b", "post:b", 0,
                             "cache recovery on an independent journal.", [0.9, 0.1])]
        rows[2]["text"] = f"Thread: Alternate saved context\n\n{primary}"
        self.engine.store.add_records(rows)
        self.engine.store.create_fts_index()

    def test_context_keeps_diverse_parents_then_adds_new_evidence(self):
        from rsi.indexer.search import SearchMode

        self.index_passages()
        self.assertTrue(callable(getattr(self.engine, "search_context", None)), "context retrieval is missing")
        rows = self.engine.search_context("cache recovery", limit=3, mode=SearchMode.SEMANTIC)
        self.assertEqual([row["chunk_id"] for row in rows], ["a-primary", "b-primary", "a-next"])
        self.assertEqual(rows[2]["text"], self.companion["text"])
        self.assertEqual(rows[2]["evidence_refs"], self.companion["evidence_refs"])
        self.assertEqual(rows[2]["file_path"], "posts/POST_a.md")
        self.assertEqual(self.encoder.calls, 1)

    def test_keyword_context_never_embeds_and_keeps_the_subreddit_filter(self):
        from rsi.indexer.search import SearchMode

        self.index_passages()
        self.assertTrue(callable(getattr(self.engine, "search_context", None)), "context retrieval is missing")
        rows = self.engine.search_context("cache recovery", limit=3, mode=SearchMode.KEYWORD, subreddit="systems")
        self.assertEqual(len(rows), 3)
        self.assertNotEqual(rows[0]["parent_doc_id"], rows[1]["parent_doc_id"])
        self.assertTrue(all(row["subreddit"] == "systems" for row in rows))
        self.assertEqual(self.encoder.calls, 0)

    def test_context_reuses_a_supplied_query_vector(self):
        from rsi.indexer.search import SearchMode

        self.index_passages()
        self.assertTrue(callable(getattr(self.engine, "search_context", None)), "context retrieval is missing")
        rows = self.engine.search_context("cache recovery", limit=3, mode=SearchMode.SEMANTIC,
                                          _query_vector=[1.0, 0.0])
        self.assertEqual([row["chunk_id"] for row in rows], ["a-primary", "b-primary", "a-next"])
        self.assertEqual(self.encoder.calls, 0)

    def test_context_fills_unused_companion_slots_with_other_parents(self):
        from rsi.indexer.search import SearchMode

        self.engine.store.add_records([
            self.passage(f"p{i}-only", f"post:p{i}", f"post:p{i}", 0,
                         f"cache recovery from volume number {i}.", [1.0 - i * .01, 0.0])
            for i in range(5)
        ])
        rows = self.engine.search_context("cache recovery", limit=5, mode=SearchMode.SEMANTIC)
        self.assertEqual([row["parent_doc_id"] for row in rows], ["post:p0", "post:p1", "post:p2", "post:p3", "post:p4"])

    def test_context_rejects_invalid_limits_before_embedding(self):
        invalid_limits: tuple[Any, ...] = (0, -1, True, 1.5)
        for limit in invalid_limits:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.engine.search_context("cache recovery", limit=limit)
        self.assertEqual(self.encoder.calls, 0)
