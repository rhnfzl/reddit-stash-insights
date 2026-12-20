"""Tests for LanceDB vector store."""
import unittest
import tempfile
from pathlib import Path
from typing import Any


class TestVectorStore(unittest.TestCase):
    def test_chunk_upserts_preserve_sibling_passages(self):
        from rsi.indexer.vector_store import VectorStore
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(Path(tmpdir))
            records = [{"id": "p", "content_type": "post", "chunk_id": f"post:p:{i}",
                        "source_doc_id": "post:p", "generation": "old", "text": f"passage {i}",
                        "vector": [0.1] * 4} for i in range(3)]
            store.add_records(records)
            store.add_records(records)
            self.assertEqual(store.count(), 3)
            store.add_records([{**records[0], "generation": "new", "text": "replacement"}])
            store.remove_stale_chunks("post:p", "new")
            self.assertEqual(store.count(), 1)
            self.assertEqual(store.sample_texts(1), ["replacement"])

    def test_filter_values_are_literals_in_all_search_modes(self):
        from rsi.indexer.vector_store import VectorStore

        values = ["ordinary", "reader's", "ordinary' OR 1=1 --", "a\\b", "日本語"]
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            store.add_records([
                {"id": str(i), "content_type": "post", "subreddit": value,
                 "text": "shared tutorial", "vector": [0.1] * 4}
                for i, value in enumerate(values)
            ])
            store.create_fts_index()
            for value in values:
                searches = {
                    "semantic": lambda: store.vector_search([0.1] * 4, subreddit=value),
                    "keyword": lambda: store.fts_search("tutorial", subreddit=value),
                    "hybrid": lambda: store.hybrid_search("tutorial", [0.1] * 4, subreddit=value),
                }
                for mode, search in searches.items():
                    with self.subTest(value=value, mode=mode):
                        self.assertEqual([row["subreddit"] for row in search()], [value])

    def test_create_and_query_table(self):
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            records = [
                {
                    "id": "abc",
                    "subreddit": "Python",
                    "text": "Python async programming tutorial",
                    "vector": [0.1] * 1024,
                    "score": 10,
                    "timestamp": "2024-01-01",
                    "file_path": "Python/POST_abc.md",
                    "content_type": "post",
                },
                {
                    "id": "def",
                    "subreddit": "rust",
                    "text": "Rust ownership and borrowing explained",
                    "vector": [0.2] * 1024,
                    "score": 25,
                    "timestamp": "2024-02-01",
                    "file_path": "rust/POST_def.md",
                    "content_type": "post",
                },
            ]
            store.add_records(records)
            self.assertEqual(store.count(), 2)

    def test_search_returns_results(self):
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            records = [
                {
                    "id": "abc",
                    "subreddit": "Python",
                    "text": "Python async programming tutorial",
                    "vector": [0.1] * 1024,
                    "score": 10,
                    "timestamp": "2024-01-01",
                    "file_path": "Python/POST_abc.md",
                    "content_type": "post",
                },
            ]
            store.add_records(records)
            results = store.vector_search([0.1] * 1024, limit=1)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["id"], "abc")

    def test_fts_search(self):
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            records = [
                {
                    "id": "abc",
                    "subreddit": "Python",
                    "text": "Python async programming tutorial",
                    "vector": [0.1] * 1024,
                    "score": 10,
                    "timestamp": "2024-01-01",
                    "file_path": "Python/POST_abc.md",
                    "content_type": "post",
                },
                {
                    "id": "def",
                    "subreddit": "rust",
                    "text": "Rust ownership explained",
                    "vector": [0.2] * 1024,
                    "score": 25,
                    "timestamp": "2024-02-01",
                    "file_path": "rust/POST_def.md",
                    "content_type": "post",
                },
            ]
            store.add_records(records)
            store.create_fts_index()
            results = store.fts_search("Python async", limit=5)
            self.assertGreater(len(results), 0)
            self.assertEqual(results[0]["id"], "abc")

    def test_subreddit_filter(self):
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            records = [
                {
                    "id": "abc",
                    "subreddit": "Python",
                    "text": "Python tutorial",
                    "vector": [0.1] * 1024,
                    "score": 10,
                    "timestamp": "2024-01-01",
                    "file_path": "Python/POST_abc.md",
                    "content_type": "post",
                },
                {
                    "id": "def",
                    "subreddit": "rust",
                    "text": "Rust tutorial",
                    "vector": [0.1] * 1024,
                    "score": 25,
                    "timestamp": "2024-02-01",
                    "file_path": "rust/POST_def.md",
                    "content_type": "post",
                },
            ]
            store.add_records(records)
            results = store.vector_search([0.1] * 1024, limit=10, subreddit="Python")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["subreddit"], "Python")

    def test_hybrid_search(self):
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            records = [
                {
                    "id": "abc",
                    "subreddit": "Python",
                    "text": "Python async programming tutorial",
                    "vector": [0.1] * 1024,
                    "score": 10,
                    "timestamp": "2024-01-01",
                    "file_path": "Python/POST_abc.md",
                    "content_type": "post",
                },
                {
                    "id": "def",
                    "subreddit": "rust",
                    "text": "Rust ownership and borrowing explained",
                    "vector": [0.9] * 1024,
                    "score": 25,
                    "timestamp": "2024-02-01",
                    "file_path": "rust/POST_def.md",
                    "content_type": "post",
                },
            ]
            store.add_records(records)
            store.create_fts_index()
            results = store.hybrid_search(
                query="Python programming",
                query_vector=[0.1] * 1024,
                limit=5,
            )
            self.assertGreater(len(results), 0)
            self.assertEqual(results[0]["id"], "abc")

    def test_hybrid_search_with_subreddit_filter(self):
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            records = [
                {
                    "id": "abc",
                    "subreddit": "Python",
                    "text": "Python async programming tutorial",
                    "vector": [0.1] * 1024,
                    "score": 10,
                    "timestamp": "2024-01-01",
                    "file_path": "Python/POST_abc.md",
                    "content_type": "post",
                },
                {
                    "id": "def",
                    "subreddit": "rust",
                    "text": "Rust ownership and borrowing explained",
                    "vector": [0.9] * 1024,
                    "score": 25,
                    "timestamp": "2024-02-01",
                    "file_path": "rust/POST_def.md",
                    "content_type": "post",
                },
            ]
            store.add_records(records)
            store.create_fts_index()
            results = store.hybrid_search(
                query="programming",
                query_vector=[0.1] * 1024,
                limit=5,
                subreddit="Python",
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["subreddit"], "Python")

    def test_empty_store_returns_empty(self):
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            self.assertEqual(store.count(), 0)
            self.assertEqual(store.vector_search([0.1] * 1024), [])
            self.assertEqual(store.fts_search("test"), [])
            self.assertEqual(
                store.hybrid_search("test", [0.1] * 1024), []
            )

    def test_append_records(self):
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(db_path=Path(tmpdir) / "test.lance")
            store.add_records([
                {
                    "id": "abc",
                    "subreddit": "Python",
                    "text": "Python tutorial",
                    "vector": [0.1] * 1024,
                    "score": 10,
                    "timestamp": "2024-01-01",
                    "file_path": "Python/POST_abc.md",
                    "content_type": "post",
                },
            ])
            self.assertEqual(store.count(), 1)
            store.add_records([
                {
                    "id": "def",
                    "subreddit": "rust",
                    "text": "Rust tutorial",
                    "vector": [0.2] * 1024,
                    "score": 25,
                    "timestamp": "2024-02-01",
                    "file_path": "rust/POST_def.md",
                    "content_type": "post",
                },
            ])
            self.assertEqual(store.count(), 2)


if __name__ == "__main__":
    unittest.main()


class TestStableCutoff(unittest.TestCase):
    def test_equal_scores_choose_the_same_passages_across_shuffled_builds(self):
        import random
        from rsi.indexer.vector_store import VectorStore

        orders = [list(range(37)), list(reversed(range(37)))]
        shuffled = list(range(37))
        random.Random(1701).shuffle(shuffled)
        orders.append(shuffled)
        for order in orders:
            with tempfile.TemporaryDirectory() as directory:
                store = VectorStore(Path(directory))
                store.add_records([
                    {"id": f"p{i:03}", "content_type": "post", "parent_doc_id": f"post:p{i:03}",
                     "source_doc_id": f"post:p{i:03}", "chunk_id": f"chunk-{i:03}",
                     "source_start": 0, "source_end": 15, "text": "shared tutorial", "vector": [1.0, 0.0]}
                    for i in order
                ])
                store.create_fts_index()
                searches = {
                    "semantic": lambda: store.vector_search([1.0, 0.0], limit=3),
                    "keyword": lambda: store.fts_search("tutorial", limit=3),
                    "hybrid": lambda: store.hybrid_search("tutorial", [1.0, 0.0], limit=3),
                }
                for mode, search in searches.items():
                    with self.subTest(mode=mode, first_inserted=order[0]):
                        self.assertEqual([row["id"] for row in search()], ["p000", "p001", "p002"])

    def test_parent_filters_follow_legacy_permalink_and_nullable_parent_rules(self):
        from rsi.indexer.vector_store import VectorStore

        for with_parent_column in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                rows: list[dict[str, Any]] = [
                    {"id": "b", "content_type": "post", "permalink": None},
                    {"id": "c", "content_type": "comment", "permalink": "/r/x/comments/a/thread/c/"},
                    {"id": "a", "content_type": "post", "permalink": "/comments/a/thread/"},
                    {"id": "d", "content_type": "comment", "permalink": ""},
                ]
                if with_parent_column:
                    for row in rows:
                        row["parent_doc_id"] = None
                    rows[1]["parent_doc_id"] = ""
                    rows[3].update(parent_doc_id="comment:d", permalink="/comments/a/thread/d/")
                store = VectorStore(Path(directory))
                store.add_records([{**row, "text": "shared tutorial", "vector": [1.0, 0.0],
                                    "subreddit": "reader's"} for row in rows])
                store.create_fts_index()
                searches = {
                    "semantic": lambda **filters: store.vector_search([1.0, 0.0], limit=1, subreddit="reader's", **filters),
                    "keyword": lambda **filters: store.fts_search("tutorial", limit=1, subreddit="reader's", **filters),
                    "hybrid": lambda **filters: store.hybrid_search("tutorial", [1.0, 0.0], limit=1,
                                                                    subreddit="reader's", **filters),
                }
                for mode, search in searches.items():
                    with self.subTest(mode=mode, parent_column=with_parent_column):
                        self.assertEqual([r["id"] for r in search(include_parents=["post:a"])], ["a"])
                        self.assertEqual([r["id"] for r in search(exclude_parents=["post:a"])], ["d"])
                        self.assertEqual(search(include_parents=[]), [])

    def test_cutoff_closure_reads_only_identity_columns(self):
        from unittest.mock import patch
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as directory:
            store = VectorStore(Path(directory))
            store.add_records([{"id": f"p{i:04}", "content_type": "post", "text": "shared tutorial",
                                "vector": [1.0, 0.0]} for i in reversed(range(600))])
            store.create_fts_index()
            seen: list = []
            original = store._identity_batches

            def record(query):
                for row in original(query):
                    seen.append(row)
                    yield row

            with patch.object(store, "_identity_batches", side_effect=record):
                self.assertEqual([r["id"] for r in store.fts_search("tutorial", limit=3)], ["p0000", "p0001", "p0002"])
                self.assertEqual([r["id"] for r in store.vector_search([1.0, 0.0], limit=3)],
                                 ["p0000", "p0001", "p0002"])
            self.assertEqual(len(seen), 1200)
            for row in seen:
                self.assertNotIn("text", row)
                self.assertNotIn("vector", row)

    def test_nontied_hybrid_matches_installed_rrf_with_subreddit_filter(self):
        from lancedb.query import LanceHybridQueryBuilder
        from lancedb.rerankers import RRFReranker
        from rsi.indexer.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as directory:
            store = VectorStore(Path(directory))
            store.add_records([
                {"id": "a", "content_type": "post", "text": "anchor anchor anchor", "vector": [0.0, 0.0],
                 "subreddit": "wanted"},
                {"id": "b", "content_type": "post", "text": "anchor extra extra extra extra extra",
                 "vector": [0.1, 0.1], "subreddit": "wanted"},
                {"id": "c", "content_type": "post", "text": "unrelated background", "vector": [0.2, 0.2],
                 "subreddit": "wanted"},
                {"id": "d", "content_type": "post", "text": "anchor anchor", "vector": [0.0, 0.0],
                 "subreddit": "other"},
            ])
            store.create_fts_index()
            expected = (LanceHybridQueryBuilder(store._table).vector([0.0, 0.0]).text("anchor")
                        .rerank(RRFReranker(K=60)).limit(3).where("subreddit = 'wanted'").to_list())
            actual = store.hybrid_search("anchor", [0.0, 0.0], limit=3, subreddit="wanted")
            self.assertEqual([r["id"] for r in actual], [r["id"] for r in expected])
            self.assertEqual([r["_relevance_score"] for r in actual], [r["_relevance_score"] for r in expected])
