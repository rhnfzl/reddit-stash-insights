"""LanceDB vector store for reddit-stash content."""
from __future__ import annotations

import logging
import heapq
import struct
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any, Dict, List, Optional

import lancedb

from rsi.core.identity import canonical_doc_id

logger = logging.getLogger(__name__)

TABLE_NAME = "posts"


def _subreddit_predicate(subreddit: str) -> str:
    """Keep a subreddit value inside one SQL string literal."""
    return "subreddit = '" + subreddit.replace("'", "''") + "'"


def _stable_key(row: dict[str, Any]) -> tuple[str, str, int, int, str]:
    """Prefer source identity and original offsets when relevance scores tie."""
    parent = canonical_doc_id(row) if row.get("content_type") or row.get("parent_doc_id") else str(row.get("id", ""))
    return (parent, str(row.get("source_doc_id") or row.get("id", "")),
            int(row.get("source_start") or 0), int(row.get("source_end") or 0), str(row.get("chunk_id") or ""))


class VectorStore:
    """LanceDB-backed vector store with FTS (BM25) support."""

    def __init__(self, db_path: Path):
        self._db = lancedb.connect(str(db_path))
        self._table: Any
        try:
            self._table = self._db.open_table(TABLE_NAME)
        except Exception:
            self._table = None

    def has_table(self) -> bool:
        return self._table is not None

    def drop(self) -> None:
        """Drop the table so the next add_records starts a fresh one."""
        if self._table is not None:
            self._db.drop_table(TABLE_NAME)
            self._table = None

    def sample_texts(self, n: int) -> List[str]:
        """Text of up to ``n`` stored rows, used by the health check."""
        if self._table is None:
            return []
        rows = self._table.search().select(["text"]).limit(n).to_list()
        return [str(r["text"]) for r in rows]

    def add_records(self, records: List[Dict[str, Any]]) -> None:
        """Upsert passages by chunk_id, or legacy rows by (content_type, id).

        Upserting makes a re-run or a retry after a failed chunk idempotent.
        """
        if self._table is None:
            try:
                self._table = self._db.open_table(TABLE_NAME)
            except Exception:
                self._table = self._db.create_table(TABLE_NAME, data=records)
                logger.info("Added %d records to vector store", len(records))
                return
        (
            self._table.merge_insert(["chunk_id"] if "chunk_id" in records[0] else ["content_type", "id"])
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(records)
        )
        logger.info("Added %d records to vector store", len(records))

    def text_digests(self, digest: Callable[[str], bytes]) -> Dict[str, bytes]:
        """chunk_id -> digest(text) for every passage, read in batches to bound memory."""
        digests: Dict[str, bytes] = {}
        if self._table is None:
            return digests
        for batch in self._table.search().select(["chunk_id", "text"]).limit(None).to_batches(4096):
            for chunk_id, text in zip(batch.column("chunk_id").to_pylist(), batch.column("text").to_pylist()):
                digests[chunk_id] = digest(text)
        return digests

    def vectors_for(self, chunk_ids: List[str]) -> Dict[str, List[float]]:
        """Stored vectors of the given passages, keyed by chunk_id; absent ids are left out."""
        if self._table is None or not chunk_ids:
            return {}
        quoted = ", ".join("'" + chunk_id.replace("'", "''") + "'" for chunk_id in chunk_ids)
        rows = (self._table.search().where(f"chunk_id IN ({quoted})")
                .select(["chunk_id", "vector"]).limit(len(chunk_ids)).to_list())
        return {row["chunk_id"]: [float(x) for x in row["vector"]] for row in rows}

    def remove_stale_chunks(self, source_doc_id: str, generation: str) -> None:
        """Remove prior document generations only after all replacement passages exist."""
        if self._table is not None:
            source = source_doc_id.replace("'", "''")
            version = generation.replace("'", "''")
            self._table.delete(f"source_doc_id = '{source}' AND generation != '{version}'")

    def create_fts_index(self) -> None:
        """Create a Tantivy full-text search index on the 'text' column."""
        if self._table is None:
            raise RuntimeError("No table exists yet. Add records first.")
        self._table.create_fts_index("text", replace=True)
        logger.info("Created FTS index on 'text' column")

    def _parent_expression(self) -> str:
        """Mirror canonical_doc_id for chunked and known legacy table columns."""
        columns = set(self._table.schema.names)
        fallback = "concat(content_type, ':', id)"
        if "permalink" in columns:
            thread = "regexp_match(permalink, '/comments/([a-zA-Z0-9_-]+)(?:/|[?#]|$)')[1]"
            fallback = f"coalesce('post:' || {thread}, {fallback})"
        if "parent_doc_id" in columns:
            fallback = f"coalesce(nullif(parent_doc_id, ''), {fallback})"
        return fallback

    def _predicate(
        self, subreddit: Optional[str], include_parents: Optional[Collection[str]], exclude_parents: Collection[str],
    ) -> str:
        terms = [_subreddit_predicate(subreddit)] if subreddit else []
        for parents, operator in ((include_parents, "IN"), (exclude_parents, "NOT IN")):
            if parents is None:
                continue
            if not parents:
                if operator == "IN":
                    terms.append("false")
                continue
            identities = sorted({canonical_doc_id({"parent_doc_id": parent}) for parent in parents})
            literals = ", ".join("'" + identity.replace("'", "''") + "'" for identity in identities)
            terms.append(f"({self._parent_expression()}) {operator} ({literals})")
        return " AND ".join(f"({term})" for term in terms)

    def _identity_batches(self, query: Any) -> Iterator[dict[str, Any]]:
        """Stream identity metadata; FTS lacks the public batch method in LanceDB.

        The narrow fallback is the RecordBatchReader dispatch used by FTS
        to_arrow, without its read_all. Both APIs exist in the supported LanceDB releases.
        Unsupported dispatch fails explicitly rather than truncating a tie.
        """
        try:
            reader = query.to_batches(batch_size=256)
        except NotImplementedError:
            execute = getattr(self._table, "_execute_query", None)
            serialize = getattr(query, "to_query_object", None)
            if not callable(execute) or not callable(serialize):
                raise RuntimeError("LanceDB cannot stream cutoff ties; install a compatible index dependency")
            try:
                reader = execute(serialize(), batch_size=256)
            except TypeError as error:
                raise RuntimeError("LanceDB cannot stream cutoff ties with a bounded batch size") from error
        try:
            for batch in reader:
                yield from batch.to_pylist()
        finally:
            reader.close()

    def _ranked(
        self, factory: Callable[[], Any], limit: int, score_name: str, ascending: bool, predicate: str,
    ) -> List[Dict[str, Any]]:
        """Close a backend cutoff tie before selecting stable winners.

        Only a size-limit heap and bounded identity batches enter Python.
        Worst-case tie closure scans every matching identity. Full passage
        text and vectors are fetched only for the winning rows.
        """
        if type(limit) is not int or limit < 1:
            raise ValueError("search limit must be a positive integer")
        query = factory().with_row_id(True).limit(limit + 1)
        if predicate:
            query = query.where(predicate, prefilter=True)
        rows: list[dict[str, Any]] = query.to_list()
        def score_key(row: dict[str, Any]) -> tuple[float, tuple[str, str, int, int, str]]:
            return (float(row[score_name]) if ascending else -float(row[score_name]), _stable_key(row))
        rows.sort(key=score_key)
        if len(rows) <= limit or rows[limit - 1][score_name] != rows[limit][score_name]:
            return rows[:limit]

        cutoff = float(rows[limit - 1][score_name])
        better = [row for row in rows if (float(row[score_name]) < cutoff if ascending else float(row[score_name]) > cutoff)]
        slots = limit - len(better)
        columns = sorted(set(self._table.schema.names) & {
            "id", "content_type", "parent_doc_id", "source_doc_id", "permalink", "source_start", "source_end", "chunk_id",
        })
        equal = f"{score_name} = {cutoff!r}"
        tie_query = (factory().with_row_id(True).limit(self.count()).select([*columns, score_name])
                     .where(f"({predicate}) AND ({equal})" if predicate else equal, prefilter=False))
        if ascending:
            tie_query = tie_query.bypass_vector_index()
        winners = heapq.nsmallest(slots, self._identity_batches(tie_query), key=_stable_key)
        if len(winners) != slots:
            raise RuntimeError("LanceDB did not return the complete cutoff tie")
        row_ids = ", ".join(str(int(row["_rowid"])) for row in winners)
        fetched = self._table.search().with_row_id(True).where(f"_rowid IN ({row_ids})").limit(slots).to_list()
        if len(fetched) != slots:
            raise RuntimeError("cutoff tie winners changed while reading the index")
        for row in fetched:
            row[score_name] = cutoff
        return sorted([*better, *fetched], key=score_key)

    @staticmethod
    def _public_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [{key: value for key, value in row.items() if key != "_rowid"} for row in rows]

    def vector_search(
        self,
        query_vector: List[float],
        limit: int = 10,
        subreddit: Optional[str] = None,
        *,
        include_parents: Optional[Collection[str]] = None,
        exclude_parents: Collection[str] = (),
    ) -> List[Dict[str, Any]]:
        """Pure vector similarity search."""
        if self._table is None:
            return []
        rows = self._ranked(lambda: self._table.search(query_vector), limit, "_distance", True,
                            self._predicate(subreddit, include_parents, exclude_parents))
        return self._public_rows(rows)

    def fts_search(
        self,
        query: str,
        limit: int = 10,
        subreddit: Optional[str] = None,
        *,
        include_parents: Optional[Collection[str]] = None,
        exclude_parents: Collection[str] = (),
    ) -> List[Dict[str, Any]]:
        """Full-text (BM25) keyword search via Tantivy."""
        if self._table is None:
            return []
        rows = self._ranked(lambda: self._table.search(query, query_type="fts"), limit, "_score", False,
                            self._predicate(subreddit, include_parents, exclude_parents))
        return self._public_rows(rows)

    def hybrid_search(
        self,
        query: str,
        query_vector: List[float],
        limit: int = 10,
        subreddit: Optional[str] = None,
        *,
        include_parents: Optional[Collection[str]] = None,
        exclude_parents: Collection[str] = (),
    ) -> List[Dict[str, Any]]:
        """Fuse stable branch ranks with the existing one-based RRF K=60."""
        if self._table is None:
            return []

        predicate = self._predicate(subreddit, include_parents, exclude_parents)
        vector_rows = self._ranked(lambda: self._table.search(query_vector), limit, "_distance", True, predicate)
        text_rows = self._ranked(lambda: self._table.search(query, query_type="fts"), limit, "_score", False, predicate)
        combined: dict[int, dict[str, Any]] = {}
        scores: dict[int, float] = {}
        for branch in (vector_rows, text_rows):
            for rank, row in enumerate(branch, 1):
                row_id = int(row["_rowid"])
                combined.setdefault(row_id, row)
                scores[row_id] = scores.get(row_id, 0.0) + 1 / (60 + rank)
        rows = [{**{key: value for key, value in row.items() if key not in ("_score", "_distance")},
                 "_relevance_score": struct.unpack("f", struct.pack("f", scores[row_id]))[0]}
                for row_id, row in combined.items()]
        rows.sort(key=lambda row: (-row["_relevance_score"], _stable_key(row)))
        return self._public_rows(rows[:limit])

    def count(self) -> int:
        """Return the number of records in the store."""
        if self._table is None:
            return 0
        count: int = self._table.count_rows()
        return count
