"""Direct RAG engine -- orchestrates SearchEngine + prompt + LLM."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator

from rsi.chat.history import ChatHistory
from rsi.chat.prompt import CLARITY_PROMPT, build_messages
from rsi.chat.providers.base import ChatMessage, LLMProvider, StructuredOutputError
from rsi.chat.schemas import CLARITY_SCHEMA, DRAFT_SCHEMA, VERIFICATION_SCHEMA
from rsi.chat.support import plain_markdown, read_clarity, read_draft, read_verdicts, render_claims, verification_messages

NO_CONTEXT_ANSWER = "I cannot answer this from the retrieved context. Try a more specific question or keyword search."
INVALID_ANSWER = "I could not produce an answer with checked source support. Please try again or use keyword search."
REFERENCE_CHECK_LIMITATION = (
    "The automatic reference check was inconclusive. Check that the cited item is the one you meant."
)

if TYPE_CHECKING:
    from rsi.indexer.search import SearchEngine, SearchMode


@dataclass
class ChatResponse:
    """Result from a RAG chat query."""

    answer: str
    sources: list[dict]
    status: str = "answered"
    limitations: list[str] = field(default_factory=list)


class DirectEngine:
    """Direct RAG: our SearchEngine retrieves context, LLM generates answer."""

    def __init__(
        self,
        search_engine: SearchEngine,
        llm: LLMProvider,
        search_mode: SearchMode | None = None,
        max_history_turns: int = 10,
    ):
        if search_mode is None:
            from rsi.indexer.search import SearchMode
            search_mode = SearchMode.HYBRID
        self._search = search_engine
        self._llm = llm
        self._search_mode = search_mode
        self.history = ChatHistory(max_turns=max_history_turns)
        self.last_response: ChatResponse | None = None

    def search(self, query: str, limit: int = 10, mode: SearchMode | None = None) -> list[dict]:
        """Search without LLM generation. Returns matching documents."""
        return self._search.search(query, limit=limit, mode=mode or self._search_mode)

    def _clarify(self, query: str) -> tuple[ChatResponse | None, list[str]]:
        messages, _ = build_messages(
            query, [], self.history.to_messages(), system=CLARITY_PROMPT,
            input_budget=self._llm.context_window - self._llm.max_output_tokens,
            count_tokens=self._llm.count_tokens,
        )
        # An empty archive wrapper can be mistaken for missing evidence, rather than a clarity check.
        messages[-1] = ChatMessage("user", query)
        if self._llm.count_tokens(messages) > self._llm.context_window - self._llm.max_output_tokens:
            raise ValueError("The clarity instructions and question exceed the model input budget.")
        try:
            raw = self._llm.generate(messages, response_schema=CLARITY_SCHEMA)
        except StructuredOutputError:
            return None, [REFERENCE_CHECK_LIMITATION]
        try:
            question = read_clarity(raw, [message.content for message in messages[1:-1]] + [query])
        except (ValueError, TypeError):
            # An inconclusive routing hint cannot add evidence or rewrite an authorized read-only search.
            return None, [REFERENCE_CHECK_LIMITATION]
        if question is not None:
            return ChatResponse(f"Please clarify: {plain_markdown(question)}", [], "clarify"), []
        return None, []

    def _prepare(self, query: str, limit: int) -> tuple[list[ChatMessage], list[dict]]:
        # External search implementations may still expose only the original API.
        search = self._search.search_context if callable(getattr(type(self._search), "search_context", None)) \
            else self._search.search
        docs = search(query, limit=limit, mode=self._search_mode)
        messages, sources = build_messages(
            query, docs, self.history.to_messages(),
            input_budget=self._llm.context_window - self._llm.max_output_tokens,
            count_tokens=self._llm.count_tokens,
        )
        sources = [dict(doc) for doc in sources]
        for source in sources:
            source.pop("supporting_quotes", None)
        return messages, sources

    def _answer(self, query: str, messages: list[ChatMessage], sources: list[dict]) -> ChatResponse:
        try:
            raw = self._llm.generate(messages, response_schema=DRAFT_SCHEMA)
        except StructuredOutputError:
            return ChatResponse(INVALID_ANSWER, sources, "invalid", ["The answer format or source evidence was invalid."])
        try:
            status, claims, question, discarded = read_draft(raw, sources)
        except (ValueError, TypeError):
            return ChatResponse(INVALID_ANSWER, sources, "invalid", ["The answer format or source evidence was invalid."])
        if status == "clarify":
            return ChatResponse(f"Please clarify: {plain_markdown(question or '')}", sources, "clarify")
        if status == "insufficient" or not claims:
            limitations = ["No generated claim had valid source evidence."] if discarded else []
            return ChatResponse(NO_CONTEXT_ANSWER, sources, "insufficient", limitations)

        check = verification_messages(query, claims, sources)
        if self._llm.count_tokens(check) > self._llm.context_window - self._llm.max_output_tokens:
            return ChatResponse(NO_CONTEXT_ANSWER, sources, "insufficient", [
                "The evidence and answer did not fit the model's source-checking budget.",
            ])
        try:
            verified = self._llm.generate(check, response_schema=VERIFICATION_SCHEMA)
        except StructuredOutputError:
            return ChatResponse(INVALID_ANSWER, sources, "invalid", ["The source-support check was incomplete or invalid."])
        try:
            verdicts = read_verdicts(verified, len(claims))
        except (ValueError, TypeError):
            return ChatResponse(INVALID_ANSWER, sources, "invalid", ["The source-support check was incomplete or invalid."])
        supported = [claim for claim, verdict in zip(claims, verdicts) if verdict]
        if not supported:
            return ChatResponse(NO_CONTEXT_ANSWER, sources, "insufficient", [
                "The source-support check did not confirm the generated claims.",
            ])
        partial = status == "partial" or discarded > 0 or len(supported) != len(claims)
        answer = render_claims(supported)
        if partial:
            answer = "I found support for only part of the request:\n\n" + answer
        for claim in supported:
            for item in claim["evidence"]:
                quotes = sources[item["source"] - 1].setdefault("supporting_quotes", [])
                if item["quote"] not in quotes:
                    quotes.append(item["quote"])
        # A model check can miss semantic errors; it is not a factual guarantee.
        limitations = ["Some claims were omitted because source support could not be confirmed."] if discarded \
            or len(supported) != len(claims) else []
        return ChatResponse(answer, sources, "partial" if partial else "answered", limitations)

    def _record(self, query: str, response: ChatResponse) -> None:
        history_answer = response.answer
        if response.limitations:
            history_answer += "\n\n" + "\n".join(response.limitations)
        self.history.add_turn(query=query, response=history_answer, sources=response.sources)
        self.last_response = response

    def chat(self, query: str, limit: int = 5) -> ChatResponse:
        self.last_response = None
        if type(limit) is not int or limit < 1:
            raise ValueError("chat limit must be a positive integer")
        response, notes = self._clarify(query)
        if response is None:
            messages, sources = self._prepare(query, limit)
            response = self._answer(query, messages, sources)
        response.limitations.extend(notes)
        self._record(query, response)
        return response

    def chat_stream(self, query: str, limit: int = 5) -> tuple[Iterator[str], list[dict]]:
        self.last_response = None
        if type(limit) is not int or limit < 1:
            raise ValueError("chat limit must be a positive integer")
        decision, notes = self._clarify(query)
        if decision is None:
            messages, sources = self._prepare(query, limit)
        else:
            messages, sources = [], []

        def _stream_and_record():
            # Raw model tokens cannot be shown before their evidence is checked.
            response = decision if decision is not None else self._answer(query, messages, sources)
            response.limitations.extend(notes)
            yield response.answer
            self._record(query, response)

        return _stream_and_record(), sources

    def clear_history(self) -> None:
        self.history.clear()
        self.last_response = None
