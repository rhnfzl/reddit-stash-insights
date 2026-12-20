# Changelog

## 0.1.3

Find useful passages inside saved threads and inspect the evidence behind a chat answer.
Chat can ask for clarification or report incomplete support instead of answering anyway.

- Stabilize tied search results and recover source diversity from crowded passage rankings.
- Select complementary passages from the same thread within the existing context limit.
- Check exact quotes and source references, then ask the model to verify each claim before showing it.
- Request a per-stage response schema from all three chat providers and validate the returned structure.
- Compile local schemas directly into native grammars; reject unsupported schema features instead of relaxing the format.
- Require llama-cpp-python 0.3.36 for the native schema path. Add `jsonschema` to the chat extras.
- Buffer streamed answers until checks finish; factual answers normally use three model calls.
- Show answer status, limitations and supporting quotes in the CLI, UI and MCP server.
- Document keyword search on an existing index without loading an embedding model.
- Require LanceDB 0.41 or newer for stable cutoff handling. Tie handling uses only public LanceDB query methods.
- Print exact supporting quotes and answers in the terminal without Markdown escapes.
- The privacy check now reads every outgoing commit in the pre-push hook and every pull request commit in CI,
  so a personal file that is added and then deleted is still blocked.

Chat remains experimental. Support checks can reject useful answers and still miss semantic errors.
Custom chat providers must accept the keyword-only `response_schema` argument on `generate()`.

## 0.1.2

Rebuilding an index no longer pays to embed text it already has.

- Add `rsi index --reuse-from <index>`: passages whose chunk id and text match a finished index with the same
  provider, model and chunk settings copy its vectors; only new or changed passages are embedded.

## 0.1.1

Compare search settings on private data without publishing personal results.

- Keep personal evaluation data and all derived reports local. Add repository privacy checks and document the public fictional fixture.
- Replace inherited archive-derived parser examples with fictional test fixtures.
- Evaluate supplied indexes through the public source-thread search interface; keep raw passage diagnostics separate.
- Document local dataset templates, frozen test splits and the limits of retrieval-only scores.

## 0.1.0

Saved Reddit threads can be searched and cited without losing their later comments.
The first public release also includes a reproducible search evaluation and an installed web interface.

- Add `rsi eval` with recall@10, MRR@10 and nDCG@10, raw rankings and input fingerprints.
- Ship 50 fictional questions, reference answers and relevance labels, plus ten absent-answer controls.
- Split posts and comments into bounded passages with source offsets and comment references.
- Preserve full saved comment exports, including parent threads, replies and text by other authors. Reindex existing comment archives to include this context.
- Remove the indexing character cap and configure embedding input capacity explicitly.
- Group search results by source thread and preserve subreddit filters in every search mode.
- Fit chat evidence and history into provider token budgets, with citations for included passages.
- Require explicit cloud fallback permission and show the selected destination.
- Add `rsi ui`, an installed-wheel demo, GitHub Discussions and a failed-search issue form.
- Remove unsupported graph and analytics promises and unverified comparison claims.

Existing legacy indexes remain readable. Indexing requires a fresh directory or an explicit rebuild.
A rebuild discards the selected index table. Keep the source archive and back up the existing index first.
Comment source references follow exported nesting and fallback links; they do not reconstruct a complete comment graph.
The public fixture checks installation and scoring behavior. It does not establish general search quality.
