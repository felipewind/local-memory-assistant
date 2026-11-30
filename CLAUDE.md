# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A learning project: a chat assistant (by default Gemma served by LM Studio, locally; other OpenAI-compatible providers are presets) where memory is its own layered mechanism, designed for small models with little context. Code comments, prompts, UI text and docs are in Brazilian Portuguese — keep new ones in Portuguese.

The work is staged and driven by `.local/PLANO.md` (outside the project's git, listed in `.gitignore`, so it may not exist in a clone), which holds the four stages as checklists, the decisions taken, and the pending adjustments. Read it before starting any stage work, tick items as they are completed, and record there any decision that changes. Finish and validate one stage before starting the next; do not start a stage the user has not asked for.

FastAPI and LangGraph are deliberately deferred to stage 4. Until then Streamlit calls `ChatService` directly, and the turn is plain Python functions split along the lines that will become graph nodes.

## Commands

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                 # venv + pip; uv is not used

docker compose up -d                    # PostgreSQL + pgvector
alembic upgrade head                    # apply migrations

docker compose --profile app up --build # the app in a container too (http://localhost:8501); plain `up -d` still starts only the db

streamlit run src/lma/ui/app.py         # the app

# demo data: with DATABASE_URL pointing at a throwaway database (lma_demo), after `alembic upgrade head`
python scripts/demo.py                  # fictional data, only the user "Demo"; needs the embedding provider up

pytest                                  # all tests
pytest tests/test_chat_service.py::test_no_summary_below_threshold   # one test

python -m lma.reindexar                 # re-embed every user's memories after changing the embedding model
```

CI (`.github/workflows/testes.yml`) runs `pytest` on Python 3.12 and 3.14 with a `pgvector/pgvector:pg17` service, so the `_pg` tests run there too.

No linter or formatter is configured.

Unit tests need neither Docker nor LM Studio: they use a `FakeLLM` (bag-of-words embeddings, `extraction_reply` for calls with `response_format`) and in-memory SQLite (`tests/conftest.py`). The `Vector` column works in SQLite, but the `<=>` operator does not, so `repo.search_memories` computes cosine in Python outside Postgres. `tests/test_retriever_pg.py` covers the real path in a separate `lma_test` database on the compose server and skips itself when Postgres is down. `tests/test_providers.py` covers the provider factory and the real client against `httpx.MockTransport` (the OpenAI SDK now ships `httpx2`; the test imports whichever exists); `tests/test_reindex.py` covers the per-memory embedding model and reindexing. The app itself requires Postgres from stage 2 on. For a real smoke test without touching the user's conversations, create a throwaway database, run `alembic upgrade head` on it via `DATABASE_URL`, and drive the app with Streamlit's `AppTest`.

To exercise summarization without a long conversation, lower the panel's "Resumir acima de (% do contexto disponível)" field (`ChatService.summarize_threshold_override`, a fraction, in memory only, shared by all sessions until restart; `None` = `SUMMARIZE_THRESHOLD` from `.env`). The field must always hold a value: Streamlit disables a `number_input`'s −/+ buttons while it is empty. Or shrink the assumed context window: `CONTEXT_WINDOW_OVERRIDE=2400 streamlit run src/lma/ui/app.py`. Keep it well above `RESPONSE_RESERVE_TOKENS` (1024), which is subtracted from it.

## Environment

- LM Studio runs on Windows; this code runs in WSL2. With default NAT networking `localhost:1234` does not reach it, so `llm.windows_host()` uses the WSL default gateway (only for the `lmstudio` preset). `CHAT_BASE_URL`/`EMBED_BASE_URL`, or the old `LMSTUDIO_BASE_URL`, override this. LM Studio needs "Serve on local network" on.
- Default chat model: the official Gemma 4 E4B (`google/gemma-4-e4b` in LM Studio, `gemma4:e4b` in Ollama), loaded with an 8192-token context.
- Default embedding model: `text-embedding-qwen3-embedding-0.6b` (1024 dimensions, `EMBEDDING_DIM`). Queries carry a task instruction (`Instruct: …\nQuery:`), memories are embedded bare; `llm.embed_input` builds the exact text from the embedding profile's prefixes, and the Qwen3 instruction stays in English (measured against Portuguese and other wordings in `docs/arquitetura.md` (section "Decisões e medições")). The user wants at most Gemma plus one embedding model loaded, to spare the 8 GB GPU; do not introduce a second embedding model.
- Embeddings go through the provider's `/v1/embeddings`. Do not add PyTorch or Sentence Transformers.

## Providers

`providers.py` holds one `ChatProfile` and one `EmbedProfile` per preset — `lmstudio` (default), `ollama`, `openai`, `gemini`, `groq` (chat only: as `EMBED_PROVIDER` it is a `ProviderError`), `openai_compatible` (URL and model required) — and resolves them with `.env` into `ChatConfig`/`EmbedConfig`. `CHAT_PROVIDER` and `EMBED_PROVIDER` are independent; `make_llm(settings)` builds `llm.OpenAICompatClient` with one `OpenAI` client for each. Keys come from `CHAT_API_KEY`/`EMBED_API_KEY` or the provider's own variable (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, which are `Settings` fields so `.env` works). `ChatService` resolves the same configs itself (labels, model name, prefixes, thresholds), so `FakeLLM` still fits the unchanged `LLM` Protocol. Quirks the client handles:

- `max_tokens_param` (`max_completion_tokens` for OpenAI's GPT-5 family and Groq) and `temperature = None` where only the default is accepted (OpenAI, Gemini).
- `structured_output`: `json_schema` sends the caller's `response_format`; `json_object` sends JSON mode plus the schema appended to the system message (Ollama's default); `prompt` only the appended schema. A 400 drops one mode at a time and the mode that worked is kept on the client. Schemas carry `additionalProperties: false` for OpenAI's strict mode.
- Embeddings: `dimensions=1024` only where the profile says (OpenAI, Gemini), Matryoshka models are cut to 1024 if longer, every vector is normalized, and any other length is an `EmbeddingError`. `encoding_format="float"` is explicit (the SDK defaults to base64).
- Context window: `lmstudio` reads `/api/v0/models` (fallback 4096), `ollama` reads `context_length` from `/api/ps` (fallback 8192; the chat page warns when the server's window is smaller than the one used), the rest is fixed at 8192. `CONTEXT_WINDOW_OVERRIDE` still wins.
- Thresholds are per embedding profile (`MEMORY_MIN_SIMILARITY` / `MEMORY_DEDUP_MIN_SIMILARITY` are `float | None`; `None` = profile; `ChatService.min_similarity` / `dedup_min_similarity` resolve them live). Only Qwen3 on LM Studio is measured (0.40/0.55); Ollama reuses those values and OpenAI/Gemini are estimates, flagged `thresholds_measured = False`.
- `python scripts/calibrar.py` (pure maths in `src/lma/calibracao.py`, fictional data in `scripts/calibracao.json`) measures the current `EMBED_PROVIDER` and suggests both thresholds; run it to replace an estimate before setting `thresholds_measured = True`. It needs the embedding server up.

## Architecture

Everything is scoped to a **user** (`users` table: a name, unique case-insensitively, no password). Conversations and memories carry `user_id`; messages and turn contexts belong to a user through their conversation. `ChatService` methods that list, create, extract or retrieve take `user_id` explicitly.

One turn, orchestrated by `ChatService` (`src/lma/chat_service.py`):

1. Read the conversation's owner. Then, in parallel threads (`ThreadPoolExecutor`, one session each): `ChatService.load_context` (the conversation's summary plus the messages not yet covered by it, via `memory.working.load_state`) and `ChatService.retrieve_memories` (`memory.retriever.retrieve`: hybrid search among the owner's active, non-expired memories — the `MEMORY_CANDIDATES` nearest by cosine in pgvector and the `MEMORY_CANDIDATES` with most query words by Postgres full-text search in Portuguese, fused by Reciprocal Rank Fusion and weighted by importance and recency in `memory/ranking.py`). These are the future graph nodes `load_context` / `retrieve_memories`.
2. `retriever.select` marks each candidate's status and keeps, in final-score order, up to `MEMORY_TOP_K` with cosine ≥ `MEMORY_MIN_SIMILARITY`. `context_builder.build_context` — one system message holding system prompt (the conversation's own, or the default) → those memories within `MEMORY_BUDGET_TOKENS` → summary; then recent messages → current question, trimmed to a token budget of context window minus response reserve. Returns a `BuiltContext`; `.messages` is the exact list sent.
3. `stream_reply` streams from the LLM, then persists the user and assistant messages together with a `turn_contexts` row (the snapshot of what was sent: system prompt, summary and sent memories copied; recent history as message ids) and `last_accessed_at` of the sent memories. The UI's "Ver o que foi enviado" dialog rebuilds the prompt from it via `ChatService.get_sent_context`.
4. `maintain` — called separately, after the user has seen the reply — summarizes old messages if the turn crossed the threshold, then, in a separate transaction, runs `memory.extractor.extract_pending` on the messages that left the window. Each extracted memory goes through `memory.consolidator` (ADD / UPDATE / SUPERSEDE / NOOP against stored neighbours with cosine ≥ `MEMORY_DEDUP_MIN_SIMILARITY`).
5. `ChatService.extract_pending_memories(user_id)` — called by the UI on "Nova conversa", synchronously — extracts from every conversation of that user with messages past `extracted_up_to_message_id`, then runs `expire_memories` (SQL only).
6. `ChatService.consolidate_memories(user_id)` — the "Consolidar" button on the memories page — runs the consolidator over the existing active memories, oldest first.

Invariants worth preserving:

- **Messages are never deleted**, except by "Apagar tudo" in Configurações (`ChatService.delete_user_data`), which removes everything of one user but keeps the user, and by deleting a user (trash icon in the user selector, `ChatService.delete_user`), which also removes the user. `conversations.summarized_up_to_message_id` marks how far the summary covers; only later messages are sent to the model.
- **The conversation's owner decides whose memories a turn sees**, not the user selected in the UI. An extracted memory takes the `user_id` of its source conversation.
- **`repo.search_memories` sets `hnsw.iterative_scan = strict_order`** for its transaction: the HNSW index is shared by all users and filters after the graph search, so without it a user with few memories next to one with many gets fewer than k. `test_search_through_hnsw_finds_all_of_a_user_with_few_memories` forces the HNSW path to cover this.
- **`repo.delete_user_data` deletes table by table** rather than relying on `ON DELETE CASCADE`, because SQLite in the tests does not enforce foreign keys.
- **A turn is persisted only if generation finishes**, so history never holds a question without an answer (Gemma's chat template expects strict user/assistant alternation). For the same reason, the kept window after summarizing, and the history after budget trimming, always start on a user message.
- **An empty summary reply leaves state unchanged** rather than dropping messages from the window.
- **Extraction or retrieval failure never breaks a turn.** A failed extraction batch leaves `extracted_up_to_message_id` where it was (retried on the next trigger) and never undoes the summary; a failed retrieval sends the turn without memories and surfaces the error in `TurnInfo.retrieval_error`.
- **Memories, unlike messages, are editable and deletable**, so `turn_contexts.retrieved_memories` copies their text (`[{id, content, score, final}]`) rather than storing ids. Editing a memory's text must re-embed it (`ChatService.update_memory`).
- **Nothing automatic deletes a memory.** Repeated or contradicted ones become `status = superseded` with `superseded_by`; forgotten ones `expired`; all can be reactivated. Every search goes through `repo._searchable` (owner, `active`, `expires_at` not past, `embedding_model` equal to the current one), including the consolidator's neighbours. An UPDATE inserts a new row with the merged text and supersedes the old one, it never rewrites it. `repo.delete_memory` clears `superseded_by` pointers itself, since SQLite does not enforce the self-referencing key.
- **The cosine threshold gates, the final score orders.** Keyword matches and importance/recency only reorder candidates that already passed `MEMORY_MIN_SIMILARITY`; a lower floor for keyword matches was measured and rejected.
- **Extraction is two-phase per batch** (`extractor._plan` then `_write`): every provider call (extraction, embeddings, consolidation decisions, embeddings of merged texts) happens before anything is added to the session, because `extract_pending` returns its error instead of raising and the caller's `session.begin()` would commit half a batch. Memories of the same batch are not each other's neighbours (only identical text is dropped): an earlier version let "largou o Python" supersede "migrou para Go" from the same batch.
- **`last_accessed_at` is set only for memories actually sent, only in a finished turn**, and the update keeps `updated_at` as it was.
- **Every memory records `embedding_model`** (`EmbedConfig.model`, the model name as configured, without the provider; the column has no server default, so every write must name the model; databases from the old migration chain had existing rows filled with `text-embedding-qwen3-embedding-0.6b`). Every write of an embedding — extraction, consolidator UPDATE, `update_memory`, reindexing — writes the current model; vectors of different models are never compared.

Things that are not obvious from any single file:

- **Gemma reasons before answering.** The reasoning arrives as `reasoning_content`, separate from `content`, and counts against `max_tokens` and `usage.completion_tokens`. A tight `max_tokens` therefore yields an empty `content` — this is why `SUMMARY_MAX_TOKENS` and `EXTRACTION_MAX_TOKENS` are 2000 while output length is controlled by the prompt. `response_format` with a JSON Schema works with this Gemma: the JSON arrives in `content`, the reasoning stays apart.
- **`MEMORY_MIN_SIMILARITY` (0.40) is on the Qwen3 scale.** Measured on real memories, the best correct memory scored ≥ 0.47 and greetings or unrelated questions ≤ 0.37, so the threshold does separate them (e5-small, before, gave 0.80–0.88 for everything). Changing the model, the instruction or the memory wording changes the scale: re-measure before retuning (`docs/arquitetura.md` (section "Decisões e medições")).
- **Changing the embedding model means reindexing, not a migration.** Memories of another model drop out of search; the memories page warns and offers "Reindexar" (`ChatService.reindex_memories`), and `python -m lma.reindexar` does every user (`--todas` re-embeds all, e.g. after changing `EMBED_PASSAGE_PREFIX`, which the stored model name does not capture). Batches of 64, the provider call before any write, a failed batch writes nothing, `updated_at` kept. It covers superseded and expired memories too, since they can be reactivated.
- **The extraction prompt's "do not keep" list matters.** Without it Gemma invents memories from trivial exchanges ("2+2? / valeu"). Re-test against the real model after editing `prompts.EXTRACTOR_SYSTEM`.
- **The consolidator does not trust Gemma.** It confused related facts with contradictions and used UPDATE to glue different facts together (on real memories, 29 became 11 in a snowball). `consolidator.decide` turns into ADD an invalid reply, an UPDATE across kinds, and an UPDATE whose text grows beyond `MERGE_MAX_GROWTH` (1.1×) the longer of the two; an UPDATE that returns the stored text becomes NOOP. Re-test `prompts.CONSOLIDATOR_SYSTEM` against the real model after editing it; its examples deliberately differ from the verification case ("usa Python" → "migrou para Go").
- **`MEMORY_DEDUP_MIN_SIMILARITY` (0.55) is memory-vs-memory cosine, a different scale from the query threshold.** Repeats score ≥ 0.79, but contradictions as low as 0.566, so a high threshold would never send a contradiction to the model. Measurements in `docs/arquitetura.md` (section "Decisões e medições").
- **Full-text search uses an expression GIN index** (`to_tsvector('portuguese', content)`, created in migration `0001`, declared in the model with `ddl_if(dialect="postgresql")`): a generated `tsvector` column breaks SQLite. Queries must use `models.memory_document` so the expression matches the index, and replace `&` with `|` in `plainto_tsquery`. Outside Postgres, `repo.search_memories_by_text` counts shared words of 3+ letters in Python.
- **`FakeLLM` routes `response_format` calls by schema name:** `memories` → `extraction_reply`, `consolidation` → `consolidation_reply` (a string, an exception, or a list consumed in order; default ADD).
- **Token accounting.** Gemma's tokenizer is not exposed, so the prompt size comes from the real `usage.prompt_tokens`, and the reply is estimated from its visible text (not `completion_tokens`, since reasoning is not sent back next turn). `ChatService.token_ratio` recalibrates the character-based estimate every turn.
- **The context window is read live** from the server where it can be (LM Studio's native `/api/v0/models`, `loaded_context_length`; Ollama's `/api/ps`), not from configuration, so the summarization threshold follows whatever the model is loaded with.
- `llm.LLM` is a Protocol; anything that talks to the model takes it as a dependency so tests can pass `FakeLLM`.
- Settings read environment variables, which override `.env`. Test fixtures pass every relevant setting explicitly so a shell's exported variables cannot leak in; do the same for new settings.

- **The UI is multipage via `st.navigation`.** `ui/app.py` runs before every page: it checks the database, resolves the session's user (`ui.common.resolve_user`), draws the user selector and injects the shared CSS, then runs the page. The pages are `ui/chat.py` and `ui/memories.py`, sharing `get_service()`, `current_user_id()` and `sidebar_footer()` from `ui/common.py`. `get_service()` stops the page with the message on a `ProviderError`; the footer shows the active chat and embedding provider · model; provider error messages name the provider and URL and add `connection_help`.
- **`ChatService.search_memories` is the turn's retrieval without the turn**: it reuses `retriever.embed_query`/`retriever.search`, `retriever.select` and `context_builder.fit_memories`, writes nothing (not even `last_accessed_at`), and lets provider errors propagate to the "Pesquisar" dialog on the memories page.
- **The current user lives in `st.session_state.user_id`, never in `ChatService`**, which is one instance for every browser session (`st.cache_resource`). It is mirrored in the `?usuario=<id>` query parameter so F5 keeps it; `select_user` re-adds the parameter, which page navigation drops. Switching user clears `st.session_state.current`, and the chat page also reopens a conversation whenever `current` is not among the user's conversations.
- **Per-user vs. global service state:** `last_extractions` is keyed by user; `last_turn` is matched by conversation id; `token_ratio` and `summarize_threshold_override` stay global (they describe the model).
- **`ChatService.search_memories` fuses with `fuse_top = MEMORY_CANDIDATES`** even when it fetches more, so its order and statuses match a turn's; the extra results show as `outside_candidates`.
- **Header and sidebar layout is CSS** in `ui/app.py`: the selector's keyed container (`.st-key-menu_usuario`) is `position: fixed` at the top left, over the sidebar header, with its wrapper set to `display: contents` so it takes no space; when the sidebar is collapsed (`body:has([data-testid="stExpandSidebarButton"])`, since Streamlit 1.67 sets no `aria-expanded`) it moves right of the expand button; the sidebar is a flex column where `.st-key-lista_conversas` takes the remaining height and scrolls, and `.st-key-rodape` is pushed down with `margin-top: auto`. `.streamlit/config.toml` sets `toolbarMode = "viewer"` to drop the "Deploy" button. The delete-user dialog opens after the popover is drawn, from a session flag set by the trash button's callback. `AppTest` does not see CSS, and it reruns the whole script, so it cannot keep a `st.dialog` open across interactions: check layout and dialogs in a browser. "Nova conversa" sets a session flag in its callback and the extraction runs in the page body, under a spinner, before the conversation is created.
- **The memories page header is `position: sticky`** (`ui/memories.py`), on the wrapper of `.st-key-cabecalho_memorias`. Streamlit 1.67 exposes no theme colour variable, so every ancestor up to `.stApp` gets `background-color: inherit` to make it opaque in both themes. In the browser, Streamlit popovers also have `role="dialog"`.
- **The fixed chat layout is CSS** in `ui/chat.py`, targeting the wrapper of the keyed containers (`div:has(> .st-key-chat_scroll)`): Streamlit sizes the keyed container as a flex item, so a height set on it directly is ignored. CSS must be injected with `st.html`; `st.markdown` with `<style>` has no effect in this Streamlit version.

Schema changes go through hand-written Alembic migrations in `alembic/versions/`, kept in step with `src/lma/db/models.py`. `0001_esquema_inicial` is a single revision that replaced the development chain 0001-0008 and calls no model server; a database built by the old chain is brought over by running that chain to its old `0008` and then `alembic stamp --purge head` (`--purge`, because the stored revision no longer exists).

The app also runs in a container (`Dockerfile`, service `app` in `docker-compose.yml` under `profiles: [app]`): the `CMD` runs `alembic upgrade head` and then Streamlit. `DATABASE_URL` comes from the compose file (host `db`); inside the container a local provider needs explicit `CHAT_BASE_URL`/`EMBED_BASE_URL` pointing at `host.docker.internal`, since `windows_host()` makes no sense there.
