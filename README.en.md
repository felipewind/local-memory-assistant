# Local Memory Assistant

Layered memory for a small language model with about 8k tokens of context: progressive summary, long-term memories in pgvector, hybrid search, consolidation and forgetting.

[![testes](https://github.com/felipewind/local-memory-assistant/actions/workflows/testes.yml/badge.svg)](https://github.com/felipewind/local-memory-assistant/actions/workflows/testes.yml)
[Português: README.md](README.md)

![Animation from the project page: one turn, the context bar up to the summary, and the consolidator](docs/assets/demo.gif)

Project page: <https://felipewind.github.io/local-memory-assistant/>

## What it does

A Streamlit chat assistant (Gemma on LM Studio by default) where memory is its own mechanism instead of one giant prompt:

- **Short-term memory.** When the conversation passes 70% of the available context, the model itself rewrites a summary of the older messages. The 6 most recent stay verbatim, and no message is ever deleted.
- **Long-term memory.** The model extracts durable facts about the user (one sentence per fact, with kind, type and importance) and stores them with embeddings in PostgreSQL + pgvector.
- **Hybrid search.** Each question runs a cosine search (HNSW) and a Portuguese full-text search; the lists are fused with RRF, weighted by importance and recency, and gated by a measured cosine threshold.
- **Consolidation.** Before saving, each new memory is compared with similar ones and the model chooses ADD, UPDATE, SUPERSEDE or NOOP, with guards in code against its wrong decisions.
- **Forgetting.** Minor events expire, and forgotten or superseded memories leave the search. Nothing is deleted, and everything can be reactivated.
- **Multiple users and providers:** LM Studio, Ollama, OpenAI, Gemini, Groq, or any OpenAI-compatible API.

The UI, the prompts and the code comments are in Brazilian Portuguese.

## Run it in 5 minutes

You need Docker and a model provider: LM Studio or Ollama running locally, or an OpenAI, Gemini or Groq key.

```bash
docker compose up -d                     # PostgreSQL + pgvector

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                     # pick the provider (below)

alembic upgrade head
streamlit run src/lma/ui/app.py          # http://localhost:8501
```

Or everything in containers (the app waits for the database and applies the migrations):

```bash
docker compose --profile app up --build
```

Inside the container, `localhost` is not your machine: for LM Studio or Ollama set `CHAT_BASE_URL` and `EMBED_BASE_URL` to `http://host.docker.internal:1234/v1` (LM Studio) or `:11434/v1` (Ollama). Cloud providers only need the key. All variables are documented in [.env.example](.env.example).

Chat and embeddings are chosen separately, for example:

```bash
CHAT_PROVIDER=groq                       # Groq has no embeddings
GROQ_API_KEY=...
EMBED_PROVIDER=gemini
GEMINI_API_KEY=...
```

| Provider | Chat (default) | Embedding (default) | Thresholds (search / duplicate) | Free tier |
|---|---|---|---|---|
| `lmstudio` | `google/gemma-4-e4b` | `text-embedding-qwen3-embedding-0.6b` | 0.40 / 0.55, **measured** | local |
| `ollama` | `gemma4:e4b` | `qwen3-embedding:0.6b` | 0.40 / 0.55, estimated | local |
| `openai` | `gpt-5-nano` | `text-embedding-3-small` | 0.30 / 0.50, estimated | no |
| `gemini` | `gemini-3.5-flash-lite` | `gemini-embedding-2` | 0.55 / 0.75, estimated | yes, with limits (data may be used by Google) |
| `groq` | `openai/gpt-oss-20b` | none | n/a | yes, with rate limits |
| `openai_compatible` | `CHAT_MODEL` (required) | `EMBED_MODEL` (required) | 0.40 / 0.55 (Qwen3 values as a starting point) | depends |

Cosine thresholds depend on the embedding model. Only Qwen3 on LM Studio was measured; for another provider run `python scripts/calibrar.py` and put the suggested values in `.env`. After changing the embedding model, reindex the memories (the **Reindexar** button on the Memórias page, or `python -m lma.reindexar`).

If LM Studio runs on Windows and the app on WSL2, turn on **Serve on local network** in LM Studio; the app finds the Windows host through the WSL default gateway.

To try the app with fictional data, create a throwaway database and run `python scripts/demo.py` (it refuses to run if the database has any user other than "Demo"):

```bash
docker compose exec db createdb -U lma lma_demo
export DATABASE_URL=postgresql+psycopg://lma:lma@localhost:5432/lma_demo
alembic upgrade head && python scripts/demo.py
```

## How it works

Diagrams (turn, memory lifecycle, hybrid search, forgetting, schema), invariants and the measurements behind every threshold are in [docs/arquitetura.md](docs/arquitetura.md). That document is in Portuguese.

## Tests

`pytest`. The tests need neither Docker nor a model server (fake model, in-memory SQLite); the real Postgres search path runs in CI against Postgres + pgvector.

## Roadmap

Stages 1 to 3 are done. Stage 4: LangGraph orchestration, conditional retrieval, consolidation outside the UI path, FastAPI and an MCP server.

## License

[MIT](LICENSE)
