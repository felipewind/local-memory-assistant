# Local Memory Assistant

Memória em camadas para um modelo de linguagem pequeno, com cerca de 8 mil tokens de contexto: resumo progressivo, memórias de longo prazo com pgvector, busca híbrida, consolidação e esquecimento.

[![testes](https://github.com/felipewind/local-memory-assistant/actions/workflows/testes.yml/badge.svg)](https://github.com/felipewind/local-memory-assistant/actions/workflows/testes.yml)
[English: README.en.md](README.en.md)

![Animação da página do projeto: um turno, a barra de contexto até o resumo e o consolidador](docs/assets/demo.gif)

Página do projeto: <https://felipewind.github.io/local-memory-assistant/> · Como tudo funciona, com diagramas e medições: [docs/arquitetura.md](docs/arquitetura.md)

## O que ele faz

Um assistente de conversa em Streamlit, com Gemma no LM Studio por padrão, em que a memória é um mecanismo próprio, não um prompt gigante:

- **Memória de curto prazo.** Quando a conversa passa de 70% do contexto disponível, o próprio modelo reescreve um resumo das mensagens antigas. As 6 mais recentes ficam sempre na íntegra, e nenhuma mensagem é apagada.
- **Memória de longo prazo.** O modelo extrai fatos duradouros sobre o usuário (uma frase por fato, com natureza, tipo e importância) e os grava com embedding no PostgreSQL + pgvector.
- **Busca híbrida.** A cada pergunta, as memórias mais próximas por cosseno e as que casam por palavras (full-text em português) são fundidas por RRF, ponderadas por importância e recência e filtradas por um limiar de cosseno medido.
- **Consolidação.** Antes de gravar, cada memória nova é comparada com as parecidas, e o modelo decide entre ADD, UPDATE, SUPERSEDE e NOOP, com barreiras no código contra as decisões erradas dele.
- **Esquecimento.** Acontecimentos de pouca importância vencem, e memórias esquecidas ou substituídas saem da busca. Nada é apagado, e tudo pode ser reativado.
- **Transparência.** "Ver o que foi enviado" mostra o prompt exato de cada turno, e "Pesquisar" mostra como a busca ordenou as memórias, sem gravar nada.
- **Vários usuários**, cada um com suas conversas e memórias, e **vários provedores**: LM Studio, Ollama, OpenAI, Gemini, Groq ou qualquer API compatível com OpenAI.

```mermaid
flowchart TD
    Q(["Pergunta"]) --> PAR
    subgraph PAR["em paralelo"]
        L["load_context<br/>resumo + mensagens recentes"]
        R["retrieve_memories<br/>busca híbrida"]
    end
    PAR --> B["Monta o contexto<br/>dentro do orçamento de tokens"]
    B --> G["Modelo responde em streaming"]
    G --> S[("Grava o turno")]
    S --> M["maintain<br/>resumo + extração + consolidação"]
```

## Rodar em 5 minutos

Você precisa de Docker e de um provedor de modelos: o LM Studio (ou o Ollama) rodando no seu computador, ou uma chave de OpenAI, Gemini ou Groq.

### a) Banco no Docker, app no seu Python

```bash
docker compose up -d                     # PostgreSQL + pgvector

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                     # ajuste o provedor (abaixo)

alembic upgrade head                     # cria as tabelas
streamlit run src/lma/ui/app.py          # http://localhost:8501
```

### b) Tudo no contêiner

```bash
cp .env.example .env                     # opcional; ajuste o provedor (abaixo)
docker compose --profile app up --build  # http://localhost:8501
```

O contêiner aplica as migrações sozinho. Ele não enxerga o `localhost` do seu computador: com LM Studio ou Ollama, aponte as URLs para `host.docker.internal` (veja os blocos abaixo). Provedores de nuvem só precisam da chave.

### O `.env` de cada provedor

Conversa (`CHAT_PROVIDER`) e embeddings (`EMBED_PROVIDER`) são escolhidos à parte. O que ficar de fora vem do perfil do provedor (`src/lma/providers.py`); todas as variáveis estão em [.env.example](.env.example).

```bash
# LM Studio (padrão): Gemma + Qwen3-Embedding, locais
CHAT_PROVIDER=lmstudio
EMBED_PROVIDER=lmstudio
# No contêiner: CHAT_BASE_URL=http://host.docker.internal:1234/v1  (e EMBED_BASE_URL igual)

# Ollama: gemma4:e4b + qwen3-embedding:0.6b
CHAT_PROVIDER=ollama
EMBED_PROVIDER=ollama
# No contêiner: CHAT_BASE_URL=http://host.docker.internal:11434/v1  (e EMBED_BASE_URL igual)

# OpenAI: gpt-5-nano + text-embedding-3-small
CHAT_PROVIDER=openai
EMBED_PROVIDER=openai
OPENAI_API_KEY=sk-...

# Gemini: gemini-3.5-flash-lite + gemini-embedding-2
CHAT_PROVIDER=gemini
EMBED_PROVIDER=gemini
GEMINI_API_KEY=...

# Groq conversa, mas não tem embeddings: o embedding vem de outro provedor
CHAT_PROVIDER=groq
GROQ_API_KEY=...
EMBED_PROVIDER=gemini          # ou lmstudio, ollama, openai
GEMINI_API_KEY=...

# Qualquer API compatível com OpenAI (exemplo: Mistral). CHAT_MODEL e EMBED_MODEL são obrigatórios
CHAT_PROVIDER=openai_compatible
CHAT_BASE_URL=https://api.mistral.ai/v1
CHAT_API_KEY=...
CHAT_MODEL=mistral-small-latest
EMBED_PROVIDER=openai_compatible
EMBED_BASE_URL=https://api.mistral.ai/v1
EMBED_API_KEY=...
EMBED_MODEL=mistral-embed

# Outro exemplo: OpenRouter para a conversa, embeddings locais
CHAT_PROVIDER=openai_compatible
CHAT_BASE_URL=https://openrouter.ai/api/v1
CHAT_API_KEY=...
CHAT_MODEL=google/gemma-3-27b-it
EMBED_PROVIDER=lmstudio
```

Os nomes de modelo dos exemplos de `openai_compatible` são só ilustrativos: use os do catálogo do seu provedor.

### Provedores

| Provedor | Conversa (padrão) | Embedding (padrão) | Limiares (busca / duplicata) | Plano gratuito |
|---|---|---|---|---|
| `lmstudio` | `google/gemma-4-e4b` | `text-embedding-qwen3-embedding-0.6b` | 0,40 / 0,55, **medidos** | local |
| `ollama` | `gemma4:e4b` | `qwen3-embedding:0.6b` | 0,40 / 0,55, estimados (mesmo modelo, outra quantização) | local |
| `openai` | `gpt-5-nano` | `text-embedding-3-small` | 0,30 / 0,50, estimados | não há |
| `gemini` | `gemini-3.5-flash-lite` | `gemini-embedding-2` | 0,55 / 0,75, estimados | sim, com limites; no plano gratuito o Google pode usar os dados |
| `groq` | `openai/gpt-oss-20b` | não tem | não se aplica | sim, com limites por minuto e por dia |
| `openai_compatible` | `CHAT_MODEL` (obrigatório) | `EMBED_MODEL` (obrigatório) | 0,40 / 0,55, valores do Qwen3 como ponto de partida | depende do provedor |

- **Os limiares dependem do modelo de embedding.** Só os do Qwen3 no LM Studio foram medidos; os demais são estimativas. Para medir os do seu provedor, rode `python scripts/calibrar.py` com o `.env` configurado: ele codifica perguntas e memórias fictícias e sugere os dois valores (`MEMORY_MIN_SIMILARITY` e `MEMORY_DEDUP_MIN_SIMILARITY`, que o `.env` sobrescreve). Detalhes em [docs/arquitetura.md](docs/arquitetura.md#como-recalibrar).
- **Ao trocar o modelo de embedding**, as memórias antigas ficam fora da busca até serem reindexadas: use o botão **Reindexar** na página Memórias, ou `python -m lma.reindexar` para todos os usuários. Vetores de modelos diferentes nunca são comparados.
- O banco guarda vetores de 1024 dimensões; o cliente pede `dimensions=1024` aos provedores que aceitam e confere o tamanho.

### LM Studio no Windows, app no WSL

Se o LM Studio roda no Windows e o app no WSL2, o `localhost` do WSL não alcança o Windows. Ligue **Serve on local network** no LM Studio: o app detecta o endereço sozinho (o gateway padrão do WSL, que é o Windows). Para usar outro endereço, defina `CHAT_BASE_URL` e `EMBED_BASE_URL` (ou `LMSTUDIO_BASE_URL`).

### Dados de demonstração

Para ver o app com memórias e uma conversa fictícias, sem expor as suas, use um banco descartável. O script recusa rodar se o banco tiver qualquer usuário além do "Demo".

```bash
docker compose exec db createdb -U lma lma_demo
export DATABASE_URL=postgresql+psycopg://lma:lma@localhost:5432/lma_demo
alembic upgrade head
python scripts/demo.py                   # precisa do provedor de embeddings no ar
streamlit run src/lma/ui/app.py
```

## Estrutura

```
src/lma/
  chat_service.py        orquestra o turno
  context_builder.py     monta o prompt dentro do orçamento de tokens
  llm.py, providers.py   cliente compatível com OpenAI e perfis dos provedores
  prompts.py             prompts do resumo, da extração e do consolidador
  memory/                resumo (working), extração, consolidação, busca, ranking, esquecimento
  db/                    modelos, consultas e sessão (SQLAlchemy + pgvector)
  ui/                    interface Streamlit (conversa e memórias)
  reindexar.py           reindexação das memórias com o modelo de embedding atual
alembic/                 migração do esquema
scripts/                 calibrar.py (limiares) e demo.py (dados fictícios)
tests/                   testes com modelo falso e SQLite em memória, mais integração com Postgres
docs/arquitetura.md      diagramas, invariantes, decisões e medições
```

## Testes

```bash
pytest
```

Os testes não precisam de Docker nem de um servidor de modelos: usam um modelo falso e SQLite em memória. `tests/test_retriever_pg.py` cobre a busca de verdade, num banco `lma_test` do Postgres do compose, e se pula se ele não estiver no ar. O CI (GitHub Actions) roda tudo com Postgres + pgvector, em Python 3.12 e 3.14.

## Roadmap

Etapas 1 a 3 (memória de curto prazo, memória de longo prazo, busca híbrida, consolidação e esquecimento) estão implementadas. A Etapa 4 prevê:

- orquestração do turno em **LangGraph**, a partir das funções que já estão cortadas como nós;
- **recuperação condicional**: buscar memórias só quando a pergunta pede;
- consolidação e extração **fora do caminho da interface**;
- **FastAPI** na frente do serviço;
- um servidor **MCP** para expor a memória a outros clientes.

## Licença

[MIT](LICENSE)
