from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Provedores (providers.py): lmstudio, ollama, openai, gemini, groq (só conversa) ou
    # openai_compatible. Conversa e embeddings são independentes. Os campos None vêm do
    # perfil do provedor.
    chat_provider: str = "lmstudio"
    chat_base_url: str | None = None
    chat_api_key: str | None = None  # None → a variável padrão do provedor (abaixo)
    chat_model: str | None = None
    chat_structured_output: str | None = None  # json_schema | json_object | prompt
    embed_provider: str = "lmstudio"
    embed_base_url: str | None = None
    embed_api_key: str | None = None
    embed_model: str | None = None
    embed_query_prefix: str | None = None  # texto antes da pergunta; "" = nenhum
    embed_passage_prefix: str | None = None  # texto antes da memória; mudar exige reindexar
    embed_send_dimensions: bool | None = None  # manda dimensions=EMBEDDING_DIM na chamada
    # Chaves com o nome que cada provedor documenta.
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    # Nome antigo da URL do LM Studio, ainda aceito; None → gateway do WSL (host Windows).
    lmstudio_base_url: str | None = None
    database_url: str = "postgresql+psycopg://lma:lma@localhost:5432/lma"

    summarize_threshold: float = 0.7
    keep_recent_messages: int = 6
    response_reserve_tokens: int = 1024
    context_window_override: int | None = None
    # Teto de tokens das chamadas de resumo e de extração. O raciocínio conta nele: o Gemma
    # cabe em 2000, mas modelos que raciocinam mais (gpt-5-nano, ~3300) devolvem content vazio.
    # Subir exige janela maior (CONTEXT_WINDOW_OVERRIDE), pois o extrator a desconta do lote.
    summary_max_tokens: int = 2000
    extraction_max_tokens: int = 2000

    # Memória de longo prazo.
    memory_candidates: int = 10  # buscadas em cada lista (embedding e palavras) antes da fusão
    memory_top_k: int = 5  # no máximo quantas vão ao prompt
    # Similaridade de cosseno mínima para entrar no prompt. None → a do perfil de embedding
    # (providers.py). Com o Qwen3-Embedding no LM Studio, a melhor memória certa ficou sempre
    # acima de 0,47 e saudações ou perguntas alheias abaixo de 0,37: o perfil usa 0,40.
    memory_min_similarity: float | None = None
    memory_budget_tokens: int = 400  # espaço da seção de memórias no prompt
    # Ordem das candidatas (memory/ranking.py): fusão × importância × recência.
    memory_importance_weight: float = 0.1  # por ponto de importância acima ou abaixo de 3
    memory_recency_half_life_days: float = 90.0  # desde o último envio (ou a criação)
    memory_recency_floor: float = 0.5  # a recência nunca reduz a ordem a menos disto
    # Deduplicação (memory/consolidator.py): guardadas com cosseno ≥ isto vão ao modelo junto
    # com a memória nova. None → a do perfil. Memória contra memória, sem instrução: com o
    # Qwen3 as repetições ficaram ≥ 0,79, mas as contradições desceram a 0,57 ("usa Python" ×
    # "migrou para Go"); o perfil usa 0,55.
    memory_dedup_min_similarity: float | None = None
    memory_dedup_neighbors: int = 5
    # Esquecimento (memory/forgetting.py): nada é apagado, só sai da busca.
    memory_forget_max_importance: int = 2  # "pouca importância": até este valor
    memory_episodic_ttl_days: float = 180  # validade de uma episódica de pouca importância
    memory_forget_unused_days: float = 90  # de pouca importância e sem envio há este tempo


@lru_cache
def get_settings() -> Settings:
    return Settings()
