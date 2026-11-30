"""Perfis dos provedores de modelos e a fábrica do cliente.

Conversa (CHAT_PROVIDER) e embeddings (EMBED_PROVIDER) são escolhidos à parte: dá para
conversar com o Gemini e codificar as memórias no LM Studio. Todos falam a API compatível
com OpenAI; o perfil guarda o que muda de um para outro (URL, chave, modelo padrão e as
particularidades da API). Os campos do .env sobrescrevem o perfil.
"""

from dataclasses import dataclass

from lma.config import Settings
from lma.llm import OpenAICompatClient, windows_host


class ProviderError(ValueError):
    """Configuração de provedor que não dá para usar; a mensagem diz o que corrigir."""


# A instrução da pergunta do Qwen3-Embedding, em inglês como no treino do modelo; as memórias
# vão sem nada. A sondagem de 15/11/2026 (docs/arquitetura.md, "Decisões e medições") mediu esta redação
# contra outras e contra nenhuma.
QWEN3_TASK = "Given a user's message, retrieve facts about the user that help answer it"
QWEN3_QUERY_PREFIX = f"Instruct: {QWEN3_TASK}\nQuery:"


@dataclass(frozen=True)
class ChatProfile:
    label: str
    base_url: str | None  # None → obrigatório no .env (ou calculado, no lmstudio)
    api_key_setting: str | None  # campo de Settings com a chave padrão (OPENAI_API_KEY…)
    default_model: str | None
    max_tokens_param: str = "max_tokens"  # a família GPT-5 da OpenAI pede max_completion_tokens
    temperature: float | None = 0.2  # None → não envia (o modelo só aceita o padrão)
    structured_output: str = "json_schema"  # json_schema | json_object | prompt
    context_source: str = "fixed"  # lmstudio | ollama | fixed


@dataclass(frozen=True)
class EmbedProfile:
    label: str
    base_url: str | None
    api_key_setting: str | None
    default_model: str | None
    send_dimensions: bool = False  # manda dimensions=EMBEDDING_DIM
    matryoshka: bool = False  # vetor maior pode ser cortado em EMBEDDING_DIM
    query_prefix: str = ""
    passage_prefix: str = ""
    # Limiares de cosseno na escala deste modelo (MEMORY_MIN_SIMILARITY e
    # MEMORY_DEDUP_MIN_SIMILARITY no .env os sobrescrevem).
    min_similarity: float = 0.40
    dedup_min_similarity: float = 0.55
    thresholds_measured: bool = False  # False = estimativa, a calibrar
    thresholds_note: str = ""


LMSTUDIO_URL = "http://{host}:1234/v1"  # o host vem de windows_host() se não houver URL

CHAT_PROFILES: dict[str, ChatProfile] = {
    "lmstudio": ChatProfile("LM Studio", None, None, "google/gemma-4-e4b", context_source="lmstudio"),
    # O Ollama documenta só o modo JSON no response_format.
    "ollama": ChatProfile(
        "Ollama", "http://localhost:11434/v1", None, "gemma4:e4b",
        structured_output="json_object", context_source="ollama",
    ),
    "openai": ChatProfile(
        "OpenAI", "https://api.openai.com/v1", "openai_api_key", "gpt-5-nano",
        max_tokens_param="max_completion_tokens", temperature=None,
    ),
    # Nos Gemini 3 o Google recomenda não mexer na temperatura.
    "gemini": ChatProfile(
        "Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini_api_key",
        "gemini-3.5-flash-lite", temperature=None,
    ),
    "groq": ChatProfile(
        "Groq", "https://api.groq.com/openai/v1", "groq_api_key", "openai/gpt-oss-20b",
        max_tokens_param="max_completion_tokens",
    ),
    "openai_compatible": ChatProfile("Compatível com OpenAI", None, None, None),
}

ESTIMATED = "estimado: a calibrar (MEMORY_MIN_SIMILARITY / MEMORY_DEDUP_MIN_SIMILARITY no .env)"

EMBED_PROFILES: dict[str, EmbedProfile] = {
    "lmstudio": EmbedProfile(
        "LM Studio", None, None, "text-embedding-qwen3-embedding-0.6b",
        query_prefix=QWEN3_QUERY_PREFIX, min_similarity=0.40, dedup_min_similarity=0.55,
        thresholds_measured=True, thresholds_note="medido em memórias reais (docs/arquitetura.md, Decisões e medições)",
    ),
    "ollama": EmbedProfile(
        "Ollama", "http://localhost:11434/v1", None, "qwen3-embedding:0.6b",
        query_prefix=QWEN3_QUERY_PREFIX, min_similarity=0.40, dedup_min_similarity=0.55,
        thresholds_note="estimado: mesmo modelo do LM Studio, outra quantização",
    ),
    # 1536 dimensões nativas; o parâmetro dimensions corta para 1024.
    "openai": EmbedProfile(
        "OpenAI", "https://api.openai.com/v1", "openai_api_key", "text-embedding-3-small",
        send_dimensions=True, matryoshka=True, min_similarity=0.30, dedup_min_similarity=0.50,
        thresholds_note=ESTIMATED,
    ),
    # A tarefa vai no próprio texto (o gemini-embedding-2 não aceita task_type). 3072
    # dimensões nativas, treinado para ser cortado: se a API compatível ignorar dimensions,
    # o cliente corta e normaliza.
    "gemini": EmbedProfile(
        "Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini_api_key",
        "gemini-embedding-2", send_dimensions=True, matryoshka=True,
        query_prefix="task: search result | query: ", passage_prefix="title: none | text: ",
        min_similarity=0.55, dedup_min_similarity=0.75, thresholds_note=ESTIMATED,
    ),
    "openai_compatible": EmbedProfile(
        "Compatível com OpenAI", None, None, None, thresholds_note=ESTIMATED + "; valores do Qwen3"
    ),
}

STRUCTURED_OUTPUTS = ("json_schema", "json_object", "prompt")


@dataclass(frozen=True)
class ChatConfig:
    """O provedor de conversa já resolvido: perfil + .env."""

    provider: str
    label: str
    base_url: str
    api_key: str | None
    model: str
    max_tokens_param: str
    temperature: float | None
    structured_output: str
    context_source: str

    def describe(self) -> str:
        return f"{self.label} · {self.model}"


@dataclass(frozen=True)
class EmbedConfig:
    """O provedor de embeddings já resolvido. model é o que cada memória grava em
    embedding_model: o nome do modelo como configurado, sem o provedor."""

    provider: str
    label: str
    base_url: str
    api_key: str | None
    model: str
    send_dimensions: bool
    matryoshka: bool
    query_prefix: str
    passage_prefix: str
    min_similarity: float
    dedup_min_similarity: float
    thresholds_measured: bool
    thresholds_note: str

    def describe(self) -> str:
        return f"{self.label} · {self.model}"


def _profile(profiles: dict, name: str, variable: str):
    if name == "groq" and variable == "EMBED_PROVIDER":
        raise ProviderError(
            "O Groq não tem modelos de embedding. Use em EMBED_PROVIDER: "
            + ", ".join(p for p in EMBED_PROFILES)
            + "."
        )
    if name not in profiles:
        raise ProviderError(f"{variable}={name!r} não existe. Opções: {', '.join(profiles)}.")
    return profiles[name]


def _base_url(name: str, profile, explicit: str | None, settings: Settings, variable: str) -> str:
    if explicit:
        return explicit
    if name == "lmstudio":
        return settings.lmstudio_base_url or LMSTUDIO_URL.format(host=windows_host())
    if profile.base_url is None:
        raise ProviderError(f"{variable} é obrigatório com o provedor {name}.")
    return profile.base_url


def _api_key(name: str, profile, explicit: str | None, settings: Settings, variable: str) -> str | None:
    if explicit:
        return explicit
    if profile.api_key_setting is None:
        return None  # servidor local ou compatível sem chave
    key = getattr(settings, profile.api_key_setting)
    if not key:
        raise ProviderError(
            f"O provedor {name} pede uma chave: defina {profile.api_key_setting.upper()} (ou {variable})."
        )
    return key


def _model(name: str, profile, explicit: str | None, variable: str) -> str:
    model = explicit or profile.default_model
    if not model:
        raise ProviderError(f"{variable} é obrigatório com o provedor {name}.")
    return model


def chat_config(settings: Settings) -> ChatConfig:
    name = settings.chat_provider
    profile: ChatProfile = _profile(CHAT_PROFILES, name, "CHAT_PROVIDER")
    structured = settings.chat_structured_output or profile.structured_output
    if structured not in STRUCTURED_OUTPUTS:
        raise ProviderError(
            f"CHAT_STRUCTURED_OUTPUT={structured!r} não existe. Opções: {', '.join(STRUCTURED_OUTPUTS)}."
        )
    return ChatConfig(
        provider=name,
        label=profile.label,
        base_url=_base_url(name, profile, settings.chat_base_url, settings, "CHAT_BASE_URL"),
        api_key=_api_key(name, profile, settings.chat_api_key, settings, "CHAT_API_KEY"),
        model=_model(name, profile, settings.chat_model, "CHAT_MODEL"),
        max_tokens_param=profile.max_tokens_param,
        temperature=profile.temperature,
        structured_output=structured,
        context_source=profile.context_source,
    )


def embed_config(settings: Settings) -> EmbedConfig:
    name = settings.embed_provider
    profile: EmbedProfile = _profile(EMBED_PROFILES, name, "EMBED_PROVIDER")

    def pick(value, default):
        return default if value is None else value

    overridden = settings.memory_min_similarity is not None or settings.memory_dedup_min_similarity is not None
    return EmbedConfig(
        provider=name,
        label=profile.label,
        base_url=_base_url(name, profile, settings.embed_base_url, settings, "EMBED_BASE_URL"),
        api_key=_api_key(name, profile, settings.embed_api_key, settings, "EMBED_API_KEY"),
        model=_model(name, profile, settings.embed_model, "EMBED_MODEL"),
        send_dimensions=pick(settings.embed_send_dimensions, profile.send_dimensions),
        matryoshka=profile.matryoshka,
        query_prefix=pick(settings.embed_query_prefix, profile.query_prefix),
        passage_prefix=pick(settings.embed_passage_prefix, profile.passage_prefix),
        min_similarity=pick(settings.memory_min_similarity, profile.min_similarity),
        dedup_min_similarity=pick(settings.memory_dedup_min_similarity, profile.dedup_min_similarity),
        thresholds_measured=profile.thresholds_measured and not overridden,
        thresholds_note="definidos no .env" if overridden else profile.thresholds_note,
    )


def make_llm(settings: Settings, http_client=None) -> OpenAICompatClient:
    """O cliente dos dois provedores configurados. ProviderError se faltar algo."""
    return OpenAICompatClient(chat_config(settings), embed_config(settings), http_client=http_client)
