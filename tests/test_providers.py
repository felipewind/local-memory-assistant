"""Provedores: a fábrica (perfis + .env) e o cliente, com as chamadas HTTP simuladas."""

import io
import json

import pytest

try:  # o SDK da OpenAI passou a usar o httpx2; versões anteriores usam o httpx
    import httpx2 as httpx
except ImportError:
    import httpx

from lma import llm as llm_module
from lma import providers
from lma.config import Settings
from lma.db.models import EMBEDDING_DIM
from lma.llm import EmbeddingError
from lma.providers import ProviderError

# Tudo explícito, como em conftest.settings: o shell não pode vazar para os testes.
BASE = dict(
    chat_provider="lmstudio",
    chat_base_url=None,
    chat_api_key=None,
    chat_model=None,
    chat_structured_output=None,
    embed_provider="lmstudio",
    embed_base_url=None,
    embed_api_key=None,
    embed_model=None,
    embed_query_prefix=None,
    embed_passage_prefix=None,
    embed_send_dimensions=None,
    openai_api_key=None,
    gemini_api_key=None,
    groq_api_key=None,
    lmstudio_base_url=None,
    memory_min_similarity=None,
    memory_dedup_min_similarity=None,
)


def make_settings(*, omit: tuple[str, ...] = (), **overrides) -> Settings:
    fields = {k: v for k, v in {**BASE, **overrides}.items() if k not in omit}
    return Settings(_env_file=None, **fields)


@pytest.fixture(autouse=True)
def fake_windows_host(monkeypatch):
    """windows_host lê a rota padrão da máquina; aqui devolve um IP fixo e conta as chamadas."""
    calls = []

    def host():
        calls.append(1)
        return "10.0.0.1"

    monkeypatch.setattr(providers, "windows_host", host)
    return calls


# ---- fábrica --------------------------------------------------------------------
@pytest.mark.parametrize(
    "provider, url, model, key_field",
    [
        ("ollama", "http://localhost:11434/v1", "gemma4:e4b", None),
        ("openai", "https://api.openai.com/v1", "gpt-5-nano", "openai_api_key"),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.5-flash-lite", "gemini_api_key"),
        ("groq", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b", "groq_api_key"),
    ],
)
def test_chat_presets(provider, url, model, key_field, fake_windows_host):
    keys = {key_field: "chave"} if key_field else {}
    chat = providers.chat_config(make_settings(chat_provider=provider, **keys))
    assert (chat.base_url, chat.model) == (url, model)
    assert chat.api_key == ("chave" if key_field else None)
    assert fake_windows_host == []


def test_lmstudio_defaults_to_the_official_gemma_on_the_windows_host(fake_windows_host):
    chat = providers.chat_config(make_settings())
    embed = providers.embed_config(make_settings())
    assert chat.model == "google/gemma-4-e4b"
    assert chat.base_url == embed.base_url == "http://10.0.0.1:1234/v1"
    assert embed.model == "text-embedding-qwen3-embedding-0.6b"
    assert len(fake_windows_host) == 2


def test_lmstudio_base_url_is_still_accepted_and_skips_the_detection(fake_windows_host):
    settings = make_settings(lmstudio_base_url="http://localhost:1234/v1")
    assert providers.chat_config(settings).base_url == "http://localhost:1234/v1"
    assert providers.embed_config(settings).base_url == "http://localhost:1234/v1"
    # CHAT_BASE_URL tem prioridade sobre o nome antigo.
    settings = make_settings(lmstudio_base_url="http://a:1234/v1", chat_base_url="http://b:1234/v1")
    assert providers.chat_config(settings).base_url == "http://b:1234/v1"
    assert fake_windows_host == []


@pytest.mark.parametrize(
    "provider, variable, field",
    [("openai", "OPENAI_API_KEY", "openai_api_key"), ("gemini", "GEMINI_API_KEY", "gemini_api_key"),
     ("groq", "GROQ_API_KEY", "groq_api_key")],
)
def test_key_comes_from_the_provider_variable(monkeypatch, provider, variable, field):
    monkeypatch.setenv(variable, "do-ambiente")
    settings = make_settings(chat_provider=provider, omit=(field,))
    assert providers.chat_config(settings).api_key == "do-ambiente"
    # CHAT_API_KEY vence a variável do provedor.
    settings = make_settings(chat_provider=provider, chat_api_key="explicita", omit=(field,))
    assert providers.chat_config(settings).api_key == "explicita"


def test_missing_key_is_a_clear_error():
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        providers.chat_config(make_settings(chat_provider="gemini"))
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        providers.embed_config(make_settings(embed_provider="openai"))


def test_groq_cannot_embed():
    with pytest.raises(ProviderError, match="Groq não tem modelos de embedding"):
        providers.embed_config(make_settings(embed_provider="groq", groq_api_key="k"))


def test_unknown_provider():
    with pytest.raises(ProviderError, match="CHAT_PROVIDER='anthropic' não existe"):
        providers.chat_config(make_settings(chat_provider="anthropic"))


def test_openai_compatible_needs_url_and_model():
    with pytest.raises(ProviderError, match="CHAT_BASE_URL"):
        providers.chat_config(make_settings(chat_provider="openai_compatible", chat_model="m"))
    with pytest.raises(ProviderError, match="CHAT_MODEL"):
        providers.chat_config(make_settings(chat_provider="openai_compatible", chat_base_url="http://x/v1"))
    with pytest.raises(ProviderError, match="EMBED_MODEL"):
        providers.embed_config(make_settings(embed_provider="openai_compatible", embed_base_url="http://x/v1"))
    chat = providers.chat_config(
        make_settings(chat_provider="openai_compatible", chat_base_url="https://api.mistral.ai/v1",
                      chat_model="mistral-small-latest", chat_api_key="k", chat_structured_output="json_object")
    )
    assert (chat.base_url, chat.model, chat.api_key, chat.structured_output) == (
        "https://api.mistral.ai/v1", "mistral-small-latest", "k", "json_object"
    )


def test_thresholds_come_from_the_profile_unless_set():
    lmstudio = providers.embed_config(make_settings())
    assert (lmstudio.min_similarity, lmstudio.dedup_min_similarity, lmstudio.thresholds_measured) == (0.40, 0.55, True)
    ollama = providers.embed_config(make_settings(embed_provider="ollama"))
    assert (ollama.min_similarity, ollama.thresholds_measured) == (0.40, False)
    assert "estimado" in ollama.thresholds_note
    gemini = providers.embed_config(make_settings(embed_provider="gemini", gemini_api_key="k"))
    assert not gemini.thresholds_measured and "estimado" in gemini.thresholds_note
    custom = providers.embed_config(make_settings(memory_min_similarity=0.33))
    assert (custom.min_similarity, custom.dedup_min_similarity, custom.thresholds_measured) == (0.33, 0.55, False)


def test_service_follows_the_profile_and_the_override(session_factory, llm):
    from lma.chat_service import ChatService

    service = ChatService(session_factory, llm, make_settings(embed_provider="openai", openai_api_key="k"))
    assert (service.min_similarity, service.dedup_min_similarity) == (0.30, 0.50)
    assert service.embedding_model == "text-embedding-3-small"
    service.settings.memory_min_similarity = 0.2
    assert service.min_similarity == 0.2


# ---- cliente (HTTP simulado) ---------------------------------------------------------
class FakeServer:
    """Responde como a API compatível com OpenAI e guarda o corpo de cada requisição."""

    def __init__(self, dim: int = EMBEDDING_DIM, reject: tuple[str, ...] = ()):
        self.dim = dim
        self.reject = reject  # modos de response_format que respondem 400
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, request):
        body = json.loads(request.content or b"{}")
        self.requests.append((request.url.path, body))
        if request.url.path.endswith("/embeddings"):
            data = [
                {"object": "embedding", "index": i, "embedding": [1.0] + [0.0] * (self.dim - 1)}
                for i, _ in enumerate(body["input"])
            ]
            return httpx.Response(
                200, json={"object": "list", "data": data, "model": body["model"],
                           "usage": {"prompt_tokens": 1, "total_tokens": 1}}
            )
        mode = body["response_format"]["type"] if "response_format" in body else "prompt"
        if mode in self.reject:
            return httpx.Response(400, json={"error": {"message": f"{mode} não suportado", "type": "invalid_request_error"}})
        return httpx.Response(
            200,
            json={
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": '{"memories": []}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )

    def bodies(self, suffix: str) -> list[dict]:
        return [body for path, body in self.requests if path.endswith(suffix)]


def client(server: FakeServer, **overrides):
    return providers.make_llm(
        make_settings(**overrides), http_client=httpx.Client(transport=httpx.MockTransport(server))
    )


SCHEMA_FORMAT = {"type": "json_schema", "json_schema": {"name": "memories", "strict": True,
                                                        "schema": {"type": "object"}}}
MESSAGES = [{"role": "system", "content": "Extraia."}, {"role": "user", "content": "oi"}]


def test_dimensions_only_where_the_profile_sends_them():
    server = FakeServer()
    client(server).embed(["a"], "passage")
    client(server, embed_provider="openai", openai_api_key="k").embed(["a"], "passage")
    client(server, embed_send_dimensions=True).embed(["a"], "passage")
    lmstudio, openai_, forced = server.bodies("/embeddings")
    assert "dimensions" not in lmstudio
    assert openai_["dimensions"] == forced["dimensions"] == EMBEDDING_DIM


def test_openai_uses_max_completion_tokens_and_no_temperature():
    server = FakeServer()
    client(server, chat_provider="openai", openai_api_key="k").complete(MESSAGES, max_tokens=2000)
    client(server).complete(MESSAGES, max_tokens=2000)
    openai_, lmstudio = server.bodies("/chat/completions")
    assert openai_["max_completion_tokens"] == 2000
    assert "max_tokens" not in openai_ and "temperature" not in openai_
    assert (lmstudio["max_tokens"], lmstudio["temperature"]) == (2000, 0.2)


def test_json_schema_falls_back_to_json_object_after_a_400_and_remembers():
    server = FakeServer(reject=("json_schema",))
    llm = client(server)
    assert llm.complete(MESSAGES, max_tokens=10, response_format=SCHEMA_FORMAT) == '{"memories": []}'
    first, second = server.bodies("/chat/completions")
    assert first["response_format"]["type"] == "json_schema"
    assert second["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in second["messages"][0]["content"]  # o esquema foi para o system
    assert llm.structured_output == "json_object"
    llm.complete(MESSAGES, max_tokens=10, response_format=SCHEMA_FORMAT)
    assert len(server.bodies("/chat/completions")) == 3  # direto no modo que funcionou


def test_prompt_mode_sends_no_response_format():
    server = FakeServer()
    client(server, chat_structured_output="prompt").complete(MESSAGES, response_format=SCHEMA_FORMAT)
    [body] = server.bodies("/chat/completions")
    assert "response_format" not in body and "JSON Schema" in body["messages"][0]["content"]


def test_a_400_in_every_mode_raises_and_keeps_the_mode():
    import openai

    llm = client(FakeServer(reject=("json_schema", "json_object", "prompt")))
    with pytest.raises(openai.BadRequestError):
        llm.complete(MESSAGES, response_format=SCHEMA_FORMAT)
    assert llm.structured_output == "json_schema"


def test_prefixes_by_profile():
    server = FakeServer()
    qwen = client(server)
    qwen.embed(["onde moro?"], "query")
    qwen.embed(["O usuário mora em Curitiba."], "passage")
    gemini = client(server, embed_provider="gemini", gemini_api_key="k")
    gemini.embed(["onde moro?"], "query")
    gemini.embed(["O usuário mora em Curitiba."], "passage")
    client(server, embed_query_prefix="").embed(["onde moro?"], "query")
    inputs = [body["input"][0] for body in server.bodies("/embeddings")]
    assert inputs == [
        f"{providers.QWEN3_QUERY_PREFIX}onde moro?",
        "O usuário mora em Curitiba.",
        "task: search result | query: onde moro?",
        "title: none | text: O usuário mora em Curitiba.",
        "onde moro?",
    ]


def test_vector_of_the_wrong_size_is_an_error():
    with pytest.raises(EmbeddingError, match="768 dimensões"):
        client(FakeServer(dim=768)).embed(["a"], "passage")


def test_larger_vector_of_a_matryoshka_model_is_cut_and_normalized():
    server = FakeServer(dim=3072)
    [vector] = client(server, embed_provider="gemini", gemini_api_key="k").embed(["a"], "passage")
    assert len(vector) == EMBEDDING_DIM and sum(x * x for x in vector) == pytest.approx(1.0)


# ---- janela de contexto ---------------------------------------------------------------
def fake_urlopen(monkeypatch, payloads: dict[str, dict]):
    opened = []

    def urlopen(url, timeout=None):
        opened.append(url)
        for suffix, payload in payloads.items():
            if url.endswith(suffix):
                return io.BytesIO(json.dumps(payload).encode())
        raise OSError("sem servidor")

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", urlopen)
    return opened


def test_ollama_reads_the_context_of_the_loaded_model(monkeypatch):
    opened = fake_urlopen(monkeypatch, {"/api/ps": {"models": [
        {"name": "qwen3-embedding:0.6b", "model": "qwen3-embedding:0.6b", "context_length": 32768},
        {"name": "gemma4:e4b", "model": "gemma4:e4b", "context_length": 4096},
    ]}})
    llm = client(FakeServer(), chat_provider="ollama")
    assert llm.context_length() == 4096
    assert opened == ["http://localhost:11434/api/ps"]


def test_ollama_without_the_model_loaded_assumes_8192(monkeypatch):
    fake_urlopen(monkeypatch, {"/api/ps": {"models": []}})
    llm = client(FakeServer(), chat_provider="ollama")
    assert llm.server_context_length() is None and llm.context_length() == 8192


def test_lmstudio_reads_the_native_api(monkeypatch):
    fake_urlopen(monkeypatch, {"/api/v0/models": {"data": [
        {"id": "google/gemma-4-e4b", "loaded_context_length": 8192, "max_context_length": 131072},
    ]}})
    assert client(FakeServer()).context_length() == 8192


def test_cloud_providers_use_a_fixed_window(monkeypatch):
    opened = fake_urlopen(monkeypatch, {})
    assert client(FakeServer(), chat_provider="groq", groq_api_key="k").context_length() == 8192
    assert opened == []
