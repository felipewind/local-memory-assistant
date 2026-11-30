import math
import re
import zlib
from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from lma.chat_service import ChatService
from lma.config import Settings
from lma.db import repo
from lma.db.models import EMBEDDING_DIM, Base
from lma.llm import Messages, Usage

# O modelo de embedding dos testes: o que as memórias gravam e o que a busca exige.
EMBED_MODEL = "embedding-falso"


def bag_of_words(text: str) -> list[float]:
    """Embedding falso e determinístico: textos com palavras em comum ficam próximos."""
    vector = [0.0] * EMBEDDING_DIM
    for word in re.findall(r"\w+", text.lower()):
        vector[zlib.crc32(word.encode()) % EMBEDDING_DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in vector))
    if not norm:
        vector[0] = norm = 1.0
    return [x / norm for x in vector]


class FakeLLM:
    """Responde com texto fixo e registra tudo o que recebeu.

    Chamadas com response_format vão pelo nome do esquema: a extração de memórias para
    extract_calls (responde extraction_reply), a consolidação para consolidate_calls
    (responde consolidation_reply: um texto, uma exceção ou uma lista consumida em ordem).
    O resumo fica em complete_calls."""

    def __init__(self, context_length: int = 8192, prompt_tokens: int | None = None):
        self._context_length = context_length
        self.prompt_tokens = prompt_tokens  # None → servidor não informa usage
        self.last_usage: Usage | None = None
        self.stream_calls: list[Messages] = []
        self.complete_calls: list[Messages] = []
        self.summary_reply = "RESUMO"
        self.extract_calls: list[Messages] = []
        self.extraction_reply: str | Exception = '{"memories": []}'
        self.consolidate_calls: list[Messages] = []
        self.consolidation_reply: str | Exception | list = '{"action": "ADD", "target": 0, "content": ""}'
        self.embed_calls: list[tuple[list[str], str]] = []
        self.embed_error: Exception | None = None

    def stream(self, messages: Messages) -> Iterator[str]:
        self.stream_calls.append(messages)
        n = len(self.stream_calls)
        yield f"resposta "
        yield str(n)
        self.last_usage = Usage(self.prompt_tokens, 5) if self.prompt_tokens is not None else None

    def complete(
        self, messages: Messages, max_tokens: int | None = None, response_format: dict | None = None
    ) -> str:
        if response_format is not None and response_format["json_schema"]["name"] == "consolidation":
            self.consolidate_calls.append(messages)
            reply = self.consolidation_reply
            if isinstance(reply, list):
                reply = reply.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        if response_format is not None:
            self.extract_calls.append(messages)
            if isinstance(self.extraction_reply, Exception):
                raise self.extraction_reply
            return self.extraction_reply
        self.complete_calls.append(messages)
        return f"{self.summary_reply} {len(self.complete_calls)}" if self.summary_reply else ""

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        self.embed_calls.append((list(texts), kind))
        if self.embed_error is not None:
            raise self.embed_error
        return [bag_of_words(t) for t in texts]

    def context_length(self) -> int:
        return self._context_length


@pytest.fixture
def session_factory():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


@pytest.fixture
def user_id(session_factory) -> int:
    """O usuário dos testes; outros são criados no próprio teste quando precisa."""
    with session_factory.begin() as session:
        return repo.create_user(session, "Ana").id


@pytest.fixture
def settings():
    # Tudo explícito: argumentos têm prioridade sobre variáveis de ambiente do shell.
    return Settings(
        _env_file=None,
        chat_provider="lmstudio",
        chat_base_url="http://lmstudio.test:1234/v1",  # nada é chamado: o LLM é o FakeLLM
        chat_api_key=None,
        chat_model="modelo-falso",
        chat_structured_output=None,
        embed_provider="lmstudio",
        embed_base_url="http://lmstudio.test:1234/v1",
        embed_api_key=None,
        embed_model=EMBED_MODEL,
        embed_query_prefix=None,
        embed_passage_prefix=None,
        embed_send_dimensions=None,
        openai_api_key=None,
        gemini_api_key=None,
        groq_api_key=None,
        lmstudio_base_url=None,
        database_url="sqlite://",
        keep_recent_messages=2,
        response_reserve_tokens=100,
        summarize_threshold=0.5,
        context_window_override=None,
        memory_candidates=10,
        memory_top_k=5,
        memory_min_similarity=0.3,  # escala do embedding falso, não a do Qwen3
        memory_budget_tokens=400,
        memory_importance_weight=0.1,
        memory_recency_half_life_days=90.0,
        memory_recency_floor=0.5,
        memory_dedup_min_similarity=0.6,  # escala do embedding falso
        memory_dedup_neighbors=5,
        memory_forget_max_importance=2,
        memory_episodic_ttl_days=180,
        memory_forget_unused_days=90,
    )


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def service(session_factory, llm, settings):
    return ChatService(session_factory, llm, settings)
