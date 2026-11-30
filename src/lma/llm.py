"""Acesso aos modelos pela API compatível com OpenAI (LM Studio, Ollama, OpenAI, Gemini,
Groq ou outro servidor compatível). Os perfis de cada provedor ficam em providers.py."""

from __future__ import annotations

import json
import math
import re
import socket
import struct
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import openai
from openai import OpenAI

from lma.db.models import EMBEDDING_DIM

if TYPE_CHECKING:
    from lma.providers import ChatConfig, EmbedConfig

Messages = list[dict[str, str]]
EmbedKind = Literal["query", "passage"]

# Janela usada quando o servidor não informa a sua. No LM Studio fica a de antes (4096,
# conservadora); no Ollama e nos provedores de nuvem, 8192.
FALLBACK_CONTEXT_LENGTH = 4096
DEFAULT_CONTEXT_LENGTH = 8192

# Do mais ao menos restrito. Um provedor que recusa um modo (400) desce para o seguinte.
STRUCTURED_MODES = ("json_schema", "json_object", "prompt")
SCHEMA_INSTRUCTION = "\n\nResponda somente com um objeto JSON válido que siga este JSON Schema:\n{schema}"


class EmbeddingError(RuntimeError):
    """O provedor de embeddings devolveu algo que o banco não pode guardar."""


def embed_input(text: str, kind: EmbedKind, config: EmbedConfig) -> str:
    """O texto exatamente como vai para o modelo de embeddings: o prefixo do perfil
    (providers.py) para a pergunta ou para a memória, e o texto."""
    return (config.query_prefix if kind == "query" else config.passage_prefix) + text


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLM(Protocol):
    """O que o restante do sistema precisa de um modelo; os testes usam um falso."""

    last_usage: Usage | None

    def stream(self, messages: Messages) -> Iterator[str]: ...

    def complete(
        self, messages: Messages, max_tokens: int | None = None, response_format: dict | None = None
    ) -> str: ...

    def embed(self, texts: list[str], kind: EmbedKind) -> list[list[float]]: ...

    def context_length(self) -> int: ...


def windows_host() -> str:
    """No WSL, o Windows (onde o LM Studio roda) é o gateway padrão."""
    try:
        with open("/proc/net/route") as f:
            for line in f.readlines()[1:]:
                fields = line.split()
                if fields[1] == "00000000":  # rota padrão
                    return socket.inet_ntoa(struct.pack("<L", int(fields[2], 16)))
    except OSError:
        pass
    return "localhost"


def with_schema(messages: Messages, response_format: dict) -> Messages:
    """Cópia das mensagens com o esquema anexado ao system, para os modos sem json_schema."""
    schema = (response_format.get("json_schema") or {}).get("schema", {})
    note = SCHEMA_INSTRUCTION.format(schema=json.dumps(schema, ensure_ascii=False))
    if messages and messages[0].get("role") == "system":
        return [{**messages[0], "content": messages[0]["content"] + note}, *messages[1:]]
    return [{"role": "system", "content": note.strip()}, *messages]


def structured_request(mode: str, messages: Messages, response_format: dict) -> dict:
    """Os argumentos que pedem JSON no modo dado."""
    if mode == "json_schema":
        return {"messages": messages, "response_format": response_format}
    if mode == "json_object":
        return {"messages": with_schema(messages, response_format), "response_format": {"type": "json_object"}}
    return {"messages": with_schema(messages, response_format)}


def fit_vector(vector: list[float], config: EmbedConfig) -> list[float]:
    """Confere o tamanho (o banco guarda EMBEDDING_DIM) e normaliza. Num modelo treinado
    para isso (Matryoshka), um vetor maior é cortado nas primeiras EMBEDDING_DIM posições."""
    if len(vector) > EMBEDDING_DIM and config.matryoshka:
        vector = vector[:EMBEDDING_DIM]
    if len(vector) != EMBEDDING_DIM:
        raise EmbeddingError(
            f"{config.model} ({config.label}) devolveu vetores de {len(vector)} dimensões; o banco guarda "
            f"{EMBEDDING_DIM}. Use um modelo de {EMBEDDING_DIM} dimensões ou ligue EMBED_SEND_DIMENSIONS, "
            "se o provedor aceitar o parâmetro dimensions."
        )
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else list(vector)


class OpenAICompatClient:
    """Um cliente para a conversa e outro para os embeddings: os provedores são independentes."""

    def __init__(self, chat: ChatConfig, embedding: EmbedConfig, http_client=None):
        self.chat = chat
        self.embedding = embedding
        self.base_url = chat.base_url
        self.model = chat.model
        self.embed_model = embedding.model
        # Servidores locais ignoram a chave, mas o SDK exige uma.
        self.client = OpenAI(base_url=chat.base_url, api_key=chat.api_key or "local", http_client=http_client)
        self.embed_client = OpenAI(
            base_url=embedding.base_url, api_key=embedding.api_key or "local", http_client=http_client
        )
        # Começa no modo do perfil; desce sozinho se o provedor recusar (ver complete).
        self.structured_output = chat.structured_output
        self.last_usage: Usage | None = None

    def stream(self, messages: Messages) -> Iterator[str]:
        """Gera os trechos da resposta; ao terminar, last_usage tem a contagem real de tokens."""
        self.last_usage = None
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if getattr(chunk, "usage", None):
                self.last_usage = Usage(chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
            if chunk.choices:
                yield chunk.choices[0].delta.content or ""

    def _create(self, **kwargs) -> str:
        response = self.client.chat.completions.create(model=self.model, **kwargs)
        return (response.choices[0].message.content or "").strip()

    def complete(
        self, messages: Messages, max_tokens: int | None = None, response_format: dict | None = None
    ) -> str:
        """Resposta sem streaming. Com response_format (JSON Schema), pede JSON do jeito que o
        provedor aceita: o esquema no response_format, JSON livre com o esquema no system, ou
        só o esquema no system. Um 400 desce um modo e tenta de novo; o modo que funcionou fica
        guardado para as próximas chamadas. Com o Gemma, o raciocínio vem à parte, fora de content."""
        params: dict = {}
        if max_tokens is not None:
            params[self.chat.max_tokens_param] = max_tokens  # max_completion_tokens na família GPT-5
        if self.chat.temperature is not None:
            params["temperature"] = self.chat.temperature
        if response_format is None:
            return self._create(messages=messages, **params)
        first_error = None
        for mode in STRUCTURED_MODES[STRUCTURED_MODES.index(self.structured_output) :]:
            try:
                reply = self._create(**structured_request(mode, messages, response_format), **params)
            except openai.BadRequestError as e:
                first_error = first_error or e
                continue
            self.structured_output = mode
            return reply
        raise first_error

    def embed(self, texts: list[str], kind: EmbedKind) -> list[list[float]]:
        """Embeddings em lote, já no formato que o modelo espera (embed_input), normalizados
        e com EMBEDDING_DIM posições."""
        if not texts:
            return []
        extra = {"dimensions": EMBEDDING_DIM} if self.embedding.send_dimensions else {}
        response = self.embed_client.embeddings.create(
            model=self.embed_model,
            input=[embed_input(t, kind, self.embedding) for t in texts],
            encoding_format="float",
            **extra,
        )
        vectors = [d.embedding for d in sorted(response.data, key=lambda d: d.index)]
        if len(vectors) != len(texts):
            raise EmbeddingError(f"{self.embed_model} devolveu {len(vectors)} vetores para {len(texts)} textos.")
        return [fit_vector(v, self.embedding) for v in vectors]

    def server_context_length(self) -> int | None:
        """A janela com que o servidor carregou o modelo, quando ele informa: a API nativa do
        LM Studio ou o /api/ps do Ollama. None nos demais, ou se o modelo não está carregado."""
        root = re.sub(r"/v1/?$", "", self.base_url.rstrip("/"))
        try:
            if self.chat.context_source == "lmstudio":
                with urllib.request.urlopen(f"{root}/api/v0/models", timeout=3) as resp:
                    models = json.load(resp).get("data", [])
                for info in models:
                    if info.get("id") == self.model:
                        return info.get("loaded_context_length") or info.get("max_context_length")
            elif self.chat.context_source == "ollama":
                with urllib.request.urlopen(f"{root}/api/ps", timeout=3) as resp:
                    models = json.load(resp).get("models", [])
                wanted = _ollama_tag(self.model)
                for info in models:
                    if wanted in (_ollama_tag(info.get("name", "")), _ollama_tag(info.get("model", ""))):
                        return info.get("context_length")
        except Exception:
            pass
        return None

    def context_length(self) -> int:
        """Janela de contexto com que o modelo está carregado; sem essa informação, um padrão."""
        fallback = FALLBACK_CONTEXT_LENGTH if self.chat.context_source == "lmstudio" else DEFAULT_CONTEXT_LENGTH
        return self.server_context_length() or fallback


def _ollama_tag(name: str) -> str:
    """O Ollama chama "gemma4" de "gemma4:latest"."""
    return name if ":" in name else f"{name}:latest"
