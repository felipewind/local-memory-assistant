"""Memória de longo prazo: extração de memórias a partir das mensagens da conversa.

O próprio modelo de conversa lê um trecho da conversa e devolve as memórias em JSON. O
provedor restringe a saída a um JSON Schema (response_format) quando aceita, mas a leitura
continua tolerante:
item inválido é descartado e resposta inaproveitável devolve None, para quem chamou não
avançar o marcador e tentar de novo depois.

Antes de gravar, cada memória nova passa pelo consolidador (memory/consolidator.py), que
compara com as já guardadas e decide entre gravar, juntar, substituir ou descartar.
"""

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from sqlalchemy.orm import Session

from lma import prompts
from lma.db import repo
from lma.db.models import Conversation, Memory, Message
from lma.llm import LLM
from lma.memory import consolidator
from lma.memory.consolidator import Neighbor
from lma.memory.forgetting import Forgetting
from lma.tokens import CHARS_PER_TOKEN, estimate_messages, estimate_text

KINDS = ("semantic", "episodic")
TYPES = ("preference", "interest", "constraint", "fact", "goal", "event")

# Como no resumo: o raciocínio do Gemma conta no teto (nos testes, de 430 a 830 tokens);
# com um teto apertado o JSON volta vazio. O tamanho é controlado pelo prompt.
EXTRACTION_MAX_TOKENS = 2000
# Uma memória é uma frase; isto é só uma trava contra respostas desgovernadas.
MAX_CONTENT_CHARS = 500
MIN_TRANSCRIPT_BUDGET = 200

SCHEMA = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                # content primeiro: o modelo escreve o fato antes de classificá-lo.
                "properties": {
                    "content": {"type": "string"},
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "type": {"type": "string", "enum": list(TYPES)},
                    "importance": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                "required": ["content", "kind", "type", "importance"],
                "additionalProperties": False,  # o modo strict da OpenAI exige
            },
        }
    },
    "required": ["memories"],
    "additionalProperties": False,
}
RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "memories", "strict": True, "schema": SCHEMA}}


@dataclass
class ExtractedMemory:
    kind: str
    type: str
    content: str
    importance: int


@dataclass
class Dedup:
    """Parâmetros da consolidação; None em extract_pending = gravar tudo sem comparar."""

    min_similarity: float
    neighbors: int


@dataclass
class ExtractionReport:
    """Resultado de uma rodada de extração (ou de consolidação), para a interface."""

    created: list[str] = field(default_factory=list)  # gravadas como novas (ADD)
    updated: list[tuple[str, str]] = field(default_factory=list)  # (antiga, texto juntado) — UPDATE
    superseded: list[tuple[str, str]] = field(default_factory=list)  # (antiga, nova) — SUPERSEDE
    skipped: list[str] = field(default_factory=list)  # já sabidas (NOOP)
    fallbacks: list[str] = field(default_factory=list)  # decisões inválidas, gravadas como ADD
    expired: list[str] = field(default_factory=list)  # esquecidas no mesmo gatilho
    consolidation_calls: int = 0  # chamadas ao modelo para decidir
    conversations: int = 0  # conversas lidas
    error: str | None = None

    def merge(self, other: "ExtractionReport") -> None:
        self.created += other.created
        self.updated += other.updated
        self.superseded += other.superseded
        self.skipped += other.skipped
        self.fallbacks += other.fallbacks
        self.expired += other.expired
        self.consolidation_calls += other.consolidation_calls
        self.conversations += other.conversations
        self.error = self.error or other.error

    @property
    def changes(self) -> int:
        return len(self.created) + len(self.updated) + len(self.superseded)


def parse(text: str) -> list[ExtractedMemory] | None:
    """Lê a resposta do modelo. None = inaproveitável; lista vazia = nada a guardar."""
    start, end = text.find("{"), text.rfind("}")  # tolera ```json … ``` e texto em volta
    if start == -1 or end < start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    items = data.get("memories") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    found = []
    for item in items:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        importance = item.get("importance")
        if (
            not isinstance(content, str)
            or not content.strip()
            or item.get("kind") not in KINDS
            or item.get("type") not in TYPES
            or isinstance(importance, bool)
            or not isinstance(importance, int | float)
        ):
            continue
        found.append(
            ExtractedMemory(
                kind=item["kind"],
                type=item["type"],
                content=" ".join(content.split())[:MAX_CONTENT_CHARS],
                importance=min(5, max(1, round(importance))),
            )
        )
    return found


def format_transcript(messages: list[Message]) -> str:
    return "\n".join(f"{prompts.ROLE_LABELS.get(m.role, m.role)}: {m.content}" for m in messages)


def _prompt(transcript: str, today: date) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": prompts.EXTRACTOR_SYSTEM},
        {
            "role": "user",
            "content": prompts.EXTRACTOR_USER.format(today=today.strftime("%d/%m/%Y"), transcript=transcript),
        },
    ]


def transcript_budget(
    context_window: int, ratio: float = 1.0, max_tokens: int = EXTRACTION_MAX_TOKENS
) -> int:
    """Tokens que sobram para a transcrição: janela − teto da resposta − o resto do prompt."""
    fixed = estimate_messages(_prompt("", date.today()), ratio)
    return max(MIN_TRANSCRIPT_BUDGET, context_window - max_tokens - fixed - 100)


def batches(messages: list[Message], budget: int, ratio: float = 1.0) -> list[list[Message]]:
    """Agrupa as mensagens em lotes que cabem no orçamento, sem separar pergunta e resposta."""
    turns: list[list[Message]] = []
    for m in messages:
        if m.role == "user" or not turns:
            turns.append([m])
        else:
            turns[-1].append(m)
    result: list[list[Message]] = []
    size = 0
    for turn in turns:
        turn_size = estimate_text(format_transcript(turn), ratio)
        if result and size + turn_size <= budget:
            result[-1].extend(turn)
            size += turn_size
        else:
            result.append(list(turn))
            size = turn_size
    return result


def extract(
    llm: LLM,
    messages: list[Message],
    today: date,
    budget: int,
    ratio: float = 1.0,
    max_tokens: int = EXTRACTION_MAX_TOKENS,
) -> list[ExtractedMemory] | None:
    transcript = format_transcript(messages)
    max_chars = int(budget * CHARS_PER_TOKEN / ratio)
    if len(transcript) > max_chars:  # um turno sozinho maior que o orçamento: corta o fim
        transcript = transcript[:max_chars] + "…"
    reply = llm.complete(
        _prompt(transcript, today), max_tokens=max_tokens, response_format=RESPONSE_FORMAT
    )
    return parse(reply)


@dataclass
class _Planned:
    """Uma memória a gravar, decidida na fase 1 e gravada na fase 2."""

    memory: Memory  # ainda fora da sessão
    retires: int | None = None  # id da guardada que ela substitui (UPDATE e SUPERSEDE)


def _plan(
    session: Session,
    llm: LLM,
    conversation: Conversation,
    found: list[ExtractedMemory],
    embeddings: list[list[float]],
    dedup: Dedup | None,
    report: ExtractionReport,
    embedding_model: str,
    max_tokens: int,
) -> list[_Planned]:
    """Fase 1: decide o destino de cada memória extraída do lote. Só lê o banco; todas as
    chamadas ao provedor acontecem aqui, e uma falha sobe sem nada ter sido gravado.

    As vizinhas vêm só do banco. As memórias do mesmo lote saíram do mesmo trecho de
    conversa ao mesmo tempo: uma não torna a outra obsoleta. Com elas entre as vizinhas, o
    Gemma fez "largou o Python" substituir "migrou para Go", do mesmo lote, em vez da memória
    de Python guardada. Entre elas só se descarta o texto repetido."""
    planned: list[_Planned] = []
    retired_ids: set[int] = set()
    seen_texts: set[str] = set()
    for item, embedding in zip(found, embeddings):
        if consolidator.normalized(item.content) in seen_texts:
            report.skipped.append(item.content)
            continue
        seen_texts.add(consolidator.normalized(item.content))
        new = Memory(
            user_id=conversation.user_id,  # o dono das mensagens de onde ela saiu
            kind=item.kind,
            type=item.type,
            content=item.content,
            importance=item.importance,
            embedding=embedding,
            embedding_model=embedding_model,
            source_conversation_id=conversation.id,
        )
        if dedup is None:
            planned.append(_Planned(new))
            report.created.append(item.content)
            continue
        neighbors = [
            Neighbor(m.id, m.content, score, m.kind)
            for m, score in repo.search_memories(
                session, conversation.user_id, embedding, dedup.neighbors, model=embedding_model
            )
            if score >= dedup.min_similarity and m.id not in retired_ids
        ]
        decision = consolidator.decide(llm, item.content, item.kind, neighbors, max_tokens)
        report.consolidation_calls += decision.asked_model
        if decision.fallback:
            report.fallbacks.append(f"{item.content} — {decision.fallback}")
        target = decision.target
        if decision.action == "NOOP":
            report.skipped.append(item.content)
            continue
        if decision.action == "UPDATE":
            # O texto juntado vira uma memória nova e a guardada fica como substituída:
            # nada se perde, e um UPDATE errado se desfaz reativando a antiga.
            target_memory = repo.get_memory(session, target.ref)
            [new.embedding] = llm.embed([decision.content], "passage")
            new.content = decision.content
            new.kind = target_memory.kind
            new.type = target_memory.type
            new.importance = max(item.importance, target_memory.importance)
            report.updated.append((target.content, decision.content))
        elif decision.action == "SUPERSEDE":
            report.superseded.append((target.content, item.content))
        else:
            report.created.append(item.content)
        retires = target.ref if decision.action in ("UPDATE", "SUPERSEDE") else None
        if retires is not None:
            retired_ids.add(retires)  # a próxima do lote não a enxerga mais
        planned.append(_Planned(new, retires))
    return planned


def _write(session: Session, planned: list[_Planned], forgetting: Forgetting | None) -> None:
    """Fase 2: grava o que a fase 1 decidiu, na ordem."""
    now = datetime.now(timezone.utc)
    for p in planned:
        if forgetting:
            p.memory.expires_at = forgetting.expires_at(p.memory.kind, p.memory.importance, now)
        repo.add_memory(session, p.memory)
        if p.retires is not None:
            repo.supersede_memory(session, p.retires, p.memory.id)


def extract_pending(
    session: Session,
    llm: LLM,
    conversation: Conversation,
    up_to_id: int | None,
    context_window: int,
    ratio: float = 1.0,
    today: date | None = None,
    dedup: Dedup | None = None,
    forgetting: Forgetting | None = None,
    *,
    embedding_model: str,
    max_tokens: int = EXTRACTION_MAX_TOKENS,
) -> ExtractionReport:
    """Extrai memórias das mensagens ainda não lidas da conversa, até up_to_id (inclusive;
    None = até a última), e as consolida com as já guardadas (dedup). As memórias gravam
    embedding_model, o modelo que calculou os vetores de llm.embed. O marcador avança lote
    a lote: um lote que falha não grava nada e para a rodada, os anteriores ficam gravados,
    e o que falhou é tentado de novo no próximo gatilho."""
    report = ExtractionReport(conversations=1)
    messages = repo.list_messages(
        session, conversation.id, after_id=conversation.extracted_up_to_message_id, up_to_id=up_to_id
    )
    budget = transcript_budget(context_window, ratio, max_tokens)
    for batch in batches(messages, budget, ratio):
        partial = ExtractionReport()
        try:
            found = extract(llm, batch, today or date.today(), budget, ratio, max_tokens)
            if found is None:
                report.error = "a resposta do modelo não é um JSON de memórias válido"
                return report
            embeddings = llm.embed([m.content for m in found], "passage")
            planned = _plan(session, llm, conversation, found, embeddings, dedup, partial, embedding_model, max_tokens)
        except Exception as e:  # provedor fora, modelo de embeddings ausente…
            report.error = f"{type(e).__name__}: {e}"
            return report
        _write(session, planned, forgetting)
        report.merge(partial)
        conversation.extracted_up_to_message_id = batch[-1].id
        session.flush()
    return report
