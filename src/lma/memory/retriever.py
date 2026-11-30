"""Memória de longo prazo: recuperação das memórias que interessam à pergunta.

Busca híbrida: as memórias mais parecidas pelo embedding e as que têm palavras da pergunta,
fundidas por Reciprocal Rank Fusion e ponderadas por importância e recência
(memory/ranking.py). Quem pode entrar no prompt continua sendo decidido pelo limiar de
similaridade de cosseno; o score final decide a ordem.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from lma.db import repo
from lma.llm import LLM
from lma.memory.ranking import Scoring, final_score, importance_factor, recency_factor, rrf


@dataclass
class RetrievedMemory:
    """Uma candidata, já desligada da sessão do banco (a busca roda em outra thread)."""

    id: int
    content: str
    kind: str
    type: str
    importance: int
    score: float  # similaridade de cosseno com a pergunta: decide se pode entrar
    source_conversation_id: int | None = None
    created_at: datetime | None = None
    last_accessed_at: datetime | None = None
    vector_rank: int | None = None  # posição na lista por embedding (1 = a mais parecida)
    keyword_rank: int | None = None  # posição na lista por palavras; None = nenhuma palavra em comum
    fused: float = 0.0  # RRF normalizada: 1,0 = primeira nas duas listas
    importance_factor: float = 1.0
    recency_factor: float = 1.0
    final: float = 0.0  # fused × importance_factor × recency_factor: o que ordena as candidatas
    # sent | over_budget | outside_top_k | below_threshold | outside_candidates (ver select)
    status: str = ""

    @property
    def sent(self) -> bool:
        """Entrou no prompt."""
        return self.status == "sent"

    def snapshot(self) -> dict:
        """O que o retrato do turno guarda."""
        return {"id": self.id, "content": self.content, "score": round(self.score, 4), "final": round(self.final, 4)}


def embed_query(llm: LLM, query: str) -> list[float]:
    [embedding] = llm.embed([query], "query")
    return embedding


def _detached(memory, score: float) -> RetrievedMemory:
    return RetrievedMemory(
        memory.id,
        memory.content,
        memory.kind,
        memory.type,
        memory.importance,
        score,
        memory.source_conversation_id,
        memory.created_at,
        memory.last_accessed_at,
    )


def search(
    session: Session,
    user_id: int,
    embedding: list[float],
    query: str,
    n: int,
    kinds=None,
    types=None,
    fuse_top: int | None = None,
    scoring: Scoring | None = None,
    now: datetime | None = None,
    *,
    model: str,
) -> list[RetrievedMemory]:
    """As n primeiras de cada lista (embedding e palavras), juntas e na ordem final. Só entre
    as memórias codificadas por model, o modelo que codificou a pergunta.

    fuse_top limita as posições que contam na fusão: a pesquisa da tela busca mais que um
    turno, e com fuse_top = o número de candidatas de um turno a ordem fica igual à dele.
    O que ficou além disso nas duas listas recebe fused = 0."""
    fuse_top = fuse_top or n
    found: dict[int, RetrievedMemory] = {}
    for rank, (memory, score) in enumerate(repo.search_memories(session, user_id, embedding, n, kinds, types, model=model), 1):
        found[memory.id] = _detached(memory, score)
        found[memory.id].vector_rank = rank
    by_text = repo.search_memories_by_text(session, user_id, query, embedding, n, kinds, types, model=model)
    for rank, (memory, score, _) in enumerate(by_text, 1):
        found.setdefault(memory.id, _detached(memory, score)).keyword_rank = rank
    fused = rrf(
        {m.id: m.vector_rank for m in found.values() if m.vector_rank and m.vector_rank <= fuse_top},
        {m.id: m.keyword_rank for m in found.values() if m.keyword_rank and m.keyword_rank <= fuse_top},
    )
    scoring = scoring or Scoring()
    now = now or datetime.now(timezone.utc)
    for m in found.values():
        last_seen = m.last_accessed_at or m.created_at
        m.fused = fused.get(m.id, 0.0)
        m.importance_factor = importance_factor(m.importance, scoring.importance_weight)
        m.recency_factor = recency_factor(last_seen, now, scoring.recency_half_life_days, scoring.recency_floor)
        m.final = final_score(m.fused, m.importance, last_seen, now, scoring)
    return sorted(found.values(), key=lambda m: (-m.final, -m.score, m.id))


def retrieve(
    session: Session, llm: LLM, user_id: int, query: str, n: int, scoring: Scoring | None = None, *, model: str
) -> list[RetrievedMemory]:
    """As candidatas de um turno para a pergunta, na ordem final."""
    return search(session, user_id, embed_query(llm, query), query, n, scoring=scoring, model=model)


def select(candidates: list[RetrievedMemory], top_k: int, min_similarity: float) -> list[RetrievedMemory]:
    """Marca a situação de cada candidata (já na ordem final) e devolve as que podem ir ao
    prompt: as top_k primeiras com cosseno ≥ min_similarity. O orçamento de tokens vem
    depois (mark_sent)."""
    chosen = []
    for m in candidates:
        if m.fused == 0.0:
            m.status = "outside_candidates"
        elif m.score < min_similarity:
            m.status = "below_threshold"
        elif len(chosen) >= top_k:
            m.status = "outside_top_k"
        else:
            m.status = "over_budget"  # até mark_sent dizer que coube
            chosen.append(m)
    return chosen


def mark_sent(candidates: list[RetrievedMemory], sent_ids: set[int]) -> None:
    for m in candidates:
        if m.id in sent_ids:
            m.status = "sent"
