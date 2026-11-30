import math
import re
from datetime import datetime, timezone

from sqlalchemy import Select, Text, cast, delete, func, literal_column, or_, select, text, update
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.orm import Session

from lma.db.models import TEXT_SEARCH_CONFIG, Conversation, Memory, Message, TurnContext, User, memory_document


# ---- usuários -------------------------------------------------------------
def create_user(session: Session, name: str) -> User:
    user = User(name=name)
    session.add(user)
    session.flush()
    return user


def list_users(session: Session) -> list[User]:
    return list(session.scalars(select(User).order_by(func.lower(User.name), User.id)))


def get_user(session: Session, user_id: int) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise LookupError(f"Usuário {user_id} não existe")
    return user


def find_user_by_name(session: Session, name: str) -> User | None:
    """Sem diferenciar maiúsculas, como o índice único."""
    return session.scalar(select(User).where(func.lower(User.name) == name.lower()))


def count_user_data(session: Session, user_id: int) -> tuple[int, int]:
    """(conversas, memórias) do usuário."""
    conversations = session.scalar(select(func.count(Conversation.id)).where(Conversation.user_id == user_id))
    memories = session.scalar(select(func.count(Memory.id)).where(Memory.user_id == user_id))
    return conversations, memories


def delete_user_data(session: Session, user_id: int) -> list[int]:
    """Apaga conversas, mensagens, retratos e memórias do usuário; o usuário fica.

    Tabela por tabela, sem contar com ON DELETE CASCADE: o SQLite dos testes não aplica
    chaves estrangeiras. Devolve os ids das conversas apagadas.
    """
    conversation_ids = list(session.scalars(select(Conversation.id).where(Conversation.user_id == user_id)))
    session.execute(delete(Memory).where(Memory.user_id == user_id))
    if conversation_ids:
        session.execute(delete(TurnContext).where(TurnContext.conversation_id.in_(conversation_ids)))
        session.execute(delete(Message).where(Message.conversation_id.in_(conversation_ids)))
        session.execute(delete(Conversation).where(Conversation.id.in_(conversation_ids)))
    session.flush()
    session.expire_all()
    return conversation_ids


def delete_user(session: Session, user_id: int) -> list[int]:
    """Apaga o usuário e tudo dele. Devolve os ids das conversas apagadas."""
    conversation_ids = delete_user_data(session, user_id)
    session.execute(delete(User).where(User.id == user_id))
    session.flush()
    return conversation_ids


def count_memories(session: Session, user_id: int, model: str) -> int:
    """As que a busca enxerga (ativas, do modelo de embedding atual)."""
    return session.scalar(_searchable(select(func.count(Memory.id)), user_id, model))


# ---- conversas ------------------------------------------------------------
def create_conversation(session: Session, user_id: int, title: str) -> Conversation:
    conversation = Conversation(user_id=user_id, title=title, summary="")
    session.add(conversation)
    session.flush()
    return conversation


def list_conversations(session: Session, user_id: int) -> list[Conversation]:
    query = select(Conversation).where(Conversation.user_id == user_id)
    return list(session.scalars(query.order_by(Conversation.updated_at.desc(), Conversation.id.desc())))


def get_conversation(session: Session, conversation_id: int) -> Conversation:
    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        raise LookupError(f"Conversa {conversation_id} não existe")
    return conversation


def add_message(
    session: Session, conversation_id: int, role: str, content: str, token_count: int | None = None
) -> Message:
    message = Message(conversation_id=conversation_id, role=role, content=content, token_count=token_count)
    session.add(message)
    session.flush()
    return message


def list_messages(
    session: Session, conversation_id: int, after_id: int | None = None, up_to_id: int | None = None
) -> list[Message]:
    """Mensagens da conversa em ordem; after_id e up_to_id limitam o intervalo (up_to_id inclusive)."""
    query = select(Message).where(Message.conversation_id == conversation_id)
    if after_id is not None:
        query = query.where(Message.id > after_id)
    if up_to_id is not None:
        query = query.where(Message.id <= up_to_id)
    return list(session.scalars(query.order_by(Message.id)))


def get_messages_by_ids(session: Session, ids: list[int]) -> list[Message]:
    if not ids:
        return []
    return list(session.scalars(select(Message).where(Message.id.in_(ids)).order_by(Message.id)))


def add_turn_context(session: Session, turn_context: TurnContext) -> TurnContext:
    session.add(turn_context)
    session.flush()
    return turn_context


def get_turn_contexts(session: Session, conversation_id: int) -> dict[int, TurnContext]:
    """Retratos da conversa, indexados pelo id da mensagem do usuário."""
    query = select(TurnContext).where(TurnContext.conversation_id == conversation_id)
    return {tc.user_message_id: tc for tc in session.scalars(query)}


def conversations_pending_extraction(session: Session, user_id: int) -> list[Conversation]:
    """Conversas do usuário com mensagens que o extrator de memórias ainda não leu."""
    last_message_id = (
        select(func.max(Message.id)).where(Message.conversation_id == Conversation.id).scalar_subquery()
    )
    query = select(Conversation).where(
        Conversation.user_id == user_id,
        last_message_id > func.coalesce(Conversation.extracted_up_to_message_id, 0),
    )
    return list(session.scalars(query.order_by(Conversation.id)))


# ---- memórias -------------------------------------------------------------
def add_memory(session: Session, memory: Memory) -> Memory:
    session.add(memory)
    session.flush()
    return memory


def get_memory(session: Session, memory_id: int) -> Memory:
    memory = session.get(Memory, memory_id)
    if memory is None:
        raise LookupError(f"Memória {memory_id} não existe")
    return memory


def list_memories(
    session: Session, user_id: int, kind: str | None = None, status: str | None = None
) -> list[Memory]:
    query = select(Memory).where(Memory.user_id == user_id)
    if kind is not None:
        query = query.where(Memory.kind == kind)
    if status is not None:
        query = query.where(Memory.status == status)
    return list(session.scalars(query.order_by(Memory.id.desc())))


def supersede_memory(session: Session, memory_id: int, by_id: int) -> None:
    """A memória deixa de valer, trocada por outra; continua no banco, fora da busca."""
    memory = get_memory(session, memory_id)
    memory.status = "superseded"
    memory.superseded_by = by_id


def reactivate_memory(session: Session, memory_id: int) -> None:
    """Volta à busca, sem validade, e conta como acesso: senão o desuso a esqueceria de novo
    no próximo gatilho."""
    memory = get_memory(session, memory_id)
    memory.status = "active"
    memory.superseded_by = None
    memory.expires_at = None
    memory.last_accessed_at = datetime.now(timezone.utc)


def expire_memories(
    session: Session, user_id: int, now: datetime, max_importance: int, unused_before: datetime
) -> list[str]:
    """Marca como expiradas as ativas do usuário vencidas (expires_at ≤ now) e as de
    importância ≤ max_importance sem envio (ou, se nunca enviadas, criadas) antes de
    unused_before. Devolve os textos."""
    last_seen = func.coalesce(Memory.last_accessed_at, Memory.created_at)
    query = select(Memory).where(
        Memory.user_id == user_id,
        Memory.status == "active",
        or_(Memory.expires_at <= now, (Memory.importance <= max_importance) & (last_seen < unused_before)),
    )
    expired = list(session.scalars(query.order_by(Memory.id)))
    for memory in expired:
        memory.status = "expired"
    session.flush()
    return [m.content for m in expired]


def touch_memories(session: Session, ids: list[int], now) -> None:
    """Marca o acesso das memórias enviadas num turno. updated_at fica como estava: ele diz
    quando a memória mudou, e ser lida não é mudar."""
    if ids:
        session.execute(
            update(Memory).where(Memory.id.in_(ids)).values(last_accessed_at=now, updated_at=Memory.updated_at)
        )


def count_by_other_model(session: Session, user_id: int, model: str) -> dict[str, int]:
    """Memórias do usuário (de qualquer situação) codificadas por outro modelo, por modelo."""
    query = (
        select(Memory.embedding_model, func.count(Memory.id))
        .where(Memory.user_id == user_id, Memory.embedding_model != model)
        .group_by(Memory.embedding_model)
        .order_by(Memory.embedding_model)
    )
    return {name: count for name, count in session.execute(query)}


def memories_to_reindex(
    session: Session, user_id: int, model: str, everything: bool = False
) -> list[tuple[int, str]]:
    """(id, texto) das memórias do usuário de outro modelo (ou todas), de qualquer situação:
    uma substituída ou expirada pode ser reativada e tem de voltar à busca."""
    query = select(Memory.id, Memory.content).where(Memory.user_id == user_id)
    if not everything:
        query = query.where(Memory.embedding_model != model)
    return [(id_, content) for id_, content in session.execute(query.order_by(Memory.id))]


def set_embeddings(session: Session, rows: list[tuple[int, str, list[float]]], model: str) -> int:
    """Grava o embedding novo de cada (id, texto, vetor) e o modelo. Só se o texto ainda é o
    que foi codificado: uma edição no meio já gravou o vetor do texto novo. updated_at fica
    como estava, porque a memória não mudou. Devolve quantas foram gravadas."""
    written = 0
    for memory_id, content, vector in rows:
        result = session.execute(
            update(Memory)
            .where(Memory.id == memory_id, Memory.content == content)
            .values(embedding=vector, embedding_model=model, updated_at=Memory.updated_at)
        )
        written += result.rowcount
    return written


def delete_memory(session: Session, memory_id: int) -> None:
    """A substituída que apontava para ela continua substituída, sem apontar para nada (no
    Postgres o ON DELETE SET NULL já faria isso; o SQLite dos testes não aplica a chave)."""
    session.execute(
        update(Memory).where(Memory.superseded_by == memory_id).values(superseded_by=None, updated_at=Memory.updated_at)
    )
    session.delete(get_memory(session, memory_id))
    session.flush()


def _searchable(query: Select, user_id: int, model: str, kinds=None, types=None) -> Select:
    """O que uma busca pode devolver: as memórias ativas e não vencidas do usuário, com
    embedding do modelo atual, filtradas por natureza e tipo. A vencida sai da busca antes de
    expire_memories a marcar; a de outro modelo, até ser reindexada (vetores de modelos
    diferentes não se comparam)."""
    query = query.where(
        Memory.user_id == user_id,
        Memory.status == "active",
        Memory.embedding_model == model,
        or_(Memory.expires_at.is_(None), Memory.expires_at > datetime.now(timezone.utc)),
    )
    if kinds:
        query = query.where(Memory.kind.in_(kinds))
    if types:
        query = query.where(Memory.type.in_(types))
    return query


def _is_postgres(session: Session) -> bool:
    return session.get_bind().dialect.name == "postgresql"


def search_memories(
    session: Session, user_id: int, embedding: list[float], k: int, kinds=None, types=None, *, model: str
) -> list[tuple[Memory, float]]:
    """As k memórias do usuário mais parecidas, com a similaridade de cosseno (1 − distância).

    No PostgreSQL usa o operador <=> do pgvector (e o índice HNSW). Em outro banco, que
    só aparece nos testes, calcula o cosseno em Python sobre todas as memórias do usuário.
    """
    if _is_postgres(session):
        # O índice HNSW é um só para todos os usuários e o filtro vem depois da busca no
        # grafo: sem a varredura iterativa, quem tem poucas memórias ao lado de quem tem
        # muitas receberia menos de k. Vale só para esta transação.
        session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        distance = Memory.embedding.cosine_distance(embedding)
        query = _searchable(select(Memory, distance), user_id, model, kinds, types).order_by(distance).limit(k)
        return [(memory, 1.0 - float(d)) for memory, d in session.execute(query)]
    scored = [
        (m, _cosine(m.embedding, embedding))
        for m in session.scalars(_searchable(select(Memory), user_id, model, kinds, types))
    ]
    scored.sort(key=lambda pair: (-pair[1], pair[0].id))
    return scored[:k]


def search_memories_by_text(
    session: Session,
    user_id: int,
    query_text: str,
    embedding: list[float],
    k: int,
    kinds=None,
    types=None,
    *,
    model: str,
) -> list[tuple[Memory, float, float]]:
    """As k memórias do usuário com mais palavras da pergunta: (memória, cosseno, peso do texto).

    No PostgreSQL: busca de texto em português (radicais, sem palavras vazias) com OU entre
    os termos — o plainto_tsquery junta com E, e uma pergunta quase nunca tem todas as
    palavras de uma memória. Ordena por ts_rank_cd e devolve também o cosseno, que decide
    se a memória pode entrar no prompt. Em outro banco (testes), conta em Python as palavras
    de 3 letras ou mais em comum.
    """
    if _is_postgres(session):
        all_terms = func.plainto_tsquery(literal_column(f"'{TEXT_SEARCH_CONFIG}'"), query_text)
        any_term = cast(func.replace(cast(all_terms, Text), "&", "|"), TSQUERY)
        document = memory_document(Memory.content)
        rank = func.ts_rank_cd(document, any_term)
        distance = Memory.embedding.cosine_distance(embedding)
        query = (
            _searchable(select(Memory, distance, rank), user_id, model, kinds, types)
            .where(document.op("@@")(any_term))
            .order_by(rank.desc(), distance, Memory.id)
            .limit(k)
        )
        return [(m, 1.0 - float(d), float(r)) for m, d, r in session.execute(query)]
    words = _words(query_text)
    found = []
    for m in session.scalars(_searchable(select(Memory), user_id, model, kinds, types)):
        common = len(words & _words(m.content))
        if common:
            found.append((m, _cosine(m.embedding, embedding), float(common)))
    found.sort(key=lambda t: (-t[2], -t[1], t[0].id))
    return found[:k]


def describe_text_query(session: Session, query_text: str) -> str:
    """A consulta por palavras como o banco a vê (para a tela de pesquisa)."""
    if _is_postgres(session):
        all_terms = func.plainto_tsquery(literal_column(f"'{TEXT_SEARCH_CONFIG}'"), query_text)
        return session.scalar(select(func.replace(cast(all_terms, Text), "&", "|"))) or ""
    return " | ".join(sorted(_words(query_text)))


def _words(text_: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text_.lower()) if len(w) >= 3}


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
