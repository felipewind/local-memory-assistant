from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, ForeignKey, Index, Integer, String, Text, func, literal_column
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Tamanho dos vetores no banco: o do Qwen3-Embedding-0.6B. Todo provedor de embeddings tem de
# entregar este tamanho (o cliente confere, em llm.fit_vector). Trocar de modelo não exige
# migração: cada memória grava o modelo que a codificou, e a busca só vê as do modelo atual
# até serem reindexadas (ChatService.reindex_memories).
EMBEDDING_DIM = 1024

# Texto das memórias como a busca por palavras o vê: radicais em português, sem as palavras
# vazias ("o", "de", "que"…). A consulta e o índice GIN usam exatamente esta expressão.
TEXT_SEARCH_CONFIG = "portuguese"


def memory_document(content):
    return func.to_tsvector(literal_column(f"'{TEXT_SEARCH_CONFIG}'"), content)


class Base(DeclarativeBase):
    pass


class User(Base):
    """Quem conversa com o assistente. Só um nome, sem senha: separa os dados, não os protege.

    Conversas e memórias pertencem a um usuário; mensagens e retratos, pela conversa.
    """

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# Nome único sem diferenciar maiúsculas: "João" e "joão" são o mesmo usuário.
Index("ux_users_name_lower", func.lower(User.name), unique=True)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    # Resumo acumulado das mensagens até summarized_up_to_message_id (inclusive).
    summary: Mapped[str] = mapped_column(Text, default="", server_default="")
    summarized_up_to_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Instruções desta conversa; None → prompts.SYSTEM_PROMPT.
    system_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Última mensagem já lida pelo extrator de memórias (inclusive); None → nenhuma.
    extracted_up_to_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (Index("ix_messages_conversation_id_id", "conversation_id", "id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(20))  # "user" | "assistant"
    content: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class TurnContext(Base):
    """Retrato do que foi enviado ao modelo em um turno, gravado junto com as mensagens.

    O histórico é guardado por ids (mensagens nunca são apagadas nem editadas);
    system prompt e resumo são copiados porque mudam com o tempo.
    """

    __tablename__ = "turn_contexts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    user_message_id: Mapped[int] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"), unique=True)
    system_prompt: Mapped[str] = mapped_column(Text)
    summary: Mapped[str] = mapped_column(Text, default="", server_default="")
    history_message_ids: Mapped[list[int]] = mapped_column(JSON)
    dropped_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    context_window: Mapped[int] = mapped_column(Integer)
    budget: Mapped[int] = mapped_column(Integer)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Memórias de longo prazo enviadas: [{id, content, score}]. O texto é copiado porque
    # memórias podem ser editadas ou apagadas depois.
    retrieved_memories: Mapped[list[dict]] = mapped_column(JSON, default=list, server_default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Memory(Base):
    """Memória de longo prazo sobre o usuário, compartilhada por todas as conversas dele.

    kind: "semantic" (continua verdadeiro) | "episodic" (aconteceu numa data).
    status: "active" (entra na busca) | "superseded" (trocada por superseded_by) | "expired".
    """

    __tablename__ = "memories"
    __table_args__ = (
        Index(
            "ix_memories_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # Só no Postgres: o SQLite dos testes não tem to_tsvector (migração 0006).
        Index(
            "ix_memories_content_fts", memory_document(literal_column("content")), postgresql_using="gin"
        ).ddl_if(dialect="postgresql"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Dono da memória: o mesmo da conversa de onde ela foi extraída. A busca filtra por ele.
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    type: Mapped[str] = mapped_column(String(30))  # preference, interest, constraint, fact, goal, event
    content: Mapped[str] = mapped_column(Text)
    importance: Mapped[int] = mapped_column(Integer)  # 1 a 5
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    # O modelo que calculou o embedding, como configurado (EmbedConfig.model; migração 0008).
    # Vetores de modelos diferentes não se comparam: a busca só vê os do modelo atual.
    embedding_model: Mapped[str] = mapped_column(String(200))
    source_conversation_id: Mapped[int | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True, index=True
    )
    # Ciclo de vida (migração 0007). Só as ativas entram na busca; nada disso apaga a memória.
    status: Mapped[str] = mapped_column(String(20), default="active", server_default="active")
    superseded_by: Mapped[int | None] = mapped_column(
        ForeignKey("memories.id", name="fk_memories_superseded_by", ondelete="SET NULL"), nullable=True
    )
    # Última vez que foi enviada num turno; None → nunca (a recência conta de created_at).
    last_accessed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
