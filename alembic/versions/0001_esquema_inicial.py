"""Esquema inicial: usuários, conversas, mensagens, retratos de turno e memórias.

Substitui a cadeia 0001-0008 do desenvolvimento (conversas e mensagens, system prompt e
retratos, memórias, usuários, embeddings do Qwen3, busca por palavras, ciclo de vida das
memórias e modelo de embedding), que foi condensada nesta única revisão. O esquema criado
aqui é o mesmo que a cadeia antiga produzia, com os mesmos nomes de tabelas, colunas,
índices e restrições; a ordem das colunas também foi mantida, para os dois caminhos
terminarem idênticos até no pg_dump.

Não chama nenhum servidor de modelos: o upgrade só fala com o PostgreSQL. O tamanho dos
vetores (1024) é o do Qwen3-Embedding-0.6B e fica aqui como literal, para a migração não
mudar com o código; trocar de modelo de embedding não exige migração, só reindexação.

Bancos criados pela cadeia antiga: aplique-a até a antiga 0008 (`alembic upgrade head`,
com o código daquela época) e depois rode `alembic stamp --purge head`. O --purge é
necessário porque a revisão 0008 gravada em alembic_version deixou de existir; o comando
a troca pela 0001, sem mexer em nenhuma tabela.

Revision ID: 0001
Revises:
"""
from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

EMBEDDING_DIM = 1024  # text-embedding-qwen3-embedding-0.6b


def _timestamp(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    postgres = op.get_bind().dialect.name == "postgresql"
    if postgres:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "users",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(100), nullable=False),
        _timestamp("created_at"),
    )
    # Nome único sem diferenciar maiúsculas: "João" e "joão" são o mesmo usuário.
    op.create_index("ux_users_name_lower", "users", [sa.text("lower(name)")], unique=True)

    op.create_table(
        "conversations",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("summary", sa.Text, nullable=False, server_default=""),
        sa.Column("summarized_up_to_message_id", sa.Integer, nullable=True),
        _timestamp("created_at"),
        _timestamp("updated_at"),
        sa.Column("system_prompt", sa.Text, nullable=True),
        sa.Column("extracted_up_to_message_id", sa.Integer, nullable=True),
        sa.Column("user_id", sa.Integer, nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_conversations_user_id", ondelete="CASCADE"),
    )
    op.create_index("ix_conversations_user_id", "conversations", ["user_id"])

    op.create_table(
        "messages",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("conversation_id", sa.Integer, sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("token_count", sa.Integer, nullable=True),
        _timestamp("created_at"),
    )
    op.create_index("ix_messages_conversation_id_id", "messages", ["conversation_id", "id"])

    op.create_table(
        "turn_contexts",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("conversation_id", sa.Integer, sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("user_message_id", sa.Integer, sa.ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("system_prompt", sa.Text, nullable=False),
        sa.Column("summary", sa.Text, nullable=False, server_default=""),
        sa.Column("history_message_ids", sa.JSON, nullable=False),
        sa.Column("dropped_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("context_window", sa.Integer, nullable=False),
        sa.Column("budget", sa.Integer, nullable=False),
        sa.Column("prompt_tokens", sa.Integer, nullable=True),
        sa.Column("completion_tokens", sa.Integer, nullable=True),
        _timestamp("created_at"),
        sa.Column("retrieved_memories", sa.JSON, nullable=False, server_default="[]"),
    )
    op.create_index("ix_turn_contexts_conversation_id", "turn_contexts", ["conversation_id"])

    op.create_table(
        "memories",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("type", sa.String(30), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("importance", sa.Integer, nullable=False),
        sa.Column(
            "source_conversation_id",
            sa.Integer,
            sa.ForeignKey("conversations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        _timestamp("created_at"),
        _timestamp("updated_at"),
        sa.Column("user_id", sa.Integer, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        # Ciclo de vida: só as ativas entram na busca; nada disso apaga a memória.
        sa.Column("status", sa.String(20), nullable=False, server_default="active"),
        sa.Column("superseded_by", sa.Integer, nullable=True),
        sa.Column("last_accessed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        # Sem valor padrão: quem grava uma memória tem de dizer o modelo que a codificou.
        sa.Column("embedding_model", sa.String(200), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_memories_user_id", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["superseded_by"], ["memories.id"], name="fk_memories_superseded_by", ondelete="SET NULL"
        ),
    )
    op.create_index("ix_memories_source_conversation_id", "memories", ["source_conversation_id"])
    op.create_index("ix_memories_user_id", "memories", ["user_id"])
    op.create_index(
        "ix_memories_embedding_hnsw",
        "memories",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    if postgres:
        # Índice de expressão, sem coluna tsvector: uma coluna gerada com to_tsvector não
        # existe no SQLite dos testes. A consulta precisa usar a mesma expressão
        # (models.memory_document) para o Postgres usar o índice.
        op.execute(
            "CREATE INDEX ix_memories_content_fts ON memories USING gin (to_tsvector('portuguese', content))"
        )


def downgrade() -> None:
    # A extensão vector fica: não atrapalha e pode servir a outros bancos do mesmo servidor.
    # Os índices saem junto com as tabelas.
    op.drop_table("memories")
    op.drop_table("turn_contexts")
    op.drop_table("messages")
    op.drop_table("conversations")
    op.drop_table("users")
