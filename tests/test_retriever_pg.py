"""Integração com o PostgreSQL + pgvector do Docker Compose.

Usa um banco separado (lma_test), criado na hora no mesmo servidor, e é pulado se o
servidor não responder. Rodar com o compose de pé: docker compose up -d
"""

import os

import pytest
from conftest import EMBED_MODEL, FakeLLM, bag_of_words
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from lma.chat_service import ChatService
from lma.db import repo
from lma.db.models import Base, Memory

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://lma:lma@localhost:5432/lma_test"
)


@pytest.fixture(scope="module")
def pg_session_factory():
    url = make_url(TEST_DATABASE_URL)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.scalar(text("select 1 from pg_database where datname = :n"), {"n": url.database})
            if not exists:
                conn.execute(text(f'create database "{url.database}"'))
    except Exception as e:
        pytest.skip(f"PostgreSQL indisponível em {url.render_as_string(hide_password=True)}: {e}")
    finally:
        admin.dispose()

    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("create extension if not exists vector"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield sessionmaker(engine, expire_on_commit=False)
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def pg(pg_session_factory):
    with pg_session_factory.begin() as session:
        for table in reversed(Base.metadata.sorted_tables):
            session.execute(table.delete())
    return pg_session_factory


@pytest.fixture
def user_id(pg):
    with pg.begin() as session:
        return repo.create_user(session, "Ana").id


CONTENTS = [
    "O usuário trabalha com Java.",
    "O usuário não pode usar LangSmith no trabalho.",
    "O usuário tem um gato chamado Tom.",
    "O usuário mora em Curitiba.",
]


def add_all(session_factory, user_id, contents=CONTENTS):
    with session_factory.begin() as session:
        for c in contents:
            repo.add_memory(
                session,
                Memory(
                    user_id=user_id, kind="semantic", type="fact", content=c, importance=3,
                    embedding=bag_of_words(c), embedding_model=EMBED_MODEL,
                ),
            )


def test_search_orders_by_cosine_like_python(pg, user_id):
    add_all(pg, user_id)
    query = bag_of_words("posso usar LangSmith no trabalho?")
    with pg() as session:
        found = repo.search_memories(session, user_id, query, k=10, model=EMBED_MODEL)
        expected = sorted(((m, repo._cosine(m.embedding, query)) for m in repo.list_memories(session, user_id)),
                          key=lambda p: -p[1])
    # Memórias empatadas (só "o usuário" em comum) podem vir em qualquer ordem: compara os scores.
    assert [s for _, s in found] == pytest.approx([s for _, s in expected], abs=1e-5)
    assert found[0][0].content == "O usuário não pode usar LangSmith no trabalho."
    assert found[0][1] > found[1][1]


def test_search_respects_k(pg, user_id):
    add_all(pg, user_id)
    with pg() as session:
        assert len(repo.search_memories(session, user_id, bag_of_words("usuário"), k=2, model=EMBED_MODEL)) == 2


def test_search_through_hnsw_finds_all_of_a_user_with_few_memories(pg, user_id):
    """O índice é um só e o filtro por usuário vem depois da busca no grafo. Sem a varredura
    iterativa, as 40 vizinhas (hnsw.ef_search) seriam todas do outro usuário e a Ana
    receberia menos que as suas três memórias."""
    with pg.begin() as session:
        other = repo.create_user(session, "Bruno").id
    add_all(pg, other, [f"O usuário não pode usar LangSmith no trabalho {i}." for i in range(300)])
    add_all(pg, user_id, CONTENTS[:3])
    query = bag_of_words("posso usar LangSmith no trabalho?")
    with pg() as session:
        # Força o caminho pelo HNSW. Com o índice de user_id, o Postgres filtraria primeiro
        # (o certo para quem tem poucas memórias), e o problema não apareceria. O DROP é
        # desfeito no fim do bloco: a sessão fecha sem commit.
        session.execute(text("DROP INDEX ix_memories_user_id"))
        session.execute(text("SET LOCAL enable_seqscan = off"))
        plan = "\n".join(session.scalars(text(
            "explain select id from memories where user_id = :u "
            "order by embedding <=> cast(:q as vector) limit 5"
        ), {"u": user_id, "q": str(query)}))
        found = repo.search_memories(session, user_id, query, k=5, model=EMBED_MODEL)
    assert "ix_memories_embedding_hnsw" in plan
    assert sorted(m.content for m, _ in found) == sorted(CONTENTS[:3])


def test_memories_of_another_user_are_not_found(pg, user_id):
    with pg.begin() as session:
        other = repo.create_user(session, "Bruno").id
    add_all(pg, other)
    with pg() as session:
        assert repo.search_memories(session, user_id, bag_of_words("LangSmith"), k=5, model=EMBED_MODEL) == []


def test_hnsw_index_exists(pg):
    with pg() as session:
        definition = session.scalar(
            text("select indexdef from pg_indexes where indexname = 'ix_memories_embedding_hnsw'")
        )
    assert "hnsw" in definition and "vector_cosine_ops" in definition


def test_turn_on_postgres_sends_memory_and_records_it(pg, settings, user_id):
    add_all(pg, user_id)
    llm = FakeLLM()
    service = ChatService(pg, llm, settings)
    conv = service.create_conversation(user_id)
    service.send(conv.id, "posso usar LangSmith no trabalho?")

    assert "- O usuário não pode usar LangSmith no trabalho." in llm.stream_calls[-1][0]["content"]
    [turn_context] = service.get_turn_contexts(conv.id).values()
    assert service.get_sent_context(turn_context).built.messages == llm.stream_calls[-1]


def test_extraction_on_postgres(pg, settings, user_id):
    llm = FakeLLM()
    service = ChatService(pg, llm, settings)
    conv = service.create_conversation(user_id)
    service.send(conv.id, "moro em Curitiba")
    llm.extraction_reply = (
        '{"memories": [{"content": "O usuário mora em Curitiba.", "kind": "semantic",'
        ' "type": "fact", "importance": 3}]}'
    )
    report = service.extract_pending_memories(user_id)
    assert report.created == ["O usuário mora em Curitiba."] and report.error is None
    assert service.extract_pending_memories(user_id).conversations == 0
    assert [m.user_id for m in service.list_memories(user_id)] == [user_id]


def test_delete_user_data_on_postgres(pg, settings, user_id):
    service = ChatService(pg, FakeLLM(), settings)
    conv = service.create_conversation(user_id)
    service.send(conv.id, "oi")
    add_all(pg, user_id)
    service.delete_user_data(user_id)
    assert service.count_user_data(user_id) == (0, 0)
    assert service.get_user(user_id).name == "Ana"


# ---- busca por palavras (Etapa 3) ---------------------------------------------
def test_text_search_uses_portuguese_stems_and_any_term(pg, user_id):
    add_all(pg, user_id)
    query = "onde eu trabalhava com Java e Kotlin?"  # "trabalhava" e "trabalha": mesmo radical
    with pg() as session:
        found = repo.search_memories_by_text(session, user_id, query, bag_of_words(query), k=10, model=EMBED_MODEL)
    contents = [m.content for m, _, _ in found]
    # As duas que têm "trabalh"; a de Java, com dois termos, vem primeiro. Kotlin não está
    # em nenhuma: com E entre os termos, nada casaria.
    assert contents == ["O usuário trabalha com Java.", "O usuário não pode usar LangSmith no trabalho."]
    assert found[0][2] > found[1][2]
    assert found[0][1] == pytest.approx(repo._cosine(bag_of_words(contents[0]), bag_of_words(query)), abs=1e-5)


def test_text_search_of_only_stop_words_finds_nothing(pg, user_id):
    add_all(pg, user_id)
    with pg() as session:
        assert repo.search_memories_by_text(session, user_id, "e de que o", bag_of_words("x"), k=10, model=EMBED_MODEL) == []
        assert repo.describe_text_query(session, "e de que o") == ""
        assert repo.describe_text_query(session, "onde eu trabalho?") == "'onde' | 'trabalh'"


def test_text_search_goes_through_the_gin_index(pg, user_id):
    with pg() as session:
        session.execute(text("SET LOCAL enable_seqscan = off"))
        plan = "\n".join(session.scalars(text(
            "explain select id from memories where to_tsvector('portuguese', content) @@ "
            "to_tsquery('portuguese', 'trabalh')"
        )))
    assert "ix_memories_content_fts" in plan


def test_text_search_sees_only_the_user_and_the_filters(pg, user_id):
    with pg.begin() as session:
        other = repo.create_user(session, "Bruno").id
    add_all(pg, other)
    with pg() as session:
        assert repo.search_memories_by_text(session, user_id, "Java", bag_of_words("Java"), k=5, model=EMBED_MODEL) == []
        assert repo.search_memories_by_text(session, other, "Java", bag_of_words("Java"), k=5, model=EMBED_MODEL, kinds=["episodic"]) == []
        assert len(repo.search_memories_by_text(session, other, "Java", bag_of_words("Java"), k=5, model=EMBED_MODEL, types=["fact"])) == 1


def test_hybrid_turn_on_postgres(pg, settings, user_id):
    add_all(pg, user_id)
    service = ChatService(pg, FakeLLM(), settings)
    found, error = service.retrieve_memories(user_id, "posso usar LangSmith no trabalho?")
    assert error is None
    assert found[0].content == "O usuário não pode usar LangSmith no trabalho."
    assert (found[0].vector_rank, found[0].keyword_rank) == (1, 1) and found[0].fused == pytest.approx(1.0)


def test_turn_touches_sent_memories_on_postgres(pg, settings, user_id):
    add_all(pg, user_id)
    service = ChatService(pg, FakeLLM(), settings)
    conv = service.create_conversation(user_id)
    service.send(conv.id, "posso usar LangSmith no trabalho?")
    with pg() as session:
        memories = {m.content: m for m in repo.list_memories(session, user_id)}
    langsmith = memories["O usuário não pode usar LangSmith no trabalho."]
    assert langsmith.last_accessed_at is not None and langsmith.updated_at < langsmith.last_accessed_at
    assert memories["O usuário tem um gato chamado Tom."].last_accessed_at is None


def test_inactive_memories_are_not_searched_on_postgres(pg, user_id):
    add_all(pg, user_id)
    with pg.begin() as session:
        for m in repo.list_memories(session, user_id):
            if "LangSmith" in m.content:
                m.status = "superseded"
    with pg() as session:
        query = "posso usar LangSmith no trabalho?"
        vector = [m.content for m, _ in repo.search_memories(session, user_id, bag_of_words(query), k=10, model=EMBED_MODEL)]
        words = [m.content for m, _, _ in repo.search_memories_by_text(session, user_id, query, bag_of_words(query), k=10, model=EMBED_MODEL)]
    assert len(vector) == 3 and not any("LangSmith" in c for c in vector + words)


def test_supersede_and_delete_on_postgres(pg, settings, user_id):
    llm = FakeLLM()
    service = ChatService(pg, llm, settings)
    for content in ("O usuário programa em Python.", "O usuário programa em Go agora."):
        conv = service.create_conversation(user_id)
        service.send(conv.id, "oi")
        llm.extraction_reply = (
            '{"memories": [{"content": "%s", "kind": "semantic", "type": "fact", "importance": 3}]}' % content
        )
        llm.consolidation_reply = '{"action": "SUPERSEDE", "target": 1, "content": ""}'
        service.extract_pending_memories(user_id)
    old, new = sorted(service.list_memories(user_id), key=lambda m: m.id)
    assert (old.status, old.superseded_by) == ("superseded", new.id)
    found, _ = service.retrieve_memories(user_id, "o usuário programa em Python?")
    assert [m.id for m in found] == [new.id]
    service.delete_memory(new.id)
    [old] = service.list_memories(user_id)
    assert (old.status, old.superseded_by) == ("superseded", None)
    service.delete_user_data(user_id)  # a chave da memória para ela mesma não atrapalha
    assert service.count_user_data(user_id) == (0, 0)


def test_forgetting_on_postgres(pg, settings, user_id):
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    with pg.begin() as session:
        for content, fields in [
            ("O usuário almoçou macarrão.", {"kind": "episodic", "expires_at": now - timedelta(minutes=1)}),
            ("O usuário almoçou feijoada.", {"kind": "episodic", "expires_at": now + timedelta(days=1)}),
            ("O usuário almoçou sushi.", {"importance": 1, "last_accessed_at": now - timedelta(days=100)}),
        ]:
            repo.add_memory(session, Memory(**{"user_id": user_id, "kind": "semantic", "type": "event",
                                               "content": content, "importance": 3,
                                               "embedding": bag_of_words(content),
                                               "embedding_model": EMBED_MODEL, **fields}))
    service = ChatService(pg, FakeLLM(), settings)
    found, _ = service.retrieve_memories(user_id, "o usuário almoçou o quê?")
    assert sorted(m.content for m in found) == ["O usuário almoçou feijoada.", "O usuário almoçou sushi."]
    assert service.expire_memories(user_id) == ["O usuário almoçou macarrão.", "O usuário almoçou sushi."]
    found, _ = service.retrieve_memories(user_id, "o usuário almoçou o quê?")
    assert [m.content for m in found] == ["O usuário almoçou feijoada."]


def test_memories_of_another_embedding_model_are_not_searched_on_postgres(pg, user_id):
    add_all(pg, user_id)
    with pg.begin() as session:
        for m in repo.list_memories(session, user_id):
            if "LangSmith" in m.content:
                m.embedding_model = "outro-modelo"
    query = "posso usar LangSmith no trabalho?"
    with pg() as session:
        vector = [m.content for m, _ in repo.search_memories(session, user_id, bag_of_words(query), k=10, model=EMBED_MODEL)]
        words = [m.content for m, _, _ in repo.search_memories_by_text(session, user_id, query, bag_of_words(query), k=10, model=EMBED_MODEL)]
        assert repo.count_memories(session, user_id, EMBED_MODEL) == 3
        assert repo.count_by_other_model(session, user_id, EMBED_MODEL) == {"outro-modelo": 1}
    assert len(vector) == 3 and not any("LangSmith" in c for c in vector + words)
