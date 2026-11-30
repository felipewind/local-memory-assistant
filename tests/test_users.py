"""Usuários: cada um vê só as próprias conversas e memórias, e pode apagar tudo o que é seu."""

import json

import pytest
from conftest import EMBED_MODEL, bag_of_words

from lma.db import repo
from lma.db.models import Memory, Message, TurnContext


def add_memory(session_factory, user_id: int, content: str) -> int:
    with session_factory.begin() as session:
        return repo.add_memory(
            session,
            Memory(
                user_id=user_id, kind="semantic", type="fact", content=content, importance=3,
                embedding=bag_of_words(content), embedding_model=EMBED_MODEL,
            ),
        ).id


def memories_reply(*contents: str) -> str:
    return json.dumps(
        {"memories": [{"content": c, "kind": "semantic", "type": "fact", "importance": 3} for c in contents]}
    )


@pytest.fixture
def other_id(service):
    return service.create_user("Bruno").id


# ---- cadastro -------------------------------------------------------------
def test_create_and_list_users_sorted_by_name(service):
    service.create_user("carla")
    service.create_user("  Bruno   Souza ")
    service.create_user("Ana")
    assert [u.name for u in service.list_users()] == ["Ana", "Bruno Souza", "carla"]


def test_duplicate_name_is_refused_ignoring_case(service, user_id):
    with pytest.raises(ValueError, match="Já existe"):
        service.create_user(" ana ")
    assert len(service.list_users()) == 1


@pytest.mark.parametrize("name", ["", "   ", None])
def test_empty_name_is_refused(service, name):
    with pytest.raises(ValueError):
        service.create_user(name)


def test_too_long_name_is_refused(service):
    with pytest.raises(ValueError, match="no máximo"):
        service.create_user("x" * 101)


# ---- separação ------------------------------------------------------------
def test_conversations_are_per_user(service, user_id, other_id):
    mine = service.create_conversation(user_id)
    theirs = service.create_conversation(other_id)
    assert [c.id for c in service.list_conversations(user_id)] == [mine.id]
    assert [c.id for c in service.list_conversations(other_id)] == [theirs.id]


def test_memories_are_listed_per_user(service, session_factory, user_id, other_id):
    add_memory(session_factory, user_id, "O usuário trabalha com Java.")
    add_memory(session_factory, other_id, "O usuário trabalha com Go.")
    assert [m.content for m in service.list_memories(user_id)] == ["O usuário trabalha com Java."]
    assert [m.content for m in service.list_memories(other_id)] == ["O usuário trabalha com Go."]


def test_turn_retrieves_only_memories_of_the_conversation_owner(service, llm, session_factory, user_id, other_id):
    add_memory(session_factory, other_id, "O usuário não pode usar LangSmith no trabalho.")
    add_memory(session_factory, user_id, "O usuário tem um gato chamado Tom.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "posso usar LangSmith no trabalho?")

    assert [m.content for m in service.last_turn.memories] == ["O usuário tem um gato chamado Tom."]
    assert "LangSmith no trabalho." not in llm.stream_calls[-1][0]["content"]


def test_extraction_stores_memory_for_the_conversation_owner(service, llm, user_id, other_id):
    mine = service.create_conversation(user_id)
    service.send(mine.id, "moro em Curitiba")
    theirs = service.create_conversation(other_id)
    service.send(theirs.id, "moro em Recife")
    llm.extraction_reply = memories_reply("O usuário mora em Curitiba.")

    report = service.extract_pending_memories(user_id)

    assert report.conversations == 1 and len(llm.extract_calls) == 1
    assert "moro em Recife" not in llm.extract_calls[0][1]["content"]
    [memory] = service.list_memories(user_id)
    assert memory.user_id == user_id and memory.source_conversation_id == mine.id
    assert service.list_memories(other_id) == []
    # a conversa do Bruno continua pendente, para quando ele abrir uma conversa nova
    assert service.extract_pending_memories(other_id).conversations == 1
    assert set(service.last_extractions) == {user_id, other_id}


# ---- apagar tudo ----------------------------------------------------------
def test_delete_user_data_removes_everything_of_the_user_only(service, session_factory, user_id, other_id):
    mine = service.create_conversation(user_id)
    service.send(mine.id, "oi")
    add_memory(session_factory, user_id, "O usuário trabalha com Java.")
    theirs = service.create_conversation(other_id)
    service.send(theirs.id, "olá")
    add_memory(session_factory, other_id, "O usuário trabalha com Go.")
    service.extract_pending_memories(user_id)
    assert service.count_user_data(user_id) == (1, 1)

    service.delete_user_data(user_id)

    assert service.count_user_data(user_id) == (0, 0)
    assert service.get_user(user_id).name == "Ana"  # o usuário fica
    assert user_id not in service.last_extractions
    with session_factory() as session:
        assert repo.list_messages(session, mine.id) == []
        assert session.query(TurnContext).filter_by(conversation_id=mine.id).count() == 0
        # nada do outro usuário foi tocado
        assert [m.content for m in repo.list_messages(session, theirs.id)] == ["olá", "resposta 2"]
        assert session.query(Message).count() == 2
    assert service.count_user_data(other_id) == (1, 1)
    assert len(service.get_turn_contexts(theirs.id)) == 1


def test_delete_user_data_forgets_last_turn_of_deleted_conversation(service, user_id, other_id):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "oi")
    service.delete_user_data(other_id)
    assert service.last_turn is not None  # era de outro usuário
    service.delete_user_data(user_id)
    assert service.last_turn is None


def test_delete_user_data_without_data(service, user_id):
    service.delete_user_data(user_id)
    assert service.count_user_data(user_id) == (0, 0)


# ---- excluir usuário ------------------------------------------------------
def test_delete_user_removes_the_user_and_everything_of_theirs(service, session_factory, user_id, other_id):
    mine = service.create_conversation(user_id)
    service.send(mine.id, "oi")
    add_memory(session_factory, user_id, "O usuário trabalha com Java.")
    theirs = service.create_conversation(other_id)
    service.send(theirs.id, "olá")
    add_memory(session_factory, other_id, "O usuário trabalha com Go.")
    service.extract_pending_memories(user_id)

    service.delete_user(user_id)

    assert [u.name for u in service.list_users()] == ["Bruno"]
    with pytest.raises(LookupError):
        service.get_user(user_id)
    assert user_id not in service.last_extractions
    with session_factory() as session:
        assert session.query(Memory).filter_by(user_id=user_id).count() == 0
        assert repo.list_messages(session, mine.id) == []
        assert session.query(TurnContext).filter_by(conversation_id=mine.id).count() == 0
        assert session.query(Message).count() == 2  # as do outro usuário
    assert service.count_user_data(other_id) == (1, 1)


def test_delete_user_forgets_last_turn_of_deleted_conversation(service, user_id, other_id):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "oi")
    service.delete_user(other_id)
    assert service.last_turn is not None  # era de outro usuário
    service.delete_user(user_id)
    assert service.last_turn is None


def test_deleted_user_name_can_be_reused(service, user_id):
    service.delete_user(user_id)
    assert service.create_user("ana").name == "ana"


# ---- renomear conversa ----------------------------------------------------
def test_rename_conversation_normalizes_spaces(service, user_id):
    conv = service.create_conversation(user_id)
    service.rename_conversation(conv.id, "  Viagem   para Gramado ")
    assert service.get_conversation(conv.id).title == "Viagem para Gramado"


@pytest.mark.parametrize("title", ["", "   ", "x" * 81])
def test_rename_conversation_refuses_empty_or_long_title(service, user_id, title):
    conv = service.create_conversation(user_id)
    with pytest.raises(ValueError):
        service.rename_conversation(conv.id, title)
    assert service.get_conversation(conv.id).title == "Nova conversa"


def test_first_turn_does_not_overwrite_a_given_title(service, user_id):
    conv = service.create_conversation(user_id)
    service.rename_conversation(conv.id, "Meu projeto")
    service.send(conv.id, "vamos começar")
    assert service.get_conversation(conv.id).title == "Meu projeto"
