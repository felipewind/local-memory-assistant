import json
from datetime import datetime, timedelta, timezone

from conftest import EMBED_MODEL, bag_of_words

from lma.db import repo
from lma.db.models import Memory
from lma.memory.forgetting import Forgetting

NOW = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)
RULES = Forgetting(episodic_ttl_days=180, max_importance=2, unused_days=90)


def add_memory(session_factory, user_id: int, content: str, **fields) -> int:
    with session_factory.begin() as session:
        return repo.add_memory(
            session,
            Memory(**{"user_id": user_id, "kind": "semantic", "type": "fact", "content": content,
                      "importance": 3, "embedding": bag_of_words(content),
                      "embedding_model": EMBED_MODEL, **fields}),
        ).id


def test_only_low_importance_episodic_memories_get_a_validity():
    assert RULES.expires_at("episodic", 2, NOW) == NOW + timedelta(days=180)
    assert RULES.expires_at("episodic", 3, NOW) is None
    assert RULES.expires_at("semantic", 1, NOW) is None


def test_extraction_sets_the_validity(service, llm, user_id):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "oi")
    llm.extraction_reply = json.dumps({"memories": [
        {"content": "Em 15/11/2026, o usuário almoçou macarrão.", "kind": "episodic", "type": "event", "importance": 1},
        {"content": "Em 15/11/2026, o usuário mudou de emprego.", "kind": "episodic", "type": "event", "importance": 5},
    ]})
    service.extract_pending_memories(user_id)
    validity = {m.content: m.expires_at for m in service.list_memories(user_id)}
    lunch = validity["Em 15/11/2026, o usuário almoçou macarrão."]
    assert lunch is not None and abs((lunch - datetime.now()).days - 180) <= 1  # SQLite: sem fuso, UTC
    assert validity["Em 15/11/2026, o usuário mudou de emprego."] is None


def test_expire_marks_the_due_and_the_unused(service, session_factory, user_id):
    due = add_memory(session_factory, user_id, "Vencida", kind="episodic", expires_at=NOW - timedelta(hours=1))
    not_due = add_memory(session_factory, user_id, "Ainda vale", kind="episodic", expires_at=NOW + timedelta(days=1))
    unused = add_memory(session_factory, user_id, "Sem uso", importance=2, last_accessed_at=NOW - timedelta(days=91))
    used = add_memory(session_factory, user_id, "Usada", importance=2, last_accessed_at=NOW - timedelta(days=10))
    important = add_memory(session_factory, user_id, "Importante", importance=3, last_accessed_at=NOW - timedelta(days=900))
    superseded = add_memory(session_factory, user_id, "Substituída", status="superseded", expires_at=NOW - timedelta(days=1))

    assert service.expire_memories(user_id, now=NOW) == ["Vencida", "Sem uso"]

    status = {m.id: m.status for m in service.list_memories(user_id)}
    assert status == {due: "expired", not_due: "active", unused: "expired", used: "active",
                      important: "active", superseded: "superseded"}


def test_never_sent_counts_from_creation(service, session_factory, user_id):
    add_memory(session_factory, user_id, "Nunca enviada", importance=1)
    assert service.expire_memories(user_id, now=datetime.now(timezone.utc) + timedelta(days=89)) == []
    assert service.expire_memories(user_id, now=datetime.now(timezone.utc) + timedelta(days=91)) == ["Nunca enviada"]


def test_search_ignores_a_due_memory_before_it_is_marked(service, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário almoçou macarrão.", kind="episodic",
               expires_at=datetime.now(timezone.utc) - timedelta(minutes=1))
    found, _ = service.retrieve_memories(user_id, "o usuário almoçou macarrão?")
    assert found == []
    assert service.list_memories(user_id)[0].status == "active"


def test_new_conversation_trigger_expires_and_reports(service, session_factory, user_id):
    add_memory(session_factory, user_id, "Vencida", kind="episodic", expires_at=datetime.now(timezone.utc) - timedelta(days=1))
    report = service.extract_pending_memories(user_id)
    assert report.expired == ["Vencida"]
    assert service.last_extractions[user_id].expired == ["Vencida"]


def test_reactivate_renews_an_expired_memory(service, session_factory, user_id):
    memory_id = add_memory(session_factory, user_id, "Sem uso", importance=1, status="expired",
                           last_accessed_at=NOW - timedelta(days=400), expires_at=NOW - timedelta(days=1))
    service.reactivate_memory(memory_id)
    [m] = service.list_memories(user_id)
    assert (m.status, m.expires_at) == ("active", None)
    assert service.expire_memories(user_id) == []  # o reativar conta como acesso


def test_update_memory_sets_or_keeps_the_validity(service, session_factory, user_id):
    memory_id = add_memory(session_factory, user_id, "Algo", kind="episodic", expires_at=NOW)
    service.update_memory(memory_id, "Algo", "episodic", "event", 3)
    assert service.list_memories(user_id)[0].expires_at is not None  # omitido: fica
    service.update_memory(memory_id, "Algo", "episodic", "event", 3, None)
    assert service.list_memories(user_id)[0].expires_at is None
