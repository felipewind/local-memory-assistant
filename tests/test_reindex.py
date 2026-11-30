"""Modelo de embedding gravado em cada memória: a busca só vê as do modelo atual, e a
reindexação traz as outras de volta."""

import json

from conftest import EMBED_MODEL, bag_of_words

from lma import reindexar
from lma.chat_service import REINDEX_BATCH
from lma.db import repo
from lma.db.models import Memory

OLD_MODEL = "text-embedding-modelo-antigo"


def add_memory(session_factory, user_id: int, content: str, model: str = OLD_MODEL, **fields) -> int:
    with session_factory.begin() as session:
        return repo.add_memory(
            session,
            Memory(**{"user_id": user_id, "kind": "semantic", "type": "fact", "content": content, "importance": 3,
                      "embedding": bag_of_words(content), "embedding_model": model, **fields}),
        ).id


def memories_reply(*contents: str) -> str:
    return json.dumps(
        {"memories": [{"content": c, "kind": "semantic", "type": "fact", "importance": 3} for c in contents]}
    )


def extract(service, llm, user_id, *contents: str):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "uma mensagem qualquer")
    llm.extraction_reply = memories_reply(*contents)
    return service.extract_pending_memories(user_id)


def test_memory_of_another_model_is_out_of_the_search(service, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário gosta de Python.")
    assert service.search_memories(user_id, "o usuário gosta de Python?").hits == []
    found, error = service.retrieve_memories(user_id, "o usuário gosta de Python?")
    assert found == [] and error is None
    status = service.embedding_status(user_id)
    assert (status.current, status.outdated, status.count) == (EMBED_MODEL, {OLD_MODEL: 1}, 1)


def test_memory_of_another_model_is_not_a_neighbor_of_the_consolidator(service, llm, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário mora em Curitiba.")
    report = extract(service, llm, user_id, "O usuário mora em Curitiba.")
    # Com a antiga entre as vizinhas, o texto igual viraria NOOP sem chamar o modelo.
    assert report.created == ["O usuário mora em Curitiba."] and report.skipped == []
    assert llm.consolidate_calls == []


def test_consolidate_ignores_memories_of_another_model(service, llm, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário mora em Curitiba.")
    add_memory(session_factory, user_id, "O usuário mora em Curitiba.", model=EMBED_MODEL)
    report = service.consolidate_memories(user_id)
    assert report.skipped == [] and report.error is None
    assert {m.status for m in service.list_memories(user_id)} == {"active"}


def test_reindex_brings_the_memory_back(service, llm, session_factory, user_id):
    memory_id = add_memory(session_factory, user_id, "O usuário gosta de Python.")
    add_memory(session_factory, user_id, "O usuário mora em Curitiba.", model=EMBED_MODEL)
    with session_factory() as session:
        before = repo.get_memory(session, memory_id).updated_at
    llm.embed_calls.clear()
    progress = []
    report = service.reindex_memories(user_id, progress=lambda done, total: progress.append((done, total)))
    assert (report.total, report.done, report.error) == (1, 1, None)
    assert progress == [(0, 1), (1, 1)]
    assert llm.embed_calls == [(["O usuário gosta de Python."], "passage")]  # só a de outro modelo
    with session_factory() as session:
        memory = repo.get_memory(session, memory_id)
        assert memory.embedding_model == EMBED_MODEL and memory.updated_at == before
    assert service.embedding_status(user_id).count == 0
    assert [h.memory.id for h in service.search_memories(user_id, "o usuário gosta de Python?").hits][0] == memory_id
    # everything=True recalcula também as do modelo atual.
    assert service.reindex_memories(user_id, everything=True).done == 2


def test_reindex_includes_superseded_and_expired(service, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário usa Python.", status="superseded")
    add_memory(session_factory, user_id, "O usuário almoçou sushi.", status="expired")
    assert service.reindex_memories(user_id).done == 2
    assert {m.embedding_model for m in service.list_memories(user_id)} == {EMBED_MODEL}


def test_reindex_only_touches_the_user(service, session_factory, user_id):
    other = service.create_user("Bruno").id
    add_memory(session_factory, other, "O usuário usa Go.")
    assert service.reindex_memories(user_id).total == 0
    assert service.embedding_status(other).count == 1


def test_provider_failure_in_the_middle_does_not_write_the_batch(service, llm, session_factory, user_id):
    for i in range(REINDEX_BATCH + 6):
        add_memory(session_factory, user_id, f"O usuário tem o fato número {i}.")
    original = llm.embed
    calls = []

    def flaky(texts, kind):
        calls.append(len(texts))
        if len(calls) == 2:
            raise ConnectionError("provedor fora")
        return original(texts, kind)

    llm.embed = flaky
    report = service.reindex_memories(user_id)
    assert calls == [REINDEX_BATCH, 6]
    assert (report.total, report.done) == (REINDEX_BATCH + 6, REINDEX_BATCH)
    assert report.error == "ConnectionError: provedor fora"
    assert service.embedding_status(user_id).outdated == {OLD_MODEL: 6}  # o segundo lote não gravou nada
    llm.embed = original
    assert service.reindex_memories(user_id).done == 6  # na próxima, só o que faltou


def test_extraction_writes_the_current_model(service, llm, user_id):
    extract(service, llm, user_id, "O usuário mora em Curitiba.")
    [memory] = service.list_memories(user_id)
    assert memory.embedding_model == EMBED_MODEL


def test_editing_writes_the_current_model(service, llm, session_factory, user_id):
    changed = add_memory(session_factory, user_id, "O usuário usa Python.")
    same_text = add_memory(session_factory, user_id, "O usuário mora em Curitiba.")
    service.update_memory(changed, "O usuário usa Python 3.", "semantic", "fact", 3)
    llm.embed_calls.clear()
    # Mesmo sem mudar o texto, a de outro modelo é recalculada ao salvar.
    service.update_memory(same_text, "O usuário mora em Curitiba.", "semantic", "fact", 4)
    assert llm.embed_calls == [(["O usuário mora em Curitiba."], "passage")]
    assert {m.embedding_model for m in service.list_memories(user_id)} == {EMBED_MODEL}


def test_consolidator_update_writes_the_current_model(service, llm, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário tem um filho.", model=EMBED_MODEL)
    llm.consolidation_reply = '{"action": "UPDATE", "target": 1, "content": "O usuário tem um filho, Pedro."}'
    report = extract(service, llm, user_id, "O usuário tem um filho chamado Pedro.")
    assert report.updated
    merged = next(m for m in service.list_memories(user_id) if m.status == "active")
    assert (merged.content, merged.embedding_model) == ("O usuário tem um filho, Pedro.", EMBED_MODEL)


def test_consolidate_update_writes_the_current_model(service, llm, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário tem um filho.", model=EMBED_MODEL)
    add_memory(session_factory, user_id, "O usuário tem um filho chamado Pedro.", model=EMBED_MODEL)
    llm.consolidation_reply = '{"action": "UPDATE", "target": 1, "content": "O usuário tem um filho, Pedro."}'
    report = service.consolidate_memories(user_id)
    assert report.updated and report.error is None
    [merged] = service.list_memories(user_id, status="active")
    assert (merged.content, merged.embedding_model) == ("O usuário tem um filho, Pedro.", EMBED_MODEL)


def test_cli_reindexes_every_user(monkeypatch, capsys, service, llm, session_factory, settings, user_id):
    other = service.create_user("Bruno").id
    add_memory(session_factory, user_id, "O usuário usa Python.")
    add_memory(session_factory, other, "O usuário usa Go.")
    monkeypatch.setattr(reindexar, "get_settings", lambda: settings)
    monkeypatch.setattr(reindexar, "make_session_factory", lambda url: session_factory)
    monkeypatch.setattr(reindexar.providers, "make_llm", lambda s: llm)
    assert reindexar.main([]) == 0
    out = capsys.readouterr().out
    assert "Ana: 1 de 1" in out and "Bruno: 1 de 1" in out
    assert service.embedding_status(user_id).count == service.embedding_status(other).count == 0
    assert reindexar.main([]) == 0
    assert "nada a reindexar" in capsys.readouterr().out
