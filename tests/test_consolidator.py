import json

import pytest
from conftest import EMBED_MODEL, FakeLLM, bag_of_words

from lma.db import repo
from lma.db.models import Memory
from lma.memory.consolidator import Neighbor, decide, parse

OLD = [Neighbor(10, "O usuário programa em Python.", 0.8), Neighbor(11, "O usuário mora em Curitiba.", 0.7)]


def reply(action: str, target: int = 0, content: str = "") -> str:
    return json.dumps({"action": action, "target": target, "content": content})


def memories_reply(*contents: str, kind: str = "semantic") -> str:
    return json.dumps(
        {"memories": [{"content": c, "kind": kind, "type": "fact", "importance": 4} for c in contents]}
    )


def add_memory(session_factory, user_id: int, content: str, **fields) -> int:
    with session_factory.begin() as session:
        return repo.add_memory(
            session,
            Memory(**{"user_id": user_id, "kind": "semantic", "type": "fact", "content": content,
                      "importance": 3, "embedding": bag_of_words(content),
                      "embedding_model": EMBED_MODEL, **fields}),
        ).id


def memories_by_content(service, user_id) -> dict[str, Memory]:
    return {m.content: m for m in service.list_memories(user_id)}


def extract_from_new_conversation(service, llm, user_id, *contents: str):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "uma mensagem qualquer")
    llm.extraction_reply = memories_reply(*contents)
    return service.extract_pending_memories(user_id)


# ---- leitura da resposta ------------------------------------------------------
def test_parse_valid_decisions():
    assert parse(reply("ADD"), OLD).action == "ADD"
    d = parse(reply("SUPERSEDE", 2), OLD)
    assert (d.action, d.target.ref) == ("SUPERSEDE", 11)
    d = parse(reply("UPDATE", 1, "  O usuário programa em  Python e Go. "), OLD)
    assert (d.action, d.target.ref, d.content) == ("UPDATE", 10, "O usuário programa em Python e Go.")
    assert parse(reply("NOOP", 1, "ignorado"), OLD).content == ""


@pytest.mark.parametrize(
    "text",
    [
        "não é JSON",
        reply("DELETE", 1),
        reply("NOOP", 0),  # sem alvo
        reply("SUPERSEDE", 3),  # alvo que não existe
        reply("UPDATE", 1, "  "),  # juntar sem texto
        json.dumps({"action": "NOOP", "target": True, "content": ""}),
    ],
)
def test_parse_unusable_replies(text):
    assert parse(text, OLD) is None


# ---- decisão ---------------------------------------------------------------------
def test_no_neighbors_is_add_without_the_model():
    llm = FakeLLM()
    assert decide(llm, "O usuário programa em Go.", "semantic", []).action == "ADD"
    assert llm.consolidate_calls == []


def test_same_text_is_noop_without_the_model():
    llm = FakeLLM()
    d = decide(llm, "o usuário  programa em Python", "semantic", OLD)
    assert (d.action, d.target.ref, d.asked_model) == ("NOOP", 10, False)
    assert llm.consolidate_calls == []


def test_neighbors_and_kinds_go_to_the_model():
    llm = FakeLLM()
    llm.consolidation_reply = reply("SUPERSEDE", 1)
    d = decide(llm, "O usuário migrou para Go.", "semantic", OLD)
    assert (d.action, d.target.ref, d.asked_model) == ("SUPERSEDE", 10, True)
    user = llm.consolidate_calls[0][1]["content"]
    assert "1. (fato permanente) O usuário programa em Python." in user
    assert "Memória nova (fato permanente): O usuário migrou para Go." in user


def test_invalid_reply_falls_back_to_add():
    llm = FakeLLM()
    llm.consolidation_reply = "{}"
    d = decide(llm, "O usuário migrou para Go.", "semantic", OLD)
    assert d.action == "ADD" and d.asked_model and "inválida" in d.fallback


def test_update_across_kinds_falls_back_to_add():
    llm = FakeLLM()
    llm.consolidation_reply = reply("UPDATE", 1, "O usuário programa em Python e programou em Go em 15/11/2026.")
    d = decide(llm, "Em 15/11/2026, o usuário programou em Go.", "episodic", OLD)
    assert d.action == "ADD" and d.fallback == "UPDATE entre naturezas diferentes"


def test_update_that_joins_two_facts_falls_back_to_add():
    llm = FakeLLM()
    llm.consolidation_reply = reply("UPDATE", 2, "O usuário mora em Curitiba e trabalha na Acme Logística.")
    d = decide(llm, "O usuário trabalha na Acme Logística.", "semantic", OLD)
    assert d.action == "ADD" and d.fallback.startswith("UPDATE juntaria fatos diferentes")


def test_update_that_changes_nothing_is_noop():
    llm = FakeLLM()
    llm.consolidation_reply = reply("UPDATE", 2, "O usuário mora em Curitiba")
    d = decide(llm, "O usuário mora na cidade de Curitiba.", "semantic", OLD)
    assert (d.action, d.target.ref) == ("NOOP", 11)


def test_model_failure_propagates():
    llm = FakeLLM()
    llm.consolidation_reply = ConnectionError("LM Studio fora")
    with pytest.raises(ConnectionError):
        decide(llm, "O usuário migrou para Go.", "semantic", OLD)


# ---- na extração -----------------------------------------------------------------
def test_supersede_keeps_the_old_memory_out_of_the_search(service, llm, user_id):
    extract_from_new_conversation(service, llm, user_id, "O usuário programa em Python.")
    llm.consolidation_reply = reply("SUPERSEDE", 1)
    report = extract_from_new_conversation(service, llm, user_id, "O usuário programa em Go agora.")

    assert report.superseded == [("O usuário programa em Python.", "O usuário programa em Go agora.")]
    assert report.created == [] and report.consolidation_calls == 1
    memories = memories_by_content(service, user_id)
    old, new = memories["O usuário programa em Python."], memories["O usuário programa em Go agora."]
    assert (old.status, old.superseded_by) == ("superseded", new.id)
    assert new.status == "active"
    found, _ = service.retrieve_memories(user_id, "o usuário programa em Python?")
    assert [m.content for m in found] == ["O usuário programa em Go agora."]


def test_repeating_a_fact_creates_no_duplicate(service, llm, user_id):
    extract_from_new_conversation(service, llm, user_id, "O usuário programa em Python.")
    report = extract_from_new_conversation(service, llm, user_id, "O usuário programa em Python.")
    assert report.skipped == ["O usuário programa em Python."] and report.consolidation_calls == 0
    assert len(service.list_memories(user_id)) == 1


def test_update_writes_the_merged_text_as_a_new_memory(service, llm, user_id):
    old_id = add_memory(service.session_factory, user_id, "O usuário programa em Python.", type="preference", importance=5)
    llm.consolidation_reply = reply("UPDATE", 1, "O usuário programa em Python e em Go.")
    report = extract_from_new_conversation(service, llm, user_id, "O usuário programa em Python e Go.")

    assert report.updated == [("O usuário programa em Python.", "O usuário programa em Python e em Go.")]
    memories = memories_by_content(service, user_id)
    merged = memories["O usuário programa em Python e em Go."]
    assert "O usuário programa em Python e Go." not in memories  # o texto da extração não é gravado
    assert (merged.type, merged.importance, merged.status) == ("preference", 5, "active")
    assert list(merged.embedding) == bag_of_words("O usuário programa em Python e em Go.")
    assert memories["O usuário programa em Python."].superseded_by == merged.id
    assert merged.id != old_id


def test_memories_of_the_same_batch_are_not_compared_with_each_other(service, llm, user_id):
    """Saíram do mesmo trecho ao mesmo tempo: uma não torna a outra obsoleta. Só o texto
    repetido é descartado."""
    report = extract_from_new_conversation(
        service, llm, user_id, "O usuário programa em Python.", "O usuário programa em Python 3.", "o usuário programa em Python"
    )
    assert report.created == ["O usuário programa em Python.", "O usuário programa em Python 3."]
    assert report.skipped == ["o usuário programa em Python"]
    assert llm.consolidate_calls == []


def test_two_memories_of_a_batch_cannot_retire_the_same_one(service, llm, user_id):
    add_memory(service.session_factory, user_id, "O usuário programa em Python.")
    llm.consolidation_reply = [reply("SUPERSEDE", 1)]  # a segunda já não vê a substituída
    report = extract_from_new_conversation(
        service, llm, user_id, "O usuário programa em Go agora.", "O usuário programa em Go e Rust agora."
    )
    assert report.superseded == [("O usuário programa em Python.", "O usuário programa em Go agora.")]
    assert report.created == ["O usuário programa em Go e Rust agora."]


def test_consolidation_failure_writes_nothing_and_retries_later(service, llm, user_id):
    add_memory(service.session_factory, user_id, "O usuário programa em Python.")
    llm.consolidation_reply = ConnectionError("LM Studio fora")
    report = extract_from_new_conversation(service, llm, user_id, "O usuário programa em Go agora.", "O usuário mora em Curitiba.")
    assert "LM Studio fora" in report.error and report.created == []
    assert len(service.list_memories(user_id)) == 1  # nem a de Curitiba, que não tinha vizinha

    llm.consolidation_reply = reply("ADD")
    report = service.extract_pending_memories(user_id)  # o marcador não andou: lê de novo
    assert report.created == ["O usuário programa em Go agora.", "O usuário mora em Curitiba."]


def test_unrelated_memory_is_added_without_the_model(service, llm, user_id):
    add_memory(service.session_factory, user_id, "O usuário programa em Python.")
    report = extract_from_new_conversation(service, llm, user_id, "Tem um gato chamado Tom.")
    assert report.created == ["Tem um gato chamado Tom."] and llm.consolidate_calls == []


# ---- situação na página --------------------------------------------------------
def test_reactivate_and_delete_the_replacement(service, llm, user_id):
    extract_from_new_conversation(service, llm, user_id, "O usuário programa em Python.")
    llm.consolidation_reply = reply("SUPERSEDE", 1)
    extract_from_new_conversation(service, llm, user_id, "O usuário programa em Go agora.")
    memories = memories_by_content(service, user_id)
    old, new = memories["O usuário programa em Python."], memories["O usuário programa em Go agora."]

    assert [m.id for m in service.list_memories(user_id, status="superseded")] == [old.id]
    service.delete_memory(new.id)
    old = service.list_memories(user_id)[0]
    assert (old.status, old.superseded_by) == ("superseded", None)
    service.reactivate_memory(old.id)
    assert service.list_memories(user_id, status="active")[0].id == old.id


# ---- consolidar as que já existem ----------------------------------------------------
def test_consolidate_existing_memories(service, llm, user_id):
    sf = service.session_factory
    python = add_memory(sf, user_id, "O usuário programa em Python.")
    repeated = add_memory(sf, user_id, "O usuário programa em Python.")
    cat = add_memory(sf, user_id, "Tem um gato chamado Tom.")
    go = add_memory(sf, user_id, "O usuário programa em Go agora.")
    llm.consolidation_reply = [reply("SUPERSEDE", 1)]  # só a de Go chega ao modelo
    calls = []

    report = service.consolidate_memories(user_id, progress=lambda done, total: calls.append((done, total)))

    assert report.skipped == ["O usuário programa em Python."]
    assert report.superseded == [("O usuário programa em Python.", "O usuário programa em Go agora.")]
    assert report.consolidation_calls == 1 and report.error is None
    status = {m.id: (m.status, m.superseded_by) for m in service.list_memories(user_id)}
    assert status == {
        python: ("superseded", go), repeated: ("superseded", python), cat: ("active", None), go: ("active", None)
    }
    assert calls[-1] == (4, 4)


def test_consolidate_existing_update_and_failure(service, llm, user_id):
    sf = service.session_factory
    python = add_memory(sf, user_id, "O usuário programa em Python.")
    both = add_memory(sf, user_id, "O usuário programa em Python e Go.")
    go = add_memory(sf, user_id, "O usuário programa em Go agora.")
    llm.consolidation_reply = [reply("UPDATE", 1, "O usuário programa em Python e em Go."), ConnectionError("fora")]

    report = service.consolidate_memories(user_id)

    assert report.updated == [("O usuário programa em Python.", "O usuário programa em Python e em Go.")]
    assert "fora" in report.error  # a de Go viu a juntada e parou; a junção feita antes fica
    assert "O usuário programa em Python e em Go." in llm.consolidate_calls[-1][1]["content"]
    memories = memories_by_content(service, user_id)
    merged = memories["O usuário programa em Python e em Go."]
    assert memories["O usuário programa em Python."].superseded_by == merged.id
    assert memories["O usuário programa em Python e Go."].superseded_by == merged.id
    assert memories["O usuário programa em Go agora."].status == "active"


def test_consolidate_sees_older_neighbors_behind_newer_ones(service, llm, user_id):
    """As mais novas, ainda não visitadas, são mais parecidas com a primeira visitada que a
    própria; mesmo assim a comparação acha a mais antiga."""
    sf = service.session_factory
    old = add_memory(sf, user_id, "O usuário programa em Python e Rust.")
    newer = [add_memory(sf, user_id, "O usuário programa em Python 3.") for _ in range(3)]
    llm.consolidation_reply = [reply("NOOP", 1), reply("ADD"), reply("ADD")]
    service.consolidate_memories(user_id)
    assert "O usuário programa em Python e Rust." in llm.consolidate_calls[0][1]["content"]
    assert service.list_memories(user_id, status="superseded")[-1].id == newer[0]
