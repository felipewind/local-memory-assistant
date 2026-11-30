import json
from datetime import datetime, timedelta, timezone

import pytest
from conftest import EMBED_MODEL, FakeLLM, bag_of_words

from lma import prompts
from lma.chat_service import ChatService
from lma.db import repo
from lma.db.models import Memory


def memories_reply(*contents: str, kind: str = "semantic", type: str = "fact") -> str:
    return json.dumps(
        {"memories": [{"content": c, "kind": kind, "type": type, "importance": 4} for c in contents]}
    )


def add_memory(
    session_factory, user_id: int, content: str, conversation_id: int | None = None, **fields
) -> int:
    with session_factory.begin() as session:
        return repo.add_memory(
            session,
            Memory(
                **{
                    "user_id": user_id,
                    "kind": "semantic",
                    "type": "fact",
                    "content": content,
                    "importance": 3,
                    "embedding": bag_of_words(content),
                    "embedding_model": EMBED_MODEL,
                    "source_conversation_id": conversation_id,
                    **fields,
                }
            ),
        ).id


def summarizing_service(session_factory, settings) -> tuple[ChatService, FakeLLM]:
    # disponível = 1000 - 100 = 900; limite = 450 → 500 + 5 tokens dispara o resumo
    llm = FakeLLM(context_length=1000, prompt_tokens=500)
    return ChatService(session_factory, llm, settings), llm


# ---- extração ---------------------------------------------------------------
def test_summary_extracts_only_messages_that_left_the_window(session_factory, settings, user_id):
    service, llm = summarizing_service(session_factory, settings)
    llm.extraction_reply = memories_reply("O usuário trabalha com Java.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "p1 trabalho com Java")
    assert llm.extract_calls == []  # nada resumido, nada extraído
    service.send(conv.id, "p2")  # resume p1/resposta 1

    [call] = llm.extract_calls
    transcript = call[1]["content"]
    assert "Usuário: p1 trabalho com Java" in transcript and "p2" not in transcript
    stored = service.get_messages(conv.id)
    conversation = service.get_conversation(conv.id)
    assert conversation.extracted_up_to_message_id == stored[1].id == conversation.summarized_up_to_message_id

    [memory] = service.list_memories(user_id)
    assert memory.content == "O usuário trabalha com Java."
    assert memory.source_conversation_id == conv.id
    assert service.last_turn.extraction.created == ["O usuário trabalha com Java."]
    assert (["O usuário trabalha com Java."], "passage") in llm.embed_calls


def test_new_conversation_extracts_what_is_still_in_the_window(service, llm, user_id):
    first = service.create_conversation(user_id)
    service.send(first.id, "não posso usar LangSmith")
    llm.extraction_reply = memories_reply("O usuário não pode usar LangSmith.", type="constraint")

    report = service.extract_pending_memories(user_id)

    assert report.created == ["O usuário não pode usar LangSmith."] and report.conversations == 1
    assert service.last_extractions[user_id] is report
    last = service.get_messages(first.id)[-1]
    assert service.get_conversation(first.id).extracted_up_to_message_id == last.id


def test_nothing_is_extracted_twice(service, llm, user_id):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "oi")
    service.extract_pending_memories(user_id)
    assert len(llm.extract_calls) == 1
    service.extract_pending_memories(user_id)
    assert len(llm.extract_calls) == 1  # nada novo
    service.send(conv.id, "de novo")
    service.extract_pending_memories(user_id)
    assert len(llm.extract_calls) == 2
    assert "oi" not in llm.extract_calls[1][1]["content"]


def test_empty_conversations_are_not_pending(service, llm, user_id):
    service.create_conversation(user_id)
    report = service.extract_pending_memories(user_id)
    assert report.conversations == 0 and llm.extract_calls == []


def test_failed_extraction_keeps_summary_and_retries_later(session_factory, settings, user_id):
    service, llm = summarizing_service(session_factory, settings)
    llm.extraction_reply = "não sei responder em JSON"
    conv = service.create_conversation(user_id)
    service.send(conv.id, "p1")
    service.send(conv.id, "p2")

    conversation = service.get_conversation(conv.id)
    assert conversation.summary == "RESUMO 1"  # o resumo ficou
    assert conversation.extracted_up_to_message_id is None  # o marcador não andou
    assert service.last_turn.extraction.error
    assert service.list_memories(user_id) == []

    # no próximo gatilho, as mesmas mensagens são lidas de novo
    llm.extraction_reply = memories_reply("O usuário estuda memória para LLMs.")
    service.extract_pending_memories(user_id)
    assert "Usuário: p1" in llm.extract_calls[-1][1]["content"]
    assert len(service.list_memories(user_id)) == 1


def test_extraction_failure_from_lm_studio_does_not_raise(service, llm, user_id):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "oi")
    llm.extraction_reply = ConnectionError("LM Studio fora")
    report = service.extract_pending_memories(user_id)
    assert "LM Studio fora" in report.error
    assert service.get_conversation(conv.id).extracted_up_to_message_id is None


def test_one_failing_conversation_does_not_block_the_others(service, llm, user_id):
    a = service.create_conversation(user_id)
    service.send(a.id, "conversa a")
    b = service.create_conversation(user_id)
    service.send(b.id, "conversa b")
    replies = iter(["lixo", memories_reply("O usuário tem uma conversa b.")])
    original = llm.complete
    llm.complete = lambda messages, max_tokens=None, response_format=None: (
        next(replies) if response_format else original(messages, max_tokens)
    )
    report = service.extract_pending_memories(user_id)
    assert report.conversations == 2 and report.error
    assert report.created == ["O usuário tem uma conversa b."]


# ---- recuperação e contexto ----------------------------------------------------
def test_memory_from_one_conversation_reaches_another(service, llm, session_factory, user_id):
    old = service.create_conversation(user_id)
    add_memory(session_factory, user_id, "O usuário não pode usar LangSmith no trabalho.", old.id)
    add_memory(session_factory, user_id, "O usuário tem um gato chamado Tom.", old.id)

    new = service.create_conversation(user_id)
    service.send(new.id, "posso usar LangSmith no trabalho?")

    system = llm.stream_calls[-1][0]["content"]
    assert prompts.MEMORIES_SECTION.split("(")[0] in system
    assert "- O usuário não pode usar LangSmith no trabalho." in system
    assert "gato" not in system  # abaixo do limiar
    assert (["posso usar LangSmith no trabalho?"], "query") in llm.embed_calls

    scores = {m.content: (m.score, m.sent) for m in service.last_turn.memories}
    assert scores["O usuário não pode usar LangSmith no trabalho."][1] is True
    assert scores["O usuário tem um gato chamado Tom."][1] is False  # candidata, mas não enviada


def test_memories_come_before_summary_in_system_message(session_factory, settings, user_id):
    service, llm = summarizing_service(session_factory, settings)
    add_memory(session_factory, user_id, "O usuário estuda p3 com afinco.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "p1")
    service.send(conv.id, "p2")  # resume
    service.send(conv.id, "p3")
    system = llm.stream_calls[-1][0]["content"]
    assert system.index(prompts.SYSTEM_PROMPT) < system.index("p3 com afinco") < system.index("RESUMO 1")


def test_no_memories_section_when_nothing_is_relevant(service, llm, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário tem um gato chamado Tom.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "quanto é dois mais dois?")
    assert llm.stream_calls[-1][0]["content"] == prompts.SYSTEM_PROMPT


def test_top_k_limits_what_is_sent(service, session_factory, settings, user_id):
    for i in range(8):
        add_memory(session_factory, user_id, f"O usuário gosta de Python {i}.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "o usuário gosta de Python?")
    statuses = [m.status for m in service.last_turn.memories]
    assert statuses == ["sent"] * settings.memory_top_k + ["outside_top_k"] * 3


def test_candidates_limit_each_list(service, session_factory, settings, user_id):
    settings.memory_candidates = 3
    for i in range(8):
        add_memory(session_factory, user_id, f"O usuário gosta de Python {i}.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "o usuário gosta de Python?")
    assert len(service.last_turn.memories) == 3  # as mesmas três nas duas listas


def test_keyword_match_moves_a_memory_up(service, session_factory, settings, user_id):
    """Uma memória que tem a palavra da pergunta passa à frente de outra um pouco mais
    parecida pelo embedding, mas que não tem nenhuma palavra em comum."""
    settings.memory_min_similarity = 0.0
    service.llm.embed = lambda texts, kind: [
        [1.0, 0.0] if kind == "query" else [1.0, 0.01] if t.startswith("Rápida") else [0.9, 0.2] for t in texts
    ]
    add_memory(session_factory, user_id, "Rápida e sem relação.")
    add_memory(session_factory, user_id, "O usuário não pode usar LangSmith.")
    with session_factory.begin() as session:  # embeddings de duas dimensões, à mão
        for m in repo.list_memories(session, user_id):
            m.embedding = service.llm.embed([m.content], "passage")[0]
    found, error = service.retrieve_memories(user_id, "e o LangSmith?")
    assert error is None
    assert [m.content for m in found] == ["O usuário não pode usar LangSmith.", "Rápida e sem relação."]
    assert found[0].score < found[1].score  # pelo cosseno sozinho a ordem seria a outra
    assert (found[0].vector_rank, found[0].keyword_rank) == (2, 1)
    assert found[1].keyword_rank is None


def test_keyword_match_does_not_open_the_threshold(service, session_factory, user_id):
    """A palavra em comum muda a ordem, não o limiar: abaixo dele, nada entra."""
    add_memory(session_factory, user_id, "O usuário tem um gato chamado Tom, e outros cinco bichos variados em casa.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "quanto custa um gato?")
    [m] = service.last_turn.memories
    assert m.keyword_rank == 1 and m.status == "below_threshold"
    assert llm_system(service) == prompts.SYSTEM_PROMPT


def test_importance_breaks_a_tie(service, session_factory, user_id):
    low = add_memory(session_factory, user_id, "O usuário gosta de Python A.", importance=2)
    high = add_memory(session_factory, user_id, "O usuário gosta de Python B.", importance=5)
    found, _ = service.retrieve_memories(user_id, "o usuário gosta de Python?")
    assert [m.id for m in found] == [high, low]
    assert found[0].importance_factor == pytest.approx(1.2) and found[1].importance_factor == pytest.approx(0.9)
    assert found[0].final == pytest.approx(found[0].fused * 1.2 * found[0].recency_factor)


def test_old_access_lowers_the_order(service, session_factory, user_id):
    old = datetime.now(timezone.utc) - timedelta(days=90)
    stale = add_memory(session_factory, user_id, "O usuário gosta de Python A.", last_accessed_at=old)
    fresh = add_memory(session_factory, user_id, "O usuário gosta de Python B.")
    found, _ = service.retrieve_memories(user_id, "o usuário gosta de Python?")
    assert [m.id for m in found] == [fresh, stale]
    assert found[1].recency_factor == pytest.approx(0.5, abs=0.01)


def test_turn_touches_only_the_sent_memories(service, session_factory, settings, user_id):
    settings.memory_top_k = 1
    first = add_memory(session_factory, user_id, "O usuário gosta de Python A.", importance=5)
    second = add_memory(session_factory, user_id, "O usuário gosta de Python B.")
    unrelated = add_memory(session_factory, user_id, "Tem um gato chamado Tom.")
    with session_factory() as session:
        updated_before = repo.get_memory(session, first).updated_at
    conv = service.create_conversation(user_id)
    service.send(conv.id, "o usuário gosta de Python?")
    with session_factory() as session:
        touched = {m.id: m.last_accessed_at for m in repo.list_memories(session, user_id)}
        assert repo.get_memory(session, first).updated_at == updated_before
    assert touched[first] is not None
    assert touched[second] is None and touched[unrelated] is None


def test_unfinished_turn_touches_nothing(service, llm, session_factory, user_id):
    memory_id = add_memory(session_factory, user_id, "O usuário gosta de Python.")
    conv = service.create_conversation(user_id)
    stream = service.stream_reply(conv.id, "o usuário gosta de Python?")
    next(stream)  # a geração para no meio
    stream.close()
    with session_factory() as session:
        assert repo.get_memory(session, memory_id).last_accessed_at is None


def test_inactive_memories_are_not_searched(service, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário usa Python.", status="superseded")
    add_memory(session_factory, user_id, "O usuário usou Python em 2020.", status="expired")
    active = add_memory(session_factory, user_id, "O usuário usa Go.")
    found, _ = service.retrieve_memories(user_id, "o usuário usa Python?")
    assert [m.id for m in found] == [active]
    assert service.search_memories(user_id, "Python").total_memories == 1


def llm_system(service) -> str:
    return service.llm.stream_calls[-1][0]["content"]


def test_retrieval_failure_does_not_break_the_turn(service, llm, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário trabalha com Java.")
    llm.embed_error = ConnectionError("modelo de embeddings não carregado")
    conv = service.create_conversation(user_id)
    assert service.send(conv.id, "trabalho com Java?") == "resposta 1"
    assert "não carregado" in service.last_turn.retrieval_error
    assert llm.stream_calls[-1][0]["content"] == prompts.SYSTEM_PROMPT
    assert len(service.get_messages(conv.id)) == 2


# ---- retrato do turno ------------------------------------------------------------
def test_snapshot_keeps_sent_memories_after_edit_and_delete(service, llm, session_factory, user_id):
    memory_id = add_memory(session_factory, user_id, "O usuário trabalha com Java.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "eu trabalho com Java?")
    sent_prompt = llm.stream_calls[-1]

    service.update_memory(memory_id, "O usuário trabalha com Go.", "semantic", "fact", 3)
    [turn_context] = service.get_turn_contexts(conv.id).values()
    assert service.get_sent_context(turn_context).built.messages == sent_prompt

    service.delete_memory(memory_id)
    [turn_context] = service.get_turn_contexts(conv.id).values()
    sent = service.get_sent_context(turn_context)
    assert sent.built.messages == sent_prompt
    assert [m["id"] for m in sent.built.memories] == [memory_id]
    assert sent.tokens["memories"] > 0


# ---- edição ----------------------------------------------------------------------
def test_update_memory_reembeds_only_when_text_changes(service, llm, session_factory, user_id):
    memory_id = add_memory(session_factory, user_id, "O usuário usa Python.")
    service.update_memory(memory_id, "O usuário usa Python.", "semantic", "preference", 5)
    assert llm.embed_calls == []
    service.update_memory(memory_id, "O usuário migrou para Go.", "semantic", "fact", 5)
    assert llm.embed_calls == [(["O usuário migrou para Go."], "passage")]
    [memory] = service.list_memories(user_id)
    assert (memory.content, memory.type, memory.importance) == ("O usuário migrou para Go.", "fact", 5)
    assert list(memory.embedding) == bag_of_words("O usuário migrou para Go.")


def test_update_memory_rejects_empty_text(service, session_factory, user_id):
    memory_id = add_memory(session_factory, user_id, "O usuário usa Python.")
    try:
        service.update_memory(memory_id, "   ", "semantic", "fact", 3)
    except ValueError:
        pass
    else:
        raise AssertionError("deveria recusar texto vazio")
    assert service.list_memories(user_id)[0].content == "O usuário usa Python."


def test_list_memories_filters_by_kind(service, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário usa Python.")
    with session_factory.begin() as session:
        repo.add_memory(
            session,
            Memory(user_id=user_id, kind="episodic", type="event", content="Em 15/11/2026, mudou de emprego.",
                   importance=3, embedding=bag_of_words("emprego"), embedding_model=EMBED_MODEL),
        )
    assert [m.kind for m in service.list_memories(user_id, "episodic")] == ["episodic"]
    assert len(service.list_memories(user_id)) == 2


# ---- pesquisa de memórias ----------------------------------------------------
def test_search_memories_orders_by_score_and_marks_what_a_turn_would_do(service, session_factory, settings, user_id):
    # top_k = 5, limiar = 0,3 (escala do embedding falso)
    for i in range(6):
        add_memory(session_factory, user_id, f"O usuário gosta de Python {i}.")
    add_memory(session_factory, user_id, "Tem um gato chamado Tom.")

    result = service.search_memories(user_id, "o usuário gosta de Python?", k=10)

    assert result.k == 10 and result.top_k == settings.memory_top_k
    assert result.total_memories == 7 and len(result.hits) == 7
    finals = [h.memory.final for h in result.hits]
    assert finals == sorted(finals, reverse=True)
    assert [h.rank for h in result.hits] == list(range(1, 8))
    assert [h.status for h in result.hits[:5]] == ["sent"] * 5
    assert result.hits[5].status == "outside_top_k"  # passou do limiar, mas está além do top-k
    assert result.hits[6].status == "below_threshold"
    assert result.keyword_query == "gosta | python | usuário"
    assert result.hits[0].distance == 1.0 - result.hits[0].memory.score
    assert result.encoded_query.endswith("o usuário gosta de Python?")
    assert result.memories_section.count("\n- O usuário gosta de Python") == 5


def test_search_memories_marks_below_threshold_and_over_budget(service, session_factory, settings, user_id):
    add_memory(session_factory, user_id, "Tem um gato chamado Tom.")
    result = service.search_memories(user_id, "o usuário gosta de Python?")
    assert [h.status for h in result.hits] == ["below_threshold"]
    assert result.memories_section == ""

    settings.memory_budget_tokens = 1  # nada cabe
    add_memory(session_factory, user_id, "O usuário gosta de Python.")
    result = service.search_memories(user_id, "o usuário gosta de Python?")
    assert result.hits[0].status == "over_budget"


def test_search_memories_sees_only_the_user_and_writes_nothing(service, session_factory, user_id):
    other_id = service.create_user("Bruno").id
    add_memory(session_factory, other_id, "O usuário gosta de Python.")
    result = service.search_memories(user_id, "o usuário gosta de Python?")
    assert result.hits == [] and result.total_memories == 0
    assert service.last_turn is None
    with session_factory() as session:
        assert session.query(Memory).count() == 1


def test_search_memories_keeps_the_order_of_a_turn_when_k_is_larger(service, session_factory, settings, user_id):
    settings.memory_candidates = 3
    for i in range(6):
        add_memory(session_factory, user_id, f"O usuário gosta de Python {i}.")
    conv = service.create_conversation(user_id)
    service.send(conv.id, "o usuário gosta de Python?")
    turn = [(m.id, m.status) for m in service.last_turn.memories]
    result = service.search_memories(user_id, "o usuário gosta de Python?", k=6)
    assert [(h.memory.id, h.status) for h in result.hits[:3]] == turn
    assert [h.status for h in result.hits[3:]] == ["outside_candidates"] * 3


def test_search_memories_filters_by_kind_and_type(service, session_factory, user_id):
    add_memory(session_factory, user_id, "O usuário gosta de Python.")
    with session_factory.begin() as session:
        repo.add_memory(
            session,
            Memory(user_id=user_id, kind="episodic", type="event", content="Em 15/11/2026, o usuário gostou de Python.",
                   importance=3, embedding=bag_of_words("Em 15/11/2026, o usuário gostou de Python."),
                   embedding_model=EMBED_MODEL),
        )
    kinds = [h.memory.kind for h in service.search_memories(user_id, "Python", k=10, kinds=["episodic"]).hits]
    assert kinds == ["episodic"]
    types = [h.memory.type for h in service.search_memories(user_id, "Python", k=10, types=["fact"]).hits]
    assert types == ["fact"]


def test_search_memories_clamps_k(service, session_factory, user_id):
    assert service.search_memories(user_id, "x", k=500).k == 50
    assert service.search_memories(user_id, "x", k=0).k == 1


def test_search_memories_raises_when_embedding_fails(service, llm, user_id):
    llm.embed_error = ConnectionError("LM Studio fora")
    with pytest.raises(ConnectionError):
        service.search_memories(user_id, "x")
