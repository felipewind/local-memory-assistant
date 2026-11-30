from conftest import FakeLLM

from lma import prompts
from lma.chat_service import ChatService


def test_turn_persists_both_messages_and_sets_title(service, user_id):
    conv = service.create_conversation(user_id)
    reply = service.send(conv.id, "Olá, estou estudando memória para LLMs")
    assert reply == "resposta 1"
    assert [(m.role, m.content) for m in service.get_messages(conv.id)] == [
        ("user", "Olá, estou estudando memória para LLMs"),
        ("assistant", "resposta 1"),
    ]
    assert service.get_conversation(conv.id).title.startswith("Olá, estou estudando")


def test_history_is_sent_on_next_turn(service, llm, user_id):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "primeira")
    service.send(conv.id, "segunda")
    assert [m["content"] for m in llm.stream_calls[1][1:]] == ["primeira", "resposta 1", "segunda"]


def test_no_summary_below_threshold(service, llm, user_id):
    llm.prompt_tokens = 10
    conv = service.create_conversation(user_id)
    for i in range(5):
        service.send(conv.id, f"mensagem {i}")
    assert llm.complete_calls == []
    assert service.get_conversation(conv.id).summary == ""


def test_summarizes_above_threshold_and_archives_old_messages(session_factory, settings, user_id):
    # disponível = 1000 - 100 = 900; limite = 450 → 500 + 5 tokens dispara
    llm = FakeLLM(context_length=1000, prompt_tokens=500)
    service = ChatService(session_factory, llm, settings)
    conv = service.create_conversation(user_id)
    service.send(conv.id, "p1")  # só 2 mensagens = keep_recent → nada a resumir
    assert llm.complete_calls == []
    service.send(conv.id, "p2")

    stored = service.get_messages(conv.id)
    conversation = service.get_conversation(conv.id)
    assert len(stored) == 4  # nada foi apagado
    assert conversation.summary == "RESUMO 1"
    assert conversation.summarized_up_to_message_id == stored[1].id
    assert service.last_turn.summarized
    transcript = llm.complete_calls[0][1]["content"]
    assert "Usuário: p1" in transcript and "p2" not in transcript

    # o turno seguinte recebe resumo + só as mensagens recentes
    service.send(conv.id, "p3")
    prompt = llm.stream_calls[-1]
    assert "RESUMO 1" in prompt[0]["content"]
    assert [m["content"] for m in prompt[1:]] == ["p2", "resposta 2", "p3"]

    # e o resumo seguinte parte do anterior
    assert "RESUMO 1" in llm.complete_calls[1][1]["content"]
    assert service.get_conversation(conv.id).summary == "RESUMO 2"


def test_empty_summary_reply_keeps_messages_in_window(session_factory, settings, user_id):
    llm = FakeLLM(context_length=1000, prompt_tokens=500)
    llm.summary_reply = ""
    service = ChatService(session_factory, llm, settings)
    conv = service.create_conversation(user_id)
    service.send(conv.id, "p1")
    service.send(conv.id, "p2")
    assert service.get_conversation(conv.id).summarized_up_to_message_id is None


def test_context_window_override_wins(session_factory, settings, llm):
    settings.context_window_override = 1500
    assert ChatService(session_factory, llm, settings).context_window() == 1500


def test_failed_generation_persists_nothing(service, llm, user_id):
    def boom(messages):
        yield "parcial"
        raise RuntimeError("LM Studio caiu")

    llm.stream = boom
    conv = service.create_conversation(user_id)
    try:
        service.send(conv.id, "oi")
    except RuntimeError:
        pass
    assert service.get_messages(conv.id) == []


def test_turn_records_what_was_sent(session_factory, settings, user_id):
    llm = FakeLLM(context_length=1000, prompt_tokens=500)
    service = ChatService(session_factory, llm, settings)
    conv = service.create_conversation(user_id)
    service.send(conv.id, "p1")
    service.send(conv.id, "p2")  # resume p1/resposta 1
    service.send(conv.id, "p3")

    stored = service.get_messages(conv.id)
    contexts = service.get_turn_contexts(conv.id)
    assert set(contexts) == {m.id for m in stored if m.role == "user"}

    first = contexts[stored[0].id]
    assert first.summary == "" and first.history_message_ids == []
    assert first.system_prompt == prompts.SYSTEM_PROMPT
    assert first.prompt_tokens == 500 and first.context_window == 1000 and first.budget == 900

    third = contexts[stored[4].id]
    assert third.summary == "RESUMO 1"
    assert third.history_message_ids == [stored[2].id, stored[3].id]

    # a reconstrução reproduz exatamente o que o modelo recebeu
    sent = service.get_sent_context(third)
    assert sent.built.messages == llm.stream_calls[2]
    assert sent.tokens["summary"] > 0 and sent.tokens["history"] > 0


def test_failed_generation_records_no_turn_context(service, llm, user_id):
    def boom(messages):
        yield "parcial"
        raise RuntimeError("LM Studio caiu")

    llm.stream = boom
    conv = service.create_conversation(user_id)
    try:
        service.send(conv.id, "oi")
    except RuntimeError:
        pass
    assert service.get_turn_contexts(conv.id) == {}


def test_custom_system_prompt_applies_to_next_turns_only(service, llm, user_id):
    conv = service.create_conversation(user_id)
    service.send(conv.id, "antes")
    service.set_system_prompt(conv.id, "  Responda sempre em inglês.  ")
    assert service.get_conversation(conv.id).system_prompt == "Responda sempre em inglês."
    service.send(conv.id, "depois")

    assert llm.stream_calls[1][0]["content"] == "Responda sempre em inglês."
    stored = service.get_messages(conv.id)
    contexts = service.get_turn_contexts(conv.id)
    assert contexts[stored[0].id].system_prompt == prompts.SYSTEM_PROMPT  # o retrato antigo não muda
    assert contexts[stored[2].id].system_prompt == "Responda sempre em inglês."


def test_empty_or_default_system_prompt_resets_to_default(service, user_id):
    conv = service.create_conversation(user_id)
    for value in ("", "   ", None, prompts.SYSTEM_PROMPT):
        service.set_system_prompt(conv.id, "outro")
        service.set_system_prompt(conv.id, value)
        assert service.get_conversation(conv.id).system_prompt is None


def test_summarize_threshold_override(session_factory, settings, user_id):
    # pelo .env (limiar 0.5, reserva 100): limite = 0.5 * (1000 - 100) = 450; o turno usa ~505
    llm = FakeLLM(context_length=1000, prompt_tokens=500)
    service = ChatService(session_factory, llm, settings)
    assert service.summarize_limit(1000) == 450

    service.summarize_threshold_override = 1.0  # 100% = 900: não resume
    assert service.summarize_limit(1000) == 900
    conv = service.create_conversation(user_id)
    service.send(conv.id, "p1")
    service.send(conv.id, "p2")
    assert llm.complete_calls == []

    service.summarize_threshold_override = None  # volta ao .env e resume
    assert service.summarize_limit(1000) == 450
    service.send(conv.id, "p3")
    assert len(llm.complete_calls) == 1


def test_low_summarize_threshold_triggers_summary(session_factory, settings, user_id):
    llm = FakeLLM(context_length=8192, prompt_tokens=50)  # pelo .env não resumiria
    service = ChatService(session_factory, llm, settings)
    service.summarize_threshold_override = 0.005  # ~40 tokens de 8092
    conv = service.create_conversation(user_id)
    service.send(conv.id, "p1")
    service.send(conv.id, "p2")
    assert service.get_conversation(conv.id).summary == "RESUMO 1"
