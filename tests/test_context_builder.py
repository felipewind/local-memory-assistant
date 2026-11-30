from lma import prompts
from lma.context_builder import build_context


def test_order_and_summary_in_system_message():
    history = [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "olá"}]
    prompt = build_context("o usuário estuda LLMs", history, "e agora?", budget=10_000).messages
    assert [m["role"] for m in prompt] == ["system", "user", "assistant", "user"]
    assert "o usuário estuda LLMs" in prompt[0]["content"]
    assert prompt[-1]["content"] == "e agora?"


def test_no_summary_section_when_summary_is_empty():
    prompt = build_context("", [], "oi", budget=10_000).messages
    assert "Resumo" not in prompt[0]["content"]


def test_over_budget_drops_oldest_history_and_keeps_alternation():
    history = []
    for i in range(10):
        history += [{"role": "user", "content": f"p{i} " + "x" * 350}, {"role": "assistant", "content": f"r{i} " + "y" * 350}]
    built = build_context("", history, "última", budget=500)
    prompt = built.messages
    kept = prompt[1:-1]
    assert 0 < len(kept) < len(history)
    assert kept[0]["role"] == "user"
    assert kept[-1]["content"].startswith("r9")  # as mais recentes ficam
    assert prompt[-1]["content"] == "última"
    assert built.dropped_count == len(history) - len(kept)


def test_nothing_dropped_within_budget():
    history = [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "olá"}]
    assert build_context("", history, "e agora?", budget=10_000).dropped_count == 0


def test_memories_go_between_system_prompt_and_summary():
    memories = [{"id": 1, "content": "O usuário trabalha com Java.", "score": 0.9}]
    built = build_context("RESUMO", [], "oi", budget=10_000, memories=memories, memory_budget=400)
    system = built.messages[0]["content"]
    assert system.index(prompts.SYSTEM_PROMPT) < system.index("- O usuário trabalha com Java.") < system.index("RESUMO")
    assert built.memories == memories


def test_memories_respect_their_own_budget_in_score_order():
    memories = [{"id": i, "content": "x" * 70, "score": 1 - i / 10} for i in range(5)]
    # cabeçalho ≈ 30 tokens; cada memória ≈ 24 → um orçamento de 80 leva só as duas primeiras
    built = build_context("", [], "oi", budget=10_000, memories=memories, memory_budget=80)
    assert [m["id"] for m in built.memories] == [0, 1]


def test_no_memory_budget_means_no_memories():
    memories = [{"id": 1, "content": "O usuário trabalha com Java.", "score": 0.9}]
    built = build_context("", [], "oi", budget=10_000, memories=memories)
    assert built.memories == [] and built.messages[0]["content"] == prompts.SYSTEM_PROMPT


def test_custom_system_prompt_and_default_fallback():
    custom = build_context("um resumo", [], "oi", budget=10_000, system_prompt="Fale como pirata.")
    assert custom.messages[0]["content"].startswith("Fale como pirata.")
    assert "um resumo" in custom.messages[0]["content"]
    assert custom.system_prompt == "Fale como pirata."  # sem o resumo
    for empty in (None, ""):
        assert build_context("", [], "oi", budget=10_000, system_prompt=empty).system_prompt == prompts.SYSTEM_PROMPT
