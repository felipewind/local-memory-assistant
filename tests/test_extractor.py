import json

from lma.db.models import Message
from lma.memory.extractor import MAX_CONTENT_CHARS, batches, parse


def reply(*items) -> str:
    return json.dumps({"memories": list(items)})


def item(content="O usuário trabalha com Java.", kind="semantic", type="fact", importance=4) -> dict:
    return {"content": content, "kind": kind, "type": type, "importance": importance}


def test_parse_valid_reply():
    [m] = parse(reply(item()))
    assert (m.kind, m.type, m.content, m.importance) == ("semantic", "fact", "O usuário trabalha com Java.", 4)


def test_parse_empty_list_means_nothing_to_keep():
    assert parse('{"memories": []}') == []


def test_parse_unusable_reply_returns_none():
    for text in ["", "não há memórias", '{"memories": "nenhuma"}', '{"outra": []}', '{"memories": [', "[]"]:
        assert parse(text) is None, text


def test_parse_tolerates_code_fence_and_surrounding_text():
    text = "Aqui está:\n```json\n" + reply(item()) + "\n```"
    assert len(parse(text)) == 1


def test_parse_drops_invalid_items_and_keeps_the_rest():
    found = parse(
        reply(
            item(kind="permanente"),
            item(type="opinião"),
            item(content="   "),
            item(importance="alta"),
            item(importance=True),
            "texto solto",
            item(content="O usuário não pode usar LangSmith.", type="constraint"),
        )
    )
    assert [m.content for m in found] == ["O usuário não pode usar LangSmith."]


def test_parse_clamps_importance_and_cuts_long_content():
    low, high, long = parse(
        reply(item(importance=0), item(importance=9), item(content="O usuário " + "muito " * 200 + "fim."))
    )
    assert low.importance == 1 and high.importance == 5
    assert len(long.content) == MAX_CONTENT_CHARS


def test_parse_normalizes_whitespace():
    [m] = parse(reply(item(content="  O usuário\n  mora   em Curitiba. ")))
    assert m.content == "O usuário mora em Curitiba."


def msgs(*pairs) -> list[Message]:
    out = []
    for i, (role, content) in enumerate(pairs, start=1):
        out.append(Message(id=i, conversation_id=1, role=role, content=content))
    return out


def test_batches_keep_question_and_answer_together():
    messages = msgs(*[(r, "x" * 70) for _ in range(4) for r in ("user", "assistant")])
    # cada turno (pergunta + resposta) ≈ 50 tokens; orçamento de 120 → dois turnos por lote
    result = batches(messages, budget=120)
    assert [len(b) for b in result] == [4, 4]
    assert all(b[0].role == "user" and b[-1].role == "assistant" for b in result)


def test_batches_put_an_oversized_turn_alone():
    messages = msgs(("user", "curta"), ("assistant", "ok"), ("user", "y" * 2000), ("assistant", "ok"))
    assert [len(b) for b in batches(messages, budget=100)] == [2, 2]


def test_batches_of_nothing():
    assert batches([], budget=100) == []
