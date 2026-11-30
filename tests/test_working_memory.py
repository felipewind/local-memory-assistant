from lma.db.models import Message
from lma.memory.working import needs_summarization, split_for_summary, summarize_limit


def msgs(*roles):
    return [Message(id=i + 1, role=r, content=f"m{i + 1}") for i, r in enumerate(roles)]


def test_summarize_limit_is_fraction_of_available_context():
    # disponível = 1000 - 200 = 800; limite = 0.5 * 800 = 400
    assert summarize_limit(1000, 200, 0.5) == 400


def test_needs_summarization_fires_only_above_limit():
    assert not needs_summarization(400, 400)
    assert needs_summarization(401, 400)


def test_split_keeps_recent_messages():
    old, recent = split_for_summary(msgs("user", "assistant", "user", "assistant", "user", "assistant"), 2)
    assert [m.id for m in old] == [1, 2, 3, 4]
    assert [m.id for m in recent] == [5, 6]


def test_split_kept_part_starts_with_user():
    old, recent = split_for_summary(msgs("user", "assistant", "user", "assistant"), 3)
    assert [m.id for m in old] == [1, 2]
    assert recent[0].role == "user"


def test_split_with_few_messages_summarizes_nothing():
    old, recent = split_for_summary(msgs("user", "assistant"), 6)
    assert old == [] and len(recent) == 2
