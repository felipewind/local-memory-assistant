import pytest

from lma.memory.ranking import RRF_K, rrf


def test_rrf_first_in_every_list_is_one():
    assert rrf({1: 1, 2: 2}, {1: 1})[1] == pytest.approx(1.0)


def test_rrf_rewards_being_in_both_lists():
    fused = rrf({1: 1, 2: 2}, {2: 1})
    assert fused[2] > fused[1]  # 2ª no vetor e 1ª nas palavras ganha da 1ª só no vetor


def test_rrf_only_in_one_list_is_at_most_half():
    fused = rrf({1: 1}, {})
    assert fused[1] == pytest.approx(0.5)


def test_rrf_uses_positions_not_scores():
    fused = rrf({1: 3, 2: 4})
    assert fused[1] == pytest.approx((1 / (RRF_K + 3)) / (1 / (RRF_K + 1)))
    assert fused[1] > fused[2]


def test_rrf_of_nothing():
    assert rrf() == {}
    assert rrf({}, {}) == {}


# ---- score final ---------------------------------------------------------------
from datetime import datetime, timedelta, timezone

from lma.memory.ranking import Scoring, final_score, importance_factor, recency_factor

NOW = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)


def test_importance_factor_is_neutral_at_three():
    assert importance_factor(3, 0.1) == 1.0
    assert importance_factor(5, 0.1) == pytest.approx(1.2)
    assert importance_factor(1, 0.1) == pytest.approx(0.8)


def test_recency_halves_every_half_life_down_to_the_floor():
    assert recency_factor(NOW, NOW, 90, 0.5) == 1.0
    assert recency_factor(NOW - timedelta(days=45), NOW, 90, 0.2) == pytest.approx(0.5 ** 0.5)
    assert recency_factor(NOW - timedelta(days=90), NOW, 90, 0.2) == pytest.approx(0.5)
    assert recency_factor(NOW - timedelta(days=900), NOW, 90, 0.2) == 0.2


def test_recency_of_unknown_or_future_dates_and_naive_datetimes():
    assert recency_factor(None, NOW, 90, 0.5) == 1.0
    assert recency_factor(NOW + timedelta(days=3), NOW, 90, 0.5) == 1.0
    naive = (NOW - timedelta(days=90)).replace(tzinfo=None)  # como o SQLite devolve
    assert recency_factor(naive, NOW, 90, 0.2) == pytest.approx(0.5)


def test_final_score_multiplies_the_three():
    scoring = Scoring(importance_weight=0.1, recency_half_life_days=90, recency_floor=0.2)
    assert final_score(0.8, 5, NOW - timedelta(days=90), NOW, scoring) == pytest.approx(0.8 * 1.2 * 0.5)


def test_important_memory_overtakes_a_slightly_better_match():
    scoring = Scoring()
    assert final_score(0.97, 5, NOW, NOW, scoring) > final_score(0.98, 3, NOW, NOW, scoring)
    assert final_score(0.97, 3, NOW, NOW, scoring) < final_score(0.98, 3, NOW, NOW, scoring)
