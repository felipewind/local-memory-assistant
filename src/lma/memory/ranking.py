"""Ordem das memórias candidatas: fusão das listas (vetor e palavras) por Reciprocal Rank Fusion,
ponderada pela importância e pela recência.

Funções puras, sem banco nem modelo, para poderem ser testadas e sondadas à parte.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

# Constante usual da RRF: amortece a diferença entre as primeiras posições, para uma lista
# sozinha não decidir tudo.
RRF_K = 60


def rrf(*rankings: dict[int, int]) -> dict[int, float]:
    """Funde listas dadas como {id: posição} (1 = primeira). Cada lista soma 1/(RRF_K + posição)
    para cada item que contém; o total é normalizado para 1,0 = primeira em todas as listas.

    A RRF usa só as posições, não os scores: o cosseno e o peso do texto estão em escalas
    diferentes e não se somam."""
    if not rankings:
        return {}
    best = len(rankings) / (RRF_K + 1)
    ids = set().union(*rankings)
    return {i: sum(1 / (RRF_K + r[i]) for r in rankings if i in r) / best for i in ids}


@dataclass
class Scoring:
    """Pesos da ordem final (ver final_score). Vêm das configurações."""

    importance_weight: float = 0.1
    recency_half_life_days: float = 90.0
    recency_floor: float = 0.5


def importance_factor(importance: int, weight: float) -> float:
    """1,0 na importância 3; cada ponto acima ou abaixo soma ou tira weight."""
    return 1.0 + weight * (importance - 3)


def recency_factor(last_seen: datetime | None, now: datetime, half_life_days: float, floor: float) -> float:
    """Meia-vida desde a última vez que a memória foi enviada (ou criada): 1,0 hoje, 0,5
    depois de half_life_days, nunca abaixo de floor — uma memória antiga e certa ainda
    precisa poder ganhar de uma nova e menos certa."""
    if last_seen is None or half_life_days <= 0:
        return 1.0
    days = max(0.0, (_utc(now) - _utc(last_seen)).total_seconds() / 86400)
    return max(floor, 0.5 ** (days / half_life_days))


def final_score(
    fused: float, importance: int, last_seen: datetime | None, now: datetime, scoring: Scoring
) -> float:
    """O que ordena as candidatas: fusão × importância × recência. Não decide quem entra:
    isso é do limiar de similaridade."""
    return (
        fused
        * importance_factor(importance, scoring.importance_weight)
        * recency_factor(last_seen, now, scoring.recency_half_life_days, scoring.recency_floor)
    )


def _utc(moment: datetime) -> datetime:
    """O SQLite dos testes devolve datas sem fuso; são UTC (func.now())."""
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
