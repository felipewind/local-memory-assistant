"""Estimativa de tokens.

O tokenizador do Gemma não é exposto pela API, então estimamos por caracteres e
corrigimos a estimativa com a contagem real (usage.prompt_tokens) de cada turno.
"""

import math

CHARS_PER_TOKEN = 3.5
MESSAGE_OVERHEAD = 4  # marcadores de turno do template de chat


def estimate_text(text: str, ratio: float = 1.0) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN * ratio)


def estimate_messages(messages: list[dict[str, str]], ratio: float = 1.0) -> int:
    return sum(estimate_text(m["content"], ratio) + MESSAGE_OVERHEAD for m in messages)


def calibrate(raw_estimate: int, actual: int) -> float:
    """Fator que leva a estimativa bruta à contagem real, limitado para não oscilar demais."""
    if raw_estimate <= 0 or actual <= 0:
        return 1.0
    return min(2.0, max(0.5, actual / raw_estimate))
