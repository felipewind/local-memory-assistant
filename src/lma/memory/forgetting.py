"""Memória de longo prazo: esquecimento.

Nada é apagado. Uma memória esquecida fica com status "expired", fora da busca, e pode ser
reativada na página "Memórias". Dois caminhos:

- validade: uma memória episódica de pouca importância nasce com expires_at (um acontecimento
  miúdo deixa de interessar com o tempo); a busca já a ignora quando a data passa;
- desuso: uma memória de pouca importância que não é enviada num turno há muito tempo.

expire_memories marca as duas, no gatilho de "Nova conversa".
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from lma.db import repo


@dataclass
class Forgetting:
    episodic_ttl_days: float  # validade de uma episódica de pouca importância
    max_importance: int  # "pouca importância": até este valor
    unused_days: float  # sem ser enviada há este tempo, a de pouca importância expira

    def expires_at(self, kind: str, importance: int, now: datetime) -> datetime | None:
        if kind == "episodic" and importance <= self.max_importance:
            return now + timedelta(days=self.episodic_ttl_days)
        return None


def expire(session: Session, user_id: int, forgetting: Forgetting, now: datetime) -> list[str]:
    """Marca como expiradas as vencidas e as de pouca importância sem uso. Devolve os textos."""
    return repo.expire_memories(
        session, user_id, now, forgetting.max_importance, now - timedelta(days=forgetting.unused_days)
    )
