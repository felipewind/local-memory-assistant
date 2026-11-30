"""Memória de longo prazo: deduplicação e atualização antes de gravar.

Para cada memória nova, as já guardadas mais parecidas (cosseno ≥ MEMORY_DEDUP_MIN_SIMILARITY)
vão ao Gemma, que decide entre ADD (gravar), UPDATE (reescrever a guardada), SUPERSEDE (a
nova substitui a guardada, que fica no banco como "superseded") e NOOP (já sabida). Sem
vizinha acima do limiar, é ADD sem chamar o modelo.

Uma resposta inaproveitável vira ADD: uma memória repetida é melhor que uma perdida. Uma
falha do provedor sobe para quem chamou, que não grava nada do lote.
"""

import json
import re
from dataclasses import dataclass

from lma import prompts
from lma.llm import LLM

ACTIONS = ("ADD", "UPDATE", "SUPERSEDE", "NOOP")
# Como na extração: o raciocínio do Gemma conta no teto.
CONSOLIDATION_MAX_TOKENS = 2000
MAX_CONTENT_CHARS = 500
# Um UPDATE acrescenta um detalhe a um fato. Texto juntado maior que isto vezes a mais longa
# das duas está juntando dois fatos, e vira ADD. Nos testes com o modelo real, os UPDATEs
# certos cresceram até 1,1× (quase sempre o texto final é o da nova); os que juntavam dois
# fatos, de 1,19× a 1,24× ("trabalha na Acme Logística e mora em Curitiba"). Uma memória com
# dois fatos dilui o embedding: "largou o Python" já não a achava acima do limiar.
MERGE_MAX_GROWTH = 1.1

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "target": {"type": "integer", "minimum": 0},
        "content": {"type": "string"},
    },
    "required": ["action", "target", "content"],
    "additionalProperties": False,  # o modo strict da OpenAI exige
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "consolidation", "strict": True, "schema": SCHEMA},
}


@dataclass
class Neighbor:
    """Uma memória já guardada (ref = id no banco) ou planejada no mesmo lote (ref = o objeto)."""

    ref: object
    content: str
    score: float  # cosseno com a nova
    kind: str = "semantic"


@dataclass
class Decision:
    action: str  # ADD | UPDATE | SUPERSEDE | NOOP
    target: Neighbor | None = None
    content: str = ""  # UPDATE: o novo texto da guardada
    fallback: str | None = None  # por que virou ADD sem o modelo decidir (resposta inválida)
    asked_model: bool = False


def normalized(text: str) -> str:
    """Para comparar textos: sem diferença de maiúsculas, espaços e ponto final."""
    return re.sub(r"[\s.!]+$", "", " ".join(text.split()).casefold())


def parse(text: str, neighbors: list[Neighbor]) -> Decision | None:
    """Lê a resposta do modelo; None = inaproveitável (alvo inexistente, UPDATE sem texto…)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("action") not in ACTIONS:
        return None
    action, target = data["action"], data.get("target")
    if action == "ADD":
        return Decision("ADD")
    if isinstance(target, bool) or not isinstance(target, int) or not 1 <= target <= len(neighbors):
        return None
    content = " ".join(str(data.get("content") or "").split())[:MAX_CONTENT_CHARS]
    if action == "UPDATE" and not content:
        return None
    return Decision(action, neighbors[target - 1], content if action == "UPDATE" else "")


def _kind_name(kind: str) -> str:
    return prompts.KIND_NAMES.get(kind, kind)


def prompt(content: str, kind: str, neighbors: list[Neighbor]) -> list[dict[str, str]]:
    listed = "\n".join(f"{n}. ({_kind_name(nb.kind)}) {nb.content}" for n, nb in enumerate(neighbors, 1))
    user = prompts.CONSOLIDATOR_USER.format(neighbors=listed, kind=_kind_name(kind), content=content)
    return [{"role": "system", "content": prompts.CONSOLIDATOR_SYSTEM}, {"role": "user", "content": user}]


def decide(
    llm: LLM,
    content: str,
    kind: str,
    neighbors: list[Neighbor],
    max_tokens: int = CONSOLIDATION_MAX_TOKENS,
) -> Decision:
    """O que fazer com a memória nova, dadas as vizinhas (já filtradas pelo limiar, da mais
    para a menos parecida)."""
    if not neighbors:
        return Decision("ADD")
    for nb in neighbors:  # o mesmo texto não precisa do modelo
        if normalized(nb.content) == normalized(content):
            return Decision("NOOP", nb)
    reply = llm.complete(
        prompt(content, kind, neighbors), max_tokens=max_tokens, response_format=RESPONSE_FORMAT
    )
    decision = parse(reply, neighbors)
    if decision is None:
        return Decision("ADD", fallback=f"resposta inválida do modelo: {reply[:200]!r}", asked_model=True)
    if decision.action == "UPDATE":
        target = decision.target
        if target.kind != kind:
            # Mesmo instruído, o Gemma fundia um acontecimento datado com um fato permanente.
            return Decision("ADD", fallback="UPDATE entre naturezas diferentes", asked_model=True)
        if len(decision.content) > MERGE_MAX_GROWTH * max(len(content), len(target.content)):
            return Decision("ADD", fallback=f"UPDATE juntaria fatos diferentes: {decision.content}", asked_model=True)
        if normalized(decision.content) == normalized(target.content):
            return Decision("NOOP", target, asked_model=True)  # "juntou" sem mudar nada
    decision.asked_model = True
    return decision
