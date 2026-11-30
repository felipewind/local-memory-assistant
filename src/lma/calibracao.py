"""Calibração dos limiares de similaridade (usada por scripts/calibrar.py).

Cada modelo de embedding tem a sua escala de cosseno: o que separa "esta memória responde à
pergunta" de "não tem a ver" muda de um modelo, de uma instrução ou de uma redação para outra.
Este módulo mede a separação num conjunto fictício de memórias e perguntas e sugere:

- MEMORY_MIN_SIMILARITY: entre o maior score de uma pergunta sem memória certa (saudação,
  assunto alheio) e o menor score da melhor memória certa das demais;
- MEMORY_DEDUP_MIN_SIMILARITY: logo abaixo da menor contradição, porque o consolidador só
  decide sobre o que vê, e contradições são o que ele mais precisa ver.

Fica em src/lma, e não dentro do script, para o teste importá-lo sem truques de caminho; o
script só cuida da linha de comando e da conexão. O cálculo é puro (listas de números), sem
rede; só `calibrar` fala com o modelo, e recebe o cliente de fora.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lma.llm import LLM

MARGEM_DEDUP = 0.01  # o limiar de deduplicação fica ao menos isto abaixo da menor contradição
GRUPOS_PARES = ("repeticoes", "contradicoes", "distintos")


class DadosInvalidos(ValueError):
    """O arquivo de calibração não tem o formato esperado."""


@dataclass
class Faixa:
    """Menor e maior score de um grupo."""

    minimo: float
    maximo: float
    n: int

    @classmethod
    def de(cls, valores: list[float]) -> Faixa:
        return cls(min(valores), max(valores), len(valores))


@dataclass
class SugestaoMin:
    valor: float
    maior_sem_certa: float  # maior score entre as perguntas sem memória certa
    menor_melhor_certa: float  # menor score da melhor certa entre as demais
    sobrepoe: bool
    avisos: list[str] = field(default_factory=list)


@dataclass
class SugestaoDedup:
    valor: float
    repeticoes: Faixa
    contradicoes: Faixa
    distintos: Faixa
    distintos_acima: int  # quantos pares distintos o limiar deixa passar ao consolidador
    avisos: list[str] = field(default_factory=list)


def carregar_dados(caminho: str | Path) -> dict:
    """Lê e confere o arquivo de calibração. DadosInvalidos diz o que está errado."""
    try:
        dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    except OSError as e:
        raise DadosInvalidos(f"Não consegui ler {caminho}: {e.strerror or e}") from e
    except json.JSONDecodeError as e:
        raise DadosInvalidos(f"{caminho} não é um JSON válido: {e}") from e
    try:
        ids = [m["id"] for m in dados["memorias"]]
        for m in dados["memorias"]:
            m["texto"]
        if len(set(ids)) != len(ids):
            raise DadosInvalidos("Há ids de memória repetidos.")
        perguntas = dados["perguntas"]
        for p in perguntas:
            p["texto"]
            desconhecidas = [i for i in p["certas"] if i not in ids]
            if desconhecidas:
                raise DadosInvalidos(f"A pergunta {p['id']} aponta memórias que não existem: {desconhecidas}.")
        for grupo in GRUPOS_PARES:
            if not dados["pares"][grupo]:
                raise DadosInvalidos(f"O grupo de pares '{grupo}' está vazio.")
            for par in dados["pares"][grupo]:
                par["a"], par["b"]
    except (KeyError, TypeError) as e:
        raise DadosInvalidos(f"{caminho} está fora do formato esperado (faltou {e}).") from e
    if not any(p["certas"] for p in perguntas) or all(p["certas"] for p in perguntas):
        raise DadosInvalidos("É preciso ter perguntas com e sem memória certa.")
    return dados


def cosseno(a: list[float], b: list[float]) -> float:
    norma = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norma if norma else 0.0


def auc(positivos: list[float], negativos: list[float]) -> float:
    """Probabilidade de um score positivo (memória certa) ser maior que um negativo (errada);
    empate vale meio. 1,0 separa tudo; 0,5 é sorteio; 0,0 é tudo ao contrário."""
    if not positivos or not negativos:
        raise ValueError("A AUC pede ao menos um score positivo e um negativo.")
    ganhos = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positivos for n in negativos)
    return ganhos / (len(positivos) * len(negativos))


def sugerir_min_similarity(melhores_certas: list[float], maiores_sem_certa: list[float]) -> SugestaoMin:
    """Ponto médio entre o maior score sem memória certa e o menor das melhores certas. Se as
    faixas se sobrepõem, nenhum limiar separa tudo: devolve o ponto médio da zona de
    sobreposição e avisa."""
    baixo = max(maiores_sem_certa)
    alto = min(melhores_certas)
    meio = (baixo + alto) / 2
    sobrepoe = baixo >= alto
    avisos = []
    if sobrepoe:
        avisos.append(
            f"As faixas se sobrepõem: uma pergunta sem memória certa chegou a {baixo:.3f} e uma melhor "
            f"certa ficou em {alto:.3f}. Nenhum limiar separa tudo; confira as perguntas e revise "
            "o prefixo de consulta, o modelo ou a redação das memórias."
        )
        valor = round(meio, 3)
    else:
        # Duas casas, como nos limiares do projeto, desde que continuem dentro da folga.
        valor = round(meio, 2) if baixo < round(meio, 2) <= alto else round(meio, 3)
    return SugestaoMin(valor, baixo, alto, sobrepoe, avisos)


def sugerir_dedup(
    repeticoes: list[float], contradicoes: list[float], distintos: list[float]
) -> SugestaoDedup:
    """Logo abaixo da menor contradição (com margem), arredondado para baixo em duas casas:
    o consolidador precisa ver as contradições, e as repetições, mais próximas, vêm junto."""
    menor_contradicao = min(contradicoes)
    valor = math.floor((menor_contradicao - MARGEM_DEDUP) * 100 + 1e-9) / 100
    avisos = []
    if valor <= 0:
        avisos.append("A menor contradição é tão baixa que o limiar sugerido não filtra nada útil.")
    if min(repeticoes) < valor:
        avisos.append(
            f"A menor repetição ({min(repeticoes):.3f}) fica abaixo do limiar sugerido: essa repetição "
            "não chegaria ao consolidador e seria gravada em duplicata."
        )
    acima = sum(1 for s in distintos if s >= valor)
    return SugestaoDedup(
        valor, Faixa.de(repeticoes), Faixa.de(contradicoes), Faixa.de(distintos), acima, avisos
    )


def calibrar(llm: LLM, dados: dict, descricao: str = "") -> dict:
    """Mede os scores com o modelo de embedding do cliente e devolve o resultado (dicionário
    que vai direto para JSON). As perguntas vão como "query" e as memórias como "passage",
    exatamente como o app (o cliente aplica os prefixos do perfil); os pares memória×memória
    vão os dois como "passage", como na deduplicação."""
    memorias = dados["memorias"]
    perguntas = dados["perguntas"]
    pares = dados["pares"]

    textos_pares = sorted({t for g in GRUPOS_PARES for par in pares[g] for t in (par["a"], par["b"])})
    vetores_memorias = llm.embed([m["texto"] for m in memorias], "passage")
    vetores_perguntas = llm.embed([p["texto"] for p in perguntas], "query")
    vetores_pares = dict(zip(textos_pares, llm.embed(textos_pares, "passage")))

    ids = [m["id"] for m in memorias]
    linhas = []
    positivos: list[float] = []
    negativos: list[float] = []
    for p, v in zip(perguntas, vetores_perguntas):
        scores = {i: cosseno(v, m) for i, m in zip(ids, vetores_memorias)}
        certas = set(p["certas"])
        mais_proxima = max(scores, key=scores.get)
        linha = {
            "id": p["id"],
            "texto": p["texto"],
            "certas": sorted(certas),
            "maior_score": scores[mais_proxima],
            "mais_proxima": mais_proxima,
            "melhor_certa": max(scores[i] for i in certas) if certas else None,
        }
        if certas:
            positivos += [s for i, s in scores.items() if i in certas]
            negativos += [s for i, s in scores.items() if i not in certas]
        linhas.append(linha)

    com_certa = [l for l in linhas if l["certas"]]
    sem_certa = [l for l in linhas if not l["certas"]]
    sugestao_min = sugerir_min_similarity(
        [l["melhor_certa"] for l in com_certa], [l["maior_score"] for l in sem_certa]
    )
    limiar = sugestao_min.valor
    erros = {
        "certas_abaixo": [l["id"] for l in com_certa if l["melhor_certa"] < limiar],
        "sem_certa_acima": [l["id"] for l in sem_certa if l["maior_score"] >= limiar],
    }

    scores_pares = {
        g: [cosseno(vetores_pares[par["a"]], vetores_pares[par["b"]]) for par in pares[g]]
        for g in GRUPOS_PARES
    }
    sugestao_dedup = sugerir_dedup(**scores_pares)

    return {
        "provedor": descricao,
        "perguntas": linhas,
        "auc": auc(positivos, negativos),
        "min_similarity": {**asdict(sugestao_min), "no_limiar_sugerido": erros},
        "dedup": asdict(sugestao_dedup),
        "pares": [
            {"grupo": g, "a": par["a"], "b": par["b"], "score": s}
            for g in GRUPOS_PARES
            for par, s in zip(pares[g], scores_pares[g])
        ],
    }


def _n(x: float) -> str:
    """Número com vírgula decimal, como na documentação."""
    return f"{x:.3f}".replace(".", ",")


def _limiar(v: float) -> str:
    """Um limiar em duas casas (0,40) ou, se for preciso, em três."""
    return (f"{v:.2f}" if round(v, 2) == v else f"{v:.3f}").replace(".", ",")


def _faixa(f: dict) -> str:
    return f"{_n(f['minimo'])} a {_n(f['maximo'])}"


def tabela_markdown(r: dict) -> str:
    """A tabela para colar na documentação."""
    m, d = r["min_similarity"], r["dedup"]
    linhas = [
        ("Modelo de embedding", r["provedor"] or "-"),
        ("AUC (memória certa × errada)", _n(r["auc"])),
        ("Menor score da melhor memória certa", _n(m["menor_melhor_certa"])),
        ("Maior score sem memória certa", _n(m["maior_sem_certa"])),
        ("`MEMORY_MIN_SIMILARITY` sugerido", _limiar(m["valor"])),
        (f"Repetições ({d['repeticoes']['n']} pares)", _faixa(d["repeticoes"])),
        (f"Contradições ({d['contradicoes']['n']} pares)", _faixa(d["contradicoes"])),
        (f"Fatos distintos parecidos ({d['distintos']['n']} pares)", _faixa(d["distintos"])),
        ("`MEMORY_DEDUP_MIN_SIMILARITY` sugerido", _limiar(d["valor"])),
    ]
    return "\n".join(["| Métrica | Valor |", "|---|---|", *(f"| {a} | {b} |" for a, b in linhas)])


def relatorio(r: dict) -> str:
    """O relatório legível para o terminal."""
    m, d = r["min_similarity"], r["dedup"]
    out = [f"Modelo de embedding: {r['provedor'] or '-'}", "", "Perguntas (score da melhor memória)", ""]
    for l in r["perguntas"]:
        if l["certas"]:
            marca = "certa " + _n(l["melhor_certa"])
            if l["mais_proxima"] not in l["certas"]:
                marca += f" (mais próxima: memória {l['mais_proxima']}, {_n(l['maior_score'])})"
        else:
            marca = f"sem certa, maior {_n(l['maior_score'])}"
        out.append(f"  {l['id']:>2}. {l['texto']}  ->  {marca}")
    out += [
        "",
        f"AUC (certa × errada, nas perguntas com memória certa): {_n(r['auc'])}",
        f"Menor melhor certa: {_n(m['menor_melhor_certa'])}",
        f"Maior score sem memória certa: {_n(m['maior_sem_certa'])}",
        f"Sugestão: MEMORY_MIN_SIMILARITY={m['valor']}",
    ]
    e = m["no_limiar_sugerido"]
    out.append(
        f"  No limiar sugerido: {len(e['certas_abaixo'])} pergunta(s) com memória certa ficariam sem ela, "
        f"{len(e['sem_certa_acima'])} sem memória certa receberiam memórias."
    )
    out += [
        "",
        "Memória × memória (os dois como passage, sem instrução)",
        f"  Repetições:   {_faixa(d['repeticoes'])}",
        f"  Contradições: {_faixa(d['contradicoes'])}",
        f"  Distintos:    {_faixa(d['distintos'])}"
        f" ({d['distintos_acima']} de {d['distintos']['n']} ficam acima do limiar e vão ao consolidador, que decide)",
        f"Sugestão: MEMORY_DEDUP_MIN_SIMILARITY={d['valor']}",
    ]
    for aviso in m["avisos"] + d["avisos"]:
        out += ["", f"AVISO: {aviso}"]
    out += ["", "Tabela para a documentação", "", tabela_markdown(r)]
    return "\n".join(out)
