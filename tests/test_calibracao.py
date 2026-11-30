import json
import subprocess
import sys
from pathlib import Path

import pytest

from lma.calibracao import (
    DadosInvalidos,
    auc,
    calibrar,
    carregar_dados,
    relatorio,
    sugerir_dedup,
    sugerir_min_similarity,
    tabela_markdown,
)
from conftest import FakeLLM

DADOS = Path(__file__).parent.parent / "scripts" / "calibracao.json"


def test_auc_separacao_perfeita():
    assert auc([0.9, 0.8], [0.3, 0.2]) == 1.0


def test_auc_empate_vale_meio():
    assert auc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_auc_ao_contrario():
    assert auc([0.1, 0.2], [0.8, 0.9]) == 0.0


def test_auc_mista():
    # 3 dos 4 pares (positivo > negativo)
    assert auc([0.9, 0.4], [0.3, 0.5]) == 0.75


def test_auc_sem_positivos_ou_negativos():
    with pytest.raises(ValueError):
        auc([], [0.1])
    with pytest.raises(ValueError):
        auc([0.1], [])


def test_min_similarity_faixas_separadas():
    s = sugerir_min_similarity([0.47, 0.60, 0.55], [0.37, 0.20])
    assert (s.maior_sem_certa, s.menor_melhor_certa) == (0.37, 0.47)
    assert s.valor == 0.42  # ponto médio, em duas casas
    assert not s.sobrepoe and not s.avisos


def test_min_similarity_folga_minima_mantem_o_valor_dentro_da_faixa():
    s = sugerir_min_similarity([0.401], [0.400])
    assert 0.400 < s.valor <= 0.401


def test_min_similarity_faixas_sobrepostas_avisam():
    s = sugerir_min_similarity([0.35, 0.60], [0.45, 0.20])
    assert s.sobrepoe
    assert len(s.avisos) == 1 and "sobrepõem" in s.avisos[0]
    assert 0.35 <= s.valor <= 0.45


def test_dedup_fica_abaixo_da_menor_contradicao():
    s = sugerir_dedup([0.79, 0.90], [0.566, 0.70], [0.30, 0.50])
    assert s.valor == 0.55
    assert s.valor < s.contradicoes.minimo
    assert not s.avisos
    assert s.distintos_acima == 0


def test_dedup_avisa_se_repeticao_nao_chega_ao_consolidador():
    s = sugerir_dedup([0.50, 0.90], [0.70], [0.30])
    assert any("duplicata" in a for a in s.avisos)


def test_dedup_conta_distintos_acima_do_limiar():
    s = sugerir_dedup([0.9], [0.60], [0.58, 0.40])
    assert s.valor == 0.59 and s.distintos_acima == 0
    s = sugerir_dedup([0.9], [0.60], [0.595, 0.40])
    assert s.distintos_acima == 1


def test_dados_fornecidos_estao_no_formato():
    dados = carregar_dados(DADOS)
    assert 20 <= len(dados["memorias"]) <= 30
    assert len(dados["perguntas"]) == 15
    assert sum(1 for p in dados["perguntas"] if p["certas"]) == 10
    assert all(m["texto"].startswith("O usuário ") for m in dados["memorias"])
    assert all(dados["pares"][g] for g in ("repeticoes", "contradicoes", "distintos"))


def test_dados_com_memoria_inexistente(tmp_path):
    dados = json.loads(DADOS.read_text(encoding="utf-8"))
    dados["perguntas"][0]["certas"] = [999]
    arquivo = tmp_path / "x.json"
    arquivo.write_text(json.dumps(dados), encoding="utf-8")
    with pytest.raises(DadosInvalidos, match="999"):
        carregar_dados(arquivo)


def test_calibracao_ponta_a_ponta_com_fake_llm():
    llm = FakeLLM()
    dados = carregar_dados(DADOS)
    r = calibrar(llm, dados, "Falso · embedding-falso")

    # Perguntas como query, memórias e pares como passage (como o app).
    tipos = [kind for _, kind in llm.embed_calls]
    assert tipos.count("query") == 1 and tipos.count("passage") == 2
    assert len(llm.embed_calls[0][0]) == len(dados["memorias"])
    assert llm.embed_calls[1] == ([p["texto"] for p in dados["perguntas"]], "query")

    assert len(r["perguntas"]) == 15
    assert 0.5 < r["auc"] <= 1.0
    assert 0.0 < r["min_similarity"]["valor"] < 1.0
    assert 0.0 < r["dedup"]["valor"] < 1.0
    assert r["dedup"]["valor"] < r["dedup"]["contradicoes"]["minimo"]
    assert len(r["pares"]) == sum(len(dados["pares"][g]) for g in dados["pares"])
    json.dumps(r)  # serializável

    texto = relatorio(r)
    assert "MEMORY_MIN_SIMILARITY=" in texto and "MEMORY_DEDUP_MIN_SIMILARITY=" in texto
    tabela = tabela_markdown(r)
    assert tabela.startswith("| Métrica | Valor |")
    assert "Falso · embedding-falso" in tabela


def test_script_com_servidor_fora_do_ar_sai_com_mensagem_clara(tmp_path):
    raiz = Path(__file__).parent.parent
    ambiente = {
        "PATH": "/usr/bin:/bin",
        "EMBED_PROVIDER": "openai_compatible",
        "EMBED_BASE_URL": "http://127.0.0.1:9/v1",  # porta fechada: recusa na hora
        "EMBED_MODEL": "modelo-falso",
        "CHAT_PROVIDER": "openai_compatible",
        "CHAT_BASE_URL": "http://127.0.0.1:9/v1",
        "CHAT_MODEL": "modelo-falso",
    }
    proc = subprocess.run(
        [sys.executable, str(raiz / "scripts" / "calibrar.py")],
        cwd=tmp_path, env=ambiente, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "não consegui falar com o servidor de embeddings" in proc.stderr
