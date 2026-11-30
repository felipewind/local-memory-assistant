import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import EMBED_MODEL, FakeLLM
from lma.db import repo
from lma.db.models import Memory

SCRIPT = Path(__file__).parent.parent / "scripts" / "demo.py"
_spec = importlib.util.spec_from_file_location("demo", SCRIPT)
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


def _demo_user(session):
    return repo.find_user_by_name(session, "Demo")


def test_popular_cria_usuario_memorias_e_conversa(session_factory, llm):
    memorias, mensagens = demo.popular(session_factory, llm, EMBED_MODEL)

    assert (memorias, mensagens) == (len(demo.MEMORIAS), len(demo.CONVERSA))
    assert 12 <= memorias <= 18
    with session_factory() as session:
        user = _demo_user(session)
        assert [u.name for u in repo.list_users(session)] == ["Demo"]
        todas = repo.list_memories(session, user.id)
        assert len(todas) == memorias
        assert {m.embedding_model for m in todas} == {EMBED_MODEL}
        assert {m.kind for m in todas} == {"semantic", "episodic"}
        assert len({m.type for m in todas}) >= 5
        assert len({m.importance for m in todas}) >= 4
        # as memórias são codificadas como o app as codifica: sem prefixo, tipo "passage"
        assert llm.embed_calls == [([m.content for m in demo.MEMORIAS], "passage")]

        conversas = repo.list_conversations(session, user.id)
        assert len(conversas) == 1
        msgs = repo.list_messages(session, conversas[0].id)
        assert [m.role for m in msgs] == ["user", "assistant"] * (mensagens // 2)
        assert conversas[0].extracted_up_to_message_id == msgs[-1].id


def test_ciclo_de_vida_das_memorias_da_demo(session_factory, llm):
    demo.popular(session_factory, llm, EMBED_MODEL)
    with session_factory() as session:
        user = _demo_user(session)
        por_status = {s: repo.list_memories(session, user.id, status=s) for s in ("active", "superseded", "expired")}
        assert len(por_status["superseded"]) == 2 and len(por_status["expired"]) == 1
        for antiga in por_status["superseded"]:
            nova = repo.get_memory(session, antiga.superseded_by)
            assert nova.status == "active"
        # episódica de pouca importância ativa nasce com validade, como no app
        validades = [m for m in por_status["active"] if m.kind == "episodic" and m.importance <= 2]
        assert validades and all(m.expires_at is not None for m in validades)


def test_recusa_banco_com_outro_usuario(session_factory, llm, user_id):
    # "Ana" é criada pela fixture user_id
    with pytest.raises(demo.BancoProtegido, match="Ana"):
        demo.verificar_banco(session_factory)
    assert llm.embed_calls == []


def test_aceita_banco_vazio_e_banco_so_com_demo(session_factory, llm):
    assert demo.verificar_banco(session_factory) is False
    demo.popular(session_factory, llm, EMBED_MODEL)
    assert demo.verificar_banco(session_factory) is True


def test_refazer_substitui_os_dados_do_demo(session_factory, llm):
    demo.popular(session_factory, llm, EMBED_MODEL)
    demo.popular(session_factory, llm, EMBED_MODEL, refazer=True)
    with session_factory() as session:
        user = _demo_user(session)
        assert len(repo.list_users(session)) == 1
        assert repo.count_user_data(session, user.id) == (1, len(demo.MEMORIAS))


def test_falha_do_provedor_nao_grava_nada(session_factory):
    llm = FakeLLM()
    llm.embed_error = ConnectionError("fora do ar")
    with pytest.raises(ConnectionError):
        demo.popular(session_factory, llm, EMBED_MODEL)
    with session_factory() as session:
        assert repo.list_users(session) == []


def test_main_provedor_fora_do_ar_sai_com_erro_claro(tmp_path):
    """Roda o script de verdade, num SQLite em arquivo e com um servidor de embeddings que
    não existe: mensagem clara, código de saída 1 e nada gravado."""
    db = tmp_path / "demo.db"
    from sqlalchemy import create_engine

    from lma.db.models import Base

    engine = create_engine(f"sqlite:///{db}")
    Base.metadata.create_all(engine)
    engine.dispose()
    env = {
        "PATH": "/usr/bin:/bin",
        "DATABASE_URL": f"sqlite:///{db}",
        "CHAT_PROVIDER": "openai_compatible",
        "CHAT_BASE_URL": "http://127.0.0.1:9/v1",
        "CHAT_MODEL": "x",
        "EMBED_PROVIDER": "openai_compatible",
        "EMBED_BASE_URL": "http://127.0.0.1:9/v1",
        "EMBED_MODEL": "x",
    }
    resultado = subprocess.run(
        [sys.executable, "-I", str(SCRIPT)], env=env, capture_output=True, text=True, cwd=tmp_path, timeout=60
    )
    assert resultado.returncode == 1, resultado.stderr
    assert "Não consegui codificar as memórias" in resultado.stderr
    assert "Nada foi gravado" in resultado.stderr
