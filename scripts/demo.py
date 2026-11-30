#!/usr/bin/env python3
"""Popula um banco DESCARTÁVEL com dados fictícios, para demonstrar o app sem expor conversas reais.

Cria o usuário "Demo", cerca de 15 memórias inventadas (de várias naturezas, tipos e
importâncias, com uma substituída e uma expirada, para a página Memórias ter o que mostrar) e
uma conversa curta. As memórias são codificadas pelo EMBED_PROVIDER configurado, exatamente
como o app faz, e gravam o modelo usado.

    docker compose exec db createdb -U lma lma_demo
    DATABASE_URL=postgresql+psycopg://lma:lma@localhost:5432/lma_demo alembic upgrade head
    DATABASE_URL=postgresql+psycopg://lma:lma@localhost:5432/lma_demo python scripts/demo.py
    DATABASE_URL=postgresql+psycopg://lma:lma@localhost:5432/lma_demo streamlit run src/lma/ui/app.py

O script recusa rodar se o banco tiver algum usuário diferente de "Demo": é a proteção do
seu banco de verdade. Com --refazer, apaga as conversas e memórias do "Demo" e popula de novo.
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from lma import providers
from lma.config import Settings
from lma.db import repo
from lma.db.models import Memory
from lma.db.session import make_session_factory
from lma.llm import LLM
from lma.memory.forgetting import Forgetting

USUARIO = "Demo"
TITULO = "Migração do serviço para Go"
EPISODICA_VALIDADE_DIAS = 180  # a mesma validade padrão do app (MEMORY_EPISODIC_TTL_DAYS)
EPISODICA_IMPORTANCIA_MAX = 2  # e o mesmo limite de "pouca importância"


@dataclass(frozen=True)
class MemoriaDemo:
    kind: str
    type: str
    importance: int
    content: str
    de_conversa: bool = False  # veio da conversa de demonstração
    substituida_por: int | None = None  # índice (em MEMORIAS) da que a substituiu
    expirada: bool = False


MEMORIAS: list[MemoriaDemo] = [
    MemoriaDemo("semantic", "fact", 5, "O usuário trabalha na Acme Logística, como engenheiro de software.", True),
    MemoriaDemo("semantic", "constraint", 5, "O usuário não pode usar LangSmith na empresa.", True),
    MemoriaDemo("semantic", "fact", 4, "O usuário migrou para Go no trabalho.", True),
    MemoriaDemo("semantic", "fact", 4, "O usuário usa Python no trabalho.", substituida_por=2),
    MemoriaDemo("semantic", "fact", 3, "O usuário mora em Porto Alegre."),
    MemoriaDemo("semantic", "fact", 3, "O usuário mora em Curitiba.", substituida_por=4),
    MemoriaDemo("semantic", "preference", 4, "O usuário prefere respostas curtas, com exemplos de código.", True),
    MemoriaDemo("semantic", "interest", 4, "O usuário tem interesse em sistemas de memória para agentes de IA."),
    MemoriaDemo("semantic", "goal", 4, "O usuário quer lançar um projeto de código aberto em 2027."),
    MemoriaDemo("semantic", "preference", 2, "O usuário gosta de café sem açúcar."),
    MemoriaDemo("semantic", "fact", 3, "O usuário tem uma gata chamada Mia."),
    MemoriaDemo("semantic", "interest", 2, "O usuário faz trilhas nos fins de semana."),
    MemoriaDemo("episodic", "event", 3, "Em 14/11/2026, o usuário apresentou o plano de migração para Go à equipe."),
    MemoriaDemo("episodic", "event", 1, "Em 02/11/2026, o usuário foi a um show de jazz."),
    MemoriaDemo("episodic", "event", 2, "Em 05/05/2026, o usuário participou de um workshop de SQL.", expirada=True),
]

CONVERSA: list[tuple[str, str]] = [
    ("user", "Oi! Pode me ajudar a organizar a migração do nosso serviço de Python para Go?"),
    ("assistant", "Claro. Quais são as partes do serviço e de quanto tempo vocês dispõem?"),
    (
        "user",
        "É o serviço de roteirização da Acme Logística. Tenho umas seis semanas e não posso "
        "usar LangSmith, só ferramentas aprovadas pela empresa. Prefiro respostas curtas, com código.",
    ),
    (
        "assistant",
        "Entendido. Comece pelos endpoints de leitura, que têm menos efeitos colaterais, e rode "
        "os dois serviços em paralelo comparando as respostas. Para observabilidade, use logs "
        "estruturados e métricas no lugar do LangSmith.",
    ),
    ("user", "Boa. E como organizo os testes durante a migração?"),
    (
        "assistant",
        "Escreva testes de contrato sobre a API, que valem para os dois serviços, e rode-os "
        "contra o Python e contra o Go a cada mudança. Quando os resultados coincidirem, "
        "troque o tráfego aos poucos.",
    ),
]


class BancoProtegido(Exception):
    """O banco tem usuários que não são o "Demo": o script não toca nele."""


def verificar_banco(session_factory: sessionmaker[Session]) -> bool:
    """True se o "Demo" já existe. BancoProtegido se houver qualquer outro usuário."""
    with session_factory() as session:
        nomes = [u.name for u in repo.list_users(session)]
    outros = [n for n in nomes if n.lower() != USUARIO.lower()]
    if outros:
        raise BancoProtegido(", ".join(outros))
    return bool(nomes)


def popular(
    session_factory: sessionmaker[Session],
    llm: LLM,
    embedding_model: str,
    agora: datetime | None = None,
    refazer: bool = False,
) -> tuple[int, int]:
    """Grava o "Demo", suas memórias e a conversa. Devolve (memórias, mensagens).

    Com refazer, apaga antes as conversas e memórias do "Demo". A chamada ao provedor de
    embeddings vem antes de qualquer escrita, para uma falha dele não apagar nem gravar nada.
    """
    agora = agora or datetime.now(timezone.utc)
    vetores = llm.embed([m.content for m in MEMORIAS], "passage")
    if len(vetores) != len(MEMORIAS):
        raise ValueError(f"{len(vetores)} vetores para {len(MEMORIAS)} memórias")
    esquecimento = Forgetting(EPISODICA_VALIDADE_DIAS, EPISODICA_IMPORTANCIA_MAX, unused_days=0)

    with session_factory.begin() as session:
        usuario = repo.find_user_by_name(session, USUARIO) or repo.create_user(session, USUARIO)
        if refazer:
            repo.delete_user_data(session, usuario.id)
        conversa = repo.create_conversation(session, usuario.id, TITULO)
        ultima = None
        for papel, texto in CONVERSA:
            ultima = repo.add_message(session, conversa.id, papel, texto)
        # A demonstração já "extraiu" a conversa: um "Nova conversa" não a lê de novo.
        conversa.extracted_up_to_message_id = ultima.id

        criadas: list[Memory] = []
        for demo, vetor in zip(MEMORIAS, vetores):
            validade = esquecimento.expires_at(demo.kind, demo.importance, agora)
            if demo.expirada:
                validade = agora - timedelta(days=10)
            criadas.append(
                repo.add_memory(
                    session,
                    Memory(
                        user_id=usuario.id,
                        kind=demo.kind,
                        type=demo.type,
                        content=demo.content,
                        importance=demo.importance,
                        embedding=vetor,
                        embedding_model=embedding_model,
                        source_conversation_id=conversa.id if demo.de_conversa else None,
                        status="expired" if demo.expirada else "active",
                        expires_at=validade,
                    ),
                )
            )
        for demo, memoria in zip(MEMORIAS, criadas):
            if demo.substituida_por is not None:
                repo.supersede_memory(session, memoria.id, criadas[demo.substituida_por].id)
    return len(MEMORIAS), len(CONVERSA)


def _instrucoes_banco() -> str:
    return (
        "Para criar um banco descartável (com o compose no ar):\n"
        "  docker compose exec db createdb -U lma lma_demo\n"
        "  DATABASE_URL=postgresql+psycopg://lma:lma@localhost:5432/lma_demo alembic upgrade head\n"
        "  DATABASE_URL=postgresql+psycopg://lma:lma@localhost:5432/lma_demo python scripts/demo.py"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Popula um banco descartável com dados fictícios de demonstração.")
    parser.add_argument(
        "--refazer", action="store_true", help='apaga as conversas e memórias do usuário "Demo" e popula de novo'
    )
    args = parser.parse_args(argv)

    settings = Settings()
    url = settings.database_url
    alvo = make_url(url).render_as_string(hide_password=True)
    try:
        llm = providers.make_llm(settings)
        embedding = providers.embed_config(settings)
    except providers.ProviderError as e:
        print(f"Configuração de provedor inválida: {e}", file=sys.stderr)
        return 2
    session_factory = make_session_factory(url)

    print(f"Banco: {alvo}")
    try:
        existe = verificar_banco(session_factory)
    except BancoProtegido as e:
        print(
            f'Recusei: este banco já tem outros usuários ({e}), e o script só roda num banco sem eles.\n'
            "Ele existe para não misturar dados fictícios com os seus.\n" + _instrucoes_banco(),
            file=sys.stderr,
        )
        return 1
    except SQLAlchemyError as e:
        print(
            f"Não consegui ler o banco ({type(e).__name__}). Confira se o PostgreSQL está no ar "
            "(docker compose up -d), se o banco existe e se as migrações foram aplicadas "
            "(alembic upgrade head).\n" + _instrucoes_banco(),
            file=sys.stderr,
        )
        return 1

    if existe:
        with session_factory() as session:
            conversas, memorias = repo.count_user_data(session, repo.find_user_by_name(session, USUARIO).id)
        if (conversas or memorias) and not args.refazer:
            print(
                f'O usuário "{USUARIO}" já tem {conversas} conversa(s) e {memorias} memória(s). '
                "Use --refazer para apagar e popular de novo.",
                file=sys.stderr,
            )
            return 1

    print(f"Codificando as memórias com {embedding.describe()} ({embedding.base_url})...")
    try:
        memorias, mensagens = popular(session_factory, llm, embedding.model, refazer=args.refazer)
    except SQLAlchemyError as e:
        print(f"Erro ao gravar no banco: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # o provedor de embeddings: fora do ar, sem chave, modelo não carregado...
        print(
            f"Não consegui codificar as memórias com {embedding.label} ({embedding.base_url}): "
            f"{type(e).__name__}: {e}\n"
            "Confira se o servidor está no ar (LM Studio com o modelo de embedding, Ollama) ou se a chave "
            "do provedor de nuvem está no .env, e se EMBED_PROVIDER e EMBED_BASE_URL estão certos. "
            "Nada foi gravado.",
            file=sys.stderr,
        )
        return 1

    print(
        f'Pronto: usuário "{USUARIO}" com {memorias} memórias e uma conversa de {mensagens} mensagens.\n'
        "Para abrir o app neste banco, rode-o com o mesmo DATABASE_URL:\n"
        "  streamlit run src/lma/ui/app.py"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
