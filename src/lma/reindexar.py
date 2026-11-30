"""Reindexa as memórias de todos os usuários com o modelo de embedding atual.

Depois de trocar EMBED_PROVIDER ou EMBED_MODEL, as memórias codificadas pelo modelo
anterior ficam fora da busca até serem reindexadas. A página Memórias faz isso para um
usuário; este comando, para todos:

    python -m lma.reindexar            # só as de outro modelo
    python -m lma.reindexar --todas    # todas (depois de mudar EMBED_PASSAGE_PREFIX)
"""

import argparse
import sys

from lma import providers
from lma.chat_service import ChatService
from lma.config import get_settings
from lma.db.session import make_session_factory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lma.reindexar", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--todas", action="store_true", help="recalcula todas as memórias, mesmo as do modelo atual"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    try:
        llm = providers.make_llm(settings)
    except providers.ProviderError as e:
        print(f"Configuração de provedor inválida: {e}", file=sys.stderr)
        return 2
    service = ChatService(make_session_factory(settings.database_url), llm, settings)
    print(f"Modelo de embedding atual: {service.embed_config.describe()} ({service.embed_config.base_url})")

    failed = False
    for user in service.list_users():
        status = service.embedding_status(user.id)
        if not args.todas and not status.count:
            print(f"- {user.name}: nada a reindexar.")
            continue
        report = service.reindex_memories(user.id, everything=args.todas)
        line = f"- {user.name}: {report.done} de {report.total} memórias reindexadas."
        if report.error:
            failed = True
            line += f" Parou com erro (as já reindexadas ficaram gravadas): {report.error}"
        print(line)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
