#!/usr/bin/env python3
"""Calibra MEMORY_MIN_SIMILARITY e MEMORY_DEDUP_MIN_SIMILARITY para o EMBED_PROVIDER atual.

Codifica as perguntas e as memórias de scripts/calibracao.json (dados fictícios) com o modelo
de embedding configurado no .env, exatamente como o app, e sugere os dois limiares. Quando
trocar de modelo, de instrução ou de provedor, rode de novo e confira os números antes de
mexer no perfil (src/lma/providers.py) ou no .env.

    python scripts/calibrar.py                  # relatório e tabela em markdown
    python scripts/calibrar.py --json           # tudo em JSON
    python scripts/calibrar.py --dados outro.json

Precisa do servidor de embeddings no ar (LM Studio, Ollama) ou da chave do provedor de nuvem.
O cálculo está em src/lma/calibracao.py.
"""

import argparse
import json
import sys
from pathlib import Path

import openai

from lma.calibracao import DadosInvalidos, calibrar, carregar_dados, relatorio
from lma.config import Settings
from lma.llm import EmbeddingError, OpenAICompatClient
from lma.providers import ChatConfig, ProviderError, chat_config, embed_config

DADOS_PADRAO = Path(__file__).with_name("calibracao.json")


def criar_cliente(settings: Settings) -> OpenAICompatClient:
    """O cliente com o provedor de embeddings configurado. A calibração não conversa com
    nenhum modelo: se a conversa estiver mal configurada (chave que falta, por exemplo),
    usa-se uma configuração de conversa vazia em vez de recusar."""
    embedding = embed_config(settings)
    try:
        chat = chat_config(settings)
    except ProviderError:
        chat = ChatConfig(
            provider="nenhum", label="-", base_url=embedding.base_url, api_key=None, model="-",
            max_tokens_param="max_tokens", temperature=None, structured_output="prompt",
            context_source="fixed",
        )
    return OpenAICompatClient(chat, embedding)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sugere os limiares de similaridade do modelo de embedding atual.")
    parser.add_argument("--dados", type=Path, default=DADOS_PADRAO, help=f"arquivo de calibração (padrão: {DADOS_PADRAO.name})")
    parser.add_argument("--json", action="store_true", help="imprime o resultado em JSON")
    args = parser.parse_args(argv)

    try:
        dados = carregar_dados(args.dados)
        settings = Settings()
        cliente = criar_cliente(settings)
        resultado = calibrar(cliente, dados, embed_config(settings).describe())
    except (DadosInvalidos, ProviderError, EmbeddingError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    except openai.APIConnectionError as e:
        cfg = embed_config(Settings())
        print(
            f"Erro: não consegui falar com o servidor de embeddings ({cfg.label}, {cfg.base_url}): "
            f"{e.__cause__ or e}.\nConfira se ele está no ar e se EMBED_PROVIDER e EMBED_BASE_URL estão certos.",
            file=sys.stderr,
        )
        return 1
    except openai.OpenAIError as e:
        print(f"Erro do provedor de embeddings: {e}", file=sys.stderr)
        return 1

    print(json.dumps(resultado, ensure_ascii=False, indent=2) if args.json else relatorio(resultado))
    return 0


if __name__ == "__main__":
    sys.exit(main())
