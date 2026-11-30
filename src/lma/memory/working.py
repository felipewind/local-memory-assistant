"""Memória de curto prazo: janela deslizante + resumo progressivo.

As mensagens nunca são apagadas. O resumo cobre tudo até
conversation.summarized_up_to_message_id; só as mensagens posteriores vão ao modelo.
"""

from dataclasses import dataclass

from sqlalchemy.orm import Session

from lma import prompts
from lma.db import repo
from lma.db.models import Conversation, Message
from lma.llm import LLM

# O Gemma raciocina antes de responder e esse raciocínio conta no limite; com um teto
# apertado a resposta volta vazia. O tamanho do resumo é controlado pelo prompt.
SUMMARY_MAX_TOKENS = 2000


@dataclass
class ConversationState:
    conversation: Conversation
    messages: list[Message]  # ainda não cobertas pelo resumo

    @property
    def summary(self) -> str:
        return self.conversation.summary


def load_state(session: Session, conversation_id: int) -> ConversationState:
    conversation = repo.get_conversation(session, conversation_id)
    messages = repo.list_messages(session, conversation_id, after_id=conversation.summarized_up_to_message_id)
    return ConversationState(conversation, messages)


def summarize_limit(context_window: int, reserve: int, threshold: float) -> int:
    """Tokens acima dos quais o resumo dispara: fração do contexto disponível para o prompt."""
    return int(threshold * (context_window - reserve))


def needs_summarization(used_tokens: int, limit: int) -> bool:
    return used_tokens > limit


def split_for_summary(messages: list[Message], keep_recent: int) -> tuple[list[Message], list[Message]]:
    """Separa (a resumir, a manter). A parte mantida sempre começa numa mensagem do usuário."""
    cut = max(0, len(messages) - keep_recent)
    while cut < len(messages) and messages[cut].role != "user":
        cut += 1
    return messages[:cut], messages[cut:]


def summarize(
    session: Session,
    llm: LLM,
    state: ConversationState,
    keep_recent: int,
    max_tokens: int = SUMMARY_MAX_TOKENS,
) -> bool:
    """Incorpora as mensagens antigas ao resumo. Devolve False se não havia o que resumir."""
    old, _recent = split_for_summary(state.messages, keep_recent)
    if not old:
        return False
    transcript = "\n".join(f"{prompts.ROLE_LABELS.get(m.role, m.role)}: {m.content}" for m in old)
    new_summary = llm.complete(
        [
            {"role": "system", "content": prompts.SUMMARIZER_SYSTEM},
            {
                "role": "user",
                "content": prompts.SUMMARIZER_USER.format(
                    summary=state.summary or "(vazio)", transcript=transcript
                ),
            },
        ],
        max_tokens=max_tokens,
    )
    if not new_summary:
        return False  # resposta vazia: melhor manter as mensagens no contexto do que perdê-las
    state.conversation.summary = new_summary
    state.conversation.summarized_up_to_message_id = old[-1].id
    state.messages = state.messages[len(old):]
    session.flush()
    return True
