"""Monta o prompt enviado ao modelo dentro de um orçamento de tokens."""

from dataclasses import dataclass, field

from lma import prompts
from lma.llm import Messages
from lma.tokens import MESSAGE_OVERHEAD, estimate_messages, estimate_text


@dataclass
class BuiltContext:
    """As partes do prompt, separadas para poderem ser gravadas e explicadas na interface."""

    system_prompt: str
    summary: str
    history: Messages  # mensagens recentes que couberam no orçamento
    user_text: str
    dropped_count: int = 0  # mensagens da janela descartadas por falta de orçamento
    memories: list[dict] = field(default_factory=list)  # memórias enviadas: {id, content, score}

    @property
    def memories_section(self) -> str:
        if not self.memories:
            return ""
        lines = "\n".join(f"- {m['content']}" for m in self.memories)
        return prompts.MEMORIES_SECTION.format(memories=lines)

    @property
    def system_content(self) -> str:
        """Memórias e resumo viajam dentro da mensagem system: o template do Gemma aceita um só
        system. Ordem: instruções → o que se sabe do usuário → resumo desta conversa."""
        parts = [self.system_prompt, self.memories_section]
        if self.summary:
            parts.append(prompts.SUMMARY_SECTION.format(summary=self.summary))
        return "\n\n".join(p for p in parts if p)

    @property
    def messages(self) -> Messages:
        """A lista exata enviada ao modelo."""
        return (
            [{"role": "system", "content": self.system_content}]
            + list(self.history)
            + [{"role": "user", "content": self.user_text}]
        )


def fit_memories(memories: list[dict], budget: int, ratio: float = 1.0) -> list[dict]:
    """As memórias, na ordem recebida (por score), enquanto couberem no orçamento próprio."""
    kept, used = [], estimate_text(prompts.MEMORIES_SECTION.format(memories=""), ratio)
    for m in memories:
        size = estimate_text(m["content"], ratio) + MESSAGE_OVERHEAD
        if used + size > budget:
            break
        kept.append(m)
        used += size
    return kept


def build_context(
    summary: str,
    history: Messages,
    user_text: str,
    budget: int,
    ratio: float = 1.0,
    system_prompt: str | None = None,
    memories: list[dict] | None = None,
    memory_budget: int = 0,
) -> BuiltContext:
    """system (+ memórias + resumo) → mensagens recentes → pergunta atual.

    As memórias têm orçamento próprio (memory_budget). Se o prompt ainda passar do
    orçamento geral (a sumarização roda depois da resposta, então um turno muito longo
    pode estourar), descarta as mensagens recentes mais antigas.
    """
    built = BuiltContext(
        system_prompt or prompts.SYSTEM_PROMPT,
        summary,
        list(history),
        user_text,
        memories=fit_memories(memories or [], memory_budget, ratio),
    )
    while built.history and estimate_messages(built.messages, ratio) > budget:
        built.history.pop(0)
        while built.history and built.history[0]["role"] != "user":  # manter a alternância user/assistant
            built.history.pop(0)
    built.dropped_count = len(history) - len(built.history)
    return built
