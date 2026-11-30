"""Orquestra um turno: carregar estado e recuperar memórias → montar contexto → gerar →
persistir → manter memória (resumo e extração)."""

import time
from collections.abc import Iterator
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from sqlalchemy.orm import Session, sessionmaker

from lma import prompts, providers
from lma.config import Settings
from lma.context_builder import BuiltContext, build_context, fit_memories
from lma.db import repo
from lma.db.models import Conversation, Memory, Message, TurnContext, User
from lma.llm import LLM, Messages, Usage, embed_input
from lma.memory import consolidator, extractor, forgetting, retriever, working
from lma.memory.consolidator import Neighbor
from lma.memory.extractor import Dedup, ExtractionReport
from lma.memory.forgetting import Forgetting
from lma.memory.ranking import Scoring
from lma.memory.retriever import RetrievedMemory
from lma.tokens import MESSAGE_OVERHEAD, calibrate, estimate_messages, estimate_text

TITLE_MAX_CHARS = 40  # título automático, tirado da primeira pergunta
RENAMED_TITLE_MAX_CHARS = 80  # título dado à mão
NEW_CONVERSATION_TITLE = "Nova conversa"
USER_NAME_MAX_CHARS = 100
SEARCH_MAX_K = 50
REINDEX_BATCH = 64  # memórias por chamada ao provedor de embeddings na reindexação


@dataclass
class TurnInfo:
    """O que aconteceu no último turno — alimenta o painel de depuração."""

    conversation_id: int
    prompt: Messages
    reply: str
    usage: Usage | None
    used_tokens: int  # contexto que este turno ocupará no próximo prompt
    context_window: int
    summarized: bool = False
    memories: list[RetrievedMemory] = field(default_factory=list)  # candidatas, na ordem final
    retrieval_error: str | None = None
    extraction: ExtractionReport | None = None  # extração disparada pelo resumo deste turno


@dataclass
class SentContext:
    """Tudo o que foi enviado ao modelo em um turno, pronto para a interface explicar."""

    built: BuiltContext
    context_window: int
    budget: int
    prompt_tokens: int | None  # contagem real, quando o servidor informa
    completion_tokens: int | None
    tokens: dict[str, int]  # estimativa por seção: system, memories, summary, history, user


@dataclass
class SearchHit:
    """Um resultado da pesquisa de memórias e o que aconteceria com ele num turno."""

    memory: RetrievedMemory
    rank: int  # posição na ordem final (1 = a primeira)
    tokens: int  # estimativa do espaço que ocupa na seção de memórias

    @property
    def status(self) -> str:
        """sent | over_budget | outside_top_k | below_threshold | outside_candidates"""
        return self.memory.status

    @property
    def distance(self) -> float:
        """Distância de cosseno, a que o pgvector ordena (<=>): 1 − similaridade."""
        return 1.0 - self.memory.score


@dataclass
class MemorySearch:
    """A busca vetorial de um turno, feita à parte, sem gravar nada: para a tela de pesquisa."""

    query: str
    encoded_query: str  # o texto exatamente como foi para o modelo de embeddings
    keyword_query: str  # a consulta por palavras como o banco a vê
    embed_model: str
    embed_provider: str  # o rótulo do provedor (LM Studio, Ollama…)
    dimensions: int
    k: int
    candidates: int  # quantas um turno busca em cada lista (MEMORY_CANDIDATES)
    top_k: int  # no máximo quantas um turno envia (MEMORY_TOP_K)
    min_similarity: float
    budget_tokens: int
    total_memories: int  # memórias do usuário entre as quais a busca escolheu
    embed_seconds: float
    search_seconds: float
    hits: list[SearchHit]
    memories_section: str  # a seção como entraria no prompt


@dataclass
class EmbeddingStatus:
    """Quantas memórias do usuário foram codificadas por outro modelo que não o atual."""

    current: str
    outdated: dict[str, int]  # modelo → memórias (de qualquer situação)

    @property
    def count(self) -> int:
        return sum(self.outdated.values())


@dataclass
class ReindexReport:
    total: int = 0  # memórias a reindexar
    done: int = 0  # já gravadas com o modelo atual
    error: str | None = None


@dataclass
class LoadedContext:
    """Estado da conversa copiado para fora da sessão (é carregado em outra thread)."""

    window_ids: list[int]
    history: Messages
    summary: str
    system_prompt: str | None


class ChatService:
    def __init__(self, session_factory: sessionmaker[Session], llm: LLM, settings: Settings):
        self.session_factory = session_factory
        self.llm = llm
        self.settings = settings
        # Os provedores como configurados (providers.py): rótulos para a interface, o modelo
        # que as memórias gravam, os prefixos e os limiares do perfil de embedding.
        self.chat_config = providers.chat_config(settings)
        self.embed_config = providers.embed_config(settings)
        self.token_ratio = 1.0  # correção da estimativa de tokens, recalibrada a cada turno
        self.last_turn: TurnInfo | None = None
        # A da última "Nova conversa" de cada usuário, pelo id dele.
        self.last_extractions: dict[int, ExtractionReport] = {}
        # Fração do contexto disponível informada na interface; None → SUMMARIZE_THRESHOLD do .env.
        self.summarize_threshold_override: float | None = None

    # ---- usuários --------------------------------------------------------
    def list_users(self) -> list[User]:
        with self.session_factory() as session:
            return repo.list_users(session)

    def get_user(self, user_id: int) -> User:
        with self.session_factory() as session:
            return repo.get_user(session, user_id)

    def create_user(self, name: str) -> User:
        """Espaços das pontas e repetidos saem; nome vazio ou já usado (sem diferenciar
        maiúsculas) é recusado com ValueError."""
        name = " ".join((name or "").split())
        if not name:
            raise ValueError("Informe um nome.")
        if len(name) > USER_NAME_MAX_CHARS:
            raise ValueError(f"O nome pode ter no máximo {USER_NAME_MAX_CHARS} caracteres.")
        with self.session_factory.begin() as session:
            if repo.find_user_by_name(session, name) is not None:
                raise ValueError(f"Já existe um usuário chamado {name}.")
            return repo.create_user(session, name)

    def count_user_data(self, user_id: int) -> tuple[int, int]:
        """(conversas, memórias) do usuário."""
        with self.session_factory() as session:
            return repo.count_user_data(session, user_id)

    def delete_user_data(self, user_id: int) -> None:
        """Apaga tudo do usuário (conversas, mensagens, retratos, memórias) e mantém o
        usuário. Com delete_user, as únicas exceções à regra de que mensagens nunca são apagadas."""
        with self.session_factory.begin() as session:
            deleted = repo.delete_user_data(session, user_id)
        self._forget(user_id, deleted)

    def delete_user(self, user_id: int) -> None:
        """Apaga o usuário e tudo dele."""
        with self.session_factory.begin() as session:
            deleted = repo.delete_user(session, user_id)
        self._forget(user_id, deleted)

    def _forget(self, user_id: int, deleted_conversations: list[int]) -> None:
        """Tira do estado em memória do serviço o que apontava para dados apagados."""
        if self.last_turn and self.last_turn.conversation_id in set(deleted_conversations):
            self.last_turn = None
        self.last_extractions.pop(user_id, None)

    # ---- conversas -------------------------------------------------------
    def create_conversation(self, user_id: int) -> Conversation:
        with self.session_factory.begin() as session:
            return repo.create_conversation(session, user_id, NEW_CONVERSATION_TITLE)

    def list_conversations(self, user_id: int) -> list[Conversation]:
        with self.session_factory() as session:
            return repo.list_conversations(session, user_id)

    def get_conversation(self, conversation_id: int) -> Conversation:
        with self.session_factory() as session:
            return repo.get_conversation(session, conversation_id)

    def get_messages(self, conversation_id: int) -> list[Message]:
        """Histórico completo, incluindo o que já foi resumido (para exibição)."""
        with self.session_factory() as session:
            return repo.list_messages(session, conversation_id)

    def rename_conversation(self, conversation_id: int, title: str) -> None:
        """Espaços das pontas e repetidos saem; título vazio ou longo demais é recusado."""
        title = " ".join((title or "").split())
        if not title:
            raise ValueError("Informe um nome para a conversa.")
        if len(title) > RENAMED_TITLE_MAX_CHARS:
            raise ValueError(f"O nome pode ter no máximo {RENAMED_TITLE_MAX_CHARS} caracteres.")
        with self.session_factory.begin() as session:
            repo.get_conversation(session, conversation_id).title = title

    def set_system_prompt(self, conversation_id: int, text: str | None) -> None:
        """Texto vazio ou igual ao padrão grava None, e a conversa segue o padrão do código."""
        text = (text or "").strip()
        with self.session_factory.begin() as session:
            conversation = repo.get_conversation(session, conversation_id)
            conversation.system_prompt = None if text in ("", prompts.SYSTEM_PROMPT) else text

    def get_turn_contexts(self, conversation_id: int) -> dict[int, TurnContext]:
        with self.session_factory() as session:
            return repo.get_turn_contexts(session, conversation_id)

    def get_sent_context(self, turn_context: TurnContext) -> SentContext:
        """Reconstrói o prompt de um turno a partir do retrato gravado."""
        with self.session_factory() as session:
            history = repo.get_messages_by_ids(session, turn_context.history_message_ids)
            user_message = session.get(Message, turn_context.user_message_id)
        built = BuiltContext(
            system_prompt=turn_context.system_prompt,
            summary=turn_context.summary,
            history=[{"role": m.role, "content": m.content} for m in history],
            user_text=user_message.content if user_message else "",
            dropped_count=turn_context.dropped_count,
            memories=list(turn_context.retrieved_memories or []),
        )
        r = self.token_ratio
        summary_section = prompts.SUMMARY_SECTION.format(summary=built.summary) if built.summary else ""
        tokens = {
            "system": estimate_messages([{"content": built.system_prompt}], r),
            "memories": estimate_text(built.memories_section, r),
            "summary": estimate_text(summary_section, r),
            "history": estimate_messages(built.history, r),
            "user": estimate_messages([{"content": built.user_text}], r),
        }
        return SentContext(
            built,
            turn_context.context_window,
            turn_context.budget,
            turn_context.prompt_tokens,
            turn_context.completion_tokens,
            tokens,
        )

    # ---- memórias de longo prazo -----------------------------------------
    def list_memories(self, user_id: int, kind: str | None = None, status: str | None = None) -> list[Memory]:
        with self.session_factory() as session:
            return repo.list_memories(session, user_id, kind, status)

    def reactivate_memory(self, memory_id: int) -> None:
        """Desfaz uma substituição ou um esquecimento: a memória volta à busca."""
        with self.session_factory.begin() as session:
            repo.reactivate_memory(session, memory_id)

    def consolidate_memories(self, user_id: int, progress=None) -> ExtractionReport:
        """Passa o consolidador pelas memórias ativas que já existem, da mais antiga para a
        mais nova: cada uma é comparada com as que já passaram por ele e continuam ativas
        (e com as que ele juntou), como se tivesse acabado de ser extraída. Limpa repetições de antes da Etapa 3. Cada decisão é gravada na hora;
        uma falha do provedor para a rodada e o que já foi feito fica. As de outro modelo de
        embedding ficam de fora até serem reindexadas.

        progress(feitas, total), se dado, é chamada a cada memória."""
        report = ExtractionReport()
        dedup = self.dedup
        model = self.embedding_model
        with self.session_factory() as session:
            ids = sorted(
                m.id for m in repo.list_memories(session, user_id, status="active") if m.embedding_model == model
            )
        seen: set[int] = set()  # já visitadas ou criadas na rodada; a busca só traz as ativas
        for done, memory_id in enumerate(ids):
            if progress:
                progress(done, len(ids))
            with self.session_factory() as session:
                memory = repo.get_memory(session, memory_id)
                if memory.status != "active":  # substituída por uma decisão anterior da rodada
                    continue
                content, kind, embedding = memory.content, memory.kind, list(memory.embedding)
                neighbors = [
                    Neighbor(m.id, m.content, score, m.kind)
                    # todas as ativas: as ainda não visitadas não podem tirar do top as visitadas
                    for m, score in repo.search_memories(
                        session, user_id, embedding, len(ids) + len(seen), model=model
                    )
                    if m.id in seen and score >= dedup.min_similarity
                ][: dedup.neighbors]
            try:
                decision = consolidator.decide(
                    self.llm, content, kind, neighbors, self.settings.extraction_max_tokens
                )
                merged_embedding = (
                    self.llm.embed([decision.content], "passage")[0] if decision.action == "UPDATE" else None
                )
            except Exception as e:
                report.error = f"{type(e).__name__}: {e}"
                break
            report.consolidation_calls += decision.asked_model
            if decision.fallback:
                report.fallbacks.append(f"{content} — {decision.fallback}")
            with self.session_factory.begin() as session:
                seen |= self._apply_consolidation(
                    session, memory_id, decision, merged_embedding, model, report, self.forgetting
                )
        if progress:
            progress(len(ids), len(ids))
        return report

    @staticmethod
    def _apply_consolidation(
        session: Session, memory_id: int, decision, merged_embedding, model: str, report, forgetting_: Forgetting
    ) -> set[int]:
        """Uma decisão do consolidador sobre uma memória que já está no banco. Devolve as
        que continuam ativas e as seguintes devem enxergar."""
        memory = repo.get_memory(session, memory_id)
        if decision.action == "ADD":
            return {memory.id}
        target = repo.get_memory(session, decision.target.ref)
        if decision.action == "NOOP":  # repetida: fica a mais antiga
            repo.supersede_memory(session, memory.id, target.id)
            report.skipped.append(memory.content)
            return set()
        if decision.action == "SUPERSEDE":  # a mais nova vale
            repo.supersede_memory(session, target.id, memory.id)
            report.superseded.append((target.content, memory.content))
            return {memory.id}
        else:  # UPDATE: o texto juntado vira uma memória nova, e as duas ficam substituídas
            importance = max(memory.importance, target.importance)
            merged = repo.add_memory(
                session,
                Memory(
                    user_id=memory.user_id,
                    kind=target.kind,
                    type=target.type,
                    content=decision.content,
                    importance=importance,
                    embedding=merged_embedding,
                    embedding_model=model,
                    source_conversation_id=memory.source_conversation_id,
                    expires_at=forgetting_.expires_at(target.kind, importance, datetime.now(timezone.utc)),
                ),
            )
            repo.supersede_memory(session, target.id, merged.id)
            repo.supersede_memory(session, memory.id, merged.id)
            report.updated.append((target.content, decision.content))
            return {merged.id}

    def update_memory(
        self, memory_id: int, content: str, kind: str, type: str, importance: int, expires_at=...
    ) -> None:
        """Texto alterado recalcula o embedding, senão a busca continuaria achando o antigo; o
        de outro modelo também, já que a edição é uma chamada ao provedor de qualquer jeito.
        expires_at: datetime, None (sem validade) ou omitido (fica como está)."""
        content = " ".join(content.split())
        if not content:
            raise ValueError("A memória não pode ficar vazia; para tirá-la, apague.")
        with self.session_factory.begin() as session:
            memory = repo.get_memory(session, memory_id)
            if content != memory.content or memory.embedding_model != self.embedding_model:
                [memory.embedding] = self.llm.embed([content], "passage")
                memory.embedding_model = self.embedding_model
            memory.content = content
            memory.kind = kind
            memory.type = type
            memory.importance = importance
            if expires_at is not ...:
                memory.expires_at = expires_at

    def delete_memory(self, memory_id: int) -> None:
        with self.session_factory.begin() as session:
            repo.delete_memory(session, memory_id)

    # ---- modelo de embedding ---------------------------------------------
    @property
    def embedding_model(self) -> str:
        """O que as memórias gravam em embedding_model e o que a busca exige."""
        return self.embed_config.model

    def embedding_status(self, user_id: int) -> EmbeddingStatus:
        with self.session_factory() as session:
            return EmbeddingStatus(
                self.embedding_model, repo.count_by_other_model(session, user_id, self.embedding_model)
            )

    def reindex_memories(self, user_id: int, progress=None, everything: bool = False) -> ReindexReport:
        """Recalcula com o modelo atual o embedding das memórias do usuário codificadas por
        outro (everything=True: de todas, para quando muda o prefixo das memórias). Em lotes
        de REINDEX_BATCH, como o extrator: a chamada ao provedor vem antes de gravar, e o lote
        que falha não grava nada e para a rodada; os anteriores ficam. updated_at não muda.

        progress(feitas, total), se dado, é chamada a cada lote."""
        model = self.embedding_model
        with self.session_factory() as session:
            rows = repo.memories_to_reindex(session, user_id, model, everything)
        report = ReindexReport(total=len(rows))
        if progress:
            progress(0, report.total)
        for start in range(0, len(rows), REINDEX_BATCH):
            batch = rows[start : start + REINDEX_BATCH]
            try:
                vectors = self.llm.embed([content for _, content in batch], "passage")
                if len(vectors) != len(batch):
                    raise ValueError(f"{len(vectors)} vetores para {len(batch)} memórias")
            except Exception as e:
                report.error = f"{type(e).__name__}: {e}"
                break
            with self.session_factory.begin() as session:
                repo.set_embeddings(
                    session, [(id_, content, v) for (id_, content), v in zip(batch, vectors)], model
                )
            report.done += len(batch)
            if progress:
                progress(report.done, report.total)
        return report

    def extract_pending_memories(self, user_id: int) -> ExtractionReport:
        """Lê as mensagens que o extrator ainda não viu, em todas as conversas do usuário, e
        depois esquece o que venceu. Roda quando ele inicia uma nova conversa: o que ficou na
        janela da anterior não se perde."""
        report = ExtractionReport()
        with self.session_factory() as session:
            pending = [c.id for c in repo.conversations_pending_extraction(session, user_id)]
        if pending:
            window = self.context_window()
            for conversation_id in pending:
                report.merge(self._extract(conversation_id, None, window))  # um erro não para as outras
        report.expired = self.expire_memories(user_id)
        self.last_extractions[user_id] = report
        return report

    @property
    def scoring(self) -> Scoring:
        return Scoring(
            self.settings.memory_importance_weight,
            self.settings.memory_recency_half_life_days,
            self.settings.memory_recency_floor,
        )

    def _choose(self, candidates: list[RetrievedMemory]) -> list[RetrievedMemory]:
        """Limiar e top-k, como num turno; marca a situação de cada candidata."""
        return retriever.select(candidates, self.settings.memory_top_k, self.min_similarity)

    @property
    def min_similarity(self) -> float:
        """MEMORY_MIN_SIMILARITY, ou o limiar do perfil de embedding."""
        value = self.settings.memory_min_similarity
        return self.embed_config.min_similarity if value is None else value

    @property
    def dedup_min_similarity(self) -> float:
        value = self.settings.memory_dedup_min_similarity
        return self.embed_config.dedup_min_similarity if value is None else value

    def search_memories(
        self, user_id: int, query: str, k: int | None = None, kinds=None, types=None
    ) -> MemorySearch:
        """A recuperação de um turno, para inspeção: as k primeiras na ordem final e o que
        aconteceria com cada uma (limiar, top-k, orçamento). Busca mais que um turno quando
        k passa de MEMORY_CANDIDATES, sem mudar a ordem que o turno teria. Não grava nada.
        Uma falha no provedor de embeddings sobe para quem chamou."""
        candidates = self.settings.memory_candidates
        k = max(1, min(self.settings.memory_top_k if k is None else k, SEARCH_MAX_K))
        query = query.strip()
        started = time.perf_counter()
        embedding = retriever.embed_query(self.llm, query)
        embedded = time.perf_counter()
        with self.session_factory() as session:
            found = retriever.search(
                session, user_id, embedding, query, max(k, candidates), kinds, types,
                fuse_top=candidates, scoring=self.scoring, model=self.embedding_model,
            )
            searched = time.perf_counter()
            total = repo.count_memories(session, user_id, self.embedding_model)
            keyword_query = repo.describe_text_query(session, query)

        sent = fit_memories(
            [m.snapshot() for m in self._choose(found)], self.settings.memory_budget_tokens, self.token_ratio
        )
        retriever.mark_sent(found, {m["id"] for m in sent})
        hits = [
            SearchHit(m, rank, estimate_text(m.content, self.token_ratio) + MESSAGE_OVERHEAD)
            for rank, m in enumerate(found[:k], start=1)
        ]
        return MemorySearch(
            query=query,
            encoded_query=embed_input(query, "query", self.embed_config),
            keyword_query=keyword_query,
            embed_model=self.embedding_model,
            embed_provider=self.embed_config.label,
            dimensions=len(embedding),
            k=k,
            candidates=candidates,
            top_k=self.settings.memory_top_k,
            min_similarity=self.min_similarity,
            budget_tokens=self.settings.memory_budget_tokens,
            total_memories=total,
            embed_seconds=embedded - started,
            search_seconds=searched - embedded,
            hits=hits,
            memories_section=BuiltContext("", "", [], "", memories=sent).memories_section,
        )

    def _extract(self, conversation_id: int, up_to_id: int | None, context_window: int) -> ExtractionReport:
        with self.session_factory.begin() as session:
            conversation = repo.get_conversation(session, conversation_id)
            return extractor.extract_pending(
                session, self.llm, conversation, up_to_id, context_window, self.token_ratio,
                dedup=self.dedup, forgetting=self.forgetting, embedding_model=self.embedding_model,
                max_tokens=self.settings.extraction_max_tokens,
            )

    @property
    def forgetting(self) -> Forgetting:
        return Forgetting(
            self.settings.memory_episodic_ttl_days,
            self.settings.memory_forget_max_importance,
            self.settings.memory_forget_unused_days,
        )

    def expire_memories(self, user_id: int, now: datetime | None = None) -> list[str]:
        """Esquece (marca como expiradas) as vencidas e as de pouca importância sem uso.
        Só SQL, sem o modelo. Devolve os textos."""
        with self.session_factory.begin() as session:
            return forgetting.expire(session, user_id, self.forgetting, now or datetime.now(timezone.utc))

    @property
    def dedup(self) -> Dedup:
        return Dedup(self.dedup_min_similarity, self.settings.memory_dedup_neighbors)

    # ---- turno -----------------------------------------------------------
    @property
    def summarize_threshold(self) -> float:
        if self.summarize_threshold_override is not None:
            return self.summarize_threshold_override
        return self.settings.summarize_threshold

    def summarize_limit(self, context_window: int) -> int:
        return working.summarize_limit(
            context_window, self.settings.response_reserve_tokens, self.summarize_threshold
        )

    def context_window(self) -> int:
        return self.settings.context_window_override or self.llm.context_length()

    def load_context(self, conversation_id: int) -> LoadedContext:
        """Passo do turno: o resumo e as mensagens ainda não cobertas por ele."""
        with self.session_factory() as session:
            state = working.load_state(session, conversation_id)
            return LoadedContext(
                window_ids=[m.id for m in state.messages],
                history=[{"role": m.role, "content": m.content} for m in state.messages],
                summary=state.summary,
                system_prompt=state.conversation.system_prompt,
            )

    def retrieve_memories(self, user_id: int, user_text: str) -> tuple[list[RetrievedMemory], str | None]:
        """Passo do turno: as candidatas do usuário para a pergunta, na ordem final. Uma falha
        (modelo de embeddings não carregado, por exemplo) não derruba o turno: segue sem memórias."""
        try:
            with self.session_factory() as session:
                found = retriever.retrieve(
                    session, self.llm, user_id, user_text, self.settings.memory_candidates, self.scoring,
                    model=self.embedding_model,
                )
                return found, None
        except Exception as e:
            return [], f"{type(e).__name__}: {e}"

    def stream_reply(self, conversation_id: int, user_text: str) -> Iterator[str]:
        """Gera a resposta em trechos. As duas mensagens do turno só são gravadas se a
        geração terminar, para o histórico nunca ficar com uma pergunta sem resposta."""
        window = self.context_window()
        budget = window - self.settings.response_reserve_tokens
        # O dono da conversa decide de quem são as memórias, não quem está na interface.
        with self.session_factory() as session:
            user_id = repo.get_conversation(session, conversation_id).user_id
        # Os dois passos não dependem um do outro: o embedding da pergunta (uma chamada ao
        # provedor) roda enquanto o estado da conversa é lido do banco.
        with ThreadPoolExecutor(max_workers=2) as pool:
            loaded_future = pool.submit(self.load_context, conversation_id)
            memories_future = pool.submit(self.retrieve_memories, user_id, user_text)
            loaded = loaded_future.result()
            candidates, retrieval_error = memories_future.result()

        chosen = self._choose(candidates)
        built = build_context(
            loaded.summary,
            loaded.history,
            user_text,
            budget=budget,
            ratio=self.token_ratio,
            system_prompt=loaded.system_prompt,
            memories=[m.snapshot() for m in chosen],
            memory_budget=self.settings.memory_budget_tokens,
        )
        retriever.mark_sent(candidates, {m["id"] for m in built.memories})
        prompt = built.messages

        parts: list[str] = []
        for piece in self.llm.stream(prompt):
            parts.append(piece)
            yield piece
        reply = "".join(parts)

        usage = self.llm.last_usage
        raw_prompt_estimate = estimate_messages(prompt)
        if usage:
            self.token_ratio = calibrate(raw_prompt_estimate, usage.prompt_tokens)
            prompt_tokens = usage.prompt_tokens
        else:
            prompt_tokens = estimate_messages(prompt, self.token_ratio)
        # completion_tokens inclui o raciocínio do modelo, que não volta no próximo prompt;
        # por isso o tamanho da resposta é estimado a partir do texto visível.
        used = prompt_tokens + estimate_text(reply, self.token_ratio) + MESSAGE_OVERHEAD

        # Mensagens e retrato do turno na mesma transação: ou tudo, ou nada.
        with self.session_factory.begin() as session:
            conversation = repo.get_conversation(session, conversation_id)
            if conversation.title == NEW_CONVERSATION_TITLE:
                conversation.title = user_text.strip().replace("\n", " ")[:TITLE_MAX_CHARS] or NEW_CONVERSATION_TITLE
            user_message = repo.add_message(
                session, conversation_id, "user", user_text, estimate_text(user_text, self.token_ratio)
            )
            repo.add_message(
                session,
                conversation_id,
                "assistant",
                reply,
                estimate_text(reply, self.token_ratio),
            )
            repo.add_turn_context(
                session,
                TurnContext(
                    conversation_id=conversation_id,
                    user_message_id=user_message.id,
                    system_prompt=built.system_prompt,
                    summary=built.summary,
                    # o corte por orçamento remove as mais antigas: as enviadas são as últimas
                    history_message_ids=loaded.window_ids[built.dropped_count :],
                    dropped_count=built.dropped_count,
                    context_window=window,
                    budget=budget,
                    prompt_tokens=usage.prompt_tokens if usage else None,
                    completion_tokens=usage.completion_tokens if usage else None,
                    retrieved_memories=built.memories,
                ),
            )
            # Só as enviadas, e só num turno que terminou: é o acesso que a recência mede.
            repo.touch_memories(session, [m["id"] for m in built.memories], datetime.now(timezone.utc))
        self.last_turn = TurnInfo(
            conversation_id,
            prompt,
            reply,
            usage,
            used,
            window,
            memories=candidates,
            retrieval_error=retrieval_error,
        )

    def maintain(self, conversation_id: int) -> bool:
        """Pós-turno: resume as mensagens antigas se o contexto passou do limite e extrai
        memórias das que saíram da janela. Separado de stream_reply para rodar depois que
        o usuário já viu a resposta."""
        turn = self.last_turn
        if turn is None or turn.conversation_id != conversation_id or not working.needs_summarization(
            turn.used_tokens, self.summarize_limit(turn.context_window)
        ):
            return False
        with self.session_factory.begin() as session:
            state = working.load_state(session, conversation_id)
            summarized = working.summarize(
                session, self.llm, state, self.settings.keep_recent_messages, self.settings.summary_max_tokens
            )
            summarized_up_to = state.conversation.summarized_up_to_message_id
        turn.summarized = summarized
        if summarized:
            # Transação separada: uma extração que falha não desfaz o resumo.
            turn.extraction = self._extract(conversation_id, summarized_up_to, turn.context_window)
        return summarized

    def send(self, conversation_id: int, user_text: str) -> str:
        """Turno completo sem streaming."""
        reply = "".join(self.stream_reply(conversation_id, user_text))
        self.maintain(conversation_id)
        return reply
