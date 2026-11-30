"""Página de conversação, com o painel do que a memória está fazendo."""

import streamlit as st

from lma import prompts
from lma.chat_service import RENAMED_TITLE_MAX_CHARS
from lma.db.models import TurnContext
from lma.memory.extractor import ExtractionReport
from lma.ui.common import (
    connection_help,
    current_user_id,
    get_service,
    ranks_label,
    show_extraction,
    sidebar_footer,
    status_badge,
)

# Página sem rolagem: as mensagens rolam dentro da coluna do chat, a caixa de mensagem
# fica no rodapé e o painel da direita rola por conta própria.
st.html(
    """
    <style>
    .block-container { padding-top: 3.5rem; padding-bottom: 0; }
    /* a altura vale no invólucro: o contêiner com chave é um item flex dentro dele */
    div:has(> .st-key-chat_scroll) { height: calc(100vh - 9rem) !important; flex: 0 0 calc(100vh - 9rem) !important; }
    div:has(> .st-key-painel) { height: calc(100vh - 4.5rem); flex: 0 0 calc(100vh - 4.5rem); }
    .st-key-painel { overflow-y: auto; padding-right: 0.5rem; }
    .st-key-painel h3 { padding-top: 0; }
    </style>
    """
)

service = get_service()
settings = service.settings
user = service.get_user(current_user_id())


def open_conversation(conversation_id: int) -> None:
    st.session_state.current = conversation_id


def request_new_conversation() -> None:
    # A extração roda no corpo da página, para o spinner aparecer no lugar do conteúdo.
    st.session_state.start_new_conversation = True


@st.dialog("Renomear conversa")
def rename_dialog(conversation_id: int, title: str) -> None:
    with st.form("renomear_conversa", border=False):
        new_title = st.text_input("Nome da conversa", value=title, max_chars=RENAMED_TITLE_MAX_CHARS)
        submitted = st.form_submit_button("Salvar", type="primary", icon=":material/check:")
    if submitted:
        try:
            service.rename_conversation(conversation_id, new_title)
        except ValueError as e:
            st.error(str(e))
        else:
            st.rerun()


@st.dialog("O que foi enviado ao modelo", width="large")
def show_sent_context(turn_context: TurnContext) -> None:
    sent = service.get_sent_context(turn_context)
    built = sent.built
    step_by_step, raw = st.tabs(["Passo a passo", "Como foi enviado (JSON)"])

    with step_by_step:
        st.info(
            "O modelo não lembra de nada entre um turno e outro: a cada mensagem ele recebe "
            "só o que está abaixo, nesta ordem.",
            icon=":material/lightbulb:",
        )
        if sent.prompt_tokens:
            used, origin = sent.prompt_tokens, "contagem real do servidor"
        else:
            used, origin = sum(sent.tokens.values()), "estimativa"
        st.progress(
            min(used / sent.context_window, 1.0),
            text=f"Prompt: {used:,} tokens ({origin}) de {sent.context_window:,} da janela "
            f"· orçamento para o prompt: {sent.budget:,}",
        )

        # Tudo recolhido: o rótulo traz o tamanho, e só se abre o que se quer ver.
        with st.expander(
            f"**① System prompt** · ~{sent.tokens['system']:,} tokens", icon=":material/tune:"
        ):
            st.caption("As instruções da conversa.")
            st.markdown(built.system_prompt)

        st.markdown("#### ② Contexto (memória)")
        st.caption("O que o sistema acrescenta por conta própria, para o modelo saber do que se trata a conversa.")

        memories_label = (
            f"{len(built.memories)} · ~{sent.tokens['memories']:,} tokens" if built.memories else "nenhuma"
        )
        with st.expander(f"**Memórias de longo prazo** · {memories_label}", icon=":material/psychology:"):
            if built.memories:
                st.caption(
                    "Fatos sobre o usuário recuperados de todas as conversas dele, na ordem da busca "
                    "híbrida (embedding e palavras em comum). O número é a similaridade de cosseno com a "
                    "pergunta, que decide se a memória pode entrar; a ordem, quando gravada, vem depois."
                )
                for m in built.memories:
                    order = f" · ordem {m['final']:.2f}" if "final" in m else ""  # turnos anteriores à Etapa 3
                    st.markdown(f"`{m['score']:.3f}`{order} · {m['content']}")
            else:
                st.caption(
                    "Nenhuma neste turno: não havia memórias guardadas, nenhuma passou do limiar de "
                    "similaridade, a busca falhou, ou o turno é anterior à Etapa 2."
                )

        summary_label = f"~{sent.tokens['summary']:,} tokens" if built.summary else "vazio"
        with st.expander(f"**Resumo acumulado** · {summary_label}", icon=":material/summarize:"):
            if built.summary:
                st.caption("Resume as mensagens que saíram da janela.")
                st.markdown(built.summary)
            else:
                st.caption("Sem resumo neste turno: a conversa ainda cabia inteira na janela.")

        history_label = (
            f"{len(built.history)} mensagens · ~{sent.tokens['history']:,} tokens" if built.history else "nenhuma"
        )
        with st.expander(f"**Últimos turnos** · {history_label}", icon=":material/forum:"):
            if built.history:
                st.caption("Enviadas na íntegra, da mais antiga para a mais recente.")
                for m in built.history:
                    st.chat_message(m["role"]).markdown(m["content"])
            else:
                st.caption("Nenhuma: este foi o primeiro turno depois do resumo, ou da conversa.")
        if built.dropped_count:
            st.warning(
                f"{built.dropped_count} mensagens da janela ficaram de fora por falta de orçamento.",
                icon=":material/content_cut:",
            )

        with st.expander(
            f"**③ User prompt** · ~{sent.tokens['user']:,} tokens", icon=":material/person:"
        ):
            st.caption("A mensagem digitada neste turno.")
            st.markdown(built.user_text)

    with raw:
        st.caption(
            "A lista exata de mensagens da chamada. Memórias e resumo viajam dentro da mensagem "
            "`system`, porque o template do Gemma aceita um só system e exige alternância estrita "
            "user/assistant."
        )
        st.json(built.messages)


if st.session_state.pop("start_new_conversation", False):
    with st.spinner("Extraindo memórias das conversas anteriores…"):
        try:
            service.extract_pending_memories(user.id)
        except Exception as e:  # banco ou provedor fora: a conversa nova abre mesmo assim
            service.last_extractions[user.id] = ExtractionReport(error=f"{type(e).__name__}: {e}")
    open_conversation(service.create_conversation(user.id).id)

conversations = service.list_conversations(user.id)
# Sem conversa aberta, ou a aberta não é deste usuário (troca de usuário, tudo apagado).
if st.session_state.get("current") not in {c.id for c in conversations}:
    if conversations:
        open_conversation(conversations[0].id)
    else:
        open_conversation(service.create_conversation(user.id).id)
        conversations = service.list_conversations(user.id)

with st.sidebar:
    st.header("🧠 Local Memory Assistant")
    st.button("Nova conversa", icon=":material/add:", on_click=request_new_conversation, use_container_width=True)
    # Só esta faixa rola; o rodapé fica preso embaixo (CSS em app.py).
    with st.container(key="lista_conversas"):
        for c in conversations:
            is_open = c.id == st.session_state.current
            # A conversa aberta ganha o lápis para renomear, ao lado do nome.
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                st.button(
                    c.title,
                    key=f"conv-{c.id}",
                    on_click=open_conversation,
                    args=(c.id,),
                    width="stretch",
                    type="primary" if is_open else "secondary",
                )
                if is_open and st.button(
                    "", key=f"renomear-{c.id}", icon=":material/edit:", help="Renomear conversa", type="tertiary"
                ):
                    rename_dialog(c.id, c.title)
    sidebar_footer(service, user)

conversation_id = st.session_state.current
conversation = service.get_conversation(conversation_id)
all_messages = service.get_messages(conversation_id)
turn_contexts = service.get_turn_contexts(conversation_id)
chat_col, panel_col = st.columns([3, 2], gap="large")

with chat_col:
    chat_box = st.container(height=600, border=False, key="chat_scroll", autoscroll=True)
    with chat_box:
        for m in all_messages:
            with st.chat_message(m.role):
                st.markdown(m.content)
                if m.role == "user":
                    turn_context = turn_contexts.get(m.id)
                    if turn_context is None:
                        st.caption("Sem registro do que foi enviado neste turno.")
                    elif st.button(
                        "Ver o que foi enviado",
                        key=f"ctx-{m.id}",
                        icon=":material/search:",
                        type="tertiary",
                    ):
                        show_sent_context(turn_context)

    if user_text := st.chat_input("Mensagem"):
        with chat_box:
            st.chat_message("user").markdown(user_text)
            try:
                with st.chat_message("assistant"):
                    st.write_stream(service.stream_reply(conversation_id, user_text))
                with st.spinner("Atualizando o resumo e as memórias…"):
                    service.maintain(conversation_id)
            except Exception as e:
                chat = service.chat_config
                st.error(
                    f"Falha ao falar com {chat.label} em {chat.base_url} (modelo `{chat.model}`).\n\n{e}\n\n"
                    + connection_help(chat)
                )
                st.stop()
        st.rerun()


def set_summarize_threshold() -> None:
    value = st.session_state.summarize_percent / 100
    # Igual ao .env grava None, e o app volta a seguir a configuração.
    service.summarize_threshold_override = None if value == settings.summarize_threshold else value


def save_system_prompt(key: str) -> None:
    service.set_system_prompt(conversation_id, st.session_state[key])


def reset_system_prompt(key: str) -> None:
    service.set_system_prompt(conversation_id, None)
    st.session_state[key] = prompts.SYSTEM_PROMPT


with panel_col, st.container(key="painel"):
    st.subheader("Memória de curto prazo")
    marker = conversation.summarized_up_to_message_id
    in_summary = sum(1 for m in all_messages if marker is not None and m.id <= marker)

    turn = service.last_turn if service.last_turn and service.last_turn.conversation_id == conversation_id else None
    if turn:
        available = turn.context_window - settings.response_reserve_tokens
        limit = service.summarize_limit(turn.context_window)
        st.progress(
            min(turn.used_tokens / turn.context_window, 1.0),
            text=f"Contexto no último turno: {turn.used_tokens:,} / {turn.context_window:,} tokens "
            f"(resume acima de {limit:,})",
        )
        if turn.usage:
            st.caption(
                f"Prompt: {turn.usage.prompt_tokens:,} tokens · resposta: {turn.usage.completion_tokens:,} "
                f"· fator de calibração da estimativa: {service.token_ratio:.2f}"
            )
        if turn.summarized:
            st.success("O resumo foi atualizado neste turno.")
        # O Ollama corta em silêncio o começo de um prompt maior que a janela com que carregou
        # o modelo; a API compatível com OpenAI não deixa o app escolher essa janela.
        if service.chat_config.context_source == "ollama":
            server_window = getattr(service.llm, "server_context_length", lambda: None)()
            if server_window and server_window < turn.context_window:
                st.warning(
                    f"O Ollama carregou o modelo com {server_window:,} tokens de contexto, menos que os "
                    f"{turn.context_window:,} usados aqui: o começo do prompt é cortado. Aumente "
                    "OLLAMA_CONTEXT_LENGTH no servidor (ou num_ctx num Modelfile).",
                    icon=":material/warning:",
                )
        if limit >= available:
            st.warning(
                f"O limite passa do espaço disponível para o prompt ({available:,} tokens): o orçamento "
                "vai cortar mensagens antes de o resumo disparar.",
                icon=":material/warning:",
            )
    else:
        st.caption("Envie uma mensagem para medir o uso do contexto.")

    # O valor vive no ChatService (compartilhado por todas as sessões até reiniciar o app).
    # Sempre preenchido: com o campo vazio o Streamlit desabilita os botões − / +.
    st.session_state.summarize_percent = round(service.summarize_threshold * 100)
    st.number_input(
        "Resumir acima de (% do contexto disponível)",
        key="summarize_percent",
        min_value=5,
        max_value=100,
        step=5,
        on_change=set_summarize_threshold,
    )
    env_percent = f"{settings.summarize_threshold:.0%}"
    st.caption(
        "Contexto disponível = janela do modelo − reserva para a resposta "
        f"({settings.response_reserve_tokens:,} tokens). Vale para todas as conversas até reiniciar "
        f"o app; o padrão vem do .env ({env_percent}). O resumo roda depois da resposta que passar do limite."
    )

    st.caption(f"{len(all_messages)} mensagens no banco · {in_summary} no resumo · {len(all_messages) - in_summary} na janela")

    custom = conversation.system_prompt is not None
    with st.expander(
        f"System prompt · {'personalizado' if custom else 'padrão'}",
        icon=":material/tune:",
        expanded=False,
    ):
        key = f"system_prompt_{conversation_id}"
        if key not in st.session_state:
            st.session_state[key] = conversation.system_prompt or prompts.SYSTEM_PROMPT
        with st.form(f"form_{key}", border=False):
            st.text_area("Instruções enviadas ao modelo", key=key, height=150, label_visibility="collapsed")
            save_col, reset_col = st.columns(2)
            save_col.form_submit_button(
                "Salvar", type="primary", on_click=save_system_prompt, args=(key,), use_container_width=True
            )
            reset_col.form_submit_button(
                "Restaurar padrão", on_click=reset_system_prompt, args=(key,), use_container_width=True
            )
        st.caption(
            "Vale a partir da próxima mensagem desta conversa. "
            "Os turnos anteriores mantêm o prompt com que foram enviados."
        )

    with st.expander(
        "Resumo acumulado" if conversation.summary else "Resumo acumulado · vazio",
        icon=":material/summarize:",
        expanded=False,
    ):
        st.write(conversation.summary or "_Ainda não há resumo._")

    st.subheader("Memória de longo prazo")
    # Falha na busca fica fora do expander: tem de aparecer mesmo com ele fechado.
    if turn and turn.retrieval_error:
        st.warning(
            f"A busca de memórias falhou e o turno seguiu sem elas: {turn.retrieval_error}\n\n"
            f"Confira se o `{service.embed_config.model}` está disponível em {service.embed_config.label} "
            f"({service.embed_config.base_url}). " + connection_help(service.embed_config),
            icon=":material/error:",
        )
    if turn and turn.memories:
        sent_count = sum(m.sent for m in turn.memories)
        long_term_label = f"Memórias da última pergunta · {len(turn.memories)} candidatas · {sent_count} enviadas"
    else:
        long_term_label = "Memórias da última pergunta · nenhuma"
    # A chave mantém aberto ou fechado quando o rótulo muda de um turno para outro.
    with st.expander(long_term_label, icon=":material/psychology:", expanded=False, key="painel_longo_prazo"):
        with st.container(height=320, border=False):
            if turn and turn.memories:
                st.caption(
                    f"Candidatas para a última pergunta: as {settings.memory_candidates} mais parecidas pelo "
                    f"embedding e as {settings.memory_candidates} com mais palavras em comum, na ordem da "
                    f"fusão das duas listas, ponderada por importância e recência. Entram no prompt, nessa "
                    f"ordem, até {settings.memory_top_k} com "
                    f"similaridade ≥ {service.min_similarity:.2f} que couberem em "
                    f"{settings.memory_budget_tokens:,} tokens."
                )
                for m in turn.memories:
                    st.markdown(
                        f"`{m.score:.3f}` {status_badge(m.status)} · {m.content}  \n"
                        f":gray[{ranks_label(m)}]"
                    )
            elif turn and not turn.retrieval_error:
                st.caption("Nenhuma memória guardada ainda.")
            elif not turn:
                st.caption("Envie uma mensagem para ver as memórias recuperadas.")

            if turn and turn.extraction:
                show_extraction(turn.extraction, "Extração depois do resumo deste turno")
            if last_extraction := service.last_extractions.get(user.id):
                show_extraction(last_extraction, "Extração ao abrir a última conversa nova")
    st.page_link("memories.py", label="Ver, pesquisar e editar as memórias", icon=":material/psychology:")
