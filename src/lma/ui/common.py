"""O que as páginas da interface compartilham: o serviço, o usuário atual, o seletor de
usuário, o rodapé da barra lateral e as configurações."""

import streamlit as st

from lma import providers
from lma.chat_service import ChatService
from lma.config import get_settings
from lma.db.models import User
from lma.db.session import make_session_factory
from lma.memory.extractor import ExtractionReport

KIND_LABELS = {"semantic": "semântica", "episodic": "episódica"}
TYPE_LABELS = {
    "preference": "preferência",
    "interest": "interesse",
    "constraint": "restrição",
    "fact": "fato",
    "goal": "objetivo",
    "event": "acontecimento",
}

# Situação de uma candidata num turno (retriever.select), da melhor para a pior.
STATUS_LABELS = {
    "sent": "enviada",
    "over_budget": "fora do orçamento",
    "outside_top_k": "fora do top-k",
    "below_threshold": "abaixo do limiar",
    "outside_candidates": "fora das candidatas",
}
STATUS_COLORS = {"sent": "green", "over_budget": "orange", "outside_top_k": "orange"}


def status_badge(status: str) -> str:
    return f":{STATUS_COLORS.get(status, 'gray')}[{STATUS_LABELS.get(status, status)}]"


def ranks_label(m) -> str:
    """Posição nas duas listas da busca híbrida (— = não está na lista) e como o score
    final foi composto. m é uma retriever.RetrievedMemory."""
    return (
        f"vetor #{m.vector_rank or '—'} · palavras #{m.keyword_rank or '—'} · ordem {m.final:.2f} = "
        f"fusão {m.fused:.2f} × importância {m.importance_factor:.2f} × recência {m.recency_factor:.2f}"
    )


# Parâmetro da URL com o id do usuário: a escolha sobrevive ao F5, que zera a sessão.
USER_QUERY_PARAM = "usuario"


@st.cache_resource
def _build_service() -> ChatService:
    settings = get_settings()
    return ChatService(make_session_factory(settings.database_url), providers.make_llm(settings), settings)


def get_service() -> ChatService:
    """O serviço, um só para todas as sessões. Com os provedores mal configurados (chave
    faltando, provedor que não existe), para a página com a explicação."""
    try:
        return _build_service()
    except providers.ProviderError as e:
        st.error(f"A configuração dos provedores no .env não dá para usar.\n\n{e}", icon=":material/error:")
        st.stop()


def connection_help(config) -> str:
    """O que conferir quando o provedor (ChatConfig ou EmbedConfig) não responde."""
    if config.provider == "lmstudio":
        return (
            "Inicie o servidor no LM Studio (porta 1234) com 'Serve on local network' ligado e o modelo "
            f"`{config.model}` baixado, ou defina a URL no .env (CHAT_BASE_URL / EMBED_BASE_URL)."
        )
    if config.provider == "ollama":
        return f"Confira se o Ollama está rodando e se o modelo foi baixado (`ollama pull {config.model}`)."
    return f"Confira no .env a chave, a URL e o nome do modelo (`{config.model}`)."



def require_database(service: ChatService) -> None:
    """Para a página com uma explicação se o banco não responde."""
    try:
        service.list_users()
    except Exception as e:
        st.error(f"Não foi possível acessar o banco em `{service.settings.database_url}`.\n\n{e}")
        st.info("Suba o Postgres com `docker compose up -d` e aplique as migrações com `alembic upgrade head`.")
        st.stop()


# ---- usuário atual ----------------------------------------------------------
# O usuário vive na sessão do Streamlit, nunca no ChatService: o serviço é um só para
# todas as abas e navegadores (st.cache_resource).
def select_user(user_id: int) -> None:
    if st.session_state.get("user_id") != user_id:
        st.session_state.pop("current", None)  # a conversa aberta era do outro usuário
    st.session_state.user_id = user_id
    if st.query_params.get(USER_QUERY_PARAM) != str(user_id):
        st.query_params[USER_QUERY_PARAM] = str(user_id)


def resolve_user(service: ChatService) -> tuple[User, list[User]]:
    """O usuário desta sessão: o já escolhido, senão o da URL, senão o primeiro por nome.
    Sem nenhum usuário cadastrado, pede o primeiro e para a página."""
    users = service.list_users()
    if not users:
        st.title("🧠 Local Memory Assistant")
        st.write("Conversas e memórias são separadas por usuário. Crie um usuário para começar.")
        new_user_form(service, "primeiro_usuario")
        st.stop()
    by_id = {u.id: u for u in users}
    user_id = st.session_state.get("user_id")
    if user_id not in by_id:
        try:
            user_id = int(st.query_params.get(USER_QUERY_PARAM, ""))
        except ValueError:
            user_id = None
        if user_id not in by_id:
            user_id = users[0].id
    # Também repõe o parâmetro, que a troca de página pelo menu tira da URL.
    select_user(user_id)
    return by_id[user_id], users


def current_user_id() -> int:
    return st.session_state.user_id


def new_user_form(service: ChatService, key: str) -> None:
    with st.form(key, clear_on_submit=True, border=False):
        name = st.text_input("Novo usuário", placeholder="Nome", max_chars=100)
        submitted = st.form_submit_button("Criar", icon=":material/person_add:")
    if submitted:
        try:
            user = service.create_user(name)
        except ValueError as e:
            st.error(str(e))
        else:
            select_user(user.id)
            st.session_state.toast = f"Usuário {user.name} criado."
            st.rerun()


def ask_delete_user(user_id: int) -> None:
    # O diálogo abre fora do popover, depois de desenhá-lo (user_menu).
    st.session_state.confirm_delete_user = user_id


def user_menu(service: ChatService, user: User, users: list[User]) -> None:
    """Seletor no canto superior esquerdo; o CSS em app.py o prende no cabeçalho."""
    with st.container(key="menu_usuario"), st.popover(user.name, icon=":material/account_circle:"):
        st.caption("Conversas e memórias são de cada usuário.")
        for u in users:
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                st.button(
                    u.name,
                    key=f"usuario-{u.id}",
                    on_click=select_user,
                    args=(u.id,),
                    type="primary" if u.id == user.id else "secondary",
                    width="stretch",
                )
                st.button(
                    "",
                    key=f"excluir-usuario-{u.id}",
                    icon=":material/delete:",
                    help=f"Excluir {u.name}",
                    on_click=ask_delete_user,
                    args=(u.id,),
                    type="tertiary",
                )
        st.divider()
        new_user_form(service, "novo_usuario")
    by_id = {u.id: u for u in users}
    if (target := by_id.get(st.session_state.pop("confirm_delete_user", None))) is not None:
        delete_user_dialog(service, target)


def name_confirmed(name: str, key: str) -> bool:
    """Campo em que se digita o nome para liberar uma ação que não dá para desfazer."""
    typed = st.text_input(f"Para confirmar, digite **{name}** e tecle Enter", key=key)
    return " ".join(typed.split()).lower() == name.lower()


def data_description(service: ChatService, user: User) -> str:
    conversations, memories = service.count_user_data(user.id)
    return (
        f"{conversations} {'conversa' if conversations == 1 else 'conversas'}, com as mensagens e o "
        f"registro do que foi enviado em cada turno, e {memories} {'memória' if memories == 1 else 'memórias'}"
    )


@st.dialog("Excluir usuário")
def delete_user_dialog(service: ChatService, user: User) -> None:
    st.markdown(f"#### Excluir {user.name}")
    st.write(
        f"Exclui o usuário e apaga {data_description(service, user)}. Não dá para desfazer."
    )
    confirmed = name_confirmed(user.name, f"confirma_excluir_{user.id}")
    if st.button("Excluir usuário", type="primary", icon=":material/person_remove:", disabled=not confirmed):
        service.delete_user(user.id)
        if st.session_state.get("user_id") == user.id:
            # resolve_user escolhe outro, ou pede o primeiro se não sobrou ninguém.
            st.session_state.pop("user_id", None)
            st.session_state.pop("current", None)
            st.query_params.pop(USER_QUERY_PARAM, None)
        st.session_state.toast = f"Usuário {user.name} excluído."
        st.rerun()


# ---- barra lateral ----------------------------------------------------------
@st.dialog("Configurações")
def settings_dialog(service: ChatService, user: User) -> None:
    st.markdown(f"#### Apagar tudo de {user.name}")
    st.write(
        f"Apaga {data_description(service, user)}. O usuário continua na lista. Não dá para desfazer. "
        "Para excluir também o usuário, use a lixeira ao lado do nome, no seletor de usuário."
    )
    confirmed = name_confirmed(user.name, f"confirma_apagar_{user.id}")
    if st.button("Apagar tudo", type="primary", icon=":material/delete_forever:", disabled=not confirmed):
        service.delete_user_data(user.id)
        st.session_state.pop("current", None)
        st.session_state.toast = f"Tudo de {user.name} foi apagado."
        st.rerun()


def sidebar_footer(service: ChatService, user: User) -> None:
    """Modelos ativos e Configurações, presos embaixo da barra lateral pelo CSS de app.py."""
    with st.container(key="rodape"):
        st.caption(
            f"Conversa: {service.chat_config.describe()}  \nEmbeddings: {service.embed_config.describe()}"
        )
        if st.button("Configurações", icon=":material/settings:", use_container_width=True):
            settings_dialog(service, user)


def show_consolidation(report: ExtractionReport) -> None:
    """O que o consolidador fez: juntadas, substituídas, já sabidas e decisões inválidas."""
    for old, merged in report.updated:
        st.caption(f"⇄ juntou: {old} → {merged}")
    for old, new in report.superseded:
        st.caption(f"↻ substituiu: ~~{old}~~ → {new}")
    for content in report.skipped:
        st.caption(f"= já sabida: {content}")
    for note in report.fallbacks:
        st.caption(f"! gravada como nova: {note}")


def show_extraction(report: ExtractionReport, origin: str) -> None:
    """Algumas linhas sobre a última extração; o erro, se houve, logo abaixo."""
    if report.changes or report.skipped:
        parts = [f"{len(report.created)} nova(s)"]
        if report.updated:
            parts.append(f"{len(report.updated)} juntada(s)")
        if report.superseded:
            parts.append(f"{len(report.superseded)} substituída(s)")
        if report.skipped:
            parts.append(f"{len(report.skipped)} já sabida(s)")
        st.caption(f"{origin}: {', '.join(parts)}.")
        for content in report.created:
            st.caption(f"+ {content}")
        show_consolidation(report)
    else:
        st.caption(f"{origin}: nenhuma memória nova.")
    if report.expired:
        st.caption(f"Esquecidas (expiradas): {len(report.expired)}.")
        for content in report.expired:
            st.caption(f"− {content}")
    if report.error:
        st.warning(
            f"A extração parou com erro e será tentada de novo no próximo gatilho: {report.error}",
            icon=":material/error:",
        )
