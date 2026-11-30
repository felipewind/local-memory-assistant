"""Interface do assistente.  Rodar com:  streamlit run src/lma/ui/app.py

Roda a cada interação, antes da página: confere o banco, resolve o usuário da sessão e
desenha o seletor de usuário, que aparece em todas as páginas."""

import streamlit as st

from lma.ui.common import get_service, require_database, resolve_user, user_menu

st.set_page_config(page_title="Local Memory Assistant", page_icon="🧠", layout="wide")

page = st.navigation(
    [
        st.Page("chat.py", title="Conversa", icon=":material/chat:", default=True),
        st.Page("memories.py", title="Memórias", icon=":material/psychology:"),
    ]
)

# Seletor de usuário preso no canto superior esquerdo: no topo da barra lateral, ou ao lado
# do botão que a reabre quando ela está recolhida. E a barra lateral em três faixas:
# navegação e topo da página, lista de conversas (só ela rola), rodapé.
st.html(
    """
    <style>
    div:has(> .st-key-menu_usuario) { display: contents; }
    .st-key-menu_usuario {
        position: fixed; top: 0.6rem; left: 1rem; z-index: 999991; width: auto;
    }
    body:has([data-testid="stExpandSidebarButton"]) .st-key-menu_usuario { left: 3.5rem; }
    [data-testid="stSidebarContent"] { display: flex; flex-direction: column; overflow: hidden; }
    [data-testid="stSidebarUserContent"] {
        flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; padding-bottom: 1rem;
    }
    [data-testid="stSidebarUserContent"] > div,
    [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
        flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column;
    }
    div:has(> .st-key-lista_conversas) { flex: 1 1 0; min-height: 0; }
    .st-key-lista_conversas { height: 100%; overflow-y: auto; flex-wrap: nowrap; }
    div:has(> .st-key-rodape) { margin-top: auto; }
    </style>
    """
)

service = get_service()
require_database(service)
user, users = resolve_user(service)
user_menu(service, user, users)
if toast := st.session_state.pop("toast", None):
    st.toast(toast, icon=":material/check:")

page.run()
