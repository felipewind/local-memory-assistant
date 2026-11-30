"""Página das memórias de longo prazo: listar, pesquisar, consolidar, editar e apagar."""

from datetime import datetime, time

import streamlit as st

from lma.chat_service import SEARCH_MAX_K
from lma.memory.extractor import KINDS, TYPES
from lma.ui.common import (
    KIND_LABELS,
    STATUS_LABELS,
    TYPE_LABELS,
    connection_help,
    current_user_id,
    get_service,
    show_consolidation,
    sidebar_footer,
)

service = get_service()
settings = service.settings
user = service.get_user(current_user_id())

# Cabeçalho preso no topo enquanto a lista rola por baixo dele.
st.html(
    """
    <style>
    /* fundo opaco na cor do tema: herdado do .stApp por toda a cadeia até o cabeçalho */
    .stApp :has(.st-key-cabecalho_memorias) { background-color: inherit; }
    div:has(> .st-key-cabecalho_memorias) { position: sticky; top: 3.75rem; z-index: 99; }
    .st-key-cabecalho_memorias { padding-bottom: 0.5rem; }
    .st-key-cabecalho_memorias h1 { padding-top: 0; }
    </style>
    """
)

with st.sidebar:
    sidebar_footer(service, user)

titles = {c.id: c.title for c in service.list_conversations(user.id)}


def origin_of(conversation_id: int | None) -> str:
    return titles.get(conversation_id, "conversa apagada") if conversation_id else "—"


@st.dialog("Pesquisar memórias", width="large")
def search_dialog() -> None:
    st.caption(
        "Faz a mesma busca de um turno, sem enviar nada ao modelo de conversa e sem gravar nada. É uma busca "
        "híbrida: a pergunta vira um vetor (embedding) e o pgvector ordena as suas memórias pela "
        "distância de cosseno até ele; ao mesmo tempo, a busca de texto do Postgres acha as que têm "
        "palavras da pergunta. As duas listas são fundidas pelas posições (Reciprocal Rank Fusion), "
        "e o resultado mostra o que um turno faria com cada memória."
    )
    with st.form("pesquisa_memorias", border=False):
        query_col, k_col = st.columns([4, 1])
        query = query_col.text_input("Pergunta", placeholder="Ex.: onde eu trabalho?")
        k = k_col.number_input(
            "Resultados (k)", min_value=1, max_value=SEARCH_MAX_K, value=settings.memory_candidates, step=1
        )
        kind_col, type_col = st.columns(2)
        kinds = kind_col.multiselect(
            "Natureza", KINDS, format_func=lambda k: KIND_LABELS[k], placeholder="Todas"
        )
        types = type_col.multiselect("Tipo", TYPES, format_func=lambda t: TYPE_LABELS[t], placeholder="Todos")
        st.caption("Os filtros valem só para esta pesquisa: um turno olha todas as memórias.")
        submitted = st.form_submit_button("Pesquisar", type="primary", icon=":material/search:")
    if not submitted:
        return
    if not query.strip():
        st.warning("Escreva uma pergunta.")
        return
    try:
        result = service.search_memories(user.id, query, int(k), kinds or None, types or None)
    except Exception as e:
        embedding = service.embed_config
        st.error(
            f"A busca falhou (o embedding vem de {embedding.label}, em {embedding.base_url}): "
            f"{type(e).__name__}: {e}\n\n" + connection_help(embedding)
        )
        return

    st.markdown("##### Consulta")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Memórias pesquisadas", result.total_memories)
    c2.metric("Encontradas", len(result.hits))
    c3.metric("Iriam ao prompt", sum(h.status == "sent" for h in result.hits))
    c4.metric("Tempo", f"{(result.embed_seconds + result.search_seconds) * 1000:.0f} ms")
    st.markdown(
        f"- **Modelo de embeddings:** `{result.embed_model}` ({result.embed_provider}) · vetor de "
        f"{result.dimensions} dimensões\n"
        f"- **Métrica:** similaridade de cosseno = 1 − distância de cosseno (operador `<=>` do pgvector, "
        f"índice HNSW), só entre as memórias de {user.name}\n"
        f"- **Palavras:** `{result.keyword_query or '(nenhuma: só palavras vazias)'}` — radicais em português "
        "(`to_tsvector('portuguese', …)`, índice GIN), com OU entre eles, ordenadas por `ts_rank_cd`\n"
        f"- **Recuperação de um turno:** as {result.candidates} primeiras de cada lista → fusão pelas posições "
        f"(RRF) × importância × recência → só as com similaridade ≥ {result.min_similarity:.2f} (limiar) → até {result.top_k} (top-k), "
        f"na ordem, enquanto couberem em {result.budget_tokens:,} tokens (orçamento da seção de memórias)\n"
        f"- **Tempos:** embedding da pergunta {result.embed_seconds * 1000:.0f} ms · buscas no banco "
        f"{result.search_seconds * 1000:.0f} ms"
    )
    with st.expander("Texto enviado ao modelo de embeddings", icon=":material/code:"):
        embedding = service.embed_config
        st.caption(
            "A pergunta e as memórias levam o prefixo que o modelo de embeddings aprendeu no treino "
            f"(perfil {embedding.label}): pergunta `{embedding.query_prefix or '(nenhum)'}` · memória "
            f"`{embedding.passage_prefix or '(nenhum)'}`."
        )
        st.code(result.encoded_query, language=None, wrap_lines=True)

    st.markdown("##### Resultados")
    if not result.hits:
        st.info("Nenhuma memória para comparar.", icon=":material/psychology:")
        return
    table = [
        {
            "#": h.rank,
            "Ordem": h.memory.final,
            "Similaridade": h.memory.score,
            "Distância": h.distance,
            "Vetor #": h.memory.vector_rank,
            "Palavras #": h.memory.keyword_rank,
            "Fusão": h.memory.fused,
            "× Importância": h.memory.importance_factor,
            "× Recência": h.memory.recency_factor,
            "Situação": STATUS_LABELS[h.status],
            "Memória": h.memory.content,
            "Natureza": KIND_LABELS.get(h.memory.kind, h.memory.kind),
            "Tipo": TYPE_LABELS.get(h.memory.type, h.memory.type),
            "Importância": "★" * h.memory.importance,
            "Tokens": h.tokens,
            "Origem": origin_of(h.memory.source_conversation_id),
            "Criada em": h.memory.created_at.astimezone() if h.memory.created_at else None,
        }
        for h in result.hits
    ]
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Ordem": st.column_config.NumberColumn(
                format="%.3f", help="Score final: fusão × importância × recência. Ordena; não decide quem entra"
            ),
            "Fusão": st.column_config.NumberColumn(
                format="%.3f", help="Fusão das posições nas duas listas (RRF): 1 = primeira nas duas"
            ),
            "× Importância": st.column_config.NumberColumn(format="%.2f", help="1 na importância 3"),
            "× Recência": st.column_config.NumberColumn(
                format="%.2f", help="Meia-vida desde o último envio num turno (ou a criação)"
            ),
            "Similaridade": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0),
            "Vetor #": st.column_config.NumberColumn(help="Posição pelo embedding; vazio = além da lista"),
            "Palavras #": st.column_config.NumberColumn(help="Posição por palavras; vazio = nenhuma em comum"),
            "Distância": st.column_config.NumberColumn(format="%.3f"),
            "Memória": st.column_config.TextColumn(width="large"),
            "Tokens": st.column_config.NumberColumn(help="Estimativa do espaço na seção de memórias"),
            "Criada em": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
        },
    )
    st.caption(
        "**Situação**, como num turno com esta pergunta: *enviada* — entraria no prompt; "
        "*fora do orçamento* — passou do limiar, mas não coube nos tokens da seção; "
        f"*fora do top-k* — passou do limiar, mas já havia {result.top_k} à frente; "
        "*abaixo do limiar* — a similaridade não chega ao limiar, mesmo com palavras em comum; "
        f"*fora das candidatas* — além das {result.candidates} primeiras nas duas listas, só aparece "
        "porque esta pesquisa pediu mais."
    )
    with st.expander("Como a seção entraria no prompt", icon=":material/description:"):
        if result.memories_section:
            st.code(result.memories_section, language=None, wrap_lines=True)
        else:
            st.caption("Vazia: nenhuma memória passaria do limiar.")


@st.dialog("Consolidar memórias", width="large")
def consolidate_dialog() -> None:
    active = len(service.list_memories(user.id, status="active"))
    st.markdown(
        "Passa o consolidador pelas suas memórias ativas, da mais antiga para a mais nova, como se "
        "cada uma tivesse acabado de ser extraída: as já guardadas com similaridade ≥ "
        f"{service.dedup_min_similarity:.2f} vão ao modelo junto com ela, e ele decide se é "
        "repetida, se completa uma anterior, se a substitui ou se é um fato novo."
    )
    st.caption(
        "Nada é apagado: repetidas e substituídas ficam no filtro *Substituídas*, de onde podem ser "
        f"reativadas. Pode levar alguns segundos por memória ({active} ativas). As codificadas por "
        "outro modelo de embedding ficam de fora até serem reindexadas."
    )
    if not st.button("Consolidar", type="primary", icon=":material/merge:", disabled=active < 2):
        return
    bar = st.progress(0.0, text="Comparando…")
    report = service.consolidate_memories(
        user.id, progress=lambda done, total: bar.progress(done / max(total, 1), text=f"{done} de {total}")
    )
    if report.error:
        st.error(f"Parou com erro (o que já foi decidido ficou gravado): {report.error}")
    if report.updated or report.superseded or report.skipped or report.fallbacks:
        show_consolidation(report)
    else:
        st.info("Nenhuma mudança: não há repetições nem substituições entre as memórias ativas.")
    st.caption(f"{report.consolidation_calls} chamadas ao modelo.")
    if st.button("Fechar"):
        st.rerun()


@st.dialog("Reindexar memórias", width="large")
def reindex_dialog(status) -> None:
    st.markdown(
        f"Recalcula com `{status.current}` ({service.embed_config.label}) o embedding "
        + ("da memória codificada" if status.count == 1 else f"das {status.count} memórias codificadas")
        + " por outro modelo, inclusive as substituídas e as expiradas, que podem ser reativadas. "
        "O texto e as datas não mudam."
    )
    if not st.button("Reindexar", type="primary", icon=":material/refresh:"):
        return
    bar = st.progress(0.0, text="Codificando…")
    report = service.reindex_memories(
        user.id, progress=lambda done, total: bar.progress(done / max(total, 1), text=f"{done} de {total}")
    )
    if report.error:
        embedding = service.embed_config
        st.error(
            f"Parou com erro depois de {report.done} de {report.total} (as já reindexadas ficaram "
            f"gravadas): {report.error}\n\n" + connection_help(embedding)
        )
    else:
        st.success(f"Reindexadas: {report.done} de {report.total}. Voltaram à busca.")
    if st.button("Fechar"):
        st.rerun()


FILTERS = {"Todas": None, "Semânticas": "semantic", "Episódicas": "episodic"}
STATUS_FILTERS = {"Ativas": "active", "Substituídas": "superseded", "Expiradas": "expired", "Todas": None}
SITUATION_LABELS = {"active": "ativa", "superseded": "substituída", "expired": "expirada"}
with st.container(key="cabecalho_memorias"):
    st.title(f"Memórias de longo prazo · {user.name}")
    st.caption(
        "Fatos sobre você que o próprio modelo de conversa extrai das suas conversas: quando o resumo tira "
        "mensagens da janela e quando você inicia uma nova conversa. Antes de gravar, cada uma é "
        "comparada com as já guardadas: repetidas não entram, e uma que contradiz outra a substitui. "
        "Valem para todas as suas conversas, e só para elas; a cada pergunta, as ativas que mais "
        "interessam vão para o prompt. Editar o texto recalcula o embedding."
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        status_choice = st.segmented_control(
            "Situação", list(STATUS_FILTERS), default="Ativas", label_visibility="collapsed"
        )
        choice = st.segmented_control("Filtrar", list(FILTERS), default="Todas", label_visibility="collapsed")
        if st.button("Pesquisar", icon=":material/search:"):
            search_dialog()
        if st.button("Consolidar", icon=":material/merge:"):
            consolidate_dialog()
    memories = service.list_memories(
        user.id, FILTERS.get(choice or "Todas"), STATUS_FILTERS.get(status_choice or "Ativas")
    )
    st.caption(f"{len(memories)} {'memória' if len(memories) == 1 else 'memórias'}")

# Memórias de outro modelo de embedding (trocou o EMBED_PROVIDER ou o EMBED_MODEL) não
# entram na busca: o vetor delas não se compara com o da pergunta.
embedding_status = service.embedding_status(user.id)
if embedding_status.count:
    others = ", ".join(f"`{model}` ({n})" for model, n in embedding_status.outdated.items())
    one = embedding_status.count == 1
    coded = "memória foi codificada" if one else "memórias foram codificadas"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.warning(
            f"{embedding_status.count} {coded} com {others}; o modelo atual é "
            f"`{embedding_status.current}`. {'Ela fica' if one else 'Elas ficam'} fora da busca até "
            f"{'ser reindexada' if one else 'serem reindexadas'}.",
            icon=":material/warning:",
        )
        if st.button("Reindexar", icon=":material/refresh:"):
            reindex_dialog(embedding_status)

if not memories:
    st.info(
        "Nenhuma memória ainda. Converse, e depois clique em **Nova conversa**: as mensagens da "
        "conversa anterior são lidas e o que houver de duradouro sobre você vira memória.",
        icon=":material/psychology:",
    )

contents = {m.id: m.content for m in service.list_memories(user.id)}

for m in memories:
    situation = "" if m.status == "active" else f" · {SITUATION_LABELS.get(m.status, m.status)}"
    label = (
        f"{'★' * m.importance} {m.content} · {KIND_LABELS.get(m.kind, m.kind)} / "
        f"{TYPE_LABELS.get(m.type, m.type)}{situation} · #{m.id}"
    )
    with st.expander(label):
        if m.status == "superseded":
            by = (
                f"#{m.superseded_by} ({contents.get(m.superseded_by, '').rstrip('.')})"
                if m.superseded_by
                else "uma memória que foi apagada"
            )
            st.info(f"Substituída por {by}. Fora da busca; reative se a troca foi um engano.", icon=":material/history:")
        elif m.status == "expired":
            st.info(
                "Expirada (venceu ou ficou muito tempo sem ser usada, com importância baixa): fora da "
                "busca. Reative se ainda vale; a validade é removida.",
                icon=":material/history:",
            )
        with st.form(f"memory_{m.id}", border=False):
            content = st.text_area("Texto", value=m.content, key=f"memory_content_{m.id}", height=80)
            kind_col, type_col, importance_col = st.columns(3)
            kind = kind_col.selectbox(
                "Natureza",
                KINDS,
                index=KINDS.index(m.kind) if m.kind in KINDS else 0,
                format_func=lambda k: KIND_LABELS[k],
                key=f"memory_kind_{m.id}",
            )
            type_ = type_col.selectbox(
                "Tipo",
                TYPES,
                index=TYPES.index(m.type) if m.type in TYPES else 0,
                format_func=lambda t: TYPE_LABELS[t],
                key=f"memory_type_{m.id}",
            )
            importance = importance_col.number_input(
                "Importância (1–5)", min_value=1, max_value=5, value=m.importance, key=f"memory_importance_{m.id}"
            )
            expires = st.date_input(
                "Expira em",
                value=m.expires_at.astimezone().date() if m.expires_at else None,
                format="DD/MM/YYYY",
                help="Opcional. Depois desta data a memória sai da busca e fica como expirada. "
                f"Episódicas de importância até {settings.memory_forget_max_importance} nascem com "
                f"{settings.memory_episodic_ttl_days:.0f} dias de validade.",
                key=f"memory_expires_{m.id}",
            )
            if m.status == "active":
                save_col, delete_col = st.columns(2)
                reactivated = False
            else:
                save_col, reactivate_col, delete_col = st.columns(3)
                reactivated = reactivate_col.form_submit_button("Reativar", use_container_width=True)
            saved = save_col.form_submit_button("Salvar", type="primary", use_container_width=True)
            deleted = delete_col.form_submit_button("Apagar", use_container_width=True)
        if reactivated:
            service.reactivate_memory(m.id)
            st.toast("Memória reativada.", icon=":material/undo:")
            st.rerun()
        if saved:
            try:
                expires_at = datetime.combine(expires, time(23, 59)).astimezone() if expires else None
                service.update_memory(m.id, content, kind, type_, int(importance), expires_at)
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                embedding = service.embed_config
                st.error(
                    f"Não foi possível salvar (o embedding vem de {embedding.label}, em "
                    f"{embedding.base_url}): {e}\n\n" + connection_help(embedding)
                )
            else:
                st.toast("Memória atualizada.", icon=":material/check:")
                st.rerun()
        if deleted:
            service.delete_memory(m.id)
            st.toast("Memória apagada.", icon=":material/delete:")
            st.rerun()
        if m.embedding_model != embedding_status.current:
            st.warning(
                f"Codificada com `{m.embedding_model}`, não com o modelo atual: fora da busca até ser "
                "reindexada (salvar o texto também a reindexa).",
                icon=":material/sync_problem:",
            )
        last_sent = f"{m.last_accessed_at.astimezone():%d/%m/%Y %H:%M}" if m.last_accessed_at else "nunca"
        if m.status == "active" and m.importance <= settings.memory_forget_max_importance:
            last_sent += (
                f" (importância baixa: expira se ficar {settings.memory_forget_unused_days:.0f} dias sem envio)"
            )
        st.caption(
            f"Origem: {origin_of(m.source_conversation_id)} · criada em {m.created_at.astimezone():%d/%m/%Y %H:%M} "
            f"· atualizada em {m.updated_at.astimezone():%d/%m/%Y %H:%M} · último envio: {last_sent}"
        )
