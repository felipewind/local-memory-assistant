# Arquitetura

Como o Local Memory Assistant organiza a memória de um modelo pequeno (cerca de 8 mil tokens de contexto), por que cada peça existe e o que foi medido para escolhê-la. Para rodar o projeto, veja o [README](../README.md).

Sumário:

1. [O turno](#o-turno)
2. [Memória de curto prazo](#memória-de-curto-prazo)
3. [Memória de longo prazo](#memória-de-longo-prazo): [ciclo de vida](#ciclo-de-vida), [busca híbrida](#busca-híbrida), [esquecimento](#esquecimento)
4. [Modelo de dados](#modelo-de-dados)
5. [Contagem de tokens](#contagem-de-tokens)
6. [Provedores e reindexação](#provedores-e-reindexação)
7. [Invariantes](#invariantes)
8. [Decisões e medições](#decisões-e-medições)
9. [Consultas SQL úteis](#consultas-sql-úteis)
10. [Como recalibrar](#como-recalibrar)

## O turno

`ChatService` (`src/lma/chat_service.py`) orquestra o turno em funções Python comuns, cortadas nas fronteiras que viram nós de grafo na Etapa 4.

```mermaid
flowchart TD
    Q(["Pergunta do usuário"]) --> D["Lê o dono da conversa<br/>e a janela de contexto do modelo"]
    D --> PAR
    subgraph PAR["em paralelo - ThreadPoolExecutor, uma sessão por thread"]
        L["load_context<br/>resumo + mensagens ainda fora do resumo"]
        R["retrieve_memories<br/>busca híbrida entre as memórias do dono<br/>se falhar, o turno segue sem memórias"]
    end
    PAR --> B["build_context<br/>system prompt, memórias, resumo,<br/>mensagens recentes e pergunta<br/>dentro do orçamento de tokens"]
    B --> G["Streaming da resposta do modelo"]
    G --> F{"A geração terminou?"}
    F -->|"não"| X(["Nada é gravado"])
    F -->|"sim"| S[("Uma transação:<br/>mensagem user + mensagem assistant<br/>+ turn_contexts<br/>+ last_accessed_at das memórias enviadas")]
    S --> M{"Contexto usado acima de 70%<br/>do espaço disponível?"}
    M -->|"não"| E(["Fim do turno"])
    M -->|"sim"| SU["maintain: o modelo reescreve o resumo<br/>incorporando as mensagens que saem da janela"]
    SU --> EX["Extração de memórias dessas mensagens<br/>em transação separada"]
    EX --> E
```

- A pergunta e o histórico não dependem um do outro: o embedding da pergunta (uma chamada ao provedor) roda enquanto o estado da conversa é lido do banco.
- Quem decide de quem são as memórias é o dono da conversa, não o usuário selecionado na interface.
- O prompt é uma única mensagem `system` (instruções, memórias, resumo), seguida das mensagens recentes e da pergunta. O template do Gemma aceita um só `system` e exige alternância estrita entre `user` e `assistant`.
- `maintain` roda depois que o usuário já viu a resposta. Uma extração que falha não desfaz o resumo.
- O retrato do turno (`turn_contexts`) guarda o que foi enviado, e a interface remonta o prompt exato a partir dele ("Ver o que foi enviado").

## Memória de curto prazo

O modelo não lembra de nada entre um turno e outro: a cada mensagem ele recebe tudo de novo, e uma conversa longa deixaria de caber na janela. As mensagens antigas viram um resumo curto.

- **Quando.** Depois de cada resposta, mede-se `usado = prompt_tokens reais + estimativa do texto visível da resposta`. O limite é `70% × (janela − reserva)`. Com a janela de 8.192 e a reserva de 1.024 tokens (`RESPONSE_RESERVE_TOKENS`), sobram 7.168, e o resumo dispara acima de 5.017 tokens. O percentual vem de `SUMMARIZE_THRESHOLD` e pode ser mudado na interface.
- **O que fica.** As últimas 6 mensagens (`KEEP_RECENT_MESSAGES`) ficam na íntegra. O corte é empurrado até a parte mantida começar numa mensagem do usuário.
- **Quem resume.** O próprio modelo de conversa, numa chamada separada, sem streaming. Recebe o resumo atual e as mensagens que saem, e devolve o resumo atualizado em até 200 palavras (o limite está no prompt, não no `max_tokens`). O resumo é progressivo: cada vez, o anterior é reescrito, e por isso não cresce sem limite.
- **O que nunca acontece.** Nenhuma mensagem é apagada: `conversations.summarized_up_to_message_id` só marca até onde o resumo cobre, e apenas as mensagens seguintes vão ao modelo. Um resumo vazio deixa o estado como estava.

## Memória de longo prazo

O resumo vale dentro de uma conversa. Os fatos duradouros sobre o usuário (onde trabalha, o que prefere, o que não pode usar) vão para a tabela `memories`, com um embedding que permite achá-los pela semelhança com a pergunta. Cada memória tem dono: a tabela e o índice são compartilhados, e a separação é feita por filtro.

São três movimentos independentes: extrair e consolidar (das mensagens para a tabela), recuperar (da tabela para o prompt) e esquecer (tirar da busca o que deixou de interessar). Nenhum deles apaga uma memória.

### Ciclo de vida

```mermaid
flowchart TD
    A["Mensagens que saíram da janela<br/>ou de conversas ainda não lidas"] --> B["Extração: o modelo devolve JSON<br/>content, kind, type, importance"]
    B --> C["Embedding de cada memória, sem prefixo"]
    C --> D{"Vizinhas ativas do mesmo dono<br/>com cosseno de 0,55 ou mais?"}
    D -->|"nenhuma"| ADD
    D -->|"mesmo texto"| NOOP
    D -->|"até 5"| E["O modelo decide:<br/>ADD, UPDATE, SUPERSEDE ou NOOP"]
    E --> F{"Barreiras no código"}
    F -->|"resposta inválida,<br/>UPDATE entre naturezas diferentes,<br/>UPDATE que cresce mais de 1,1×"| ADD
    F -->|"UPDATE que devolve o texto guardado"| NOOP
    F -->|"ADD aceito"| ADD
    F -->|"NOOP aceito"| NOOP
    F -->|"UPDATE aceito"| UPD
    F -->|"SUPERSEDE aceito"| SUP
    ADD["ADD<br/>grava a nova"]
    UPD["UPDATE<br/>grava o texto juntado<br/>a antiga vira superseded"]
    SUP["SUPERSEDE<br/>grava a nova<br/>a antiga vira superseded"]
    NOOP["NOOP<br/>não grava nada"]
```

```mermaid
stateDiagram-v2
    [*] --> active: ADD, UPDATE ou SUPERSEDE gravam a nova
    active --> superseded: repetida, juntada ou contradita por outra
    active --> expired: validade vencida ou desuso
    superseded --> active: reativar
    expired --> active: reativar
```

**Extração.** O próprio modelo lê as mensagens e devolve, em JSON Schema, uma frase por fato, em terceira pessoa:

| Campo | Valores |
|---|---|
| `content` | uma frase, com um único fato |
| `kind` | `semantic` (continua verdadeiro) ou `episodic` (aconteceu numa data, que vai no texto) |
| `type` | `preference`, `interest`, `constraint`, `fact`, `goal`, `event` |
| `importance` | 1 (detalhe) a 5 (essencial) |

Dois gatilhos, com o mesmo marcador (`conversations.extracted_up_to_message_id`), de modo que nenhuma mensagem é lida duas vezes:

- depois de um resumo, as mensagens que saíram da janela;
- em "Nova conversa", tudo o que ainda não foi lido em todas as conversas do usuário (síncrono, sob um spinner), seguido do esquecimento.

O prompt tem uma lista do que não guardar (perguntas pontuais, tom da conversa, o que o assistente disse, suposições). Sem ela, o modelo inventa memórias de trocas triviais.

**Consolidação.** Antes de gravar, cada memória nova é comparada com as ativas do mesmo dono, por cosseno. As vizinhas com similaridade a partir de 0,55 (até 5) vão ao modelo junto com a nova, que decide:

| Ação | Quando | Efeito |
|---|---|---|
| `NOOP` | uma guardada já diz o mesmo | nada é gravado |
| `SUPERSEDE` | a nova torna uma guardada falsa ("mora em Curitiba" → "se mudou para Porto Alegre") | grava a nova; a antiga fica `superseded`, com `superseded_by` apontando para ela |
| `UPDATE` | a nova acrescenta um detalhe ao mesmo fato | o texto juntado vira uma memória nova; a antiga fica `superseded` por ela |
| `ADD` | é um fato diferente, mesmo com assunto parecido | grava a nova |

O `UPDATE` nunca reescreve a antiga: cria outra. Assim um `UPDATE` errado se desfaz reativando a antiga.

**O código não confia no modelo.** Viram `ADD` uma resposta inaproveitável (não é JSON, alvo inexistente, `UPDATE` sem texto), um `UPDATE` entre naturezas diferentes e um `UPDATE` cujo texto passa de 1,1 vez o da maior das duas memórias (juntou dois fatos). Um `UPDATE` que devolve o texto guardado vira `NOOP`. Guardar uma memória a mais é melhor que perder um fato.

**Duas fases por lote.** Todas as chamadas ao provedor (extração, embeddings, decisões, embeddings dos textos juntados) acontecem antes de qualquer escrita. Uma falha na primeira fase não grava nada, e o marcador não anda: as mesmas mensagens são lidas no próximo gatilho. As memórias do mesmo lote não são vizinhas umas das outras (só o texto idêntico é descartado), porque saíram do mesmo trecho e uma não torna a outra obsoleta.

O botão **Consolidar**, na página Memórias, passa o mesmo consolidador pelas ativas que já existem, da mais antiga para a mais nova, para limpar repetições antigas.

### Busca híbrida

```mermaid
flowchart TD
    Q["Pergunta"] --> E["Embedding da pergunta<br/>com a instrução da tarefa"]
    Q --> T["Consulta por palavras<br/>radicais em português, termos ligados por OU"]
    E --> V["Top 10 por cosseno<br/>pgvector, índice HNSW"]
    T --> W["Top 10 por palavras<br/>full-text em português, índice GIN"]
    V --> RRF["Fusão por RRF<br/>soma 1/(60 + posição) em cada lista"]
    W --> RRF
    RRF --> O["× importância: 0,8 a 1,2<br/>× recência: meia-vida de 90 dias, piso de 0,5"]
    O --> P{"Portão: cosseno de 0,40 ou mais?"}
    P -->|"não"| X(["abaixo do limiar"])
    P -->|"sim"| K["Top-k: no máximo 5, na ordem final"]
    K --> B["Orçamento: no máximo 400 tokens"]
    B --> OUT(["Memórias no prompt"])
```

- **Escopo.** As duas listas olham só as memórias do dono da conversa, ativas, não vencidas e codificadas pelo modelo de embedding atual.
- **Por cosseno.** O índice HNSW é um só para todos os usuários, e o pgvector filtra depois de percorrer o grafo. Por isso a consulta liga `hnsw.iterative_scan = strict_order` na própria transação: sem isso, um usuário com poucas memórias ao lado de outro com muitas receberia menos que k resultados.
- **Por palavras.** `to_tsvector('portuguese', content)` com índice GIN de expressão (uma coluna gerada quebraria o SQLite dos testes). Radicais ("trabalho" e "trabalha" viram `trabalh`), sem palavras vazias, ordenado por `ts_rank_cd`. O `plainto_tsquery` junta os termos com E, e uma pergunta quase nunca tem todas as palavras de uma memória; por isso a consulta troca `&` por `|`.
- **Fusão.** RRF usa só as posições, normalizado para 1,0 = primeira nas duas listas. O resultado é multiplicado pela importância (`1 + 0,1 × (importância − 3)`) e pela recência (meia-vida desde o último envio num turno, ou desde a criação, nunca abaixo de 0,5).
- **O cosseno abre a porta, o score final ordena.** Ter palavras em comum não passa uma memória abaixo do limiar.
- **A pergunta leva uma instrução, a memória não.** No Qwen3-Embedding: `Instruct: Given a user's message, retrieve facts about the user that help answer it\nQuery:<pergunta>`, em inglês (ver as medições abaixo). `llm.embed_input` monta o texto exato.

Cada candidata recebe uma situação: enviada, fora do orçamento, fora do top-k, abaixo do limiar ou, só na pesquisa, fora das candidatas. A página Memórias tem um botão **Pesquisar** que faz a busca de um turno para qualquer pergunta, sem chamar o modelo e sem gravar nada, e mostra o texto codificado, a consulta por palavras, as posições em cada lista, os fatores da ordem e o que um turno faria com cada resultado.

### Esquecimento

```mermaid
flowchart TD
    N["Memória episódica de importância até 2<br/>nasce com validade: expires_at = hoje + 180 dias"] --> A
    T(["Nova conversa, depois da extração"]) --> X["expire_memories: só SQL"]
    X --> A{"Ativa e com expires_at no passado?"}
    A -->|"sim"| EXP
    A -->|"não"| B{"Importância até 2 e sem ser enviada<br/>há 90 dias?<br/>conta da criação se nunca foi enviada"}
    B -->|"sim"| EXP["status = expired<br/>sai da busca, continua no banco"]
    B -->|"não"| KEEP(["Continua ativa"])
    EXP --> R["Reativar, na página Memórias:<br/>volta a active, sem validade,<br/>e conta como acesso"]
```

Nada é apagado: a memória esquecida fica `expired`, fora da busca, e pode ser reativada. A busca ignora uma memória vencida mesmo antes de ela ser marcada. Um acontecimento miúdo deixa de interessar com o tempo; um marcante (importância 3 ou mais) não vence.

## Modelo de dados

Cinco tabelas, criadas por uma única migração (`alembic/versions/0001_esquema_inicial.py`). O banco guarda vetores de 1024 dimensões (`EMBEDDING_DIM`), as do Qwen3-Embedding-0.6B.

```mermaid
erDiagram
    users ||--o{ conversations : "tem"
    users ||--o{ memories : "é dono de"
    conversations ||--o{ messages : "contém"
    conversations ||--o{ turn_contexts : "registra"
    messages ||--o| turn_contexts : "pergunta do turno"
    conversations |o--o{ memories : "origem"
    memories |o--o{ memories : "superseded_by"

    users {
        int id PK
        varchar name "único sem diferenciar maiúsculas"
        timestamptz created_at
    }
    conversations {
        int id PK
        int user_id FK
        varchar title
        text summary "resumo acumulado"
        int summarized_up_to_message_id "até onde o resumo cobre"
        text system_prompt "nulo = padrão do código"
        int extracted_up_to_message_id "até onde o extrator leu"
        timestamptz updated_at
    }
    messages {
        int id PK
        int conversation_id FK
        varchar role "user ou assistant"
        text content
        int token_count
        timestamptz created_at
    }
    turn_contexts {
        int id PK
        int conversation_id FK
        int user_message_id FK "único"
        text system_prompt "cópia do enviado"
        text summary "cópia do enviado"
        json history_message_ids "ids das mensagens recentes"
        int dropped_count
        int context_window
        int budget
        int prompt_tokens "contagem real"
        int completion_tokens "inclui o raciocínio"
        json retrieved_memories "id, content, score, final"
    }
    memories {
        int id PK
        int user_id FK
        varchar kind "semantic ou episodic"
        varchar type "preference, interest, constraint, fact, goal, event"
        text content
        int importance "1 a 5"
        vector(1024) embedding "índice HNSW"
        varchar embedding_model "modelo que codificou"
        int source_conversation_id FK "nulo se a conversa foi apagada"
        varchar status "active, superseded ou expired"
        int superseded_by FK
        timestamptz last_accessed_at "último envio num turno"
        timestamptz expires_at "validade"
        timestamptz updated_at
    }
```

- **Mensagens não são apagadas.** As exceções são "Apagar tudo" nas Configurações (apaga tudo de um usuário e o mantém) e a exclusão do usuário.
- **`turn_contexts`** é o retrato de cada turno. O histórico vai por ids, porque as mensagens não mudam; system prompt, resumo e memórias vão copiados, porque mudam. As memórias são texto copiado (`[{id, content, score, final}]`), e editar ou apagar uma memória depois não altera o registro.
- **`memories`** podem ser editadas, reativadas e apagadas (página Memórias). Editar o texto recalcula o embedding. Índices: HNSW em `embedding` (`vector_cosine_ops`), GIN em `to_tsvector('portuguese', content)`, `user_id` e `source_conversation_id`.
- **`embedding_model`** diz qual modelo codificou cada vetor. Vetores de modelos diferentes não se comparam, e a busca só vê os do modelo atual (ver [Provedores e reindexação](#provedores-e-reindexação)).

## Contagem de tokens

O tokenizador do modelo local não é exposto. Por isso:

- o tamanho do prompt vem do `usage.prompt_tokens` real devolvido pelo servidor;
- a resposta é estimada pelo texto visível, e não por `completion_tokens`, porque o raciocínio do Gemma conta ali mas não volta no próximo prompt;
- o que ainda não foi enviado é estimado por caracteres, com um fator (`token_ratio`) recalibrado a cada turno, comparando a estimativa com o `usage` real.

A janela de contexto é lida do servidor, não da configuração: no LM Studio, de `/api/v0/models` (`loaded_context_length`); no Ollama, de `/api/ps`; nos provedores de nuvem, 8.192 fixo. `CONTEXT_WINDOW_OVERRIDE` tem prioridade e serve para testar o resumo sem uma conversa longa.

## Provedores e reindexação

Conversa (`CHAT_PROVIDER`) e embeddings (`EMBED_PROVIDER`) são escolhidos à parte: dá para conversar com o Gemini e codificar as memórias no LM Studio. Todos falam a API compatível com OpenAI; `src/lma/providers.py` guarda o perfil de cada um (URL, chave, modelos padrão e particularidades), e as variáveis do `.env` sobrescrevem o perfil.

- **Saída estruturada.** O cliente pede `json_schema`; um erro 400 do provedor desce sozinho para `json_object` e, depois, para o esquema anexado ao prompt. O modo que funcionou fica guardado.
- **Particularidades da API.** A família GPT-5 pede `max_completion_tokens` e recusa temperatura diferente de 1. O Groq não tem embeddings e não serve como `EMBED_PROVIDER`.
- **Vetores.** O banco exige 1024 dimensões. O cliente manda `dimensions=1024` onde o provedor aceita, normaliza o vetor e confere o tamanho, com um erro claro se não bater.
- **Limiares por perfil.** Cada modelo de embedding tem sua escala de cosseno. O perfil traz `min_similarity` e `dedup_min_similarity`, marcados como medidos (Qwen3 no LM Studio) ou estimados (os demais). O `.env` os sobrescreve; para medir os do seu modelo, use `scripts/calibrar.py` ([abaixo](#como-recalibrar)).
- **Reindexação.** Cada memória grava o `embedding_model` que a codificou. Ao trocar de modelo, as antigas ficam fora da busca (a página Memórias avisa) até serem reindexadas: botão **Reindexar**, para um usuário, ou `python -m lma.reindexar` para todos (`--todas` recalcula inclusive as do modelo atual, depois de mudar `EMBED_PASSAGE_PREFIX`). Trocar de modelo não exige migração. Substituídas e expiradas também são reindexadas, porque podem ser reativadas.

## Invariantes

- Mensagens nunca são apagadas, salvo por "Apagar tudo" e pela exclusão do usuário.
- O dono da conversa decide de quem são as memórias do turno, não o usuário selecionado na interface.
- Uma memória extraída herda o `user_id` da conversa de origem.
- O turno só é gravado se a geração terminar: o histórico nunca guarda uma pergunta sem resposta.
- A janela mantida depois do resumo e o histórico depois do corte por orçamento sempre começam numa mensagem do usuário.
- Um resumo vazio deixa o estado como estava.
- Falha de extração ou de busca nunca quebra o turno: a extração não avança o marcador e tenta de novo; a busca falha e o turno segue sem memórias, com o erro à vista.
- Memórias são editáveis e apagáveis, por isso `turn_contexts` copia o texto delas em vez de guardar ids; editar o texto recalcula o embedding.
- Nada apaga uma memória sozinho: repetidas e contraditas viram `superseded`, esquecidas viram `expired`, e todas podem voltar.
- Toda busca passa pelo mesmo filtro: dono, `active`, sem `expires_at` vencido, modelo de embedding atual.
- Um `UPDATE` insere uma memória nova com o texto juntado e substitui a antiga; nunca reescreve.
- O cosseno decide se uma memória pode entrar; o score final só a ordena.
- A busca vetorial liga `hnsw.iterative_scan = strict_order`, para o filtro por usuário não encolher o resultado.
- A extração é feita em duas fases por lote: todas as chamadas ao provedor antes de qualquer escrita.
- As memórias do mesmo lote não são vizinhas umas das outras.
- `last_accessed_at` só marca as memórias realmente enviadas, num turno que terminou, e não muda `updated_at`.
- O usuário atual vive na sessão do navegador, nunca no `ChatService`, que é uma instância só para todas as sessões.
- Vetores de modelos de embedding diferentes nunca se comparam.

## Decisões e medições

Medidas em novembro de 2026, contra o modelo e os embeddings locais, com memórias reais de um usuário, perguntas escritas à mão e cópias descartáveis do banco. Os números valem para a escala de cada modelo; se mudar o modelo, a instrução ou a redação das memórias, meça de novo.

### e5-small contra Qwen3-Embedding

Com o `multilingual-e5-small`, a similaridade entre quaisquer dois textos ficava entre 0,80 e 0,88: uma memória certa e uma sem relação com a pergunta tinham scores quase iguais, e nenhum limiar as separava (um corte em 0,82 só tirava o claramente alheio, e saudações recebiam memórias). A sondagem usou 28 memórias e 15 perguntas: 10 com memória certa marcada à mão e 5 sem nenhuma (saudações, agradecimento, perguntas alheias).

| Variante | Acerto em 1º | Certa no top-5 | AUC¹ | Faixa dos scores | Maior score sem memória certa |
|---|---|---|---|---|---|
| e5-small (`query: ` / `passage: `) | 9/10 | 10/10 | 0,898 | 0,77–0,90 | 0,843 |
| Qwen3, sem instrução | 9/10 | 10/10 | 0,916 | 0,09–0,71 | 0,390 |
| **Qwen3, instrução em inglês (a escolhida)** | 9/10 | 10/10 | 0,968 | 0,06–0,69 | **0,362** |
| Qwen3, a mesma + `<\|endoftext\|>` | 9/10 | 10/10 | 0,965 | 0,06–0,70 | 0,359 |
| Qwen3, instrução em português | 9/10 | 10/10 | 0,967 | 0,13–0,75 | 0,528 |
| Qwen3, outra redação em inglês | 9/10 | 10/10 | 0,973 | 0,07–0,70 | 0,379 |

¹ Probabilidade de uma memória certa ter score maior que uma errada, nas perguntas com memória certa.

- **A escala muda, e a separação aparece.** Com a instrução escolhida, a melhor memória certa ficou sempre em 0,47 ou mais (de 0,476 a 0,687), e nenhuma pergunta sem memória certa passou de 0,362 ("oi, tudo bem?"). Daí `MEMORY_MIN_SIMILARITY = 0,40`.
- **A instrução em português piora as saudações:** "obrigado!" sobe a 0,528, acima do limiar. A outra redação em inglês tem AUC um pouco maior, mas deixa as saudações mais perto dele. Ficou a mais curta.
- **O sufixo `<|endoftext|>` não muda nada:** o LM Studio já o acrescenta.
- **O que o limiar corta:** memórias secundárias, de redação mais distante, quando as mais diretas já entraram (um caso medido: 0,374 para "onde eu trabalho?").
- **O que continua errado:** perguntas cuja palavra-chave tem outro radical que o da memória ("uso" × "utiliza") trazem a memória vizinha à frente da certa nos dois modelos, e a busca por palavras não resolve.

### Quando é a mesma memória

Similaridade de memória contra memória, sem instrução (as duas como estão gravadas):

| Pares | Similaridade |
|---|---|
| Repetições reais, marcadas à mão | 0,79 a 1,00 (quase todas a partir de 0,89) |
| Parecidas, mas fatos distintos | 0,55 a 0,87 |
| Contradições construídas ("usa Python" × "migrou para Go", "mora em Curitiba" × "se mudou para Porto Alegre") | 0,57 a 0,87 |
| Demais pares | mediana 0,34, p90 0,51, p95 0,65 |

As contradições ficam muito abaixo das repetições, e o caso "usa Python" × "migrou para Go" dá só 0,566. Um limiar de 0,80 pegaria as repetições e deixaria passar quase todas as contradições. Por isso `MEMORY_DEDUP_MIN_SIMILARITY = 0,55`, e a separação entre repetição, atualização, contradição e fato distinto fica com o modelo. O custo é uma chamada ao modelo para quase toda memória nova num banco já povoado (cerca de 2 vizinhas acima do limiar por memória). Codificar a nova com uma instrução própria ("retrieve stored facts about the same subject") não separou melhor que sem instrução.

### O consolidador

- **Prompt.** Casos construídos de cada ação, em três versões do prompt: 7 de 12 certos na primeira (trocava uma ferramenta por outra parecida, um SUPERSEDE de fato verdadeiro, e juntava um gosto com um acontecimento datado); 9 de 12 com o procedimento em ordem e o teste "as duas podem ser verdade ao mesmo tempo?" (ficou cauteloso demais, e "migrou para Go" virou ADD); 12 de 14 com os verbos de mudança e a regra "mudou PARA algo, o que havia antes deixou de valer". Nessa versão, "migrou para Go" deu SUPERSEDE em 12 de 12 tentativas, em quatro redações. As duas falhas restantes foram UPDATE no lugar de SUPERSEDE ou de NOOP, que têm o mesmo efeito: a antiga sai da busca.
- **Bola de neve.** A primeira rodada de **Consolidar** sobre as 29 memórias reais juntou fatos diferentes: 29 viraram 11, e uma delas ficou com quatro fatos. Com o procedimento no prompt e as barreiras no código (natureza e crescimento do texto), as 29 viraram 15 memórias distintas, em 20 chamadas e 4,5 minutos.
- **Por que 1,1× e não 1,25×.** No teste de ponta a ponta, "usa Python" foi juntado a uma memória que já tinha dois fatos e crescia só 1,22×. Diluído ali, o texto não chegou a 0,55 de similaridade contra "largou o Python", e a contradição nunca foi ao modelo. Os UPDATEs certos cresceram até 1,1×, e a regra ficou em 1,1.
- **O lote não se compara consigo mesmo.** Numa versão anterior, as memórias do mesmo lote eram vizinhas umas das outras. O extrator dividiu "migrou para Go, largou o Python" em duas, e "largou o Python" substituiu "migrou para Go", do mesmo lote, em vez da memória de Python já guardada.
- **Ponta a ponta.** "Uso Python no meu trabalho" → Nova conversa → "Migrei para Go, larguei o Python de vez" → Nova conversa: "usa Python" ficou substituída por "parou de usar Python"; "que linguagem eu uso?" trouxe "migrou para Go" em primeiro, e "eu ainda uso Python?" trouxe "parou de usar Python". Uma memória repetida de outra conversa foi reconhecida como já sabida.

### Busca híbrida

Com as 15 perguntas da sondagem do Qwen3 e mais duas, comparando três formas de escolher as memórias enviadas:

| Variante | 1ª certa | Certas enviadas | Erradas enviadas | Enviadas sem memória certa |
|---|---|---|---|---|
| Só vetor | 10/11 | 24 | 6 | 4 |
| Híbrida (RRF), mesmo limiar | 10/11 | 24 | 6 | 4 |
| Híbrida, piso 0,30 para quem casou por palavras | 10/11 | 25 | 8 | 4 |

- Com 29 memórias, a híbrida quase não muda o top-5: o Qwen3 já acha sozinho os termos exatos. Ela entrou só na ordem, onde não estraga nada, e deve pesar mais com muitas memórias e com termos raros que o embedding confunde, como nomes parecidos de ferramentas.
- A busca por palavras traz ruído de verbos comuns ("fala", "gosto" casam com muitas memórias). Um piso menor para quem casou por palavras traria 1 memória certa a mais e 2 erradas; por isso o cosseno é o portão para todos.
- Um corte relativo (z-score da melhor em relação às 20 primeiras) variou de 1,95 a 3,36 com memória certa e de 1,70 a 2,65 sem: não separa nada, e ficou de fora.

### Custos

| Operação | Tempo |
|---|---|
| Embedding da pergunta | cerca de 150 ms |
| Extração de um lote | 6 a 19 s |
| Cada decisão do consolidador | 5 a 20 s |
| "Consolidar" em 29 memórias | 4,5 min, 20 chamadas |

A extração e a consolidação rodam depois que o usuário viu a resposta, ou em "Nova conversa", sob um spinner. Tirá-las do caminho da interface é um item da Etapa 4.

### Sobre o modelo

- **O Gemma raciocina antes de responder.** O raciocínio chega em `reasoning_content`, separado de `content`, e conta no `max_tokens` e no `usage.completion_tokens`. Um teto apertado devolve `content` vazio. Por isso `SUMMARY_MAX_TOKENS` e `EXTRACTION_MAX_TOKENS` são 2000, e o tamanho da saída é controlado pelo prompt. São configuráveis (`SUMMARY_MAX_TOKENS`, `EXTRACTION_MAX_TOKENS`): o `gpt-5-nano` gasta ~3300 tokens raciocinando na extração e devolve `content` vazio com 2000, então com ele use 8000 e `CONTEXT_WINDOW_OVERRIDE` maior.
- **`response_format` com JSON Schema funciona** com este modelo: o JSON vem em `content`, e o raciocínio fica à parte. Para os provedores que não o aceitam, o cliente desce de modo sozinho.
- **A lista do que não guardar importa.** Sem ela, o modelo extrai memórias de trocas triviais. Reteste contra o modelo real a cada mudança em `prompts.EXTRACTOR_SYSTEM` e `prompts.CONSOLIDATOR_SYSTEM`.
- **Nada é apagado automaticamente.** Um erro do modelo é sempre reversível.

## Consultas SQL úteis

Pelo terminal: `docker compose exec db psql -U lma -d lma` (conexão `postgresql+psycopg://lma:lma@localhost:5432/lma`). Troque os ids pelos seus.

Usuários, com quantas conversas e memórias cada um tem:

```sql
SELECT u.id, u.name,
       (SELECT COUNT(*) FROM conversations c WHERE c.user_id = u.id) AS conversas,
       (SELECT COUNT(*) FROM memories m WHERE m.user_id = u.id)      AS memorias
FROM users u
ORDER BY lower(u.name);
```

Estado do resumo de cada conversa:

```sql
SELECT c.id, c.title,
       COUNT(m.id) AS total_mensagens,
       COUNT(m.id) FILTER (WHERE m.id <= c.summarized_up_to_message_id) AS resumidas,
       COUNT(m.id) FILTER (WHERE c.summarized_up_to_message_id IS NULL
                              OR m.id > c.summarized_up_to_message_id) AS na_janela,
       LENGTH(c.summary) AS tamanho_resumo
FROM conversations c
LEFT JOIN messages m ON m.conversation_id = c.id
GROUP BY c.id
ORDER BY c.updated_at DESC;
```

Alternância usuário/assistente (deve voltar vazia):

```sql
SELECT conversation_id, id, role, anterior
FROM (
  SELECT conversation_id, id, role,
         LAG(role) OVER (PARTITION BY conversation_id ORDER BY id) AS anterior
  FROM messages
) t
WHERE role = anterior;
```

Memórias substituídas, com a que ficou no lugar, e a contagem por situação:

```sql
SELECT antiga.id, antiga.content AS antiga, nova.id AS nova_id, nova.content AS nova, nova.status
FROM memories antiga
LEFT JOIN memories nova ON nova.id = antiga.superseded_by
WHERE antiga.user_id = 1 AND antiga.status = 'superseded'
ORDER BY antiga.id;

SELECT status, COUNT(*) FROM memories WHERE user_id = 1 GROUP BY status;
```

Memórias mais parecidas com uma memória (para ver repetições e calibrar limiares; `<=>` é a distância de cosseno, e a similaridade é 1 menos ela):

```sql
SELECT b.id, ROUND((1 - (a.embedding <=> b.embedding))::numeric, 3) AS similaridade, b.content
FROM memories a
JOIN memories b ON b.id <> a.id
WHERE a.id = 1
ORDER BY a.embedding <=> b.embedding
LIMIT 5;
```

Memórias enviadas em cada turno, na ordem do prompt:

```sql
SELECT t.user_message_id,
       LEFT(msg.content, 50) AS pergunta,
       mem ->> 'score'       AS cosseno,
       mem ->> 'final'       AS score_final,
       mem ->> 'content'     AS memoria
FROM turn_contexts t
JOIN messages msg ON msg.id = t.user_message_id
CROSS JOIN LATERAL json_array_elements(t.retrieved_memories) WITH ORDINALITY AS e(mem, posicao)
WHERE t.conversation_id = 1
ORDER BY t.user_message_id, posicao;
```

## Como recalibrar

Os limiares de cosseno dependem do modelo de embedding, da instrução e da redação das memórias. Ao trocar qualquer um deles, meça de novo:

```bash
python scripts/calibrar.py            # relatório e tabela em markdown
python scripts/calibrar.py --json     # tudo em JSON
python scripts/calibrar.py --dados outro.json
```

O script codifica as perguntas e as memórias fictícias de `scripts/calibracao.json` com o `EMBED_PROVIDER` configurado, exatamente como o app, calcula a AUC e sugere `MEMORY_MIN_SIMILARITY` e `MEMORY_DEDUP_MIN_SIMILARITY`. Precisa do servidor de embeddings no ar (ou da chave do provedor de nuvem). O cálculo está em `src/lma/calibracao.py`. Confira os números antes de mexer no perfil em `src/lma/providers.py` ou no `.env`; para dados seus, passe outro arquivo com `--dados`.
