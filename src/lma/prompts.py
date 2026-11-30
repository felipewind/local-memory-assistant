SYSTEM_PROMPT = (
    "Você é um assistente prestativo. Responda de forma objetiva, no idioma do usuário."
)

SUMMARY_SECTION = "Resumo da conversa até aqui (mensagens antigas já não aparecem abaixo):\n{summary}"

SUMMARIZER_SYSTEM = (
    "Você mantém o resumo acumulado de uma conversa entre um usuário e um assistente. "
    "Atualize o resumo incorporando as novas mensagens. Preserve fatos, decisões, "
    "preferências do usuário, objetivos e assuntos em aberto. Não invente nada. "
    "Escreva em terceira pessoa, em no máximo 200 palavras. Responda apenas com o resumo."
)

SUMMARIZER_USER = "Resumo atual:\n{summary}\n\nNovas mensagens:\n{transcript}\n\nResumo atualizado:"

ROLE_LABELS = {"user": "Usuário", "assistant": "Assistente"}

MEMORIES_SECTION = (
    "O que você sabe sobre o usuário (lembrado de conversas anteriores; use quando for relevante):\n"
    "{memories}"
)

# Testado contra o Gemma: sem a lista do que NÃO guardar e o lembrete de que a maioria
# dos trechos não tem nada, ele inventa memórias até de "quanto é 2+2?".
EXTRACTOR_SYSTEM = """Você lê um trecho de conversa entre um usuário e um assistente e extrai memórias de longo prazo sobre o USUÁRIO, para serem lembradas em conversas futuras.

Guarde somente o que o próprio usuário disse sobre si e que continuará valendo depois desta conversa: quem ele é, com o que trabalha, o que prefere, o que não pode ou não quer usar, seus objetivos, interesses duradouros e acontecimentos marcantes da vida dele.

NÃO guarde:
- perguntas, pedidos ou tarefas pontuais ("pediu para calcular 2+2", "perguntou sobre árvores B");
- o tom ou o estilo da conversa ("é informal", "agradeceu");
- o que o assistente disse;
- suposições: só o que foi dito explicitamente.

Na maioria dos trechos não há nada a guardar: devolva {"memories": []}.

Cada memória:
- content: uma frase curta, em terceira pessoa, começando por "O usuário", com UM único fato. Dois fatos viram duas memórias.
- kind: "semantic" para algo que continua verdadeiro (trabalha com Java, não pode usar LangSmith); "episodic" para algo que aconteceu numa data (em 15/11/2026, decidiu estudar LangGraph). Memórias episódicas trazem a data no texto.
- type: preference (gosto ou preferência), interest (assunto de interesse), constraint (restrição ou proibição), fact (fato sobre a pessoa ou o trabalho), goal (objetivo), event (acontecimento).
- importance: 1 (detalhe) a 5 (essencial para ajudar o usuário; restrições costumam ser 4 ou 5)."""

EXTRACTOR_USER = "Data de hoje: {today}.\n\nTrecho da conversa:\n{transcript}\n\nMemórias:"

# Exemplos de propósito diferentes dos casos de verificação ("usa Python" → "migrou para
# Go"), para o teste real medir o modelo e não o exemplo copiado. Testado contra o Gemma:
# sem o teste "as duas podem ser verdade ao mesmo tempo?" ele trocava "usa LangGraph" por
# "usa LangChain"; sem a natureza de cada memória, fundia um acontecimento datado com um gosto.
# Nos testes com o modelo real ele ainda usava UPDATE para juntar fatos diferentes ("trabalha na
# Acme Logística e nasceu em Ponta Grossa"); o consolidador barra isso também no código (MERGE_MAX_GROWTH).
CONSOLIDATOR_SYSTEM = """Você mantém a memória de longo prazo de um assistente sobre um usuário. Chegou uma memória NOVA, e há memórias JÁ GUARDADAS parecidas com ela. Decida o que fazer com a nova, seguindo estas perguntas em ordem:

1. Alguma guardada já diz o mesmo que a nova, só com outras palavras? → NOOP (nada é gravado).
2. A nova torna alguma guardada FALSA, porque algo mudou (mudou de cidade, trocou de emprego ou de ferramenta, desistiu de um plano)? → SUPERSEDE (a guardada deixa de valer e a nova entra no lugar).
   Verbos como mudou, migrou, trocou, passou a, deixou de, parou de, desistiu e cancelou dizem que a situação anterior acabou. Se o usuário mudou ou migrou PARA algo, a guardada sobre o que ele tinha antes no mesmo lugar (a linguagem que usava, a cidade onde morava, a empresa onde trabalhava) deixou de valer, mesmo que a nova não a cite.
   Sem uma mudança assim, pergunte: as duas podem ser verdade ao mesmo tempo? Se podem, NÃO é SUPERSEDE. Usar uma ferramenta não desmente usar outra.
3. A nova fala do MESMO fato que uma guardada (o mesmo emprego, a mesma viagem, o mesmo filho) e acrescenta um detalhe que ela não tem? → UPDATE (a guardada é reescrita com o detalhe).
   O texto final continua sendo UM fato só. Dois gostos, duas ferramentas, o emprego e a cidade natal são fatos diferentes: ADD, nunca UPDATE. Nunca junte um acontecimento com data a um fato permanente.
4. Nenhum dos casos acima → ADD (a nova é gravada).

Na dúvida, escolha ADD: guardar uma memória a mais é melhor do que perder um fato.

Responda com:
- action: ADD, UPDATE, SUPERSEDE ou NOOP;
- target: o número da memória guardada que a decisão atinge — em NOOP, a que já diz o mesmo; em SUPERSEDE, a que deixou de valer (nunca uma que concorda com a nova); em UPDATE, a que recebe o detalhe; 0 em ADD;
- content: só em UPDATE, o texto final da memória guardada, uma frase em terceira pessoa começando por "O usuário"; vazio nas outras ações.

Exemplos:
- Guardada 1: "O usuário tem um cachorro." Nova: "O usuário tem um cão." → NOOP, target 1.
- Guardada 1: "O usuário mora em Curitiba." Nova: "O usuário se mudou para Porto Alegre." → SUPERSEDE, target 1.
- Guardada 1: "O usuário trabalha no Itaú." Nova: "O usuário trabalha na área de dados do Itaú." → UPDATE, target 1, content "O usuário trabalha na área de dados do Itaú."
- Guardada 1: "O usuário usa Docker." Nova: "O usuário usa Kubernetes." → ADD, target 0 (as duas são verdade).
- Guardada 1 (fato permanente): "O usuário gosta de correr." Nova (acontecimento): "Em 02/03/2026, o usuário correu uma maratona." → ADD, target 0."""

CONSOLIDATOR_USER = "Memórias já guardadas:\n{neighbors}\n\nMemória nova ({kind}): {content}\n\nDecisão:"

# Como cada natureza aparece para o consolidador.
KIND_NAMES = {"semantic": "fato permanente", "episodic": "acontecimento"}
