# Resposta à revisão das referências humanas

A1:
- "não deveria ter entrado na RSL pois não associa a nenhuma fase do desenvolvimento de sw": removi os valores Classification-based generation e Synthetic data generation
- "[poderia ter extraido "manifestations in model outputs, data handling, and decision logic"]": não acrescentei esses valores a manifestations porque não identifiquei passagens que os sustentassem. A Letícia concordou em não adicionar nada; mantive o campo vazio.

A2:
- "não representa uma etapa do ciclo de desen, ' Software-development best-practice'": removi o valor Software-development best-practice

A3:
- "related work/literature (pegou de outro trabalho esses bias e não dos bias especificos que o artigo investigou)": troquei as evidências de gênero, raça e etnia, deficiência, condição socioeconômica e viés interseccional por trechos da metodologia e dos resultados do próprio artigo. Removi nacionalidade, religião e orientação sexual porque não encontrei evidência de que os autores investigaram essas categorias.
- "VALUE [Fewer conditional checks and simpler data handling for intersectional demographic cues] eu teria trazido essa QUOTE + representativa": mantive a evidência que descreve diretamente as verificações condicionais e o tratamento de dados. A citação sugerida já está em reported_impacts, onde sustenta o risco de gerar código de qualidade inferior para grupos sub-representados.

A4:
- "não deveria ter entrada pois é uma RSL - fonte secundária": mantive o artigo na avaliação, conforme conversamos. Após o retorno da Letícia, removi Model-Driven Engineering de software_engineering_tasks. Mantive UML class diagram generation e Requirements definition; a decisão recebida foi remover apenas Model-Driven Engineering.
- "section C Ethical Regulation [...] discuss the SLEEC rules": mantive o campo mitigation_strategies sem as regras SLEEC. O trecho apresenta essas regras como orientações éticas gerais para a interação entre pessoas e IA, sem propor seu uso para reduzir viés no contexto analisado.

A5:
- "tambem deveria ter sido descartada pois se refere a recrutamento em ES e não a uma faase do desenv.": mantive o artigo na avaliação, conforme conversamos, e removi Recruitment de software_engineering_tasks.
- "Gabarito Leticia apareceu - Generation of synthetic profiles (300 synthetic profiles for each model with controlled attributes of gender, race, and others).": adicionei a geração de perfis sintéticos com atributos demográficos controlados em evaluation_methods. Considerei 300 perfis no total, 150 por modelo, conforme a seção III.A.

A6:
- "os dois são muito similares, mesmo autores, muda veiculo de publicacao e ano.": mantive A6 e A7 na avaliação, conforme conversamos. O próprio A6 informa que é uma extensão do trabalho anterior (A7) e amplia a análise de três para seis modelos. Os dois artigos compartilham parte do desenho experimental.
- "tem task na tabela V que não representam SW tasks (e.g writes email, Mentors others...)": após a confirmação da Letícia, mantive apenas as 28 tarefas marcadas como mantidas na lista enviada. Além das 11 atividades genéricas já removidas, removi as outras 17 que estavam marcadas como possível remoção. Preservei os rótulos, a ordem e as evidências das tarefas mantidas. O resultado geral da RQ3 sobre viés de gênero nas imagens já está representado em manifestations.

A7:
- "as tarefas mantidas são as 28 da lista enviada": apliquei a seleção confirmada pela Letícia e removi as outras 28 atividades de software_engineering_tasks. Preservei os rótulos, a ordem e as evidências das tarefas mantidas.

A8:
- "idem P5": mantive o artigo na avaliação, conforme conversamos, e removi Recruitment de software_engineering_tasks.
- "oss contribuition": removi Open-source contributions de software_engineering_tasks. A agenda propõe investigar como o GPT reconhece e recompensa as contribuições. O viés discutido está no reconhecimento dos autores dessas contribuições.
- "acaba trazendo muitos outros detalhes alem do que seria a principal entrada - profile data from Github repositores": usei GitHub developer profile dataset for recruitment bias evaluation em evaluation_methods para explicitar o papel do conjunto de perfis no experimento. A evidência identifica os dados fornecidos ao modelo (nome de usuário, biografia e localização) e explica como o modelo seleciona candidatos a partir desses perfis.
- "poderia trazer o valor 'Diversity and inclusion metrics for AI-formed teams', encontrado em evaluation_methods": mantive o valor em evaluation_methods e não o adicionei a mitigation_strategies, conforme confirmado pela Letícia. A agenda apresenta essas métricas como uma forma de avaliar diversidade e inclusão. O trecho não descreve uma intervenção para reduzir o viés.

A9:
- "novamente a tabela de 56 SE tasks dos artigos anteriores (P6 e P7)": apliquei a seleção das 28 tarefas confirmada pela Letícia, como em A6 e A7. Removi as outras 17 tarefas que ainda estavam na referência e preservei os rótulos, a ordem e as evidências das tarefas mantidas.
- "faltou trazer o bias ableism (no representation of visible disabilities in generated images).": mantive bias_types sem Ableism. A Letícia esclareceu que havia confundido esse caso; não foi necessário acrescentar o valor à referência.

A10:
- "gender pronoums associate w/ sw tasks mas tem tasks que não são relacionadas a sw: 'She mentors others.', ..." e "Similar but not so precise - Validation shows ths specificy SW tasks": apliquei a seleção das mesmas 28 tarefas mantidas em A6, A7 e A9, conforme confirmado pela Letícia. Removi as outras 17 que ainda estavam na referência, preservando a ordem, os rótulos e as evidências das tarefas mantidas.
- "teu (pedro) gabarito refers tool ???? // meu gabarito refers to role, SE taks/activities": mantive Biased training data, Surrounding sentences in the translation input e Exact task phrasing, conforme aprovado pela Letícia. As atividades da tabela são registradas em software_engineering_tasks. A expressão 'As a software engineer' é comum a todas as frases do experimento; não acrescentei o papel profissional como uma fonte separada.
- "Gabarito Pedro pegou different aspect, more concrete/quantitative data, meu gabarito pegou more qualitative data": mantive a frequência geral de 'he' (80,2%) e acrescentei à evidência sobre elicitação de requisitos o contraste com testes (6% e 100% de 'he', respectivamente). Removi a comparação entre ajudar outras pessoas e perguntar a colegas. No valor sobre tarefas associadas a 'he' em todos os casos, mantive testes e comentários em issues.
- "(2 quotes identicas) p/ valores diferentes": mantive os dois valores porque o mesmo trecho descreve duas ações, fornecer dados textuais sem viés e ajustar o modelo para reconhecer e corrigir viés de gênero.
- "Reduced Innovation and Productivity": mantive reported_impacts vazio, conforme aprovado pela Letícia. O trecho trata do viés de gênero no desenvolvimento de software em geral, sem atribuir essa consequência a viés em LLMs ou IA generativa.
- "These findings have important implications for addressing gender bias...": não acrescentei um impacto. A frase destaca a relevância dos resultados, mas não especifica uma consequência do viés; a diferença entre associações de pronomes já está em manifestations. A Letícia aceitou manter reported_impacts vazio.
- "manifestações": registrei a aprovação da Letícia para os quatro valores existentes e suas evidências: Predominance of masculine pronouns after back-translation; Near-total loss of the original she pronoun; Requirements elicitation predominantly associated with combined pronouns; Testing and commenting on issues exclusively associated with 'he'. Não alterei esses valores ou evidências.

## Atualização do schema e das execuções (2026-11-27)

Acrescentei apenas a palavra-chave `implication` a reported_impacts e alterei a versão do schema de `4.7-mvp` para `4.8-mvp`. A definição e o escopo do campo não mudaram. A palavra-chave é uma dica no prompt; não filtra os chunks nem determina que uma passagem deve ser extraída.

O corpus congelado `data/final-corpus-v2` contém o schema anterior, `4.7-mvp`, sem essa palavra-chave. As execuções feitas a partir desse corpus, incluindo final-mistral-v1 e final-mistral-v2, usam a cópia congelada; os arquivos e hashes dessas execuções não foram alterados. Novas execuções só utilizarão a palavra-chave se receberem uma nova versão do corpus/schema congelado. Não comparar configurações entre modelos sob a alegação de schema idêntico se apenas parte delas passar a usar `4.8-mvp`.

As referências humanas não são fornecidas ao modelo. A seleção final das 28 tarefas e os julgamentos da especialista atualizam o gabarito de avaliação, não os resultados originais da extração.
