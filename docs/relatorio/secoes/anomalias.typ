// Secção "Anomalias de perfil" (incluída a seguir ao cabeçalho "= Anomalias de perfil" do main.typ).
// Código: src/nb_anomalias_perfil.ipynb. Tabelas: src/tab/anom_tab. Figuras: src/imgs/anom_imgs.

Uma anomalia de perfil é um registo cuja idade declarada se afasta muito da idade que as respostas sugerem. Esta secção descreve como foram detetadas, que fatores as explicam e quais são os casos mais marcantes. A análise usa os 10 934 registos de treino, porque o teste não tem idade declarada.

== Método <sec:anom_metodo>

*Limite do Stacking.* As previsões _out-of-fold_ do Stacking não bastam para esta tarefa. Só 57 registos (0,5%) têm um desvio de quatro ou mais faixas e nenhuma previsão atravessa os 55 anos, porque as perguntas feitas apenas a partir dessa idade revelam em que lado está cada pessoa. Um perfil de 60 anos numa pessoa de 18, o exemplo do enunciado, nunca seria encontrado. O modelo que melhor prevê a faixa não é, por isso, o melhor para detetar anomalias.

*Dois modelos.* Foram treinados dois modelos sem as features que revelam a idade pela estrutura do questionário: o módulo dos 55 ou mais anos, o módulo de saúde reprodutiva (só para mulheres até aos 55), as contagens de perguntas não aplicáveis e sem resposta, e `idade_minima_implicita`. O modelo de *perfil geral* usa as restantes 257 features. O modelo de *saúde* usa 155: estado de saúde, uso de cuidados, antropometria e estilos de vida, mais o sexo. Os cuidados preventivos ficam fora deste segundo modelo, porque são recomendados em função da idade. Ambos são XGBoost de regressão sobre a idade em anos (ponto médio da faixa; 87 anos na faixa 85+), com 400 árvores e profundidade 6 e 5, respetivamente. As previsões são a média de cinco repetições da validação cruzada. A @tab:anom_modelos mostra que retirar a estrutura do questionário custa pouco no perfil geral, e que a saúde, sozinha, é um indicador bastante menos preciso da idade.

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.hline(),
    table.header([*Modelo de regressão*], [*Features*], [*Erro médio (anos)*], [*Até 1 faixa*], [*Atravessam os 55*]),
    table.hline(stroke: 0.5pt),
    [Todas as features], [302], [3,5], [89,2%], [6],
    [Perfil geral], [257], [4,2], [83,7%], [978],
    [Saúde], [155], [7,5], [58,7%], [1 531],
    table.hline(),
  ),
  caption: [Modelos de idade em validação cruzada. "Atravessam os 55": previsões do lado errado dos 55 anos.],
) <tab:anom_modelos>

*Desvio e critério.* Um modelo de idade aproxima as previsões da média: o modelo de saúde prevê, em média, mais 12,7 anos aos 15-17 e menos 10,0 anos aos 85+. Este viés é conhecido nos modelos que estimam a idade cerebral @le2018brainage e, sem correção, faria parecer anómalos muitos jovens e idosos comuns. Por isso, o *desvio* de cada pessoa é a idade prevista menos a previsão média das pessoas da mesma faixa. É assinalada como anomalia quando o desvio ultrapassa três desvios-padrão do modelo, ou seja, 14,1 anos no perfil geral e 24,0 anos na saúde.

== Anomalias detetadas e verificação

Foram assinaladas *148 pessoas* (1,35%): 93 pelo perfil geral (44 com perfil mais velho e 49 mais novo) e 69 pela saúde (26 e 43), das quais 14 pelos dois modelos, sempre no mesmo sentido. A @fig:anom_desvios mostra que os perfis mais velhos aparecem sobretudo antes dos 60 anos e os mais novos sobretudo depois dos 50. Em 82 destas 148 pessoas, o Stacking acerta na faixa ou falha por apenas uma, o que confirma a necessidade de modelos próprios.

#figure(
  image("../src/imgs/anom_imgs/desvios_por_faixa.png", width: 100%),
  caption: [Desvio de cada pessoa em relação às da mesma faixa. As linhas marcam o limite de três desvios-padrão.],
) <fig:anom_desvios>

Como não existe uma lista de anomalias verdadeiras, o método foi verificado de três formas:

- *Estabilidade:* 88% das anomalias do perfil geral e 86% das de saúde são assinaladas em pelo menos três das cinco repetições, e cerca de metade em todas (55% e 51%). As restantes estão perto do limite e devem ser lidas com cautela.
- *Outro algoritmo:* numa Random Forest com as mesmas features, todas as anomalias mantêm o sentido do desvio, e 98% (perfil geral) e 93% (saúde) ficam acima de dois desvios-padrão.
- *Idades trocadas:* em três ensaios, trocou-se a faixa declarada de 200 pessoas por outra a pelo menos quatro faixas de distância. O perfil geral detetou 93% destas anomalias simuladas e a saúde 48%. Nas restantes pessoas foram assinaladas 0,9% e 0,5%.

O perfil geral é, assim, um bom detetor de idades incoerentes. O modelo de saúde é mais conservador: só assinala casos extremos e deixa passar muitos outros.

== Fatores que caracterizam a idade

Os contributos de cada feature foram medidos com valores SHAP @lundberg2017shap, que decompõem cada previsão numa soma de parcelas, aqui em anos. No perfil geral (@fig:anom_fatores_idade), a idade é definida sobretudo por acontecimentos de vida: a condição perante o trabalho (3,7 anos em média), o estado civil (2,7), o número de ativos no agregado (1,8) e a escolaridade (1,6). No modelo de saúde, o contributo está mais repartido. Destacam-se os tipos de medicação (2,1), o consumo de refrigerantes (1,6), a medicação para a hipertensão (1,5), a saúde oral e a artrose (1,4 cada). Nenhum fator isolado define a "idade biológica": é a acumulação de medicação, doença e limitações que a faz subir. O consumo de refrigerantes reflete, provavelmente, diferenças de hábitos entre gerações e não um efeito biológico.

#figure(
  image("../src/imgs/anom_imgs/fatores_idade.png", width: 100%),
  caption: [Contributo médio absoluto (SHAP) das 12 variáveis mais importantes em cada modelo.],
) <fig:anom_fatores_idade>

Para explicar as anomalias, o contributo de cada variável foi comparado com o seu valor médio nas pessoas da mesma faixa, e a soma destas diferenças é o próprio desvio (@fig:anom_fatores). No perfil geral, as anomalias resultam sobretudo do estado civil e da condição perante o trabalho, que somam cerca de 6 a 7 anos nos dois sentidos. Na saúde, a medicação é o principal fator nos dois sentidos, seguida das limitações funcionais nos perfis mais velhos e da saúde oral nos mais novos.

#figure(
  image("../src/imgs/anom_imgs/fatores_anomalias.png", width: 100%),
  caption: [Variáveis que mais contribuem para as anomalias, em anos de diferença face às pessoas da mesma faixa.],
) <fig:anom_fatores>

== Caracterização das anomalias

A @fig:anom_caracterizacao compara cada grupo com o que seria esperado em pessoas das mesmas faixas etárias. Distinguem-se quatro perfis:

- *Perfil geral mais velho* (44 pessoas, todas com menos de 60 anos): transições de vida muito antecipadas. 20% estão reformadas, 16% estão incapacitadas para o trabalho e 16% são viúvas, quando se esperaria cerca de 1% em cada caso. Só 25% têm emprego (esperado: 67%) e 57% não passaram do 2.º ciclo (esperado: 17%).
- *Perfil geral mais novo* (49 pessoas): transições adiadas ou que não aconteceram. 63% são solteiras (esperado: 19%), 61% têm emprego (esperado: 42%) e só 6% estão reformadas (esperado: 41%).
- *Saúde mais velha* (26 pessoas): carga de doença precoce. 69% tomam medicação para a hipertensão, a diabetes, o colesterol ou a saúde mental (esperado: 18%), 58% têm três ou mais doenças crónicas (esperado: 19%) e 54% têm dificuldade de locomoção (esperado: 4%).
- *Saúde mais nova* (43 pessoas, 38 com 55 ou mais anos): envelhecimento saudável. 84% consideram a sua saúde boa ou muito boa (esperado: 29%), 70% não têm qualquer doença crónica (esperado: 16%) e nenhuma tem hipertensão (esperado: 48%).

Estas diferenças são descritivas: as pessoas foram escolhidas precisamente por terem respostas invulgares para a idade.

#figure(
  image("../src/imgs/anom_imgs/caracterizacao.png", width: 100%),
  caption: [Características das anomalias (cor) e valor esperado em pessoas da mesma faixa etária (branco).],
) <fig:anom_caracterizacao>

== Casos mais marcantes

A @tab:anom_casos apresenta alguns dos maiores desvios, todos assinalados nas cinco repetições pelo modelo cujo desvio está a negrito.

#figure(
  {
    set text(size: 8.5pt)
    table(
      columns: (auto, auto, 1fr, auto, auto),
      align: (left, left, left, right, right),
      table.hline(),
      table.header([*PID*], [*Faixa*], [*Perfil*], [*Perfil geral*], [*Saúde*]),
      table.hline(stroke: 0.5pt),
      [874], [20-24], [Mulher casada, casal sem filhos, desempregada, até ao 2.º ciclo, 3 doenças crónicas], [*+32,9*], [+22,3],
      [3214], [35-39], [Mulher viúva, incapacitada para o trabalho, saúde má, 5 doenças crónicas], [*+29,7*], [*+35,3*],
      [10875], [25-29], [Mulher viúva, incapacitada para o trabalho, saúde muito má, muitas limitações funcionais], [*+25,5*], [+21,2],
      [681], [30-34], [Homem solteiro, desempregado, saúde muito má, 7 doenças crónicas, sintomas depressivos elevados (PHQ-8 de 20)], [+11,4], [*+32,1*],
      [12797], [75-79], [Mulher solteira, vive sozinha, com emprego, saúde muito boa, sem medicação], [*−30,8*], [*−38,8*],
      [13505], [65-69], [Homem casado, com emprego, saúde muito boa, sem doenças crónicas], [*−21,0*], [*−35,4*],
      [1293], [85+], [Mulher divorciada, vive sozinha, com emprego e curso superior, 4 doenças crónicas], [*−20,1*], [*−36,6*],
      [2446], [75-79], [Mulher viúva, reformada, saúde muito boa, sem doenças crónicas nem medicação], [−2,9], [*−35,3*],
      table.hline(),
    )
  },
  caption: [Exemplos de anomalias e desvio em anos em cada modelo. A negrito, os desvios acima do limite.],
) <tab:anom_casos>

Os dois modelos permitem separar situações diferentes. O registo 2446 é uma anomalia apenas de saúde: a vida social corresponde à idade, mas a saúde é a de alguém muito mais novo. No registo 3214, tanto o percurso de vida como a saúde correspondem a uma idade muito superior à declarada. O registo 1293 junta emprego aos 85 ou mais anos com quatro doenças crónicas, uma combinação em que não se pode excluir um erro na idade registada.

== Leitura e limitações

As anomalias podem ter duas origens: *inconsistências do registo* (idade ou outra resposta mal registada) e *casos reais invulgares* (doença ou incapacidade precoce, envelhecimento saudável). Os dados não permitem distingui-las com certeza, e os oito registos logicamente incoerentes com a idade já tinham sido removidos na preparação (@sec:remocao). As anomalias do perfil geral são mais úteis para o controlo de qualidade do inquérito, como lista de entrevistas a rever. As de saúde mais velha apontam para pessoas com carga de doença precoce, em que a prevenção e o acompanhamento seriam mais importantes.

Há três limitações. A idade só é conhecida em faixas, o que introduz um erro de até cerca de 2,5 anos no desvio (mais na faixa 85+, que é aberta). O modelo de saúde tem um erro médio de 7,5 anos e só deteta casos extremos. Por fim, os valores SHAP explicam o que o modelo usou, não as causas: um desvio de saúde não é um diagnóstico.
