// Secção "Resultados e comparação de modelos" (incluída a seguir ao cabeçalho respetivo).
// Código: src/nb_modelos_stacking.ipynb, src/nb_modelos_experiencias.ipynb e src/nb_submissao.ipynb.

== Desempenho nas partições de confirmação <sec:resultados>

A @tab:confirmacao apresenta os quatro modelos nas partições de confirmação, que não foram usadas em nenhuma escolha. O Stacking e o XGBoost ordinal são os melhores. A diferença entre eles (+0,004, melhor em 3 das 5 partições) é menor do que o desvio-padrão entre partições (0,006 a 0,008), pelo que estão, na prática, empatados; o Stacking distingue-se pelas probabilidades mais bem calibradas (perda logarítmica de 1,15 contra 1,24). Ambos ficam claramente acima do XGBoost multiclasse e da Random Forest.

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.hline(),
    table.header([*Modelo*], [*Macro F1*], [*Desvio-padrão*], [*Exatidão*], [*Perda log.*], [*Até 1 faixa*]),
    table.hline(stroke: 0.5pt),
    [Random Forest], [0,470], [0,004], [0,481], [1,237], [84,5%],
    [XGBoost multiclasse], [0,479], [0,009], [0,491], [1,168], [86,7%],
    [XGBoost ordinal], [0,500], [0,006], [0,508], [1,238], [88,5%],
    [*Stacking*], [*0,504*], [0,008], [0,507], [1,147], [88,6%],
    table.hline(),
  ),
  caption: [Resultados nas partições de confirmação (validação cruzada estratificada, 5 partições). "Até 1 faixa": previsões na faixa certa ou numa vizinha.],
) <tab:confirmacao>

== Resultados por faixa etária e distância dos erros

A @fig:f1classe mostra o F1 de cada faixa. As faixas bem previstas são as delimitadas por transições de vida registadas no questionário: 15-17 anos (F1 de 0,84 no Stacking), 50-54 e 55-59 (0,67 e 0,70), separadas pelo filtro dos 55 anos, e 60-64 (0,66), próxima da reforma. As piores estão no interior dos blocos que a exploração já tinha identificado como difíceis: 75-79 (0,30), 30-34 (0,32), 80-84 (0,36) e 40-44 (0,40). O modelo ordinal ganha sobretudo nas faixas centrais (por exemplo, 25-29 passa de 0,39 para 0,41 e 30-34 de 0,26 para 0,33 em relação ao multiclasse), e o Stacking, graças aos pesos equilibrados, é o melhor nas duas classes extremas pequenas, 18-19 (0,44) e 85+ (0,52).

#figure(
  image("../src/imgs/mod_imgs/f1_por_classe.png", width: 100%),
  caption: [F1 de cada faixa etária para os quatro modelos (partições de confirmação).],
) <fig:f1classe>

A matriz de confusão do Stacking (@fig:confusao) tem dois blocos sem qualquer troca entre eles: nenhuma das 10 934 previsões atravessa a fronteira dos 55 anos, efeito direto das perguntas só feitas a partir dessa idade. Dentro de cada bloco os erros formam uma faixa em torno da diagonal: 50,7% das previsões são exatas, 38,0% erram por uma faixa e apenas 2,5% erram por três ou mais. O erro médio é de 0,64 faixas, cerca de três anos. O Macro F1 trata um erro de uma faixa como um erro de dez e, por isso, subestima a qualidade prática dos modelos.

#figure(
  image("../src/imgs/mod_imgs/matriz_confusao.png", width: 60%),
  caption: [Matriz de confusão do Stacking, em percentagem por linha (partições de confirmação).],
) <fig:confusao>

Todos os modelos sobreajustam o treino: o Macro F1 nos registos de treino é de 0,98 na Random Forest, 0,88 no XGBoost multiclasse e 0,81 no XGBoost ordinal, contra 0,47 a 0,50 na validação. As tentativas de regularizar mais (árvores menos profundas, `gamma`, `reg_lambda`, `reg_alpha`) não melhoraram a validação: o que falta não é regularização, mas informação que distinga faixas vizinhas.

== Experiências para melhorar o Stacking

Foram testadas variantes do Stacking com modelos de outras famílias dadas nas aulas e com mais informação sobre a ordem das classes (@tab:experiencias). Cada variante foi comparada com o Stacking escolhido, nas mesmas partições, e só seria adotada se o ganho superasse duas vezes o erro-padrão da diferença. Avaliar o mesmo Stacking com seis conjuntos diferentes de partições do meta-modelo dá um desvio-padrão de apenas 0,002, pelo que esta medida não capta toda a variabilidade (por exemplo, a das partições das bases); na prática, a regra usada é a dos dois erros-padrão.

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    table.hline(),
    table.header([*Variante (bases RF + XGB + ORD e ...)*], [*Macro F1*], [*Diferença (erro-padrão)*]),
    table.hline(stroke: 0.5pt),
    [Stacking de referência], [0,5031], [—],
    [\+ regressão logística ordinal e Random Forest ordinal], [0,5055], [+0,0025 (0,0026)],
    [XGBoost ordinal com pesos em vez do ordinal], [0,5057], [+0,0024 (0,0020)],
    [\+ regressão logística], [0,5047], [+0,0016 (0,0022)],
    [\+ classe esperada como entrada do meta-modelo], [0,5034], [+0,0003 (0,0002)],
    [\+ regressão (XGBoost) sobre o índice da faixa], [0,5030], [−0,0001 (0,0003)],
    [\+ classe esperada e P(≥ 55) como entradas do meta-modelo], [0,5028], [−0,0003 (0,0003)],
    [\+ XGBoost ordinal com pesos equilibrados por classe], [0,5030], [−0,0003 (0,0009)],
    [\+ regressão logística ordinal (15 binários)], [0,5025], [−0,0005 (0,0022)],
    [\+ Random Forest ordinal], [0,5027], [−0,0006 (0,0010)],
    [\+ rede neuronal (MLP)], [0,5013], [−0,0016 (0,0030)],
    [\+ regressão logística e rede neuronal (MLP)], [0,5003], [−0,0027 (0,0039)],
    table.hline(),
  ),
  caption: [Variantes do Stacking (partições de afinação; diferença emparelhada para a referência).],
) <tab:experiencias>

Nenhuma variante traz uma melhoria relevante. Só a classe esperada como entrada do meta-modelo cumpre a regra dos dois erros-padrão, mas o ganho (+0,0003) é muito inferior à variação devida às partições do meta-modelo (0,002), pelo que se manteve o Stacking de referência. Isoladamente, a formulação ordinal também ajuda o modelo linear (a regressão logística passa de 0,437 para 0,457), mas essa informação já está contida no XGBoost ordinal. Estes resultados, juntamente com a superfície de afinação plana, indicam que o limite está na informação disponível nos dados e não na escolha do modelo.

== Submissões no Kaggle

O Stacking foi treinado com os 10 934 registos de treino e aplicado aos 3 655 de teste, e as previsões têm uma distribuição de classes próxima da do treino. A submissão obteve *0,52* de Macro F1 na classificação pública, um valor coerente com a validação cruzada (0,504). Como a classificação pública usa apenas cerca de 1 100 registos, as escolhas basearam-se sempre na validação cruzada.
