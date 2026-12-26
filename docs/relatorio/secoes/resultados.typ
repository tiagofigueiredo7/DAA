// Secção "Resultados e comparação de modelos" (incluída a seguir ao cabeçalho respetivo).
// Código: src/nb_modelos_stacking.ipynb, src/nb_modelos_experiencias.ipynb e src/nb_submissao.ipynb.

== Desempenho nas partições de confirmação <sec:resultados>

A @tab:confirmacao apresenta os quatro modelos nas partições de confirmação, que não foram usadas em nenhuma escolha. O Stacking e o XGBoost ordinal são os melhores. A diferença entre eles (+0,006, melhor em 3 das 5 partições) é menor do que o desvio-padrão entre partições (0,010 a 0,015), pelo que estão, na prática, empatados; o Stacking distingue-se pelas probabilidades mais bem calibradas (perda logarítmica de 1,15 contra 1,27). Ambos ficam claramente acima do XGBoost multiclasse e da Random Forest.

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.hline(),
    table.header([*Modelo*], [*Macro F1*], [*Desvio-padrão*], [*Exatidão*], [*Perda log.*], [*Até 1 faixa*]),
    table.hline(stroke: 0.5pt),
    [Random Forest], [0,470], [0,004], [0,481], [1,237], [84,5%],
    [XGBoost multiclasse], [0,481], [0,010], [0,489], [1,169], [86,1%],
    [XGBoost ordinal], [0,496], [0,010], [0,500], [1,275], [88,4%],
    [*Stacking*], [*0,501*], [0,015], [0,502], [1,150], [88,7%],
    table.hline(),
  ),
  caption: [Resultados nas partições de confirmação (validação cruzada estratificada, 5 partições). "Até 1 faixa": previsões na faixa certa ou numa vizinha.],
) <tab:confirmacao>

== Resultados por faixa etária e distância dos erros

A @fig:f1classe mostra o F1 de cada faixa. As faixas bem previstas são as delimitadas por transições de vida registadas no questionário: 15-17 anos (F1 de 0,86 no Stacking), 50-54 e 55-59 (0,66 e 0,69), separadas pelo filtro dos 55 anos, e 60-64 (0,65), próxima da reforma. As piores estão no interior dos blocos que a exploração já tinha identificado como difíceis: 75-79 (0,30), 30-34 (0,32), 80-84 (0,35) e 40-44 (0,39). O modelo ordinal ganha sobretudo nas faixas centrais (por exemplo, 25-29 passa de 0,39 para 0,43 e 30-34 de 0,28 para 0,32 em relação ao multiclasse), e o Stacking, graças aos pesos equilibrados, é o melhor nas duas classes extremas pequenas, 18-19 (0,46) e 85+ (0,52).

#figure(
  image("../src/imgs/mod_imgs/f1_por_classe.png", width: 100%),
  caption: [F1 de cada faixa etária para os quatro modelos (partições de confirmação).],
) <fig:f1classe>

A matriz de confusão do Stacking (@fig:confusao) tem dois blocos sem qualquer troca entre eles: nenhuma das 10 934 previsões atravessa a fronteira dos 55 anos, efeito direto das perguntas só feitas a partir dessa idade. Dentro de cada bloco os erros formam uma faixa em torno da diagonal: 50,2% das previsões são exatas, 38,5% erram por uma faixa e apenas 2,6% erram por três ou mais. O erro médio é de 0,65 faixas, cerca de três anos. O Macro F1 trata um erro de uma faixa como um erro de dez e, por isso, subestima a qualidade prática dos modelos.

#figure(
  image("../src/imgs/mod_imgs/matriz_confusao.png", width: 60%),
  caption: [Matriz de confusão do Stacking, em percentagem por linha (partições de confirmação).],
) <fig:confusao>

Todos os modelos sobreajustam o treino: o Macro F1 nos registos de treino é de 0,98 na Random Forest, 0,91 no XGBoost multiclasse e 0,80 no XGBoost ordinal, contra 0,47 a 0,51 na validação. As tentativas de regularizar mais (árvores menos profundas, `gamma`, mais registos por folha) não melhoraram a validação: o que falta não é regularização, mas informação que distinga faixas vizinhas.

== Experiências para melhorar o Stacking

Foram testadas variantes do Stacking com modelos de outras famílias dadas nas aulas e com mais informação sobre a ordem das classes (@tab:experiencias). Cada variante foi comparada com o Stacking escolhido, nas mesmas partições, e só seria adotada se o ganho superasse duas vezes o erro-padrão da diferença. Avaliar o mesmo Stacking com seis conjuntos diferentes de partições do meta-modelo dá um desvio-padrão de apenas 0,002, pelo que esta medida não capta toda a variabilidade (por exemplo, a das partições das bases); na prática, a regra usada é a dos dois erros-padrão.

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    table.hline(),
    table.header([*Variante (bases RF + XGB + ORD e ...)*], [*Macro F1*], [*Diferença (erro-padrão)*]),
    table.hline(stroke: 0.5pt),
    [Stacking de referência], [0,504], [—],
    [\+ XGBoost ordinal com pesos equilibrados por classe], [0,504], [+0,000 (0,002)],
    [\+ classe esperada como entrada do meta-modelo], [0,504], [+0,000 (0,000)],
    [\+ regressão (XGBoost) sobre o índice da faixa], [0,504], [−0,000 (0,000)],
    [\+ classe esperada e P(≥ 55) como entradas do meta-modelo], [0,504], [−0,000 (0,001)],
    [\+ regressão logística ordinal e Random Forest ordinal], [0,504], [−0,000 (0,002)],
    [\+ regressão logística ordinal (15 binários)], [0,504], [−0,000 (0,003)],
    [XGBoost ordinal com pesos em vez do ordinal], [0,503], [−0,001 (0,003)],
    [\+ regressão logística], [0,501], [−0,003 (0,001)],
    [\+ regressão logística e rede neuronal (MLP)], [0,500], [−0,004 (0,003)],
    [\+ Random Forest ordinal], [0,500], [−0,004 (0,003)],
    [\+ rede neuronal (MLP)], [0,500], [−0,004 (0,003)],
    table.hline(),
  ),
  caption: [Variantes do Stacking (partições de afinação; diferença emparelhada para a referência).],
) <tab:experiencias>

Nenhuma variante melhora o Stacking. Isoladamente, a formulação ordinal também ajuda o modelo linear (a regressão logística passa de 0,437 para 0,458), mas essa informação já está contida no XGBoost ordinal. Estes resultados, juntamente com a superfície de afinação plana, indicam que o limite está na informação disponível nos dados e não na escolha do modelo.

== Submissões no Kaggle

O Stacking foi treinado com os 10 934 registos de treino e aplicado aos 3 655 de teste, e as previsões têm uma distribuição de classes próxima da do treino. A submissão obteve *0,51* de Macro F1 na classificação pública, um valor coerente com a validação cruzada (0,501). Como a classificação pública usa apenas cerca de 1 100 registos, as escolhas basearam-se sempre na validação cruzada.
