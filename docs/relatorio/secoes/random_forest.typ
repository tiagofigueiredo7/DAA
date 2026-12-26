// Subsecção "Random Forest" (incluída a seguir a "== Random Forest").
// Código: src/nb_modelos_afinacao.ipynb.

A Random Forest combina árvores de decisão treinadas em amostras _bootstrap_, sorteando em cada corte um subconjunto das features @breiman2001rf. Como cada árvore deixa de fora cerca de um terço dos registos, o erro _out-of-bag_ permite avaliá-la sem validação cruzada; foi com ele que se compararam 24 combinações sorteadas de `max_features` (√n a 25%), `min_samples_leaf` (1 a 5), `max_depth` (sem limite, 14 a 24), `max_samples` (60% a 100%), `criterion` e `class_weight`, com 200 árvores cada.

O hiperparâmetro com mais efeito é `max_features` (@fig:rf): com 302 features, muitas delas binárias e pouco informativas, sortear poucas por corte (o valor por omissão, cerca de 17) produz cortes fracos. As três melhores combinações usam pesos equilibrados por classe, coerentes com uma métrica que dá o mesmo peso a todas as faixas, e limitar a profundidade não ajudou. A configuração escolhida (25% das features, 2 registos por folha, sem limite de profundidade, 60% dos registos por árvore, Gini, pesos equilibrados e 500 árvores, número a partir do qual o erro _out-of-bag_ estabiliza) obtém 0,470, contra 0,443 com os valores por omissão.

#figure(
  image("../src/imgs/mod_imgs/rf_procura.png", width: 100%),
  caption: [Macro F1 _out-of-bag_ das 24 combinações, agrupadas pelo valor de cada hiperparâmetro (o traço marca a média do grupo).],
) <fig:rf>
