// Secção "Modelos" — introdução (incluída a seguir ao cabeçalho "= Modelos" do main.typ).
// Código: src/nb_modelos_afinacao.ipynb e src/funcoes_modelos.py.

Todos os modelos foram treinados sobre o conjunto preparado (@sec:preparacao) e avaliados com o mesmo protocolo, implementado nos notebooks de modelação (`nb_modelos_afinacao`, `nb_modelos_stacking`, `nb_modelos_experiencias` e `nb_submissao`).

*Validação.* Usou-se validação cruzada estratificada com 5 partições, que garante a presença das classes pequenas em todas as partições (a faixa 18-19 tem 169 registos depois da remoção), com três conjuntos de partições: as de *afinação* (semente 2026), onde se compararam os hiperparâmetros; as de *confirmação* (semente 7), usadas uma única vez, no fim, com a configuração já fixa; e as do *meta-modelo* (semente 99), para avaliar o Stacking. Os resultados finais (@sec:resultados) vêm das partições de confirmação, porque o melhor valor das partições de afinação é otimista. Todas as previsões são _out-of-fold_ e ficam guardadas, o que permite reutilizá-las no Stacking sem voltar a treinar. Como o desvio-padrão do Macro F1 entre partições ronda 0,005 a 0,01, as comparações são *emparelhadas* (mesmas partições), reportando a diferença média e o erro-padrão.

*Pontos de referência.* Com os hiperparâmetros por omissão, prever sempre a classe mais frequente dá um Macro F1 de 0,011, a árvore de decisão 0,372 (0,425 com poda), a regressão logística 0,434, a Random Forest 0,443 e o XGBoost 0,466. Estes valores são o ponto de partida da afinação.
