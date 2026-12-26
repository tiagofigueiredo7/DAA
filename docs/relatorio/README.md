# Alterações ao relatório

O relatório está no Typst. Esta pasta tem as secções alteradas, prontas a copiar para lá. Os ficheiros `random_forest.typ` e `modelos.typ` não mudaram.

Para ver exatamente o que mudou em cada secção, comparar com o commit "Guardar as secções do relatório como estão no Typst".

## Como passar para o Typst

1. Substituir em `secoes/`: `xgboost.typ`, `xgboost_ordinal.typ`, `stacking.typ`, `resultados.typ` e `conclusao.typ`.
2. Acrescentar `secoes/anomalias.typ` e, no `main.typ`, por baixo de `= Anomalias de perfil`, a linha `#include "secoes/anomalias.typ"`.
3. Copiar as duas entradas de `refs_anomalias.bib` para o fim do `refs.bib`.
4. Carregar as figuras de `src/imgs/anom_imgs/` (pasta nova) e substituir `matriz_confusao.png`, `f1_por_classe.png` e `rf_procura.png` pelas de `src/imgs/mod_imgs/`.

## O que mudou na modelação

O texto tinha sido escrito com os resultados anteriores ao commit "Resultados da submissão de 0.52". Os números passaram para os valores atuais de `src/tab/mod_tab`. Além dos números, mudaram estas afirmações:

| Secção | Antes | Agora |
|---|---|---|
| `xgboost.typ` | os pesos por classe foram a única etapa com ganho visível | nenhuma etapa trouxe um ganho claro; a configuração escolhida não usa pesos |
| `xgboost_ordinal.typ`, `conclusao.typ` | o ganho do modelo ordinal iguala o de toda a afinação do XGBoost | o ganho do modelo ordinal (0,020) é maior do que o da afinação (0,013) |
| `stacking.typ` | o ajuste da regra de decisão é negativo nos dois XGBoost | é praticamente nulo nos dois |
| `resultados.typ` | nenhuma variante melhora o Stacking | uma cumpre a regra dos dois erros-padrão, mas com um ganho irrelevante (+0,0003) |

A tabela das variantes do Stacking passou a ter quatro casas decimais, porque com três quase todas as diferenças apareciam como zero.

## A confirmar

O valor de 0,52 no Kaggle (em `resultados.typ` e `conclusao.typ`) vem da mensagem do commit `57b5cda`. Confirmar na página da competição.
