# DAA
Projeto de grupo realizado na UC de DAA
## Modelação

Os notebooks de modelação estão em `src/modelacao/` e leem os ficheiros produzidos pela preparação (`src/dataset_train_preparado.csv` e `src/dataset_test_preparado.csv`), sem os alterar.

| Notebook | Conteúdo |
|---|---|
| `M01_referencias_validacao` | esquema de validação e modelos de referência |
| `M02_random_forest` | afinação da Random Forest |
| `M03_xgboost` | afinação do XGBoost multiclasse |
| `M04_xgboost_ordinal` | XGBoost ordinal (15 classificadores binários) |
| `M05_stacking` | Stacking e regra de decisão |
| `M06_confirmacao_analise` | resultados nas partições de confirmação |
| `M07_experiencias` | experiências adicionais |
| `M08_submissao` | treino final e submissões para o Kaggle |

Para reproduzir: correr `nb_preparacao_dataset.ipynb` (se os CSV preparados não existirem) e depois M01 a M08, por ordem, a partir da pasta `src/modelacao/`. Requer `scikit-learn`, `xgboost`, `pandas`, `matplotlib` e `seaborn`. Mais detalhes em `src/modelacao/README_modelacao.md`.
