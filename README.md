# DAA
Projeto de grupo realizado na UC de DAA

## Como reproduzir

Os notebooks estão em `src/` e devem ser corridos a partir dessa pasta, por esta ordem:

| Notebook | Conteúdo |
|---|---|
| `nb_exploracao_dataset` | exploração do dataset |
| `nb_preparacao_dataset` | preparação; gera `datasets/dataset_train_preparado.csv` e `datasets/dataset_test_preparado.csv` |
| `nb_modelos_afinacao` | modelos de referência e afinação da Random Forest, do XGBoost e do XGBoost ordinal |
| `nb_modelos_stacking` | Stacking, regra de decisão e avaliação final nas partições de confirmação |
| `nb_modelos_experiencias` | variantes do Stacking testadas para tentar melhorar o resultado |
| `nb_submissao` | treino final e ficheiros de submissão para o Kaggle |
| `nb_anomalias_perfil` | deteção, explicação e caracterização das anomalias de perfil; usa `previsoes_oof_stacking.csv`, gerado pelo `nb_modelos_stacking` |

Os notebooks de modelação usam as funções de `src/funcoes_modelos.py`. A configuração escolhida na afinação fica em `src/tab/mod_tab/config_modelos.json` e as previsões intermédias em `src/cache_modelos/` (não incluída no repositório; é recriada ao correr os notebooks).

Os notebooks foram corridos com Python 3.14. As versões das bibliotecas estão em `requirements.txt` (`pip install -r requirements.txt`). Os resultados do XGBoost podem mudar ligeiramente com outra versão.

## Estrutura de `src/`

| Pasta | Conteúdo |
|---|---|
| `datasets/` | dados originais e preparados |
| `tab/exp_tab`, `tab/prep_tab`, `tab/mod_tab`, `tab/anom_tab` | tabelas da exploração, da preparação, da modelação e das anomalias |
| `imgs/exp_imgs`, `imgs/mod_imgs`, `imgs/anom_imgs` | figuras da exploração, da modelação e das anomalias |
| `submissoes/` | ficheiros de submissão para o Kaggle |
