# Modelação — reorganização, diagnóstico e plano de experiências

Pasta: `DAA-main/src/modelacao/` · Responsável: modelação · Estado: 21/12/2026

Esta pasta reorganiza a modelação do `nb_modelos.ipynb` em notebooks curtos, um por tema (como nas PLs), e acrescenta um notebook de experiências.
**Não altera nada da exploração/preparação** nem os ficheiros de que o relatório depende: lê os CSV preparados e escreve só dentro de `modelacao/`.

---

## 1. Diagnóstico do estado atual

### O que está feito
| Parte | Onde | Resultado |
|---|---|---|
| Exploração | `nb_exploracao_dataset.ipynb`, `02_exploracao_dataset.pdf`, `tab/exp_tab`, `imgs/exp_imgs` | completa |
| Preparação | `nb_preparacao_dataset.ipynb`, `03_preparacao_dataset.pdf` | 236 colunas → 302 features; 28 registos removidos; preparação vale +0,03 de Macro F1 |
| Modelos | `nb_modelos.ipynb`, `04_modelos.pdf` | RF 0,470 · XGBoost 0,480 · XGBoost ordinal 0,502 · **Stacking 0,503** (CV de confirmação) |
| Análise crítica | `05_analise_critica.pdf` | teto realista estimado em 0,51–0,52 |
| Interpretabilidade e anomalias | `06_interpretacao_anomalias.pdf`, `anomalias_de_perfil.csv` | 177 anomalias de perfil, SHAP e permutação |
| Kaggle | `submissoes/submissao_stacking.csv` | 0,51 no leaderboard público |

### O que falta
1. **Código das Fases 6 e 7 não está no repositório.** As experiências do `05_analise_critica.pdf` (Stacking com 11 modelos, curva de aprendizagem por fração de dados, dois regimes <55/≥55) e toda a análise SHAP/permutação/anomalias do `06_interpretacao_anomalias.pdf` não têm notebook. O enunciado exige *"examples and indications that make it possible to reproduce all the steps taken and the results obtained"* — **é o maior risco da entrega**. As experiências da Fase 6 ficam reproduzidas no M07; a Fase 7 precisa de um notebook próprio (proposto como M09, ver §5).
2. **Relatório ≤ 20 páginas.** Os seis PDFs somam ~80 páginas; têm de ser condensados (responsabilidade partilhada).
3. **Instruções de execução e ambiente.** O `README.md` do repositório só tem o título; não há `requirements.txt` nem versões (o resultado do XGBoost depende da versão).
4. **Caminhos inconsistentes.** O `nb_modelos` escreve em `fase5_submissoes/`, `fase5_figuras/`, `fase5_tabelas/`, mas o repositório tem `submissoes/` e não tem as tabelas/figuras da Fase 5 (as figuras do `04_modelos.pdf` não são regeneráveis a partir do repositório tal como está).
5. **Escolha das 2 submissões finais no Kaggle** (fecha a 1/1/2027) e o email de avaliação por pares.

### Requisitos do enunciado → estado
| Requisito (enunciado) | Estado |
|---|---|
| Explorar, analisar e preparar o dataset | ✅ |
| Resultados de modelação e análise crítica | ✅ (`04`, `05`) |
| Feature engineering e fatores que caracterizam a idade biológica e as anomalias (interpretabilidade) | ✅ no PDF `06`, ❌ sem código |
| Kaggle: submissões e Macro F1 | ✅ 0,51 público |
| Relatório ≤ 20 págs.: objetivos, metodologia, dados, modelos e afinação, resultados, anomalias, recomendações | ⏳ por condensar |
| Reprodutibilidade de todos os passos | ⚠️ falta Fases 6–7, README e ambiente |
| Zip no e-learning até 2/1/2027 · apresentação 11–13/1/2027 (10 min) · avaliação por pares por email | ⏳ |

### Limitações do código de modelação atual (`nb_modelos.ipynb`)
| # | Limitação | Efeito | Tratamento nesta pasta |
|---|---|---|---|
| L1 | Um único notebook de 36 min; funções dependem de variáveis globais (`X`, `y`) | difícil iterar e testar uma ideia sem correr tudo | dividido em M01–M08 + módulo `daa_modelacao.py` |
| L2 | Sem cache: cada execução volta a treinar todos os modelos | experiências caras | `dm.oof_com_cache` guarda as previsões out-of-fold por modelo/partições |
| L3 | Sem registo único de métricas; resultados espalhados por CSV | difícil comparar e documentar no relatório | `resultados/registo_experiencias.csv` (uma linha por experiência) |
| L4 | Escolhas com base em diferenças menores do que o ruído (o próprio `04_modelos.pdf` admite) | risco de escolher ruído | comparações emparelhadas com erro-padrão + regra de decisão explícita (M07) |
| L5 | Preparação ajustada no treino completo (medianas, limites, seleção por informação mútua com o alvo) e 28 registos removidos com base na idade | CV ligeiramente otimista vs Kaggle | **não corrigível sem mexer na preparação** → documentar como limitação |
| L6 | `StackingClassifier.fit` não recebe `sample_weight`; `XGBOrdinal.fit` não aceita pesos | se a afinação escolher pesos para o XGBoost, o modelo dentro do Stacking fica diferente do avaliado | hoje sem efeito (pesos = nenhum); aviso no M08; `OrdinalGenerico` aceita pesos |
| L7 | Número de iterações escolhido com paragem antecipada em 80 % dos dados e reutilizado com 100 % | ligeiramente conservador | mantido (documentado) |
| L8 | Na confirmação muda a semente das partições **e** dos modelos | mistura duas fontes de variação | mantido para reproduzir os números; E1 mede o ruído das partições |
| L9 | Técnicas fora dos slides: decomposição ordinal, `ParameterSampler` (procura aleatória), paragem antecipada no XGBoost, Spearman e informação mútua (preparação) | o professor pode perguntar | M02 acrescenta `GridSearchCV` (PL5) opcional; cada notebook indica a matéria das aulas usada |
| L10 | `dp_macro_f1_particoes` usa `np.std` (ddof=0) e as comparações usam ddof=1 | inconsistência menor | mantido para reproduzir os números |

---

## 2. O que NÃO deve ser modificado

| Ficheiro / pasta | Porquê |
|---|---|
| `src/nb_exploracao_dataset.ipynb`, `src/nb_preparacao_dataset.ipynb` | parte do colega; base do relatório |
| `src/dataset_train_preparado.csv`, `src/dataset_test_preparado.csv` | saída da preparação; definem as partições (impressão digital verificada em `dm.particoes`) |
| `src/dicionario_features_preparadas.csv`, `docs/inventario_features.csv` | dicionário usado no relatório |
| `src/tab/exp_tab/`, `src/imgs/exp_imgs/` | tabelas e figuras da exploração |
| `src/datasets/` | dados originais do Kaggle |
| `src/anomalias_de_perfil.csv` | saída da Fase 7 usada no relatório |
| `src/submissoes/*.csv` | submissões já enviadas ao Kaggle (o M08 só as **lê** para comparar) |
| `src/nb_modelos.ipynb` | fica como versão de referência dos números do `04_modelos.pdf` |
| `*.pdf` na raiz | documentos das fases |

Regras: transformações extra de features só **em cópia, dentro da modelação** (ex.: `features_modelacao()` no M07); novas saídas só dentro de `src/modelacao/`.

---

## 3. Estrutura proposta

```
src/
├── dataset_train_preparado.csv        (só leitura)
├── dataset_test_preparado.csv         (só leitura)
├── nb_modelos.ipynb                   (referência, não alterado)
├── submissoes/                        (só leitura)
└── modelacao/
    ├── README_modelacao.md            este documento
    ├── daa_modelacao.py               módulo partilhado (config, partições, métricas, cache, registo, modelos ordinais)
    ├── M01_referencias_validacao.ipynb  Problem Definition, validação, modelos de referência (Dummy, DT, LR, RF, XGB)
    ├── M02_random_forest.ipynb          procura OOB + nº de árvores (+ GridSearchCV opcional, PL5)
    ├── M03_xgboost.ipynb                afinação por etapas + curvas de aprendizagem
    ├── M04_xgboost_ordinal.ipynb        15 binários "faixa > k" + comparação com o multiclasse
    ├── M05_stacking.ipynb               variantes do meta-modelo + regra de decisão
    ├── M06_confirmacao_analise.ipynb    partições novas, F1 por faixa, matriz de confusão, sobreajustamento
    ├── M07_experiencias.ipynb           plano de experiências E1–E8 com regra de decisão
    ├── M08_submissao.ipynb              treino final e ficheiros para o Kaggle (único que escreve submissões)
    ├── cache/                           previsões out-of-fold (.npy) — pode apagar-se para refazer tudo
    ├── resultados/                      registo_experiencias.csv, config_modelos.json, tabelas M0x_*.csv
    ├── figuras/                         figuras M0x_*.png para o relatório
    └── submissoes/                      sub_M08_*.csv
```

Cada notebook segue o formato das PLs: título "Dados e Aprendizagem Automática 26/27", o ciclo de ML dos slides (*Problem Definition → … → Performance Monitoring*) com as etapas tratadas a negrito, imports no início, secções *Data Ingestion / Data Segregation / Model Training / Candidate Model Evaluation*, `random_state` fixo, comentário no topo de cada célula de código e conclusões no fim.

**Ordem e dependências.** Os notebooks passam informação por `resultados/config_modelos.json` e pela cache, mas cada um corre sozinho: se faltar uma configuração usa a da Fase 5, se faltar uma previsão treina-a.

| Notebook | Depende de | Tempo aprox. (4 núcleos) |
|---|---|---|
| M01 | — | 2–4 min |
| M02 | — | 5–8 min (+10 com GridSearchCV) |
| M03 | — | 12–15 min |
| M04 | M03 (cache) | 6–8 min |
| M05 | M02–M04 (cache) | 3–4 min |
| M06 | M05 (config) | 6–8 min |
| M07 | M02–M06 (cache) | 10–40 min conforme as experiências ligadas |
| M08 | config | 4–6 min |

**Verificação de reprodutibilidade.** `dm.particoes` confirma que as partições são as mesmas do `nb_modelos` e `dm.verificar_referencia` compara cada Macro F1 com o valor do `nb_modelos` (ex.: RF por omissão 0,4428 — já confirmado). O M08 indica a % de registos em que as novas submissões coincidem com as de `src/submissoes/`.

**Verificação já feita (21/12).** Todos os notebooks foram executados de ponta a ponta num ambiente de teste com um XGBoost *simulado* (sem o pacote real), só para apanhar erros. As partes que não usam XGBoost reproduzem o `nb_modelos` **exatamente**: partições iguais (impressão digital), RF por omissão 0,4428, RF afinada 0,4697 com a mesma combinação escolhida, RF na confirmação 0,4696, e a `sub_M08_random_forest.csv` coincide em 100 % com `submissoes/submissao_random_forest.csv`. Os valores com XGBoost só são válidos depois de correr no vosso ambiente.

Valores reais (sem XGBoost) já medidos nas partições de afinação: árvore de decisão 0,372 · árvore com poda 0,425 · regressão logística 0,434 (0,438 com `C=0.1` e pesos equilibrados) · MLP 0,419 · **regressão logística ordinal 0,458** · Random Forest ordinal 0,465. A versão ordinal também ajuda o modelo linear (+0,02), o que torna a E3 a experiência mais promissora.

**Proposta M09 (por fazer, em acordo com o colega):** `M09_interpretabilidade_anomalias.ipynb` para tornar reproduzível a Fase 7 — permutação por famílias de variáveis e SHAP sobre o XGBoost ordinal (PL7), os três modelos (completo / perfil / saúde) e a lista de anomalias a partir de `resultados/previsoes_oof_confirmacao.csv` (gerado pelo M06). Deve escrever para `modelacao/` e não substituir o `anomalias_de_perfil.csv` original.

---

## 4. Plano de experimentação (por impacto ÷ esforço)

Ponto de partida: Stacking 0,503 ± 0,007; a Fase 6 estima o teto em 0,51–0,52. **Ganhos esperados são de milésimas**, por isso o mais importante é medir bem.
Regra de adoção (M07): ganho emparelhado > max(2 erros-padrão, ruído da E1), escolhido nas partições de afinação e confirmado **uma vez** nas de confirmação.

| Prioridade | Experiência (M07) | Esforço | Ganho esperado | Evidência | Matéria |
|---|---|---|---|---|---|
| 0 | Infraestrutura: cache, registo, comparação emparelhada | feito | — (evita escolher ruído) | `04`/`05`: diferenças < ruído | PL2 |
| 1 | **E1** ruído: mesmo Stacking com 6 partições meta | muito baixo | 0 (define o limiar) | `05`: a semente move 0,004 | PL2 |
| 2 | **E4** meta-features ordinais (classe esperada, P(≥55)) | muito baixo | 0 a +0,005 (hipótese) | o meta-modelo não conhece a ordem | Aula 5 |
| 3 | **E2** bases de outra família: regressão logística, MLP | baixo | +0,003 (medido na Fase 6, dentro do ruído) | bases atuais concordam 68–73 % | PL4, PL8 |
| 4 | **E3** ordinais com outros algoritmos: RF ordinal, LR ordinal | baixo–médio | +0,002 a +0,006 (hipótese) | ordinal foi o maior ganho (+0,022) | Aula 5, Aula 3 |
| 5 | **E5** XGBoost ordinal com pesos por classe | baixo | ±0,005; alvo 18-19 e 85+ | ORD prevê 18-19 em 1,0 % (real 1,5 %) | PL8 (pesos) |
| 6 | **E6** regressão sobre o índice da faixa como meta-feature | baixo | pequeno (hipótese) | informação ordinal contínua | Aula 3 |
| 7 | **E7** features de interação só na modelação | médio | até +0,01 (hipótese otimista da Fase 6) | 41 features deram +0,018, as óbvias já existem | PL5 |
| 8 | **E8** média de 3 sementes do ORD | médio | 0 em CV; menos variância no Kaggle | `05`: 0,500 vs 0,500 | Aula 5 |
| — | Não recomendado: procura de hiperparâmetros mais ampla, fatores por classe na decisão, pseudo-rótulos, modelos separados <55/≥55 | alto/médio | ≈ 0 (medido) | `04` §6, `05` Tab. 2 | — |
| — | Preparação dentro de um `Pipeline` por partição | médio | 0 (estimativa mais honesta) | L5 | fora do âmbito (mexe na preparação) |

Estratégia de validação/afinação: escolher nas partições de afinação (2026), confirmar uma vez nas de confirmação (7), meta-modelo nas partições 99; reportar sempre média ± desvio-padrão e diferença emparelhada ± erro-padrão; o leaderboard público (~1 100 registos) não serve para escolher.

---

## 5. Como correr
1. Ambiente das aulas (`conda`, Python 3.14) com `scikit-learn`, `xgboost`, `pandas`, `matplotlib`, `seaborn`.
2. Abrir a pasta `src/modelacao/` no Jupyter e correr M01 → M08 por ordem (Restart & Run All em cada um).
3. Para refazer tudo do zero, apagar `cache/` e `resultados/config_modelos.json`.
