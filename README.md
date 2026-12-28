# DAA (Dados e Aprendizagem Automática) (Português)
Projeto de grupo desenvolvido no âmbito da unidade curricular de Dados e Aprendizagem Automática. O projeto consiste na previsão da faixa etária de cada pessoa (16 classes, dos 15-17 aos 85+ anos) a partir das respostas ao Inquérito Nacional de Saúde 2019, numa competição _Kaggle_ avaliada pelo _Macro F1_.

O trabalho inclui a exploração e a preparação do _dataset_ e a afinação de modelos de Machine Learning. Inclui também a deteção de anomalias de perfil, isto é, pessoas cujo perfil socioeconómico ou de saúde corresponde a uma idade muito diferente da declarada. Todo o trabalho é feito em _notebooks_ de _Python_.

Pode consultar o [enunciado](./docs/assignment.pdf) e o [relatório](./docs/report.pdf) do projeto.

## Membros do grupo
- [Daydream127](https://github.com/Daydream127)
- [RodrigoCancelinha](https://github.com/RodrigoCancelinha)
- [tiagofigueiredo7](https://github.com/tiagofigueiredo7)

>[!Warning]
>**Dependências:** Para correr o projeto é necessário ter o _Python_ 3.14 e as bibliotecas indicadas no ficheiro `requirements.txt`.

## Setup
Depois de fazer clone do repositório, é necessário criar um ambiente virtual de _Python_ e instalar as dependências.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Em alternativa, com _conda_:

```bash
conda create -n daa -c conda-forge python=3.14 --file requirements.txt
conda activate daa
```

>[!Note]
>Os resultados foram obtidos com o `xgboost` 3.4.2, que só existe no _conda-forge_. Com `pip` é instalado o 3.4.1, pelo que os resultados do _XGBoost_ podem variar ligeiramente (o mesmo acontece noutro sistema operativo).

## Run
Os _notebooks_ estão na pasta `src/` e devem ser corridos a partir dessa pasta, do início ao fim, pela seguinte ordem:

1. `nb_exploracao_dataset`: exploração do _dataset_ original;
2. `nb_preparacao_dataset`: preparação dos dados e criação dos _datasets_ preparados (`src/datasets/`);
3. `nb_modelos_afinacao`: modelos de referência e afinação da _Random Forest_, do _XGBoost_ e do _XGBoost_ ordinal;
4. `nb_modelos_stacking`: _Stacking_, regra de decisão e avaliação final nas partições de confirmação;
5. `nb_modelos_experiencias`: variantes do _Stacking_ testadas para tentar melhorar o resultado;
6. `nb_submissao`: treino final e ficheiros de submissão para o _Kaggle_ (`src/submissoes/`);
7. `nb_anomalias_perfil`: deteção, explicação e caracterização das anomalias de perfil.

>[!Tip]
>Os _datasets_ preparados já se encontram no repositório, por isso a modelação pode começar no passo 3. Os passos 5, 6 e 7 dependem do passo 4. As previsões intermédias ficam guardadas em `src/cache_modelos/`, que é criada ao correr os _notebooks_ e evita a repetição de cálculos.

# DAA (Data and Machine Learning) (English)
Group project developed within the scope of the Data and Machine Learning course (_Dados e Aprendizagem Automática_). The project consists of predicting each person's age group (16 classes, from 15-17 to 85+) from their answers to the Portuguese National Health Survey 2019, in a _Kaggle_ competition scored by _Macro F1_.

The work covers the exploration and preparation of the dataset, the tuning of a _Random Forest_, an _XGBoost_ and an ordinal _XGBoost_, and their combination in a _Stacking_ ensemble. It also covers the detection of profile anomalies, that is, people whose socioeconomic or health profile matches an age very different from the one they reported. All the work is done in _Python_ notebooks.

You can consult the [project assignment](./docs/assignment.pdf) and the [project report](./docs/report.pdf).

## Group members
- [Daydream127](https://github.com/Daydream127)
- [RodrigoCancelinha](https://github.com/RodrigoCancelinha)
- [tiagofigueiredo7](https://github.com/tiagofigueiredo7)

>[!Warning]
>**Dependencies:** To run the project it is necessary to have _Python_ 3.14 and the libraries listed in the `requirements.txt` file.

## Setup
After cloning the repository, it is necessary to create a _Python_ virtual environment and install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Alternatively, with _conda_:

```bash
conda create -n daa -c conda-forge python=3.14 --file requirements.txt
conda activate daa
```

>[!Note]
>The results were obtained with `xgboost` 3.4.2, which is only available on _conda-forge_. `pip` installs 3.4.1, so the _XGBoost_ results may differ slightly (as they may on another operating system).

## Run
The notebooks are in the `src/` folder and must be run from that folder, from top to bottom, in the following order:

1. `nb_exploracao_dataset`: exploration of the original dataset;
2. `nb_preparacao_dataset`: data preparation and creation of the prepared datasets (`src/datasets/`);
3. `nb_modelos_afinacao`: baseline models and tuning of the _Random Forest_, the _XGBoost_ and the ordinal _XGBoost_;
4. `nb_modelos_stacking`: _Stacking_, decision rule and final evaluation on the confirmation folds;
5. `nb_modelos_experiencias`: _Stacking_ variants tested to try to improve the result;
6. `nb_submissao`: final training and _Kaggle_ submission files (`src/submissoes/`);
7. `nb_anomalias_perfil`: detection, explanation and characterisation of profile anomalies.

>[!Tip]
>The prepared datasets are already in the repository, so modelling can start at step 3. Steps 5, 6 and 7 depend on step 4. Intermediate predictions are saved in `src/cache_modelos/`, which is created when the notebooks run and avoids repeating computations.
