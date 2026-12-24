"""
Funções usadas pelos notebooks de modelação (nb_modelos_afinacao, nb_modelos_stacking,
nb_modelos_experiencias e nb_submissao).

Lê os datasets preparados em ./datasets e escreve tabelas em ./tab/mod_tab, figuras em ./imgs/mod_imgs
e submissões em ./submissoes. As previsões out-of-fold de cada modelo são guardadas em ./cache_modelos
para não ser preciso voltar a treinar os modelos nos notebooks seguintes.
"""

import os
import json
import hashlib
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------------------------
# Constantes e pastas
# ---------------------------------------------------------------------------------------------
SEED = 2026        # partições de afinação e semente dos modelos
SEED_CONF = 7      # partições de confirmação (usadas uma única vez, no fim)
SEED_META = 99     # partições usadas para avaliar o meta-modelo do Stacking
N_JOBS = -1

ALVO = "AGE_RANGE"
N_CLASSES = 16
FAIXAS = ["15-17", "18-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
          "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-84", "85+"]

PASTA_SRC = os.path.dirname(os.path.abspath(__file__))
PASTA_DADOS = os.path.join(PASTA_SRC, "datasets")
PASTA_TAB = os.path.join(PASTA_SRC, "tab", "mod_tab")
PASTA_FIG = os.path.join(PASTA_SRC, "imgs", "mod_imgs")
PASTA_SUB = os.path.join(PASTA_SRC, "submissoes")
PASTA_CACHE = os.path.join(PASTA_SRC, "cache_modelos")
for _p in (PASTA_TAB, PASTA_FIG, PASTA_SUB, PASTA_CACHE):
    os.makedirs(_p, exist_ok=True)
FICHEIRO_CONFIG = os.path.join(PASTA_TAB, "config_modelos.json")

# Estilo das figuras (o mesmo dos notebooks de exploração e preparação)
AZUL, LARANJA, TINTA, CINZA = "#2a78d6", "#eb6834", "#1f2933", "#6b7280"
CMAP_SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f7fb", "#9fc3e6", "#2a78d6", "#143a66"])
plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.edgecolor": "#d1d5db", "axes.labelcolor": CINZA, "text.color": TINTA,
                     "xtick.color": CINZA, "ytick.color": TINTA, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.7, "axes.axisbelow": True})
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)


def guardar(nome):
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_FIG, nome + ".png"), bbox_inches="tight")
    plt.show()


def guardar_tabela(df, nome, index=True):
    df.to_csv(os.path.join(PASTA_TAB, nome + ".csv"), index=index, encoding="utf-8-sig")


# ---------------------------------------------------------------------------------------------
# Dados, partições e métricas
# ---------------------------------------------------------------------------------------------
def carregar_dados():
    treino = pd.read_csv(os.path.join(PASTA_DADOS, "dataset_train_preparado.csv"))
    teste = pd.read_csv(os.path.join(PASTA_DADOS, "dataset_test_preparado.csv"))
    features = [c for c in treino.columns if c not in ("PID", ALVO)]
    assert features == [c for c in teste.columns if c != "PID"], "treino e teste com features diferentes"
    print("Treino:", treino[features].shape, "| Teste:", teste[features].shape)
    return {"features": features, "X": treino[features].values.astype(np.float32), "y": treino[ALVO].values,
            "X_teste": teste[features].values.astype(np.float32), "pid_treino": treino["PID"].values, "pid_teste": teste["PID"].values}


def particoes(X, y, semente):
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=semente).split(X, y))


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def metricas(y_true, proba, parts=None):
    pred = proba.argmax(axis=1)
    r = {"macro_f1": macro_f1(y_true, pred), "exatidao": accuracy_score(y_true, pred),
         "log_loss": log_loss(y_true, proba, labels=range(N_CLASSES)),
         "erro_medio_classes": np.abs(pred - y_true).mean(), "pct_ate_1_classe": (np.abs(pred - y_true) <= 1).mean() * 100}
    if parts is not None:
        r["dp_macro_f1_particoes"] = np.std([macro_f1(y_true[va], pred[va]) for _, va in parts], ddof=1)
    return r


def f1_por_particao(y_true, proba, parts):
    pred = proba.argmax(axis=1)
    return np.array([macro_f1(y_true[va], pred[va]) for _, va in parts])


def comparar_emparelhado(y_true, proba_a, proba_b, parts):
    """Diferença de Macro F1 (A - B) nas mesmas partições, com erro-padrão e nº de partições em que A é melhor."""
    d = f1_por_particao(y_true, proba_a, parts) - f1_por_particao(y_true, proba_b, parts)
    return {"diferenca_media": d.mean(), "erro_padrao": d.std(ddof=1) / np.sqrt(len(d)), "n_particoes_melhor": int((d > 0).sum())}


# ---------------------------------------------------------------------------------------------
# Previsões out-of-fold (com cache em disco)
# ---------------------------------------------------------------------------------------------
def previsoes_cv(modelo, X, y, parts):
    """Cada registo é previsto por um modelo treinado nas outras 4 partições."""
    oof = np.zeros((len(y), N_CLASSES))
    for tr, va in parts:
        oof[va] = clone(modelo).fit(X[tr], y[tr]).predict_proba(X[va])
    return oof


def _assinatura(modelo, nome_parts):
    params = {k: repr(v) for k, v in sorted(modelo.get_params(deep=True).items())}
    return hashlib.md5((type(modelo).__name__ + json.dumps(params) + nome_parts).encode()).hexdigest()


def oof_com_cache(nome, modelo, X, y, parts, nome_parts):
    """Como previsoes_cv, mas guarda o resultado; se o mesmo modelo já foi treinado nas mesmas partições, lê do disco."""
    f_npy = os.path.join(PASTA_CACHE, f"{nome}__{nome_parts}.npy")
    f_txt = os.path.join(PASTA_CACHE, f"{nome}__{nome_parts}.txt")
    assin = _assinatura(modelo, nome_parts)
    if os.path.exists(f_npy) and os.path.exists(f_txt) and open(f_txt).read() == assin:
        return np.load(f_npy)
    oof = previsoes_cv(modelo, X, y, parts)
    np.save(f_npy, oof)
    open(f_txt, "w").write(assin)
    return oof


def guardar_oof(nome, nome_parts, oof):
    np.save(os.path.join(PASTA_CACHE, f"{nome}__{nome_parts}.npy"), oof)


def ler_oof(nome, nome_parts):
    return np.load(os.path.join(PASTA_CACHE, f"{nome}__{nome_parts}.npy"))


# ---------------------------------------------------------------------------------------------
# Configuração escolhida (gravada pelos notebooks de afinação e lida pelos seguintes)
# ---------------------------------------------------------------------------------------------
def ler_config():
    if not os.path.exists(FICHEIRO_CONFIG):
        raise FileNotFoundError("Falta tab/mod_tab/config_modelos.json: correr primeiro nb_modelos_afinacao.ipynb")
    with open(FICHEIRO_CONFIG, encoding="utf-8") as f:
        return json.load(f)


def gravar_config(chave, valor):
    cfg = json.load(open(FICHEIRO_CONFIG, encoding="utf-8")) if os.path.exists(FICHEIRO_CONFIG) else {}
    cfg[chave] = valor
    json.dump(cfg, open(FICHEIRO_CONFIG, "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)


def pesos_por_nome(nome, y):
    """sample_weight: 'nenhum', 'equilibrado' (inverso da frequência da classe) ou 'raiz quadrada' (raiz desse peso)."""
    if nome in (None, "nenhum"):
        return None
    w = compute_sample_weight("balanced", y)
    return w if nome == "equilibrado" else np.sqrt(w)


class ComPesos(ClassifierMixin, BaseEstimator):
    """Aplica os pesos por classe dentro do fit. Necessário porque o StackingClassifier não passa sample_weight às bases."""

    def __init__(self, estimador=None, pesos="nenhum"):
        self.estimador = estimador
        self.pesos = pesos

    def fit(self, X, y):
        self.modelo_ = clone(self.estimador).fit(X, y, sample_weight=pesos_por_nome(self.pesos, y))
        self.classes_ = self.modelo_.classes_
        return self

    def predict_proba(self, X):
        return self.modelo_.predict_proba(X)

    def predict(self, X):
        return self.modelo_.predict(X)


def criar_rf(cfg, semente=SEED):
    from sklearn.ensemble import RandomForestClassifier
    c = cfg["random_forest"]
    return RandomForestClassifier(n_estimators=c["n_estimators"], n_jobs=N_JOBS, random_state=semente, **c["params"])


def criar_xgb(cfg, semente=SEED):
    from xgboost import XGBClassifier
    c = cfg["xgboost"]
    xgb = XGBClassifier(n_estimators=c["n_estimators"], objective="multi:softprob", tree_method="hist",
                        n_jobs=N_JOBS, random_state=semente, verbosity=0, **c["params"])
    return ComPesos(xgb, c["pesos"])


def criar_ord(cfg, semente=SEED):
    c = cfg["xgboost_ordinal"]
    return XGBOrdinal(n_estimators=c["n_estimators"], n_jobs=N_JOBS, random_state=semente, **c["params"])


# ---------------------------------------------------------------------------------------------
# Modelos ordinais
# ---------------------------------------------------------------------------------------------
def acumuladas_para_classes(acum):
    """Converte P(classe > k), k = 0..14, nas probabilidades das 16 classes."""
    acum = np.minimum.accumulate(acum, axis=1)     # P(> k) não pode crescer com k
    p = np.zeros((acum.shape[0], acum.shape[1] + 1))
    p[:, 0] = 1 - acum[:, 0]
    p[:, 1:-1] = acum[:, :-1] - acum[:, 1:]
    p[:, -1] = acum[:, -1]
    p = np.clip(p, 1e-6, None)
    return p / p.sum(axis=1, keepdims=True)


class XGBOrdinal(ClassifierMixin, BaseEstimator):
    """Um XGBoost binário por limiar ("classe > k"); n_estimators pode ser um valor por limiar."""

    def __init__(self, n_estimators=200, learning_rate=0.1, max_depth=4, min_child_weight=5, subsample=0.8,
                 colsample_bytree=0.5, gamma=0.0, reg_lambda=1.0, n_jobs=-1, random_state=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.gamma = gamma
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _binario(self, n):
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=int(n), learning_rate=self.learning_rate, max_depth=self.max_depth,
                             min_child_weight=self.min_child_weight, subsample=self.subsample, colsample_bytree=self.colsample_bytree,
                             gamma=self.gamma, reg_lambda=self.reg_lambda, tree_method="hist", n_jobs=self.n_jobs,
                             random_state=self.random_state, verbosity=0)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        k = len(self.classes_) - 1
        ns = self.n_estimators if hasattr(self.n_estimators, "__len__") else [self.n_estimators] * k
        self.modelos_ = [self._binario(ns[i]).fit(X, (y > self.classes_[i]).astype(int)) for i in range(k)]
        return self

    def predict_proba(self, X):
        return acumuladas_para_classes(np.column_stack([m.predict_proba(X)[:, 1] for m in self.modelos_]))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class OrdinalGenerico(ClassifierMixin, BaseEstimator):
    """Decomposição ordinal com qualquer classificador binário. pesos='equilibrado' passa a cada binário
    o peso da classe original do registo."""

    def __init__(self, estimador=None, n_estimators_por_limiar=None, pesos=None):
        self.estimador = estimador
        self.n_estimators_por_limiar = n_estimators_por_limiar
        self.pesos = pesos

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        w = compute_sample_weight("balanced", y) if self.pesos == "equilibrado" else None
        self.modelos_ = []
        for k in range(len(self.classes_) - 1):
            m = clone(self.estimador)
            if self.n_estimators_por_limiar is not None:
                m.set_params(n_estimators=int(self.n_estimators_por_limiar[k]))
            yk = (y > self.classes_[k]).astype(int)
            if w is None:
                m.fit(X, yk)
            elif hasattr(m, "steps"):
                m.fit(X, yk, **{f"{m.steps[-1][0]}__sample_weight": w})
            else:
                m.fit(X, yk, sample_weight=w)
            self.modelos_.append(m)
        return self

    def predict_proba(self, X):
        return acumuladas_para_classes(np.column_stack([m.predict_proba(X)[:, 1] for m in self.modelos_]))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# ---------------------------------------------------------------------------------------------
# Stacking
# ---------------------------------------------------------------------------------------------
def meta_modelo(C=0.1, class_weight="balanced"):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=class_weight, max_iter=3000))


def avaliar_stacking(blocos, y, parts, C=0.1, class_weight="balanced"):
    """Valida o meta-modelo sobre as previsões out-of-fold das bases (uma matriz por base)."""
    M = np.hstack(blocos)
    oof = np.zeros((len(y), N_CLASSES))
    for tr, va in parts:
        oof[va] = meta_modelo(C, class_weight).fit(M[tr], y[tr]).predict_proba(M[va])
    return metricas(y, oof, parts), oof


def classe_esperada(proba):
    return (proba * np.arange(proba.shape[1])).sum(axis=1, keepdims=True)


def criar_base_extra(nome, cfg, semente=SEED):
    """Modelos de base testados no notebook de experiências."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    if nome == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
    if nome == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=300,
                                                             early_stopping=True, n_iter_no_change=15, random_state=semente))
    if nome == "ord_rf":
        return OrdinalGenerico(RandomForestClassifier(n_estimators=200, max_features=0.25, min_samples_leaf=5, max_samples=0.6,
                                                      n_jobs=N_JOBS, random_state=semente))
    if nome == "ord_lr":
        return OrdinalGenerico(make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)))
    if nome == "ord_xgb_pesos":
        from xgboost import XGBClassifier
        c = cfg["xgboost_ordinal"]
        return OrdinalGenerico(XGBClassifier(tree_method="hist", n_jobs=N_JOBS, random_state=semente, verbosity=0, **c["params"]),
                               n_estimators_por_limiar=c["n_estimators"], pesos="equilibrado")
    raise ValueError(nome)


def escrever_submissao(proba, nome_ficheiro):
    """Formato do Kaggle: RowId (posição no teste, a começar em 0) e AGE_RANGE (0 a 15)."""
    sub = pd.DataFrame({"RowId": np.arange(len(proba)), ALVO: proba.argmax(axis=1).astype(int)})
    sub.to_csv(os.path.join(PASTA_SUB, nome_ficheiro), index=False)
    print("Gravado submissoes/" + nome_ficheiro, sub.shape)
    return sub
