"""
daa_modelacao.py — funções partilhadas pelos notebooks de modelação (M01 a M08).

Porque existe este módulo
-------------------------
O notebook original `nb_modelos.ipynb` faz tudo numa só execução de ~36 minutos e define as funções
no próprio notebook. Para dividir a modelação em notebooks mais pequenos (como nas PLs, um tema por
notebook) sem copiar código entre eles, as peças comuns ficam aqui:

  * configuração (sementes, pastas, nomes das faixas);
  * carregamento dos dados preparados (APENAS LEITURA — os CSV da preparação nunca são escritos);
  * as mesmas partições de validação cruzada do `nb_modelos.ipynb` (sementes 2026, 7 e 99),
    com uma "impressão digital" que confirma que são exatamente as mesmas;
  * métricas (Macro F1 e as restantes usadas no relatório);
  * previsões out-of-fold com cache em disco (cada modelo é treinado uma vez e reutilizado);
  * registo de todas as experiências num único CSV;
  * o classificador ordinal `XGBOrdinal` (código idêntico ao original) e uma versão genérica;
  * o meta-modelo e a avaliação do Stacking.

Nada neste ficheiro altera os dados ou os outputs da exploração/preparação.
"""

import os
import json
import time
import hashlib
import warnings
from datetime import datetime
from pathlib import Path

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

# ----------------------------------------------------------------------------------------------
# 1. Configuração
# ----------------------------------------------------------------------------------------------
SEED = 2026          # partições de afinação e semente dos modelos (igual ao nb_modelos)
SEED_CONF = 7        # partições de confirmação (usadas só no fim)
SEED_META = 99       # partições usadas para avaliar o meta-modelo do Stacking
N_JOBS = -1          # usar todos os núcleos do computador

ALVO = "AGE_RANGE"
FAIXAS = ["15-17", "18-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
          "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-84", "85+"]
N_CLASSES = 16

# Pastas: o módulo vive em src/modelacao; os dados preparados estão em src/ (pasta-mãe).
PASTA_MODELACAO = Path(__file__).resolve().parent
PASTA_SRC = PASTA_MODELACAO.parent
FICHEIRO_TREINO = PASTA_SRC / "dataset_train_preparado.csv"   # produzido pela preparação (não mexer)
FICHEIRO_TESTE = PASTA_SRC / "dataset_test_preparado.csv"     # produzido pela preparação (não mexer)

PASTA_CACHE = PASTA_MODELACAO / "cache"            # previsões out-of-fold guardadas (.npy)
PASTA_RES = PASTA_MODELACAO / "resultados"         # tabelas, registo de experiências, configuração
PASTA_FIG = PASTA_MODELACAO / "figuras"            # figuras para o relatório
PASTA_SUB = PASTA_MODELACAO / "submissoes"         # submissões geradas por estes notebooks
for _p in (PASTA_CACHE, PASTA_RES, PASTA_FIG, PASTA_SUB):
    _p.mkdir(parents=True, exist_ok=True)

FICHEIRO_REGISTO = PASTA_RES / "registo_experiencias.csv"
FICHEIRO_CONFIG = PASTA_RES / "config_modelos.json"

# Impressões digitais dos dados e das partições usadas no nb_modelos.ipynb (calculadas sobre o
# dataset_train_preparado.csv atual). Se a preparação for refeita e os registos mudarem, o aviso
# aparece e as comparações com os números do relatório deixam de ser diretas.
IMPRESSAO_DIGITAL = {"y": "2ce585910aa3", "afinacao": "68e1e136ac67", "confirmacao": "d54a9b2c3cbd", "meta": "7bfc09407b08"}

# Configuração final da Fase 5 (valores lidos dos outputs do nb_modelos.ipynb). É o ponto de partida
# de todos os notebooks: cada notebook de afinação pode reescrever a sua parte em config_modelos.json.
CONFIG_FASE5 = {
    "random_forest": {"params": {"max_features": 0.25, "min_samples_leaf": 2, "max_depth": None, "max_samples": 0.6,
                                 "criterion": "gini", "class_weight": "balanced"}, "n_estimators": 500},
    "xgboost": {"params": {"learning_rate": 0.1, "max_depth": 6, "min_child_weight": 5, "subsample": 1.0,
                           "colsample_bytree": 0.5}, "n_estimators": 122, "pesos": "nenhum"},
    "xgboost_ordinal": {"params": {"learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5, "subsample": 0.8,
                                   "colsample_bytree": 0.5},
                        "n_estimators": [105, 151, 319, 409, 332, 376, 366, 312, 151, 216, 264, 232, 228, 224, 169]},
    "stacking": {"bases": ["random_forest", "xgboost", "xgboost_ordinal"], "C": 0.01, "class_weight": "balanced"},
}

# Valores de referência do nb_modelos.ipynb, para confirmar que a reorganização reproduz os resultados.
REFERENCIA_FASE5 = {
    "afinacao": {"Classe mais frequente": 0.0111, "Random Forest por omissão": 0.4428, "XGBoost por omissão": 0.4661,
                 "Random Forest": 0.4697, "XGBoost multiclasse": 0.4846, "XGBoost ordinal": 0.5003, "Stacking": 0.5015},
    "confirmacao": {"Random Forest": 0.4696, "XGBoost multiclasse": 0.4803, "XGBoost ordinal": 0.5021, "Stacking": 0.5030},
}

# Estilo dos gráficos (o mesmo do nb_modelos, para as figuras do relatório serem coerentes).
AZUL, LARANJA, TINTA, CINZA = "#2a78d6", "#eb6834", "#1f2933", "#6b7280"
CMAP_SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f7fb", "#9fc3e6", "#2a78d6", "#143a66"])
plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.edgecolor": "#d1d5db", "axes.labelcolor": CINZA, "text.color": TINTA,
                     "xtick.color": CINZA, "ytick.color": TINTA, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.7, "axes.axisbelow": True})
pd.set_option("display.max_columns", 60); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)


def guardar_figura(nome):
    """Grava a figura atual em figuras/<nome>.png e mostra-a."""
    plt.tight_layout(); plt.savefig(PASTA_FIG / f"{nome}.png", bbox_inches="tight"); plt.show()


def guardar_tabela(df, nome, index=True):
    """Grava uma tabela em resultados/<nome>.csv (utf-8 com BOM, abre bem no Excel)."""
    df.to_csv(PASTA_RES / f"{nome}.csv", index=index, encoding="utf-8-sig")


# ----------------------------------------------------------------------------------------------
# 2. Dados e partições
# ----------------------------------------------------------------------------------------------
def _md5(a):
    return hashlib.md5(np.ascontiguousarray(a).astype(np.int64).tobytes()).hexdigest()[:12]


def carregar_dados():
    """Lê os CSV preparados (só leitura) e devolve um dicionário com X, y, X_teste, nomes das features e PIDs.

    A ordem das linhas é a do ficheiro, que é a mesma usada no nb_modelos: por isso as partições
    geradas com as mesmas sementes são exatamente as mesmas.
    """
    treino = pd.read_csv(FICHEIRO_TREINO)
    teste = pd.read_csv(FICHEIRO_TESTE)
    features = [c for c in treino.columns if c not in ("PID", ALVO)]
    assert features == [c for c in teste.columns if c != "PID"], "Treino e teste preparados têm colunas diferentes"
    dados = {"treino": treino, "teste": teste, "features": features,
             "X": treino[features].values.astype(np.float32), "y": treino[ALVO].values,
             "X_teste": teste[features].values.astype(np.float32),
             "pid_treino": treino["PID"].values, "pid_teste": teste["PID"].values}
    print("Treino:", dados["X"].shape, "| Teste:", dados["X_teste"].shape, "| Classes:", len(np.unique(dados["y"])))
    return dados


def particoes(X, y):
    """Devolve os três conjuntos de partições do nb_modelos e verifica que são os mesmos."""
    p = {"afinacao": list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y)),
         "confirmacao": list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED_CONF).split(X, y)),
         "meta": list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED_META).split(X, y))}
    obtido = {"y": _md5(y), **{k: _md5(np.concatenate([va for _, va in v])) for k, v in p.items()}}
    iguais = obtido == IMPRESSAO_DIGITAL
    print("Partições iguais às do nb_modelos.ipynb:", "SIM" if iguais else "NÃO — os dados preparados mudaram, os resultados não são diretamente comparáveis")
    if not iguais:
        print("  esperado:", IMPRESSAO_DIGITAL, "\n  obtido:  ", obtido)
    return p


def particoes_extra(X, y, semente):
    """Partições estratificadas com outra semente (para medir a variabilidade devida às partições)."""
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=semente).split(X, y))


# ----------------------------------------------------------------------------------------------
# 3. Métricas
# ----------------------------------------------------------------------------------------------
def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def metricas(y_true, proba, parts=None):
    """Macro F1 (métrica da competição), exatidão, perda logarítmica, erro médio em classes,
    % de previsões a uma classe ou menos de distância e, se forem dadas as partições, o desvio-padrão
    do Macro F1 entre partições (mesma definição do nb_modelos: np.std)."""
    pred = proba.argmax(axis=1)
    out = {"macro_f1": macro_f1(y_true, pred), "exatidao": accuracy_score(y_true, pred),
           "log_loss": log_loss(y_true, proba, labels=range(N_CLASSES)),
           "erro_medio_classes": np.abs(pred - y_true).mean(), "pct_ate_1_classe": (np.abs(pred - y_true) <= 1).mean() * 100}
    if parts is not None:
        f1s = [macro_f1(y_true[va], pred[va]) for _, va in parts]
        out["dp_macro_f1_particoes"] = np.std(f1s)
    return out


def f1_por_particao(y_true, proba, parts):
    """Macro F1 em cada partição (para comparações emparelhadas)."""
    pred = proba.argmax(axis=1)
    return np.array([macro_f1(y_true[va], pred[va]) for _, va in parts])


def comparar_emparelhado(y_true, proba_a, proba_b, parts):
    """Compara dois modelos nas MESMAS partições: diferença média de Macro F1 (A − B), erro-padrão e
    número de partições em que A é melhor. Diferenças menores do que ~2 erros-padrão são ruído."""
    d = f1_por_particao(y_true, proba_a, parts) - f1_por_particao(y_true, proba_b, parts)
    return {"diferenca_media": d.mean(), "erro_padrao": d.std(ddof=1) / np.sqrt(len(d)), "n_particoes_melhor": int((d > 0).sum())}


def verificar_referencia(nome, valor, conjunto="afinacao", tol=0.002):
    """Compara um Macro F1 obtido com o valor do nb_modelos.ipynb (deve ser igual, salvo versões diferentes das bibliotecas)."""
    ref = REFERENCIA_FASE5.get(conjunto, {}).get(nome)
    if ref is None:
        return
    estado = "igual" if abs(valor - ref) <= tol else "DIFERENTE (verificar versões do xgboost/scikit-learn)"
    print(f"  {nome}: {valor:.4f} | nb_modelos: {ref:.4f} -> {estado}")


# ----------------------------------------------------------------------------------------------
# 4. Previsões out-of-fold com cache e registo de experiências
# ----------------------------------------------------------------------------------------------
def _assinatura(modelo, nome_parts, extra=""):
    """Texto que identifica um modelo (classe + hiperparâmetros) e as partições; se mudar, a cache é refeita."""
    params = modelo.get_params(deep=True) if hasattr(modelo, "get_params") else {}
    texto = type(modelo).__name__ + json.dumps({k: repr(v) for k, v in sorted(params.items())}) + nome_parts + extra
    return hashlib.md5(texto.encode()).hexdigest()[:16]


def previsoes_cv(modelo, X, y, parts, pesos=None):
    """Probabilidades out-of-fold: em cada partição o modelo é treinado nas outras 4 e prevê esta.
    Igual à função do nb_modelos (mesma ordem de operações -> mesmos resultados)."""
    oof = np.zeros((len(y), N_CLASSES))
    for tr, va in parts:
        m = clone(modelo)
        if pesos is None:
            m.fit(X[tr], y[tr])
        else:
            m.fit(X[tr], y[tr], sample_weight=pesos[tr])
        oof[va] = m.predict_proba(X[va])
    return oof


def oof_com_cache(nome, modelo, X, y, parts, nome_parts, pesos=None, nome_pesos="nenhum", refazer=False):
    """Como previsoes_cv, mas guarda o resultado em cache/<nome>__<partições>.npy.
    Se o mesmo modelo (mesmos hiperparâmetros) e as mesmas partições já foram calculados, carrega do disco."""
    assin = _assinatura(modelo, nome_parts, nome_pesos)
    f_npy, f_json = PASTA_CACHE / f"{nome}__{nome_parts}.npy", PASTA_CACHE / f"{nome}__{nome_parts}.json"
    if not refazer and f_npy.exists() and f_json.exists() and json.loads(f_json.read_text())["assinatura"] == assin:
        print(f"[cache] {nome} ({nome_parts}) carregado do disco")
        return np.load(f_npy)
    t0 = time.time()
    oof = previsoes_cv(modelo, X, y, parts, pesos)
    np.save(f_npy, oof)
    f_json.write_text(json.dumps({"assinatura": assin, "modelo": type(modelo).__name__, "particoes": nome_parts,
                                  "pesos": nome_pesos, "tempo_s": round(time.time() - t0, 1), "data": datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"[treino] {nome} ({nome_parts}): {time.time() - t0:.0f} s")
    return oof


def guardar_oof(nome, nome_parts, oof):
    """Guarda previsões out-of-fold calculadas por outro caminho (ex.: com paragem antecipada)."""
    np.save(PASTA_CACHE / f"{nome}__{nome_parts}.npy", oof)


def ler_oof(nome, nome_parts):
    """Lê previsões out-of-fold da cache (erro claro se o notebook que as gera ainda não foi corrido)."""
    f = PASTA_CACHE / f"{nome}__{nome_parts}.npy"
    if not f.exists():
        raise FileNotFoundError(f"Falta {f.name}: corra primeiro o notebook que treina '{nome}' nas partições '{nome_parts}'.")
    return np.load(f)


def registar(notebook, experiencia, modelo, y, proba, parts, nome_parts, params=None, notas="", tempo_s=None):
    """Acrescenta uma linha ao registo único de experiências (resultados/registo_experiencias.csv) e devolve as métricas.
    É o equivalente, em maior escala, a "guardar a accuracy de cada modelo para comparar no fim" das PLs."""
    r = metricas(y, proba, parts)
    linha = {"data": datetime.now().isoformat(timespec="seconds"), "notebook": notebook, "experiencia": experiencia,
             "modelo": modelo, "particoes": nome_parts, **{k: round(float(v), 5) for k, v in r.items()},
             "f1_por_particao": json.dumps([round(float(v), 4) for v in f1_por_particao(y, proba, parts)]),
             "params": json.dumps(params or {}, default=str), "tempo_s": None if tempo_s is None else round(tempo_s, 1), "notas": notas}
    pd.DataFrame([linha]).to_csv(FICHEIRO_REGISTO, mode="a", header=not FICHEIRO_REGISTO.exists(), index=False, encoding="utf-8-sig")
    return r


def ler_registo():
    """Lê o registo de experiências (uma linha por experiência, por ordem de execução)."""
    return pd.read_csv(FICHEIRO_REGISTO) if FICHEIRO_REGISTO.exists() else pd.DataFrame()


# ----------------------------------------------------------------------------------------------
# 5. Configuração dos modelos (passa os hiperparâmetros escolhidos de um notebook para o seguinte)
# ----------------------------------------------------------------------------------------------
def ler_config():
    """Configuração atual: valores da Fase 5, atualizados pelo que os notebooks de afinação gravaram."""
    cfg = json.loads(json.dumps(CONFIG_FASE5))
    if FICHEIRO_CONFIG.exists():
        for k, v in json.loads(FICHEIRO_CONFIG.read_text(encoding="utf-8")).items():
            cfg[k] = v
    return cfg


def gravar_config(chave, valor):
    """Grava a configuração escolhida para um modelo (ex.: 'random_forest') em config_modelos.json."""
    atual = json.loads(FICHEIRO_CONFIG.read_text(encoding="utf-8")) if FICHEIRO_CONFIG.exists() else {}
    atual[chave] = valor
    FICHEIRO_CONFIG.write_text(json.dumps(atual, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Configuração de '{chave}' gravada em {FICHEIRO_CONFIG.name}")


def pesos_por_nome(nome, y):
    """sample_weight a partir do nome guardado na configuração ('nenhum', 'equilibrado' ou 'raiz quadrada')."""
    if nome in (None, "nenhum"):
        return None
    w = compute_sample_weight("balanced", y)
    return w if nome == "equilibrado" else np.sqrt(w)


# ----------------------------------------------------------------------------------------------
# 6. Construtores dos modelos finais (para não repetir os hiperparâmetros em cada notebook)
# ----------------------------------------------------------------------------------------------
def criar_rf(cfg, semente=SEED):
    from sklearn.ensemble import RandomForestClassifier
    c = cfg["random_forest"]
    return RandomForestClassifier(n_estimators=c["n_estimators"], n_jobs=N_JOBS, random_state=semente, **c["params"])


def criar_xgb(cfg, semente=SEED):
    from xgboost import XGBClassifier
    c = cfg["xgboost"]
    return XGBClassifier(n_estimators=c["n_estimators"], objective="multi:softprob", tree_method="hist",
                         n_jobs=N_JOBS, random_state=semente, verbosity=0, **c["params"])


def criar_ord(cfg, semente=SEED):
    c = cfg["xgboost_ordinal"]
    return XGBOrdinal(n_estimators=c["n_estimators"], n_jobs=N_JOBS, random_state=semente, **c["params"])


# ----------------------------------------------------------------------------------------------
# 7. Modelos ordinais
# ----------------------------------------------------------------------------------------------
def acumuladas_para_classes(acum):
    """Converte P(classe > k), k = 0..K-2, em probabilidades das K classes (igual ao nb_modelos)."""
    acum = np.minimum.accumulate(acum, axis=1)            # força P(> k) a não crescer com k
    p = np.zeros((acum.shape[0], acum.shape[1] + 1))
    p[:, 0] = 1 - acum[:, 0]
    p[:, 1:-1] = acum[:, :-1] - acum[:, 1:]
    p[:, -1] = acum[:, -1]
    p = np.clip(p, 1e-6, None)
    return p / p.sum(axis=1, keepdims=True)


class XGBOrdinal(ClassifierMixin, BaseEstimator):
    """Classificador ordinal: um XGBoost binário por limiar (classe > k). Código idêntico ao nb_modelos.ipynb."""

    def __init__(self, n_estimators=200, learning_rate=0.1, max_depth=4, min_child_weight=5, subsample=0.8,
                 colsample_bytree=0.5, gamma=0.0, reg_lambda=1.0, n_jobs=-1, random_state=0):
        self.n_estimators = n_estimators            # inteiro, ou lista com um valor por limiar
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
        return XGBClassifier(n_estimators=int(n), learning_rate=self.learning_rate, max_depth=self.max_depth, min_child_weight=self.min_child_weight,
                             subsample=self.subsample, colsample_bytree=self.colsample_bytree, gamma=self.gamma, reg_lambda=self.reg_lambda,
                             tree_method="hist", n_jobs=self.n_jobs, random_state=self.random_state, verbosity=0)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_limiares = len(self.classes_) - 1
        ns = self.n_estimators if hasattr(self.n_estimators, "__len__") else [self.n_estimators] * n_limiares
        self.modelos_ = [self._binario(ns[k]).fit(X, (y > self.classes_[k]).astype(int)) for k in range(n_limiares)]
        return self

    @staticmethod
    def acumuladas_para_classes(acum):
        return acumuladas_para_classes(acum)

    def predict_proba(self, X):
        acum = np.column_stack([m.predict_proba(X)[:, 1] for m in self.modelos_])
        return acumuladas_para_classes(acum)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class OrdinalGenerico(ClassifierMixin, BaseEstimator):
    """Versão genérica da decomposição ordinal: qualquer classificador binário com predict_proba
    (Random Forest, regressão logística, XGBoost...) é treinado uma vez por limiar "classe > k".

    n_estimators_por_limiar : lista opcional; se dada, define n_estimators de cada limiar (como no XGBOrdinal).
    pesos : None ou "equilibrado" — passa a cada binário o peso da CLASSE ORIGINAL do registo
            (dá mais importância às faixas pequenas, como class_weight='balanced' nas 16 classes).
    """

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
            else:
                # num Pipeline o peso tem de ir para o último passo
                if hasattr(m, "steps"):
                    m.fit(X, yk, **{f"{m.steps[-1][0]}__sample_weight": w})
                else:
                    m.fit(X, yk, sample_weight=w)
            self.modelos_.append(m)
        return self

    def predict_proba(self, X):
        acum = np.column_stack([m.predict_proba(X)[:, 1] for m in self.modelos_])
        return acumuladas_para_classes(acum)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# ----------------------------------------------------------------------------------------------
# 8. Stacking sobre previsões out-of-fold
# ----------------------------------------------------------------------------------------------
def meta_modelo(C=0.1, class_weight="balanced"):
    """Meta-modelo do Stacking: regressão logística sobre as probabilidades padronizadas (igual ao nb_modelos)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=class_weight, max_iter=3000))


def avaliar_stacking(blocos, y, parts, C=0.1, class_weight="balanced"):
    """Avalia o meta-modelo por validação cruzada sobre as previsões out-of-fold dos modelos de base.
    blocos: lista de matrizes (n_registos × k) — normalmente 16 probabilidades por modelo de base,
    mas podem juntar-se outras colunas (ex.: classe esperada)."""
    M = np.hstack(blocos)
    oof = np.zeros((len(y), N_CLASSES))
    for tr, va in parts:
        oof[va] = meta_modelo(C, class_weight).fit(M[tr], y[tr]).predict_proba(M[va])
    return metricas(y, oof, parts), oof


def classe_esperada(proba):
    """Idade "contínua" em unidades de classe: soma de k·P(k). Útil como meta-feature ordinal."""
    return (proba * np.arange(proba.shape[1])).sum(axis=1, keepdims=True)


def escrever_submissao(proba_ou_pred, nome_ficheiro):
    """Grava uma submissão no formato do Kaggle (RowId a começar em 0, AGE_RANGE de 0 a 15) em submissoes/."""
    pred = proba_ou_pred.argmax(axis=1) if np.ndim(proba_ou_pred) == 2 else np.asarray(proba_ou_pred)
    sub = pd.DataFrame({"RowId": np.arange(len(pred)), ALVO: pred.astype(int)})
    assert sub[ALVO].between(0, N_CLASSES - 1).all()
    caminho = PASTA_SUB / nome_ficheiro
    sub.to_csv(caminho, index=False)
    print(f"Submissão gravada: {caminho.relative_to(PASTA_SRC)} ({len(sub)} linhas)")
    return sub


# ----------------------------------------------------------------------------------------------
# 9. Modelos de base adicionais (experiências do M07; usados no M08 se forem adotados)
# ----------------------------------------------------------------------------------------------
BASES_EXTRA_DESCRICAO = {
    "lr": "Regressão logística multinomial (PL4), entradas padronizadas, C=0.1, pesos equilibrados",
    "mlp": "Rede neuronal MLP (Aula 6 / PL8) com scikit-learn: 128-64, ReLU, Adam, paragem antecipada",
    "ord_rf": "Random Forest ordinal: uma RF binária por limiar 'classe > k' (200 árvores)",
    "ord_lr": "Regressão logística ordinal: uma regressão logística binária por limiar",
    "ord_xgb_pesos": "XGBoost ordinal da Fase 5 com pesos equilibrados por classe original",
}


def criar_base_extra(nome, cfg, semente=SEED):
    """Constrói um dos modelos de base adicionais pelo nome (ver BASES_EXTRA_DESCRICAO)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    if nome == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
    if nome == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                                                             alpha=1e-3, learning_rate_init=1e-3, max_iter=300,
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
    raise ValueError(f"Base desconhecida: {nome}")
