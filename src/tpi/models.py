"""Pipelines predictivos sin fuga de datos y métricas (Fase 3)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import FEATS_BIN, FEATS_CAT, FEATS_NUM, SEED


def make_prep(num=None) -> ColumnTransformer:
    """Imputación + escalado + one-hot. Va DENTRO del Pipeline: se ajusta por pliegue (sin fuga)."""
    num = FEATS_NUM if num is None else num
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("bin", SimpleImputer(strategy="most_frequent"), FEATS_BIN),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Desconocido")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), FEATS_CAT)])


def pipe(clf, num=None) -> Pipeline:
    return Pipeline([("prep", make_prep(num)), ("clf", clf)])


def fit_ridge(Xtr: pd.DataFrame, ytr: np.ndarray):
    """Logística Ridge (L2) con C elegido por StratifiedKFold(5) dentro de Train. Devuelve (pipeline, C)."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(pipe(LogisticRegression(max_iter=5000)), {"clf__C": [0.001, 0.01, 0.1, 1, 10]},
                      cv=skf, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
    return gs.best_estimator_, gs.best_params_["clf__C"]


def ece(y, p, k: int = 10) -> float:
    """Error de calibración esperado (deciles): distancia media entre probabilidad predicha y frecuencia observada."""
    g = pd.DataFrame({"y": y, "p": p, "b": pd.qcut(p, k, duplicates="drop")}).groupby("b", observed=True)
    return float(sum(len(x) / len(y) * abs(x.y.mean() - x.p.mean()) for _, x in g))


def boot_auc_ci(y, p, B: int = 300, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (B, len(y)))
    a = [roc_auc_score(y[i], p[i]) for i in idx if 0 < y[i].sum() < len(i)]
    return np.percentile(a, [2.5, 97.5])


def variable_original(nombre_t: str, columnas) -> str:
    """Mapea 'cat__raza_etnia_Negro no hispano' -> 'raza_etnia' (agrupa dummies en su variable)."""
    base = nombre_t.split("__", 1)[1]
    return max([c for c in columnas if base == c or base.startswith(c + "_")], key=len)
