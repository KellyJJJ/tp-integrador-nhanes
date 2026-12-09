"""Carga, derivación de variables y preparación (imputación) sin fuga de datos."""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    COLS_MED,
    DATA_PATH,
    FEATS_BIN,
    FEATS_CAT,
    FEATS_NUM,
    SALUD_MAP,
    SEED,
    TEST_SIZE,
)


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Lee el CSV limpio y agrega `hta` (sistólica >= 130 o diastólica >= 80, ACC/AHA 2017)."""
    df = pd.read_csv(path)
    df["hta"] = ((df.presion_sistolica >= 130) | (df.presion_diastolica >= 80)).astype(int)
    df["mujer"] = (df.sexo == "Mujer").astype(int)
    return df


def split_train_test(df: pd.DataFrame):
    """Partición 80/20 estratificada por `hta`. Se hace UNA sola vez."""
    tr_idx, te_idx = train_test_split(df.index, test_size=TEST_SIZE, stratify=df.hta, random_state=SEED)
    return df.loc[tr_idx].copy(), df.loc[te_idx].copy()


def medianas(train: pd.DataFrame) -> pd.Series:
    """Medianas de imputación: se calculan SOLO con Train."""
    return train[COLS_MED].median()


def preparar(d: pd.DataFrame, med: pd.Series) -> pd.DataFrame:
    """Imputación (ver Bitácora, entrada 2): numéricas con mediana de Train; categóricas con 'Desconocido'."""
    d = d.copy()
    d["ratio_ingresos_faltante"] = d.ratio_ingresos.isna().astype(int)
    for c in med.index:
        d[c] = d[c].fillna(med[c])
    for c in ["educacion", "salud_autopercibida"]:
        d[c] = d[c].fillna("Desconocido")
    # Tabaquismo: solo 2 casos sin dato -> una categoría propia sería degenerada (Bitácora, entrada 3)
    d["tabaquismo"] = d["tabaquismo"].fillna("Nunca")
    d["toma_alcohol"] = d.toma_alcohol.map({1.0: "Si", 0.0: "No"}).fillna("Desconocido")
    d["diabetes_dx"] = d.diabetes_dx.fillna(0)
    d["mujer"] = (d.sexo == "Mujer").astype(int)
    return d


def armar_X(d: pd.DataFrame) -> pd.DataFrame:
    """Matriz de predictores crudos (con NaN) para los Pipelines de la Fase 3."""
    X = d[FEATS_NUM + FEATS_BIN].copy()
    for c in ["sexo", "raza_etnia", "educacion", "tabaquismo"]:
        X[c] = d[c].astype(object)
    X["toma_alcohol"] = d["toma_alcohol"].map({1.0: "Si", 0.0: "No", "Si": "Si", "No": "No"}).astype(object)
    return X[FEATS_NUM + FEATS_BIN + FEATS_CAT]


def salud_numerica(d: pd.DataFrame) -> pd.Series:
    s = d.salud_autopercibida.map(SALUD_MAP)
    return s.fillna(s.median())


def disenio_causal(df: pd.DataFrame):
    """Arma las matrices de la Fase 4 con toda la muestra: (D, Zdf, Z_COLS).

    D = [T, Y, M, C] + confusores Z (con dummies). Medianas calculadas con toda la muestra
    (acá no se predice: se estima un efecto).
    """
    d4 = preparar(df, df[COLS_MED].median())
    d4["salud_num"] = salud_numerica(d4)
    def limpio(s):
        return re.sub(r"\W+", "_", s).strip("_")

    zcat = pd.get_dummies(d4[["raza_etnia", "educacion", "tabaquismo", "toma_alcohol"]],
                          drop_first=True, dtype=float)
    zcat.columns = [limpio(c) for c in zcat.columns]
    zdf = pd.concat([d4[["edad", "mujer", "ratio_ingresos", "ratio_ingresos_faltante"]].astype(float), zcat], axis=1)
    D = pd.concat([d4[["hace_actividad_fisica", "presion_sistolica", "imc", "salud_num"]].astype(float), zdf], axis=1)
    D["fumador_actual"] = zdf["tabaquismo_Fumador_actual"]
    return D, zdf, list(zdf.columns)


__all__ = [
    "armar_X",
    "disenio_causal",
    "load_data",
    "medianas",
    "np",
    "preparar",
    "salud_numerica",
    "split_train_test",
]
