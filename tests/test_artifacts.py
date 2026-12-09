"""QA de contrato: los artefactos que consume la app existen y son coherentes con el modelo."""
import json

import joblib
import numpy as np
import pandas as pd

from tpi.config import ARTIFACTS_DIR as ART
from tpi.data import armar_X, load_data, split_train_test
from tpi.models import fit_ridge

ARCHIVOS = ["causal.json", "logit.npz", "metadata.json", "modelo_meta.json", "nhanes_app.csv", "pca.joblib",
            "pca_meta.json", "prep.joblib", "riesgo_muestra.npy"]


def test_existen_todos_los_artefactos():
    for a in ARCHIVOS:
        assert (ART / a).exists(), f"falta {a}"


def test_contrato_causal_json():
    c = json.loads((ART / "causal.json").read_text(encoding="utf-8"))
    for k in ["ate_tabla", "trampas", "refutaciones", "e_value", "cate", "simulacion"]:
        assert k in c
    assert len(c["refutaciones"]) == 3
    cov = np.array(c["cate"]["cov"])
    assert cov.shape == (5, 5) and np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > -1e-9                           # semidefinida positiva
    naive, ajustado = c["ate_tabla"][0]["ate"], c["ate_tabla"][1]["ate"]
    assert abs(naive) > abs(ajustado)                                      # la confusión infla el efecto crudo


def test_modelo_exportado_coincide_con_el_pipeline():
    """La probabilidad que calcula la app (coef . x) debe ser igual a predict_proba del Pipeline entrenado."""
    df = load_data()
    train, test = split_train_test(df)
    modelo, _ = fit_ridge(armar_X(train), train.hta.values)
    n = np.load(ART / "logit.npz")
    prep = joblib.load(ART / "prep.joblib")
    xt = prep.transform(armar_X(test))
    p_app = 1 / (1 + np.exp(-(xt @ n["coef"] + n["intercept"])))
    assert np.allclose(p_app, modelo.predict_proba(armar_X(test))[:, 1], atol=1e-6)
    assert ((p_app >= 0) & (p_app <= 1)).all()


def test_dataset_de_la_app():
    d = pd.read_csv(ART / "nhanes_app.csv")
    assert len(d) == 5712 and {"pc1", "pc2", "hta"} <= set(d.columns)
