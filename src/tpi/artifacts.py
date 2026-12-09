"""Exporta los artefactos que consume la app. La app NO reentrena nada: solo carga estos archivos.

Uso:  python scripts/export_artifacts.py
"""
import json
import platform
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import causal
from .config import ARTIFACTS_DIR, FEATS_BIN, FEATS_CAT, FEATS_NUM, PCA_VARS, SEED
from .data import armar_X, disenio_causal, load_data, medianas, split_train_test
from .models import boot_auc_ci, ece, fit_ridge, variable_original


def _say(msg, verbose):
    if verbose:
        print(msg, flush=True)


def export_all(out_dir=ARTIFACTS_DIR, boot_models: int = 200, boot_ipw: int = 1000, n_sim: int = 50, verbose: bool = True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_data()
    train, test = split_train_test(df)
    med = medianas(train)

    # ------------------------------------------------------------- 1. modelo predictivo (logística Ridge)
    _say("1/4 modelo predictivo ...", verbose)
    Xtr, Xte, X_all = armar_X(train), armar_X(test), armar_X(df)
    ytr, yte = train.hta.values, test.hta.values
    model, C = fit_ridge(Xtr, ytr)
    p_te = model.predict_proba(Xte)[:, 1]
    lo, hi = boot_auc_ci(yte, p_te)
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xtr_t = prep.transform(Xtr)
    fnames = [str(n) for n in prep.get_feature_names_out()]

    rng = np.random.default_rng(SEED)
    coefs, inters = [], []
    for _ in range(boot_models):                      # ensamble bootstrap -> banda de incertidumbre
        i = rng.integers(0, len(ytr), len(ytr))
        m = LogisticRegression(C=C, max_iter=5000).fit(Xtr_t[i], ytr[i])
        coefs.append(m.coef_[0])
        inters.append(m.intercept_[0])
    np.savez_compressed(out / "logit.npz", coef=clf.coef_[0], intercept=clf.intercept_[0],
                        boot_coefs=np.array(coefs), boot_intercepts=np.array(inters),
                        mean_t=Xtr_t.mean(axis=0))
    joblib.dump(prep, out / "prep.joblib", compress=3)
    np.save(out / "riesgo_muestra.npy", model.predict_proba(X_all)[:, 1])

    metrics = {"modelo": "Regresión logística Ridge (L2)", "C": float(C), "auc": float(roc_auc_score(yte, p_te)),
               "auc_lo": float(lo), "auc_hi": float(hi), "brier": float(brier_score_loss(yte, p_te)),
               "brier_base": float(yte.mean() * (1 - yte.mean())), "ece": float(ece(yte, p_te)),
               "prevalencia": float(df.hta.mean()), "n_train": len(train), "n_test": len(test)}
    cats = {c: sorted(Xtr[c].dropna().astype(str).unique().tolist()) for c in FEATS_CAT}
    nums = {c: {"p1": float(Xtr[c].quantile(.01)), "p99": float(Xtr[c].quantile(.99)),
                "mediana": float(Xtr[c].median())} for c in FEATS_NUM}
    meta = {"fnames": fnames, "orig": [variable_original(n, list(Xtr.columns)) for n in fnames],
            "columnas": list(Xtr.columns), "num": FEATS_NUM, "bin": FEATS_BIN, "cat": FEATS_CAT,
            "categorias": cats, "rangos": nums, "metricas": metrics}
    (out / "modelo_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # ------------------------------------------------------------- 2. PCA (ajustado SOLO con Train)
    _say("2/4 PCA ...", verbose)
    imp = SimpleImputer(strategy="median").fit(train[PCA_VARS])
    sc = StandardScaler().fit(imp.transform(train[PCA_VARS]))
    pca = PCA().fit(sc.transform(imp.transform(train[PCA_VARS])))
    joblib.dump({"imp": imp, "sc": sc, "pca": pca, "vars": PCA_VARS}, out / "pca.joblib", compress=3)
    scores = pca.transform(sc.transform(imp.transform(df[PCA_VARS])))
    pca_meta = {"var_explicada": pca.explained_variance_ratio_[:5].tolist(),
                "autovalores": pca.explained_variance_[:8].tolist(), "n_kaiser": int((pca.explained_variance_ > 1).sum()),
                "cargas": {f"PC{k+1}": dict(zip(PCA_VARS, pca.components_[k].round(3).tolist(), strict=True)) for k in range(4)}}
    (out / "pca_meta.json").write_text(json.dumps(pca_meta, ensure_ascii=False, indent=1), encoding="utf-8")

    cols_app = ["edad", "sexo", "mujer", "raza_etnia", "tabaquismo", "hace_actividad_fisica", "imc", "cintura_cm",
                "presion_sistolica", "presion_diastolica", "hta", "ratio_ingresos", "colesterol_total",
                "colesterol_hdl", "hemoglobina_glicosilada", "acido_urico", "pulso", "min_sedentario_dia"]
    app = df[cols_app].copy()
    app["pc1"], app["pc2"] = scores[:, 0], scores[:, 1]
    app["ratio_ingresos_imp"] = app.ratio_ingresos.fillna(med["ratio_ingresos"])
    app["fumador_actual"] = (df.tabaquismo == "Fumador actual").astype(int)
    app.round(4).to_csv(out / "nhanes_app.csv", index=False)

    # ------------------------------------------------------------- 3. causal
    _say("3/4 causal (DML + bootstrap IPW, tarda un poco) ...", verbose)
    D, zdf, z_cols = disenio_causal(df)
    naive, adj = causal.ate_ols(D, []), causal.ate_ols(D, z_cols)
    ipw = causal.ate_ipw(D, zdf, B=boot_ipw)
    dml = causal.dml_replica(D, zdf)
    tabla = [{"nombre": "Ingenuo (diferencia cruda)", "ate": naive[0], "lo": naive[1], "hi": naive[2]},
             {"nombre": "Backdoor: regresión con Z (HC3)", "ate": adj[0], "lo": adj[1], "hi": adj[2]},
             {"nombre": "Backdoor: IPW (bootstrap)", "ate": ipw[0], "lo": ipw[1], "hi": ipw[2]},
             {"nombre": "Double ML (réplica del LinearDML)", "ate": dml["ate"], "lo": dml["ate_lo"], "hi": dml["ate_hi"]}]
    trampas = {}
    for k, extra in {"Z": [], "Z+M": ["imc"], "Z+C": ["salud_num"], "Z+M+C": ["imc", "salud_num"]}.items():
        b, l_, h_, p = causal.ate_ols(D, z_cols, extra)
        trampas[k] = {"ate": b, "lo": l_, "hi": h_, "p": p}
    refs = causal.refutaciones(D, z_cols, nsim=n_sim)
    ev = causal.e_value(adj[0], adj[1], adj[2], float(D.presion_sistolica.std()))
    sim = causal.simular_mundo_conocido(D, zdf)
    sim["estimaciones"] = {k: list(v[:3]) for k, v in sim["estimaciones"].items()}
    causal_json = {"n": len(D), "sd_y": float(D.presion_sistolica.std()), "ate_tabla": tabla, "trampas": trampas,
                   "refutaciones": refs, "e_value": {"punto": ev[0], "ic": ev[1]}, "cate": dml, "simulacion": sim}
    (out / "causal.json").write_text(json.dumps(causal_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # ------------------------------------------------------------- 4. metadatos
    _say("4/4 metadatos ...", verbose)
    (out / "metadata.json").write_text(json.dumps({
        "fecha": date.today().isoformat(), "semilla": SEED, "python": platform.python_version(),
        "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "n_adultos": len(df)}, indent=1), encoding="utf-8")
    _say(f"Listo: artefactos en {out}", verbose)
    return causal_json, metrics
