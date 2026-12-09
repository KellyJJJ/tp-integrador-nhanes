"""Inferencia causal (Fase 4): DAG, criterio backdoor, ATE, DML, refutaciones y E-value."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from .config import C_COL, M_COL, SEED, T_COL, Y_COL
from .dag import build_dag, cate, cumple_backdoor, dsep

# ----------------------------------------------------------------------------- estimadores


def ate_ols(D: pd.DataFrame, z_cols, extra=()):
    """ATE por regresión Y ~ T + Z (+ extra), errores HC3. Devuelve (coef, lo, hi, p)."""
    X = sm.add_constant(D[[T_COL] + list(z_cols) + list(extra)].astype(float))
    r = sm.OLS(D[Y_COL], X).fit(cov_type="HC3")
    lo, hi = r.conf_int().loc[T_COL]
    return float(r.params[T_COL]), float(lo), float(hi), float(r.pvalues[T_COL])


def _ipw(t, y, zm) -> float:
    e = np.clip(LogisticRegression(max_iter=2000).fit(zm, t).predict_proba(zm)[:, 1], 0.01, 0.99)
    w1, w0 = t / e, (1 - t) / (1 - e)
    return float((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())


def ate_ipw(D: pd.DataFrame, zdf: pd.DataFrame, B: int = 200, seed: int = SEED):
    """ATE por ponderación por propensity score (estimador de Hajek), IC por bootstrap."""
    zm = StandardScaler().fit_transform(zdf)
    t, y = D[T_COL].values, D[Y_COL].values
    rng = np.random.default_rng(seed)
    boot = [_ipw(t[i], y[i], zm[i]) for i in (rng.integers(0, len(D), len(D)) for _ in range(B))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return _ipw(t, y, zm), float(lo), float(hi)


def dml_replica(D: pd.DataFrame, zdf: pd.DataFrame, seed: int = SEED, n_trees: int = 150, leaf: int = 20):
    """Réplica auditable del LinearDML: cross-fitting con Random Forest + regresión final lineal.

    Y_res = Y - E[Y|X,W],  T_res = T - E[T|X,W];  Y_res = T_res * (theta0 + theta'X) + error.
    Devuelve coeficientes theta y su matriz de covarianza (errores robustos HC1), que bastan para
    calcular el CATE y su intervalo para CUALQUIER perfil sin reentrenar nada.
    """
    X = pd.DataFrame({"edad": D.edad - 50, "mujer": D.mujer, "fumador_actual": D.fumador_actual,
                      "ratio_ingresos": D.ratio_ingresos})
    W = zdf.drop(columns=["edad", "mujer", "ratio_ingresos", "tabaquismo_Fumador_actual"])
    XW = pd.concat([X, W], axis=1).values
    y, t = D[Y_COL].values, D[T_COL].values.astype(int)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(XW, t))
    mk = dict(n_estimators=n_trees, min_samples_leaf=leaf, n_jobs=-1, random_state=seed)
    y_res = y - cross_val_predict(RandomForestRegressor(**mk), XW, y, cv=folds)
    t_res = t - cross_val_predict(RandomForestClassifier(**mk), XW, t, cv=folds, method="predict_proba")[:, 1]
    F = np.column_stack([np.ones(len(X)), X.values])                    # [1, X]
    fit = sm.OLS(y_res, F * t_res[:, None]).fit(cov_type="HC1")
    theta, cov = np.asarray(fit.params), np.asarray(fit.cov_params())
    fbar = F.mean(axis=0)
    ate, se = float(fbar @ theta), float(np.sqrt(fbar @ cov @ fbar))
    return {"nombres": ["intercepto (50 años)", "edad (por año)", "mujer", "fumador actual", "ratio de ingresos"],
            "theta": theta.tolist(), "cov": cov.tolist(), "ate": ate,
            "ate_lo": ate - 1.96 * se, "ate_hi": ate + 1.96 * se}


# ----------------------------------------------------------------------------- refutaciones y sensibilidad


def _coef_t(y, t, Z) -> float:
    X = np.column_stack([np.ones(len(y)), t, Z])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1])


def refutaciones(D: pd.DataFrame, z_cols, nsim: int = 50, seed: int = SEED):
    """Tres refutaciones (equivalentes a las de DoWhy) sobre la regresión de referencia."""
    rng = np.random.default_rng(seed)
    y, t, Z = D[Y_COL].values, D[T_COL].values.astype(float), D[list(z_cols)].values.astype(float)
    orig, lo, hi, _ = ate_ols(D, z_cols)
    se = (hi - lo) / 3.92
    placebo = np.mean([_coef_t(y, rng.permutation(t), Z) for _ in range(nsim)])
    comun = np.mean([_coef_t(y, t, np.column_stack([Z, rng.normal(size=len(y))])) for _ in range(nsim)])
    sub = []
    for _ in range(nsim):
        i = rng.choice(len(y), int(0.8 * len(y)), replace=False)
        sub.append(_coef_t(y[i], t[i], Z[i]))
    sub = float(np.mean(sub))
    return [
        {"nombre": "Tratamiento placebo", "esperado": "el efecto debería ir a 0", "original": orig,
         "nuevo": float(placebo), "ok": bool(abs(placebo) < 1.96 * se)},
        {"nombre": "Causa común aleatoria", "esperado": "el efecto no debería cambiar", "original": orig,
         "nuevo": float(comun), "ok": bool(abs(comun - orig) < 0.5 * se)},
        {"nombre": "Submuestra del 80%", "esperado": "debe quedar dentro del IC original", "original": orig,
         "nuevo": sub, "ok": bool(lo <= sub <= hi)},
    ]


def e_value(est: float, lo: float, hi: float, sd: float):
    """E-value (VanderWeele y Ding, 2017) para un resultado continuo: d = ATE/SD(Y), RR ~ exp(0.91 d)."""
    def f(d):
        if abs(d) == 0:
            return 1.0
        rr = np.exp(0.91 * abs(d) / sd)
        return float(rr + np.sqrt(rr * (rr - 1)))
    cruza = lo <= 0 <= hi
    return f(est), (1.0 if cruza else f(hi if est < 0 else lo))


# ----------------------------------------------------------------------------- simulación con verdad conocida


def simular_mundo_conocido(D: pd.DataFrame, zdf: pd.DataFrame, seed: int = 7,
                           tau_dir: float = -2.0, b_m: float = 0.5, d_m: float = -1.5):
    """Construye un mundo con efecto conocido (total = tau_dir + b_m*d_m) sobre las personas reales y
    devuelve las estimaciones con distintos conjuntos de ajuste. Sirve para validar el criterio backdoor."""
    rs = np.random.default_rng(seed)
    Zm = sm.add_constant(zdf)
    fit_y, fit_m = sm.OLS(D[Y_COL], Zm).fit(), sm.OLS(D[M_COL], Zm).fit()
    t = D[T_COL]
    m_sim = fit_m.fittedvalues + rs.permutation(fit_m.resid) + d_m * t
    y_sim = fit_y.fittedvalues + b_m * m_sim + tau_dir * t + rs.permutation(fit_y.resid)
    c_sim = 0.6 * t + 0.04 * y_sim + rs.normal(0, 1, len(D))
    Ds = pd.concat([D[[T_COL]], zdf, m_sim.rename("M_sim"), c_sim.rename("C_sim")], axis=1)
    Ds[Y_COL] = y_sim
    z_cols = list(zdf.columns)
    out = {"Sin ajustar": ate_ols(Ds, []), "Z (correcto)": ate_ols(Ds, z_cols),
           "Z + mediador": ate_ols(Ds, z_cols, ["M_sim"]), "Z + colisionador": ate_ols(Ds, z_cols, ["C_sim"])}
    return {"verdad_total": tau_dir + b_m * d_m, "verdad_directo": tau_dir, "estimaciones": out}


__all__ = [
    "C_COL",
    "ate_ipw",
    "ate_ols",
    "build_dag",
    "cate",
    "cumple_backdoor",
    "dml_replica",
    "dsep",
    "e_value",
    "refutaciones",
    "simular_mundo_conocido",
]
