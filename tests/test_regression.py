"""QA de la Fase 2: el modelo de regresión final no tiene multicolinealidad ni observaciones críticas.

Este test protege contra la falla documentada en la Bitácora (Entrada 3): una categoría degenerada de 2 casos
disparaba el VIF (> 1.000) y la distancia de Cook (≈ 35).
"""
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

from tpi.data import load_data, medianas, preparar, split_train_test

FORMULA = ("presion_sistolica ~ hace_actividad_fisica + edad + mujer + C(raza_etnia) + C(educacion) + ratio_ingresos"
           " + ratio_ingresos_faltante + C(tabaquismo) + C(toma_alcohol) + imc")


def _modelo():
    train, _ = split_train_test(load_data())
    return smf.ols(FORMULA, preparar(train, medianas(train))).fit()


def test_sin_multicolinealidad():
    m = _modelo()
    X = m.model.exog
    vifs = [variance_inflation_factor(X, i) for i, n in enumerate(m.model.exog_names) if n != "Intercept"]
    assert max(vifs) < 5


def test_ninguna_observacion_critica():
    cook = OLSInfluence(_modelo()).cooks_distance[0]
    assert cook.max() < 0.5


def test_r2_razonable_y_sin_sobreajuste():
    train, test = split_train_test(load_data())
    med = medianas(train)
    m = smf.ols(FORMULA, preparar(train, med)).fit()
    assert 0.2 < m.rsquared < 0.35
    te = preparar(test, med)
    y = te.presion_sistolica
    r2_test = 1 - ((y - m.predict(te)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert abs(r2_test - m.rsquared) < 0.08
