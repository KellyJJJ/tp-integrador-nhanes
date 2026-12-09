"""Contrato de datos: la tabla limpia es la que dice el informe y no tiene códigos centinela."""
import numpy as np
import pytest

from tpi.data import load_data


@pytest.fixture(scope="module")
def df():
    return load_data()


def test_tamano_y_columnas(df):
    assert len(df) == 5712
    for c in ["presion_sistolica", "hace_actividad_fisica", "imc", "edad", "tabaquismo", "hta"]:
        assert c in df.columns


def test_todos_adultos(df):
    assert df.edad.min() >= 18


def test_sin_codigos_centinela(df):
    # 7/9/77/99/7777/9999 = "se negó"/"no sabe": deben ser NaN, no valores numéricos
    assert df.min_sedentario_dia.dropna().max() < 7777
    assert set(df.hace_actividad_fisica.dropna().unique()) <= {0.0, 1.0}
    assert set(df.diabetes_dx.dropna().unique()) <= {0.0, 1.0}


def test_diastolica_cero_es_faltante(df):
    assert (df.presion_diastolica.dropna() > 0).all()


def test_hta_coincide_con_su_definicion(df):
    esperado = ((df.presion_sistolica >= 130) | (df.presion_diastolica >= 80)).astype(int)
    assert (df.hta == esperado).all()
    assert abs(df.hta.mean() - 0.35) < 0.005


def test_tratamiento_equilibrado(df):
    assert 0.45 < df.hace_actividad_fisica.mean() < 0.55


def test_presion_en_rango_fisiologico(df):
    assert df.presion_sistolica.between(60, 260).all()   # el mínimo real es 64,7 (promedio de 3 lecturas)
    assert not np.isnan(df.presion_sistolica).any()
