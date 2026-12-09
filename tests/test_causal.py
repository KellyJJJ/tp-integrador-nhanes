"""QA causal: el DAG y el criterio backdoor dicen lo que dice el informe, y los métodos recuperan una verdad conocida."""
import math

import pytest

from tpi.causal import e_value, simular_mundo_conocido
from tpi.config import Z_NODES
from tpi.dag import build_dag, cate, cumple_backdoor
from tpi.data import disenio_causal, load_data


def test_backdoor_solo_Z_es_valido():
    g = build_dag()
    assert cumple_backdoor(g, "T", "Y", Z_NODES) == (True, True)
    assert cumple_backdoor(g, "T", "Y", []) == (True, False)               # puertas traseras abiertas
    assert cumple_backdoor(g, "T", "Y", Z_NODES + ["M"])[0] is False       # mediador = descendiente de T
    assert cumple_backdoor(g, "T", "Y", Z_NODES + ["C"])[0] is False       # colisionador = descendiente de T


def test_e_value_formula():
    # d = -0.2*SD -> RR = exp(0.91*0.2) ; E = RR + sqrt(RR*(RR-1))
    punto, ic = e_value(-0.2, -0.5, -0.1, sd=1.0)
    rr = math.exp(0.91 * 0.2)
    assert punto == pytest.approx(rr + math.sqrt(rr * (rr - 1)), abs=1e-9)
    assert ic > 1.0                                                       # IC no cruza el 0 -> E-value del límite > 1
    assert e_value(-0.2, -0.5, 0.1, sd=1.0)[1] == 1.0                     # IC cruza el 0 -> 1


def test_cate_es_lineal_en_theta():
    cov = [[0.0] * 5 for _ in range(5)]
    tau, lo, hi = cate([-1.0, -0.02, 0.5, 0.0, 0.0], cov, edad=60, mujer=0, fumador=0, ingresos=2)
    assert tau == pytest.approx(-1.0 - 0.02 * 10)
    assert lo == pytest.approx(hi)                                         # cov = 0 -> intervalo degenerado


def test_simulacion_recupera_el_efecto_conocido():
    D, zdf, _ = disenio_causal(load_data())
    sim = simular_mundo_conocido(D, zdf)
    est = sim["estimaciones"]
    _, lo, hi, _ = est["Z (correcto)"]
    assert lo <= sim["verdad_total"] <= hi                                 # Z recupera el total (-2.75)
    _, lo_m, hi_m, _ = est["Z + mediador"]
    assert lo_m <= sim["verdad_directo"] <= hi_m                           # ajustar por M deja solo el directo (-2.0)
    assert abs(est["Z + colisionador"][0] - sim["verdad_total"]) > 2       # ajustar por C sesga (Berkson)
