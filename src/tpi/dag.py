"""DAG, criterio backdoor y CATE. Módulo liviano (solo numpy + networkx): lo usa también la app."""
import networkx as nx
import numpy as np

from .config import Z_NODES


def build_dag(incluir_u: bool = False) -> nx.DiGraph:
    """DAG del problema. T=actividad, Y=presión, M=IMC (mediador), C=salud autopercibida (colisionador)."""
    g = nx.DiGraph()
    for z in Z_NODES:
        g.add_edges_from([(z, "T"), (z, "Y")])
    g.add_edges_from([("T", "Y"), ("T", "M"), ("M", "Y"), ("T", "C"), ("Y", "C")])
    if incluir_u:                       # confusor NO observado (amenaza a la validez)
        g.add_edges_from([("U", "T"), ("U", "Y")])
    return g


def dsep(g: nx.DiGraph, x, y, s) -> bool:
    f = getattr(nx, "is_d_separator", None) or nx.d_separated
    return bool(f(g, {x}, {y}, set(s)))


def cumple_backdoor(g: nx.DiGraph, t, y, s):
    """(i) ningún elemento de S es descendiente de T; (ii) S bloquea las puertas traseras (d-separación
    en el grafo sin las flechas que SALEN de T)."""
    c1 = not (set(s) & nx.descendants(g, t))
    gb = g.copy()
    gb.remove_edges_from(list(g.out_edges(t)))
    c2 = dsep(gb, t, y, s)
    return c1, c2




def cate(theta, cov, edad, mujer, fumador, ingresos):
    """CATE e IC 95% para un perfil: tau(x) = theta . [1, edad-50, mujer, fumador, ingresos]."""
    theta, cov = np.asarray(theta), np.asarray(cov)
    a = np.array([1.0, edad - 50, mujer, fumador, ingresos])
    tau, se = float(a @ theta), float(np.sqrt(a @ cov @ a))
    return tau, tau - 1.96 * se, tau + 1.96 * se
