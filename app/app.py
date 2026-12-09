"""Corazón en movimiento: app interactiva del TP Integrador (EAyMR 2026).

La app NO reentrena nada: carga los artefactos de app/artifacts/ (generados por
scripts/export_artifacts.py desde los datos limpios).

Módulos:  1) Diagnóstico y exploración  ·  2) Predictivo "What-Is"  ·  3) Simulación causal "What-If"
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpi.dag import build_dag, cate, cumple_backdoor

ART = Path(__file__).resolve().parent / "artifacts"

# ----------------------------------------------------------------------------- estilo
P = {"rosa": "#F7A8C4", "rosa_c": "#FFD9E8", "lila": "#B8A4F2", "lila_c": "#E7DEFF", "menta": "#8EDBBE",
     "menta_c": "#D6F5EA", "durazno": "#FFC9A5", "durazno_c": "#FFE9D9", "cielo": "#9DD2F5",
     "texto": "#5B4B6B", "suave": "#8E7FA0", "crema": "#FFFDFE"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@400;500;600;700&family=Pacifico&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, label {{ font-family: 'Quicksand', sans-serif !important; }}
.stApp {{ background: linear-gradient(180deg, #FFF6FA 0%, #F6F0FF 55%, #EDFAF5 100%); color: {P['texto']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.hero {{ background: linear-gradient(120deg, {P['rosa_c']} 0%, {P['lila_c']} 55%, {P['menta_c']} 100%);
  border-radius: 32px; padding: 28px 34px; margin-bottom: 18px; border: 3px solid #fff;
  box-shadow: 0 10px 28px rgba(184,164,242,.28); }}
.hero h1 {{ font-family: 'Pacifico', cursive !important; font-weight: 400; font-size: 2.5rem; margin: 0; color: {P['texto']}; }}
.hero p {{ margin: 6px 0 0 0; font-size: 1.05rem; color: {P['suave']}; font-weight: 500; }}
.pill {{ display: inline-block; padding: 3px 12px; margin: 8px 6px 0 0; border-radius: 999px; background: #ffffffcc;
  font-size: .8rem; font-weight: 600; color: {P['texto']}; border: 1.5px solid {P['lila_c']}; }}
.card {{ background: #ffffff; border-radius: 24px; padding: 18px 22px; border: 2px solid {P['rosa_c']};
  box-shadow: 0 6px 18px rgba(184,164,242,.16); margin-bottom: 12px; }}
.kpi {{ border-radius: 24px; padding: 16px 18px; text-align: center; border: 3px solid #fff;
  box-shadow: 0 6px 16px rgba(184,164,242,.2); }}
.kpi .v {{ font-size: 2rem; font-weight: 700; line-height: 1.1; color: {P['texto']}; }}
.kpi .l {{ font-size: .85rem; font-weight: 600; color: {P['suave']}; letter-spacing: .02em; }}
.kpi .s {{ font-size: .78rem; color: {P['suave']}; }}
.big {{ font-size: 3.4rem; font-weight: 700; line-height: 1; color: {P['texto']}; }}
.badge-ok {{ background: {P['menta_c']}; color: #2E7D5B; border-radius: 16px; padding: 10px 14px; font-weight: 700; border: 2px solid {P['menta']}; }}
.badge-no {{ background: {P['rosa_c']}; color: #B04A74; border-radius: 16px; padding: 10px 14px; font-weight: 700; border: 2px solid {P['rosa']}; }}
.note {{ background: {P['durazno_c']}; border-radius: 18px; padding: 10px 16px; border: 2px dashed {P['durazno']}; font-size: .92rem; }}
h2, h3 {{ color: {P['texto']} !important; font-weight: 700 !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 8px; }}
.stTabs [data-baseweb="tab"] {{ background: #ffffffaa; border-radius: 999px; padding: 8px 20px; font-weight: 700; border: 2px solid {P['lila_c']}; }}
.stTabs [aria-selected="true"] {{ background: {P['rosa_c']}; border-color: {P['rosa']}; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {P['lila_c']} 0%, {P['rosa_c']} 100%); }}
div[data-testid="stExpander"] {{ background: #ffffffaa; border-radius: 18px; border: 2px solid {P['lila_c']}; }}
.footer {{ text-align:center; color:{P['suave']}; font-size:.82rem; margin-top:26px; }}
</style>
"""


def fmt(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def kpi(col, label, value, sub, color):
    col.markdown(f'<div class="kpi" style="background:{color}"><div class="l">{label}</div>'
                 f'<div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def estilo_plot():
    plt.rcParams.update({"axes.facecolor": P["crema"], "figure.facecolor": "none", "axes.edgecolor": "#E9DDF3",
                         "axes.labelcolor": P["texto"], "text.color": P["texto"], "xtick.color": P["suave"],
                         "ytick.color": P["suave"], "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#F1E8F7", "grid.linewidth": 1, "font.size": 10})


# ----------------------------------------------------------------------------- carga (sin reentrenar)
@st.cache_data
def cargar_datos():
    return pd.read_csv(ART / "nhanes_app.csv")


@st.cache_resource
def cargar_modelo():
    meta = json.loads((ART / "modelo_meta.json").read_text(encoding="utf-8"))
    npz = np.load(ART / "logit.npz")
    return {"meta": meta, "prep": joblib.load(ART / "prep.joblib"), "npz": {k: npz[k] for k in npz.files},
            "riesgo": np.load(ART / "riesgo_muestra.npy"), "pca": joblib.load(ART / "pca.joblib"),
            "pca_meta": json.loads((ART / "pca_meta.json").read_text(encoding="utf-8"))}


@st.cache_data
def cargar_causal():
    return json.loads((ART / "causal.json").read_text(encoding="utf-8"))


ETIQ = {"edad": "Edad", "ratio_ingresos": "Ingresos", "imc": "IMC", "cintura_cm": "Cintura", "pulso": "Pulso",
        "min_sedentario_dia": "Tiempo sentada/o", "colesterol_total": "Colesterol total", "colesterol_hdl": "HDL",
        "hemoglobina_glicosilada": "Hemoglobina glicosilada", "acido_urico": "Ácido úrico",
        "hace_actividad_fisica": "Actividad física", "diabetes_dx": "Diabetes", "sexo": "Sexo",
        "raza_etnia": "Raza/etnia", "educacion": "Educación", "tabaquismo": "Tabaquismo", "toma_alcohol": "Alcohol"}


def predecir(fila: dict, M: dict):
    """Probabilidad (logística Ridge), banda del ensamble bootstrap y aporte de cada variable."""
    X = pd.DataFrame([fila])[M["meta"]["columnas"]]
    xt = M["prep"].transform(X)[0]
    n = M["npz"]
    def sig(z):
        return 1 / (1 + np.exp(-z))

    p = float(sig(xt @ n["coef"] + n["intercept"]))
    pb = sig(n["boot_coefs"] @ xt + n["boot_intercepts"])
    contrib = pd.Series(n["coef"] * (xt - n["mean_t"])).groupby(M["meta"]["orig"]).sum()
    return p, float(np.percentile(pb, 5)), float(np.percentile(pb, 95)), contrib


def dibujar_dag(ajuste=()):
    estilo_plot()
    g = build_dag(incluir_u=True)
    zs = ["edad", "sexo", "raza", "educación", "ingresos", "tabaquismo", "alcohol"]
    pos = {z: (i * 1.3, 1.4) for i, z in enumerate(zs)}
    pos.update({"T": (1.4, -0.3), "Y": (6.4, -0.3), "M": (3.9, -1.1), "C": (3.9, -2.2), "U": (3.9, 3.0)})
    col = {**{z: P["cielo"] for z in zs}, "T": P["durazno"], "Y": P["menta"], "M": P["lila"], "C": P["rosa"], "U": "#E6E0EC"}
    lab = {"T": "T\nactividad\nfísica", "Y": "Y\npresión\nsistólica", "M": "M: IMC\n(mediador)", "C": "C: salud\nautopercibida\n(colisionador)",
           "U": "U: dieta, genética…\n(no observado)"}
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for a, b in g.edges:
        sty = (0, (4, 3)) if a == "U" else "-"
        ax.annotate("", xy=pos[b], xytext=pos[a], arrowprops=dict(arrowstyle="-|>", color="#BBAFCB", lw=1.1, ls=sty,
                                                                shrinkA=22, shrinkB=22, mutation_scale=11))
    for n_, (x, y) in pos.items():
        borde = "#5B4B6B" if n_ in ajuste or (n_ in zs and "Z" in ajuste) else "#fff"
        ax.scatter([x], [y], s=2600 if n_ not in zs else 1500, color=col[n_], edgecolor=borde, linewidth=2.6, zorder=3)
        ax.text(x, y, lab.get(n_, n_), ha="center", va="center", fontsize=6.6 if n_ in zs else 8.2, zorder=4, fontweight="bold")
    ax.axis("off")
    ax.set_xlim(-.7, 8.5)
    ax.set_ylim(-2.8, 3.5)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- app
st.set_page_config(page_title="Corazón en movimiento", page_icon="🌸", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
df, M, CA = cargar_datos(), cargar_modelo(), cargar_causal()
meta = M["meta"]

st.markdown(f"""<div class="hero"><h1>Corazón en movimiento 🌸</h1>
<p>¿Hacer actividad física baja la presión arterial? Explorá los datos, predecí un perfil y probá qué pasaría si intervenimos.</p>
<span class="pill">🫀 NHANES 2013–2014</span><span class="pill">👩‍🎓 Kelly Jiménez</span>
<span class="pill">📚 EAyMR 2026 · UCA</span><span class="pill">{len(df):,} adultos</span></div>""".replace(",", "."),
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🍓 Guía rápida")
    st.markdown("**1 · Explorar** 🌷 filtrá la muestra, mirá distribuciones y el plano PCA.\n\n"
                "**2 · Predecir** 🔮 cargá un perfil y mirá su probabilidad de hipertensión.\n\n"
                "**3 · ¿Y si…?** 🧪 el mapa causal, el efecto de moverse y un simulador de política.")
    st.markdown("---")
    st.markdown('<div class="note">💡 <b>Predecir no es lo mismo que causar.</b> La edad predice muy bien la presión, '
                'pero no es algo que un programa pueda cambiar.</div>', unsafe_allow_html=True)
    st.caption(f"Artefactos generados el {json.loads((ART / 'metadata.json').read_text())['fecha']} · semilla 42")

t1, t2, t3 = st.tabs(["🌷 1 · Explorar", "🔮 2 · Predecir (What-Is)", "🧪 3 · ¿Y si…? (What-If)"])

# ============================================================================= MÓDULO 1
with t1:
    st.markdown("### Diagnóstico y exploración")
    c1, c2, c3 = st.columns([1.2, 1, 1])
    rango = c1.slider("Edad", 18, 80, (18, 80))
    sexo = c2.multiselect("Sexo", ["Hombre", "Mujer"], default=["Hombre", "Mujer"])
    act = c3.radio("Actividad física", ["Todas", "Activas", "Inactivas"], horizontal=True)
    f = df[df.edad.between(*rango) & df.sexo.isin(sexo)]
    if act != "Todas":
        f = f[f.hace_actividad_fisica == (1 if act == "Activas" else 0)]

    if len(f) < 30:
        st.warning("Muy pocas personas con esos filtros 🥺 Probá ampliarlos.")
    else:
        k = st.columns(4)
        kpi(k[0], "PERSONAS", f"{len(f):,}".replace(",", "."), "en la selección", P["rosa_c"])
        kpi(k[1], "CON HIPERTENSIÓN", f"{fmt(100 * f.hta.mean())}%", "sistólica ≥130 o diastólica ≥80", P["lila_c"])
        kpi(k[2], "SISTÓLICA MEDIA", f"{fmt(f.presion_sistolica.mean())}", "mmHg", P["menta_c"])
        kpi(k[3], "HACEN ACTIVIDAD", f"{fmt(100 * f.hace_actividad_fisica.mean())}%", "actividad recreativa", P["durazno_c"])
        estilo_plot()
        a, b = st.columns(2)
        with a:
            st.markdown("**Presión sistólica según actividad física**")
            fig, ax = plt.subplots(figsize=(5.6, 3.4))
            for v, c, n in [(0, P["rosa"], "No hace"), (1, P["menta"], "Hace")]:
                s = f[f.hace_actividad_fisica == v].presion_sistolica
                if len(s) > 1:
                    ax.hist(s, bins=30, alpha=.7, color=c, label=f"{n} ({fmt(s.mean())} mmHg)", density=True)
            ax.set_xlabel("presión sistólica (mmHg)")
            ax.set_yticks([])
            ax.legend(frameon=False)
            st.pyplot(fig)
        with b:
            st.markdown("**¿Se comparan peras con peras? Edad media de cada grupo**")
            g = df.groupby(["hace_actividad_fisica"]).agg(edad=("edad", "mean"), imc=("imc", "mean"))
            fig, ax = plt.subplots(figsize=(5.6, 3.4))
            ax.bar(["No hace", "Hace"], g.edad.values, color=[P["rosa"], P["menta"]], width=.55)
            for i, v in enumerate(g.edad.values):
                ax.text(i, v + .5, f"{fmt(v)} años", ha="center", fontweight="bold")
            ax.set_ylim(0, g.edad.max() * 1.2)
            ax.set_ylabel("edad media")
            st.pyplot(fig)
        st.markdown('<div class="note">🌼 Las personas activas son <b>más jóvenes</b>, y la edad sube la presión: por eso la diferencia '
                    'cruda <i>exagera</i> el efecto de moverse. Eso es la <b>confusión</b> que corregimos en el módulo 3.</div>',
                    unsafe_allow_html=True)

        st.markdown("#### Plano PCA (las dos primeras componentes)")
        pa, pb = st.columns([1.4, 1])
        with pb:
            st.markdown("**Proyectá un caso**")
            ed = st.slider("Edad ", 18, 80, 45, key="pe")
            im = st.slider("IMC ", 15.0, 50.0, 27.0, key="pi")
            ci = st.slider("Cintura (cm) ", 60.0, 150.0, 92.0, key="pc")
            P_ = M["pca"]
            base = dict(zip(P_["vars"], P_["imp"].statistics_, strict=True))
            base.update({"edad": ed, "imc": im, "cintura_cm": ci})
            z = P_["pca"].transform(P_["sc"].transform(pd.DataFrame([base])[P_["vars"]].values))[0, :2]
            vr = M["pca_meta"]["var_explicada"]
            st.caption(f"PC1 explica {fmt(100 * vr[0])}% y PC2 {fmt(100 * vr[1])}% de la varianza. "
                       "Las demás variables se fijan en la mediana.")
        with pa:
            m_ = f.sample(min(len(f), 1800), random_state=1)
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            for v, c, n in [(0, P["menta"], "Sin hipertensión"), (1, P["rosa"], "Con hipertensión")]:
                s = m_[m_.hta == v]
                ax.scatter(s.pc1, s.pc2, s=9, alpha=.45, color=c, label=n)
            ax.scatter([z[0]], [z[1]], s=260, marker="*", color=P["texto"], edgecolor="white", linewidth=1.5, label="Tu caso", zorder=5)
            ax.set_xlabel("PC1 · adiposidad corporal")
            ax.set_ylabel("PC2 · edad y perfil metabólico")
            ax.legend(frameon=False, fontsize=8)
            st.pyplot(fig)

        with st.expander("🔎 Mirá una variable en detalle"):
            var = st.selectbox("Variable", ["edad", "imc", "cintura_cm", "colesterol_total", "colesterol_hdl",
                                            "hemoglobina_glicosilada", "acido_urico", "pulso", "presion_sistolica"])
            st.dataframe(f.groupby("hace_actividad_fisica")[var].describe().round(2)
                         .rename(index={0: "No hace", 1: "Hace"}), width="stretch")

# ============================================================================= MÓDULO 2
with t2:
    st.markdown("### ¿Qué tan probable es la hipertensión en este perfil? 🔮")
    st.caption("Modelo: logística Ridge (la mejor en AUC y calibración del torneo). Cargá un perfil y mirá la probabilidad, su banda y por qué.")
    R, CT = meta["rangos"], meta["categorias"]
    form = st.form("perfil")
    a, b, c = form.columns(3)
    edad = a.slider("Edad", 18, 80, 45)
    sexo_p = a.selectbox("Sexo", CT["sexo"])
    raza = a.selectbox("Raza/etnia", CT["raza_etnia"], index=CT["raza_etnia"].index("Blanco no hispano"))
    educ = a.selectbox("Educación", CT["educacion"], index=CT["educacion"].index("Universitario completo o mas"))
    ingr = a.slider("Ratio de ingresos (0–5)", 0.0, 5.0, round(R["ratio_ingresos"]["mediana"], 1), .1)
    imc = b.slider("IMC", 15.0, 50.0, 27.0, .5)
    cint = b.slider("Cintura (cm)", 60.0, 150.0, 92.0, 1.0)
    pul = b.slider("Pulso (lat/min)", 45, 110, int(R["pulso"]["mediana"]))
    sed = b.slider("Minutos sentada/o por día", 0, 900, int(R["min_sedentario_dia"]["mediana"]), 15)
    tab = b.selectbox("Tabaquismo", CT["tabaquismo"], index=CT["tabaquismo"].index("Nunca"))
    chol = c.slider("Colesterol total (mg/dL)", 100, 350, int(R["colesterol_total"]["mediana"]))
    hdl = c.slider("HDL (mg/dL)", 20, 120, int(R["colesterol_hdl"]["mediana"]))
    hba = c.slider("Hemoglobina glicosilada (%)", 4.0, 12.0, round(R["hemoglobina_glicosilada"]["mediana"], 1), .1)
    uric = c.slider("Ácido úrico (mg/dL)", 2.0, 10.0, round(R["acido_urico"]["mediana"], 1), .1)
    alc = c.selectbox("Alcohol (≥12 tragos/año)", ["Si", "No"], index=0)
    acti = c.checkbox("Hace actividad física recreativa", value=True)
    diab = c.checkbox("Tiene diabetes", value=False)
    ok = form.form_submit_button("✨ Calcular")

    fila = {"edad": edad, "ratio_ingresos": ingr, "imc": imc, "cintura_cm": cint, "pulso": pul, "min_sedentario_dia": sed,
            "colesterol_total": chol, "colesterol_hdl": hdl, "hemoglobina_glicosilada": hba, "acido_urico": uric,
            "hace_actividad_fisica": int(acti), "diabetes_dx": int(diab), "sexo": sexo_p, "raza_etnia": raza,
            "educacion": educ, "tabaquismo": tab, "toma_alcohol": alc}
    p, lo, hi, contrib = predecir(fila, M)
    pct = 100 * float((M["riesgo"] < p).mean())
    prev = meta["metricas"]["prevalencia"]
    tono = P["menta_c"] if p < prev * .8 else (P["durazno_c"] if p < prev * 1.4 else P["rosa_c"])
    nivel = "más baja que el promedio 🌿" if p < prev * .8 else ("parecida al promedio 🌼" if p < prev * 1.4 else "más alta que el promedio 🌶️")

    r1, r2 = st.columns([1, 1.25])
    with r1:
        st.markdown(f'<div class="card" style="background:{tono}"><div class="kpi" style="box-shadow:none;border:none;background:transparent">'
                    f'<div class="l">PROBABILIDAD ESTIMADA DE HIPERTENSIÓN</div><div class="big">{fmt(100 * p)}%</div>'
                    f'<div class="s">intervalo del 90%: {fmt(100 * lo)}% – {fmt(100 * hi)}%</div></div></div>', unsafe_allow_html=True)
        st.markdown(f"**Percentil de riesgo: {fmt(pct, 0)}** · mayor que el {fmt(pct, 0)}% de la muestra. Es una probabilidad {nivel} "
                    f"(en esta muestra, {fmt(100 * prev, 0)}% tiene hipertensión).")
        estilo_plot()
        fig, ax = plt.subplots(figsize=(5.2, 1.0))
        ax.barh([0], [100], color="#F1E8F7", height=.5)
        ax.barh([0], [pct], color=P["rosa"], height=.5)
        ax.scatter([pct], [0], s=170, color=P["texto"], edgecolor="white", linewidth=2, zorder=3)
        ax.set_xlim(0, 100)
        ax.set_yticks([])
        ax.set_xlabel("percentil de riesgo")
        ax.grid(False)
        st.pyplot(fig)
    with r2:
        st.markdown("**¿Qué empuja el riesgo de esta persona?** (respecto de una persona promedio)")
        cs = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.barh([ETIQ.get(i, i) for i in cs.index], cs.values, color=[P["rosa"] if v > 0 else P["menta"] for v in cs.values], height=.62)
        ax.axvline(0, color=P["suave"], lw=1)
        ax.set_xlabel("← baja el riesgo      sube el riesgo →  (log-odds)")
        st.pyplot(fig)
    mt = meta["metricas"]
    st.markdown(f'<div class="note">🍰 <b>¿Qué tan bueno es el modelo?</b> AUC en Test = {fmt(mt["auc"], 3)} '
                f'(IC 95%: {fmt(mt["auc_lo"], 3)}–{fmt(mt["auc_hi"], 3)}), Brier = {fmt(mt["brier"], 3)} (línea base {fmt(mt["brier_base"], 3)}), '
                f'ECE = {fmt(mt["ece"], 3)}. Sirve para <b>ordenar</b> personas por riesgo; no es un diagnóstico médico.</div>',
                unsafe_allow_html=True)

# ============================================================================= MÓDULO 3
with t3:
    st.markdown("### ¿Y si hacemos que la gente se mueva? 🧪")
    st.caption("Acá no predecimos: estimamos el efecto de **intervenir**, E[Y | do(T=1)] − E[Y | do(T=0)].")

    # ---- 3.1 DAG y backdoor
    st.markdown("#### 🗺️ El mapa causal (DAG) y el criterio de la puerta trasera")
    d1, d2 = st.columns([1.7, 1])
    with d2:
        st.markdown("**Elegí por qué variables ajustar:**")
        use_z = st.checkbox("Confusores Z (edad, sexo, raza, educación, ingresos, tabaquismo, alcohol)", value=True)
        use_m = st.checkbox("IMC (mediador)", value=False)
        use_c = st.checkbox("Salud autopercibida (colisionador)", value=False)
        zs = ["edad", "sexo", "raza", "educación", "ingresos", "tabaquismo", "alcohol"]
        S = (zs if use_z else []) + (["M"] if use_m else []) + (["C"] if use_c else [])
        g0 = build_dag()
        c1_, c2_ = cumple_backdoor(g0, "T", "Y", S)
        if c1_ and c2_:
            st.markdown('<div class="badge-ok">✅ Conjunto válido: cumple el criterio backdoor.</div>', unsafe_allow_html=True)
        else:
            motivo = []
            if not c1_:
                motivo.append("incluye descendientes de T (mediador o colisionador)")
            if not c2_:
                motivo.append("deja abiertas puertas traseras")
            st.markdown(f'<div class="badge-no">❌ No válido: {" y ".join(motivo)}.</div>', unsafe_allow_html=True)
        clave = {(False, False, False): "naive", (True, False, False): "Z", (True, True, False): "Z+M",
                 (True, False, True): "Z+C", (True, True, True): "Z+M+C"}.get((use_z, use_m, use_c))
        if clave == "naive":
            e = CA["ate_tabla"][0]
            st.markdown(f"**Efecto estimado con este ajuste:** {fmt(e['ate'], 2)} mmHg (IC {fmt(e['lo'], 2)} a {fmt(e['hi'], 2)}) 🍑")
        elif clave:
            e = CA["trampas"][clave]
            st.markdown(f"**Efecto estimado con este ajuste:** {fmt(e['ate'], 2)} mmHg (IC {fmt(e['lo'], 2)} a {fmt(e['hi'], 2)})")
        else:
            st.markdown("_Ese conjunto no se calculó en el TP._")
        st.caption("Ajustar por IMC (mediador) o por salud autopercibida (colisionador) cambia el resultado: más controles ≠ más rigor.")
    with d1:
        st.pyplot(dibujar_dag(ajuste=set(S) | ({"Z"} if use_z else set())))

    # ---- 3.2 ATE
    st.markdown("#### 🎯 Efecto promedio de moverse (ATE)")
    k = st.columns(3)
    adj = CA["ate_tabla"][1]
    kpi(k[0], "DIFERENCIA CRUDA", f"{fmt(CA['ate_tabla'][0]['ate'], 2)} mmHg", "mezcla edad, IMC, ingresos…", P["durazno_c"])
    kpi(k[1], "EFECTO AJUSTADO (BACKDOOR)", f"{fmt(adj['ate'], 2)} mmHg", f"IC 95%: {fmt(adj['lo'], 2)} a {fmt(adj['hi'], 2)}", P["menta_c"])
    sesgo = 100 * (CA["ate_tabla"][0]["ate"] - adj["ate"]) / CA["ate_tabla"][0]["ate"]
    kpi(k[2], "AUTOSELECCIÓN", f"{fmt(sesgo, 0)}%", "de la diferencia cruda era confusión", P["rosa_c"])
    estilo_plot()
    fig, ax = plt.subplots(figsize=(9.5, 3.0))
    tab = CA["ate_tabla"][::-1]
    cols = [P["lila"], P["menta"], P["menta"], P["durazno"]]
    for i, r in enumerate(tab):
        c_ = P["durazno"] if "Ingenuo" in r["nombre"] else P["lila"]
        ax.plot([r["lo"], r["hi"]], [i, i], color=c_, lw=4, solid_capstyle="round")
        ax.scatter([r["ate"]], [i], s=120, color=P["texto"], zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(0, color=P["rosa"], lw=2, ls="--")
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels([r["nombre"] for r in tab], fontsize=8.5)
    ax.set_xlabel("efecto sobre la presión sistólica (mmHg)")
    st.pyplot(fig)
    st.markdown('<div class="note">🌸 Todos los estimadores que respetan el criterio backdoor dan un efecto <b>chico</b>, y los intervalos '
                'están muy cerca de incluir el 0: los datos son compatibles con un efecto pequeño o nulo.</div>', unsafe_allow_html=True)

    # ---- 3.3 Semáforo
    st.markdown("#### 🚦 Pruebas de refutación")
    cols = st.columns(3)
    for col, r in zip(cols, CA["refutaciones"], strict=True):
        cls = "badge-ok" if r["ok"] else "badge-no"
        col.markdown(f'<div class="{cls}">{"🟢" if r["ok"] else "🔴"} {r["nombre"]}<br><span style="font-weight:500;font-size:.85rem">'
                     f'{r["esperado"]}<br>original {fmt(r["original"], 2)} → nuevo {fmt(r["nuevo"], 2)} mmHg</span></div>', unsafe_allow_html=True)
    ev = CA["e_value"]
    st.caption(f"E-value = {fmt(ev['punto'], 2)}: un confusor oculto con asociación ≥ {fmt(ev['punto'], 2)} (en razón de riesgo) con T y con Y "
               "podría explicar todo el efecto. Las refutaciones prueban estabilidad, **no** descartan confusión no observada.")

    # ---- 3.4 CATE
    st.markdown("#### 👩‍🔬 ¿Para quién funciona más? (CATE)")
    cat = CA["cate"]
    e1, e2 = st.columns([1, 1.5])
    with e1:
        ed_c = st.slider("Edad del perfil", 18, 80, 55, key="ec")
        sx = st.radio("Sexo del perfil", ["Hombre", "Mujer"], horizontal=True, key="es")
        fu = st.checkbox("Fuma actualmente", key="ef")
        ig = st.slider("Ratio de ingresos", 0.0, 5.0, 2.5, .1, key="ei")
        tau, tlo, thi = cate(cat["theta"], cat["cov"], ed_c, int(sx == "Mujer"), int(fu), ig)
        st.markdown(f'<div class="card"><div class="l">EFECTO ESTIMADO DE MOVERSE EN ESTE PERFIL</div><div class="big">{fmt(tau, 2)}</div>'
                    f'<div>mmHg · IC 95%: {fmt(tlo, 2)} a {fmt(thi, 2)}</div></div>', unsafe_allow_html=True)
        if tlo <= 0 <= thi:
            st.markdown('<div class="note">⚠️ El intervalo incluye el 0: no podemos afirmar efecto para este perfil.</div>', unsafe_allow_html=True)
    with e2:
        edades = np.arange(20, 81, 2)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for mj, c_, n in [(0, P["cielo"], "Hombres"), (1, P["rosa"], "Mujeres")]:
            r_ = np.array([cate(cat["theta"], cat["cov"], a_, mj, int(fu), ig) for a_ in edades])
            ax.plot(edades, r_[:, 0], color=c_, lw=2.5, label=n)
            ax.fill_between(edades, r_[:, 1], r_[:, 2], color=c_, alpha=.18)
        ax.axhline(0, color=P["suave"], lw=1)
        ax.set_xlabel("edad")
        ax.set_ylabel("efecto (mmHg)")
        ax.legend(frameon=False)
        st.pyplot(fig)
        st.caption("Bandas = IC 95%. Si cruzan el 0, la heterogeneidad no está respaldada estadísticamente: es exploratoria.")

    # ---- 3.5 Simulador do(T=1)
    st.markdown("#### 🎛️ Simulador de política: do(T = 1)")
    st.caption("¿Qué pasaría si un programa lograra que personas hoy inactivas empiecen a hacer actividad? (Ejercicio ilustrativo.)")
    s1, s2 = st.columns([1, 1.4])
    with s1:
        foco = st.selectbox("¿A quiénes se dirige?", ["Todas las personas inactivas", "Solo inactivas de 60 años o más",
                                                      "El 25% con mayor beneficio estimado"])
        N = st.number_input("Población adulta objetivo", 1000, 10_000_000, 100_000, 1000)
        alc_ = st.slider("¿Qué % del grupo se incorpora al programa?", 5, 100, 30, 5)
        costo = st.number_input("Costo por persona incorporada (USD)", 0, 5000, 300, 50)
    th = np.array(cat["theta"])
    inact = df[df.hace_actividad_fisica == 0].copy()
    inact["tau"] = th[0] + th[1] * (inact.edad - 50) + th[2] * inact.mujer + th[3] * inact.fumador_actual + th[4] * inact.ratio_ingresos_imp
    pool = inact
    if foco.startswith("Solo"):
        pool = inact[inact.edad >= 60]
    elif foco.startswith("El 25%"):
        pool = inact[inact.tau <= inact.tau.quantile(.25)]
    with s2:
        if len(pool) < 30:
            st.warning("El grupo es muy chico 🥺")
        else:
            F = np.column_stack([np.ones(len(pool)), pool.edad - 50, pool.mujer, pool.fumador_actual, pool.ratio_ingresos_imp])
            fbar = F.mean(axis=0)
            se = float(np.sqrt(fbar @ np.array(cat["cov"]) @ fbar))
            tau_m = float(fbar @ th)
            part = N * (len(pool) / len(df)) * alc_ / 100
            antes = (pool.presion_sistolica >= 130).mean()
            despues = ((pool.presion_sistolica + pool.tau) >= 130).mean()
            salen = part * (antes - despues)
            k2 = st.columns(3)
            kpi(k2[0], "PARTICIPANTES", f"{part:,.0f}".replace(",", "."), "personas incorporadas", P["lila_c"])
            kpi(k2[1], "BAJA MEDIA POR PERSONA", f"{fmt(tau_m, 2)} mmHg", f"IC 95%: {fmt(tau_m - 1.96 * se, 2)} a {fmt(tau_m + 1.96 * se, 2)}", P["menta_c"])
            kpi(k2[2], "COSTO TOTAL", f"USD {part * costo:,.0f}".replace(",", "."), "del programa", P["durazno_c"])
            st.markdown(f"**Personas que bajarían de 130 mmHg de sistólica:** ≈ {fmt(max(salen, 0), 0)}"
                        + (f" · **costo por persona que sale del rango:** USD {part * costo / salen:,.0f}".replace(",", ".") if salen > 0.5 else ""))
            if tau_m - 1.96 * se <= 0 <= tau_m + 1.96 * se:
                st.markdown('<div class="note">⚠️ El intervalo incluye el 0: con estos datos no podemos asegurar que el programa funcione. '
                            'Habría que confirmarlo con un <b>ensayo aleatorizado</b>.</div>', unsafe_allow_html=True)

    with st.expander("🧮 Simulación con efecto conocido (¿funcionan los métodos?)"):
        sim = CA["simulacion"]
        st.markdown(f"En un mundo simulado donde el efecto **total verdadero** es {fmt(sim['verdad_total'], 2)} mmHg y el **directo** "
                    f"{fmt(sim['verdad_directo'], 2)} mmHg:")
        st.dataframe(pd.DataFrame(sim["estimaciones"], index=["ATE", "IC 2,5%", "IC 97,5%"]).T.round(2), width="stretch")
        st.caption("Ajustar por Z recupera el efecto total; por el mediador queda solo el directo; por el colisionador se sesga (Berkson).")

st.markdown('<div class="footer">Hecho con 💗 para el TP Integrador · Ejercicio académico, no es consejo médico · '
            'Datos: NHANES 2013–2014 (CDC)</div>', unsafe_allow_html=True)
