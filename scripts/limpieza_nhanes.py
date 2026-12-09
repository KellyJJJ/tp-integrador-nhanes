"""Limpieza NHANES 2013-2014: une demographic, examination, labs y questionnaire
(data/raw/) y deja una tabla de adultos con nombres claros en data/nhanes_limpio.csv.
Uso:  python scripts/limpieza_nhanes.py"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA = str(RAIZ / "data" / "raw") + "/"
SALIDA = str(RAIZ / "data") + "/"

# --- 1. Cargar solo las columnas necesarias -------------------------------
demo = pd.read_csv(RUTA + "demographic.csv", usecols=[
    "SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR", "WTMEC2YR"])
exam = pd.read_csv(RUTA + "examination.csv", usecols=[
    "SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXDI3",
    "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST", "BPXPLS"])
labs = pd.read_csv(RUTA + "labs.csv", usecols=[
    "SEQN", "LBXTC", "LBDHDD", "LBDLDL", "LBXTR", "LBXGH", "LBXSUA"])
cuest = pd.read_csv(RUTA + "questionnaire.csv", usecols=[
    "SEQN", "PAQ650", "PAQ665", "PAD680", "SMQ020", "SMQ040", "ALQ101",
    "HSD010", "DIQ010", "BPQ020", "BPQ050A"])

df = (demo.merge(cuest, on="SEQN", how="left")
          .merge(exam, on="SEQN", how="left")
          .merge(labs, on="SEQN", how="left"))
df = df[df["RIDAGEYR"] >= 18].copy()

# --- 2. Codigos centinela -> faltante real --------------------------------
def si_no(s):
    """1 = Si, 2 = No, 7/9 (se nego / no sabe) -> NaN"""
    return s.map({1: 1.0, 2: 0.0})

# --- 3. Variables con nombres claros --------------------------------------
out = pd.DataFrame({"id": df["SEQN"]})
out["edad"] = df["RIDAGEYR"]
out["sexo"] = df["RIAGENDR"].map({1: "Hombre", 2: "Mujer"})
out["raza_etnia"] = df["RIDRETH1"].map({
    1: "Mexicano-americano", 2: "Otro hispano", 3: "Blanco no hispano",
    4: "Negro no hispano", 5: "Otra/multirracial"})
out["educacion"] = df["DMDEDUC2"].map({
    1: "Menos de 9no grado", 2: "9no a 11vo grado", 3: "Secundaria completa",
    4: "Terciario/universitario incompleto", 5: "Universitario completo o mas"})
out["ratio_ingresos"] = df["INDFMPIR"]          # 0 a 5 (5 = 5 o mas veces la linea de pobreza)

# Tratamiento: alguna actividad recreativa (moderada o vigorosa) >= 10 min seguidos
vig, mod = si_no(df["PAQ650"]), si_no(df["PAQ665"])
out["actividad_vigorosa"] = vig
out["actividad_moderada"] = mod
act = pd.concat([vig, mod], axis=1)
out["hace_actividad_fisica"] = np.where(act.max(axis=1) == 1, 1.0,
                               np.where(act.notna().all(axis=1), 0.0, np.nan))
pad = df["PAD680"].replace({7777: np.nan, 9999: np.nan})
out["min_sedentario_dia"] = pad

# Tabaquismo: nunca / ex / actual
fum = pd.Series("Sin dato", index=df.index)
fum[df["SMQ020"] == 2] = "Nunca"
fum[(df["SMQ020"] == 1) & (df["SMQ040"] == 3)] = "Ex fumador"
fum[(df["SMQ020"] == 1) & df["SMQ040"].isin([1, 2])] = "Fumador actual"
out["tabaquismo"] = fum.replace("Sin dato", np.nan)
out["toma_alcohol"] = si_no(df["ALQ101"])        # >= 12 tragos en el ultimo anio
out["salud_autopercibida"] = df["HSD010"].map({
    1: "Excelente", 2: "Muy buena", 3: "Buena", 4: "Regular", 5: "Mala"})
out["diabetes_dx"] = df["DIQ010"].map({1: 1.0, 2: 0.0, 3: 0.0})   # borderline cuenta como no
out["hipertension_dx"] = si_no(df["BPQ020"])
out["toma_med_presion"] = np.where(df["BPQ050A"] == 1, 1.0, 0.0)  # sin dx de hipertension -> no toma

# Presion arterial: promedio de lecturas validas (diastolica = 0 es error de medicion)
sist = df[["BPXSY1", "BPXSY2", "BPXSY3"]]
dias = df[["BPXDI1", "BPXDI2", "BPXDI3"]].replace(0, np.nan)
out["presion_sistolica"] = sist.mean(axis=1)
out["presion_diastolica"] = dias.mean(axis=1)
out["pulso"] = df["BPXPLS"]

# Cuerpo
out["peso_kg"] = df["BMXWT"]
out["talla_cm"] = df["BMXHT"]
out["imc"] = df["BMXBMI"]
out["cintura_cm"] = df["BMXWAIST"]

# Laboratorio
out["colesterol_total"] = df["LBXTC"]
out["colesterol_hdl"] = df["LBDHDD"]
out["colesterol_ldl"] = df["LBDLDL"]            # solo subm. en ayunas
out["trigliceridos"] = df["LBXTR"]              # solo subm. en ayunas
out["hemoglobina_glicosilada"] = df["LBXGH"]
out["acido_urico"] = df["LBXSUA"]
out["peso_muestral"] = df["WTMEC2YR"]

# --- 4. Filtro: sin presion arterial no hay resultado ---------------------
n0 = len(out)
out = out[out["presion_sistolica"].notna()].reset_index(drop=True)
print(f"Adultos: {n0} -> con presion medida: {len(out)}")

out.to_csv(SALIDA + "nhanes_limpio.csv", index=False)

faltan = (out.isna().mean() * 100).round(1).sort_values(ascending=False)
faltan.to_csv(SALIDA + "faltantes_por_variable.csv", header=["pct_faltante"])
print(faltan[faltan > 0].to_string())
print(out["hace_actividad_fisica"].value_counts(dropna=False).to_dict())
print(out["tabaquismo"].value_counts(dropna=False).to_dict())
print(out.groupby("hace_actividad_fisica")[["presion_sistolica","edad","imc"]].mean().round(2))
