"""Contrato de datos del proyecto: rutas, semilla, roles causales y listas de variables.

Todo lo que otros módulos (notebook, app, tests) necesitan saber sobre *qué es cada
variable* vive acá, para que haya una sola fuente de verdad.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "nhanes_limpio.csv"
ARTIFACTS_DIR = ROOT / "app" / "artifacts"

SEED = 42
ALPHA = 0.05
TEST_SIZE = 0.2

# --- Roles causales ---------------------------------------------------------
T_COL = "hace_actividad_fisica"      # tratamiento
Y_COL = "presion_sistolica"          # resultado
M_COL = "imc"                        # mediador (T -> M -> Y)
C_COL = "salud_num"                  # colisionador (T -> C <- Y)
Z_NODES = ["edad", "sexo", "raza", "educación", "ingresos", "tabaquismo", "alcohol"]  # confusores
HET_COLS = ["edad", "mujer", "fumador_actual", "ratio_ingresos"]  # variables del CATE

SALUD_MAP = {"Excelente": 5, "Muy buena": 4, "Buena": 3, "Regular": 2, "Mala": 1}

# --- Variables de los modelos predictivos -------------------------------------
FEATS_NUM = ["edad", "ratio_ingresos", "imc", "cintura_cm", "pulso", "min_sedentario_dia",
             "colesterol_total", "colesterol_hdl", "hemoglobina_glicosilada", "acido_urico"]
FEATS_BIN = ["hace_actividad_fisica", "diabetes_dx"]
FEATS_CAT = ["sexo", "raza_etnia", "educacion", "tabaquismo", "toma_alcohol"]

# Variables numéricas cuya falta se imputa con la mediana de Train
COLS_MED = ["ratio_ingresos", "imc", "cintura_cm", "peso_kg", "talla_cm", "colesterol_total",
            "colesterol_hdl", "hemoglobina_glicosilada", "acido_urico", "pulso", "min_sedentario_dia"]

# Variables numéricas del PCA
PCA_VARS = ["edad", "imc", "cintura_cm", "peso_kg", "talla_cm", "pulso", "colesterol_total",
            "colesterol_hdl", "hemoglobina_glicosilada", "acido_urico", "ratio_ingresos",
            "min_sedentario_dia"]

# Estas variables JAMÁS pueden ser predictores de `hta` (son el resultado o dependen de él)
FORBIDDEN_PREDICTORS = ["presion_sistolica", "presion_diastolica", "hta", "hipertension_dx",
                        "toma_med_presion"]

ETIQUETAS = {
    "edad": "Edad", "ratio_ingresos": "Ingresos", "imc": "IMC", "cintura_cm": "Cintura",
    "pulso": "Pulso", "min_sedentario_dia": "Tiempo sentada/o", "colesterol_total": "Colesterol total",
    "colesterol_hdl": "HDL", "hemoglobina_glicosilada": "Hemoglobina glicosilada",
    "acido_urico": "Ácido úrico", "hace_actividad_fisica": "Actividad física", "diabetes_dx": "Diabetes",
    "sexo": "Sexo", "raza_etnia": "Raza/etnia", "educacion": "Educación",
    "tabaquismo": "Tabaquismo", "toma_alcohol": "Alcohol",
}
