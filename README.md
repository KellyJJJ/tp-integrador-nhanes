# 🌸 Corazón en movimiento

**¿Hacer actividad física baja la presión arterial?** Predicción e inferencia causal con datos de NHANES 2013–2014.

[![Quality Gate](https://github.com/kellyjjj/tp-integrador-nhanes/actions/workflows/ci.yml/badge.svg)](https://github.com/kellyjjj/tp-integrador-nhanes/actions)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-24%20passing-brightgreen)
![Estilo](https://img.shields.io/badge/estilo-ruff-orange)

> **TP Integrador · Estadística Aplicada y Modelos de Regresión** · Universidad Católica Argentina (UCA)
> **App desplegada:** > **App desplegada:** [tp-integrador-nhanes.streamlit.app](https://tp-integrador-nhanes-fkzbtw4tcekmvhzhpul9mq.streamlit.app/) · ... &nbsp;·&nbsp; **Informe:** [`Informe_TP_Integrador_Kelly_Jimenez.pdf`](Informe_TP_Integrador_Kelly_Jimenez.pdf) &nbsp;·&nbsp; **Bitácora:** [`BITACORA.md`](BITACORA.md)

## 👩‍💻 Equipo y roles (Scrum)

Proyecto **individual**. **Kelly Jiménez** asume los cuatro roles formales y los separa en el repositorio:

| Rol | Dónde se ve en el repo |
|---|---|
| 👑 Project Lead & Scrum Master | issues, milestones y Pull Requests; [`docs/ROLES_Y_FLUJO.md`](docs/ROLES_Y_FLUJO.md) |
| ⚙️ Backend & ML / Causal Engineer | `src/tpi/` (datos, modelos, causal), `scripts/` y el notebook |
| 🎨 Frontend & UI/UX Engineer | `app/app.py` (Streamlit) |
| 🔍 QA & Validation Engineer | `tests/`, `ruff`, `.github/workflows/ci.yml` (Quality Gate) |

## 🎯 La pregunta

> *¿Las personas que hacen actividad física tienen menor presión arterial, y cuánto de esa diferencia es efecto real de la actividad y no de la edad, el peso u otros hábitos?*

Dos niveles: **predecir** quién tiene la presión alta, `P(Y | X)`, y **causar**, ¿qué pasa si hacemos que la gente se mueva?, `P(Y | do(T=1))`. Mensaje central: **lo que más predice (la edad) no es lo que hay que mover.**

## 🧭 Las fases

```
Datos NHANES ──► F1 Inferencia y ANOVA ──► F2 Regresión, Gauss-Markov y PCA ──► F3 Torneo de ML y calibración
 (4 tablas)                                                                          │
                                                                                     ▼
              App Streamlit ◄── artefactos (app/artifacts) ◄── F4 DAG, backdoor, DoWhy, DML, refutaciones
```

| Fase | Qué responde | Dónde |
|---|---|---|
| 1 | ¿Hay diferencias entre grupos? ¿Cuánto falta y por qué? | notebook, informe §3 |
| 2 | ¿Se cumplen los supuestos de la regresión? ¿Hay redundancia? | notebook, informe §4 |
| 3 | ¿Quién tiene la presión alta? | notebook, `src/tpi/models.py` |
| 4 | ¿Qué efecto tiene intervenir? | notebook, `src/tpi/causal.py` |
| 5 | Scrum, Quality Gate y bitácora | `BITACORA.md`, `docs/`, CI |
| 6 | Código modular, tests y deploy | este repo + la app |

## 📊 Resultados principales

| | Resultado |
|---|---|
| Muestra | 5.712 adultos (NHANES 2013–2014) · 35,0 % con hipertensión medida |
| Diferencia cruda activos vs. inactivos | −3,83 mmHg (IC 95 %: −4,75; −2,91) |
| Mejor modelo predictivo (logística Ridge) | AUC 0,773 (0,745–0,797) · Brier 0,183 · ECE 0,027 |
| Variable más predictiva (permutación en Test) | **edad** (ΔAUC = 0,16) |
| Efecto causal ajustado (backdoor) | −0,79 (regresión HC3) · −0,86 (IPW) · −1,04 (Double ML) mmHg |
| Autoselección | ≈ 79 % de la diferencia cruda |
| Refutaciones / E-value | 3 de 3 aprobadas · E-value = 1,25 |

El efecto causal es **pequeño y está en el límite de la significancia**; la evidencia de que varía por edad o sexo es débil. Ver el informe para el análisis completo.

## 🗂️ Estructura

```
tp-integrador-nhanes/
├── app/                    # Aplicación Streamlit (consume artefactos, no reentrena)
│   ├── app.py
│   ├── requirements.txt    # dependencias livianas del deploy
│   └── artifacts/          # modelo, PCA, CATE, refutaciones… (generados)
├── src/tpi/                # Código reutilizable
│   ├── config.py           # rutas, semilla, roles de variables
│   ├── data.py             # carga, imputación sin fuga, partición
│   ├── models.py           # pipelines de la Fase 3, ECE, bootstrap
│   ├── causal.py           # ATE, IPW, DML, refutaciones, E-value, simulación
│   ├── dag.py              # DAG, criterio backdoor, CATE (liviano)
│   └── artifacts.py        # exporta los artefactos de la app
├── notebooks/TP_Integrador_NHANES.ipynb   # notebook maestro (Fases 1–4)
├── scripts/                # limpieza_nhanes.py · export_artifacts.py
├── tests/                  # pytest: datos, fuga, causal, contrato de artefactos
├── data/                   # nhanes_limpio.csv, DICCIONARIO.md, raw/ (tablas originales)
├── docs/                   # roles y flujo Scrum, guía de preguntas de examen
├── BITACORA.md             # cuaderno de decisiones (5 entradas)
└── .github/workflows/ci.yml  # Quality Gate: ruff + pytest en cada cambio
```

## ▶️ Cómo reproducirlo

```bash
git clone https://github.com/TU-USUARIO/tp-integrador-nhanes.git && cd tp-integrador-nhanes
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/limpieza_nhanes.py        # data/raw/*.csv  ->  data/nhanes_limpio.csv
python scripts/export_artifacts.py       # data/nhanes_limpio.csv  ->  app/artifacts/
pytest -q                                # tests
ruff check .                             # estilo
streamlit run app/app.py                 # app en http://localhost:8501
```

Para ejecutar el notebook completo (usa DoWhy y EconML): `pip install -r requirements-notebook.txt` y abrir `notebooks/TP_Integrador_NHANES.ipynb` (o subirlo a Google Colab junto con `data/nhanes_limpio.csv`).

## 🚀 Deploy (Streamlit Community Cloud)

1. Subir el repo a GitHub (público).
2. Entrar a <https://share.streamlit.io> con la cuenta de GitHub → **New app**.
3. Repositorio: `TU-USUARIO/tp-integrador-nhanes` · Branch: `main` · **Main file path: `app/app.py`**.
4. En **Advanced settings** elegir **Python 3.12**.
5. **Deploy**. Cada `git push` actualiza la app. Copiar la URL pública en la cabecera de este README.

## 🧪 Calidad (Quality Gate)

Cada cambio dispara **GitHub Actions**: `ruff check .` (estilo/PEP 8) y `pytest -q`. Los tests verifican, entre otras cosas:

- **Datos:** 5.712 adultos, sin códigos centinela, `hta` coincide con su definición.
- **Anti-fuga:** partición estratificada y reproducible; medianas, escalador y PCA calculados solo con Train; ningún predictor es el resultado ni depende de él.
- **Causal:** solo el conjunto `Z` cumple el criterio backdoor; el E-value sigue la fórmula; una simulación con efecto conocido recupera −2,75 mmHg.
- **Contrato de artefactos:** la probabilidad que calcula la app es idéntica a `predict_proba` del Pipeline entrenado.

## ⚠️ Limitaciones

Datos transversales (el orden actividad → presión es un supuesto y hay riesgo de causalidad inversa), actividad autorreportada, posible confusión no observada (dieta, sodio, genética) y sin pesos muestrales de la encuesta. La app es un ejercicio académico, **no** consejo médico.

## 📚 Referencias

Pearl (2009) *Causality* · Chernozhukov et al. (2018) *Double/debiased ML* · VanderWeele y Ding (2017) *E-value* · Sharma y Kiciman (2020) *DoWhy* · Battocchi et al. (2019) *EconML* · Datos: CDC/NCHS, NHANES 2013–2014.
