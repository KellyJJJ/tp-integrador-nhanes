# Roles y flujo de trabajo (Scrum)

Proyecto individual: **Kelly Jiménez** asume los cuatro roles. Lo importante es que las **responsabilidades estén separadas**
y que el flujo del equipo se respete igual: nadie (ni siquiera uno mismo) integra a `main` sin pasar la puerta de calidad.

## Los 4 roles

| Rol | Responsabilidad | Evidencia en el repo |
|---|---|---|
| 👑 Project Lead & Scrum Master | Descomponer el proyecto en rebanadas verticales, definir historias de usuario, administrar issues y milestones, **aprobar merges solo con la firma del QA** | issues, milestones, PRs |
| ⚙️ Backend & ML / Causal | Pipelines limpios, modelado (scikit-learn, statsmodels, DoWhy, EconML), serializar modelos y estructuras (`joblib`, `json`) | `src/tpi/`, `scripts/`, notebook |
| 🎨 Frontend & UI/UX | App interactiva, claridad visual, intervalos de confianza y grafo | `app/app.py` |
| 🔍 QA & Validation | Tests (`pytest`), control de fuga de datos, reproducibilidad, PEP 8 (`ruff`), veredicto `[APROBADO]`/`[BLOQUEADO]` | `tests/`, CI, PR template |

## Rebanadas verticales (*tracer bullets*) y milestones

Primero una versión mínima que atraviesa todo (datos → modelo → app), después se profundiza.

| Milestone | Historia de usuario (ejemplo) | Entregable |
|---|---|---|
| M1 · Datos | "Como analista quiero una tabla limpia y documentada" | `nhanes_limpio.csv`, diccionario, tests de datos |
| M2 · Inferencia y regresión | "Quiero saber si las diferencias son reales y si el modelo es confiable" | Fases 1 y 2 en el notebook |
| M3 · Predicción | "Quiero ordenar personas por riesgo con probabilidades calibradas" | Fase 3, modelo exportado |
| M4 · Causal | "Quiero saber qué efecto tendría intervenir" | Fase 4, `causal.json` |
| M5 · Producto | "Quiero una app para explorar, predecir y simular" | `app/`, deploy |

## Flujo con GitHub

```
issue ──► rama (feature/xxx) ──► commits ──► Pull Request ──► QA revisa el checklist
                                                    │               │
                                          CI: ruff + pytest     [APROBADO] ──► merge a main
```

- **Regla de oro:** nunca se hace merge a `main` sin `[APROBADO]` del QA **y** CI en verde.
- **Definition of Done:** código con estilo y tests, sin fuga de datos, artefactos regenerados, documentación y bitácora al día.
