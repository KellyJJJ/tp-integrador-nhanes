# Guía de estudio: Fases 5 y 6 (Scrum, bitácora, código y deploy)

Respuestas cortas, pensadas para el examen oral.

## Fase 5 · Metodología ágil (Scrum) y bitácora

**¿Qué es Scrum?** Un marco ágil para trabajar en equipo en ciclos cortos, entregando versiones funcionales que se mejoran de a poco, con roles claros y revisión constante.

**¿Qué es una rebanada vertical (*tracer bullet*)?** Una versión mínima que atraviesa **todas** las capas (datos → modelo → app), en lugar de terminar una capa entera antes de empezar la siguiente. Permite detectar problemas de integración temprano.

**¿Cuáles son los 4 roles y qué hace cada uno?**
1. *Project Lead & Scrum Master:* arquitectura, historias de usuario, issues/milestones; aprueba merges a `main` **solo con la firma del QA**.
2. *Backend & ML/Causal:* pipelines, modelado, serialización de modelos.
3. *Frontend & UX/UI:* la app interactiva.
4. *QA & Validation:* tests, control de fuga de datos, estilo, reproducibilidad; emite `[APROBADO]` o `[BLOQUEADO]`.

**¿Qué es el Quality Gate?** Una puerta de calidad **determinística**: ningún cambio entra a `main` si no pasa los tests (`pytest`), el estilo (`ruff`) y no tiene el visto bueno del QA. Acá corre automáticamente en GitHub Actions.

**¿Cómo es el flujo en GitHub?** Issue → rama → commits → Pull Request → revisión del QA (checklist) + CI en verde → merge a `main`.

**¿Qué es la bitácora y en qué se diferencia del README o del historial de commits?** Es el cuaderno de laboratorio: registra **por qué** se decidió cada cosa. El README es el manual (qué es y cómo se corre) y los commits dicen *qué* cambió.

**¿Qué tiene la bitácora?** 5 entradas: (1) marco estratégico e hipótesis, (2) matriz de decisiones estadísticas y supuestos, (3) autopsia de experimentos fallidos, (4) debate causal (cada arco del DAG y amenazas a la validez), (5) trazabilidad y uso de IA.

**Dé un ejemplo de experimento fallido de su proyecto.** Una categoría `Desconocido` de solo 2 personas en tabaquismo disparó el VIF (> 1.000) y la distancia de Cook (≈ 35): se asignó a la categoría más frecuente (VIF máx. 3,2; Cook máx. 0,012). Moraleja: revisar cuántos casos tiene un nivel antes de crear una dummy.

**¿Cómo documenta el uso de IA?** En la Entrada 5: qué se hizo con el asistente, qué prompts se usaron, qué errores se detectaron y qué pruebas determinísticas los cubren.

## Fase 6 · Deploy en producción, código y defensa

**¿Por qué un repositorio modular (`src/`, `app/`, `tests/`, `notebooks/`, `data/`)?** Separa responsabilidades: la lógica reutilizable vive en `src/`, se puede testear sola, y la app y el notebook la importan en vez de duplicarla.

**¿Qué es la reproducibilidad y cómo se logra?** Que otra persona obtenga los mismos resultados: dependencias fijadas (`requirements.txt`), semilla fija (42), instrucciones paso a paso en el README y notebook ejecutable con *Restart & Run All*.

**¿Qué verifican los tests?** Datos (tamaño, sin códigos centinela), **anti-fuga** (partición, medianas/escalado/PCA solo con Train, ningún predictor es el resultado), supuestos de la regresión (VIF y Cook), el criterio backdoor, el E-value, una simulación con efecto conocido y que la probabilidad de la app coincide con la del Pipeline.

**¿Qué es la fuga de datos (*data leakage*)?** Que información del Test (o del resultado) se filtre al entrenamiento, dando resultados artificialmente buenos. Ejemplo: estandarizar con toda la base antes de partir.

**¿Qué es un artefacto y por qué la app no reentrena?** Un archivo producido por el pipeline (modelo, coeficientes, resultados) que la app solo **carga**. Reentrenar en cada visita sería lento, no reproducible y requeriría el entorno pesado de entrenamiento.

**¿Qué hay en `app/artifacts/`?** El preprocesador y la logística (coeficientes + ensamble bootstrap para la banda de incertidumbre), el PCA, los resultados causales (ATE, trampas, refutaciones, E-value), los coeficientes del CATE con su covarianza, y el dataset para explorar.

**¿Por qué una "réplica" del LinearDML?** Para calcular el CATE de **cualquier** perfil sin cargar EconML: se guardan los coeficientes θ y su matriz de covarianza (errores robustos). La réplica coincide con EconML (ATE −1,035 mmHg, IC −1,87 a −0,20).

**¿Qué es Streamlit?** Una librería de Python para armar aplicaciones web interactivas sin escribir HTML/JS; cada vez que el usuario cambia un control, el script se vuelve a ejecutar.

**¿Cómo se despliega?** En Streamlit Community Cloud: se conecta el repo de GitHub, se indica `app/app.py`, y la plataforma instala las dependencias y publica una URL. Cada `push` redeploya.

**¿Qué muestra la app (3 módulos)?** (1) Diagnóstico: filtros, indicadores, distribuciones y plano PCA; (2) Predictivo "What-Is": probabilidad calibrada con banda e importancia por variable para ese caso; (3) Causal "What-If": DAG con chequeo backdoor, ATE, CATE por perfil, semáforo de refutaciones y simulador `do(T=1)`.

**¿Qué defiende cada rol en la defensa oral?** Backend: modelos y causalidad; Frontend: la app y cómo se comunican los intervalos; QA: tests y anti-fuga; Project Lead: descomposición, decisiones y bitácora. (En un proyecto individual: se defienden los cuatro.)
