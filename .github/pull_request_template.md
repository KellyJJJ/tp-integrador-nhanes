## ¿Qué cambia?
<!-- Una frase. Referenciar el issue: Closes #N -->

## Checklist del QA (Quality Gate)
- [ ] `ruff check .` sin errores
- [ ] `pytest -q` en verde
- [ ] No hay fuga de datos (nada se ajusta con Test)
- [ ] Si cambió el modelo o los datos: se regeneraron los artefactos (`python scripts/export_artifacts.py`)
- [ ] La app corre (`streamlit run app/app.py`)
- [ ] Se actualizó la bitácora si hubo una decisión de ingeniería

**Veredicto del QA:** `[APROBADO]` / `[BLOQUEADO]`
