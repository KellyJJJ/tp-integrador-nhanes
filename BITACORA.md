# 📓 Bitácora de ingeniería

**Proyecto:** Corazón en movimiento: actividad física y presión arterial (NHANES 2013–2014)
**Autora:** Kelly Jiménez · EAyMR 2026 · UCA

Cuaderno de laboratorio y registro de **decisiones**
Proyecto individual: se asumen los cuatro roles Scrum (Project Lead & Scrum Master · Backend ML/Causal · Frontend · QA), ver [`docs/ROLES_Y_FLUJO.md`](docs/ROLES_Y_FLUJO.md).

---

## Entrada 1 — Marco estratégico e hipótesis
*Firma: Project Lead & Scrum Master*

**Pregunta fundacional.** ¿Las personas que hacen actividad física tienen menor presión arterial, y cuánto de esa diferencia es efecto real de la actividad y no de la edad, el peso u otros hábitos?

Es una pregunta con **dos niveles** que el proyecto distingue a propósito:
- **Predictivo** `P(Y|X)`: ¿quién tiene la presión alta? → Fase 3.
- **Causal** `P(Y|do(T=t))`: ¿qué pasaría si un programa hiciera que la gente se mueva? → Fase 4.

**Mapa conceptual de negocio.** Un programa de salud pública (promover actividad física) tiene costo; antes de invertir interesa saber (a) a quién mirar (predicción) y (b) si mover esa palanca realmente baja la presión (causalidad).

**Selección del dataset.** Se evaluaron varias alternativas divertidas e interesantes (Airbnb Buenos Aires, la encuesta de desarrolladores de Stack Overflow, fútbol, entre otras) y se eligió **NHANES 2013–2014** porque:
- son datos reales de una encuesta nacional (CDC) con cuestionario, examen físico y laboratorio;
- tienen la "fricción" que se pide;
- permiten un tratamiento (actividad física) con **autoselección** clara, un mediador (IMC) y un colisionador defendibles;
- superan largamente el mínimo (N ≥ 1.500; 5.712 adultos y más de 10 variables).

**Hipótesis.**
- **H-descriptiva:** los activos tienen menor presión que los inactivos.
- **H-confusión:** esa diferencia cruda está **inflada** porque los activos son más jóvenes y de menor IMC; el efecto causal ajustado será bastante menor.
- **H-predicción:** la variable más predictiva (edad) no será una palanca de intervención.

**Resultado frente a las hipótesis.** Se confirmaron las tres: −3,83 mmHg crudo contra ≈ −0,8 a −1,2 ajustado (≈ 79 % de autoselección); edad con ΔAUC = 0,16 y actividad física ≈ 0.

---

## Entrada 2 — Matriz de decisiones estadísticas y supuestos
*Firma: ⚙️ Backend ML/Causal y 🔍 QA*

| # | Tema | Qué se testeó | Qué se encontró | Decisión y justificación |
|---|---|---|---|---|
| 1 | Faltantes | Test de razón de verosimilitudes del indicador "falta" sobre covariables siempre observadas | Ninguna variable es MCAR (p < 0,001). Educación: solo se pregunta a ≥ 20 años; LDL y triglicéridos: submuestra en ayunas | **No** borrar filas (sesgaría y perdería > 50 %). Categorías `Desconocido`; mediana **de Train** + indicador para ingresos (posible MNAR); LDL/TG fuera de los predictores |
| 2 | Normalidad (ANOVA) | Shapiro-Wilk, asimetría, Q-Q | Shapiro rechaza siempre con n grande (se demostró por simulación: p = 0,73 con n = 50 y p ≈ 10⁻¹² con n = 5000); asimetría 1,0–1,5 | Evaluar la **forma** (asimetría/Q-Q) y apoyarse en el TCL: el rechazo formal es irrelevante con n grande |
| 3 | Varianzas (ANOVA) | Levene | **No** rechaza (p = 0,21) | El F clásico es válido; se reporta además **Welch** (robusto) y **Kruskal-Wallis** (sin supuestos). Los tres coinciden |
| 4 | Comparaciones múltiples | Tukey y Bonferroni | Fumadores actuales con menos HDL; ex vs. nunca no difieren | Se controla el error por familia (con 3 grupos: 14,3 % de falso positivo sin corregir) |
| 5 | Homocedasticidad (MCO) | Breusch-Pagan, White, gráfico | Se **viola** (el error crece con ŷ) | Los β siguen insesgados pero los EE no: **log(Y)** (reduce la asimetría de 0,83 a 0,26) y **errores robustos HC3** |
| 6 | Normalidad de residuos | Jarque-Bera | Se viola (cola derecha) | Mismo remedio (log); con n grande la inferencia sobre β es robusta por TCL |
| 7 | Independencia | Durbin-Watson | 1,98 | Se reporta por completitud; NHANES no tiene orden temporal ni espacial |
| 8 | Influyentes | Cook (4/n y 0,5), leverage, residuos estudentizados | Cook máx. = 0,012; ninguno supera 0,5 | **No se eliminan**: son personas reales, no errores de carga; se verificó estabilidad con Huber y RANSAC |
| 9 | Multicolinealidad | VIF | Peso 70,6 · IMC 56 · talla 15,9 · cintura 6,1 | Dejar **solo IMC** (resume peso y talla); VIF final máx. = 3,2 |
| 10 | Resultado binario | Definición de `hta` | — | Sistólica ≥ 130 **o** diastólica ≥ 80 (ACC/AHA 2017); se excluyen como predictores la presión, la medicación y el diagnóstico (fuga de la etiqueta) |
| 11 | Mejor modelo | AUC, PR-AUC, Brier, ECE con IC bootstrap | Logística y Random Forest empatan (IC solapados); logística mejor calibrada | Para la app: **logística Ridge** (simple, interpretable, bien calibrada, mejor ECE) |
| 12 | Importancia de variables | MDI vs. permutación (con una columna de ruido puro) | El ruido queda 7º de 18 según MDI y 15º por permutación | Usar **permutación en Test**: el MDI favorece variables continuas de alta cardinalidad |
| 13 | PCA | Kaiser, scree | 5 componentes (68,5 %) | Solo para explorar/visualizar; escalado y rotación **solo con Train** |

---

## Entrada 3 — Autopsia de experimentos fallidos (*Data Autopsy*)
*Firma: 🔍 QA*

### Falla 1 — Una categoría "Desconocido" de 2 personas rompió el modelo de regresión
- **Qué pasó.** Se había tratado el faltante de tabaquismo como una categoría propia `Desconocido`, igual que en educación. Pero solo **2 personas** tenían ese faltante.
- **Síntomas.** Dummies con **VIF superior a 1.000**, un error estándar enorme del intercepto (≈ 170) y una **distancia de Cook máxima ≈ 35** (el umbral grave es 0,5): una sola observación "tiraba" del modelo.
- **Diagnóstico.** Un grupo de 2 casos genera una dummy casi idéntica a una combinación del intercepto: multicolinealidad estructural y apalancamiento extremo.
- **Corrección.** Esos 2 casos (0,03 %) se asignan a la categoría más frecuente (`Nunca`). Resultado: VIF máx. = 3,2 y Cook máx. = 0,012.
- **Qué se aprendió.** "Más categorías explícitas" no siempre es mejor: con grupos minúsculos, la categoría `Desconocido` es degenerada. Conviene revisar cuántos casos tiene cada nivel *antes* de crear una dummy.

### Falla 2 — RANSAC inestable con sus parámetros por defecto
- **Qué pasó.** Para comprobar la robustez de los coeficientes se ajustó RANSAC, y dio valores incoherentes con el resto de los métodos (por ejemplo, un coeficiente de actividad física de ≈ +6 mmHg y sexo con el signo cambiado).
- **Diagnóstico.** Con muchas variables dummy, RANSAC arma sus ajustes iniciales con muy pocas observaciones y puede quedar con subconjuntos que no contienen a las categorías raras.
- **Corrección.** `min_samples = 0,5` (cada ajuste inicial usa la mitad de los datos). Con eso los coeficientes coinciden en signo y orden de magnitud con MCO y Huber.
- **Qué se aprendió.** Una prueba de robustez también necesita ser robusta: si el método de control da algo absurdo, hay que revisar el método antes de culpar a los datos.

### Falla 3 (esperada, y útil) — Modelos que fallan a propósito
- **Árbol sin poda:** AUC 1,00 en Train y 0,61 en Test → sobreajuste puro. La poda por costo-complejidad (`ccp_alpha` por validación cruzada) lo lleva a 25 hojas y AUC 0,75 en Test.
- **Naive Bayes Gaussiano:** AUC 0,71 pero **ECE 0,31** y Brier (0,326) peor que la línea base (0,228). Causa: IMC y cintura están correlacionados (≈ 0,85–0,9) y viola la independencia condicional, así que cuenta la misma evidencia varias veces y empuja las probabilidades a los extremos. Se descartó para la app.

### Falla 4 (de código) — `CategoricalNB` se caía con categorías no vistas
- **Qué pasó.** El `OrdinalEncoder` con `unknown_value=0` choca con una categoría real codificada como 0 y lanza error.
- **Corrección.** `unknown_value=-1` seguido de un recorte a 0 (`FunctionTransformer`) y `min_categories` en el modelo.

---

## Entrada 4 — Formalización del debate causal
*Firma: ⚙️ Backend ML/Causal*

**Estimando.** `ATE = E[Y|do(T=1)] − E[Y|do(T=0)]`, con T = actividad física recreativa (sí/no) e Y = presión sistólica (mmHg).

### Justificación de cada arco del DAG

| Arco | Por qué es plausible |
|---|---|
| edad → T | con la edad baja la actividad física recreativa |
| edad → Y | la presión sube con la edad (el coeficiente más claro del modelo) |
| sexo → T, sexo → Y | diferencias de hábitos y de presión entre hombres y mujeres |
| raza/etnia → T, → Y | determinantes sociales y de salud que afectan ambas |
| educación, ingresos → T, → Y | más recursos y tiempo para moverse; mejor acceso a salud |
| tabaquismo, alcohol → T, → Y | hábitos de vida agrupados; afectan la presión directamente |
| T → Y | efecto directo (vasos, tono vascular) |
| T → IMC → Y | moverse reduce el IMC y el IMC sube la presión: **mediador** |
| T → salud autopercibida ← Y | moverse mejora cómo uno se siente y tener la presión alta la empeora: **colisionador** |
| U → T, U → Y (punteado) | dieta/sodio, genética y salud basal: **no observados** |

### Criterio backdoor
- **Conjunto válido:** solo **Z** (edad, sexo, raza, educación, ingresos, tabaquismo, alcohol): ningún elemento es descendiente de T y bloquea todas las puertas traseras. Verificado por código (d-separación, `tests/test_causal.py`).
- **IMC (mediador):** ajustarlo bloquea parte del efecto → estima solo el directo (en la simulación: −2,11 en vez de −2,75).
- **Salud autopercibida (colisionador):** ajustarla abre un camino espurio (sesgo de Berkson; en la simulación: −6,32 en vez de −2,75).

### Amenazas a la validez interna
1. **Confusión no observada (U).** Dieta, sodio, genética. El supuesto "dado Z, U no importa" **no es testeable**. El **E-value = 1,25** indica que un confusor débil bastaría para explicar todo el efecto.
2. **Causalidad inversa.** Es un corte transversal: quienes ya tienen la presión alta pueden moverse menos (o los médicos les indican moverse). El orden T → Y es un supuesto.
3. **Medición.** La actividad es autorreportada; la presión es el promedio de hasta 3 lecturas en una sola visita.
4. **Selección y generalización.** Sin pesos muestrales; datos de EE. UU. de 2013–2014.
5. **Positividad.** Se verificó: el propensity score va de 0,12 a 0,85 con buen solapamiento, y tras IPW ninguna covariable queda desbalanceada (|SMD| ≤ 0,1).

**Refutaciones.** Placebo (≈ 0), causa común aleatoria (sin cambio) y submuestra del 80 % (estable): 3 de 3 aprobadas. Prueban estabilidad del procedimiento, **no** descartan U.

**Conclusión del debate.** El efecto de la actividad es **pequeño y en el límite de la significancia** (−0,79 a −1,04 mmHg); confirmarlo exigiría un diseño longitudinal o un ensayo aleatorizado.

---

## Entrada 5 — Trazabilidad y uso de asistentes de IA
*Firma: 🔍 QA y 👑 Project Lead*

El proyecto se desarrolló **en conjunto con un asistente de IA (Claude, de Anthropic)**, trabajando en diálogo: la autora definió el tema, eligió el dataset, formuló las preguntas y revisó e interpretó los resultados; el asistente ayudó a escribir y ejecutar el código, a armar el notebook y la app, y a explicar (y entender) los conceptos.

**Errores detectados en el proceso y cómo se atraparon.** El trabajo del asistente no se aceptó "a ciegas": los errores se descubrieron ejecutando todo de punta a punta y con pruebas.
- Una categoría degenerada de 2 casos disparó el VIF y la distancia de Cook (Entrada 3) → se detectó con los diagnósticos de la Fase 2 y hoy lo cubre un test de que el VIF y Cook se mantienen bajos.
- Un RANSAC con valores absurdos → se detectó al comparar con MCO y Huber.
- Una expectativa inicial equivocada (se esperaba que Levene rechazara; los datos dijeron que no) → se corrigió la narrativa para que el texto describa lo que los datos muestran.
- Un valor esperado mal calculado a mano en un test del E-value → lo atrapó el propio test y se reescribió comparando contra la fórmula.

**Pruebas determinísticas creadas** (`tests/`, 24 tests, corren en cada cambio vía GitHub Actions): tamaño y contenido de los datos, ausencia de códigos centinela, partición estratificada y reproducible, **anti-fuga** (medianas, escalador y PCA solo con Train; ningún predictor es el resultado), criterio backdoor, fórmula del E-value, recuperación de un efecto conocido en una simulación y coincidencia exacta entre la probabilidad de la app y la del Pipeline entrenado.

**Criterio de uso.** Toda cifra del informe sale del código y es reproducible con semilla 42.
