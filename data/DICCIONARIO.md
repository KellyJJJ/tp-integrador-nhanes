# Diccionario de variables — nhanes_limpio.csv

NHANES 2013-2014 (CDC). Adultos (>= 18 años) con presión arterial medida: **5.712 personas**.
Rol: **T** tratamiento, **Y** resultado, **Z** confusor, **M** mediador, **C** posible colisionador, **Lab** laboratorio/otras.

| Variable | Descripción | Código NHANES | Rol |
|---|---|---|---|
| id | Identificador de persona | SEQN | — |
| hace_actividad_fisica | 1 = hace alguna actividad recreativa moderada o vigorosa (≥ 10 min seguidos), 0 = ninguna | PAQ650, PAQ665 | **T** |
| actividad_vigorosa / actividad_moderada | Las dos preguntas por separado (1/0) | PAQ650 / PAQ665 | T (detalle) |
| presion_sistolica | Promedio de hasta 3 lecturas (mmHg) | BPXSY1-3 | **Y** |
| presion_diastolica | Promedio de hasta 3 lecturas (mmHg); lecturas = 0 descartadas | BPXDI1-3 | Y (alt.) |
| edad | Años | RIDAGEYR | Z |
| sexo | Hombre / Mujer | RIAGENDR | Z |
| raza_etnia | 5 categorías del CDC | RIDRETH1 | Z |
| educacion | 5 niveles | DMDEDUC2 | Z |
| ratio_ingresos | Ingreso familiar / línea de pobreza (0 a 5) | INDFMPIR | Z |
| tabaquismo | Nunca / Ex fumador / Fumador actual | SMQ020, SMQ040 | Z |
| toma_alcohol | 1 = ≥ 12 tragos en el último año | ALQ101 | Z |
| imc | Índice de masa corporal (kg/m²) | BMXBMI | **M** |
| cintura_cm | Circunferencia de cintura | BMXWAIST | M / multicolinealidad |
| peso_kg, talla_cm | Peso y altura | BMXWT, BMXHT | multicolinealidad con IMC |
| salud_autopercibida | Excelente … Mala | HSD010 | **C** candidata (a discutir) |
| hipertension_dx | 1 = alguna vez le dijeron que tiene presión alta | BPQ020 | Cuidado: depende de Y |
| toma_med_presion | 1 = toma medicación antihipertensiva | BPQ050A | Altera la medición de Y |
| diabetes_dx | 1 = diagnóstico de diabetes | DIQ010 | Z / Cuidado |
| min_sedentario_dia | Minutos sentado por día | PAD680 | Lab / otras |
| pulso | Pulsaciones por minuto | BPXPLS | Lab / otras |
| colesterol_total, colesterol_hdl | mg/dL | LBXTC, LBDHDD | Lab (ANOVA/PCA) |
| colesterol_ldl, trigliceridos | mg/dL, **solo submuestra en ayunas** (~55% faltante) | LBDLDL, LBXTR | Lab |
| hemoglobina_glicosilada | % | LBXGH | Lab |
| acido_urico | mg/dL | LBXSUA | Lab |
| peso_muestral | Peso del diseño muestral (no se usa en el TP, se menciona como limitación) | WTMEC2YR | — |

## Qué se hizo
1. Unión por SEQN de demographic + questionnaire + examination + labs.
2. Solo adultos; se descartaron 401 sin lectura de presión (no hay Y).
3. Códigos 7 / 9 / 77 / 99 / 7777 / 9999 ("se negó" / "no sabe") → faltante.
4. Diastólica = 0 → faltante (error de medición, 29-50 casos por lectura).
5. Sin diagnóstico de hipertensión, `toma_med_presion` = 0.
6. Faltantes **no imputados**: el tratamiento queda a tu criterio (Fase 1 del TP).
