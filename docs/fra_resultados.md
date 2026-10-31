# Módulo A (FRA): resultados técnicos

Notas de trabajo con métricas y figuras para el informe. Reproducir con:

```bash
python -m src.tabular.train_fra     # modelos y métricas  -> reports/fra_metrics.csv
python -m src.xai.fra_shap          # SHAP y permutation  -> reports/fra_importances*.csv, figuras fra_shap_*
python -m src.xai.fra_sanity        # sanity checks       -> reports/fra_sanity.csv, fra_deletion.png
```

## Datos y split

- 30.717 incidentes (1/6/2011 a 08/2026; un registro por incidente, `Joint CD = 1`).
- Familias: H 11.075 · M 7.884 · T 7.560 · E 3.556 · S 642.
- Split temporal: train 2011-2021 (21.473) · validación 2022-2023 (4.314) · test 2024-2026 (4.930).
- Desbalanceo: `class_weight="balanced"`.

## Métricas (F1 macro / ROC-AUC OvR macro)

| Variables | Modelo | Train | Val | **Test** | ROC-AUC test |
|---|---|---|---|---|---|
| honesto (50) | Regresión logística | 0,428 | 0,379 | **0,401** | 0,766 |
| honesto (50) | LightGBM | 0,780 | 0,443 | **0,441** | 0,794 |
| con fuga (88) | Regresión logística | 0,651 | 0,606 | **0,627** | 0,898 |
| con fuga (88) | LightGBM | 0,886 | 0,657 | **0,674** | 0,918 |

- **Fuga (sección 7.1):** las variables posteriores al accidente suben el F1 de test de 0,441 a 0,674 (+23 puntos). El modelo honesto "empeora en el papel", pero es el único utilizable antes de un accidente.
- **Sobreajuste:** con la configuración inicial (31 hojas, 30 muestras mínimas) train llegaba a 0,90 frente a 0,44 en validación. La regularización elegida en validación (15 hojas, 100 muestras mínimas, `colsample` 0,6, `reg_lambda` 5) baja train a 0,78 sin perder validación. La distancia sigue siendo grande, pero validación y test coinciden (0,443 / 0,441), así que el modelo generaliza a años futuros.
- El techo del modelo honesto es bajo (F1 0,44): las condiciones previas explican la causa solo en parte. Es un resultado en sí mismo.

## SHAP: detección de la fuga

Modelo con fuga, top-10 por media de |SHAP|: **6 de 10 son variables posteriores** (figura `fra_shap_fuga.png`): Accident Type (1.º, con diferencia), First Car Position, has Causing Car Initials, Derailed Loaded Freight Cars, Positive Drug Tests, Causing Car Position. SHAP habría permitido detectar la fuga aunque no se hubiera hecho la clasificación previa de variables.

## SHAP: modelo honesto

Top-10 SHAP: State Code · Maximum Speed · Train Speed · Reporting Railroad Code · Track Type · Equipment Type · Accident Year · Loaded Freight Cars · Empty Freight Cars · Track Class.

- **Posible atajo geográfico/organizativo:** el estado y el ferrocarril que reporta están en el top-4. Pueden reflejar diferencias reales (tipo de tráfico, clima, red) o diferencias de criterio al asignar causas. Quitar `Reporting Railroad Code` baja la validación solo de 0,443 a 0,433, así que aporta poca señal real. Candidato para el antes/después de la sección 7.1.
- **Accident Year** en el top-10 indica deriva temporal en la mezcla de causas.
- **Dependence plot velocidad × clase de vía, familia T** (`fra_shap_dependence_speed_trackclass.png`): con velocidad ~0 la contribución a T es muy negativa (maniobras paradas, más típicas de H); entre 5 y 10 mph en vía de clase 1 (patios) es positiva (descarrilamientos en patio por estado de la vía). Por encima de ~20 mph el efecto se aplana.

## Acuerdo entre métodos

SHAP frente a permutation importance (caída de F1 macro, 5 repeticiones, misma muestra de test): **Spearman 0,69; solapamiento top-10 = 8/10.** Coinciden en lo esencial (velocidades, tipo de equipo, estado, ferrocarril). Difieren en Gross Tonnage y Temperature (más arriba en permutation) frente a Track Type y Accident Year (más arriba en SHAP).

## Sanity checks (sección 6.4)

| Check | Resultado |
|---|---|
| Etiquetas barajadas → F1 test | 0,189 (azar ≈ 0,20) |
| Etiquetas barajadas → ranking SHAP vs real | **Spearman 0,83**; magnitud total 54 % de la real |
| Estabilidad entre semillas (3 modelos) | Spearman 0,997-0,999; top-10 idéntico |
| Deletion (8 variables): orden SHAP vs azar | F1 0,164 vs 0,368 |

Lectura crítica:

- **El ranking SHAP global no supera bien la randomización de etiquetas.** Con etiquetas aleatorias, LightGBM memoriza ruido usando las mismas variables continuas o de alta cardinalidad, y el ranking se parece mucho al real (0,83). Lo que cambia es la magnitud. Por tanto, el ranking global refleja en parte "qué variables permiten particionar los datos" y no solo "qué variables tienen señal". Hay que leerlo junto con este control y con la permutation importance, que sí cae a ~0 con etiquetas aleatorias porque mide rendimiento.
- La estabilidad entre semillas es casi perfecta, pero es un control débil: la semilla solo cambia el submuestreo. Un control más exigente sería entre folds o periodos temporales (pendiente).
- **La fidelidad es buena:** neutralizar variables en orden SHAP degrada el modelo mucho más rápido que al azar.

## Contrafactuales (DiCE, `python -m src.xai.fra_counterfactuals`)

Modelo envuelto como P(T) frente al resto. Se varían solo condiciones operativas (velocidad, clase y tipo de vía, señalización, método de operación, tipo de equipo, hora, toneladas). Tres accidentes de test con T real y P(T) > 0,7; tres contrafactuales por caso (`reports/fra_counterfactuals.csv`).

| Caso | P(T) | Cambios que bajan P(T) por debajo de 0,5 |
|---|---|---|
| 20202 | 0,79 | Track Class X → 3 + Equipment Yard/switching → Cut of cars (0,45); Signalization Not Signaled → Signaled + Equipment → Single Car (0,48) |
| 26532 | 0,84 | Equipment Freight Train → Single Car + Hour 17 → 11 (0,48); Method of Operation → Signal Indication (0,44) |
| 3505 | 0,88 | Track Class 1 → 8 (0,45); Train Speed 10 → 80 mph (0,34) |

Lectura:

- Plausibles y coherentes con el dominio: vía de clase X (excluida de requisitos de mantenimiento) o de clase baja frente a una clase superior; territorio señalizado frente a no señalizado.
- **Poco realistas o no accionables:** subir un mercancías de 10 a 80 mph, o cambiar el tipo de equipo (es la naturaleza del movimiento, no una condición modificable). El método aleatorio de DiCE no impone plausibilidad. Con datos observacionales, el contrafactual describe **la frontera del modelo, no una intervención causal**: "si fuera vía de clase 3, el modelo no diría T" no significa que mejorar la vía hubiera evitado el accidente.
- Casi todos los contrafactuales cambian el tipo de equipo: es una de las variables con más peso.

## Antes/después: quitar variables de contexto (`python -m src.tabular.remove_context`)

Motivación: SHAP pone State Code y Reporting Railroad Code en el top-4, y el puente texto-tabla (`docs/consistencia_resultados.md`) muestra que en los desacuerdos el tabular se apoya en contexto. Se reentrena el LightGBM honesto (misma configuración, early stopping en validación). La alineación se mide con la misma muestra y el mismo método que el puente.

| Variante | Variables | F1 val | **F1 test** | Diferencia test (IC95 bootstrap pareado) | Dominio SHAP principal = familia real | Peso del contexto en \|SHAP\| |
|---|---|---|---|---|---|---|
| Honesto (todas) | 50 | 0,443 | **0,441** | | 29,4 % | 27,8 % |
| Sin estado/ferrocarril | 40 | 0,421 | **0,412** | −0,029 [−0,044; −0,012] | 30,8 % | 14,0 % |
| Sin estado/ferrocarril/calendario | 37 | 0,410 | **0,428** | −0,013 [−0,028; 0,006] | 30,8 % | 6,0 % |

- Las variables de contexto tienen algo de señal real: quitar estado y ferrocarril cuesta unos 3 puntos, significativo. Puede ser señal legítima (cada red tiene un tráfico distinto) o diferencias de criterio entre ferrocarriles al asignar la causa. Quitar también el calendario deja la pérdida en −1,3 puntos, sin significación.
- **El peso del contexto en la explicación baja del 28 % al 6 %**, pero **la alineación de la explicación con la causa casi no cambia** (29 % → 31 %). El nuevo top-5 SHAP es Train Speed, Track Type, Maximum Speed, Equipment Type y Loaded Freight Cars: variables que describen el tipo de operación (patio frente a línea principal, mercancías frente a viajeros), no el mecanismo.
- **Conclusión:** el modelo sin contexto es más defendible ante un stakeholder (no "culpa" a un estado o a un ferrocarril) por un coste pequeño. Sin embargo, el límite de lo que puede explicar un modelo honesto lo marcan las variables previas al accidente, no los atajos.

## Estabilidad entre periodos de entrenamiento (`python -m src.xai.fra_stability`)

LightGBM honesto entrenado en tres ventanas disjuntas (2011-2014: 7.318; 2015-2018: 8.224; 2019-2021: 5.931 accidentes) y comparado sobre la misma muestra de test:

| Comparación | Spearman (50 variables) | Top-10 en común | Spearman por dominio |
|---|---|---|---|
| ventanas entre sí | 0,960-0,969 | 9/10 | 0,94-1,00 |
| cada ventana frente al modelo completo | 0,957-0,965 | 8-9/10 | 0,94-1,00 |

- **State Code** es la variable con más SHAP en las cuatro ventanas, seguida de Maximum Speed. El reparto por dominio también es estable (contexto 28-31 %, T y H ~21-24 % cada uno, S ~3 %).
- **Lectura crítica:** la estabilidad es alta, pero el control de etiquetas barajadas ya daba Spearman 0,83 con el ranking real. Gran parte de lo estable es la *estructura* de las variables (continuas o de alta cardinalidad, útiles para particionar), no solo su señal. Estable no significa correcto: el atajo geográfico es igual de estable en todas las épocas.

## Intentos de mejora con variables nuevas (`python -m src.tabular.improve_fra`)

Variables de dominio previas al accidente, sugeridas por el dependence plot velocidad × clase de vía: exceso sobre el límite de la clase de vía (49 CFR 213.9, límites de mercancías), exceso sobre la velocidad máxima, velocidad relativa, horas totales de servicio, total de vagones, toneladas por vagón y nocturnidad. Se elige por F1 de validación.

| Variante | Variables | F1 val | F1 test | Diferencia en test (IC95) | Dominio SHAP = familia real |
|---|---|---|---|---|---|
| A. Honesto actual | 50 | **0,443** | 0,441 | | 29,4 % |
| B. + variables nuevas | 58 | 0,438 | 0,445 | [−0,007; +0,017] | 21,7 % |
| C. Sin contexto + variables nuevas | 45 | 0,407 | 0,438 | [−0,019; +0,014] | 24,8 % |
| D. B + rejilla (num_leaves, min_child_samples) | 58 | 0,441 | 0,439 | [−0,014; +0,010] | 21,6 % |

- **No mejoran.** LightGBM ya aprende las interacciones velocidad × clase de vía a partir de las variables originales, así que las variables derivadas no aportan información nueva. El modelo actual (A) sigue siendo el elegido.
- La alineación de la explicación con el dominio incluso baja: las variables de velocidad asignadas al dominio H reparten atribución a H también en accidentes de otras familias. Es otra muestra de que la velocidad describe el tipo de operación más que el mecanismo.

## Pendiente

- Nada imprescindible. Opcional: agrupar variables correlacionadas (velocidades, conteos de vagones) para SHAP por grupos.
