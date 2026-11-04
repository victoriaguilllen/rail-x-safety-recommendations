# Módulo B (texto CIAF): resultados técnicos

Notas de trabajo con métricas para el informe. Reproducir con:

```bash
python -m src.text.build_dataset      # texto + etiquetas -> data/processed/text_dataset.parquet
python -m src.text.train_baseline     # TF-IDF + LR       -> reports/text_baseline_*.csv
python -m src.text.train_embeddings   # e5 + LR           -> reports/text_embeddings_*.csv
python -m src.xai.text_global         # términos y atajos -> reports/text_baseline_top_terms.csv
python -m src.xai.text_global_ig      # IG agregado       -> reports/text_embeddings_top_words.csv
python -m src.text.mask_shortcuts     # antes/después     -> reports/text_masking_before_after.csv
python -m src.xai.text_sanity         # sanity checks     -> reports/text_sanity*.csv, text_deletion.png
python -m src.xai.text_insights       # 7.2               -> reports/text_category_evolution.csv, text_gaps.csv...
python -m src.text.compare_models     # IC95 bootstrap    -> reports/text_model_comparison.csv
python -m src.text.temporal_shift     # cambio temporal   -> reports/text_temporal_shift.csv
python -m src.text.improve            # mejoras           -> reports/text_improve.csv (~30 min la 1.ª vez)
python -m src.text.zero_shot          # zero-shot         -> reports/text_zero_shot.csv
```

`src.xai.text_local.TextExplainer` (contribución por fragmento, IG, SHAP, informes similares) es una librería que usan el notebook de XAI y el caso Angrois.

## Datos y split

- 376 PDFs descargados de la ERA; 299 informes con texto utilizable y etiquetas (C1-C7). Se excluyen las resoluciones `RS-*` del Pleno, que solo contienen recomendaciones. Angrois (ES-2566) queda fuera del entrenamiento y se reserva para el caso de estudio.
- Entrada del modelo: resumen, hechos, análisis y causas. Nunca la sección de recomendaciones.
- Etiquetas: anotación manual en la muestra estratificada (169 recomendaciones de 69 informes, `annotations/manual_annotation.csv`) y LLM en el resto. En `labels.csv` la anotación manual sustituye a la del LLM donde existe (`source = manual`).

### Acuerdo manual vs LLM (`python -m src.labeling.agreement`, `reports/kappa.csv`)

| Nivel | n | kappa de Cohen |
|---|---|---|
| Recomendación, categoría principal (8 clases con NINGUNA) | 169 | **0,918** |
| Informe · C1 Infraestructura | 69 | 0,951 |
| Informe · C2 Señalización | 69 | 0,889 |
| Informe · C3 Material rodante | 69 | 0,948 |
| Informe · C4 Formación | 69 | 1,000 |
| Informe · C5 Procedimientos | 69 | 0,933 |
| Informe · C6 SGS y organización | 69 | **0,756** |
| Informe · C7 Pasos a nivel | 69 | 1,000 |

- 12 desacuerdos de 169 en la categoría principal. 5 implican a C6 (3 con C4, 1 con C2, 1 con C5) y 2 son C2/C5, fronteras que la guía resuelve con reglas (regla 3, «SGS como vehículo»; regla 8, regulación). Ejemplo: ES-5060/1, que la guía usa como ejemplo de C6, la anotación manual lo pone en C4 (el contenido es la recuperación de habilitaciones del personal). Los otros 5: C2/C3 (2, ES-873), C1/C3 (2, ES-0308) y C3/C5 (1, ES-10137/3). Incluyendo las categorías secundarias, cambian las etiquetas por informe de 11 informes (6 de ellos en C6).
- C6 es a la vez la categoría con menos acuerdo humano-LLM y la que peor predice el modelo (AUC test más bajo): su frontera es difusa también para las personas.
- Lectura: con kappa > 0,8 en todas las categorías salvo C6, las etiquetas del LLM son utilizables; la incertidumbre de C6 se arrastra a sus métricas.
- Todo el módulo B se regeneró con el `labels.csv` final.
- Split temporal: train 2006-2012 (208) · validación 2013-2015 (41) · test 2016+ (49).
- Hay dos evaluaciones: el split temporal y una CV estratificada multietiqueta de 5 folds (out-of-fold sobre 298 informes).
- **C** se elige con una CV de 3 folds sobre train+validación. Con solo 41 informes, la validación temporal por sí sola era demasiado ruidosa para elegir C.

## Métricas (F1 macro / ROC-AUC macro)

| Modelo | Train | Val | **Test** | AUC test | F1 OOF | AUC OOF |
|---|---|---|---|---|---|---|
| TF-IDF + LR (C = 0,3) | 0,837 | 0,377 | **0,414** | 0,743 | 0,634 | 0,909 |
| TF-IDF + LR, texto enmascarado (C = 3) | 0,952 | 0,482 | **0,377** | 0,766 | 0,680 | 0,925 |
| e5-base fragmentos + LR (C = 0,003) | 0,809 | 0,511 | **0,589** | 0,777 | 0,680 | 0,922 |
| e5-base, texto enmascarado (C = 0,03) | 0,982 | 0,543 | **0,533** | 0,745 | 0,687 | 0,919 |

AUC por categoría del modelo de embeddings (test temporal): C1 0,93 · C2 0,71 · C3 0,84 · C4 0,83 · C5 0,69 · **C6 0,46** · C7 0,97. En CV: 0,88-0,96.

**Incertidumbre del test** (49 informes; `python -m src.text.compare_models`, bootstrap pareado de 1.000 réplicas, cada modelo con su C de la tabla principal):

| | F1 test | IC95 |
|---|---|---|
| TF-IDF | 0,414 | [0,35; 0,47] |
| embeddings | 0,589 | [0,49; 0,68] |
| embeddings − TF-IDF | **+0,175** | **[0,08; 0,26]** |
| TF-IDF enmascarado − TF-IDF (mismo C) | −0,002 | [−0,02; 0,02] |
| embeddings enmascarado − embeddings (mismo C) | −0,003 | [−0,13; 0,12] |

Con este tamaño de test, diferencias de F1 por debajo de ~0,1 no son concluyentes. La ventaja de los embeddings sí lo es.

- En el split temporal, los embeddings ganan con claridad (+17,5 puntos de F1 en test). En la CV aleatoria la diferencia es menor (0,680 frente a 0,634).
- **La causa principal de la distancia entre CV y test temporal es el cambio de distribución de las etiquetas**, no los atajos (ver la evolución temporal más abajo). En 2006-2009 hay 154 informes, el 56 % con C7 y el resto de categorías casi a cero. En el test (2016+) dominan C4, C5 y C6. El train temporal aprende sobre todo la época antigua.
- **C6 (SGS y organización)** es la categoría más débil en el split temporal (AUC test 0,46): casi no existe en el periodo de entrenamiento.
- El C óptimo de los embeddings es muy pequeño (0,003): hace falta regularizar mucho con 768 dimensiones y unos 250 informes.

## Mejora guiada por la XAI: enmascarar atajos (7.1)

- `text_global` detecta 10 de los 140 términos principales (20 por categoría) que son contexto y no contenido: identificadores de señal (`s1`, `salida s1`, `senal s2`), años y fechas (`2015`, `dia 14`), distancias (`800 metros`, `000 km`). Se concentran en C6 (5) y C4 (3).
- `mask_shortcuts` sustituye números, meses, organismos y topónimos por marcadores (`NUM`, `MES`, `ORG`, `LUGAR`) y reentrena con el mismo protocolo.
- **Resultado:** los atajos en el top-20 bajan de 10 a 0. El rendimiento no cambia de forma significativa: con el mismo C, la diferencia en test es −0,002 (IC95 [−0,02; 0,02]); con el C que elige la CV para el texto enmascarado (3), el OOF sube de 0,634 a 0,680 y el test baja de 0,414 a 0,377. Las explicaciones quedan más limpias sin coste. Siguen en el top-20 algunos marcadores con contenido real (`num mm` en C1: medidas de vía).
- **Modelo de embeddings** (`mask_shortcuts --embeddings`): IG sobre Angrois señala topónimos e identificadores en el fragmento que más empuja C2, así que se repitió el experimento. Con el mismo C la diferencia es nula (−0,003, IC95 [−0,13; 0,12]). Enmascarar es **neutro** en los dos modelos.
- **Atajos que el enmascarado no quita:** términos de incidentes concretos (`jefa`, `silla`, `acta semanal`, `dos locomotoras`). Es sobreajuste a casos particulares, coherente con un F1 de train de 0,84-0,98.

## XAI global del modelo de embeddings: IG agregado (`python -m src.xai.text_global_ig`)

Para cada categoría: los 15 fragmentos que más la empujan (informes de train + val con la categoría), IG con 100 pasos, subpalabras unidas en palabras y suma por palabra (presente en 3 o más fragmentos, sin palabras vacías). Resultado en `reports/text_embeddings_top_words.csv` y comparación en `reports/text_global_comparison.csv`.

| Cat. | Palabras principales (embeddings + IG) | Top-20 común con TF-IDF |
|---|---|---|
| C1 | descarrilamiento, vía, carril, descarrilado, mm, pk, traviesas, inspección, desvío, tolerancia | 6 |
| C2 | señal, vacío, *barcelona*, asfa, parada, señales, estación, anuncio, indicación, *operadora* | 5 |
| C3 | grasa, eje, cajas, mantenimiento, rodamiento, temperatura, rotura, caldeo | 4 |
| C4 | ctc, señal, locomotora, horas, maquinista, auxiliar, rebase, declaración, autorización | 2 |
| C5 | trabajos, ctc, cto, encargado, electrificación, semanal, telefonema, declaración | 4 |
| C6 | ***continental***, horas, circulación, formación, ***pradell***, habilitación, ***marcafalset***, maquinista, *15* | 0 |
| C7 | accidente, arrollamiento, vía, víctima, paso, arrollada, imprudencia | 4 |

- Los dos modelos coinciden en el vocabulario técnico central (0-6 de 20 palabras por categoría). Los embeddings dan más peso a términos del procedimiento (`ctc`, `autorización`, `declaración`).
- **Los embeddings también tienen atajos**, en cursiva en la tabla: topónimos, operadores e identificadores. El detector de `text_global` cuenta 11 en los embeddings frente a 10 en el TF-IDF, pero se queda corto: su lista de topónimos no incluye `pradell` ni `marcafalset`.
- **C6 es el caso más claro de memorización:** tres de sus siete palabras principales son nombres propios: Pradell y Marçà-Falset (estaciones de la línea 210 Miraflores-Tarragona) y la empresa ferroviaria Continental Rail. Pradell aparece en 3 informes, **todos con C6** (ES-1437 de 2012, ES-5433 de 2017 y ES-10479 de 2023: descarrilamientos repetidos en el mismo tramo). Continental Rail aparece en 9 informes, 3 de ellos con C6. Con muy pocos informes de C6 en el entrenamiento, el modelo aprende *qué accidentes* tenían C6, no *qué hallazgos* llevan a C6. Es coherente con que C6 sea la categoría peor en el test temporal (AUC 0,46).
- Lo que para el modelo es un atajo es, a la vez, un posible insight de dominio: **sucesos repetidos en el mismo tramo con recomendaciones de SGS en 2012, 2017 y 2023**, en la línea del análisis de recurrencias (7.2). Hay que leer los tres informes antes de afirmar nada.
- Matiz respecto al enmascarado: enmascarar topónimos, organismos y números no mejoró el test de los embeddings. El problema de C6 no es solo de topónimos, sino de tener pocos ejemplos.

## Intentos de mejora del modelo (`python -m src.text.improve`)

Regla fijada antes de mirar el test: gana la variante con mejor F1 out-of-fold; si hay empate (< 0,01), decide el F1 de validación. El test se informa, pero no se usa para elegir.

| Variante | C | F1 OOF | F1 val | F1 test | AUC test | Diferencia en test frente a la actual (IC95) |
|---|---|---|---|---|---|---|
| 1. e5-base, media de fragmentos (actual) | 0,003 | 0,680 | 0,511 | 0,589 | 0,777 | |
| 2. TF-IDF | 0,3 | 0,634 | 0,377 | 0,414 | 0,743 | [−0,26; −0,08] |
| 3. Conjunto 1 + 2 | | **0,688** | **0,517** | 0,570 | 0,783 | [−0,05; +0,01] |
| 4. e5-base solo análisis + causas | 0,003 | 0,669 | 0,426 | 0,568 | 0,779 | [−0,07; +0,02] |
| 5. e5-base media + máximo | 0,003 | 0,682 | 0,482 | 0,584 | 0,756 | [−0,05; +0,04] |
| 6. e5-large (C en el interior de la rejilla ampliada) | 0,001 | 0,659 | 0,501 | 0,597 | 0,772 | [−0,05; +0,06] |
| 7. Conjunto 6 + TF-IDF | | 0,657 | 0,465 | 0,590 | 0,774 | [−0,04; +0,04] |

- Ninguna variante mejora de forma significativa. La regla elegiría el conjunto e5-base + TF-IDF, que gana por +0,008 en OOF (por debajo del margen de empate) y +0,006 en validación, y en test queda en 0,570, dentro del ruido.
- **Decisión: se mantiene e5-base.** La ganancia del conjunto es menor que el margen de empate y no se confirma en test. Además, el modelo simple conserva la explicación exacta por fragmento, que es la explicación más fiable del proyecto (ver sanity checks).
- **Zero-shot con las definiciones de la guía** (`python -m src.text.zero_shot`): cada informe se puntúa por la similitud entre sus fragmentos y la definición de cada categoría (e5, prefijo "query:"), sin entrenar pesos. La idea es que no hereda las prevalencias de la época de entrenamiento.
  - Solo: AUC en todo el corpus C1 0,86, C2 0,82, C3 0,89, C4 0,75, C5 0,74, C6 0,81, C7 0,48 (los pasos a nivel no se parecen a su definición). En test, F1 0,537 y AUC de C6 0,53. No basta.
  - Supervisado + puntuaciones zero-shot: F1 OOF 0,681 frente a 0,680 y validación 0,511 frente a 0,511, es decir, empate. En test da **0,636** frente a 0,589 (IC95 de la diferencia [−0,011; +0,138]).
  - **No se adopta**: la regla previa no lo elige (empate en OOF y en validación), y quedárselo por su test sería seleccionar con el test. Es la línea más prometedora para cuando haya más informes recientes con los que validar.
- Un encoder 3 veces mayor (e5-large) tampoco ayuda: con unos 250 informes, el límite son los datos (pocos informes recientes y cambio de distribución), no la representación.

## Acción sobre el cambio de distribución temporal (`python -m src.text.temporal_shift`)

La XAI y los insights señalan que el problema principal del test temporal es el cambio de prevalencias. Se prueban correcciones sobre el modelo de embeddings (C = 0,003), ajustadas solo con train y validación:

| Método | F1 val | **F1 test** | AUC test | Diferencia vs base (IC95) |
|---|---|---|---|---|
| Base (train 2006-2012, umbral 0,5) | 0,511 | **0,589** | 0,777 | |
| Corrección de prior con la prevalencia de validación | 0,373 | 0,539 | 0,777 | −0,050 [−0,146; 0,054] |
| Pesos de recencia (tau = 2 años) | 0,589 | 0,609 | 0,780 | +0,020 [−0,068; 0,119] |
| Umbral por categoría elegido en validación | 0,655 | 0,652 | 0,777 | +0,063 [−0,043; 0,169] |
| Recencia + umbrales | 0,681 | 0,623 | 0,780 | +0,034 [−0,056; 0,135] |
| Reentrenar con train + val (2006-2015) | (dentro del entrenamiento) | **0,627** | **0,803** | +0,038 [−0,003; 0,083] |

- **Ninguna corrección es significativa**, aunque los umbrales elegidos en validación (+0,06) y el reentrenamiento (+0,04, casi significativo) apuntan en la buena dirección. El cambio de distribución es continuo: la prevalencia de validación (2013-2015) está a medio camino entre train y test (C6: 0,04 → 0,22 → 0,51), así que lo calibrado en validación se queda corto. La corrección de prior empeora: al imponer la prevalencia de 2013-2015, C7 deja de predecirse.
- **Lo más robusto es reentrenar con los informes más recientes** (+0,04 de F1, +0,03 de AUC, IC95 casi por encima de 0). Recomendación de uso para la AITAT: reentrenar el modelo periódicamente; el modelo final del repositorio ya se entrena con train + validación.

## Sanity checks y evaluación de las explicaciones (6.4)

Modelo: embeddings + LR. `reports/text_sanity.csv` (fragmentos, todos los informes) y `reports/text_sanity_tokens.csv` (IG sobre 8 fragmentos).

| Check | Resultado | Lectura |
|---|---|---|
| Fidelidad por fragmentos (deletion, test) | área 0,281 (más contribuyentes primero) frente a 0,364 (azar) | Las contribuciones señalan los fragmentos que de verdad sostienen la predicción |
| Contrafactual mínimo | quitar 1 fragmento cambia la predicción solo en el 6 % de los casos; mediana: hay que quitar el 37 % de los fragmentos | La evidencia está repartida por todo el informe (media de fragmentos): no hay una "frase decisiva" |
| Randomización de etiquetas | Spearman con las contribuciones originales −0,06; F1 OOF 0,18 (frente a 0,68) | Pasa: con etiquetas barajadas la explicación pierde la estructura |
| Randomización de la cabeza lineal | Spearman −0,05 | Pasa (referencia trivial) |
| Estabilidad (5 folds × 3 semillas) | Spearman medio 0,89 (mínimo 0,84) | Explicaciones estables entre reentrenamientos |
| Randomización del encoder en cascada (IG) | Spearman con IG original: 0,50 (última capa) → 0,22 (4 capas) → 0,04 (12 capas) | Pasa: IG depende de los pesos aprendidos |
| Fidelidad por token (borrar el 10 % de tokens con más IG) | f_k 6,84 → 3,68 (top IG) frente a 6,68 (azar) | IG identifica los tokens que importan |
| IG frente a SHAP por token (SHAP con 500 evaluaciones) | Spearman 0,26; 2 de 10 tokens en común en el top-10 | Acuerdo bajo, pero en parte artefacto de SHAP (ver convergencia) |
| Convergencia de SHAP (8 fragmentos, `text_ig_shap_convergence.csv`) | Spearman IG-SHAP 0,26 / 0,31 / 0,34 y top-10 común 2,0 / 3,0 / 3,6 con 500 / 2.000 / 6.000 evaluaciones; tokens con valor propio 13 % / 29 % / 52 % | Con 500 evaluaciones, SHAP da el mismo valor a grupos de tokens. El acuerdo sube en 8 de 8 fragmentos de 500 a 2.000 y en 6 de 8 de 2.000 a 6.000, y se estabiliza en un nivel moderado (~0,34) |
| Convergencia de IG (150 pasos) | delta medio 0,12 (≈ 2 % de f_k) | Completitud satisfecha de forma aproximada |

- **Corrección:** la primera versión de `ig_vs_shap` desalineaba IG y SHAP un token, porque suponía 3 tokens de prefijo para "passage:" cuando son 2. Daba Spearman 0,20 y 0 tokens en común en el top-10. Tras corregirlo, el acuerdo sigue siendo bajo con 500 evaluaciones de SHAP (0,25) y mejora con más presupuesto.
- **Conclusión de fiabilidad:** el nivel de explicación fiable del modelo principal es el **fragmento** (exacto, fiel, estable y pasa la randomización). El nivel **token** es orientativo: IG es fiel y pasa la randomización del encoder, pero su acuerdo con SHAP es moderado incluso con mucho presupuesto.

## Insights de dominio (7.2)

- **Evolución** (`reports/figures/text_category_evolution.png`): C7 (pasos a nivel y terceros) pasa del 56 % de los informes en 2006-2009 a 0 % en 2022-2026. C5 (procedimientos) pasa del 5 % al 85 % y C6 (SGS) del 1 % al 62 %. Hipótesis por verificar: se investigan menos arrollamientos y más sucesos con enfoque sistémico (Directivas de seguridad ferroviaria 2004/49/CE y 2016/798). También cambia el número de informes por periodo, de 154 a 13.
- **Recomendaciones recurrentes.** Tres aproximaciones, de menos a más fiable:
  1. *Similitud con los resúmenes ERAIL (en inglés):* 21 de 595 recomendaciones repiten casi literalmente otra de 2 o más años antes, pero casi todas son plantillas (C7 de 2006-2009 o "No recommendations are made"). No sirve.
  2. *Similitud con el texto en español de los PDFs* (719 recomendaciones de 289 informes, separadas por número de recomendación y sin destinatarios): con coseno ≥ 0,5 y 3 o más investigaciones a lo largo de 4 o más años, queda **una familia**: adecuar la señalización de los caminos de acceso a pasos a nivel (2008, 2009, 2014, 2017). Con 2 o más investigaciones hay 4 familias (traviesas de madera 2011-2015, visibilidad de una señal 2012-2015...).
  3. ***Reiteraciones explícitas*** (`reports/text_explicit_reiterations.csv`): la propia CIAF escribe "se reitera la recomendación del expediente…" o "se insiste en la aplicación de la recomendación…". **12 informes (2009-2017) reiteran 17 recomendaciones anteriores**, en su mayoría citando el expediente: 24/11, 63/2010 y 51/2012 (gestión de alarmas, reiterada en 2012), 28/2012 y 74/2012 (mantenimiento del material, 2013), 32/11-1 (traviesas de madera, 2015), 28/15-2 (SGS de una empresa ferroviaria, 2015), 10/2016-1 y -2 (línea 210, tramo Flix-Reus, 2017), 43/16-1 (Busdongo, 2017)... Por categoría del informe: C4 7, C6 7, C5 6, C3 4, C1 4, C7 3. Es la señal más directa de recomendaciones que no se implementaron a tiempo. Aparte hay 23 informes que "insisten en la aplicación de medidas existentes" (sin citar una recomendación) y 4 que hablan de "reiteración de accidentes" en un tramo.
  - **Conexión con la XAI:** ES-5433 (2017) reitera dos recomendaciones de 2016 sobre la línea 210, la misma línea de Pradell y Marçà-Falset, los nombres propios que el modelo de embeddings usa para C6. El atajo del modelo apunta a un problema real y recurrente en esa línea.
  - **Límite:** no aparece ninguna reiteración explícita después de 2017. Puede deberse a que el seguimiento pasó a la AESF, a un cambio de redacción o a la segmentación de los informes recientes. Habría que comprobarlo leyendo los informes; no es evidencia de que dejaran de repetirse recomendaciones.
- **Huecos candidatos:** hay 96 pares informe-categoría en los que el texto apunta con fuerza a una categoría (p OOF ≥ 0,7) sin recomendación emitida. Por categoría: C4 22, C6 16, C1 15, C2 15, C5 15, C7 9, C3 4. Cada uno lleva su fragmento de evidencia en `reports/text_gaps.csv`. Ejemplo: ES-698 (2009), con p(C4) = 0,92 y evidencia en comunicaciones contradictorias sobre una autorización de rebase de señal; solo se emitieron C5 y C6. Son candidatos a revisar a mano: también pueden ser errores del modelo o de la etiqueta.

## Caso Angrois (`notebooks/05_angrois.ipynb`)

- Excluido del entrenamiento. 26.565 palabras de entrada, 133 fragmentos.
- Embeddings: acierta 6 de 7 categorías (reales C2, C3, C5, C6; p = 0,73 / 0,58 / 0,79 / 0,81). El único error es **C4 (formación), con p = 0,55, sin recomendación emitida**: hueco candidato coherente con un informe centrado en la actuación del maquinista. TF-IDF también acierta 6 de 7, con todas las probabilidades entre 0,34 y 0,58, muy cerca del umbral.
- Evidencia de C2: los fragmentos con más contribución describen la configuración de la vía y la señalización (balizas previa y de señal, señal E'7, agujas B1/B3). IG dentro del fragmento destaca topónimos e identificadores, lo que motivó el enmascarado en embeddings.
- Contrafactual: para que C6 deje de predecirse hay que quitar el 47 % de los fragmentos (C5 el 41 %, C2 el 27 %); para C4, solo el 6 %. C4 es una predicción frágil.
- Contrafactual por frases (`TextExplainer.sentence_counterfactual`): ninguna frase por sí sola cambia la predicción (|Δp| < 0,005). Quitar las 15 frases más influyentes baja C4 de 0,545 a 0,536 y C2 de 0,734 a 0,711. En informes largos no existe una "frase decisiva". Las frases más influyentes para C4 son las de las comunicaciones del maquinista (contacto con el puesto de mando por GSM-R, la llamada del centro operativo) y las normas sobre atender el teléfono; para C2, la señalización y el cambio de modo ASFA no efectuado.
- Informes anteriores más parecidos: ES-1042 (2010, C2), ES-1148 (2011, C5), ES-246 (2007, C2, C4, C5, C7).

## Incidencias

- **Fuga de datos encontrada con los tests (31/10/2026).** El test `test_entrada_del_modelo_no_contiene_las_recomendaciones` encontró 7 informes en los que el texto de las recomendaciones estaba dentro de la entrada del modelo. El RESUMEN de muchos informes termina con la tabla de recomendaciones, encabezada por una línea suelta "Recomendaciones" que `segment.py` no reconocía (solo "Recomendaciones:"). Al corregirlo cambió la entrada de **31 informes**. Efecto: el F1 out-of-fold del TF-IDF bajó de 0,670 a 0,634 (la fuga lo inflaba ~3,6 puntos, porque memorizaba la redacción de las recomendaciones) y el de los embeddings de 0,684 a 0,680. Todas las cifras de este documento son posteriores a la corrección.

- El primer entrenamiento de embeddings murió por falta de memoria (exit 137) al codificar todo el corpus de una vez mientras corría la descarga. Ahora la caché (`data/interim/chunk_embeddings.npz`) es incremental por informe: guarda cada 20 informes, con lotes de 8 y `max_seq_length` de 512.
