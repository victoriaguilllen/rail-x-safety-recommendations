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
```

`src.xai.text_local.TextExplainer` (contribución por fragmento, IG, SHAP, informes similares) es una librería que usan el notebook de XAI y el caso Angrois.

## Datos y split

- 376 PDFs descargados de la ERA; 299 informes con texto utilizable y etiquetas (C1-C7). Se excluyen las resoluciones `RS-*` del Pleno, que solo contienen recomendaciones. Angrois (ES-2566) queda fuera del entrenamiento y se reserva para el caso de estudio.
- Entrada del modelo: resumen, hechos, análisis y causas. Nunca la sección de recomendaciones.
- Etiquetas: por ahora todas del LLM (`label_source = llm`). Falta la anotación manual para calcular el kappa.
- Split temporal: train 2006-2012 (208) · validación 2013-2015 (41) · test 2016+ (49).
- Hay dos evaluaciones: el split temporal y una CV estratificada multietiqueta de 5 folds (out-of-fold sobre 298 informes).
- **C** se elige con una CV de 3 folds sobre train+validación. Con solo 41 informes, la validación temporal por sí sola era demasiado ruidosa para elegir C.

## Métricas (F1 macro / ROC-AUC macro)

| Modelo | Train | Val | **Test** | AUC test | F1 OOF | AUC OOF |
|---|---|---|---|---|---|---|
| TF-IDF + LR (C = 1) | 0,908 | 0,396 | **0,395** | 0,748 | 0,670 | 0,916 |
| TF-IDF + LR, texto enmascarado (C = 1) | 0,894 | 0,396 | **0,407** | 0,753 | 0,668 | 0,917 |
| e5-base fragmentos + LR (C = 0,003) | 0,809 | 0,511 | **0,607** | 0,773 | 0,684 | 0,920 |
| e5-base, texto enmascarado (C = 0,01) | 0,903 | 0,524 | **0,535** | 0,752 | 0,681 | 0,914 |

**Incertidumbre del test** (49 informes; `python -m src.text.compare_models`, bootstrap pareado de 1.000 réplicas):

| | F1 test | IC95 |
|---|---|---|
| TF-IDF | 0,395 | [0,33; 0,45] |
| embeddings | 0,607 | [0,50; 0,69] |
| embeddings − TF-IDF | **+0,212** | **[0,11; 0,30]** |
| TF-IDF enmascarado − TF-IDF | +0,012 | [−0,02; 0,05] |
| embeddings enmascarado − embeddings (mismo C) | −0,075 | [−0,155; 0,005] |

Con este tamaño de test, diferencias de F1 por debajo de ~0,1 no son concluyentes. La ventaja de los embeddings sí lo es.

- En el split temporal, los embeddings ganan con claridad (+21 puntos de F1 en test). En la CV aleatoria la diferencia es pequeña.
- **La causa principal de la distancia entre CV y test temporal es el cambio de distribución de las etiquetas**, no los atajos (ver la evolución temporal más abajo). En 2006-2009 hay 154 informes, el 56 % con C7 y el resto de categorías casi a cero. En el test (2016+) dominan C4, C5 y C6. El train temporal aprende sobre todo la época antigua.
- **C6 (SGS y organización)** es la categoría más débil en el split temporal (AUC test 0,46-0,53): casi no existe en el periodo de entrenamiento.
- El C óptimo de los embeddings es muy pequeño (0,003): hace falta regularizar mucho con 768 dimensiones y unos 250 informes.

## Mejora guiada por la XAI: enmascarar atajos (7.1)

- `text_global` detecta 11 de los 140 términos principales (20 por categoría) que son contexto y no contenido: identificadores de señal (`s1`), años (`de 2009`), PK y distancias (`kilometrico 28`, `800 metros`).
- `mask_shortcuts` sustituye números, meses, organismos y topónimos por marcadores (`NUM`, `MES`, `ORG`, `LUGAR`) y reentrena con el mismo protocolo.
- **Resultado:** los atajos en el top-20 bajan de 11 a 0 y el rendimiento se mantiene (F1 test 0,395 → 0,407; OOF 0,670 → 0,668). Las explicaciones quedan más limpias sin coste, pero el modelo apenas dependía de esos atajos. Siguen en el top-20 algunos marcadores con contenido real (`num mm` en C1: medidas de vía).
- **Modelo de embeddings** (`mask_shortcuts --embeddings`): IG sobre Angrois señala topónimos e identificadores (`Ourense`, `Coruña`, `B`, `5`) en el fragmento que más empuja C2, así que se repitió el experimento. Enmascarar **tiende a empeorar** el test (−0,075, IC95 [−0,155; 0,005]) y la CV queda igual. Enmascarar todos los números quita también contenido técnico legítimo (velocidades, medidas en mm, tolerancias). Decisión: enmascarar en el TF-IDF (explicaciones más limpias sin coste) y no en el modelo principal.
- **Atajos que el enmascarado no quita:** términos de incidentes concretos (`jefa`, `silla`, `telefonema`, `acta semanal`). Es sobreajuste a casos particulares, coherente con el F1 de train de 0,9.

## XAI global del modelo de embeddings: IG agregado (`python -m src.xai.text_global_ig`)

Para cada categoría: los 15 fragmentos que más la empujan (informes de train + val con la categoría), IG con 100 pasos, subpalabras unidas en palabras y suma por palabra (presente en 3 o más fragmentos, sin palabras vacías). Resultado en `reports/text_embeddings_top_words.csv` y comparación en `reports/text_global_comparison.csv`.

| Cat. | Palabras principales (embeddings + IG) | Top-20 común con TF-IDF |
|---|---|---|
| C1 | descarrilamiento, vía, carril, descarrilado, mm, pk, traviesas, inspección, desvío | 6 |
| C2 | señal, asfa, parada, vacío, *barcelona*, anuncio, *operadora*, balizas | 5 |
| C3 | eje, grasa, mantenimiento, cajas, rodamiento, rotura, fisura, caldeo | 4 |
| C4 | ctc, señal, locomotora, *gijón*, rebase, horas, maquinista, autorización, *s2p* | 2 |
| C5 | trabajos, ctc, cto, telefonema, declaración, semanal, encargado, *dueñas* | 5 |
| C6 | ***continental, pradell, marcafalset***, circulación, conducción, ctc, formación | 0 |
| C7 | accidente, arrollamiento, vía, víctima, paso, arrollada, imprudencia | 4 |

- Los dos modelos coinciden en el vocabulario técnico central (0-6 de 20 palabras por categoría). Los embeddings dan más peso a términos del procedimiento (`ctc`, `autorización`, `declaración`).
- **Los embeddings también tienen atajos**, en cursiva en la tabla: topónimos, operadores e identificadores. El detector de `text_global` cuenta 10 en los embeddings frente a 11 en el TF-IDF, pero se queda corto: su lista de topónimos no incluye `gijón`, `dueñas`, `pradell` ni `marcafalset`.
- **C6 es el caso más claro de memorización:** sus tres palabras principales son nombres propios: Pradell y Marçà-Falset (estaciones de la línea 210 Miraflores-Tarragona) y la empresa ferroviaria Continental Rail. Pradell aparece en 3 informes, **todos con C6** (ES-1437 de 2012, ES-5433 de 2017 y ES-10479 de 2023: descarrilamientos repetidos en el mismo tramo). Continental Rail aparece en 9 informes, 3 de ellos con C6. Con muy pocos informes de C6 en el entrenamiento, el modelo aprende *qué accidentes* tenían C6, no *qué hallazgos* llevan a C6. Es coherente con que C6 sea la categoría peor en el test temporal (AUC 0,46-0,53).
- Lo que para el modelo es un atajo es, a la vez, un posible insight de dominio: **sucesos repetidos en el mismo tramo con recomendaciones de SGS en 2012, 2017 y 2023**, en la línea del análisis de recurrencias (7.2). Hay que leer los tres informes antes de afirmar nada.
- Matiz respecto al enmascarado: enmascarar topónimos, organismos y números no mejoró el test de los embeddings. El problema de C6 no es solo de topónimos, sino de tener pocos ejemplos.

## Acción sobre el cambio de distribución temporal (`python -m src.text.temporal_shift`)

La XAI y los insights señalan que el problema principal del test temporal es el cambio de prevalencias. Se prueban correcciones sobre el modelo de embeddings (C = 0,003), ajustadas solo con train y validación:

| Método | F1 val | **F1 test** | AUC test | Diferencia vs base (IC95) |
|---|---|---|---|---|
| Base (train 2006-2012, umbral 0,5) | 0,511 | **0,607** | 0,773 | |
| Corrección de prior con la prevalencia de validación | 0,373 | 0,544 | 0,773 | −0,063 [−0,154; 0,053] |
| Pesos de recencia (tau = 2 años) | 0,589 | 0,593 | 0,783 | −0,014 [−0,110; 0,097] |
| Umbral por categoría elegido en validación | 0,647 | 0,618 | 0,773 | +0,011 [−0,088; 0,119] |
| Recencia + umbrales | 0,677 | 0,606 | 0,783 | −0,001 [−0,093; 0,105] |
| Reentrenar con train + val (2006-2015) | (dentro del entrenamiento) | **0,636** | **0,803** | +0,029 [−0,011; 0,069] |

- **Las correcciones mejoran validación y no el test.** El cambio de distribución es continuo: la prevalencia de validación (2013-2015) está a medio camino entre train y test (C6: 0,04 → 0,22 → 0,51), así que lo calibrado en validación se queda corto. La corrección de prior incluso empeora: al imponer la prevalencia de 2013-2015, C7 deja de predecirse (F1 C7 = 0).
- **Lo que mejor funciona es reentrenar con los informes más recientes** (+0,03 de F1, +0,03 de AUC), aunque con 49 informes de test no es significativo. Recomendación de uso para la AITAT: reentrenar el modelo periódicamente; el modelo final del repositorio ya se entrena con train + validación.

## Sanity checks y evaluación de las explicaciones (6.4)

Modelo: embeddings + LR. `reports/text_sanity.csv` (fragmentos, todos los informes) y `reports/text_sanity_tokens.csv` (IG sobre 8 fragmentos).

| Check | Resultado | Lectura |
|---|---|---|
| Fidelidad por fragmentos (deletion, test) | área 0,282 (más contribuyentes primero) frente a 0,364 (azar) | Las contribuciones señalan los fragmentos que de verdad sostienen la predicción |
| Contrafactual mínimo | quitar 1 fragmento cambia la predicción solo en el 4 % de los casos; mediana: hay que quitar el 38 % de los fragmentos | La evidencia está repartida por todo el informe (media de fragmentos): no hay una "frase decisiva" |
| Randomización de etiquetas | Spearman con las contribuciones originales −0,04; F1 OOF 0,23 (frente a 0,68) | Pasa: con etiquetas barajadas la explicación pierde la estructura |
| Randomización de la cabeza lineal | Spearman −0,01 | Pasa (referencia trivial) |
| Estabilidad (5 folds × 3 semillas) | Spearman medio 0,88 (mínimo 0,83) | Explicaciones estables entre reentrenamientos |
| Randomización del encoder en cascada (IG) | Spearman con IG original: 0,40 (última capa) → 0,10 (4 capas) → 0,07 (12 capas) | Pasa: IG depende de los pesos aprendidos |
| Fidelidad por token (borrar el 10 % de tokens con más IG) | f_k 5,63 → 2,24 (top IG) frente a 5,24 (azar) | IG identifica los tokens que importan |
| IG frente a SHAP por token (SHAP con 500 evaluaciones) | Spearman 0,25; 2 de 10 tokens en común en el top-10 | Acuerdo bajo, pero en parte artefacto de SHAP (ver convergencia) |
| Convergencia de SHAP (8 fragmentos, `text_ig_shap_convergence.csv`) | Spearman IG-SHAP 0,24 / 0,32 / 0,35 y top-10 común 1,9 / 2,8 / 3,6 con 500 / 2.000 / 6.000 evaluaciones; tokens con valor propio 17 % / 36 % / 61 % | Con 500 evaluaciones, SHAP da el mismo valor a grupos de tokens. El acuerdo sube en 8 de 8 fragmentos y se estabiliza en un nivel moderado (~0,35) |
| Convergencia de IG (150 pasos) | delta medio 0,62 (≈ 10 % de f_k) | Completitud aproximada. Más pasos o una línea base distinta lo reducirían |

- **Corrección:** la primera versión de `ig_vs_shap` desalineaba IG y SHAP un token, porque suponía 3 tokens de prefijo para "passage:" cuando son 2. Daba Spearman 0,20 y 0 tokens en común en el top-10. Tras corregirlo, el acuerdo sigue siendo bajo con 500 evaluaciones de SHAP (0,25) y mejora con más presupuesto.
- **Conclusión de fiabilidad:** el nivel de explicación fiable del modelo principal es el **fragmento** (exacto, fiel, estable y pasa la randomización). El nivel **token** es orientativo: IG es fiel y pasa la randomización del encoder, pero su acuerdo con SHAP es moderado incluso con mucho presupuesto.

## Insights de dominio (7.2)

- **Evolución** (`reports/figures/text_category_evolution.png`): C7 (pasos a nivel y terceros) pasa del 56 % de los informes en 2006-2009 a 0 % en 2022-2026. C5 (procedimientos) pasa del 5 % al 85 % y C6 (SGS) del 1 % al 62 %. Hipótesis por verificar: se investigan menos arrollamientos y más sucesos con enfoque sistémico (Directivas de seguridad ferroviaria 2004/49/CE y 2016/798). También cambia el número de informes por periodo, de 154 a 13.
- **Recomendaciones recurrentes.** Tres aproximaciones, de menos a más fiable:
  1. *Similitud con los resúmenes ERAIL (en inglés):* 21 de 595 recomendaciones repiten casi literalmente otra de 2 o más años antes, pero casi todas son plantillas (C7 de 2006-2009 o "No recommendations are made"). No sirve.
  2. *Similitud con el texto en español de los PDFs* (688 recomendaciones de 285 informes, separadas por número de recomendación y sin destinatarios): con coseno ≥ 0,5 y 3 o más investigaciones a lo largo de 4 o más años, queda **una familia**: adecuar la señalización de los caminos de acceso a pasos a nivel (2008, 2009, 2014, 2017). Con 2 o más investigaciones hay 4 familias (traviesas de madera 2011-2015, visibilidad de una señal 2012-2015...).
  3. ***Reiteraciones explícitas*** (`reports/text_explicit_reiterations.csv`): la propia CIAF escribe "se reitera la recomendación del expediente…" o "se insiste en la aplicación de la recomendación…". **12 informes (2009-2017) reiteran 16 recomendaciones anteriores**, en su mayoría citando el expediente: 24/11, 63/2010 y 51/2012 (gestión de alarmas, reiterada en 2012), 28/2012 y 74/2012 (mantenimiento del material, 2013), 32/11-1 (traviesas de madera, 2015), 28/15-2 (SGS de una empresa ferroviaria, 2015), 10/2016-1 y -2 (línea 210, tramo Flix-Reus, 2017), 43/16-1 (Busdongo, 2017)... Por categoría del informe: C4 6, C6 6, C5 5, C3 4, C1 4, C7 3. Es la señal más directa de recomendaciones que no se implementaron a tiempo. Aparte hay 22 informes que "insisten en la aplicación de medidas existentes" (sin citar una recomendación) y 4 que hablan de "reiteración de accidentes" en un tramo.
  - **Conexión con la XAI:** ES-5433 (2017) reitera dos recomendaciones de 2016 sobre la línea 210, la misma línea de Pradell y Marçà-Falset, los nombres propios que el modelo de embeddings usa para C6. El atajo del modelo apunta a un problema real y recurrente en esa línea.
  - **Límite:** no aparece ninguna reiteración explícita después de 2017. Puede deberse a que el seguimiento pasó a la AESF, a un cambio de redacción o a la segmentación de los informes recientes. Habría que comprobarlo leyendo los informes; no es evidencia de que dejaran de repetirse recomendaciones.
- **Huecos candidatos:** hay 100 pares informe-categoría en los que el texto apunta con fuerza a una categoría (p OOF ≥ 0,7) sin recomendación emitida. Por categoría: C4 22, C5 17, C6 15, C1 14, C2 13, C7 12, C3 7. Cada uno lleva su fragmento de evidencia en `reports/text_gaps.csv`. Ejemplo: ES-698 (2009), con p(C4) = 0,95 y evidencia en comunicaciones contradictorias sobre una autorización de rebase de señal; solo se emitieron C5 y C6. Son candidatos a revisar a mano: también pueden ser errores del modelo o de la etiqueta.

## Caso Angrois (`notebooks/05_angrois.ipynb`)

- Excluido del entrenamiento. 26.565 palabras de entrada, 133 fragmentos.
- Embeddings: acierta 6 de 7 categorías (reales C2, C3, C5, C6; p = 0,74 / 0,56 / 0,80 / 0,81). El único error es **C4 (formación), con p = 0,56, sin recomendación emitida**: hueco candidato coherente con un informe centrado en la actuación del maquinista. TF-IDF también acierta 6 de 7, con probabilidades más cercanas a 0,5.
- Evidencia de C2: los fragmentos con más contribución describen la configuración de la vía y la señalización (balizas previa y de señal, señal E'7, agujas B1/B3). IG dentro del fragmento destaca topónimos e identificadores, lo que motivó el enmascarado en embeddings.
- Contrafactual: para que C6 deje de predecirse hay que quitar el 50 % de los fragmentos; para C4, solo el 8 %. C4 es una predicción frágil.
- Contrafactual por frases (`TextExplainer.sentence_counterfactual`): ninguna frase por sí sola cambia la predicción (|Δp| < 0,005). Quitar las 15 frases más influyentes baja C4 de 0,557 a 0,549 y C2 de 0,738 a 0,715. En informes largos no existe una "frase decisiva". Las frases más influyentes para C4 son las de la llamada telefónica al maquinista y las normas sobre atender el teléfono; para C2, la señalización y el cambio de modo ASFA no efectuado.
- Informes anteriores más parecidos: ES-1042 (2010, C2), ES-1148 (2011, C5), ES-246 (2007, C2, C4, C5, C7).

## Incidencias

- El primer entrenamiento de embeddings murió por falta de memoria (exit 137) al codificar todo el corpus de una vez mientras corría la descarga. Ahora la caché (`data/interim/chunk_embeddings.npz`) es incremental por informe: guarda cada 20 informes, con lotes de 8 y `max_seq_length` de 512.
