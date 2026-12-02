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
python -m src.text.finetune           # BETO              -> reports/text_finetune*.csv / .npy (~25 min)
python -m src.text.llm_compare        # BETO y LLM        -> reports/text_llm_comparison.csv
python -m src.text.llm_checks         # sesgo/memoria LLM -> reports/text_llm_checks.csv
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
- **C** se elige con una CV de 3 folds sobre train+validación. Con solo 41 informes, la validación temporal por sí sola era demasiado ruidosa para elegir C. El modelo principal de despliegue elige C y el peso de recencia con validación temporal de origen móvil (ver abajo).

## Métricas (F1 macro / ROC-AUC macro)

Todas las cifras son posteriores a la corrección de las dos fugas (ver Incidencias).

### Protocolo de investigación: entrenar con 2006-2012

| Modelo | Train | Val | **Test** | AUC test | F1 OOF | AUC OOF |
|---|---|---|---|---|---|---|
| TF-IDF + LR (C = 3) | 0,964 | 0,468 | **0,393** | 0,757 | 0,661 | 0,919 |
| TF-IDF + LR, texto enmascarado (C = 1) | 0,891 | 0,387 | **0,427** | 0,745 | 0,662 | 0,914 |
| e5-base fragmentos + LR (C = 0,001) | 0,730 | 0,495 | **0,564** | 0,775 | 0,657 | 0,912 |
| e5-base, texto enmascarado (C = 0,003) | 0,790 | 0,531 | **0,606** | 0,764 | 0,684 | 0,918 |

AUC por categoría de los embeddings (test): C1 0,91 · C2 0,76 · C3 0,82 · C4 0,84 · C5 0,67 · **C6 0,47** · C7 0,96. En CV: 0,85-0,95.

**Incertidumbre del test** (49 informes; `python -m src.text.compare_models`, bootstrap pareado de 1.000 réplicas):

| | F1 test | IC95 |
|---|---|---|
| TF-IDF | 0,393 | [0,32; 0,46] |
| embeddings | 0,564 | [0,51; 0,61] |
| embeddings − TF-IDF | **+0,171** | **[0,11; 0,24]** |
| TF-IDF enmascarado − TF-IDF (mismo C) | +0,004 | [−0,02; 0,03] |
| embeddings enmascarado − embeddings (mismo C) | +0,011 | [−0,02; 0,04] |

Con este tamaño de test, diferencias de F1 por debajo de ~0,1 no son concluyentes. La ventaja de los embeddings sobre TF-IDF sí lo es.

- En CV aleatoria los dos modelos empatan (0,661 frente a 0,657); en el split temporal los embeddings ganan por 17 puntos. TF-IDF memoriza la época (F1 de train 0,96) y generaliza peor a informes futuros.
- **La causa principal de la distancia entre CV y test temporal es el cambio de distribución de las etiquetas**, no los atajos (ver la evolución temporal). En 2006-2009 hay 154 informes, el 56 % con C7 y el resto de categorías casi a cero. En el test (2016+) dominan C4, C5 y C6. El train temporal aprende sobre todo la época antigua.
- **C6 (SGS y organización)** es la categoría más débil (AUC test 0,47): casi no existe en el periodo de entrenamiento.
- El C óptimo de los embeddings es muy pequeño (0,001): hace falta regularizar mucho con 768 dimensiones y unos 250 informes.

### Modelo principal (despliegue): entrenar con 2006-2015 y dar más peso a lo reciente

Es el modelo que se guarda (`models/text_embeddings.joblib`), se explica con la XAI y usa la web. Entrenado con train + validación (2006-2015), que es como se usaría en la práctica (reentrenar con todos los informes disponibles), y con **pesos de recencia**: cada informe pesa exp((año − 2015) / tau).

- **C y tau se eligen con validación temporal de origen móvil**, sin tocar el test: entrenar con 2006-2010 y predecir 2011-2012, y entrenar con 2006-2012 y predecir 2013-2015. Gana el mejor F1 medio (`reports/text_embeddings_recency_selection.csv`, rejilla C ∈ {0,0003; 0,001; 0,003; 0,01} × tau ∈ {sin pesos, 8, 4, 2}). Elegido: **C = 0,003, tau = 2 años** (F1 medio 0,586; sin pesos y con el mejor C, 0,510).
- El pipeline no cambia (escalado + LR one-vs-rest), así que la descomposición exacta por fragmentos y el IG funcionan igual.

| Modelo (test 2016+) | F1 macro | AUC macro | Diferencia de F1 frente al principal (IC95) |
|---|---|---|---|
| **e5-base + LR, 2006-2015 con recencia (principal)** | **0,659** | **0,815** | |
| e5-base + LR, solo 2006-2012 | 0,564 | 0,775 | −0,085 [−0,16; +0,02] |
| TF-IDF + LR, solo 2006-2012 | 0,393 | 0,757 | −0,258 [−0,35; −0,14] |

AUC por categoría del principal: C1 0,95 · C2 0,77 · C3 0,87 · C4 0,90 · C5 0,69 · **C6 0,56** · C7 0,96. C6 sigue siendo la más débil, pero pasa de 0,47 a 0,56.

## BETO y comparación con un LLM (`python -m src.text.finetune`, `python -m src.text.llm_compare`)

- **BETO** (`dccuchile/bert-base-spanish-wwm-cased`) con fine-tuning completo sobre fragmentos de 200 palabras (máx. 384 tokens), BCE multietiqueta con `pos_weight`, media de fragmentos por informe. La época (2 de 4) se elige con el F1 de validación (0,522). Después se reentrena con train + validación con la misma época.
- **LLM**: Claude Opus 5.5 (subagentes de Claude Code, 10/11/2026) lee el mismo texto que el modelo y la guía de etiquetado sin sus ejemplos, y da una probabilidad por categoría (`annotations/llm_report_predictions.csv`, procedimiento en `annotations/README.md`).

`reports/text_llm_comparison.csv` (test, 49 informes; IC95 por bootstrap pareado frente al principal):

| Modelo | F1 macro | AUC macro | Dif. F1 vs principal (IC95) |
|---|---|---|---|
| e5-base + LR, 2006-2015 con recencia (principal) | 0,659 | 0,815 | |
| BETO, solo 2006-2012 | 0,621 | 0,799 | −0,036 [−0,14; +0,07] |
| BETO, 2006-2015 | 0,635 | 0,817 | −0,023 [−0,13; +0,09] |
| Conjunto e5 + BETO (2006-2015) | 0,659 | 0,828 | 0,000 [−0,10; +0,10] |
| **LLM leyendo el informe** | **0,828** | **0,946** | **+0,173 [+0,09; +0,26]** |

- Con el mismo protocolo de solo 2006-2012, BETO supera a los embeddings congelados (0,621 frente a 0,564), pero la diferencia no es significativa. Con 2006-2015, el modelo principal (más simple y con explicación exacta) le alcanza y le supera.
- **El conjunto e5 + BETO no se adopta**: la regla se fijó en validación (con los modelos entrenados solo con train), donde el conjunto da 0,538 frente a 0,586 de e5. En test empata con el principal.
- **El LLM es claramente mejor** (+0,17, significativo), y en C6 llega a AUC 0,78. No tiene explicaciones verificables (ni IG, ni SHAP, ni descomposición exacta): su justificación es texto. Para la AITAT el modelo principal sigue siendo el auditable; el LLM sirve de cota superior y de segunda opinión.

### ¿Criterio compartido o memoria? (`python -m src.text.llm_checks`, `reports/text_llm_checks.csv`)

Dos sospechas sobre la ventaja del LLM: que acierte porque piensa como el LLM que puso las etiquetas, o que recuerde los informes (son públicos).

| Prueba | Modelo | n | F1 macro | AUC macro |
|---|---|---|---|---|
| Etiquetas **manuales** (25 informes de test anotados a mano) | principal e5 | 25 | 0,693 | 0,832 |
| | LLM lector | 25 | **0,832** | **0,961** |
| Etiquetas del LLM etiquetador (mismos 25) | principal e5 | 25 | 0,697 | 0,830 |
| | LLM lector | 25 | 0,816 | 0,950 |
| Sin texto: solo id ERAIL, fecha y lugar | LLM | 49 | 0,220 | **0,515** |
| Sin texto: título ERAIL (tipo de suceso + fecha + lugar) | LLM | 49 | 0,492 | 0,778 |
| Línea base: LR con solo el tipo de suceso ERAIL (2006-2015) | | 49 | 0,627 | 0,653 |
| Línea base: todo positivo | | 49 | 0,507 | 0,500 |
| Texto completo | LLM lector | 49 | 0,828 | 0,946 |

- **No es criterio compartido.** Con las etiquetas manuales la ventaja del LLM sobre el principal es igual o mayor: +0,14 (IC95 [+0,03; +0,25]) frente a +0,12 ([+0,01; +0,23]) con las del LLM etiquetador. En estos 25 informes las dos etiquetas coinciden en el 97 % de las celdas, así que el etiquetado no favorece al LLM.
- **No hay señal de memoria.** Con solo la identificación, el LLM dice no recordar 44 de 50 informes (5 vagamente, sin ninguna recomendación concreta; solo Angrois con seguridad) y su AUC es 0,515, la del azar. Si recordara los informes, acertaría sin leerlos.
- **El tipo de suceso explica una parte, pero el modelo principal lee bastante más.** Solo con el título (p. ej. "Spad", "Train derailment") el LLM llega a AUC 0,78, gracias a su conocimiento previo del dominio (tras un rebase de señal suelen venir recomendaciones de formación y procedimientos). Leer el texto le sube a 0,946: la ventaja viene de leer, no de recordar.
- **Qué aporta el texto al modelo principal además del tipo de suceso:** una regresión logística con solo el tipo de suceso ERAIL, entrenada como el principal, da AUC 0,653; el principal, 0,815. Diferencia **+0,16 (IC95 [+0,06; +0,26])**, con las mayores ganancias en C3 (0,56 → 0,87), C4 (0,69 → 0,90) y C7 (0,66 → 0,96). En F1 a umbral 0,5 la distancia es pequeña (0,627 frente a 0,659), pero con 49 informes el F1 es muy ruidoso.
- El título ERAIL **no está en la entrada del modelo** (es un metadato en inglés; la entrada es el texto en español del PDF). El texto sí describe el suceso, y eso no es un atajo: el tipo de suceso es causa legítima de las recomendaciones. Por eso no se quita.
- **Por fecha de publicación:** en los 6 informes enviados a la ERA desde 2025 (difícilmente en el entrenamiento del LLM), F1 micro 0,79 frente a 0,83 en el resto; el principal, 0,60 frente a 0,64. La caída es pequeña y parecida en los dos; con 6 informes no es concluyente.
- **Límites:** la sonda de memoria se basa en lo que el propio LLM dice recordar y en su acierto sin texto; no prueba ausencia total de contaminación (podría reconocer un informe al leerlo aunque no lo recuerde por su fecha). Un lote de 5 informes del LLM lector se leyó solo al principio y al final.
- Angrois (fuera del entrenamiento), LLM: C2 0,90 · C5 0,85 · C6 0,80 · C3 0,60 (las cuatro reales) y C4 0,55 (sin recomendación), igual que el hueco candidato que señala el modelo principal.

## Mejora guiada por la XAI: enmascarar atajos (7.1)

- `text_global` detecta 13 de los 140 términos principales (20 por categoría) que son contexto y no contenido: identificadores de señal (`s1`, `salida s1`, `senal s1`), años y fechas (`2009`, `de 2009`, `las 14`), distancias y números (`800 metros`, `000 km`, `kilometrico 28`, `57 horas`). Se concentran en C6 (7) y C4 (5).
- `mask_shortcuts` sustituye números, meses, organismos y topónimos por marcadores (`NUM`, `MES`, `ORG`, `LUGAR`) y reentrena con el mismo protocolo.
- **Resultado:** los atajos en el top-20 bajan de 13 a 0. El rendimiento no cambia de forma significativa: con el mismo C, la diferencia en test es +0,004 (IC95 [−0,02; 0,03]); con el C que elige la CV para el texto enmascarado (1), el OOF queda igual (0,661 → 0,662) y el test sube de 0,393 a 0,427. Las explicaciones quedan más limpias sin coste. Siguen en el top-20 algunos marcadores con contenido real (`num mm` en C1: medidas de vía).
- **Modelo de embeddings** (`mask_shortcuts --embeddings`): IG sobre Angrois señala topónimos e identificadores en el fragmento que más empuja C2, así que se repitió el experimento. Con el mismo C la diferencia es +0,011 (IC95 [−0,02; 0,04]); con su C (0,003), test 0,606 frente a 0,564, dentro del ruido. Enmascarar es **neutro** en los dos modelos.
- **Atajos que el enmascarado no quita:** términos de incidentes concretos (`jefa`, `silla`, `acta semanal`, `dos locomotoras`). Es sobreajuste a casos particulares, coherente con un F1 de train de 0,73-0,96.

## XAI global del modelo de embeddings: IG agregado (`python -m src.xai.text_global_ig`)

Modelo explicado: el principal (2006-2015 con pesos de recencia). Para cada categoría: los 15 fragmentos que más la empujan (informes de train + val con la categoría), IG con 100 pasos, subpalabras unidas en palabras y suma por palabra (presente en 3 o más fragmentos, sin palabras vacías). Resultado en `reports/text_embeddings_top_words.csv` y comparación con TF-IDF en `reports/text_global_comparison.csv`.

| Cat. | Palabras principales del modelo principal (con recencia) | Sin pesos de recencia (versión anterior) | Top-20 común con TF-IDF |
|---|---|---|---|
| C1 | descarrilamiento, vía, *adif*, carril, descarrilado, metros, traviesas, pk, *45*, inspección | descarrilamiento, vía, descarrilado, pk, carril, mm, traviesas, km/h, inspección | 6 |
| C2 | vacío, estación, bts, ***25538***, maniobra, ***reina***, señales, *renfe*, ***ut470120***, ***toro*** | señal, asfa, vacío, *barcelona*, parada, indicación, anuncio, m4, señales | 0 |
| C3 | grasa, eje, caja, mantenimiento, cajas, temperatura, caldeo, automotor, estado, vehículo | grasa, eje, cajas, mantenimiento, estado, rodamiento, caja, vehículo | 3 |
| C4 | estación, bts, tren, ***continental***, locomotora, ***toro***, ***reina***, habilitación, maniobras | ctc, señal, locomotora, horas, maquinista, auxiliar, estación, rebase, declaración | 1 |
| C5 | ctc, trabajos, estación, ***briviesca***, telefónico, bloqueo, bts, encargado, *58*, telefonemas | trabajos, ctc, cto, encargado, electrificación, trabajo, señal, semanal, telefonema | 2 |
| C6 | estación, ***gijón***, puerto, ***tardienta***, bts, *barcelona*, portuaria, puertos, autoridad | andén, vía, ***pradell***, estación, ***marcafalset***, *558049*, dos, paso, señal | 0 |
| C7 | accidente, nivel, víctima, paso, ***hendaya***, suceso, *madrid*, hechos, viajeros, gálibo | accidente, arrollamiento, vía, víctima, paso, distancia, infraestructura | 2 |

En cursiva, posibles atajos (topónimos, operadores, identificadores, números); en negrita y cursiva, nombres de lugares, trenes o empresas de casos concretos.

- **Hallazgo: la mejora de métricas tiene un coste en las explicaciones.** Con pesos de recencia (tau = 2 años), los informes de 2006-2010 casi no cuentan y el modelo aprende de unas pocas decenas de informes recientes. Sus palabras principales en C2, C4, C5 y C6 pasan a ser nombres de casos concretos: estaciones (Toro, Briviesca, Tardienta, Hendaya, Gijón), trenes (`25538`, `ut470120`), empresas (Continental Rail). `bts`, que aparece en varias, no es un atajo: es el Bloqueo Telefónico Supletorio, un régimen de circulación (solo sale en 2 informes de entrenamiento). Sin pesos, el vocabulario era sobre todo técnico (`asfa`, `rebase`, `declaración`, `autorización`), salvo C6 (Pradell y Marçà-Falset).
- **Por qué se mantiene el modelo con recencia:** la regla de selección se fijó antes (validación temporal de origen móvil) y lo elige con claridad: 0,586 frente a 0,510 sin pesos. En test rinden casi igual (F1 0,659 frente a 0,657; AUC 0,815 frente a 0,798) y los sanity checks pasan igual (sección siguiente). Cambiar de modelo por cómo se ven sus explicaciones sería otra regla elegida a posteriori. Se documenta como compromiso entre adaptarse a lo reciente y aprender por las razones correctas.
- **El detector de atajos se queda corto:** cuenta solo 1-4 atajos por categoría, porque su lista de topónimos no incluye estaciones pequeñas (Toro, Tardienta). El enmascarado tampoco los quitaría: con recencia, el texto enmascarado da 0,575 en el backtest (frente a 0,586) y 0,673 en test, dentro del ruido.
- **C6 sigue siendo el caso más claro de memorización.** Con muy pocos informes de C6 en el entrenamiento, el modelo aprende *qué accidentes* tenían C6, no *qué hallazgos* llevan a C6. Pradell aparece en 3 informes, **todos con C6** (ES-1437 de 2012, ES-5433 de 2017 y ES-10479 de 2023: descarrilamientos repetidos en el mismo tramo de la línea 210). Lo que para el modelo es un atajo puede ser a la vez un insight de dominio: **sucesos repetidos en el mismo tramo con recomendaciones de SGS en 2012, 2017 y 2023** (ver recurrencias). Hay que leer los tres informes antes de afirmar nada.
- **Corrección adoptada:** anonimizar los nombres propios (sección siguiente) quita los nombres de casos sin perder acierto.
- Implicación para la AITAT: con tan pocos informes recientes, la explicación por fragmento (qué parte del informe pesa) es más fiable que el vocabulario global. Un modelo que se reentrene con más informes de 2016+ debería ir sustituyendo nombres propios por hallazgos.

## Mejora guiada por la XAI: anonimizar nombres propios (`python -m src.text.train_anonymized`)

**Problema que señala la XAI.** El IG global del modelo principal (sección anterior) muestra que en C2, C4, C5 y C6 aprende nombres de casos concretos. Para medirlo sin mirar a ojo se define una **palabra de caso**: una palabra del top-10 de una categoría que aparece en 5 informes de entrenamiento o menos (`MAX_DF_CASE` en `src/xai/text_global_ig.py`). El modelo principal tiene **15 de 70** (`reports/text_global_memorization.csv`).

**Corrección.** `src/text/anonymize.py` sustituye los nombres propios por `NOMBRE` y los identificadores por `NUM` antes de codificar el texto. No usa listas de topónimos, que no cubrían estaciones pequeñas como Toro o Tardienta:
- **Nombre propio:** palabra con mayúscula inicial cuya forma en minúscula no es habitual en los informes de 2006-2015. Entran en el léxico las palabras que salen en minúscula en al menos el 20 % de sus apariciones. "Toro" sale 45 veces con mayúscula y 6 en minúscula (una máquina de vía), así que se anonimiza; "Estación" sale a menudo como "estación" y se conserva. Una palabra que no está en el léxico, como un topónimo de un informe nuevo, también se anonimiza.
- **Siglas** (ASFA, CTC, BTS): se conservan, porque son sobre todo términos técnicos. "bts" no es un atajo, como se había supuesto: es el Bloqueo Telefónico Supletorio.
- **Identificadores:** códigos con letras y cifras (UT470120), números de 4 o más cifras (trenes, años) y puntos kilométricos (68+042). Los números cortos (160 km/h, 15 mm) se conservan porque son contenido.
- Tests en `tests/test_anonymize.py`.

**Regla de adopción, fijada antes de ejecutar:** el modelo anonimizado sustituye al principal si su F1 medio de origen móvil es como mucho 0,02 menor. El test no decide.

| Modelo (test 2016+) | C | tau | F1 origen móvil | F1 test (IC95) | AUC test |
|---|---|---|---|---|---|
| Principal (texto original) | 0,003 | 2 | 0,586 | 0,659 [0,54; 0,74] | 0,815 |
| **Anonimizado** | 0,001 | 2 | 0,572 | **0,673** [0,56; 0,74] | **0,817** |
| Diferencia (bootstrap pareado) | | | −0,014 | +0,014 [−0,01; +0,04] | +0,002 |

AUC por categoría del anonimizado: C1 0,92 · C2 0,77 · C3 0,81 · C4 0,90 · **C5 0,75** (antes 0,69) · **C6 0,61** (antes 0,56) · C7 0,97. Las categorías organizativas, las que más memorizaban, mejoran; C1 y C3 bajan un poco. Todo dentro del ruido. **La regla lo adopta** (−0,014 en validación, dentro de la tolerancia).

**La XAI después** (`python -m src.xai.text_global_ig --anonimizado`, `reports/text_embeddings_top_words_anon.csv`):

| Cat. | Principal | Anonimizado |
|---|---|---|
| C2 | vacío, estación, bts, ***25538***, maniobra, ***reina***, señales, renfe, ***ut470120***, ***toro*** | nombre, num, señal, vacío, bts, estación, parada, señales, telefónico, consigna |
| C4 | estación, bts, ***continental***, locomotora, ***toro***, ***reina***, habilitación | nombre, estación, maquinista, bts, locomotora, tren, autorización, telefónico, consigna, personal |
| C5 | ctc, trabajos, estación, ***briviesca***, telefónico, bloqueo, bts | ctc, estación, trabajos, cto, bloqueo, nombre, bts, telefonema, encargado, telefónico |
| C6 | estación, ***gijón***, puerto, ***tardienta***, bts, barcelona, portuaria | nombre, estación, circulación, administrada, administrador, gestión, adif, autorización, general, seguridad |

- **Palabras de caso en el top-10: de 15 a 5 de 70** (`reports/text_global_memorization_anon.csv`). Las 5 que quedan son términos técnicos poco frecuentes (bts en C2, C4 y C5; caldeo y calentamiento en C3), no nombres de sucesos. C6, la categoría que más memorizaba, pasa a explicarse con "gestión", "seguridad", "administrador" y "autorización".
- **Lo que no arregla:**
  - El marcador `NOMBRE` está en el top de C2, C4, C5, C6 y C7. El modelo sigue usando *cuántos* nombres hay (informes con muchas estaciones y empresas implicadas), aunque ya no *cuáles*. Es una señal más débil y no identifica casos.
  - Se cuela "adif" en C6, porque las siglas se conservan.
  - Quedan números de tren de 3 cifras (599, 551).

**Sanity checks del modelo anonimizado** (`python -m src.xai.text_sanity --anonimizado`, `reports/text_sanity_anon.csv`, `reports/text_sanity_tokens_anon.csv`):

| Check | Principal | Anonimizado |
|---|---|---|
| Deletion (área, más contribuyentes primero / azar) | 0,265 / 0,308 | 0,265 / 0,295 |
| Randomización de etiquetas (Spearman; F1 OOF) | 0,05; 0,21 | −0,13; 0,24 |
| Estabilidad (Spearman medio; mínimo) | 0,88; 0,81 | **0,91; 0,86** |
| Randomización del encoder (IG, 1 / 4 / 12 capas) | 0,54 / 0,16 / −0,02 | 0,61 / 0,20 / 0,04 |
| Fidelidad por token (f_k completo → top IG / azar) | 3,80 → 2,02 / 3,70 | 2,44 → 1,28 / 2,32 |
| IG frente a SHAP (Spearman; top-10 común) | 0,25; 2,4 | 0,21; 2,5 |

Las explicaciones del modelo anonimizado pasan los mismos checks, con algo más de estabilidad. La conclusión sobre los niveles no cambia: el fragmento es el nivel fiable y el token, el orientativo.

**Angrois** (fuera del entrenamiento): C1 0,39 · C2 0,43 · C3 0,48 · C4 0,52 · C5 0,49 · C6 0,56 · C7 0,34, frente a 0,35 · 0,41 · 0,50 · 0,48 · 0,50 · 0,57 · 0,23 del principal. Las probabilidades siguen comprimidas cerca de 0,5. Acierta 3 de 7 frente a 4 de 7, porque C4 cruza el umbral (0,48 → 0,52). Con un solo informe y valores tan próximos a 0,5 la diferencia no es interpretable.

**Adopción en el resto del proyecto (2/12/2026).** `reports/text_llm_comparison.csv` usa el anonimizado como principal: F1 0,673 frente a 0,659 del original (diferencia −0,015 [−0,04; +0,01]), 0,635 de BETO y 0,828 del LLM, que sigue siendo significativamente mejor (+0,16 [+0,08; +0,24]). La web (`src.web.export_site`) explica el modelo anonimizado: exporta su léxico (`site/data/lexicon.json`), y `site/engine.js` anonimiza los informes subidos con la misma regla. La paridad JavaScript-Python es exacta en los 299 textos. El TF-IDF sigue leyendo el texto original. Los notebooks 03 y 05 y el análisis de huecos (`text_insights`) siguen con el modelo original.

**Lectura.** La XAI encontró que el modelo aprendía *qué accidentes* tenían cada categoría. Anonimizar le obliga a aprender *qué hallazgos* llevan a ella, sin perder acierto: F1 igual o algo mejor, AUC igual y explicaciones más estables. Es el antes y el después más claro del proyecto, y para la AITAT supone un modelo que se apoya en lo que describe el informe y no en dónde ocurrió.

## Intentos de mejora del modelo con el protocolo 2006-2012 (`python -m src.text.improve`)

Regla fijada antes de mirar el test: gana la variante con mejor F1 out-of-fold; si hay empate (< 0,01), decide el F1 de validación. El test se informa, pero no se usa para elegir.

| Variante | C | F1 OOF | F1 val | F1 test | AUC test | Diferencia en test frente a la 1 (IC95) |
|---|---|---|---|---|---|---|
| 1. e5-base, media de fragmentos | 0,001 | 0,657 | 0,495 | 0,564 | 0,775 | |
| 2. TF-IDF | 3 | 0,661 | 0,468 | 0,393 | 0,757 | [−0,24; −0,11] |
| 3. Conjunto 1 + 2 | | **0,672** | 0,480 | 0,490 | 0,782 | [−0,12; −0,02] |
| 4. e5-base solo análisis + causas | 0,01 | 0,652 | 0,462 | 0,494 | 0,769 | [−0,18; +0,03] |
| 5. e5-base media + máximo | 0,003 | 0,662 | 0,493 | **0,597** | 0,754 | [−0,06; +0,13] |
| 6. e5-large | 0,001 | 0,659 | **0,510** | 0,607 | 0,764 | [−0,04; +0,13] |
| 7. Conjunto 6 + TF-IDF | | 0,668 | 0,463 | 0,561 | 0,775 | [−0,10; +0,09] |

- Empatan en OOF (a menos de 0,01 del mejor, 0,672) las variantes 3, 5 y 7; la regla elige por validación la **5 (media + máximo)**, con 0,493. La 6 tiene la mejor validación, pero queda fuera del empate por muy poco (0,659). Ninguna mejora de forma significativa en test.
- **Decisión: se mantiene e5-base con media de fragmentos.** La variante 5 duplica la dimensión y pierde la descomposición exacta por fragmentos (el máximo no es lineal), que es la explicación más fiable del proyecto. La mejora que sí funciona es la del cambio temporal (sección siguiente y modelo de despliegue).
- **Zero-shot con las definiciones de la guía** (`python -m src.text.zero_shot`): cada informe se puntúa por la similitud entre sus fragmentos y la definición de cada categoría (e5, prefijo "query:"), sin entrenar pesos.
  - Solo: F1 test 0,537, AUC 0,666. No basta (C7 0,60: los pasos a nivel no se parecen a su definición).
  - Supervisado + puntuaciones zero-shot: F1 OOF 0,664 frente a 0,657 (empate) y validación 0,481 frente a 0,495. En test da 0,614 (IC95 de la diferencia [−0,02; +0,13]). **No se adopta**: la regla no lo elige.
- Un encoder 3 veces mayor (e5-large) tampoco ayuda de forma clara: con unos 250 informes, el límite son los datos (pocos informes recientes y cambio de distribución), no la representación.

## Acción sobre el cambio de distribución temporal (`python -m src.text.temporal_shift`)

La XAI y los insights señalan que el problema principal del test temporal es el cambio de prevalencias. Se prueban correcciones sobre el modelo de embeddings (C = 0,001), ajustadas solo con train y validación:

| Método | F1 val | **F1 test** | AUC test | Diferencia vs base (IC95) |
|---|---|---|---|---|
| Base (train 2006-2012, umbral 0,5) | 0,495 | **0,564** | 0,775 | |
| Corrección de prior con la prevalencia de validación | 0,334 | 0,493 | 0,775 | −0,071 [−0,115; −0,022] |
| Pesos de recencia (tau = 2 años) | 0,578 | 0,630 | 0,777 | +0,066 [−0,054; +0,126] |
| Umbral por categoría elegido en validación | 0,646 | 0,648 | 0,775 | **+0,085 [+0,006; +0,156]** |
| Recencia + umbrales | 0,666 | 0,574 | 0,777 | +0,010 [−0,085; +0,095] |
| Reentrenar con train + val (2006-2015) | (dentro del entrenamiento) | **0,657** | **0,798** | **+0,093 [+0,013; +0,176]** |

- **Reentrenar con los informes más recientes es lo más robusto** (+0,09 de F1 y +0,02 de AUC, IC95 por encima de 0). Los umbrales elegidos en validación también mejoran de forma significativa, pero combinados con la recencia se sobreajustan a 2013-2015 (41 informes). La corrección de prior empeora: al imponer la prevalencia de 2013-2015, C7 deja de predecirse.
- El cambio de distribución es continuo: la prevalencia de validación (2013-2015) está a medio camino entre train y test (C6: 0,05 → 0,24 → 0,47), así que lo calibrado en validación se queda corto.
- **Acción adoptada:** el modelo principal combina el reentrenamiento con 2006-2015 y los pesos de recencia, con C y tau elegidos por origen móvil (sección de métricas): **F1 test 0,659, AUC 0,815**. Recomendación de uso para la AITAT: reentrenar el modelo periódicamente, dando más peso a los informes recientes.

## Sanity checks y evaluación de las explicaciones (6.4)

Modelo: el principal (embeddings + LR, 2006-2015 con recencia). `reports/text_sanity.csv` (fragmentos, todos los informes) y `reports/text_sanity_tokens.csv` (IG sobre 8 fragmentos).

| Check | Resultado | Lectura |
|---|---|---|
| Fidelidad por fragmentos (deletion, test) | área 0,265 (más contribuyentes primero) frente a 0,308 (azar) | Las contribuciones señalan los fragmentos que de verdad sostienen la predicción |
| Contrafactual mínimo | quitar 1 fragmento cambia la predicción solo en el 2 % de los casos; mediana: hay que quitar el 36 % de los fragmentos | La evidencia está repartida por todo el informe (media de fragmentos): no hay una "frase decisiva" |
| Randomización de etiquetas | Spearman con las contribuciones originales 0,05; F1 OOF 0,21 (frente a 0,66) | Pasa: con etiquetas barajadas la explicación pierde la estructura |
| Randomización de la cabeza lineal | Spearman 0,02 | Pasa (referencia trivial) |
| Estabilidad (5 folds × 3 semillas) | Spearman medio 0,88 (mínimo 0,81) | Explicaciones estables entre reentrenamientos |
| Randomización del encoder en cascada (IG) | Spearman con IG original: 0,54 (última capa) → 0,16 (4 capas) → −0,02 (12 capas) | Pasa: IG depende de los pesos aprendidos |
| Fidelidad por token (borrar el 10 % de tokens con más IG) | f_k 3,80 → 2,02 (top IG) frente a 3,70 (azar) | IG identifica los tokens que importan |
| IG frente a SHAP por token (SHAP con 500 evaluaciones) | Spearman 0,25; 2,4 de 10 tokens en común en el top-10 | Acuerdo bajo, pero en parte artefacto de SHAP (ver convergencia) |
| Convergencia de SHAP (8 fragmentos, `text_ig_shap_convergence.csv`) | Spearman IG-SHAP 0,25 / 0,31 / 0,36 y top-10 común 2,4 / 3,6 / 4,3 con 500 / 2.000 / 6.000 evaluaciones; tokens con valor propio 16 % / 33 % / 55 % | Con 500 evaluaciones, SHAP da el mismo valor a grupos de tokens. El acuerdo sube en 7 de 8 fragmentos de 500 a 2.000 y en 8 de 8 de 2.000 a 6.000, y se queda en un nivel moderado (~0,36) |
| Convergencia de IG (150 pasos) | delta medio 0,025 (< 1 % de f_k) | Completitud satisfecha |

- **Corrección:** la primera versión de `ig_vs_shap` desalineaba IG y SHAP un token, porque suponía 3 tokens de prefijo para "passage:" cuando son 2. Daba Spearman 0,20 y 0 tokens en común en el top-10. Tras corregirlo, el acuerdo sigue siendo bajo con 500 evaluaciones de SHAP (0,25) y mejora con más presupuesto (0,36 con 6.000).
- **Conclusión de fiabilidad:** el nivel de explicación fiable del modelo principal es el **fragmento** (exacto, fiel, estable y pasa la randomización). El nivel **token** es orientativo: IG es fiel y pasa la randomización del encoder, pero su acuerdo con SHAP es moderado incluso con mucho presupuesto.

## Insights de dominio (7.2)

- **Evolución** (`reports/figures/text_category_evolution.png`): C7 (pasos a nivel y terceros) pasa del 56 % de los informes en 2006-2009 a 0 % en 2022-2026. C5 (procedimientos) pasa del 5 % al 85 % y C6 (SGS) del 1 % al 62 %. Hipótesis por verificar: se investigan menos arrollamientos y más sucesos con enfoque sistémico (Directivas de seguridad ferroviaria 2004/49/CE y 2016/798). También cambia el número de informes por periodo, de 154 a 13.
- **Recomendaciones recurrentes.** Tres aproximaciones, de menos a más fiable:
  1. *Similitud con los resúmenes ERAIL (en inglés):* 21 de 595 recomendaciones repiten casi literalmente otra de 2 o más años antes, pero casi todas son plantillas (C7 de 2006-2009 o "No recommendations are made"). No sirve.
  2. *Similitud con el texto en español de los PDFs* (719 recomendaciones de 289 informes, separadas por número de recomendación y sin destinatarios): con coseno ≥ 0,5 y 3 o más investigaciones a lo largo de 4 o más años, queda **una familia**: adecuar la señalización de los caminos de acceso a pasos a nivel (2008, 2009, 2014, 2017). Con 2 o más investigaciones hay 4 familias (traviesas de madera 2011-2015, visibilidad de una señal 2012-2015...).
  3. ***Reiteraciones explícitas*** (`reports/text_explicit_reiterations.csv`): la propia CIAF escribe "se reitera la recomendación del expediente…" o "se insiste en la aplicación de la recomendación…". **12 informes (2009-2017) reiteran 17 recomendaciones anteriores**, en su mayoría citando el expediente: 24/11, 63/2010 y 51/2012 (gestión de alarmas, reiterada en 2012), 28/2012 y 74/2012 (mantenimiento del material, 2013), 32/11-1 (traviesas de madera, 2015), 28/15-2 (SGS de una empresa ferroviaria, 2015), 10/2016-1 y -2 (línea 210, tramo Flix-Reus, 2017), 43/16-1 (Busdongo, 2017)... Por categoría del informe: C4 5, C6 5, C1 4, C5 4, C3 3, C7 2. Es la señal más directa de recomendaciones que no se implementaron a tiempo. Aparte hay 23 informes que "insisten en la aplicación de medidas existentes" (sin citar una recomendación) y 4 que hablan de "reiteración de accidentes" en un tramo.
  - **Conexión con la XAI:** ES-5433 (2017) reitera dos recomendaciones de 2016 sobre la línea 210, la misma línea de Pradell y Marçà-Falset, los nombres propios que el modelo de embeddings usa para C6. El atajo del modelo apunta a un problema real y recurrente en esa línea.
  - **Límite:** no aparece ninguna reiteración explícita después de 2017. Puede deberse a que el seguimiento pasó a la AESF, a un cambio de redacción o a la segmentación de los informes recientes. Habría que comprobarlo leyendo los informes; no es evidencia de que dejaran de repetirse recomendaciones.
- **Huecos candidatos:** hay 83 pares informe-categoría en los que el texto apunta con fuerza a una categoría (p OOF ≥ 0,7) sin recomendación emitida. Por categoría: C4 17, C1 14, C5 14, C6 14, C2 11, C7 8, C3 5. Cada uno lleva su fragmento de evidencia en `reports/text_gaps.csv`. Ejemplo: ES-698 (2009), con p(C4) = 0,90 y evidencia en comunicaciones contradictorias sobre una autorización de rebase de señal; solo se emitieron C5 y C6. Son candidatos a revisar a mano: también pueden ser errores del modelo o de la etiqueta.

## Caso Angrois (`notebooks/05_angrois.ipynb`)

- Excluido del entrenamiento. 26.552 palabras de entrada, 133 fragmentos. Etiquetas reales (anotación manual): C2, C3, C5, C6.
- **Modelo principal (2006-2015 con recencia): acierta 4 de 7.** Predice C6 (p = 0,57) y descarta bien C1, C4 y C7, pero se queda justo por debajo del umbral en C3 y C5 (0,50) y en C2 (0,41). TF-IDF acierta 5 de 7. La versión anterior del modelo, sin pesos de recencia, acertaba 6 de 7. Los pesos de recencia dan casi todo el peso a 2014-2015 y, en un informe de 2013 tan largo, comprimen las probabilidades hacia 0,5: hay evidencia de muchas categorías, pero ninguna destaca. La mejora media en test no tiene por qué mejorar cada caso.
- **C4 (formación), p = 0,48, sin recomendación emitida:** hueco candidato débil, coherente con un informe centrado en la actuación del maquinista. El LLM que lee el informe le da 0,55 y acierta las otras cuatro categorías reales (C2 0,90, C5 0,85, C6 0,80, C3 0,60).
- Evidencia de C2: los fragmentos con más contribución describen la configuración de la vía y la señalización (señales E'7, E7, E'8, E8, itinerario de entrada). IG dentro del fragmento destaca topónimos (`Santiago`, `Compostela`) e identificadores; acuerdo IG-SHAP en ese fragmento: Spearman 0,13.
- Contrafactual: para que C6 deje de predecirse hay que quitar el 23 % de los fragmentos.
- Contrafactual por frases (`TextExplainer.sentence_counterfactual`): ninguna frase por sí sola cambia la predicción (|Δp| < 0,005). Quitar las 15 frases más influyentes baja C6 de 0,568 a 0,560. En informes largos no existe una "frase decisiva". Las frases más influyentes para C6 y C4 son las del itinerario y las comunicaciones del maquinista (la llamada del interventor, el uso del teléfono de empresa).
- Informes anteriores más parecidos: ES-1042 (2010, C2), ES-1148 (2011, C5), ES-246 (2007, C2, C4, C5, C7).

## Incidencias

- **Segunda fuga (4/11/2026), encontrada por el LLM al leer los informes:** referencias del tipo "Ver Recomendación 64/2024-1", bloques "Se establecen N recomendaciones", la tabla SAFETY RECOMMENDATIONS del apéndice en inglés y "no se establecen recomendaciones". Corregida en `src/text/clean.py` (misma limpieza que `site/engine.js`, paridad en los 357 textos) con tests. Todo el módulo B se regeneró después: las cifras de este documento son posteriores (las anteriores, con fuga, eran F1 test 0,59 para e5 y 0,64 para BETO).
- **Predicciones del LLM perdidas (10/11/2026):** las de la primera comparación estaban en una carpeta temporal que el sistema vació. Se repitió con el texto limpio y ahora se versionan en `annotations/`.
- **Fuga de datos encontrada con los tests (31/10/2026).** El test `test_entrada_del_modelo_no_contiene_las_recomendaciones` encontró 7 informes en los que el texto de las recomendaciones estaba dentro de la entrada del modelo. El RESUMEN de muchos informes termina con la tabla de recomendaciones, encabezada por una línea suelta "Recomendaciones" que `segment.py` no reconocía (solo "Recomendaciones:"). Al corregirlo cambió la entrada de **31 informes**. Efecto: el F1 out-of-fold del TF-IDF bajó de 0,670 a 0,634 (la fuga lo inflaba ~3,6 puntos, porque memorizaba la redacción de las recomendaciones) y el de los embeddings de 0,684 a 0,680. Todas las cifras de este documento son posteriores a la corrección.

- El primer entrenamiento de embeddings murió por falta de memoria (exit 137) al codificar todo el corpus de una vez mientras corría la descarga. Ahora la caché (`data/interim/chunk_embeddings.npz`) es incremental por informe: guarda cada 20 informes, con lotes de 8 y `max_seq_length` de 512.

## Herramienta de auditoría y capa del «porqué no» (2/12/2026)

`python -m src.web.export_reports` analiza los 299 informes, cada uno con un modelo que no lo vio: el principal para 2016+ y Angrois, y validación cruzada de 5 particiones (mismo protocolo, C y tau) para 2006-2015. Estado de cada categoría: coincide (emitida, p ≥ 0,5), posible hueco (no emitida, p ≥ 0,7), hueco débil (0,5-0,7), respaldo parcial (emitida, 0,3-0,5) y poco respaldo (emitida, p < 0,3). En el archivo, el texto respalda 285 de las 393 categorías emitidas (73 %); hay 12 posibles huecos fuertes, 184 débiles y 3 recomendaciones con poco respaldo (ES-10699 C2, ES-2079 C4, ES-936 C6).

**Capa de auditoría** (`src/web/audit_reasons.py`, separada del modelo, que nunca lee la sección de recomendaciones): con reglas explícitas extrae de esa sección por qué no se recomienda y lo clasifica (medida prevista o en marcha, protección existente, circunstancias, competencia de otro organismo, recomendación anterior, sin motivo). También detecta propuestas que no figuran en la base europea y busca otros sucesos en el mismo lugar (nombre de la estación o del municipio).

- De los 12 huecos fuertes (todos C7, 2006-2009): 8 justificados por el propio informe, 3 sin motivo explícito (ES-771, ES-772, ES-769) y 1 posible error de etiqueta (ES-14, que propone agilizar la supresión de su paso a nivel). Otro posible error de etiqueta: ES-653 (recomendación 66/08-1).
- 40 informes no emiten ninguna recomendación, y 29 de ellos sin motivo explícito.
- Seguimiento: ES-485 (Figueres, 03/06/2008) no recomienda porque «está prevista la supresión del paso a nivel», y ES-601 (18/10/2008) es otro accidente en el mismo paso a nivel (PK 247,215).

**Apéndice en inglés.** Desde 2020, el Reglamento (UE) 2020/572 exige un resumen en inglés, y la segmentación lo incluyó en la entrada de 13 informes (en ES-10002, ES-6274 y ES-10126, un 18-20 % de las palabras). No es una fuga (las recomendaciones en inglés ya se limpiaban), pero esos informes repiten su resumen. Pendiente: quitarlo y reentrenar.

## ¿Se intuía con los hechos? Modelo de aviso temprano (`python -m src.text.early_warning`)

Mismo protocolo que el modelo principal (anonimizado, e5-base, C y tau por origen móvil, test 2016+), cambiando solo las secciones de entrada. Es descriptivo: no sustituye al principal.

| Entrada | C | tau | F1 origen móvil | F1 test | AUC test |
|---|---|---|---|---|---|
| Completo (resumen + hechos + análisis + causas) | 0,001 | 2 | 0,572 | 0,673 | 0,817 |
| Solo resumen + hechos | 0,003 | – | 0,530 | 0,641 | 0,760 |
| Solo análisis + causas | 0,001 | 2 | 0,562 | 0,606 | 0,783 |

Diferencia con el completo (IC95 bootstrap pareado): hechos −0,032 de F1 [−0,138; +0,035] y −0,056 de AUC [−0,100; −0,014]; análisis + causas −0,067 de F1 [−0,177; −0,005] y −0,035 de AUC [−0,076; −0,005].

AUC por categoría (completo / hechos): C1 0,92 / 0,95, C2 0,77 / 0,69, C3 0,81 / 0,79, C4 0,90 / 0,81, C5 0,75 / 0,63, C6 0,61 / 0,50, C7 0,97 / 0,97. Las categorías técnicas (C1, C3, C7) se predicen por el tipo de suceso; las humanas y organizativas (C4, C5, C6) dependen del análisis.

En la web (`--web`, cada informe con un modelo que no lo vio, mismas particiones que `export_reports`): de las categorías emitidas y respaldadas por el texto, el 90 % (257) ya las respalda el modelo de hechos y 28 solo se explican por el análisis. Cada informe tiene además un resumen de la auditoría en dos frases (generado con reglas en `site/app.js`, función `brief`).

**Nota de Urda (24 h, 28/10/2026).** Con modelos entrenados con todos los informes: completo C1 0,55, C2 0,48, C3 0,44, C4 0,47, C5 0,51, C6 0,49, C7 0,32 (prácticamente el sesgo del modelo: el texto apenas mueve la puntuación); solo hechos C1 0,69, C2 0,41, C3 0,42, C4 0,27, C5 0,77, C6 0,60, C7 0,26. Es un texto fuera de la distribución de entrenamiento (sin análisis ni causas) y un solo caso sin respuesta conocida: sirve para mostrar los límites, no para validar.

## Angrois como caso central y comparación con O Porriño (informe del proyecto)

- **Por secciones (descomposición exacta, modelo principal):** la contribución de resumen + hechos / análisis a cada categoría, en log-odds, es C1 +0,15 / −0,15, C2 +0,03 / +0,14, C3 +0,07 / +0,25, C4 −0,03 / +0,38, C5 +0,03 / +0,21, C6 +0,09 / +0,41, C7 −0,11 / −0,32. Las cuatro categorías emitidas (C2, C3, C5, C6) salen del análisis; C4 es un posible hueco débil (p 0,52).
- **Probabilidades:** modelo completo 3/7 decisiones; modelo de hechos 6/7 (pero con otra regularización, C 0,003 sin recencia); LLM 4/4 categorías reales.
- **C6:** el fragmento 89 (gobierno del SGS de la empresa ferroviaria: comisiones de seguridad en la circulación, participación sindical). IG, SHAP y LIME comparten 2 palabras de su top-8; Spearman 0,19-0,28.
- **Informes más parecidos:** O Porriño (ES-5165, 2016, similitud 0,60, comparte C2, C3, C5 y C6), Río Huerva, Ascó, Álora, Barcelona França. O Porriño repite la grabación de audio en cabina («en caso de que aún no dispongan de ellos») y el análisis de riesgos operacionales.
- **Repetición de recomendaciones con embeddings:** la similitud e5 entre textos de recomendación está comprimida (0,86-0,94) y da muchos falsos positivos (p. ej., «no se establecen recomendaciones»), así que no se usa como métrica del archivo; solo el par de audio en cabina (0,94) es claro.
