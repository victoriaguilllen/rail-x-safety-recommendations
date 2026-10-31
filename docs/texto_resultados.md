# Módulo B (texto CIAF): resultados técnicos

Notas de trabajo con métricas para el informe. Reproducir con:

```bash
python -m src.text.build_dataset      # texto + etiquetas -> data/processed/text_dataset.parquet
python -m src.text.train_baseline     # TF-IDF + LR       -> reports/text_baseline_*.csv
python -m src.text.train_embeddings   # e5 + LR           -> reports/text_embeddings_*.csv
python -m src.xai.text_global         # términos y atajos -> reports/text_baseline_top_terms.csv
```

`src.xai.text_local.TextExplainer` (contribución por fragmento, IG, SHAP, informes similares) es una librería que usan el notebook de XAI y el caso Angrois.

## Datos y split

- 376 PDFs descargados de la ERA; 299 informes con texto utilizable y etiquetas (C1-C7). Se excluyen las resoluciones `RS-*` del Pleno, que solo contienen recomendaciones. Angrois (ES-2566) queda fuera del entrenamiento y se reserva para el caso de estudio.
- Split temporal: train 2006-2012 (208) · validación 2013-2015 (41) · test 2016+ (49).
- Hay dos evaluaciones: el split temporal y una CV estratificada multietiqueta de 5 folds (out-of-fold sobre 298 informes).
- **C** se elige con una CV de 3 folds sobre train+validación. Con solo 41 informes, la validación temporal por sí sola era demasiado ruidosa para elegir C.

## Métricas (F1 macro / ROC-AUC macro)

| Modelo | Train | Val | **Test** | AUC test | F1 OOF | AUC OOF |
|---|---|---|---|---|---|---|
| TF-IDF + LR (C = 1) | 0,908 | 0,396 | **0,395** | 0,748 | 0,670 | 0,916 |
| e5-base fragmentos + LR (C = 0,003) | 0,809 | 0,511 | **0,607** | 0,773 | 0,684 | 0,920 |

- En el split temporal, los embeddings ganan con claridad (+21 puntos de F1 en test). En la CV aleatoria la diferencia es pequeña. El TF-IDF memoriza vocabulario de época (nombres de señales, años, PK) que no se transfiere a informes posteriores: es la misma señal de atajo que detecta `text_global`.
- **C6 (SGS y organización)** es la categoría más débil en el split temporal (AUC test 0,46-0,53). Su vocabulario cambia con los años: el lenguaje del SGS aparece en los informes recientes.
- El C óptimo de los embeddings es muy pequeño (0,003, con un mínimo de la rejilla de 0,001): hace falta regularizar mucho con 768 dimensiones y unos 250 informes.

## XAI

- **Atajos en el TF-IDF:** 11 de los 140 términos principales (20 por categoría) son contexto y no contenido: identificadores de señal (`s1`, `salida s1`), años (`de 2009`, `2015`), PK y distancias (`kilometrico 28`, `800 metros`). Se concentran en C4 y C6.
- **Descomposición por fragmentos** (embeddings): exacta, porque el modelo es lineal sobre la media de los fragmentos. El error de reconstrucción del logit es de unos 1e-6.
- **IG frente a SHAP por token** (ES-2566, fragmento principal de su categoría más probable): Spearman 0,20 y 0 tokens en común en el top-10. A nivel de token, los dos métodos apenas coinciden. Hay que comentarlo en la discusión de fiabilidad y repetirlo sobre más fragmentos antes de sacar conclusiones.
- **Informes similares:** las similitudes coseno de e5 están todas en torno a 0,98 (anisotropía típica de e5). Sirven para ordenar, pero su valor absoluto no se puede interpretar.

## Incidencias

- El primer entrenamiento de embeddings murió por falta de memoria (exit 137) al codificar todo el corpus de una vez mientras corría la descarga. Ahora la caché (`data/interim/chunk_embeddings.npz`) es incremental por informe: guarda cada 20 informes, con lotes de 8 y `max_seq_length` de 512.
