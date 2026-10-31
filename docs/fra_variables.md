# FRA Form 54: qué variables se conocen antes del accidente

Notas técnicas para el módulo A (fase 6) y para la mejora por fuga de la sección 7.1. La clasificación en código está en `src/tabular/feature_sets.py`; las 155 columnas del CSV están asignadas exactamente una vez.

## Criterio

La tarea es predecir la familia de causa **con condiciones conocidas antes del accidente**. Una variable que solo existe porque el accidente ocurrió, o que registra el resultado de la investigación, es **fuga de información**: sube las métricas en el papel, pero el modelo no sería utilizable para prevenir.

| Grupo | Nº | Ejemplos | Uso |
|---|---|---|---|
| Objetivo | 6 | Accident Cause Code | etiqueta (primera letra → familia) |
| Identificadores | 31 | Accident Number, Train Number, Station, Lat/Long | no se usan |
| **Antes** | 50 | velocidad, clase de vía, densidad, meteorología, visibilidad, hora, tipo de equipo, composición del tren, horas de servicio de la tripulación, señalización, método de operación | modelo honesto |
| **Después (fuga)** | 40 | tipo de accidente, vehículos descarrilados, vagón causante, daños, víctimas, tests de alcohol y drogas, narrativa | solo en el experimento "antes" |
| Dudosas | 28 | códigos suplementarios (Apéndice J), estudios especiales, otro ferrocarril implicado, duplicados | fuera del modelo honesto |

## Evidencia empírica de fuga (registros desde 2000)

Porcentaje de registros con el campo relleno, por familia de causa:

| Campo | E | H | M | S | T |
|---|---|---|---|---|---|
| Causing Car Initials | **81,1** | 0,9 | 0,9 | 0,8 | 1,7 |
| Grade Crossing ID | 0,1 | 0,1 | **36,6** | 0,0 | 0,2 |
| Positive Drug Tests | 0,2 | 0,8 | 0,1 | 0,0 | 0,1 |

- **Accident Type:** el 94 % de la familia T son descarrilamientos; "Hwy-rail crossing" aparece solo en M (37 %); "Side collision" es el 13 % de H.
- **Track Damage Cost** (mediana): T 9.500 $ · E 5.300 $ · M 150 $ · H 100 $ · S 0 $.
- **Narrative:** enuncia la causa ("...ACCOUNT OF WORN RAIL"); en el 56 % de la familia T contiene RAIL, TRACK, GAUGE o SWITCH.

Predicción para la fase 6: el modelo con todas las variables pondrá `Causing Car Initials`, `Accident Type` y `Track Damage Cost` en lo alto del ranking SHAP. Al quitarlas, el F1 bajará. Ese antes/después es el resultado de la sección 7.1.

## Decisiones discutibles (a revisar)

- **Train Speed** se considera "antes": es la velocidad en el momento del accidente, y la especificación la incluye. Aun así, en algunos casos se registra después y puede reflejar la causa (exceso de velocidad → H). Conviene mirar su dependence plot.
- **Hazmat Cars** (número de vagones con mercancías peligrosas) es composición del tren, así que es "antes". En cambio, `Hazmat Cars Damaged` y `Released` son "después".
- **Reporting Railroad Code:** se conoce antes, pero un modelo podría aprender "el ferrocarril X reporta muchas causas H" (diferencias de criterio al reportar). Es candidato a atajo, igual que los nombres de operador en el texto.
- **Adjunct codes:** no está claro si se registran antes o después; quedan fuera.

## Otras características del dataset

- 225.558 registros (1975 a 08/2026). Desde 1982 hay narrativa real; antes el campo contiene "NoneNone...".
- Desbalanceo: H 35,6 % · T 31,7 % · M 17,6 % · E 13,9 % · **S 1,1 %**.
- Cambios de formulario el 1/6/2011 (Subdivision, Signalization, Method of Operation, Special Study): las columnas nuevas están vacías antes de esa fecha. Propuesta: usar los registros desde 2011-06 para el modelo honesto (38.425: H 15.038 · M 9.845 · T 8.483 · E 4.114 · S 941), o tratar los nulos de forma explícita.
