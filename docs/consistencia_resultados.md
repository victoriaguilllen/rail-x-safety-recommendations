# Puente: consistencia de explicaciones entre modalidades (FRA)

Contribución propia (sección 6.3). Reproducir con `python -m src.xai.consistency` (~5 min). Requiere el modelo `models/fra_lightgbm_honesto.joblib` del módulo A.

## Montaje

- **Mismos accidentes, dos modalidades.** 30.717 accidentes FRA (2011-2026) con el mismo split temporal del módulo A. Test 2024-2026; muestra de 3.000 accidentes para las atribuciones.
  - **Tabular:** el LightGBM honesto del módulo A (condiciones previas al accidente). Atribución: TreeSHAP a la familia real.
  - **Texto:** TF-IDF (sin números ni identificadores) + regresión logística multinomial sobre la narrativa. Atribución: contribución exacta tf-idf × coeficiente de la familia real.
- **Espacio común:** cada variable tabular y cada término se asigna a un *dominio de evidencia* con el nombre de las familias (T vía, H humano, S señalización, E material, M externo), o a contexto / sin dominio. Se suma la atribución por dominio.
  - Variables: asignación manual en `FEATURE_DOMAIN`. Fecha, lugar, ferrocarril, sentido y pasajeros van a contexto.
  - Términos: dos léxicos.
    1. **Automático (principal):** a partir de las descripciones oficiales de los 384 códigos de causa FRA. Una palabra pertenece al dominio F si aparece en 2 o más códigos y al menos el 80 % son de F. No usa ni las narrativas ni el modelo, así que no es circular. Resultado: T 23 palabras, H 64, S 3, E 74, M 30. Tiene ruido: `drawbar` y `block` caen en H, y S está casi vacío porque hay pocos códigos S.
    2. **Manual:** léxico corto de dominio que excluye a propósito términos ambiguos (`switch`, `truck`, `brake`, `derail`).
  - **Control:** se repite todo con los dominios barajados (20 permutaciones), lo que da el nivel de azar de cada métrica.

## Rendimiento

| Modelo | F1 macro test | ROC-AUC OvR test |
|---|---|---|
| Tabular (LightGBM honesto) | 0,441 | 0,794 |
| Texto (narrativa) | 0,722 | 0,945 |

La narrativa se escribe **después** del accidente y suele nombrar la causa. Es información que el modelo tabular honesto no tiene, por construcción. La comparación no es entre dos modelos equivalentes, sino entre lo que se sabe antes y lo que se sabe después.

## Resultados (`reports/consistency_metrics.csv`)

| Métrica | Léxico códigos FRA | Léxico manual | Control permutado |
|---|---|---|---|
| Mismo dominio principal en ambos modelos | 28,4 % | 30,4 % | 21-25 % |
| Spearman medio entre dominios (por registro) | 0,04 | 0,11 | 0,00-0,05 |
| Dominio principal = familia real, **tabular** | 29,4 % | 29,4 % | ~21 % |
| Dominio principal = familia real, **texto** | 65,2 % | 69,9 % | ~22 % |
| Registros con algún término del léxico | 93,6 % | 90,5 % | |
| Peso de términos sin dominio en el texto | 78 % | 81 % | |
| Peso del contexto en el tabular | 27,8 % | | |

1. **Las explicaciones de las dos modalidades apenas coinciden**: el acuerdo queda poco por encima del azar con los dos léxicos.
2. **Las explicaciones del texto son de dominio**: en dos de cada tres accidentes, el dominio con más atribución es la familia real (azar: ~22 %).
3. **Las del tabular no**: 29 % frente a ~21 % de azar. Cuando el tabular acierta, lo hace por indicadores indirectos del tipo de operación y del lugar, no por evidencia del mecanismo. Además, el 28 % de su atribución está en variables de contexto (estado, ferrocarril, fecha).
4. **Robustez:** las conclusiones son iguales con los dos léxicos. Reasignar `Maximum Speed` (la variable más implicada) de T a contexto cambia poco el resultado (dominio compartido 28 % → 31 %; alineación del tabular 29 % → 33 %).

### Por familia (`reports/consistency_by_class.csv`, léxico de códigos)

| Familia | n | Dominio principal medio: tabular / texto | Spearman global | Alineación tabular / texto | Variable tabular más frecuente |
|---|---|---|---|---|---|
| E material | 281 | T / E | −0,3 | 0,31 / 0,66 | Method of Operation |
| H humano | 1.068 | H / H | 0,7 | 0,46 / 0,85 | Train Speed |
| M externo | 933 | T / M | −0,4 | 0,09 / 0,48 | Maximum Speed |
| S señalización | 62 | T / E | −0,6 | 0,05 / 0,00 | State Code |
| T vía | 656 | T / T | 0,3 | 0,33 / 0,62 | Equipment Type |

- **H (factor humano)** es la única familia en la que las dos modalidades coinciden (Spearman global 0,7). En la tabla, la variable principal más frecuente es `Train Speed`; en el texto pesan `failed to`, `improperly lined` y `shoved`.
- **M (externos)**: en la tabla domina `Maximum Speed` y en el texto `crossing` o `vehicle`. Los pasos a nivel se dan en línea principal, con velocidad máxima alta, y el tabular usa la velocidad como indicador del lugar.
- **S (señalización)**: con solo 62 casos y 3 palabras en el léxico automático, no hay alineación en ninguna modalidad. Es el límite del método.

### Desacuerdos (`reports/consistency_disagreements.csv`)

Hay 1.459 accidentes que **ambos modelos clasifican bien**. En 937 de ellos (64 %), el dominio principal de sus explicaciones es distinto. Los patrones más frecuentes:

| Tabular → Texto | n | Ejemplo |
|---|---|---|
| T → H | 241 | familia H; tabular: `Maximum Speed`; texto: `latched`. "SHOVING YARD TRACK DERAILED 2 RAILCARS DUE TO SWITCH NOT LATCHED OR LOCKED" |
| T → M | 236 | familia M; tabular: `Maximum Speed`; texto: `crossing`. "AMTRAK ... COLLIDED WITH A TRUCK WITH A BOAT TRAILER ..." |
| E → H | 132 | familia H; tabular: `State Code`; texto: `ran through`. "... THEY RAN THROUGH THE Y13/HL SWITCH ..." |
| T → E | 108 | familia M; tabular: `Maximum Speed`; texto: `lift`. "EXCESSIVE BUFF FORCE ... RESULTED IN WHEEL LIFT ..." |

En los desacuerdos, la variable tabular principal es `Maximum Speed` (368), `Equipment Type` (131), `Train Speed` (110), `State Code` (79) o `Reporting Railroad Code` (60). Son **atajos de contexto** del tabular: aciertan la familia por el *tipo de operación* (patio frente a línea, ferrocarril, estado) y no por el mecanismo. Es lo que predice la sección 6.3: el desacuerdo entre modalidades señala atajos en uno de los modelos.

## Límites

- La asignación a dominios es una decisión del analista. Se ha mitigado con dos léxicos y un control permutado, pero no se elimina.
- Casi el 80 % de la atribución del texto está en términos sin dominio. Las métricas se apoyan en la fracción con dominio (presente en más del 90 % de los registros).
- El texto conoce información posterior al accidente: su mejor alineación no lo hace utilizable para predecir antes del accidente.
- Un léxico construido con las palabras de mayor coeficiente del propio modelo inflaría la alineación del texto (sería circular), por eso no se ha hecho.
