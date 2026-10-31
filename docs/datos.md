# Datos: fuentes, obtención y hallazgos

Cuaderno técnico de la recogida de datos (fases 1 y 6). Registra qué se descargó, de dónde, cómo y qué problemas aparecieron. No es texto para el informe final: son notas de trabajo.

Fecha de la recogida: 31/10/2026.

---

## 1. Resumen

| Conjunto | Fuente | Volumen | Script |
|---|---|---|---|
| Base de datos ERAIL (investigaciones + recomendaciones, toda Europa) | ERA, Excel exportado (08/10/2026) | 4.063 investigaciones, 8.615 recomendaciones | `src/data/download_ciaf.py` |
| Informes finales CIAF (PDF) | ERA, carpeta `es-investigations` | 376 PDFs (2006-2025) | `src/data/download_ciaf.py` |
| Índice PDF ↔ ERAIL | derivado | ver sección 3.4 | `src/data/match_erail.py` |
| FRA Form 54 | data.transportation.gov | 225.558 accidentes (1975-08/2026) | `src/data/download_fra.py` |

Reproducir todo:

```bash
python -m src.data.download_ciaf      # ERAIL + PDFs CIAF   (~10 min)
python -m src.data.match_erail        # índice PDF ↔ ERAIL
python -m src.data.inventory_pdfs     # calidad de los PDFs
python -m src.data.download_fra       # FRA (~250 MB)
```

---

## 2. Cómo se localizaron los informes CIAF (registro de la búsqueda)

1. **Web del Ministerio de Transportes (sección CIAF):** responde `403` a peticiones automáticas. No se intentó sortear el bloqueo. Se descarta como fuente para el script.
2. **ERAIL (`erail.era.europa.eu`)**, la antigua base de datos europea de investigaciones: el dominio **ya no existe** (NXDOMAIN). La página de la ERA confirma: *"ERAIL has been disconnected"*.
3. **Página "Rail Accident Investigation" de la ERA** → enlace "Accident Investigation Reports" → `https://www.era.europa.eu/era-folder/accident-investigation`. Contiene:
   - el **Excel con la exportación completa de ERAIL** (`erail database 08.10.2026.xlsx`); el nombre cambia con cada actualización, así que el script lo busca en la página;
   - la carpeta `accident-investigation-reports` → una carpeta por país → una carpeta por año → PDFs.
4. `robots.txt` de la ERA: no prohíbe `/era-folder/` ni `/system/files/`. El script se identifica como proyecto académico, espera 1 s entre peticiones y, si recibe `429 Too Many Requests`, espera y reintenta.

**Incidencia:** una primera descarga recibió `429` porque coincidió con otro rastreo en paralelo (de los informes de Reino Unido). Se añadieron reintentos con espera y no se lanzan rastreos simultáneos.

---

## 3. CIAF / ERAIL: hallazgos

### 3.1 La base ERAIL cambia el planteamiento del etiquetado

El Excel trae dos hojas:

- **Investigations** (56 columnas): tipo de suceso, fecha, lugar, víctimas, daños, *Direct cause description*, *Underlying and root causes description* (factores sistémicos), nº de recomendaciones, fechas del proceso...
- **Safety recommendations** (9 columnas): identificador, fecha, **texto completo de cada recomendación** y la investigación a la que pertenece (`Occurrence`, p. ej. `ES-2566`).

Consecuencia: **no hace falta extraer la sección de recomendaciones de los PDFs para etiquetar**. Los textos ya están separados y enlazados a cada investigación. El etiquetado (fase 2) puede hacerse sobre estos textos.

### 3.2 España en ERAIL

- 357 investigaciones (352 informes finales, 4 abiertas, 1 reclasificada).
- 303 con al menos una recomendación; **613 recomendaciones** en total.
- Idioma de las recomendaciones: la mayoría en **inglés** (traducidas para la ERA); unas pocas en español.
- *Direct cause description* rellena en 231 investigaciones; *root causes* solo en 59.
- **Angrois está: `ES-2566`**, "Train derailment, 24/07/2013, Near Santiago de Compostela", 9 recomendaciones. Además, la ERA aloja una **versión en inglés del informe completo** (`IF_240713_ERA-2014-0070-EN.pdf`, 110 páginas).

### 3.3 Distribución temporal (problema para el split temporal)

| Periodo | Investigaciones |
|---|---|
| 2006-2009 | 175 |
| 2010-2013 | 98 |
| 2014-2017 | 52 |
| 2018-2026 | 32 |

A partir de 2018 llegan muy pocos informes a la ERA (2-6 por año). No sabemos si la CIAF investiga menos o si no los remite todos a la ERA; habría que contrastarlo con el listado del Ministerio. Un split temporal "clásico" dejaría un test muy pequeño. Opciones a decidir en la fase 3:

- train ≤ 2011, validación 2012-2013, test ≥ 2014 (unos 80 informes en test);
- validación cruzada estratificada más un test temporal pequeño, como ya prevé la especificación.

Además, 2006-2007 son informes de la **Dirección General de Ferrocarriles** (la CIAF se crea con el RD 810/2007) y tienen otro formato: unas 7 páginas frente a las más de 30 de los recientes. Es un posible **atajo**: el modelo podría aprender la época por el formato.

### 3.4 Enlace PDF ↔ investigación ERAIL

Los nombres de fichero no son homogéneos (unos 25 formatos). Reglas implementadas en `match_erail.py`:

| Regla | Ejemplo | Interpretación |
|---|---|---|
| id | `IF_271013_231214_CIAF_ES-2902.pdf` | identificador ERAIL explícito |
| antiguo | `IF-090113-240614-CIAF.pdf` | suceso ddmmaa, publicación ddmmaa |
| nuevo | `180718-161104-IF-SN_CIAF.pdf` | publicación, suceso (aammdd o ddmmaa: se elige el que cae en el año de la carpeta) |
| numerado | `2023-114-1126-if.pdf` | año, nº de investigación, mmdd del suceso |
| explícito | `ES 26.09.2014 ...` | fecha del suceso |
| desempate | `IF-260609-221209-CIAF_ALUCHE.pdf` | mismo día que otra investigación: se compara el lugar con el título ERAIL |

Resultado: **348 de 357 investigaciones tienen PDF**. Quedan 8 PDFs ambiguos (dos sucesos el mismo día sin lugar en el nombre), que se resolverán leyendo el texto en la fase 1.

Ficheros especiales:

- `RS-*.pdf` (20 ficheros, 2008-2009): pendiente de ver qué son.
- Duplicados (`*_0.pdf`, `*-1.pdf`): mismo informe subido dos veces; hay que deduplicar por contenido.
- `ES-10479 - Interim Statement`: nota de avance, no informe final. Se marca con `is_interim`.

---

## 4. FRA Form 54: hallazgos

- 225.558 registros, de 1975 a agosto de 2026, 168 columnas documentadas en el diccionario.
- **El enlace al diccionario de la especificación original daba 404**; corregido en `rail-x-proyecto.md` y en `download_fra.py`.
- Familias de causa (primera letra de `Accident Cause Code`): H 80.322 · T 71.430 · M 39.758 · E 31.460 · **S 2.584 (1,1 %)**. La señalización es muy minoritaria: habrá que fusionarla o tratar el desbalanceo.
- **Narrativa**: solo existe desde **1982**; de 1975 a 1981 el campo contiene `NoneNone...`.
- **Fuga de información en la narrativa**: suele enunciar la causa. Ejemplo: código `T222 Worn rail`, narrativa *"...DERAILED THE 7 REAR CARS ACCOUNT OF WORN RAIL"*. En el 56 % de los accidentes de familia T, la narrativa contiene RAIL, TRACK, GAUGE o SWITCH. Implicación para el puente (6.3): el modelo de texto "lee" la respuesta. Hay que enmascarar términos de causa y documentarlo como fuga detectada.

---

## 5. Pendiente

- [x] Completar la descarga y verificar los PDFs (sección 6): 376/376 descargados el 31/10/2026.
- [x] Ver qué son los `RS-*.pdf`: resoluciones del Pleno de la CIAF que solo aprueban recomendaciones (sin hechos ni análisis); se excluyen del dataset en `build_dataset.py`.
- [x] Deduplicar: `build_dataset.py` elige un PDF por investigación (informe final, en español, el más largo). Los 8 ambiguos quedan fuera.
- [ ] Contrastar con el listado del Ministerio cuántos informes faltan en la ERA, sobre todo desde 2018 (requiere navegador).
- [x] Ampliación con RAIB: **no hace falta**. Hay 299 informes CIAF con texto y etiquetas, por encima del umbral de ~150 de la fase 1.

## 6. Calidad de los PDFs

(se completa tras `inventory_pdfs.py` con el corpus completo)

Observado en los primeros 95 PDFs:

- El texto se extrae directamente con PyMuPDF. **Excepción: `2007__ID_230507_140907.pdf` es un escaneo** (0 caracteres en sus 7 páginas) y necesitará OCR.
- Los informes de 2006-2008 son cortos (7-8 páginas, unas 2.000-3.000 palabras); el de Angrois tiene 110 páginas.

## 7. Extracción y segmentación (`extract_text.py`, `segment.py`)

**Limpieza:** se eliminan las líneas que se repiten en más de la mitad de las páginas (cabeceras y pies del ministerio), la numeración "Pág. X de Y" / "Page X of Y" y las líneas de índice con puntos de relleno. Desde ~2010 el número de cada encabezado va en una línea aparte ("1." / "RESUMEN"), así que se unen.

**Secciones canónicas** (solo los encabezados de primer nivel abren sección; los subapartados heredan la de su padre):

| Sección | Encabezados típicos | Uso |
|---|---|---|
| resumen | RESUMEN, SUMMARY | entrada |
| hechos | ANTECEDENTES, UBICACIÓN, RECOGIDA DE DATOS, HECHOS INMEDIATOS DEL SUCESO, MEDIDAS ADOPTADAS | entrada |
| analisis | INVESTIGACIÓN DEL ACCIDENTE, RELACIÓN DE LAS INVESTIGACIONES, ANÁLISIS Y CONCLUSIONES | entrada |
| causas | CONCLUSIONES | entrada |
| recomendaciones | RECOMENDACIONES, **COMENTARIOS Y SUGERENCIAS PARTICULARES** | excluida (etiqueta) |

Decisiones:

- "Comentarios y sugerencias particulares" se trata como recomendaciones: contiene propuestas y sería una fuga de la etiqueta.
- Hay dos plantillas: 2006-2009 (antecedentes / recogida de datos / investigación / conclusiones / recomendaciones) y 2010 en adelante (resumen / hechos inmediatos / relación de investigaciones / **análisis y conclusiones** / medidas / recomendaciones). En la segunda, análisis y causas van juntos, por lo que la sección `causas` falta en muchos informes. Para el modelo da igual, porque la entrada es hechos + análisis + causas.
- En 2006-2007 las conclusiones son de una o dos frases; es real, no un error de segmentación.
- Los encabezados en minúsculas solo se aceptan si son cortos, llevan "." o "-" tras el número y contienen una palabra clave. Así se descartan líneas de texto cortadas que empiezan por número.

Resultado provisional (95 PDFs): 94 con hechos, 94 con análisis y 94 con recomendaciones; el único que falta es el escaneado.
