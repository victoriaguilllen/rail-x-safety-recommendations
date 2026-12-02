# Guía de etiquetado de recomendaciones de seguridad

> **Versión 1 (31/10/2026).** Usada para el etiquetado asistido por LLM. Revisa definiciones y ejemplos antes de anotar la muestra manual. Tras anotar unas 20 recomendaciones, revisa los casos dudosos y ajusta la guía. Cualquier cambio posterior obliga a revisar lo ya anotado.

La misma guía se usa para la anotación manual y para el etiquetado asistido con LLM (sección 4.3 de la especificación), así que debe ser autocontenida.

---

## 1. Qué se etiqueta

- **Unidad de anotación: cada recomendación individual** (p. ej. `ES-2566/3`), con su texto de la hoja *Safety recommendations* de ERAIL.
- **Etiqueta del informe = unión** de las etiquetas de sus recomendaciones. Es lo que predice el modelo.
- Etiquetar recomendaciones (frases cortas, de unas 190 caracteres de media) es más rápido y más consistente que etiquetar informes completos, y permite calcular el kappa con más ejemplos.
- Cada recomendación recibe **una categoría principal** y, solo si es claramente necesario, **una secundaria**.

## 2. Categorías

### C1. Infraestructura y mantenimiento de vía
Estado, diseño, inspección o mantenimiento de la infraestructura fija: carril, traviesas, balasto, geometría, desvíos (como elemento físico), obras de fábrica, taludes, drenaje, **electrificación** (catenaria, subestaciones).
- *"Review and optimize the control and preventive maintenance procedures applied to track components located at critical points"* (ES-10616/2)
- *"To study the feasibility of enhancing the superstructure of the area where the accident happened in order to avoid premature track warpings"* (ES-1341/2)
- *"Implementing technical measures in substations to allow to discriminate between high consumption and non-frank short circuits"* (ES-10383/7)

### C2. Señalización y protección del tren
Señales (incluida su visibilidad), enclavamientos, itinerarios e incompatibilidades, ASFA, ETCS, LZB, balizas, detección de trenes, CTC, software de señalización.
- *"To study the feasibility of improving the visibility of the exit signal S1/1 at Rubi station"* (ES-1150/1)
- *"Study the creation of incompatibilities between itineraries through the scissors crossing T72"* (ES-5334/2)
- *"Progressive introduction of balises that could help controlling the speed of the trains... ASFA Digital"* (ES-2566/2)

### C3. Material rodante y su mantenimiento
Vehículos: frenos, ruedas, ejes, bogies, puertas, registradores, cabinas; entidades de mantenimiento (ECM).
- *"Include in their management systems the adjustment and checking of the braking system after wheel reprofiling"* (ES-10251/2)
- *"Procedures and inspection forms for checking notches... produced by the railway wheel lathe"* (ES-788/1)
- *"Implementation of an audio recording system into the driving cabs"* (ES-2566/8)

### C4. Formación y competencias del personal
Formación, reciclaje, habilitaciones, conocimiento de línea, aptitud psicofísica, concienciación del personal ferroviario.
- *"In the training and re-training of signallers, insist in the correct awareness of planned shunting manoeuvres"* (ES-5175/2)
- *"Increase the frequency of service of the allocated drivers, and the number of accompanied travels, in order to consolidate line knowledge"* (ES-5165/2)

### C5. Procedimientos y normativa operativa
Reglamentos y normas de circulación, consignas, procedimientos operativos, **comunicaciones** entre personal (maquinista, circulación, CRC), trabajos en vía desde el punto de vista operativo.
- *"Redraft the procedures governing the reporting of track deformations by train drivers"* (ES-10699/1)
- *"Improve coordination and communications between Signallers managing adjacent control bands"* (ES-10728/4)
- *"Ask the regulator for changing the regulations on track works safety"* (ES-547/1)

### C6. Sistema de gestión de la seguridad y organización
SGS de empresas y administradores, evaluación y análisis de riesgos, supervisión de la autoridad (AESF), auditorías, cultura de seguridad, coordinación entre organizaciones, gestión de contratistas.
- *"In Risk Analysis... it's necessary to make a Risk Analysis of the whole integrated system"* (ES-6255/3)
- *"Revise the SMS of the RU in order to include a procedure... for recovery of qualifications after suspension"* (ES-5060/1)
- *"Restoring the Joint Committees for the safety of rail traffic"* (ES-2566/5)

### C7. Pasos a nivel y terceros
Pasos a nivel (señalización viaria, barreras, supresión), **intrusos y peatones** (vallados, pasos indebidos), campañas de concienciación al público, obstáculos de terceros.
- *"Adapting the LC's road signage to what is settled in the relevant rule"* (ES-1037/1)
- *"To repair the fence as soon as possible, to close this faulty path"* (ES-235/1)
- *"To launch campaigns for people to know the risks of crossing tracks through inappropriate ways"* (ES-285/3)

### NINGUNA
El texto no es una recomendación: *"no recommendations are made"* (ES-485/1), una constatación (*"This LC is planned to be removed"*, ES-40/1), o un texto truncado sin contenido (ES-653/1).

---

## 3. Reglas de decisión

1. **Etiqueta lo que se pide cambiar, no la causa del accidente.** Una recomendación de formación tras un fallo de vía es C4.
2. **El destinatario no decide.** "AESF (NSA Spain)" o "Final implementer: ADIF" no implica C6. Solo es C6 si se pide actuar sobre el SGS, el análisis de riesgos o la supervisión.
3. **SGS como vehículo.** *"Incluir en el SGS un procedimiento de X"*: principal = la categoría de X; secundaria C6 solo si el foco es el propio sistema de gestión.
4. **Estudiar la viabilidad cuenta.** *"To study the feasibility of..."* se etiqueta por su contenido.
5. **Reiteraciones y extensiones.** *"Se reitera la recomendación..."* se etiqueta por el contenido reiterado. *"Ensure the extension of recommendation 54/13-3.1 to other RUs"* (ES-2566/4) recibe la etiqueta de la recomendación referida; si no se puede saber, C6.
6. **Desvíos y aparatos de vía:** estado físico → C1; enclavamiento o itinerario → C2.
7. **Trabajos en vía:** norma o procedimiento de protección de obras → C5; estado de la infraestructura → C1.
8. **Regulación general** (*"modify the regulations"*): C5 si es normativa de circulación; C6 si es el marco de supervisión.
9. **Duda entre dos categorías:** pon la que mejor describa la acción como principal y la otra como secundaria. No pongas más de dos.

## 4. Formato de salida

`data/processed/labels_recs.csv`:

| rec_id | occurrence_id | label_main | label_secondary | source | annotator_note |
|---|---|---|---|---|---|
| ES-2566/3 | ES-2566 | C6 | | manual | |

- `source`: `manual` o `llm`.
- `labels.csv` (por informe) se genera agregando: un informe tiene la categoría Ck si alguna de sus recomendaciones la tiene como principal o secundaria.

## 5. Muestra para anotación manual

- Estratificada por año del suceso (2006-2009, 2010-2013, 2014-2017, 2018+), unos 70 informes. Con unas 2 recomendaciones por informe, salen unas 140 recomendaciones.
- **Angrois (ES-2566) se anota a mano** aunque no entre en el entrenamiento.
- El LLM etiqueta **también** la muestra manual, sin ver tus etiquetas, para calcular el kappa de Cohen por categoría.

## 6. Decisiones tomadas (revisables)

- **C3 (material rodante):** se mantiene; tras el etiquetado se cuenta y, si hay menos de 15 informes, se fusiona (sección 4.2 de la especificación).
- **C7:** una sola categoría para pasos a nivel e intrusos/público. Separarla dejaría dos clases pequeñas y ambas comparten el actor (terceros ajenos al ferrocarril).
- **Electrificación:** dentro de C1 (infraestructura fija). Hay muy pocas recomendaciones de este tipo.
