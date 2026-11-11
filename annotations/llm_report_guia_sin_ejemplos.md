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

### C2. Señalización y protección del tren
Señales (incluida su visibilidad), enclavamientos, itinerarios e incompatibilidades, ASFA, ETCS, LZB, balizas, detección de trenes, CTC, software de señalización.

### C3. Material rodante y su mantenimiento
Vehículos: frenos, ruedas, ejes, bogies, puertas, registradores, cabinas; entidades de mantenimiento (ECM).

### C4. Formación y competencias del personal
Formación, reciclaje, habilitaciones, conocimiento de línea, aptitud psicofísica, concienciación del personal ferroviario.

### C5. Procedimientos y normativa operativa
Reglamentos y normas de circulación, consignas, procedimientos operativos, **comunicaciones** entre personal (maquinista, circulación, CRC), trabajos en vía desde el punto de vista operativo.

### C6. Sistema de gestión de la seguridad y organización
SGS de empresas y administradores, evaluación y análisis de riesgos, supervisión de la autoridad (AESF), auditorías, cultura de seguridad, coordinación entre organizaciones, gestión de contratistas.

### C7. Pasos a nivel y terceros
Pasos a nivel (señalización viaria, barreras, supresión), **intrusos y peatones** (vallados, pasos indebidos), campañas de concienciación al público, obstáculos de terceros.

### NINGUNA
El texto no es una recomendación: , una constatación (, ES-40/1), o un texto truncado sin contenido .

---

## 3. Reglas de decisión

1. **Etiqueta lo que se pide cambiar, no la causa del accidente.** Una recomendación de formación tras un fallo de vía es C4.
2. **El destinatario no decide.** "AESF (NSA Spain)" o "Final implementer: ADIF" no implica C6. Solo es C6 si se pide actuar sobre el SGS, el análisis de riesgos o la supervisión.
3. **SGS como vehículo.** : principal = la categoría de X; secundaria C6 solo si el foco es el propio sistema de gestión.
4. **Estudiar la viabilidad cuenta.** se etiqueta por su contenido.
5. **Reiteraciones y extensiones.** se etiqueta por el contenido reiterado. recibe la etiqueta de la recomendación referida; si no se puede saber, C6.
6. **Desvíos y aparatos de vía:** estado físico → C1; enclavamiento o itinerario → C2.
7. **Trabajos en vía:** norma o procedimiento de protección de obras → C5; estado de la infraestructura → C1.
8. **Regulación general** (): C5 si es normativa de circulación; C6 si es el marco de supervisión.
9. **Duda entre dos categorías:** pon la que mejor describa la acción como principal y la otra como secundaria. No pongas más de dos.

