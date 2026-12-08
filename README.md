# NAHUATL

# Traducción automática español → náhuatl con optimización por Algoritmo de Murciélagos

Proyecto final de **Algoritmos Bioinspirados y Tecnologías del Lenguaje Natural (ABTLN)**, grupo **5IM1**.

| | |
|---|---|
| **Integrantes** | `[COMPLETAR]` |
| **Profesor(a)** | `[COMPLETAR]` |
| **Par de idiomas** | Español (origen) → Náhuatl (destino) |
| **Algoritmo bioinspirado asignado** | Algoritmo de Murciélagos (*Bat Algorithm*, BA) |
| **Entorno de ejecución usado** | `[COMPLETAR: p. ej. Google Colab con GPU T4 / equipo local]` |

---

## 1. Resumen

Se construyen y comparan **cuatro traductores** español → náhuatl, y se estudia si el Algoritmo de Murciélagos mejora cada uno al optimizar sus hiperparámetros:

| Clave | Modelo | Descripción |
|---|---|---|
| `scratch_base` | Transformer desde cero | Encoder-decoder entrenado desde cero (pesos aleatorios, sin modelos preentrenados) con una configuración típica |
| `scratch_bat` | Transformer desde cero + BA | Mismo Transformer con los hiperparámetros encontrados por el BA |
| `ft_base` | Fine-tuning de NLLB-200 | NLLB-200 destilado (600M) preentrenado, ajustado con hiperparámetros habituales |
| `ft_bat` | Fine-tuning de NLLB-200 + BA | Mismo ajuste con hiperparámetros optimizados por el BA |

**Datos.** Corpus paralelo **Axolotl** (UNAM) en la versión distribuida por **AmericasNLP 2021**
(`train.es` / `train.nah`, 16,145 pares crudos). Tras la limpieza (nulos, vacíos, duplicados de par y de fuente, copias sin traducir,
longitudes y razones anómalas) quedan **13,069 pares**, divididos 80/10/10 con semilla 42
(10,455 / 1,307 / 1,307). Al filtrar secuencias de más de 64 subpalabras quedan **9,225 / 1,146 / 1,171** (train / validación / prueba).

**Tokenización.** Modelo desde cero: SentencePiece BPE entrenado desde cero solo con el train (vocabulario de 4,000). Fine-tuning: tokenizador propio de NLLB-200.

**Métricas.** BLEU y chrF (`sacrebleu`, configuración por defecto), más precisión, exhaustividad y F1 a nivel de token, y tiempo de inferencia.

---

## 2. Estructura del repositorio

```text
5IM1_ABTLN_ProyectoFinal/
├── README.md
└── NAH/                                   ← todo el trabajo en español → náhuatl
    ├── utils_nah.py                       ← módulo compartido por todos los cuadernos
    ├── 5IM1_ABTLN_ProyectoFinalNAH.ipynb  ← entrenamiento de los modelos y búsqueda con murciélagos
    ├── data/
    │   ├── train.es                       ← corpus (español)
    │   └── train.nah                      ← corpus (náhuatl)
    ├── experimentos/
    │   ├── Exp1_linea_base.ipynb
    │   ├── Exp2_optimizacion_BAT.ipynb
    │   └── Exp3_4_5_comparacion.ipynb
    ├── logs_originales/
    │   ├── bat_scratch_seed42.log         ← registro real de la búsqueda (modelo desde cero)
    │   └── bat_ft_seed42.log              ← registro real de la búsqueda (fine-tuning)
    ├── scratch_base/  scratch_bat/        ← modelos guardados (ver sección 4)
    ├── ft_base/       ft_bat/
    └── resultados/
        ├── datos_prueba/
        ├── exp1/
        ├── exp2/
        │   └── figuras/
        ├── exp3/
        └── externo/
```

> Nota sobre `data/`: `utils_nah.py` usa `data/train.es` y `data/train.nah` si existen; si no, los descarga automáticamente
> desde el repositorio de AmericasNLP en `data/nah/`.

---

## 3. Descripción de archivos

### 3.1 Código

| Archivo | Contenido |
|---|---|
| `NAH/utils_nah.py` | Datos (descarga, limpieza, partición), Transformer desde cero, fine-tuning de NLLB-200, Algoritmo de Murciélagos, carga de modelos desde `.zip`, métricas (BLEU/chrF/P/R/F1), medición de tiempos, lectura de los registros originales y utilidades de registro y gráficas |
| `NAH/5IM1_ABTLN_ProyectoFinalNAH.ipynb` | Versión definitiva donde se entrenan los modelos: pipeline de datos, modelo base, búsqueda con murciélagos (modelo desde cero), evaluación en prueba con la mejor configuración, fine-tuning base y con BA, traductor interactivo con los cuatro modelos y exportación de modelos a `.zip` |
| `NAH/experimentos/Exp1_linea_base.ipynb` | **Experimento 1**: rendimiento inicial de `scratch_base` y `ft_base` |
| `NAH/experimentos/Exp2_optimizacion_BAT.ipynb` | **Experimento 2**: diseño y registros de la optimización con el BA, curvas de convergencia y configuración final |
| `NAH/experimentos/Exp3_4_5_comparacion.ipynb` | **Experimento 3** (base vs. optimizado), **Experimento 4** (análisis cualitativo) y **Experimento 5** (traductor externo) |

### 3.2 `resultados/`

Todas las salidas se generan al ejecutar los cuadernos; no se editan a mano.

**`datos_prueba/`** (Exp. 1)

| Archivo | Contenido |
|---|---|
| `fuentes_test.txt` | Frases en español del conjunto de prueba, una por línea |
| `referencias_test.txt` | Traducciones de referencia, en el mismo orden |

**`exp1/`** (línea base)

| Archivo | Contenido |
|---|---|
| `configuracion_inicial_scratch_base.json`, `configuracion_inicial_ft_base.json` | Hiperparámetros, semilla, épocas, parámetros del modelo, decodificación y estadísticas de datos |
| `entorno.json` | Versiones de Python y librerías, CPU/GPU, RAM y demás datos del entorno de medición |
| `traducciones_test_<modelo>.txt` / `.csv` | Traducciones del conjunto de prueba (txt: una línea por referencia, mismo orden; csv: con fuente y referencia) |
| `metricas_exp1.json` / `metricas_exp1.csv` | BLEU, chrF, P/R/F1 y tiempo de inferencia (media ± desviación en 3 repeticiones) |
| `registro_ejecucion.log` | Registro con marcas de tiempo de toda la ejecución |

**`exp2/`** (optimización con el BA)

| Archivo | Contenido |
|---|---|
| `exp2_scratch_seed42.csv`, `exp2_ft_seed42.csv` | Registro de la **ejecución 1** (reconstruido desde `logs_originales/`): ejecución, semilla, iteración, id de solución, parámetros, F1 de validación, función objetivo `f = 100 − 100·F1`, mejor acumulado y tiempo |
| `exp2_<familia>_seed<semilla>.csv` | Mismo formato para las ejecuciones adicionales, **solo si se ejecutaron** (semillas 123 y 2025) |
| `cache_*.json`, `mejor_config_*.json` | Caché de evaluaciones (permite reanudar) y mejor configuración de cada ejecución adicional |
| `resumen_exp2.json`, `exp2_resumen_mejores.csv` | Mejor valor de validación por ejecución, media y desviación estándar |
| `configuracion_final.json` | Configuración seleccionada (la de la ejecución 1, que es la entrenada) |
| `registro_ejecucion_exp2.log` | Registro de la ejecución del cuaderno |
| `figuras/` | `exp2_<familia>_curvas_individuales.png` (una curva por ejecución) y `exp2_<familia>_curvas_comparacion.png` (curvas superpuestas) |

**`exp3/`** (comparación, análisis y externo)

| Archivo | Contenido |
|---|---|
| `exp3_configuraciones.csv` | Configuración original frente a la seleccionada, por modelo |
| `traducciones_test_<modelo>.txt` | Traducciones de los cuatro modelos sobre el conjunto de prueba (mismo orden que las referencias) |
| `exp3_comparacion.csv` | BLEU, chrF, F1 y tiempo de base vs. optimizado, con diferencia y diferencia absoluta |
| `exp3_validacion_media_desv.csv`, `exp3_resultados.json` | Media y desviación estándar de los mejores valores de validación (Exp. 2) y resultados completos |
| `exp4_ejemplos.csv` | Textos seleccionados con original, referencia y traducciones de cada sistema |
| `exp4_indicadores_frases.csv`, `exp4_indicadores_subconjunto.csv` | Indicadores objetivos (chrF por frase, razón de longitud, copia de la fuente, repeticiones) |
| `exp5_tabla_comparativa.csv`, `exp5_resultados.json` | Puntuaciones de todos los sistemas sobre el subconjunto común |
| `entorno.json`, `registro_ejecucion_exp3_4_5.log` | Entorno y registro de ejecución |

**`externo/`** (Exp. 5)

| Archivo | Contenido |
|---|---|
| `subconjunto_indices.json` | Índices (dentro del conjunto de prueba) de las frases del subconjunto común |
| `entrada_parte_N.txt` | Frases para pegar en el traductor externo (≈4,500 caracteres por parte) |
| `salida_parte_N.txt` | Traducciones devueltas por el traductor externo, sin editar |
| `traducciones_externo_subconjunto.txt` | Traducciones externas unificadas, en el orden del subconjunto |
| `consulta_externo.json` | Sistema, dirección de traducción, URL, **fecha de consulta** y modalidad (manual) |

---

## 4. Modelos guardados

Cada modelo se exporta como `.zip` (o carpeta descomprimida) con el nombre de su clave. Los cuadernos los buscan automáticamente dentro de `NAH/`
(`NAH/<clave>/`, `NAH/<clave>.zip`, `NAH/<clave>/<clave>.zip` o `NAH/salida/exportados/`) y los extraen a `NAH/_modelos_extraidos/`.

| Clave | Contenido del `.zip` |
|---|---|
| `scratch_base`, `scratch_bat` | `modelo.pt` (hiperparámetros + pesos), `spm.model` (tokenizador), `config.json`, `LEEME.txt` |
| `ft_base`, `ft_bat` | Carpeta de `save_pretrained`: `config.json`, `model.safetensors`, archivos del tokenizador |

**Tamaño y GitHub.** Los modelos de fine-tuning pesan del orden de **2.4 GB** cada uno, y GitHub rechaza archivos de más de 100 MB.
Opciones: Git LFS (límite de 2 GB por archivo), una *release*, Hugging Face Hub o Google Drive. Enlaces de descarga:

| Modelo | Enlace |
|---|---|
| `scratch_base` | `[COMPLETAR]` |
| `scratch_bat` | `[COMPLETAR]` |
| `ft_base` | `[COMPLETAR]` |
| `ft_bat` | `[COMPLETAR]` |

Se recomienda un `.gitignore` con `NAH/_modelos_extraidos/`, `NAH/salida/`, `__pycache__/` y los modelos grandes si no se usa LFS.

---

## 5. Cómo reproducir

**Requisitos:** Python 3.10 o superior; `torch`, `transformers`, `sentencepiece`, `sacrebleu`, `pandas`, `numpy`, `matplotlib`, `accelerate`.
Los cuadernos incluyen una celda `%pip install` con estas dependencias. **Se recomienda GPU**: en CPU el entrenamiento y la búsqueda con el BA son muy lentos.

**Rutas.** Los cuadernos de `experimentos/` detectan `NAH/` automáticamente en local. En Google Colab montan Drive y usan
`/content/drive/MyDrive/5IM1_ABTLN_ProyectoFinal/NAH` (ajusta `NAH_DIR` en la primera celda si tu ruta es distinta).

**Orden de ejecución**

1. `5IM1_ABTLN_ProyectoFinalNAH.ipynb`: entrena y exporta los cuatro modelos (omitir si ya se tienen los `.zip`).
2. `Exp1_linea_base.ipynb`: genera `datos_prueba/` y `exp1/`.
3. `Exp2_optimizacion_BAT.ipynb`: reconstruye la ejecución 1 desde `logs_originales/`, y (opcional) ejecuta las semillas 123 y 2025.
4. `Exp3_4_5_comparacion.ipynb`: comparación, análisis y externo. Incluye un **paso manual** (consulta a Google Translate): se generan `externo/entrada_parte_N.txt`, se pegan las traducciones en `externo/salida_parte_N.txt`, se escribe `FECHA_CONSULTA` y se vuelve a ejecutar.

La partición de datos, el tokenizador y las semillas son deterministas, de modo que el conjunto de prueba es el mismo en todos los cuadernos.

---

## 6. Experimentos y su correspondencia con la entrega

| Experimento | Cuaderno | Qué entrega | Salidas |
|---|---|---|---|
| **1. Línea base** | `Exp1_linea_base.ipynb` | Configuración inicial guardada, traducciones del test en el orden de las referencias, BLEU y chrF, tiempo de inferencia con entorno documentado, métricas y registro | `resultados/exp1/`, `resultados/datos_prueba/` |
| **2. Optimización (BA)** | `Exp2_optimizacion_BAT.ipynb` | Parámetros y rangos, representación, operaciones y ecuaciones del BA, función objetivo, presupuesto, CSV con todos los registros, curvas por ejecución y comparación, configuración final | `resultados/exp2/` |
| **3. Base vs. optimizado** | `Exp3_4_5_comparacion.ipynb` (secciones 3.x) | Configuraciones, traducciones del mismo test, BLEU/chrF/tiempo, diferencia absoluta, media y desviación estándar de los mejores valores de validación | `resultados/exp3/` |
| **4. Análisis cualitativo** | `Exp3_4_5_comparacion.ipynb` (sección 4) | 6 textos seleccionados por longitud, con original, referencia y todas las traducciones; indicadores objetivos; plantilla para describir omisiones, orden, concordancia y significado | `resultados/exp3/exp4_*` |
| **5. Sistema externo** | `Exp3_4_5_comparacion.ipynb` (sección 5) | Google Translate (consulta manual) sobre un subconjunto común de 60 frases; BLEU y chrF con las mismas referencias; tabla comparativa | `resultados/externo/`, `resultados/exp3/exp5_*` |

---

## 7. Resultados del entrenamiento (conjunto de prueba, 1,171 frases)

Resultados medidos en el cuaderno de entrenamiento. **Ojo:** su BLEU usa una implementación propia (minúsculas, tokenización por palabras y signos),
**no `sacrebleu`**, por lo que no es comparable con los BLEU de los Experimentos 1, 3 y 5.

| Modelo | F1 de tokens | BLEU (implementación propia) |
|---|---|---|
| `scratch_base` | 0.3062 | 7.43 |
| `scratch_bat` | 0.3445 | 9.57 |
| `ft_base` | 0.3172 | 8.29 |
| `ft_bat` | 0.2210 | 4.66 |

Los resultados con BLEU/chrF de `sacrebleu`, tiempos de inferencia, diferencias y comparación con el sistema externo están en
`resultados/exp1/`, `resultados/exp3/` y `resultados/externo/`. No se repiten aquí para no duplicar cifras.

---

## 8. Decisiones metodológicas, adaptaciones y limitaciones

Información que debe leerse junto con los resultados:

1. **Ejecuciones del Experimento 2.** La **ejecución 1 (semilla 42) es real** y se reconstruye desde `logs_originales/`. Las ejecuciones 2 y 3 (semillas 123 y 2025) **solo existen si se ejecutó la sección correspondiente del cuaderno**; el repositorio no contiene valores simulados.
   Con menos de tres ejecuciones, la media y la desviación estándar se calculan con las disponibles y la desviación queda sin definir (`NaN`) con una sola. `[COMPLETAR: indicar cuántas ejecuciones se realizaron]`.
2. **Presupuesto del BA.** Modelo desde cero: 6 murciélagos × 5 iteraciones; fine-tuning: 5 × 3. Se cumple el mínimo de 5 soluciones por iteración, **no el de 10 iteraciones** (cada evaluación entrena un modelo). La búsqueda de la ejecución 1 del modelo desde cero se interrumpió en la iteración 5, tras 33 evaluaciones, porque la mejor configuración ya estaba identificada.
3. **Función objetivo.** Se usó el **F1 de tokens** sobre un subconjunto de validación (no chrF, que sugiere el guion). Las ejecuciones adicionales registran también chrF de validación. El conjunto de prueba nunca se usó para decidir configuraciones.
4. **Parámetros optimizados.** Hiperparámetros de **entrenamiento** (8 en el modelo desde cero, 7 en el fine-tuning), no de decodificación: el modelo desde cero decodifica de forma voraz.
5. **Variaciones sobre el BA original (Yang, 2010).** El término de velocidad usa `(x* − xᵢ)` en lugar de `(xᵢ − x*)` para moverse hacia la mejor solución, y la caminata local incluye un factor de escala 0.1.
6. **Náhuatl en NLLB-200.** El modelo preentrenado no incluye náhuatl; se usa la etiqueta de idioma sustituta `quy_Latn` (quechua de Ayacucho), que solo funciona como marcador mientras el ajuste enseña al decodificador a producir náhuatl. Verifica la lista oficial de idiomas del modelo.
7. **Resultado de `ft_bat`.** Quedó por debajo de `ft_base`. La búsqueda usó un proxy muy barato (1 época, 1,500 pares, 200 frases de validación) cuyos valores de F1 variaron poco entre configuraciones, por lo que no discriminó bien; eligió una tasa de aprendizaje en el límite inferior del rango. Debe reportarse como limitación del diseño de la búsqueda.
8. **Corpus.** Las referencias mezclan variantes y ortografías del náhuatl (colonial y moderna), lo que limita las métricas basadas en coincidencia de texto.
9. **Sistema externo.** Consulta **manual** a Google Translate sobre un subconjunto de 60 frases; todos los sistemas se evalúan en ese mismo subconjunto. La fecha de consulta queda en `externo/consulta_externo.json`. No se afirma nada sobre su arquitectura interna.
10. **Interpretación de los resultados.** Los BLEU del orden de un dígito indican traducciones de calidad limitada: el corpus es pequeño y de dominio variado. Las diferencias de pocos puntos entre modelos o frente al sistema externo no son concluyentes, sobre todo en el subconjunto de 60 frases.

---

## 9. Datos, licencias y referencias

* **Corpus:** Gutierrez-Vasques, X., Sierra, G. y Pompa, I. H. (2016). *Axolotl: a Web Accessible Parallel Corpus for Spanish-Nahuatl*. LREC. Versión usada: datos de la tarea compartida **AmericasNLP 2021** (`github.com/AmericasNLP/americasnlp2021`). Respeta las condiciones de uso del corpus original.
* **Modelo preentrenado:** NLLB Team (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation*; punto de control `facebook/nllb-200-distilled-600M` (licencia no comercial CC-BY-NC 4.0 según su ficha; verifícalo).
* **Algoritmo:** Yang, X.-S. (2010). *A New Metaheuristic Bat-Inspired Algorithm*. NICSO 2010.
* **Transformer:** Vaswani, A. et al. (2017). *Attention Is All You Need*.
* **Tokenizador:** Kudo, T. y Richardson, J. (2018). *SentencePiece*.
* **Métricas:** Post, M. (2018). *A Call for Clarity in Reporting BLEU Scores* (sacreBLEU); Popović, M. (2015). *chrF: character n-gram F-score for automatic MT evaluation*.

> Revisa el formato exacto de cada referencia según la norma que pida la entrega antes de incluirlas en el artículo.

Durante la ejecución del notebook, todos los artefactos se almacenan de forma persistente y reanudable en Google Drive bajo la siguiente organización:   datos/: Contiene los pares paralelos ya limpios (pares\_limpios.tsv), las estadísticas del filtrado (estadisticas\_limpieza.json) y las particiones fijas 80/10/10 (train.tsv, val.tsv y test.tsv).tokenizador/: Almacena el modelo y vocabulario BPE compartido de SentencePiece (spm\_es\_sv.model, spm\_es\_sv.vocab) entrenado exclusivamente con el conjunto de entrenamiento.checkpoints/: Guarda los pesos de los modelos entrenados en las subcarpetas exp\_<familia>\_base/ y exp\_<familia>\_optimizada/ (best.pt con la mejor pérdida en validación y last.pt para reanudar sesiones interrumpidas).experimentos/: Centraliza los resultados y herramientas de evaluación reproducibles (evaluar\_metricas.py e INSTRUCCIONES.md) divididos en:datos\_evaluacion/: Subconjunto fijo de prueba (test\_subset.tsv), oraciones fuente, referencias y traducciones generadas por cada modelo.configuraciones/: Parámetros de entrenamiento, decodificación y entorno computacional (config\_base.json, etc.).registros/: Trazas de ejecución (registro\_ejecucion.jsonl), tiempos de inferencia (tiempos\_base.json) y cachés/historiales de evaluación del Bat Algorithm.tablas/ y graficas/: Resúmenes estadísticos, comparativas de métricas (BLEU, chrF) y visualizaciones generadas a lo largo de los experimentos 1–5.

