Cualquier archivo que fue demasiado grande (principalmente los modelos entrenados), se podrán encontrar en las siguientes carpetas de Drive:

Nahuatl -> https://drive.google.com/drive/folders/1bqq7C7mHiMlD3ByYZts1CUCXRsXSWA4j?usp=sharing

Sueco -> https://drive.google.com/drive/folders/1E8fCcCGh6oeQ9GQoGWLmMQU9KeuCvRYc?usp=sharing

Interfaz implementada -> https://drive.google.com/drive/folders/1MdBGzs-2RSJcGAk697IqdypbZdbmR-sr?usp=sharing

# PARTE 1 NAHUATL

# Traducción automática español → náhuatl con optimización por Algoritmo de Murciélagos

Proyecto final de **Algoritmos Bioinspirados y Tecnologías del Lenguaje Natural (ABTLN)**, grupo **5IM1**.

| | |
|---|---|
| **Integrantes** | `Juan Diego Barrón Román, Andrés Santiago Garay Rodríguez, Carlos Ariel Torres Martínez, Diego Villa Durán` |
| **Profesor** | `Doctor Héctor Alejandro Acuña Cid` |
| **Par de idiomas** | Español (origen) → Náhuatl (destino) |
| **Algoritmo bioinspirado asignado** | Algoritmo de Murciélagos (*Bat Algorithm*, BA) |
| **Entorno de ejecución usado** | `Google Colab` |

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
y los extraen a `NAH/_modelos_extraidos/`.

| Clave | Contenido del `.zip` |
|---|---|
| `scratch_base`, `scratch_bat` | `modelo.pt` (hiperparámetros + pesos), `spm.model` (tokenizador), `config.json`, `LEEME.txt` |
| `ft_base`, `ft_bat` | Carpeta de `save_pretrained`: `config.json`, `model.safetensors`, archivos del tokenizador |

| Modelo | Enlace |
|---|---|
| `scratch_base` | `https://drive.google.com/drive/folders/15GF-jJUb66cyj5kT2R6KRoefFKAlIsiV?usp=drive_link` |
| `scratch_bat` | `https://drive.google.com/drive/folders/1O4Is44fDFPoYndMPD7HbXZGcvw17NnS0?usp=drive_link` |
| `ft_base` | `https://drive.google.com/drive/folders/1dXRFa9UL-baHDzYrl1DXCULI1gYdJCfZ?usp=drive_link` |
| `ft_bat` | `https://drive.google.com/drive/folders/1EtRrvsbha2VIQpEeqfC7v5SC2OGzkIXs?usp=drive_link` |

---

## 5. Cómo reproducir

**Requisitos:** Python 3.10 o superior; `torch`, `transformers`, `sentencepiece`, `sacrebleu`, `pandas`, `numpy`, `matplotlib`, `accelerate`.
Los cuadernos incluyen una celda `%pip install` con estas dependencias. **Se recomienda GPU**: en CPU el entrenamiento y la búsqueda con el BA son muy lentos.

**Rutas.** Los cuadernos de `experimentos/` detectan `NAH/` automáticamente en local. En Google Colab montan Drive y usan
`/content/drive/MyDrive/5IM1_ABTLN_ProyectoFinal/NAH` (es necesario ajustar para usar en Drive diferente al original).

**Orden de ejecución**

1. `5IM1_ABTLN_ProyectoFinalNAH.ipynb`: entrena y exporta los cuatro modelos (omitir si ya se tienen los `.zip`).
2. `Exp1_linea_base.ipynb`: genera `datos_prueba/` y `exp1/`.
3. `Exp2_optimizacion_BAT.ipynb`: reconstruye la ejecución 1 desde `logs_originales/`, y (opcional) ejecuta las semillas 123 y 2025.
4. `Exp3_4_5_comparacion.ipynb`: comparación, análisis y externo. Incluye un **paso manual** (consulta a Google Translate): se generan `externo/entrada_parte_N.txt`, se pegan las traducciones en `externo/salida_parte_N.txt`, se escribe `FECHA_CONSULTA` y se vuelve a ejecutar.

La partición de datos, el tokenizador y las semillas son deterministas, de modo que el conjunto de prueba es el mismo en todos los cuadernos.

---

# PARTE 2 SUECO

# Traducción automática español → sueco con optimización por Algoritmo de Murciélagos

Proyecto final de **Algoritmos Bioinspirados y Tecnologías del Lenguaje Natural (ABTLN)**, grupo **5IM1**.

|  |  |
| --- | --- |
| **Integrantes** | `Juan Diego Barrón Román, Andrés Santiago Garay Rodríguez, Carlos Ariel Torres Martínez, Diego Villa Durán` |
| **Profesor** | `Doctor Héctor Alejandro Acuña Cid` |
| **Par de idiomas** | Español (origen) → Sueco (destino) |
| **Algoritmo bioinspirado asignado** | Algoritmo de Murciélagos (*Bat Algorithm*, BA) |
| **Entorno de ejecución usado** | `Google Colab` |

---

## 1. Resumen

Se construyen y comparan **cuatro traductores** español → sueco, y se estudia si el Algoritmo de Murciélagos mejora cada uno al optimizar sus hiperparámetros:

| Clave | Modelo | Descripción |
| --- | --- | --- |
| `scratch_base` | Transformer desde cero | Encoder-decoder entrenado desde cero (pesos aleatorios, sin modelos preentrenados) con una configuración típica |
| `scratch_bat` | Transformer desde cero + BA | Mismo Transformer con los hiperparámetros encontrados por el BA |
| `ft_base` | Fine-tuning de NLLB-200 | NLLB-200 destilado (600M) preentrenado, ajustado con hiperparámetros habituales |
| `ft_bat` | Fine-tuning de NLLB-200 + BA | Mismo ajuste con hiperparámetros optimizados por el BA |

**Datos.** Pares paralelos ya limpios (`pares_limpios.tsv`), estadísticas del filtrado (`estadisticas_limpieza.json`) y particiones fijas 80/10/10 (`train.tsv`, `val.tsv` y `test.tsv`), almacenados de forma persistente y reanudable en Google Drive durante la ejecución del notebook.

**Tokenización.** Modelo desde cero: modelo y vocabulario BPE compartido de SentencePiece (`spm_es_sv.model`, `spm_es_sv.vocab`) entrenado exclusivamente con el conjunto de entrenamiento. Fine-tuning: tokenizador propio de NLLB-200.

**Métricas.** BLEU y chrF (`sacrebleu`, configuración por defecto), más precisión, exhaustividad y F1 a nivel de token, y tiempo de inferencia.

---

## 2. Estructura del repositorio

```text
5IM1_ABTLN_ProyectoFinal/
├── README.md
└── SWE/                                   ← trabajo en español → sueco
    ├── datos/
    │   ├── pares_limpios.tsv              ← pares paralelos ya limpios
    │   ├── estadisticas_limpieza.json     ← estadísticas del filtrado
    │   ├── train.tsv                      ← partición 80/10/10
    │   ├── val.tsv                        ← partición 80/10/10
    │   └── test.tsv                       ← partición 80/10/10
    ├── tokenizador/
    │   ├── spm_es_sv.model                ← modelo BPE compartido de SentencePiece
    │   └── spm_es_sv.vocab                ← vocabulario BPE compartido de SentencePiece
    ├── checkpoints/
    │   ├── exp_<familia>_base/            ← best.pt y last.pt
    │   └── exp_<familia>_optimizada/      ← best.pt y last.pt
    ├── experimentos/
    │   ├── evaluar_metricas.py
    │   ├── INSTRUCCIONES.md
    │   ├── Exp1_linea_base.ipynb
    │   ├── Exp2_optimizacion_BAT.ipynb
    │   └── Exp3_4_5_comparacion.ipynb
    └── resultados/
        ├── datos_evaluacion/
        ├── configuraciones/
        ├── registros/
        ├── tablas/
        ├── graficas/
        └── externo/

```

> Nota sobre persistencia: durante la ejecución del notebook, todos los artefactos se almacenan de forma persistente y reanudable en Google Drive.

---

## 3. Descripción de archivos

### 3.1 Código y evaluación

| Archivo | Contenido |
| --- | --- |
| `SWE/experimentos/evaluar_metricas.py` | Herramienta de evaluación reproducible |
| `SWE/experimentos/INSTRUCCIONES.md` | Instrucciones de evaluación reproducible |
| `SWE/experimentos/Exp1_linea_base.ipynb` | **Experimento 1** |
| `SWE/experimentos/Exp2_optimizacion_BAT.ipynb` | **Experimento 2** |
| `SWE/experimentos/Exp3_4_5_comparacion.ipynb` | **Experimento 3**, **Experimento 4** y **Experimento 5** |

### 3.2 `resultados/`

**`datos_evaluacion/`**

| Archivo | Contenido |
| --- | --- |
| `test_subset.tsv` | Subconjunto fijo de prueba, oraciones fuente, referencias y traducciones generadas por cada modelo |

**`configuraciones/`**

| Archivo | Contenido |
| --- | --- |
| `config_base.json` | Parámetros de entrenamiento, decodificación y entorno computacional (entre otros archivos de configuración) |

**`registros/`**

| Archivo | Contenido |
| --- | --- |
| `registro_ejecucion.jsonl` | Trazas de ejecución |
| `tiempos_base.json` | Tiempos de inferencia |
| Historiales y cachés del BA | Cachés e historiales de evaluación del Bat Algorithm |

**`tablas/` y `graficas/**`

| Archivo | Contenido |
| --- | --- |
| `tablas/` | Resúmenes estadísticos y comparativas de métricas (BLEU, chrF) generadas a lo largo de los experimentos 1–5 |
| `graficas/` | Visualizaciones generadas a lo largo de los experimentos 1–5 |

**`externo/`** (Exp. 5)

| Archivo | Contenido |
| --- | --- |
| Traductor externo | Artefactos del Experimento 5 (traductor externo) |

---

## 4. Modelos guardados

Los pesos de los modelos entrenados se guardan en `checkpoints/` en las subcarpetas `exp_<familia>_base/` y `exp_<familia>_optimizada/` (con `best.pt` para la mejor pérdida en validación y `last.pt` para reanudar sesiones interrumpidas), además de los modelos exportados en Drive:

| Modelo | Enlace |
| --- | --- |
| `scratch_base` | `[https://drive.google.com/drive/folders/15GF-jJUb66cyj5kT2R6KRoefFKAlIsiV?usp=drive_link](https://drive.google.com/drive/folders/15GF-jJUb66cyj5kT2R6KRoefFKAlIsiV?usp=drive_link)` |
| `scratch_bat` | `[https://drive.google.com/drive/folders/1O4Is44fDFPoYndMPD7HbXZGcvw17NnS0?usp=drive_link](https://drive.google.com/drive/folders/1O4Is44fDFPoYndMPD7HbXZGcvw17NnS0?usp=drive_link)` |
| `ft_base` | `[https://drive.google.com/drive/folders/1dXRFa9UL-baHDzYrl1DXCULI1gYdJCfZ?usp=drive_link](https://drive.google.com/drive/folders/1dXRFa9UL-baHDzYrl1DXCULI1gYdJCfZ?usp=drive_link)` |
| `ft_bat` | `[https://drive.google.com/drive/folders/1EtRrvsbha2VIQpEeqfC7v5SC2OGzkIXs?usp=drive_link](https://drive.google.com/drive/folders/1EtRrvsbha2VIQpEeqfC7v5SC2OGzkIXs?usp=drive_link)` |

---

## 5. Cómo reproducir

**Entorno:** `Google Colab` (con almacenamiento persistente y reanudable en Google Drive).

**Orden de ejecución y evaluación**

1. Ejecutar el notebook para generar `datos/`, `tokenizador/`, `checkpoints/` (con `best.pt` y `last.pt` para reanudar sesiones interrumpidas) y `resultados/`.
2. Consultar `SWE/experimentos/INSTRUCCIONES.md` y usar `SWE/experimentos/evaluar_metricas.py` junto con los cuadernos en `SWE/experimentos/` (`Exp1_linea_base.ipynb`, `Exp2_optimizacion_BAT.ipynb` y `Exp3_4_5_comparacion.ipynb`).
