# Experimentos de traducción es <-> sv

Generado el 2026-12-02. Todo se regenera ejecutando el notebook completo en este orden:

1. Celdas 1-13: configuración, datos, tokenizador, modelos y utilidades (familia de modelo: `scratch`).
2. Celda 14 (Exp. 1): entrena el modelo base, fija el subconjunto de prueba, traduce y mide BLEU/chrF y tiempo.
3. Celda 15 (Exp. 2): Bat Algorithm sobre hiperparámetros, 3 ejecuciones (solo validación) y entrenamiento final de la mejor configuración.
4. Celda 16 (Exp. 3): modelo optimizado vs base en prueba, resumen estadístico.
5. Celda 17 (Exp. 4): ejemplos cualitativos. Celda 18 (Exp. 5): traductor externo.

Carpetas: `datos_evaluacion/` (subconjunto de prueba, fuentes, referencias y traducciones, una oración por línea y en el
mismo orden), `configuraciones/`, `registros/` (CSV de la optimización y registro de ejecución), `graficas/`, `tablas/`.
Los checkpoints están en `checkpoints/exp_scratch_base` y `checkpoints/exp_scratch_optimizada`.
Métricas: `python evaluar_metricas.py hipotesis.txt referencias.txt`.

Versiones: python 3.13.16, torch 2.14.1+cu130, transformers 5.22.1, sacrebleu 2.6.0.
Instalación: `pip install sentencepiece sacrebleu transformers deep-translator`.

Datos: Europarl v8 y OpenSubtitles v2018 (par es-sv) desde OPUS, descargados por la celda 5 desde
https://object.pouta.csc.fi/OPUS-Europarl/v8/moses/es-sv.txt.zip, https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/moses/es-sv.txt.zip. Particiones 80/10/10 con semilla 42. Semillas del Bat Algorithm: [42, 123, 2024].
Los conjuntos son de uso autorizado según la licencia de cada corpus; el modelo preentrenado NLLB es CC-BY-NC.
