#!/usr/bin/env python3
# Uso: python evaluar_metricas.py hipotesis.txt referencias.txt [--salida metricas.json]
# Una oración por línea; hipótesis y referencias deben tener el mismo orden y número de líneas.
import argparse, json
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF

def leer(ruta):
    with open(ruta, encoding="utf-8") as f:
        lineas = f.read().split("\n")
    if lineas and lineas[-1] == "":
        lineas.pop()
    return lineas

def metricas(hipotesis, referencias):
    assert len(hipotesis) == len(referencias), f"{len(hipotesis)} hipótesis vs {len(referencias)} referencias"
    bleu, chrf = BLEU(), CHRF()
    b = bleu.corpus_score(hipotesis, [referencias])
    c = chrf.corpus_score(hipotesis, [referencias])
    try:
        firmas = dict(firma_bleu=str(bleu.get_signature()), firma_chrf=str(chrf.get_signature()))
    except Exception:
        firmas = {}
    return dict(BLEU=round(b.score, 2), chrF=round(c.score, 2), oraciones=len(referencias),
                sacrebleu=sacrebleu.__version__, **firmas)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hipotesis"); ap.add_argument("referencias"); ap.add_argument("--salida")
    a = ap.parse_args()
    res = metricas(leer(a.hipotesis), leer(a.referencias))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if a.salida:
        with open(a.salida, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
