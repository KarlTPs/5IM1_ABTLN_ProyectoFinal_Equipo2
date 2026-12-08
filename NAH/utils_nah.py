# -*- coding: utf-8 -*-
"""
utils_nah.py  -  Funciones compartidas por los cuadernos de los experimentos (español -> náhuatl).

Coloca este archivo en la carpeta NAH, junto a los cuadernos. Reúne, sin cambios de lógica, el código
del cuaderno 5IM1_ABTLN_ProyectoFinalNAH (datos, limpieza, Transformer desde cero, fine-tuning de NLLB,
Algoritmo de Murciélagos) y añade: localización/carga de modelos desde sus .zip, métricas (BLEU/chrF con
sacrebleu), medición de tiempos, lectura de los registros originales del murciélago y utilidades de
registro (CSV, logs, gráficas).
"""
import ast
import copy
import gc
import json
import logging
import math
import os
import platform
import random
import re
import shutil
import sys
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # solo se necesita para los modelos de fine-tuning
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup
    from transformers.utils import logging as _hf_logging
    _hf_logging.set_verbosity_error()
    _hf_logging.disable_progress_bar()
except ImportError:  # pragma: no cover
    AutoTokenizer = AutoModelForSeq2SeqLM = get_linear_schedule_with_warmup = None

import warnings
warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")

# =============================================================================
# Constantes
# =============================================================================
PAD, UNK, BOS, EOS = 0, 1, 2, 3
NAH_BASE = ("https://raw.githubusercontent.com/AmericasNLP/americasnlp2021/"
            "main/data/nahuatl-spanish/")
PRETRAINED = "facebook/nllb-200-distilled-600M"
SRC_CODE = "spa_Latn"
TGT_CODE = "quy_Latn"      # etiqueta sustituta: NLLB-200 no incluye náhuatl
MAX_LEN = 64               # tokens por secuencia
EVAL_BEAMS = 4             # haz usado para evaluar el modelo de fine-tuning

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = DEVICE.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8

# Configuraciones (iguales a las del cuaderno de entrenamiento)
BASELINE = dict(d_model=256, n_heads=4, n_layers=3, ff_mult=4, dropout=0.1,
                lr=5e-4, label_smoothing=0.1, batch_size=64)
BEST_CFG_SCRATCH = {'d_model': 256, 'n_heads': 4, 'n_layers': 3, 'ff_mult': 4, 'dropout': 0.06,
                    'lr': 0.0006169, 'label_smoothing': 0.0863, 'batch_size': 32}
FT_BASELINE = dict(lr=5e-5, weight_decay=0.01, warmup_ratio=0.1, label_smoothing=0.1,
                   dropout=0.1, batch_size=16, freeze_embeddings=True)
FT_BEST_CFG = {'lr': 1e-05, 'weight_decay': 0.0972, 'warmup_ratio': 0.183, 'label_smoothing': 0.2,
               'dropout': 0.027, 'batch_size': 8, 'freeze_embeddings': True}

# Espacios de búsqueda del Algoritmo de Murciélagos (cada murciélago es un vector en [0,1]^D)
SPACE_SCRATCH = [
    ("d_model",         "choice", [128, 256, 384]),
    ("n_heads",         "choice", [2, 4, 8]),
    ("n_layers",        "choice", [1, 2, 3, 4]),
    ("ff_mult",         "choice", [2, 4]),
    ("dropout",         "float",  (0.05, 0.40)),
    ("lr",              "log",    (2e-4, 2e-3)),
    ("label_smoothing", "float",  (0.0, 0.20)),
    ("batch_size",      "choice", [32, 64, 128]),
]
SPACE_FT = [
    ("lr",                "log",    (1e-5, 3e-4)),
    ("weight_decay",      "float",  (0.0, 0.1)),
    ("warmup_ratio",      "float",  (0.0, 0.2)),
    ("label_smoothing",   "float",  (0.0, 0.2)),
    ("dropout",           "float",  (0.0, 0.3)),
    ("batch_size",        "choice", [8, 16, 32]),
    ("freeze_embeddings", "choice", [True, False]),
]
SPACES = {"scratch": SPACE_SCRATCH, "ft": SPACE_FT}
BASELINES = {"scratch": BASELINE, "ft": FT_BASELINE}
BEST_CFGS = {"scratch": BEST_CFG_SCRATCH, "ft": FT_BEST_CFG}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_gpu():
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# =============================================================================
# Datos: descarga, limpieza, partición y tokenización (idéntico al cuaderno de entrenamiento)
# =============================================================================
def download(url, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"  descargando {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


def read_lines(path):
    lines = Path(path).read_text(encoding="utf-8").split("\n")  # no usar splitlines() (rompe en U+2028)
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def load_nahuatl(data_dir: Path):
    es = read_lines(download(NAH_BASE + "train.es", Path(data_dir) / "nah" / "train.es"))
    nah = read_lines(download(NAH_BASE + "train.nah", Path(data_dir) / "nah" / "train.nah"))
    assert len(es) == len(nah), "El corpus ES-NAH no está alineado"
    return es, nah


_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_ALPHA = re.compile(r"[^\W\d_]")


def normalize(s):
    if not isinstance(s, str):
        return np.nan
    s = unicodedata.normalize("NFC", s)
    s = _CTRL.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if s else np.nan


def clean_pairs(src, tgt, max_words=60, max_ratio=3.0):
    df = pd.DataFrame({"src": src, "tgt": tgt})
    stats = {"crudo": len(df)}
    df["src"] = df["src"].map(normalize)
    df["tgt"] = df["tgt"].map(normalize)
    df = df.dropna()
    stats["sin_nulos_ni_vacios"] = len(df)
    df = df.drop_duplicates()
    stats["sin_pares_duplicados"] = len(df)
    df = df[~df["src"].str.lower().duplicated()]
    stats["sin_fuentes_duplicadas"] = len(df)
    df = df[df["src"] != df["tgt"]]
    df = df[df["src"].map(lambda s: bool(_ALPHA.search(s))) & df["tgt"].map(lambda s: bool(_ALPHA.search(s)))]
    stats["sin_copias_ni_sin_letras"] = len(df)
    ns, nt = df["src"].str.split().str.len(), df["tgt"].str.split().str.len()
    keep = (ns <= max_words) & (nt <= max_words) & (ns / nt <= max_ratio) & (nt / ns <= max_ratio)
    df = df[keep].reset_index(drop=True)
    stats["tras_filtro_longitud"] = len(df)
    return df, stats


def split_df(df, seed, frac=(0.8, 0.1, 0.1)):
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    a, b = int(n * frac[0]), int(n * (frac[0] + frac[1]))
    return df.iloc[:a].reset_index(drop=True), df.iloc[a:b].reset_index(drop=True), df.iloc[b:].reset_index(drop=True)


def encode_split(sp, df, max_len=MAX_LEN):
    """Lista de (ids_src, ids_tgt, texto_src, texto_tgt); descarta secuencias > max_len subpalabras."""
    out = []
    for s, t in zip(df["src"], df["tgt"]):
        a = sp.encode(s) + [EOS]
        b = [BOS] + sp.encode(t) + [EOS]
        if len(a) <= max_len and len(b) <= max_len:
            out.append((a, b, s, t))
    return out


def preparar_datos(data_dir, sp, seed=42, max_len=MAX_LEN):
    """Reproduce exactamente la partición train/val/test del entrenamiento."""
    src, tgt = load_nahuatl(Path(data_dir))
    df, stats = clean_pairs(src, tgt, max_words=60)
    tr_df, va_df, te_df = split_df(df, seed)
    train, val, test = (encode_split(sp, d, max_len) for d in (tr_df, va_df, te_df))
    return {"train": train, "val": val, "test": test, "stats": stats,
            "n_antes_filtro_subpalabras": {"train": len(tr_df), "val": len(va_df), "test": len(te_df)}}


def textos(pares):
    """(fuentes, referencias) de una lista de pares."""
    return [p[2] for p in pares], [p[3] for p in pares]


def pad_batch(seqs):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs], dtype=torch.long)


def make_batches(data, bs, shuffle, rng):
    idx = list(range(len(data)))
    if shuffle:
        rng.shuffle(idx)
        blocks = [idx[i:i + bs * 50] for i in range(0, len(idx), bs * 50)]
        idx = [j for blk in blocks for j in sorted(blk, key=lambda k: len(data[k][0]))]
    else:
        idx = sorted(idx, key=lambda k: len(data[k][0]))
    batches = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if shuffle:
        rng.shuffle(batches)
    return batches


# =============================================================================
# Modelo 1: Transformer encoder-decoder desde cero
# =============================================================================
class Seq2Seq(nn.Module):
    def __init__(self, vocab, d_model, n_heads, n_layers, ff_mult, dropout, max_pos=512):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab, d_model, padding_idx=PAD)
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_pos, d_model)
        pos = torch.arange(max_pos).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.tf = nn.Transformer(d_model, n_heads, n_layers, n_layers, d_model * ff_mult,
                                 dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(d_model, vocab, bias=False)
        for p in self.tf.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.emb.weight, 0.0, d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[PAD].zero_()
        self.out.weight = self.emb.weight

    def _embed(self, x):
        return self.drop(self.emb(x) * math.sqrt(self.d_model) + self.pe[: x.size(1)])

    def encode(self, src):
        mask = src.eq(PAD)
        return self.tf.encoder(self._embed(src), src_key_padding_mask=mask), mask

    def decode(self, tgt_in, memory, mem_mask):
        T = tgt_in.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), 1)
        h = self.tf.decoder(self._embed(tgt_in), memory, tgt_mask=causal, memory_key_padding_mask=mem_mask)
        return self.out(h)

    def forward(self, src, tgt_in):
        mem, mm = self.encode(src)
        return self.decode(tgt_in, mem, mm)


def build_model(cfg, vocab):
    return Seq2Seq(vocab, cfg["d_model"], cfg["n_heads"], cfg["n_layers"], cfg["ff_mult"], cfg["dropout"])


@torch.no_grad()
def eval_loss(model, data, vocab, device, bs=64):
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    total, ntok = 0.0, 0
    for b in make_batches(data, bs, False, None):
        src = pad_batch([data[i][0] for i in b]).to(device)
        tgt = pad_batch([data[i][1] for i in b]).to(device)
        logits = model(src, tgt[:, :-1])
        total += crit(logits.reshape(-1, vocab), tgt[:, 1:].reshape(-1)).item()
        ntok += tgt[:, 1:].ne(PAD).sum().item()
    return total / max(ntok, 1)


def train_model(cfg, train, val, vocab, epochs, device, seed, patience=3, verbose=False):
    set_seed(seed)
    model = build_model(cfg, vocab).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98), eps=1e-9)
    total_steps = math.ceil(len(train) / cfg["batch_size"]) * epochs
    warm = max(30, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, math.sqrt(warm / (s + 1))))
    crit = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=cfg["label_smoothing"])
    rng = random.Random(seed)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        run, nb = 0.0, 0
        for b in make_batches(train, cfg["batch_size"], True, rng):
            src = pad_batch([train[i][0] for i in b]).to(device)
            tgt = pad_batch([train[i][1] for i in b]).to(device)
            logits = model(src, tgt[:, :-1])
            loss = crit(logits.reshape(-1, vocab), tgt[:, 1:].reshape(-1))
            if not torch.isfinite(loss):
                return model, float("inf"), hist
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run, nb = run + loss.item(), nb + 1
        vl = eval_loss(model, val, vocab, device)
        hist.append({"epoch": ep, "train_loss": run / max(nb, 1), "val_loss": vl})
        if verbose:
            print(f"    época {ep:02d}  train {run / max(nb, 1):.3f}  val {vl:.3f}")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best, hist


@torch.no_grad()
def translate_scratch(model, srcs, device, bs=64):
    """Decodificación voraz (greedy) sobre listas de ids; devuelve listas de ids sin BOS/EOS."""
    model.eval()
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    out = [None] * len(srcs)
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]
        src = pad_batch([srcs[i] for i in ids]).to(device)
        mem, mm = model.encode(src)
        ys = torch.full((len(ids), 1), BOS, dtype=torch.long, device=device)
        done = torch.zeros(len(ids), dtype=torch.bool, device=device)
        for _ in range(src.size(1) * 2 + 10):
            nxt = model.decode(ys, mem, mm)[:, -1].argmax(-1).masked_fill(done, PAD)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt.eq(EOS)
            if done.all():
                break
        for k, i in enumerate(ids):
            seq = []
            for t in ys[k, 1:].tolist():
                if t in (EOS, PAD):
                    break
                seq.append(t)
            out[i] = seq
    return out


def traducir_scratch(model, sp, textos_es, device=None, bs=64):
    """Texto -> texto (incluye tokenización y destokenización)."""
    device = device or DEVICE
    ids = [sp.encode(t)[:MAX_LEN - 1] + [EOS] for t in textos_es]
    return [sp.decode(o) for o in translate_scratch(model, ids, device, bs)]


# =============================================================================
# Modelo 2: fine-tuning de NLLB-200 (600M)
# =============================================================================
def _amp():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_BF16)


def make_tok(path=PRETRAINED):
    return AutoTokenizer.from_pretrained(str(path), src_lang=SRC_CODE, tgt_lang=TGT_CODE)


def load_pretrained(dropout=0.1):
    return AutoModelForSeq2SeqLM.from_pretrained(PRETRAINED, dropout=dropout).to(DEVICE)


def seq2seq_loss(model, tok, batch_pairs, smoothing):
    enc = tok([p[0] for p in batch_pairs], text_target=[p[1] for p in batch_pairs],
              max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt")
    labels = enc["labels"].to(DEVICE)
    pad = model.config.pad_token_id
    start = model.config.decoder_start_token_id
    dec_in = torch.cat([torch.full((labels.size(0), 1), start, dtype=labels.dtype, device=DEVICE),
                        labels[:, :-1]], dim=1)
    target = labels.masked_fill(labels == pad, -100)
    with _amp():
        logits = model(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE),
                       decoder_input_ids=dec_in).logits
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), target.reshape(-1),
                           ignore_index=-100, label_smoothing=smoothing), target.ne(-100).sum().item()


@torch.no_grad()
def ft_eval_loss(model, tok, pairs, bs=16):
    model.eval()
    total, ntok = 0.0, 0
    for s in range(0, len(pairs), bs):
        loss, n = seq2seq_loss(model, tok, pairs[s:s + bs], 0.0)
        total += loss.item() * n
        ntok += n
    return total / max(ntok, 1)


def finetune(cfg, train_pairs, val_pairs, tok, epochs, seed, verbose=False):
    """train_pairs / val_pairs: listas de (texto_es, texto_nah)."""
    set_seed(seed)
    model = load_pretrained(cfg["dropout"])
    if cfg["freeze_embeddings"]:
        for p in model.get_input_embeddings().parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = cfg["batch_size"]
    total_steps = math.ceil(len(train_pairs) / bs) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total_steps), total_steps)
    rng = random.Random(seed)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        idx = list(range(len(train_pairs)))
        rng.shuffle(idx)
        run, nb = 0.0, 0
        for s in range(0, len(idx), bs):
            batch = [train_pairs[i] for i in idx[s:s + bs]]
            loss, _ = seq2seq_loss(model, tok, batch, cfg["label_smoothing"])
            if not torch.isfinite(loss):
                return model, float("inf"), hist
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run, nb = run + loss.item(), nb + 1
        vl = ft_eval_loss(model, tok, val_pairs)
        hist.append({"epoch": ep, "train_loss": run / max(nb, 1), "val_loss": vl})
        if verbose:
            print(f"    época {ep:02d}  train {run / max(nb, 1):.3f}  val {vl:.3f}")
    del opt
    return model, hist[-1]["val_loss"], hist


@torch.no_grad()
def traducir_ft(model, tok, textos_es, num_beams=EVAL_BEAMS, bs=16, device=None, max_new_tokens=MAX_LEN + 16):
    device = device or DEVICE
    model.eval()
    order = sorted(range(len(textos_es)), key=lambda i: len(textos_es[i]))
    out = [None] * len(textos_es)
    forced = tok.convert_tokens_to_ids(TGT_CODE)
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]
        enc = tok([textos_es[i] for i in ids], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_LEN).to(device)
        with _amp():
            gen = model.generate(**enc, forced_bos_token_id=forced, num_beams=num_beams,
                                 max_new_tokens=max_new_tokens)
        for i, h in zip(ids, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = h
    return out


# =============================================================================
# Localización y carga de modelos desde sus .zip / carpetas
# =============================================================================
def _buscar_raiz(d: Path):
    """Devuelve (raiz, tipo) si en d (o en sus subcarpetas) hay un modelo guardado."""
    if not d.is_dir():
        return None
    for p in [d] + sorted(q for q in d.rglob("*") if q.is_dir()):
        if (p / "modelo.pt").exists():
            return p, "scratch"
    for p in [d] + sorted(q for q in d.rglob("*") if q.is_dir()):
        if (p / "config.json").exists() and (any(p.glob("*.safetensors")) or (p / "pytorch_model.bin").exists()):
            return p, "ft"
    return None


def localizar_modelo(clave, base_dir, cache_dir=None):
    """
    Busca el modelo `clave` (scratch_base, scratch_bat, ft_base, ft_bat) dentro de base_dir (la carpeta NAH):
    primero como carpeta ya descomprimida y después como .zip, que se extrae en `_modelos_extraidos/`.
    Devuelve (carpeta_raiz, tipo) con tipo 'scratch' o 'ft'.
    """
    base = Path(base_dir)
    cache = Path(cache_dir) if cache_dir else base / "_modelos_extraidos"
    destino = cache / clave
    carpetas = [base / clave, base / "salida" / "exportados" / clave, base / "modelos" / clave, destino]
    for d in carpetas:
        r = _buscar_raiz(d)
        if r:
            return r
    zips = [base / f"{clave}.zip", base / clave / f"{clave}.zip", base / "salida" / "exportados" / f"{clave}.zip"]
    if (base / clave).is_dir():
        zips += sorted((base / clave).rglob("*.zip"))
    zips += sorted(base.glob(f"**/{clave}*.zip"))
    for z in zips:
        if z.is_file():
            if destino.exists():
                shutil.rmtree(destino)
            destino.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(destino)
            r = _buscar_raiz(destino)
            if r:
                return r
    raise FileNotFoundError(
        f"No encontré el modelo '{clave}' en {base}. Busqué carpetas {[str(c) for c in carpetas]} y archivos .zip "
        f"(p. ej. {base / (clave + '.zip')}). Revisa NAH_DIR o la estructura de carpetas.")


def cargar_scratch(raiz, device=None):
    """Devuelve (modelo, sp, cfg) desde la carpeta que contiene modelo.pt y spm.model."""
    device = device or DEVICE
    raiz = Path(raiz)
    sp = spm.SentencePieceProcessor(model_file=str(raiz / "spm.model"))
    ck = torch.load(raiz / "modelo.pt", map_location=device)
    modelo = build_model(ck["cfg"], sp.get_piece_size()).to(device)
    modelo.load_state_dict(ck["state"])
    return modelo.eval(), sp, ck["cfg"]


def cargar_ft(raiz, device=None):
    """Devuelve (modelo, tokenizador) desde una carpeta guardada con save_pretrained."""
    device = device or DEVICE
    modelo = AutoModelForSeq2SeqLM.from_pretrained(str(raiz)).to(device).eval()
    return modelo, make_tok(raiz)


def cargar_modelo(clave, base_dir):
    """Carga cualquiera de los 4 modelos. Devuelve dict con modelo, tipo, cfg, traducir(textos) y metadatos."""
    raiz, tipo = localizar_modelo(clave, base_dir)
    if tipo == "scratch":
        modelo, sp, cfg = cargar_scratch(raiz)
        info = {"clave": clave, "tipo": tipo, "modelo": modelo, "sp": sp, "cfg": cfg, "raiz": str(raiz),
                "decodificacion": {"metodo": "voraz (greedy)", "num_beams": 1, "batch_size": 64}}
        info["traducir"] = lambda tx, bs=64: traducir_scratch(info["modelo"], sp, tx, bs=bs)
    else:
        modelo, tok = cargar_ft(raiz)
        cfg = FT_BASELINE if clave == "ft_base" else FT_BEST_CFG
        info = {"clave": clave, "tipo": tipo, "modelo": modelo, "tok": tok, "cfg": cfg, "raiz": str(raiz),
                "decodificacion": {"metodo": "búsqueda por haz", "num_beams": EVAL_BEAMS, "batch_size": 16,
                                   "max_new_tokens": MAX_LEN + 16}}
        info["traducir"] = lambda tx, bs=16: traducir_ft(info["modelo"], tok, tx, num_beams=EVAL_BEAMS, bs=bs)
    info["parametros"] = int(sum(p.numel() for p in info["modelo"].parameters()))
    return info


# =============================================================================
# Métricas (BLEU y chrF con sacrebleu; P/R/F1 a nivel de token como en el entrenamiento)
# =============================================================================
_TOK = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def toks(s):
    return _TOK.findall(s.lower())


def prf1(hyps, refs):
    tp = hn = rn = 0
    for h, r in zip(hyps, refs):
        ch, cr = Counter(toks(h)), Counter(toks(r))
        tp += sum((ch & cr).values())
        hn += sum(ch.values())
        rn += sum(cr.values())
    p = tp / hn if hn else 0.0
    r = tp / rn if rn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def calcular_metricas(hyps, refs):
    """BLEU y chrF (sacrebleu, configuración por defecto) + precisión, exhaustividad y F1 de tokens."""
    from sacrebleu.metrics import BLEU, CHRF
    assert len(hyps) == len(refs), "hipótesis y referencias deben tener el mismo número de líneas"
    bleu = BLEU().corpus_score(hyps, [refs]).score
    chrf = CHRF().corpus_score(hyps, [refs]).score
    p, r, f = prf1(hyps, refs)
    return {"bleu": bleu, "chrf": chrf, "precision": p, "recall": r, "f1": f, "n": len(hyps)}


def firmas_sacrebleu():
    try:
        from sacrebleu.metrics import BLEU, CHRF
        import sacrebleu
        b, c = BLEU(), CHRF()
        b.corpus_score(["a"], [["a"]])      # la firma necesita conocer el número de referencias
        c.corpus_score(["a"], [["a"]])
        return {"sacrebleu": sacrebleu.__version__, "bleu": str(b.get_signature()), "chrf": str(c.get_signature())}
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}


def chrf_oracion(h, r):
    from sacrebleu.metrics import CHRF
    return CHRF().sentence_score(h, [r]).score


# =============================================================================
# Tiempo, entorno y registro
# =============================================================================
def describir_entorno():
    def _cpu():
        try:
            for l in open("/proc/cpuinfo", encoding="utf-8"):
                if l.lower().startswith("model name"):
                    return l.split(":", 1)[1].strip()
        except OSError:
            pass
        return platform.processor() or "desconocido"

    def _ram():
        try:
            for l in open("/proc/meminfo", encoding="utf-8"):
                if l.startswith("MemTotal"):
                    return round(int(l.split()[1]) / 1024 ** 2, 1)
        except OSError:
            pass
        return None

    info = {"fecha": datetime.now().isoformat(timespec="seconds"), "python": sys.version.split()[0],
            "plataforma": platform.platform(), "cpu": _cpu(), "nucleos_cpu": os.cpu_count(), "ram_gb": _ram(),
            "torch": torch.__version__, "hilos_torch": torch.get_num_threads(),
            "dispositivo": str(DEVICE), "cuda_disponible": torch.cuda.is_available(),
            "bf16_autocast": bool(USE_BF16), "precision_numerica": "fp32 (bf16 solo en fine-tuning si la GPU lo permite)"}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    info.update({k: v for k, v in firmas_sacrebleu().items() if k == "sacrebleu"})
    return info


def medir_inferencia(fn, n_rep=3, calentamiento=None):
    """Ejecuta fn() n_rep veces midiendo el tiempo de pared (con sincronización de GPU). Devuelve (salida, [s])."""
    if calentamiento is not None:
        calentamiento()
    tiempos, salida = [], None
    for _ in range(n_rep):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        salida = fn()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        tiempos.append(time.perf_counter() - t0)
    return salida, tiempos


def resumen_tiempos(tiempos, n_frases):
    t = np.array(tiempos, dtype=float)
    media = float(t.mean())
    return {"repeticiones": len(t), "tiempos_s": [round(x, 3) for x in t.tolist()],
            "media_s": round(media, 3), "desv_s": round(float(t.std(ddof=1)) if len(t) > 1 else 0.0, 3),
            "ms_por_frase": round(1000 * media / n_frases, 2), "frases_por_s": round(n_frases / media, 2)}


def crear_logger(ruta, nombre="exp"):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(nombre)
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(ruta, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(fh)
    lg.addHandler(sh)
    return lg


def guardar_lineas(ruta, lineas):
    """Un texto por línea, en el mismo orden que las referencias."""
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    limpias = [re.sub(r"[\r\n]+", " ", str(l)).strip() for l in lineas]
    Path(ruta).write_text("\n".join(limpias) + "\n", encoding="utf-8")
    return len(limpias)


def leer_lineas(ruta):
    t = Path(ruta).read_text(encoding="utf-8").split("\n")
    if t and t[-1] == "":
        t.pop()
    return t


def guardar_json(ruta, obj):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# =============================================================================
# Algoritmo de Murciélagos (Bat Algorithm, Yang 2010) para hiperparámetros
# =============================================================================
def decode_space(x, space):
    cfg = {}
    for xi, (name, kind, rng) in zip(x, space):
        xi = float(min(max(xi, 0.0), 1.0))
        if kind == "choice":
            cfg[name] = rng[min(int(xi * len(rng)), len(rng) - 1)]
        elif kind == "float":
            cfg[name] = round(rng[0] + xi * (rng[1] - rng[0]), 4)
        else:
            cfg[name] = float(f"{math.exp(math.log(rng[0]) + xi * (math.log(rng[1]) - math.log(rng[0]))):.4g}")
    return cfg


def encode_space(cfg, space):
    v = []
    for name, kind, rng in space:
        if kind == "choice":
            v.append((rng.index(cfg[name]) + 0.5) / len(rng))
        elif kind == "float":
            v.append((cfg[name] - rng[0]) / (rng[1] - rng[0]))
        else:
            v.append((math.log(cfg[name]) - math.log(rng[0])) / (math.log(rng[1]) - math.log(rng[0])))
    return np.array(v)


def bat_generic(fitness, space, n_bats, n_iter, seed, init_vectors=(), fmin=0.0, fmax=2.0,
                alpha=0.9, gamma=0.9, local_scale=0.1, estado=None, log=print):
    """
    Maximiza fitness(cfg). `estado` (dict) se actualiza con {"iter": t, "bat": i} antes de cada evaluación
    para que quien registra los resultados sepa a qué iteración y murciélago corresponde.
      f_i  = fmin + (fmax - fmin) * beta                       (frecuencia)
      v_i += (x* - x_i) * f_i ;  x_i += v_i                    (movimiento hacia el mejor)
      si rand > r_i:  x = x* + local_scale * eps * media(A)     (caminata local)
      si rand < A_i y mejora:  x_i = x ; A_i *= alpha ; r_i = r_i0 * (1 - exp(-gamma t))
    """
    estado = estado if estado is not None else {}
    rng = np.random.default_rng(seed)
    D = len(space)
    X = rng.random((n_bats, D))
    for i, v in enumerate(init_vectors):
        X[i] = v
    Vel = np.zeros_like(X)
    A = rng.uniform(1.0, 2.0, n_bats)
    r0 = rng.uniform(0.0, 1.0, n_bats)
    r = r0.copy()

    fit = np.zeros(n_bats)
    for i in range(n_bats):
        estado.update(iter=0, bat=i)
        fit[i] = fitness(decode_space(X[i], space))
    b = int(np.argmax(fit))
    xbest, fbest = X[b].copy(), float(fit[b])
    history = [{"iter": 0, "best": fbest, "best_cfg": decode_space(xbest, space)}]
    log(f"  [BAT] iter 0  mejor={fbest:.4f}")
    for t in range(1, n_iter + 1):
        for i in range(n_bats):
            f = fmin + (fmax - fmin) * rng.random()
            Vel[i] += (xbest - X[i]) * f
            xn = np.clip(X[i] + Vel[i], 0.0, 1.0)
            if rng.random() > r[i]:
                xn = np.clip(xbest + local_scale * rng.uniform(-1, 1, D) * A.mean(), 0.0, 1.0)
            estado.update(iter=t, bat=i)
            fn = fitness(decode_space(xn, space))
            if fn > fit[i] and rng.random() < A[i]:
                X[i], fit[i] = xn, fn
                A[i] *= alpha
                r[i] = r0[i] * (1 - math.exp(-gamma * t))
            if fn > fbest:
                xbest, fbest = xn.copy(), float(fn)
        history.append({"iter": t, "best": fbest, "best_cfg": decode_space(xbest, space)})
        log(f"  [BAT] iter {t}  mejor={fbest:.4f}")
    return decode_space(xbest, space), fbest, history


# =============================================================================
# Registro de las búsquedas (Experimento 2)
# =============================================================================
def _columnas_registro(familia):
    params = [n for n, _, _ in SPACES[familia]]
    return (["familia", "ejecucion", "semilla", "iteracion", "id_solucion"] + params +
            ["params_json", "f1_val", "chrf_val", "f_objetivo", "mejor_acumulado_f1", "mejor_acumulado_f",
             "tiempo_s", "cache_hit", "iteracion_incompleta", "origen"])


def _completar_registro(rows, familia):
    """Añade f_objetivo = 100 - 100*F1 y el mejor acumulado (en orden de evaluación)."""
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=_columnas_registro(familia))
    df["f_objetivo"] = 100.0 - 100.0 * df["f1_val"]
    df["mejor_acumulado_f1"] = df["f1_val"].cummax()
    df["mejor_acumulado_f"] = 100.0 - 100.0 * df["mejor_acumulado_f1"]
    return df[_columnas_registro(familia)]


_RE_PRUEBA = re.compile(r"^\s*prueba #(\d+) F1\(val\)=([0-9.]+)\s+(\{.*\})\s+\((\d+)s\)\s*$")
_RE_MARCA = re.compile(r"^\s*\[BAT\] iter (\d+)\s+mejor F1\(val\)=([0-9.]+)")


def parsear_log_bat(ruta, familia, ejecucion=1, semilla=42):
    """
    Reconstruye el registro de una búsqueda (ejecución 1, semilla 42) a partir del log original impreso por el
    pipeline. Las pruebas que aparecen antes de la línea '[BAT] iter k' pertenecen a la iteración k; las que
    quedan después de la última marca (ejecución interrumpida) se asignan a la iteración siguiente.
    El log solo imprime las evaluaciones únicas (las repetidas se resolvieron con la caché y no se imprimieron).
    """
    pendientes, rows, ultima_marca = [], [], -1
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        m = _RE_PRUEBA.match(linea)
        if m:
            pendientes.append((int(m.group(1)), float(m.group(2)), ast.literal_eval(m.group(3)), float(m.group(4))))
            continue
        k = _RE_MARCA.match(linea)
        if k:
            it, mejor = int(k.group(1)), float(k.group(2))
            for (pid, f1, cfg, t) in pendientes:
                rows.append((pid, it, f1, cfg, t, False))
            pendientes = []
            ultima_marca = it
            acumulado = max(r[2] for r in rows)
            assert abs(acumulado - mejor) < 1e-4, f"El mejor acumulado ({acumulado}) no coincide con la marca ({mejor})"
    for (pid, f1, cfg, t) in pendientes:                       # ejecución interrumpida
        rows.append((pid, ultima_marca + 1, f1, cfg, t, True))
    registros = []
    for pid, it, f1, cfg, t, incompleta in rows:
        reg = {"familia": familia, "ejecucion": ejecucion, "semilla": semilla, "iteracion": it,
               "id_solucion": f"e{ejecucion}-s{pid:02d}"}
        reg.update(cfg)
        reg.update({"params_json": json.dumps(cfg, sort_keys=True), "f1_val": f1, "chrf_val": np.nan,
                    "tiempo_s": t, "cache_hit": False, "iteracion_incompleta": incompleta,
                    "origen": "log_original"})
        registros.append(reg)
    return _completar_registro(registros, familia)


def cargar_registros(familia, carpeta):
    archivos = sorted(Path(carpeta).glob(f"exp2_{familia}_seed*.csv"))
    if not archivos:
        return pd.DataFrame(columns=_columnas_registro(familia))
    df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
    return df.sort_values(["ejecucion", "iteracion", "id_solucion"]).reset_index(drop=True)


def curva_mejor_acumulado(df):
    """Mejor F1 acumulado al final de cada iteración, por ejecución."""
    por_it = df.groupby(["ejecucion", "iteracion"])["f1_val"].max().reset_index()
    por_it["mejor_acumulado_f1"] = por_it.groupby("ejecucion")["f1_val"].cummax()
    return por_it


def resumen_mejores(df):
    """Mejor valor de validación por ejecución y su media / desviación estándar (ddof=1 si hay >1 ejecución)."""
    mejores = df.groupby(["ejecucion", "semilla"])["f1_val"].max().reset_index(name="mejor_f1_val")
    n = len(mejores)
    media = float(mejores["mejor_f1_val"].mean()) if n else float("nan")
    desv = float(mejores["mejor_f1_val"].std(ddof=1)) if n > 1 else float("nan")
    return mejores, {"n_ejecuciones": n, "media": media, "desviacion_estandar": desv}


def graficar_curvas(df, familia, carpeta, titulo_objetivo="F1 de tokens en validación"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    curva = curva_mejor_acumulado(df)
    ejec = sorted(curva["ejecucion"].unique())
    semillas = df.groupby("ejecucion")["semilla"].first().to_dict()
    rutas = []
    fig, axes = plt.subplots(1, len(ejec), figsize=(4.6 * len(ejec), 3.6), squeeze=False, sharey=True)
    for ax, e in zip(axes[0], ejec):
        c = curva[curva["ejecucion"] == e]
        ax.plot(c["iteracion"], c["mejor_acumulado_f1"], marker="o")
        ax.set_title(f"Ejecución {e} (semilla {semillas[e]})")
        ax.set_xlabel("Iteración")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(f"Mejor acumulado\n({titulo_objetivo})")
    fig.suptitle(f"Convergencia del Algoritmo de Murciélagos: {familia}")
    fig.tight_layout()
    p1 = carpeta / f"exp2_{familia}_curvas_individuales.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    rutas.append(p1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for e in ejec:
        c = curva[curva["ejecucion"] == e]
        ax.plot(c["iteracion"], c["mejor_acumulado_f1"], marker="o", label=f"Ejecución {e} (semilla {semillas[e]})")
    ax.set_xlabel("Iteración")
    ax.set_ylabel(f"Mejor acumulado ({titulo_objetivo})")
    ax.set_title(f"Comparación de ejecuciones: {familia}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p2 = carpeta / f"exp2_{familia}_curvas_comparacion.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    rutas.append(p2)
    return rutas


# =============================================================================
# Ejecución real de nuevas búsquedas (ejecuciones 2 y 3): mismo procedimiento que la ejecución 1
# =============================================================================
PRESUPUESTO = {
    "scratch": dict(n_bats=6, n_iter=5, epochs_search=4, search_train=8000, search_val=400),
    "ft":      dict(n_bats=5, n_iter=3, epochs_search=1, search_train=1500, search_val=200),
}


def ejecutar_busqueda(familia, semilla, ejecucion, datos, out_dir, sp=None, tok=None, presupuesto=None, log=print):
    """
    Ejecuta una búsqueda completa con el Algoritmo de Murciélagos y escribe, tras CADA evaluación, el CSV
    exp2_<familia>_seed<semilla>.csv. Si se interrumpe, vuelve a llamar a la función con los mismos argumentos:
    reutiliza las evaluaciones guardadas en cache_<familia>_seed<semilla>.json y reproduce la misma trayectoria.
    La función objetivo es la misma de la ejecución 1: F1 de tokens en un subconjunto de validación (decodificación
    voraz); además se registra chrF sobre las mismas traducciones. Nunca se usa el conjunto de prueba.
    """
    pres = dict(PRESUPUESTO[familia])
    pres.update(presupuesto or {})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"cache_{familia}_seed{semilla}.json"
    csv_path = out_dir / f"exp2_{familia}_seed{semilla}.csv"
    disco = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    vistos, rows, estado = set(), [], {"iter": 0, "bat": 0}
    space = SPACES[familia]

    rs = random.Random(semilla)                  # mismo esquema de muestreo que la ejecución 1
    if familia == "scratch":
        V = sp.get_piece_size()
        s_tr = rs.sample(datos["train"], min(pres["search_train"], len(datos["train"])))
        s_va = rs.sample(datos["val"], min(pres["search_val"], len(datos["val"])))
        refs = [p[3] for p in s_va]
        srcs_ids = [p[0] for p in s_va]
    else:
        tr = [(p[2], p[3]) for p in datos["train"]]
        va = [(p[2], p[3]) for p in datos["val"]]
        s_tr = rs.sample(tr, min(pres["search_train"], len(tr)))
        s_va = rs.sample(va, min(pres["search_val"], len(va)))
        refs = [p[1] for p in s_va]

    def evaluar_nuevo(cfg):
        t0 = time.time()
        modelo, f1, chrf = None, 0.0, 0.0
        try:
            if familia == "scratch":
                modelo, vl, _ = train_model(cfg, s_tr, s_va, V, pres["epochs_search"], DEVICE, semilla, patience=2)
                if math.isfinite(vl):
                    hyps = [sp.decode(h) for h in translate_scratch(modelo, srcs_ids, DEVICE)]
            else:
                modelo, vl, _ = finetune(cfg, s_tr, s_va, tok, pres["epochs_search"], semilla)
                if math.isfinite(vl):
                    hyps = traducir_ft(modelo, tok, [p[0] for p in s_va], num_beams=1)
            if math.isfinite(vl):
                m = calcular_metricas(hyps, refs)
                f1, chrf = m["f1"], m["chrf"]
        except RuntimeError as e:     # p. ej. falta de memoria en la GPU
            log(f"    (configuración descartada: {str(e)[:70]})")
        finally:
            del modelo
            free_gpu()
        return {"f1": f1, "chrf": chrf, "t": time.time() - t0}

    def fitness(cfg):
        key = json.dumps(cfg, sort_keys=True)
        if key in vistos:
            rec, hit, t = disco[key], True, 0.0
        else:
            if key not in disco:
                disco[key] = evaluar_nuevo(cfg)
                cache_path.write_text(json.dumps(disco), encoding="utf-8")
            rec, hit, t = disco[key], False, disco[key]["t"]
            vistos.add(key)
        rows.append({"familia": familia, "ejecucion": ejecucion, "semilla": semilla, "iteracion": estado["iter"],
                     "id_solucion": f"e{ejecucion}-i{estado['iter']:02d}-b{estado['bat']}", **cfg,
                     "params_json": key, "f1_val": rec["f1"], "chrf_val": rec["chrf"], "tiempo_s": round(t, 1),
                     "cache_hit": hit, "iteracion_incompleta": False, "origen": "ejecucion_nueva"})
        _completar_registro(rows, familia).to_csv(csv_path, index=False)
        log(f"    it {estado['iter']} bat {estado['bat']}  F1(val)={rec['f1']:.4f}  chrF(val)={rec['chrf']:.2f}"
            f"  {'(caché)' if hit else f'({t:.0f}s)'}  {cfg}")
        return rec["f1"]

    set_seed(semilla)
    best_cfg, best_f, hist = bat_generic(fitness, space, pres["n_bats"], pres["n_iter"], semilla,
                                         init_vectors=[encode_space(BASELINES[familia], space)], estado=estado,
                                         log=log)
    guardar_json(out_dir / f"mejor_config_{familia}_seed{semilla}.json",
                 {"familia": familia, "semilla": semilla, "mejor_f1_val": best_f, "mejor_config": best_cfg,
                  "presupuesto": pres})
    return _completar_registro(rows, familia), best_cfg, best_f
