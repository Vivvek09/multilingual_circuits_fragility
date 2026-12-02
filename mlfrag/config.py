"""Presets and the quantization-variant registry. A run is fully described by one JSON dict (``cfg``)."""
from __future__ import annotations

import copy
import json


def V(name, kind, label, bits=16, group=128, scope="all", keep_layers=None, seed=0, role="main", calib="en"):
    """kind: base | rtn | nf4 | gauss | gptq.
    keep_layers=[a, b] keeps layers a..b in full precision (weight-space localisation / mixed-precision pilot).
    scope: all | attn | mlp (which sub-module is quantized)."""
    return dict(name=name, kind=kind, label=label, bits=bits, group=group, scope=scope, keep_layers=keep_layers,
                seed=seed, role=role, calib=calib)


def variant_registry(n_layers: int) -> dict:
    q = max(1, n_layers // 4)
    bands = [(0, q - 1), (q, 2 * q - 1), (2 * q, 3 * q - 1), (3 * q, n_layers - 1)]
    vs = [
        V("base", "base", "BF16 (reference)", role="reference"),
        V("int8", "rtn", "INT8-RTN per-channel", bits=8, group=-1),
        V("int6", "rtn", "INT6-RTN g128", bits=6, group=128),
        V("int4", "rtn", "INT4-RTN g128", bits=4, group=128),
        V("int4_pc", "rtn", "INT4-RTN per-channel", bits=4, group=-1),
        V("int3", "rtn", "INT3-RTN g128", bits=3, group=128),
        V("nf4", "nf4", "NF4 b64 (simulated)", bits=4, group=64),
        V("gptq4_en", "gptq", "GPTQ-4 g128, English calib.", bits=4, group=128, calib="en"),
        V("gptq4_ml", "gptq", "GPTQ-4 g128, multilingual calib.", bits=4, group=128, calib="ml"),
        # H4 control: same per-matrix error norm as INT4-RTN g128 but unstructured (Gaussian), 3 seeds
        V("gauss4_s0", "gauss", "Gauss, INT4 norm, s0", bits=4, seed=0, role="control"),
        V("gauss4_s1", "gauss", "Gauss, INT4 norm, s1", bits=4, seed=1, role="control"),
        V("gauss4_s2", "gauss", "Gauss, INT4 norm, s2", bits=4, seed=2, role="control"),
        V("int4_attn", "rtn", "INT4 attention only", bits=4, scope="attn", role="ablation"),
        V("int4_mlp", "rtn", "INT4 MLP only", bits=4, scope="mlp", role="ablation"),
    ]
    for a, b in bands:
        vs.append(V(f"int4_keep{a}-{b}", "rtn", f"INT4, layers {a}-{b} kept BF16", bits=4, keep_layers=[a, b],
                    role="ablation"))
    return {v["name"]: v for v in vs}


BASE = dict(
    model="google/gemma-2-2b",
    dtype="auto",                 # auto: bf16 if the GPU supports it, else fp32 (T4/P100: fp32; fp16 overflows Gemma-2)
    device="auto",
    langs=["en", "fr", "hi", "zh"],
    tasks=["translate", "antonym", "repeat"],
    templates=[0, 1],             # prompt-format variants (robustness to wording)
    n_per_pair=None,              # concepts per (src, tgt) pair for translate/repeat; None = all
    n_shots=4,
    drop_flagged=False,
    seed=0,
    batch_size=16,
    variants=["base", "int8", "int6", "int4", "int4_pc", "int3", "nf4", "gauss4_s0", "gauss4_s1", "gauss4_s2",
              "int4_attn", "int4_mlp", "int4_keep*", "gptq4_en", "gptq4_ml"],
    kl_topk=512,                  # KL(base||q) approximated on the reference's top-k tokens (+ tail bucket)
    # patching
    patch_variants=["int4"],
    patch_tasks=["translate", "antonym"],
    patch_n_per_cell=40,          # items per (task, tgt) cell, drawn from items the reference answers correctly
    patch_kinds=["resid", "attn", "mlp"],
    patch_require_correct=True,   # only patch items the reference answers correctly (False only for smoke tests)
    # GPTQ
    gptq_nsamples=64,
    gptq_seqlen=256,
    gptq_damp=0.01,
)

PRESETS = {
    # CPU unit/smoke: tiny random model, no download
    "cpu_smoke": dict(model="__tiny_gemma2__", dtype="float32", device="cpu", langs=["en", "fr", "zh"],
                      tasks=["translate", "antonym", "repeat"], templates=[0], n_per_pair=4, batch_size=4,
                      variants=["base", "int8", "int4", "gauss4_s0", "int4_keep*", "gptq4_en"], kl_topk=32,
                      patch_n_per_cell=2, gptq_nsamples=4, gptq_seqlen=32,
                      patch_require_correct=False),
    # local CPU pilot on a real small multilingual model (Qwen2.5-0.5B, ~2 GB RAM in fp32)
    "cpu_pilot": dict(model="Qwen/Qwen2.5-0.5B", dtype="float32", device="cpu", langs=["en", "fr", "zh", "ru"],
                      templates=[0], n_per_pair=25, batch_size=8,
                      variants=["base", "int8", "int4", "int3", "gauss4_s0", "int4_keep*"], patch_n_per_cell=8),
    # Kaggle quick end-to-end check on real Gemma (~20 min on a T4)
    "kaggle_smoke": dict(langs=["en", "fr", "hi", "zh"], templates=[0], n_per_pair=8,
                         variants=["base", "int8", "int4", "gauss4_s0", "int4_keep*", "gptq4_en"],
                         patch_n_per_cell=4, gptq_nsamples=16),
    # the Dec-12 course run (council scope + cheap extensions), one Kaggle T4 session
    "course": dict(),
    # all 8 languages (stretch / SRW)
    "full": dict(langs=["en", "fr", "de", "es", "ru", "hi", "zh", "ja"], n_per_pair=60, patch_n_per_cell=30),
    # generalisation models (SRW)
    "qwen3": dict(model="Qwen/Qwen3-1.7B"),
    "llama": dict(model="meta-llama/Llama-3.2-1B"),
}


def make_config(preset: str, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(BASE)
    cfg.update(copy.deepcopy(PRESETS[preset]))
    cfg.update(overrides or {})
    cfg["preset"] = preset
    return cfg


def expand_variants(names: list[str], n_layers: int) -> list[str]:
    reg = variant_registry(n_layers)
    out = []
    for n in names:
        if n.endswith("*"):
            out += [k for k in reg if k.startswith(n[:-1])]
        elif n in reg:
            out.append(n)
        else:
            raise KeyError(f"unknown variant {n}")
    return list(dict.fromkeys(out))


def save_config(cfg: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
