"""Orchestrator.   python -m mlfrag.run --preset course --out runs/course  [--overrides '{"n_per_pair": 30}']

Stages (each resumable; finished outputs are skipped on re-run):
  1. items      build + tokenize prompts                         -> items.jsonl
  2. behavior   one lens pass per variant                        -> behavior/<variant>.npz
  3. patching   reference->quantized activation patching          -> patching/<variant>.npz (+ ids)
  4. analysis   tables, statistics, figures, report.md           -> results/
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback

import numpy as np


def log_to(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "a", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        stamp = time.strftime("%H:%M:%S")
        print(f"[{stamp}] {msg}", flush=True)
        f.write(f"[{stamp}] {msg}\n")
        f.flush()
    return log


def select_patch_items(items, base, cfg):
    """Items the reference answers correctly, balanced per (task, tgt) cell, template 0, no English overlap."""
    rng = random.Random(cfg["seed"] + 7)
    cells = {}
    for i, it in enumerate(items):
        ok = base["top_tgt"][i, -1] or not cfg.get("patch_require_correct", True)
        if (it["task"] in cfg["patch_tasks"] and it["template"] == 0 and ok
                and not it["en_overlap"] and not it["copy_overlap"] and not it.get("partial_first")):
            cells.setdefault((it["task"], it["tgt"]), []).append(i)
    out = []
    for key in sorted(cells):
        idx = cells[key]
        rng.shuffle(idx)
        out += idx[: cfg["patch_n_per_cell"]]
    return sorted(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="course")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overrides", default="{}")
    ap.add_argument("--stages", default="items,behavior,patching,analysis")
    ap.add_argument("--hours", type=float, default=1e9, help="stop starting new variants after this budget")
    args = ap.parse_args(argv)

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mlfrag import config as C, data as D, evaluate as E, modeling as Mo, patching as P, quant as Q

    out = args.out
    os.makedirs(out, exist_ok=True)
    log = log_to(os.path.join(out, "logs", "run.log"))
    cfg_path = os.path.join(out, "config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        cfg.update(json.loads(args.overrides))
        log("resuming with existing config", cfg_path)
    else:
        cfg = C.make_config(args.preset, json.loads(args.overrides))
    stages = args.stages.split(",")
    t_start = time.time()

    model = tok = bank = None
    if any(s in stages for s in ("items", "behavior", "patching")):
        import torch
        torch.manual_seed(cfg["seed"])
        model, tok, device, dtype = Mo.load(cfg)
        L = Mo.n_layers(model)
        cfg.update(n_layers=L, compute_dtype=str(dtype), device_used=device,
                   gpu=(torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"))
        C.save_config(cfg, cfg_path)
        log(f"model {cfg['model']}  layers={L}  dtype={dtype}  device={device}")

    # ---------------------------------------------------------------- 1. items
    items_path = os.path.join(out, "items.jsonl")
    if "items" in stages and not os.path.exists(items_path):
        items = D.build_prompts(cfg["langs"], cfg["tasks"], cfg["n_per_pair"], cfg["n_shots"], cfg["seed"],
                                cfg["drop_flagged"], tuple(cfg["templates"]))
        items = [Mo.encode_item(tok, it) for it in items]
        bad = [it for it in items if not it["tgt_ids"]]
        items = [it for it in items if it["tgt_ids"]]
        with open(items_path + ".tmp", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        os.replace(items_path + ".tmp", items_path)
        log(f"items: {len(items)} (dropped {len(bad)} with no answer token)")
    items = [json.loads(line) for line in open(items_path, encoding="utf-8")]

    # ---------------------------------------------------------------- 2. behaviour + lens
    if "behavior" in stages:
        reg = C.variant_registry(cfg["n_layers"])
        names = C.expand_variants(cfg["variants"], cfg["n_layers"])
        names = ["base"] + [n for n in names if n != "base"]
        bank = bank or Q.WeightBank(model)   # one CPU copy of the reference weights (~8 GB for Gemma-2-2B fp32)
        calib = Mo.make_calib_fn(tok, cfg, cfg["langs"])
        ref_topk = None
        timing = {}
        for name in names:
            path = os.path.join(out, "behavior", f"{name}.npz")
            if os.path.exists(path):
                if name == "base":
                    b = E.load(path)
                    ref_topk = (b["ref_topk_ids"], b["ref_topk_lp"])
                continue
            if (time.time() - t_start) / 3600 > args.hours:
                log(f"time budget reached; skipping {name} (resume later)")
                continue
            spec = dict(reg[name], damp=cfg["gptq_damp"])
            try:
                t0 = time.time()
                bank.apply(spec, calib_fn=calib, log=log)
                t1 = time.time()
                log(f"variant {name} ({spec['label']}) applied in {t1 - t0:.0f}s")
                R = E.run_variant(model, tok, items, cfg["device_used"], cfg["batch_size"], ref_topk=ref_topk,
                                  kl_topk=cfg["kl_topk"], log=log)
                E.save(R, path)
                if name == "base":
                    ref_topk = (R["ref_topk_ids"], R["ref_topk_lp"])
                acc = R["top_tgt"][:, -1].mean()
                timing[name] = dict(apply_s=t1 - t0, eval_s=time.time() - t1)
                log(f"variant {name}: final top-1 acc {acc:.3f}, mean KL {np.nanmean(R['kl']):.4f}, "
                    f"{time.time() - t1:.0f}s")
            except Exception:
                log(f"FAILED variant {name}:\n{traceback.format_exc()}")
        bank.restore()
        os.makedirs(os.path.join(out, "timing"), exist_ok=True)
        with open(os.path.join(out, "timing", f"behavior_{int(time.time())}.json"), "w") as f:
            json.dump(timing, f, indent=1)

    # ---------------------------------------------------------------- 3. patching
    if "patching" in stages and os.path.exists(os.path.join(out, "behavior", "base.npz")):
        reg = C.variant_registry(cfg["n_layers"])
        base = E.load(os.path.join(out, "behavior", "base.npz"))
        sel = select_patch_items(items, base, cfg)
        bank = bank or Q.WeightBank(model)
        log(f"patching: {len(sel)} items")
        for name in cfg["patch_variants"]:
            path = os.path.join(out, "patching", f"{name}.npz")
            if os.path.exists(path):
                continue
            if (time.time() - t_start) / 3600 > args.hours:
                log(f"time budget reached; skipping patching {name}")
                continue
            try:
                res = P.run(model, tok, bank, reg[name], [items[i] for i in sel], cfg["device_used"],
                            cfg["batch_size"], kinds=tuple(cfg["patch_kinds"]), log=log)
                res["item_idx"] = np.array(sel, dtype=np.int64)
                E.save(res, path)
            except Exception:
                log(f"FAILED patching {name}:\n{traceback.format_exc()}")

    # ---------------------------------------------------------------- 4. analysis
    if "analysis" in stages:
        del model, bank
        from mlfrag import analysis as A
        try:
            A.run(out, log=log)
        except Exception:
            log(f"FAILED analysis:\n{traceback.format_exc()}")
    log(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
