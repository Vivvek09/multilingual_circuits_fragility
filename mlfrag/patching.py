"""Activation patching: reference (full-precision) activations -> quantized run, one module at a time.

For an item x, variant q and module (kind, layer l):
    m_ref   = log p_ref(target | x)          (reference model)
    m_q     = log p_q(target | x)            (quantized model)
    m_patch = log p_q(target | x, output of (kind, l) replaced by the reference's output at every position)
    recovery R = (m_patch - m_q) / (m_ref - m_q)
kind = resid : the residual stream after layer l (restores everything computed up to l -> cumulative curve)
kind = attn  : only layer l's attention output (local contribution of that sub-module's quantization damage)
kind = mlp   : only layer l's MLP output
Both runs see identical token ids and padding, so positions align exactly. Patching shows WHERE the damage is
carried, not WHY it arises; the write-up must keep that distinction.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import modeling as Mo


def _lp_sets(logits, sets):
    lp = torch.log_softmax(logits.float(), -1)
    return torch.stack([torch.logsumexp(lp[j, s], 0) for j, s in enumerate(sets)]), lp.argmax(-1)


def _final_logits(model, enc):
    out = model(**enc).logits[:, -1, :]
    return out


@torch.no_grad()
def run(model, tok, bank, spec, items, device, batch_size, kinds=("resid", "attn", "mlp"), log=print):
    L = Mo.n_layers(model)
    N = len(items)
    res = dict(m_ref=np.zeros(N, np.float32), m_q=np.zeros(N, np.float32),
               en_ref=np.zeros(N, np.float32), en_q=np.zeros(N, np.float32))
    for k in kinds:
        res[f"m_{k}"] = np.zeros((N, L), np.float32)
        res[f"en_{k}"] = np.zeros((N, L), np.float32)
        res[f"top_{k}"] = np.zeros((N, L), bool)
    t0 = time.time()
    # chunks: one reference pass (cache on CPU) then one weight swap for all patched passes of that chunk
    chunk_size = batch_size * 4
    for c0 in range(0, N, chunk_size):
        chunk_items = items[c0:c0 + chunk_size]
        bank.restore()
        cache = []
        for i0, chunk, enc in Mo.batches(chunk_items, batch_size, tok.pad_token_id, device):
            tgt = [torch.tensor(it["tgt_ids"], device=device) for it in chunk]
            en = [torch.tensor(it["en_ids"] or [0], device=device) for it in chunk]
            with Mo.Capture(model, kinds, last_only=False, to_cpu=True) as cap:
                logits = _final_logits(model, enc)
            m, _ = _lp_sets(logits, tgt)
            e, _ = _lp_sets(logits, en)
            sl = slice(c0 + i0, c0 + i0 + len(chunk))
            res["m_ref"][sl], res["en_ref"][sl] = m.cpu().numpy(), e.cpu().numpy()
            cache.append((i0, chunk, enc, tgt, en, dict(cap.store)))
        bank.apply(spec)
        for i0, chunk, enc, tgt, en, store in cache:
            sl = slice(c0 + i0, c0 + i0 + len(chunk))
            logits = _final_logits(model, enc)
            m, _ = _lp_sets(logits, tgt)
            e, _ = _lp_sets(logits, en)
            res["m_q"][sl], res["en_q"][sl] = m.cpu().numpy(), e.cpu().numpy()
            for k in kinds:
                for li in range(L):
                    with Mo.Patch(model, k, li, store[(k, li)]):
                        logits = _final_logits(model, enc)
                    m, top = _lp_sets(logits, tgt)
                    e, _ = _lp_sets(logits, en)
                    res[f"m_{k}"][sl, li] = m.cpu().numpy()
                    res[f"en_{k}"][sl, li] = e.cpu().numpy()
                    res[f"top_{k}"][sl, li] = [int(x) in it["tgt_ids"] for x, it in zip(top.cpu().numpy(), chunk)]
        log(f"  patch[{spec['name']}] {min(N, c0 + chunk_size)}/{N} items  {time.time() - t0:.0f}s")
    bank.restore()
    return res
