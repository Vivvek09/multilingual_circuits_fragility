"""Behaviour + logit-lens pass: one forward per item per variant, every layer read out at the last position.

Per item and layer l we store
    lp_tgt[l]  log p_l(target)       (log-sum over the accepted first tokens of all spellings)
    lp_en[l]   log p_l(English word) (first tokens of the English word for the same concept)
    maxlp[l]   log max_v p_l(v)      (confidence; used by the early-exit analysis)
    top_tgt[l] argmax_l is an accepted target token
    top_en[l]  argmax_l is an English-word token
    rank[l]    rank of the best target token (0 = top-1)
    argmax[l]  lens top-1 token id (early-exit fidelity = agreement with the final layer)
plus the final-layer KL(reference || variant) on the reference's top-k tokens + one tail bucket.
The last lens layer equals the model's own output distribution (checked in the unit tests).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from . import modeling as Mo


def _logsumexp_sets(lp, sets):
    out = torch.empty(lp.shape[0], device=lp.device)
    for j, s in enumerate(sets):
        out[j] = torch.logsumexp(lp[j, s], 0) if len(s) else float("-inf")
    return out


@torch.no_grad()
def run_variant(model, tok, items, device, batch_size, ref_topk=None, kl_topk=512, log=print):
    L = Mo.n_layers(model)
    N = len(items)
    R = {k: np.zeros((N, L), np.float32) for k in ("lp_tgt", "lp_en", "maxlp")}
    R.update({k: np.zeros((N, L), bool) for k in ("top_tgt", "top_en")})
    R["rank"] = np.zeros((N, L), np.int32)
    R["argmax"] = np.zeros((N, L), np.int64)
    R["final_top1"] = np.zeros(N, np.int64)
    R["kl"] = np.full(N, np.nan, np.float32)
    keep_ids = np.zeros((N, kl_topk), np.int64)
    keep_lp = np.zeros((N, kl_topk), np.float32)
    t0 = time.time()
    for i0, chunk, enc in Mo.batches(items, batch_size, tok.pad_token_id, device):
        tgt_sets = [torch.tensor(it["tgt_ids"], device=device) for it in chunk]
        en_sets = [torch.tensor(it["en_ids"], device=device) for it in chunk]
        with Mo.Capture(model, ("resid",), last_only=True) as cap:
            model(**enc)
        sl = slice(i0, i0 + len(chunk))
        for li in range(L):
            lp = Mo.lens_logprobs(model, cap.store[("resid", li)])
            a = _logsumexp_sets(lp, tgt_sets)
            R["lp_tgt"][sl, li] = a.cpu().numpy()
            R["lp_en"][sl, li] = _logsumexp_sets(lp, en_sets).cpu().numpy()
            mx, am = lp.max(-1)
            R["maxlp"][sl, li] = mx.cpu().numpy()
            am = am.cpu().numpy()
            R["argmax"][sl, li] = am
            R["top_tgt"][sl, li] = [int(x) in it["tgt_ids"] for x, it in zip(am, chunk)]
            R["top_en"][sl, li] = [int(x) in it["en_ids"] for x, it in zip(am, chunk)]
            best = torch.stack([lp[j, s].max() if len(s) else lp.new_tensor(float("-inf"))
                                for j, s in enumerate(tgt_sets)])
            R["rank"][sl, li] = (lp > best[:, None]).sum(-1).cpu().numpy()
            if li == L - 1:
                R["final_top1"][sl] = am
                if ref_topk is None:
                    v, ix = lp.topk(kl_topk, dim=-1)
                    keep_ids[sl], keep_lp[sl] = ix.cpu().numpy(), v.cpu().numpy()
                    R["kl"][sl] = 0.0
                else:
                    ids = torch.as_tensor(ref_topk[0][sl], device=device)
                    p_lp = torch.as_tensor(ref_topk[1][sl], device=device)
                    q_lp = lp.gather(1, ids)
                    p = p_lp.exp()
                    p_tail = (1 - p.sum(-1)).clamp(min=1e-12)
                    q_tail = (1 - q_lp.exp().sum(-1)).clamp(min=1e-12)
                    kl = (p * (p_lp - q_lp)).sum(-1) + p_tail * (p_tail.log() - q_tail.log())
                    R["kl"][sl] = kl.clamp(min=0).cpu().numpy()
        if (i0 // batch_size) % 50 == 0:
            log(f"  {i0 + len(chunk)}/{N} items  {time.time() - t0:.0f}s")
    if ref_topk is None:
        R["ref_topk_ids"], R["ref_topk_lp"] = keep_ids, keep_lp
    return R


def save(R, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path + ".tmp.npz", **R)
    os.replace(path + ".tmp.npz", path)


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
