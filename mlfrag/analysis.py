"""Analysis of a run directory -> results/{report.md, summary.json, tables/*.csv, figs/*.png}.

Pre-registered hypotheses (fixed before any Gemma result; see README):
  H1  Language-specific fragility. On items the reference answers correctly, INT4 lowers log p(answer) more
      when the OUTPUT language is not English (paired by concept; Holm over languages). Null: no difference.
  H2  Not just tokenization / generic noise. The output-language effect (a) survives tokenization covariates
      in a concept-clustered regression, (b) exceeds the same gap on the copy task ("repeat"), and (c) exceeds
      the gap produced by unstructured Gaussian noise of the same per-matrix norm.
  Localization (descriptive, with CIs): where the damage is carried (patching), whether quantization moves the
  English-pivot readout B_l, and which layer band's precision matters most (keep-band variants).
  Bridge to early exit: English-calibrated confidence exit, per-language tax, before vs after INT4.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import stats as S

MAIN = ["int8", "int6", "int4", "int4_pc", "nf4", "gptq4_en", "gptq4_ml", "int3"]
DELTA_MIN = 0.1   # nats: patching recovery is only normalised on items the quantization actually hurt


# ------------------------------------------------------------------ loading
def load_run(out):
    cfg = json.load(open(os.path.join(out, "config.json"), encoding="utf-8"))
    items = [json.loads(line) for line in open(os.path.join(out, "items.jsonl"), encoding="utf-8")]
    beh = {}
    bdir = os.path.join(out, "behavior")
    for f in sorted(os.listdir(bdir)) if os.path.isdir(bdir) else []:
        if f.endswith(".npz") and ".tmp" not in f:
            with np.load(os.path.join(bdir, f)) as z:
                beh[f[:-4]] = {k: z[k] for k in z.files}
    pat = {}
    pdir = os.path.join(out, "patching")
    for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if f.endswith(".npz") and ".tmp" not in f:
            with np.load(os.path.join(pdir, f)) as z:
                pat[f[:-4]] = {k: z[k] for k in z.files}
    cols = ["id", "task", "src", "tgt", "template", "concept", "review", "en_overlap", "copy_overlap",
            "ans_n_tokens", "ans_chars_per_token", "src_n_tokens", "prompt_n_tokens", "ws_token", "partial_first"]
    df = pd.DataFrame([{k: it.get(k, False) for k in cols} for it in items])
    # items with an ambiguous (partial-byte) first answer token are excluded from every analysis
    keep = ~df.partial_first.astype(bool).values
    if cfg.get("drop_flagged"):
        keep &= ~df.review.astype(bool).values
    df = df[keep].reset_index(drop=True)
    sel = np.where(keep)[0]
    beh = {v: {k: (a[sel] if getattr(a, "ndim", 0) >= 1 and len(a) == len(keep) else a) for k, a in R.items()}
           for v, R in beh.items()}
    remap = -np.ones(len(keep), int)
    remap[sel] = np.arange(len(sel))
    for v, P in pat.items():
        idx = remap[P["item_idx"].astype(np.int64)]
        ok = idx >= 0
        pat[v] = {k: (a[ok] if getattr(a, "ndim", 0) >= 1 and len(a) == len(ok) else a) for k, a in P.items()}
        pat[v]["item_idx"] = idx[ok]
    return cfg, items, df, beh, pat


def item_frame(df, beh, variant):
    """Per-item metrics of ``variant`` relative to the reference."""
    b, q = beh["base"], beh[variant]
    d = df.copy()
    d["base_correct"] = b["top_tgt"][:, -1]
    d["base_lp"] = b["lp_tgt"][:, -1]
    d["q_correct"] = q["top_tgt"][:, -1]
    d["dlp"] = q["lp_tgt"][:, -1] - b["lp_tgt"][:, -1]
    d["flip"] = d["base_correct"] & ~d["q_correct"]
    d["kl"] = q["kl"]
    return d


# ------------------------------------------------------------------ 1. behaviour
def behaviour_table(df, beh, variants):
    rows = []
    for v in variants:
        d = item_frame(df, beh, v)
        for (task, tgt), g in d.groupby(["task", "tgt"]):
            bc = g[g.base_correct]
            acc = S.cluster_mean_ci(g.q_correct.astype(float), g.concept)
            dlp = S.cluster_mean_ci(bc.dlp, bc.concept)
            flip = S.cluster_mean_ci(bc.flip.astype(float), bc.concept)
            kl = S.cluster_mean_ci(g.kl, g.concept)
            rows.append(dict(variant=v, task=task, tgt=tgt, n=len(g), n_concepts=acc[3],
                             base_acc=g.base_correct.mean(), acc=acc[0], acc_lo=acc[1], acc_hi=acc[2],
                             dlp=dlp[0], dlp_lo=dlp[1], dlp_hi=dlp[2], flip=flip[0], flip_lo=flip[1],
                             flip_hi=flip[2], kl=kl[0], kl_lo=kl[1], kl_hi=kl[2]))
    return pd.DataFrame(rows)


def disparity_tests(df, beh, variants, langs, metric="dlp"):
    """H1: paired-by-concept difference (lang - en) of the per-item metric on reference-correct items."""
    rows = []
    for v in variants:
        d = item_frame(df, beh, v)
        for task in sorted(d.task.unique()):
            g = d[(d.task == task) & d.base_correct]
            en = g[g.tgt == "en"]
            for lang in langs:
                if lang == "en":
                    continue
                x = g[g.tgt == lang]
                vals = x[metric].astype(float)
                r = S.paired_concept_diff(vals, x.concept, en[metric].astype(float), en.concept, seed=hash(lang) % 97)
                rows.append(dict(variant=v, task=task, lang=lang, metric=metric, **r))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = np.nan
        for (v, task), g in t.groupby(["variant", "task"]):
            t.loc[g.index, "p_holm"] = S.holm(g.p.values)
    return t


def copy_and_noise_controls(df, beh, langs, q="int4"):
    """H2b/H2c: language gap on translate minus the same gap on repeat (copy) and under Gaussian noise."""
    rows = []
    if q not in beh:
        return pd.DataFrame()
    gauss = [k for k in beh if k.startswith("gauss4_")]
    for lang in langs:
        if lang == "en":
            continue
        rec = dict(lang=lang)
        for task in ("translate", "antonym", "repeat"):
            d = item_frame(df, beh, q)
            g = d[(d.task == task) & d.base_correct]
            if not len(g):
                continue
            a, b = g[g.tgt == lang], g[g.tgt == "en"]
            rec[f"gap_{task}"] = a.dlp.mean() - b.dlp.mean()
            if gauss:
                gaps = []
                for gv in gauss:
                    dg = item_frame(df, beh, gv)
                    gg = dg[(dg.task == task) & dg.base_correct]
                    gaps.append(gg[gg.tgt == lang].dlp.mean() - gg[gg.tgt == "en"].dlp.mean())
                rec[f"gap_{task}_gauss"] = float(np.mean(gaps))
        # paired translate-minus-repeat difference by concept (both use the noun concepts)
        d = item_frame(df, beh, q)
        tr = d[(d.task == "translate") & d.base_correct]
        rp = d[(d.task == "repeat") & d.base_correct]
        if len(tr) and len(rp):
            def gap_by_concept(g):
                a = g[g.tgt == lang].groupby("concept").dlp.mean()
                b = g[g.tgt == "en"].groupby("concept").dlp.mean()
                return (a - b).dropna()
            gt, gr = gap_by_concept(tr), gap_by_concept(rp)
            r = S.paired_concept_diff(gt.values, gt.index, gr.values, gr.index)
            rec.update({f"tr_minus_rep_{k}": v for k, v in r.items()})
        rows.append(rec)
    return pd.DataFrame(rows)


def regression(df, beh, q="int4"):
    """H2a: dlp ~ C(src) + C(tgt) [+ tokenization covariates], translate task, concept-clustered SEs."""
    if q not in beh:
        return None, None, pd.DataFrame()
    d = item_frame(df, beh, q)
    d = d[(d.task == "translate") & d.base_correct & ~d.copy_overlap].copy()
    if d.tgt.nunique() < 2 or len(d) < 30:
        return None, None, pd.DataFrame()
    d["ws_token"] = d.ws_token.astype(float)
    f0 = "dlp ~ C(src, Treatment('en')) + C(tgt, Treatment('en'))"
    f1 = f0 + " + ans_n_tokens + ans_chars_per_token + src_n_tokens + prompt_n_tokens + base_lp + ws_token + C(template)"
    m0, m1 = S.ols_cluster(d, f0, "concept"), S.ols_cluster(d, f1, "concept")
    rows = []
    for name, m in (("no_controls", m0), ("with_controls", m1)):
        if m is None:
            continue
        for k in m.params.index:
            if k.startswith("C(src") or k.startswith("C(tgt"):
                side = "src" if k.startswith("C(src") else "tgt"
                lang = k.split("[T.")[-1].rstrip("]")
                ci = m.conf_int().loc[k]
                rows.append(dict(model=name, side=side, lang=lang, coef=m.params[k], lo=ci[0], hi=ci[1],
                                 p=m.pvalues[k]))
    return m0, m1, pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. logit lens
def lens_curves(df, beh, variants, task="translate"):
    """Mean B_l = log p_l(en) - log p_l(tgt) and p_l(tgt), p_l(en) per layer, per output language."""
    rows = []
    for v in variants:
        if v not in beh:
            continue
        R = beh[v]
        mask_base = beh["base"]["top_tgt"][:, -1]
        for lang in sorted(df.tgt.unique()):
            sel = ((df.task == task) & (df.tgt == lang) & ~df.en_overlap & mask_base).values
            if lang == "en" or sel.sum() < 2:
                continue
            B = R["lp_en"][sel] - R["lp_tgt"][sel]
            conc = df.concept.values[sel]
            for li in range(B.shape[1]):
                m, lo, hi, _ = S.cluster_mean_ci(B[:, li], conc, n_boot=500)
                rows.append(dict(variant=v, lang=lang, layer=li, B=m, B_lo=lo, B_hi=hi,
                                 p_tgt=np.exp(R["lp_tgt"][sel, li]).mean(), p_en=np.exp(R["lp_en"][sel, li]).mean(),
                                 top_en=R["top_en"][sel, li].mean(), top_tgt=R["top_tgt"][sel, li].mean()))
    return pd.DataFrame(rows)


def resolution_layers(df, beh, variants):
    """L_res = first layer from which the lens top-1 is the answer through the last layer (base-correct items)."""
    rows = []
    for v in variants:
        if v not in beh:
            continue
        T = beh[v]["top_tgt"]
        L = T.shape[1]
        # suffix-all: layer l qualifies if T[l:] all true
        suffix = np.flip(np.cumprod(np.flip(T, 1), 1), 1).astype(bool)
        lres = np.where(suffix.any(1), suffix.argmax(1), L)
        base_ok = beh["base"]["top_tgt"][:, -1]
        for (task, lang), g in df[base_ok].groupby(["task", "tgt"]):
            m, lo, hi, _ = S.cluster_mean_ci(lres[g.index], g.concept, n_boot=500)
            rows.append(dict(variant=v, task=task, lang=lang, L_res=m, lo=lo, hi=hi, n=len(g)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. patching
def patch_curves(df, pat):
    rows = []
    for v, P in pat.items():
        idx = P["item_idx"]
        sub = df.iloc[idx].reset_index(drop=True)
        den = P["m_ref"] - P["m_q"]
        hurt = den > DELTA_MIN
        kinds = [k[2:] for k in P if k.startswith("m_") and k not in ("m_ref", "m_q")]
        L = P[f"m_{kinds[0]}"].shape[1]
        for kind in kinds:
            M = P[f"m_{kind}"]
            for (task, lang), g in sub.groupby(["task", "tgt"]):
                ii = g.index.values[hurt[g.index.values]]
                if len(ii) < 2:
                    continue
                for li in range(L):
                    r, lo, hi = S.ratio_of_means_ci(M[ii, li] - P["m_q"][ii], den[ii], sub.concept.values[ii],
                                                    n_boot=300)
                    rows.append(dict(variant=v, kind=kind, task=task, lang=lang, layer=li, R=r, lo=lo, hi=hi,
                                     n_hurt=len(ii), n=len(g)))
    return pd.DataFrame(rows)


def patch_summary(pc):
    """Centre of mass (layer) and late-third share of local (attn/mlp) recovery, per language."""
    rows = []
    if not len(pc):
        return pd.DataFrame()
    for (v, kind, task, lang), g in pc[pc.kind != "resid"].groupby(["variant", "kind", "task", "lang"]):
        r = np.clip(g.sort_values("layer").R.values, 0, None)
        L = len(r)
        com = float((np.arange(L) * r).sum() / r.sum()) if r.sum() > 0 else np.nan
        late = float(r[2 * L // 3:].sum() / r.sum()) if r.sum() > 0 else np.nan
        rows.append(dict(variant=v, kind=kind, task=task, lang=lang, com_layer=com, late_share=late,
                         peak_layer=int(np.argmax(r)), peak_R=float(r.max()), total_R=float(r.sum())))
    for (v, task, lang), g in pc[pc.kind == "resid"].groupby(["variant", "task", "lang"]):
        r = g.sort_values("layer").R.values
        half = int(np.argmax(r >= 0.5)) if (r >= 0.5).any() else np.nan
        rows.append(dict(variant=v, kind="resid", task=task, lang=lang, half_recovery_layer=half,
                         final_R=float(r[-1])))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 4. keep-band (weight-space localization)
def keep_band_table(df, beh, q="int4"):
    rows = []
    keeps = sorted([k for k in beh if k.startswith(f"{q}_keep")], key=lambda s: int(s.split("keep")[1].split("-")[0]))
    extra = [k for k in (f"{q}_attn", f"{q}_mlp") if k in beh]
    if q not in beh:
        return pd.DataFrame()
    dq = item_frame(df, beh, q)
    for v in keeps + extra:
        dv = item_frame(df, beh, v)
        for (task, lang), g in dq[dq.base_correct].groupby(["task", "tgt"]):
            ii = g.index.values
            num = dv.dlp.values[ii] - dq.dlp.values[ii]          # how much of the INT4 loss is recovered
            den = -dq.dlp.values[ii]
            if den.mean() < 0.02:   # INT4 barely hurts this cell (e.g. the copy task): a recovery share is undefined
                continue
            r, lo, hi = S.ratio_of_means_ci(num, den, g.concept.values, n_boot=500)
            rows.append(dict(variant=v, task=task, lang=lang, recovered=r, lo=lo, hi=hi, n=len(ii),
                             int4_dlp=float(dq.dlp.values[ii].mean())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 5. early exit bridge (option A)
def early_exit(df, beh, variants, fidelity=0.95, thetas=None):
    """Confidence-gated exit: first layer whose lens max-prob >= theta. theta is calibrated on English-output
    items so English fidelity (exit token == final token) = 95%; then applied unchanged to every language.
    Also reports per-language thresholds tuned to the same fidelity (compute needed per language)."""
    thetas = np.linspace(0.05, 0.995, 120) if thetas is None else thetas
    rows, curves = [], []
    for v in variants:
        if v not in beh:
            continue
        R = beh[v]
        P = np.exp(R["maxlp"])
        N, L = P.shape
        final_tok = R["argmax"][:, -1] if "argmax" in R else None
        if final_tok is None:
            continue

        def exit_stats(theta, mask):
            hit = P[mask] >= theta
            ex = np.where(hit.any(1), hit.argmax(1), L - 1)
            rows_ = np.arange(mask.sum())
            fid = (R["argmax"][mask][rows_, ex] == final_tok[mask]).mean()
            acc = R["top_tgt"][mask][rows_, ex].mean()
            return ex, fid, acc

        for task in sorted(df.task.unique()):
            en_mask = ((df.task == task) & (df.tgt == "en")).values
            if en_mask.sum() < 5:
                continue
            th_en = None
            for th in thetas:
                _, fid, _ = exit_stats(th, en_mask)
                if fid >= fidelity:
                    th_en = th
                    break
            th_en = thetas[-1] if th_en is None else th_en
            en_ex, en_fid, en_acc = exit_stats(th_en, en_mask)
            en_full = R["top_tgt"][en_mask, -1].mean()
            for lang in sorted(df.tgt.unique()):
                m = ((df.task == task) & (df.tgt == lang)).values
                if m.sum() < 5:
                    continue
                ex, fid, acc = exit_stats(th_en, m)
                full = R["top_tgt"][m, -1].mean()
                th_l = None
                for th in thetas:
                    _, f_, _ = exit_stats(th, m)
                    if f_ >= fidelity:
                        th_l = th
                        break
                th_l = thetas[-1] if th_l is None else th_l
                ex_l, fid_l, acc_l = exit_stats(th_l, m)
                rows.append(dict(variant=v, task=task, lang=lang, theta_en=th_en, mean_exit=ex.mean() + 1,
                                 depth_frac=(ex.mean() + 1) / L, fidelity=fid, acc_full=full, acc_exit=acc,
                                 loss=full - acc, tax=(full - acc) - (en_full - en_acc),
                                 theta_lang=th_l, mean_exit_lang=ex_l.mean() + 1,
                                 extra_layers_for_95=(ex_l.mean() - en_ex.mean())))
                for th in thetas[::6]:
                    e_, f_, a_ = exit_stats(th, m)
                    curves.append(dict(variant=v, task=task, lang=lang, theta=th, depth=(e_.mean() + 1) / L,
                                       fidelity=f_, acc=a_))
    return pd.DataFrame(rows), pd.DataFrame(curves)


# ------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9})
    return plt


PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]


def lang_colors(langs):
    return {l: PALETTE[i % len(PALETTE)] for i, l in enumerate(langs)}


def figures(res, figdir, langs):
    plt = _plt()
    os.makedirs(figdir, exist_ok=True)
    col = lang_colors(langs)
    made = []

    bt = res["behaviour"]
    if len(bt):
        for metric, lab in (("dlp", "Δ log p(answer) on reference-correct items"), ("flip", "flip rate"),
                            ("kl", "KL(ref ‖ quantized)")):
            vs = [v for v in MAIN + ["gauss4_s0"] if v in bt.variant.unique()]
            tasks = sorted(bt.task.unique())
            fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 3.2), squeeze=False)
            for ax, task in zip(axes[0], tasks):
                w = 0.8 / max(1, len(langs))
                for j, lang in enumerate(langs):
                    g = bt[(bt.task == task) & (bt.tgt == lang)].set_index("variant").reindex(vs)
                    x = np.arange(len(vs)) + j * w
                    ax.bar(x, g[metric], w, color=col[lang], label=lang)
                    ax.errorbar(x, g[metric], yerr=[g[metric] - g[f"{metric}_lo"], g[f"{metric}_hi"] - g[metric]],
                                fmt="none", ecolor="#333", lw=0.7)
                ax.set_xticks(np.arange(len(vs)) + 0.4 - w / 2)
                ax.set_xticklabels(vs, rotation=40, ha="right")
                ax.set_title(f"{task}")
                ax.axhline(0, color="#999", lw=0.6)
            axes[0][0].set_ylabel(lab)
            axes[0][-1].legend(title="output lang", fontsize=7, frameon=False)
            fig.tight_layout()
            p = os.path.join(figdir, f"F1_{metric}_by_language.png")
            fig.savefig(p)
            plt.close(fig)
            made.append(p)

    lc = res["lens"]
    if len(lc):
        vs = [v for v in ("base", "int8", "int4", "int3") if v in lc.variant.unique()]
        ls = [l for l in langs if l in lc.lang.unique()]
        fig, axes = plt.subplots(1, len(ls), figsize=(3.3 * len(ls), 3), squeeze=False, sharey=True)
        styles = {"base": "-", "int8": "--", "int4": ":", "int3": "-."}
        for ax, lang in zip(axes[0], ls):
            for v in vs:
                g = lc[(lc.variant == v) & (lc.lang == lang)]
                ax.plot(g.layer, g.B, styles.get(v, "-"), color=col[lang] if v == "base" else "#444", label=v)
                if v == "base":
                    ax.fill_between(g.layer, g.B_lo, g.B_hi, color=col[lang], alpha=0.2)
            ax.axhline(0, color="#999", lw=0.6)
            ax.set_title(f"→ {lang}")
            ax.set_xlabel("layer")
        axes[0][0].set_ylabel("B_l = log p(en) − log p(target)")
        axes[0][-1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = os.path.join(figdir, "F2_english_pivot_B_l.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)

        g0 = lc[lc.variant == "base"]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
        for ax, key, ttl in ((axes[0], "p_tgt", "p(target word)"), (axes[1], "p_en", "p(English word)")):
            for lang in ls:
                g = g0[g0.lang == lang]
                ax.plot(g.layer, g[key], color=col[lang], label=lang)
            ax.set_title(f"reference model: {ttl}")
            ax.set_xlabel("layer")
        axes[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = os.path.join(figdir, "F3_lens_probabilities_reference.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)

    pc = res["patch"]
    if len(pc):
        for v in pc.variant.unique():
            kinds = list(pc[pc.variant == v].kind.unique())
            tasks = sorted(pc.task.unique())
            fig, axes = plt.subplots(len(tasks), len(kinds), figsize=(3.6 * len(kinds), 2.8 * len(tasks)),
                                     squeeze=False)
            for r, task in enumerate(tasks):
                for c, kind in enumerate(kinds):
                    ax = axes[r][c]
                    for lang in langs:
                        g = pc[(pc.variant == v) & (pc.kind == kind) & (pc.task == task) & (pc.lang == lang)]
                        if not len(g):
                            continue
                        ax.plot(g.layer, g.R, color=col[lang], label=lang)
                        ax.fill_between(g.layer, g.lo, g.hi, color=col[lang], alpha=0.15)
                    ax.set_title(f"{task}: restore {kind}")
                    ax.axhline(0, color="#999", lw=0.5)
                    ax.set_xlabel("layer")
            axes[0][0].set_ylabel("normalised recovery R")
            axes[0][-1].legend(fontsize=7, frameon=False)
            fig.tight_layout()
            p = os.path.join(figdir, f"F4_patching_{v}.png")
            fig.savefig(p)
            plt.close(fig)
            made.append(p)

    reg = res["regression"]
    if len(reg):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
        for ax, side in zip(axes, ("src", "tgt")):
            for k, (mname, off, mk) in enumerate((("no_controls", -0.12, "o"), ("with_controls", 0.12, "s"))):
                g = reg[(reg.side == side) & (reg.model == mname)]
                x = np.arange(len(g)) + off
                ax.errorbar(x, g.coef, yerr=[g.coef - g.lo, g.hi - g.coef], fmt=mk, ms=4, label=mname,
                            color=PALETTE[k])
                ax.set_xticks(np.arange(len(g)))
                ax.set_xticklabels(g.lang)
            ax.axhline(0, color="#999", lw=0.6)
            ax.set_title(f"{'input' if side == 'src' else 'output'} language effect on Δlog p (vs en)")
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = os.path.join(figdir, "F5_input_vs_output_language.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)

    kb = res["keep_band"]
    if len(kb):
        tasks = sorted(kb.task.unique())
        vs = list(dict.fromkeys(kb.variant))
        fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 3), squeeze=False, sharey=True)
        for ax, task in zip(axes[0], tasks):
            w = 0.8 / max(1, len(langs))
            for j, lang in enumerate(langs):
                g = kb[(kb.task == task) & (kb.lang == lang)].set_index("variant").reindex(vs)
                x = np.arange(len(vs)) + j * w
                ax.bar(x, g.recovered, w, color=col[lang], label=lang)
            ax.set_xticks(np.arange(len(vs)) + 0.4 - w / 2)
            ax.set_xticklabels([s.replace("int4_", "") for s in vs], rotation=40, ha="right")
            ax.set_title(task)
            ax.axhline(0, color="#999", lw=0.6)
        axes[0][0].set_ylabel("share of INT4 loss recovered")
        axes[0][-1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = os.path.join(figdir, "F6_keep_band_recovery.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)

    ec = res["exit_curves"]
    if len(ec):
        tasks = sorted(ec.task.unique())
        vs = [v for v in ("base", "int4") if v in ec.variant.unique()]
        fig, axes = plt.subplots(len(vs), len(tasks), figsize=(3.6 * len(tasks), 2.8 * len(vs)), squeeze=False)
        for r, v in enumerate(vs):
            for c, task in enumerate(tasks):
                ax = axes[r][c]
                for lang in langs:
                    g = ec[(ec.variant == v) & (ec.task == task) & (ec.lang == lang)].sort_values("depth")
                    ax.plot(g.depth, g.acc, color=col[lang], label=lang, marker=".", ms=3)
                ax.set_title(f"{v}: {task}")
                ax.set_xlabel("mean exit depth (fraction of layers)")
        axes[0][0].set_ylabel("accuracy at exit")
        axes[0][-1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = os.path.join(figdir, "F7_early_exit_accuracy_vs_depth.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)
    return made


# ------------------------------------------------------------------ report
def _fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def _md(df, cols, d=3):
    if df is None or not len(df):
        return "_(not available)_\n"
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df[cols].iterrows():
        out += "| " + " | ".join(_fmt(v, d) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
    return out


def run(out, log=print):
    cfg, items, df, beh, pat = load_run(out)
    if "base" not in beh:
        log("analysis: no reference results yet")
        return
    resd = os.path.join(out, "results")
    tdir, fdir = os.path.join(resd, "tables"), os.path.join(resd, "figs")
    os.makedirs(tdir, exist_ok=True)
    langs = [l for l in cfg["langs"] if l in set(df.tgt)]
    variants = [v for v in beh if v != "base"]
    main = [v for v in MAIN if v in beh]
    res = {}
    res["behaviour"] = behaviour_table(df, beh, variants)
    res["disparity"] = disparity_tests(df, beh, main + [v for v in beh if v.startswith("gauss")], langs)
    res["controls"] = copy_and_noise_controls(df, beh, langs)
    m0, m1, res["regression"] = regression(df, beh)
    lens_vs = [v for v in ("base", "int8", "int4", "int3") if v in beh]
    res["lens"] = lens_curves(df, beh, lens_vs)
    res["lens_antonym"] = lens_curves(df, beh, lens_vs, task="antonym")
    res["resolution"] = resolution_layers(df, beh, lens_vs)
    res["patch"] = patch_curves(df, pat)
    res["patch_summary"] = patch_summary(res["patch"])
    res["keep_band"] = keep_band_table(df, beh)
    res["early_exit"], res["exit_curves"] = early_exit(df, beh, [v for v in ("base", "int8", "int4") if v in beh])
    tok = df.groupby("tgt")[["ans_n_tokens", "ans_chars_per_token", "ws_token", "en_overlap",
                             "copy_overlap"]].mean().reset_index()
    res["tokenization"] = tok
    for k, v in res.items():
        if isinstance(v, pd.DataFrame) and len(v):
            v.to_csv(os.path.join(tdir, f"{k}.csv"), index=False)
    figs = figures(res, fdir, langs)

    # ---- automatic, conservative verdicts
    summary = dict(n_items=len(df), n_concepts=int(df.concept.nunique()), langs=langs, variants=list(beh),
                   model=cfg["model"], compute_dtype=cfg.get("compute_dtype"), gpu=cfg.get("gpu"))
    dis = res["disparity"]
    h1 = []
    if len(dis):
        for task in ("translate", "antonym"):
            g = dis[(dis.variant == "int4") & (dis.task == task)]
            for _, r in g.iterrows():
                h1.append(dict(task=task, lang=r.lang, diff=r["diff"], lo=r.lo, hi=r.hi, p_holm=r.p_holm,
                               verdict=("more damage than en" if r.p_holm < 0.05 and r["diff"] < 0 else
                                        "less damage than en" if r.p_holm < 0.05 and r["diff"] > 0 else "no detectable difference")))
    summary["H1_int4"] = h1
    reg = res["regression"]
    if len(reg):
        h2a = []
        for lang in reg.lang.unique():
            a = reg[(reg.lang == lang) & (reg.side == "tgt") & (reg.model == "no_controls")]
            b = reg[(reg.lang == lang) & (reg.side == "tgt") & (reg.model == "with_controls")]
            if len(a) and len(b):
                h2a.append(dict(lang=lang, coef_raw=float(a.coef.iloc[0]), coef_ctrl=float(b.coef.iloc[0]),
                                p_ctrl=float(b.p.iloc[0]),
                                survives=bool(b.p.iloc[0] < 0.05 and np.sign(a.coef.iloc[0]) == np.sign(b.coef.iloc[0]))))
        summary["H2a_output_language_after_tokenization_controls"] = h2a
    with open(os.path.join(resd, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=float, ensure_ascii=False)

    # ---- sanity checks
    checks = []
    b = beh["base"]
    lens_last_ok = bool(np.all(b["top_tgt"][:, -1] == (b["rank"][:, -1] == 0)))
    checks.append(f"lens top-1 at the last layer is consistent with rank==0: {lens_last_ok}")
    if pat:
        for v, P in pat.items():
            if "m_resid" in P and len(P["m_ref"]):
                err = float(np.abs(P["m_resid"][:, -1] - P["m_ref"]).max())
                checks.append(f"patching {v}: restoring the residual stream after the last layer reproduces the "
                              f"reference log-prob (max |diff| = {err:.2e}; must be ~0)")
    if len(res["lens"]):
        g = res["lens"][res["lens"].variant == "base"]
        mid = g[(g.layer >= g.layer.max() * 0.4) & (g.layer <= g.layer.max() * 0.75)]
        frac = (mid.groupby("lang").B.mean() > 0).mean() if len(mid) else np.nan
        checks.append(f"Wendler-style English pivot in middle layers (mean B_l>0 for non-English targets): "
                      f"{_fmt(frac, 2)} of languages (expected high for Llama-2-like models; reported, not assumed)")

    bt = res["behaviour"]
    rep = [f"# Multilingual quantization fragility — results\n",
           f"Model **{cfg['model']}**, compute dtype {cfg.get('compute_dtype')} on {cfg.get('gpu')}; "
           f"{len(df)} prompts, {df.concept.nunique()} concepts, output languages {', '.join(langs)}; "
           f"variants: {', '.join(beh)}.\n",
           "All quantization is simulated (quantize→dequantize of decoder-layer linear weights). CIs are 95% "
           "concept-clustered bootstrap intervals; language comparisons are paired by concept.\n",
           "## Sanity checks\n", "\n".join(f"- {c}" for c in checks) + "\n",
           "## Tokenization by output language\n",
           _md(tok, ["tgt", "ans_n_tokens", "ans_chars_per_token", "ws_token", "en_overlap", "copy_overlap"], 2),
           "## 1. Behaviour (reference-correct items for Δlog p and flip rate)\n",
           _md(bt[bt.variant.isin(main + ["gauss4_s0"])].sort_values(["task", "variant", "tgt"]),
               ["variant", "task", "tgt", "n", "base_acc", "acc", "dlp", "dlp_lo", "dlp_hi", "flip", "kl"]),
           "## H1 — language-specific damage (Δlog p, language minus English, paired by concept, Holm)\n",
           _md(dis.sort_values(["task", "variant", "lang"]) if len(dis) else dis,
               ["variant", "task", "lang", "diff", "lo", "hi", "p", "p_holm", "n"]),
           "## H2 — controls\n",
           "**(a) Input vs output language, with and without tokenization covariates** (translate, INT4, "
           "OLS on Δlog p with concept-clustered SEs; reference = English):\n\n",
           _md(reg, ["model", "side", "lang", "coef", "lo", "hi", "p"]),
           "\n**(b, c) Gap vs English on the copy task and under matched-norm Gaussian noise** (INT4):\n\n",
           _md(res["controls"], [c for c in res["controls"].columns] if len(res["controls"]) else []),
           "## 2. Logit lens: English-pivot readout B_l (translate, reference-correct, no en/target token overlap)\n",
           "See F2/F3. Resolution layer (first layer from which the lens top-1 is the answer):\n\n",
           _md(res["resolution"], ["variant", "task", "lang", "L_res", "lo", "hi", "n"], 2),
           "## 3. Activation patching (reference → quantized)\n",
           _md(res["patch_summary"], [c for c in res["patch_summary"].columns] if len(res["patch_summary"]) else [], 2),
           "## 4. Weight-space localization: INT4 with one layer band (or sub-module) kept in full precision\n",
           _md(res["keep_band"], ["variant", "task", "lang", "recovered", "lo", "hi", "int4_dlp", "n"]),
           "## 5. Bridge to early exit: English-calibrated confidence exit (95% English fidelity)\n",
           _md(res["early_exit"], ["variant", "task", "lang", "theta_en", "depth_frac", "fidelity", "acc_full",
                                   "acc_exit", "tax", "extra_layers_for_95"]),
           "## Figures\n", "\n".join(f"![{os.path.basename(p)}](figs/{os.path.basename(p)})" for p in figs) + "\n"]
    if m1 is not None:
        rep.append("\n## Appendix: full regression with controls\n\n```\n" + str(m1.summary()) + "\n```\n")
    with open(os.path.join(resd, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep))
    log(f"analysis written to {resd} ({len(figs)} figures)")
