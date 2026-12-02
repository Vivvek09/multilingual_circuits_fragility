# =====================================================================================================
#  MULTILINGUAL QUANTIZATION FRAGILITY — complete project in ONE Kaggle cell
#  Settings: Accelerator = GPU T4 x2 (or P100), Internet = ON, secret HF_TOKEN (account accepted Gemma-2 licence)
# =====================================================================================================
#  1. installs deps            4. smoke run on real Gemma (~15-20 min, tiny sizes, all stages)
#  2. reads HF_TOKEN           5. main run (resumable; stops starting new variants near the session limit)
#  3. writes package + tests   6. shows report.md + figures, zips results for download
#
#  GENERATED FILE: edit only SETTINGS. To change code, edit multilingual_fragility/mlfrag/*.py and run
#  `python build_kaggle_cell.py`.
# =====================================================================================================

# ----------------------------------------- SETTINGS (edit here) -------------------------------------
PRESET          = "course"       # "course" | "kaggle_smoke" | "full" (8 languages) | "qwen3" | "llama"
RUN_SMOKE_FIRST = True
SESSION_HOURS   = 11.0           # Kaggle sessions stop at 12 h
OUT             = "/kaggle/working/mlf_out"
SMOKE_OUT       = "/kaggle/working/mlf_smoke"
RESUME_FROM     = ""             # e.g. "/kaggle/input/<your-dataset>/mlf_out" to continue a previous session
OVERRIDES       = {}             # any config key, e.g. {"n_per_pair": 40, "variants": ["base", "int8", "int4"]}
# -----------------------------------------------------------------------------------------------------

import glob, json, os, shutil, subprocess, sys, time
T0 = time.time()
for k, v in dict(USE_TF="0", USE_FLAX="0", TF_CPP_MIN_LOG_LEVEL="3", TOKENIZERS_PARALLELISM="false").items():
    os.environ[k] = v
SRC = "/kaggle/working/mlfrag_src"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode:
        raise RuntimeError(f"failed ({r.returncode}): {cmd}")
    return r.returncode


def stream(cmd, cwd=SRC):
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "warn" in line.lower() and "FAILED" not in line:
            continue
        print(line, end="", flush=True)
    return p.wait()


# ---------------------------------------------------------------- 1. install
sh(f"{sys.executable} -m pip install -q 'transformers>=4.51' statsmodels datasets pytest")

# ---------------------------------------------------------------- 2. token
if not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("could not read HF_TOKEN secret:", e)
assert os.environ.get("HF_TOKEN"), "Add a Kaggle secret HF_TOKEN (Add-ons -> Secrets) for an account that accepted the Gemma-2 licence."
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

# ---------------------------------------------------------------- 3. package
FILES = {
# ============================== mlfrag/analysis.py ==============================
'mlfrag/analysis.py': r'''"""Analysis of a run directory -> results/{report.md, summary.json, tables/*.csv, figs/*.png}.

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
''',
# ============================== mlfrag/config.py ==============================
'mlfrag/config.py': r'''"""Presets and the quantization-variant registry. A run is fully described by one JSON dict (``cfg``)."""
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
''',
# ============================== mlfrag/data.py ==============================
'mlfrag/data.py': r'''"""Matched multilingual concepts and prompt construction.

Three tasks share one concept table so that every language sees *the same meanings*:

* ``translate``  Wendler-style few-shot word translation  ``Français: fleur - 中文: 花``  (src -> tgt, all
                 ordered language pairs, so the input language and the output language vary independently)
* ``antonym``    monolingual few-shot antonyms in language L   (semantic operation, output in L)
* ``repeat``     ``中文: 花 - 中文: 花``  copy control: same answer tokens, (almost) no semantic computation

Answers are single words; scoring uses the *first answer token* (with alternates, see ``variants_of``).

Provenance / review status (be honest in the write-up): the table was drafted by hand with an AI assistant
from basic vocabulary. en/fr/de/es are high-confidence; ru/hi/zh/ja entries are common dictionary forms but
have NOT been checked by native speakers yet. ``REVIEW`` lists entries we already consider ambiguous; the
analysis can drop them with ``drop_flagged=True``. A native-speaker pass over a 50-concept sample is the
first data-quality task before any submission.
"""
from __future__ import annotations

import random
import unicodedata

LANGS = ["en", "fr", "de", "es", "ru", "hi", "zh", "ja"]
LANG_NAME = {"en": "English", "fr": "Français", "de": "Deutsch", "es": "Español", "ru": "Русский",
             "hi": "हिन्दी", "zh": "中文", "ja": "日本語"}
SCRIPT = {"en": "Latin", "fr": "Latin", "de": "Latin", "es": "Latin", "ru": "Cyrillic", "hi": "Devanagari",
          "zh": "Han", "ja": "Japanese"}

# one row per concept: en | fr | de | es | ru | hi | zh | ja ; alternates separated by "/"
_NOUNS = """
water|eau|Wasser|agua|вода|पानी|水|水
fire|feu|Feuer|fuego|огонь|आग|火|火
sun|soleil|Sonne|sol|солнце|सूरज|太阳|太陽
moon|lune|Mond|luna|луна|चाँद/चांद|月亮|月
star|étoile|Stern|estrella|звезда|तारा|星星|星
tree|arbre|Baum|árbol|дерево|पेड़|树|木
flower|fleur|Blume|flor|цветок|फूल|花|花
dog|chien|Hund|perro|собака|कुत्ता|狗|犬
cat|chat|Katze|gato|кошка|बिल्ली|猫|猫
bird|oiseau|Vogel|pájaro|птица|पक्षी/चिड़िया|鸟|鳥
fish|poisson|Fisch|pez|рыба|मछली|鱼|魚
horse|cheval|Pferd|caballo|лошадь|घोड़ा|马|馬
cow|vache|Kuh|vaca|корова|गाय|牛|牛
house|maison|Haus|casa|дом|घर|房子|家
book|livre|Buch|libro|книга|किताब/पुस्तक|书|本
door|porte|Tür|puerta|дверь|दरवाज़ा|门|ドア
window|fenêtre|Fenster|ventana|окно|खिड़की|窗户|窓
table|table|Tisch|mesa|стол|मेज़|桌子|テーブル
chair|chaise|Stuhl|silla|стул|कुर्सी|椅子|椅子
bread|pain|Brot|pan|хлеб|रोटी|面包|パン
milk|lait|Milch|leche|молоко|दूध|牛奶|牛乳
apple|pomme|Apfel|manzana|яблоко|सेब|苹果|りんご/リンゴ/林檎
egg|œuf|Ei|huevo|яйцо|अंडा|鸡蛋|卵
salt|sel|Salz|sal|соль|नमक|盐|塩
sugar|sucre|Zucker|azúcar|сахар|चीनी/शक्कर|糖|砂糖
rice|riz|Reis|arroz|рис|चावल|米/大米|米
tea|thé|Tee|té|чай|चाय|茶|茶/お茶
city|ville|Stadt|ciudad|город|शहर|城市|都市/町
river|rivière/fleuve|Fluss|río|река|नदी|河|川
mountain|montagne|Berg|montaña|гора|पहाड़|山|山
sea|mer|Meer|mar|море|समुद्र|海|海
rain|pluie|Regen|lluvia|дождь|बारिश|雨|雨
snow|neige|Schnee|nieve|снег|बर्फ़|雪|雪
wind|vent|Wind|viento|ветер|हवा|风|風
cloud|nuage|Wolke|nube|облако|बादल|云|雲
sky|ciel|Himmel|cielo|небо|आसमान/आकाश|天空|空
stone|pierre|Stein|piedra|камень|पत्थर|石头|石
gold|or|Gold|oro|золото|सोना|金|金
iron|fer|Eisen|hierro|железо|लोहा|铁|鉄
money|argent|Geld|dinero|деньги|पैसा|钱|お金/金
king|roi|König|rey|король|राजा|国王|王
mother|mère|Mutter|madre|мать/мама|माँ/माता|母亲/妈妈|母
father|père|Vater|padre|отец|पिता|父亲/爸爸|父
child|enfant|Kind|niño|ребёнок|बच्चा|孩子|子供
man|homme|Mann|hombre|мужчина|आदमी|男人|男
woman|femme|Frau|mujer|женщина|औरत/महिला|女人|女
friend|ami|Freund|amigo|друг|दोस्त|朋友|友達
teacher|professeur|Lehrer|maestro/profesor|учитель|शिक्षक|老师|先生
doctor|médecin|Arzt|médico|врач|डॉक्टर|医生|医者
school|école|Schule|escuela|школа|स्कूल|学校|学校
car|voiture|Auto|coche|машина|गाड़ी/कार|汽车|車
train|train|Zug|tren|поезд|रेलगाड़ी/ट्रेन|火车|電車
ship|bateau|Schiff|barco|корабль|जहाज़|船|船
road|route|Straße|camino|дорога|सड़क|路|道
hand|main|Hand|mano|рука|हाथ|手|手
foot|pied|Fuß|pie|нога|पैर|脚|足
eye|œil|Auge|ojo|глаз|आँख|眼睛|目
ear|oreille|Ohr|oreja|ухо|कान|耳朵|耳
head|tête|Kopf|cabeza|голова|सिर|头|頭
heart|cœur|Herz|corazón|сердце|दिल|心|心
blood|sang|Blut|sangre|кровь|खून|血|血
mouth|bouche|Mund|boca|рот|मुँह|嘴|口
tooth|dent|Zahn|diente|зуб|दाँत|牙齿|歯
hair|cheveux|Haar|pelo|волосы|बाल|头发|髪
night|nuit|Nacht|noche|ночь|रात|夜晚/夜|夜
year|année|Jahr|año|год|साल/वर्ष|年|年
time|temps|Zeit|tiempo|время|समय|时间|時間
word|mot|Wort|palabra|слово|शब्द|词|言葉
name|nom|Name|nombre|имя|नाम|名字|名前
song|chanson|Lied|canción|песня|गाना/गीत|歌|歌
game|jeu|Spiel|juego|игра|खेल|游戏|ゲーム
war|guerre|Krieg|guerra|война|युद्ध|战争|戦争
love|amour|Liebe|amor|любовь|प्यार/प्रेम|爱|愛
country|pays|Land|país|страна|देश|国家|国
language|langue|Sprache|idioma/lengua|язык|भाषा|语言|言語
color|couleur|Farbe|color|цвет|रंग|颜色|色
garden|jardin|Garten|jardín|сад|बगीचा|花园|庭
village|village|Dorf|pueblo|деревня|गाँव|村庄|村
island|île|Insel|isla|остров|द्वीप|岛|島
forest|forêt|Wald|bosque|лес|जंगल|森林|森
lake|lac|See|lago|озеро|झील|湖|湖
bear|ours|Bär|oso|медведь|भालू|熊|熊
lion|lion|Löwe|león|лев|शेर|狮子|ライオン
mouse|souris|Maus|ratón|мышь|चूहा|老鼠|ネズミ
snake|serpent|Schlange|serpiente|змея|साँप|蛇|蛇
pig|cochon|Schwein|cerdo|свинья|सूअर|猪|豚
chicken|poulet|Huhn|pollo|курица|मुर्गी|鸡|鶏
sheep|mouton|Schaf|oveja|овца|भेड़|羊|羊
key|clé|Schlüssel|llave|ключ|चाबी|钥匙|鍵
knife|couteau|Messer|cuchillo|нож|चाकू|刀|ナイフ
bed|lit|Bett|cama|кровать|बिस्तर|床|ベッド
clock|horloge|Uhr|reloj|часы|घड़ी|钟|時計
letter|lettre|Brief|carta|письмо|पत्र/चिट्ठी|信|手紙
paper|papier|Papier|papel|бумага|कागज़|纸|紙
bridge|pont|Brücke|puente|мост|पुल|桥|橋
church|église|Kirche|iglesia|церковь|गिरजाघर|教堂|教会
shoe|chaussure|Schuh|zapato|ботинок|जूता|鞋|靴
shirt|chemise|Hemd|camisa|рубашка|कमीज़|衬衫|シャツ
oil|huile|Öl|aceite|масло|तेल|油|油
wine|vin|Wein|vino|вино|शराब|葡萄酒|ワイン
meat|viande|Fleisch|carne|мясо|मांस|肉|肉
soup|soupe|Suppe|sopa|суп|सूप|汤|スープ
honey|miel|Honig|miel|мёд|शहद|蜂蜜|蜂蜜
butterfly|papillon|Schmetterling|mariposa|бабочка|तितली|蝴蝶|蝶
spider|araignée|Spinne|araña|паук|मकड़ी|蜘蛛|蜘蛛/クモ
leaf|feuille|Blatt|hoja|лист|पत्ता|叶子|葉
grass|herbe|Gras|hierba|трава|घास|草|草
seed|graine|Samen|semilla|семя|बीज|种子|種
summer|été|Sommer|verano|лето|गर्मी|夏天|夏
winter|hiver|Winter|invierno|зима|सर्दी|冬天|冬
morning|matin|Morgen|mañana|утро|सुबह|早上|朝
week|semaine|Woche|semana|неделя|हफ़्ता/सप्ताह|星期|週
music|musique|Musik|música|музыка|संगीत|音乐|音楽
picture|image|Bild|imagen|картина|तस्वीर|图片|絵
dream|rêve|Traum|sueño|сон|सपना|梦|夢
death|mort|Tod|muerte|смерть|मौत/मृत्यु|死亡|死
life|vie|Leben|vida|жизнь|जीवन|生命|命/人生
truth|vérité|Wahrheit|verdad|правда|सच/सत्य|真相|真実
peace|paix|Frieden|paz|мир|शांति|和平|平和
work|travail|Arbeit|trabajo|работа|काम|工作|仕事
voice|voix|Stimme|voz|голос|आवाज़|声音|声
smoke|fumée|Rauch|humo|дым|धुआँ|烟|煙
glass|verre|Glas|vaso|стакан|गिलास|杯子|コップ
box|boîte|Kiste|caja|коробка|डिब्बा|盒子|箱
ring|anneau/bague|Ring|anillo|кольцо|अंगूठी|戒指|指輪
cheese|fromage|Käse|queso|сыр|पनीर|奶酪|チーズ
fruit|fruit|Obst|fruta|фрукт|फल|水果|果物
onion|oignon|Zwiebel|cebolla|лук|प्याज़|洋葱|玉ねぎ
bone|os|Knochen|hueso|кость|हड्डी|骨头|骨
skin|peau|Haut|piel|кожа|त्वचा|皮肤|肌
wall|mur|Wand|pared|стена|दीवार|墙|壁
roof|toit|Dach|techo|крыша|छत|屋顶|屋根
kitchen|cuisine|Küche|cocina|кухня|रसोई|厨房|台所
hospital|hôpital|Krankenhaus|hospital|больница|अस्पताल|医院|病院
market|marché|Markt|mercado|рынок|बाज़ार|市场|市場
army|armée|Armee|ejército|армия|सेना|军队|軍隊
god|dieu|Gott|dios|бог|भगवान|神|神
"""

# antonym pairs: (word, antonym) per language; used in both directions
_ANTONYMS = """
hot,cold|chaud,froid|heiß,kalt|caliente,frío|горячий,холодный|गर्म,ठंडा|热,冷|熱い,冷たい
big,small|grand,petit|groß,klein|grande,pequeño|большой,маленький|बड़ा,छोटा|大,小|大きい,小さい
good,bad|bon,mauvais|gut,schlecht|bueno,malo|хороший,плохой|अच्छा,बुरा|好,坏|良い,悪い
high,low|haut,bas|hoch,niedrig|alto,bajo|высокий,низкий|ऊँचा,नीचा|高,低|高い,低い
fast,slow|rapide,lent|schnell,langsam|rápido,lento|быстрый,медленный|तेज़,धीमा|快,慢|速い,遅い
old,new|vieux,nouveau|alt,neu|viejo,nuevo|старый,новый|पुराना,नया|旧,新|古い,新しい
rich,poor|riche,pauvre|reich,arm|rico,pobre|богатый,бедный|अमीर,गरीब|富,穷|豊か,貧しい
happy,sad|heureux,triste|glücklich,traurig|feliz,triste|счастливый,грустный|खुश,दुखी|快乐,悲伤|嬉しい,悲しい
strong,weak|fort,faible|stark,schwach|fuerte,débil|сильный,слабый|मज़बूत,कमज़ोर|强,弱|強い,弱い
heavy,light|lourd,léger|schwer,leicht|pesado,ligero|тяжёлый,лёгкий|भारी,हल्का|重,轻|重い,軽い
open,closed|ouvert,fermé|offen,geschlossen|abierto,cerrado|открытый,закрытый|खुला,बंद|开,关|開いた,閉じた
full,empty|plein,vide|voll,leer|lleno,vacío|полный,пустой|भरा,खाली|满,空|いっぱい,空っぽ
clean,dirty|propre,sale|sauber,schmutzig|limpio,sucio|чистый,грязный|साफ़,गंदा|干净,脏|きれい,汚い
easy,difficult|facile,difficile|einfach,schwierig|fácil,difícil|лёгкий,трудный|आसान,मुश्किल|简单,困难|易しい,難しい
wet,dry|mouillé,sec|nass,trocken|mojado,seco|мокрый,сухой|गीला,सूखा|湿,干|濡れた,乾いた
thick,thin|épais,mince|dick,dünn|grueso,delgado|толстый,тонкий|मोटा,पतला|厚,薄|厚い,薄い
wide,narrow|large,étroit|breit,schmal|ancho,estrecho|широкий,узкий|चौड़ा,संकरा|宽,窄|広い,狭い
near,far|proche,lointain|nah,fern|cercano,lejano|близкий,далёкий|पास,दूर|近,远|近い,遠い
true,false|vrai,faux|wahr,falsch|verdadero,falso|истинный,ложный|सच,झूठ|真,假|本当,嘘
alive,dead|vivant,mort|lebendig,tot|vivo,muerto|живой,мёртвый|ज़िंदा,मुर्दा|活,死|生きている,死んだ
hard,soft|dur,mou|hart,weich|duro,blando|твёрдый,мягкий|सख़्त,नरम|硬,软|硬い,柔らかい
sweet,bitter|sucré,amer|süß,bitter|dulce,amargo|сладкий,горький|मीठा,कड़वा|甜,苦|甘い,苦い
beautiful,ugly|beau,laid|schön,hässlich|hermoso,feo|красивый,уродливый|सुंदर,बदसूरत|美,丑|美しい,醜い
right,left|droite,gauche|rechts,links|derecha,izquierda|правый,левый|दायाँ,बायाँ|右,左|右,左
black,white|noir,blanc|schwarz,weiß|negro,blanco|чёрный,белый|काला,सफ़ेद|黑,白|黒い,白い
day,night|jour,nuit|Tag,Nacht|día,noche|день,ночь|दिन,रात|白天,黑夜|昼,夜
first,last|premier,dernier|erste,letzte|primero,último|первый,последний|पहला,आख़िरी|第一,最后|最初,最後
safe,dangerous|sûr,dangereux|sicher,gefährlich|seguro,peligroso|безопасный,опасный|सुरक्षित,ख़तरनाक|安全,危险|安全,危険
love,hate|amour,haine|Liebe,Hass|amor,odio|любовь,ненависть|प्यार,नफ़रत|爱,恨|愛,憎しみ
win,lose|gagner,perdre|gewinnen,verlieren|ganar,perder|выиграть,проиграть|जीतना,हारना|赢,输|勝つ,負ける
buy,sell|acheter,vendre|kaufen,verkaufen|comprar,vender|покупать,продавать|ख़रीदना,बेचना|买,卖|買う,売る
come,go|venir,aller|kommen,gehen|venir,ir|приходить,уходить|आना,जाना|来,去|来る,行く
question,answer|question,réponse|Frage,Antwort|pregunta,respuesta|вопрос,ответ|सवाल,जवाब|问题,答案|質問,答え
friend,enemy|ami,ennemi|Freund,Feind|amigo,enemigo|друг,враг|दोस्त,दुश्मन|朋友,敌人|友達,敵
beginning,end|début,fin|Anfang,Ende|principio,fin|начало,конец|शुरुआत,अंत|开始,结束|始まり,終わり
summer,winter|été,hiver|Sommer,Winter|verano,invierno|лето,зима|गर्मी,सर्दी|夏天,冬天|夏,冬
north,south|nord,sud|Norden,Süden|norte,sur|север,юг|उत्तर,दक्षिण|北,南|北,南
east,west|est,ouest|Osten,Westen|este,oeste|восток,запад|पूर्व,पश्चिम|东,西|東,西
boy,girl|garçon,fille|Junge,Mädchen|niño,niña|мальчик,девочка|लड़का,लड़की|男孩,女孩|男の子,女の子
inside,outside|dedans,dehors|innen,außen|dentro,fuera|внутри,снаружи|अंदर,बाहर|内,外|内,外
"""

# entries we already consider ambiguous / sense-mismatched: (concept_en, lang)
REVIEW = {("table", "ja"), ("money", "ja"), ("night", "zh"), ("heart", "zh"), ("rich", "zh"), ("full", "ja"),
          ("alive", "ja"), ("wet", "zh"), ("ring", "fr"), ("box", "de"), ("glass", "es"), ("life", "ja"),
          ("easy", "ru"), ("near", "fr"), ("true", "ja"), ("old", "zh"), ("wide", "fr")}


def _parse_nouns():
    out = []
    for line in _NOUNS.strip().splitlines():
        cells = line.split("|")
        assert len(cells) == len(LANGS), line
        out.append({lang: cell.split("/") for lang, cell in zip(LANGS, cells)})
    return out


def _parse_antonyms():
    out = []
    for line in _ANTONYMS.strip().splitlines():
        cells = line.split("|")
        assert len(cells) == len(LANGS), line
        out.append({lang: tuple(cell.split(",")) for lang, cell in zip(LANGS, cells)})
    return out


NOUNS = _parse_nouns()
ANTONYMS = _parse_antonyms()


def variants_of(word: str, lang: str) -> list[str]:
    """Orthographic alternates that should also count as correct (first-token scoring)."""
    w = unicodedata.normalize("NFC", word)
    out = [w]
    if lang == "ru" and "ё" in w:
        out.append(w.replace("ё", "е"))
    if lang == "hi":
        d = unicodedata.normalize("NFD", w)
        no_nukta = unicodedata.normalize("NFC", d.replace("़", ""))
        if no_nukta != w:
            out.append(no_nukta)
        # candrabindu <-> anusvara spelling variation (चाँद / चांद)
        if "ँ" in w:
            out.append(w.replace("ँ", "ं"))
    if lang in ("en", "fr", "es"):
        out.append(w[:1].upper() + w[1:])
    if lang == "de":
        out.append(w.lower())
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def _fmt_pair(src_lang, src_word, tgt_lang, tgt_word=None, template=0):
    if template == 0:
        s = f"{LANG_NAME[src_lang]}: {src_word} - {LANG_NAME[tgt_lang]}:"
    else:
        s = f"{LANG_NAME[src_lang]}: {src_word}\n{LANG_NAME[tgt_lang]}:"
    return s if tgt_word is None else f"{s} {tgt_word}"


_SEP = {0: "\n", 1: "\n\n"}
_ANT = {0: "{} -> {}", 1: "{} ↔ {}"}


def build_prompts(langs: list[str], tasks: list[str], n_per_pair: int | None = None, n_shots: int = 4,
                  seed: int = 0, drop_flagged: bool = False, templates=(0,)) -> list[dict]:
    """Returns a list of items. Each item has ``prompt`` (text up to and including the final colon/arrow; the
    answer follows after a single space), ``answers`` (alternate spellings), ``answer_en`` (the English
    word for the same meaning, used for the English-pivot readout), ``concept``, ``task``, ``src``, ``tgt``.
    """
    items = []
    for template in templates:
        items += _build(langs, tasks, n_per_pair, n_shots, seed, drop_flagged, template)
    for i, it in enumerate(items):
        it["id"] = f"{it['task']}-{it['src']}-{it['tgt']}-t{it['template']}-{i:05d}"
    return items


def _build(langs, tasks, n_per_pair, n_shots, seed, drop_flagged, template):
    rng = random.Random(seed)   # same concept sample and demos for every template
    items = []
    sep = _SEP[template]

    def flagged(concept, lang):
        return drop_flagged and (concept, lang) in REVIEW

    if "translate" in tasks or "repeat" in tasks:
        nouns = NOUNS
        for task in [t for t in ("translate", "repeat") if t in tasks]:
            pairs = [(s, t) for s in langs for t in langs if (s != t) == (task == "translate")]
            # one concept sample shared by every pair, so language comparisons stay paired by concept
            idx = list(range(len(nouns)))
            rng.shuffle(idx)
            if n_per_pair:
                idx = idx[: n_per_pair]
            for s, t in pairs:
                for ci in idx:
                    row = nouns[ci]
                    concept = row["en"][0]
                    if flagged(concept, t) or flagged(concept, s):
                        continue
                    demo_ids = [j for j in rng.sample(range(len(nouns)), n_shots + 1) if j != ci][:n_shots]
                    demos = [_fmt_pair(s, nouns[j][s][0], t, nouns[j][t][0], template) for j in demo_ids]
                    prompt = sep.join(demos + [_fmt_pair(s, row[s][0], t, None, template)])
                    answers = [v for a in row[t] for v in variants_of(a, t)]
                    items.append(dict(task=task, src=s, tgt=t, concept=concept, prompt=prompt, answers=answers,
                                      answer_en=row["en"][0], src_word=row[s][0],
                                      review=(concept, t) in REVIEW, template=template))
    if "antonym" in tasks:
        for lang in langs:
            for ai, row in enumerate(ANTONYMS):
                for direction in (0, 1):
                    w, a = row[lang] if direction == 0 else row[lang][::-1]
                    en_w, en_a = row["en"] if direction == 0 else row["en"][::-1]
                    concept = f"{en_w}->{en_a}"
                    if flagged(row["en"][0], lang):
                        continue
                    demo_ids = [j for j in rng.sample(range(len(ANTONYMS)), n_shots + 1) if j != ai][:n_shots]
                    demos = [_ANT[template].format(*ANTONYMS[j][lang]) for j in demo_ids]
                    prompt = sep.join(demos + [_ANT[template].format(w, "").rstrip()])
                    items.append(dict(task="antonym", src=lang, tgt=lang, concept=concept, prompt=prompt,
                                      answers=variants_of(a, lang), answer_en=en_a, src_word=w,
                                      review=(row["en"][0], lang) in REVIEW, template=template))
    return items
''',
# ============================== mlfrag/evaluate.py ==============================
'mlfrag/evaluate.py': r'''"""Behaviour + logit-lens pass: one forward per item per variant, every layer read out at the last position.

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
''',
# ============================== mlfrag/modeling.py ==============================
'mlfrag/modeling.py': r'''"""Model loading, answer-token resolution, logit lens and activation hooks (HuggingFace models)."""
from __future__ import annotations

import os

import torch

from .quant import decoder_layers

TINY_TOKENIZER = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"   # multilingual BPE, ~1 MB, cached for tests


# ------------------------------------------------------------------ loading
def pick_dtype(name: str, device: str):
    if name != "auto":
        return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]
    if device.startswith("cuda") and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float32           # T4/P100/CPU: fp32 (fp16 overflows Gemma-2's residual stream)


def load(cfg: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_dtype(cfg["dtype"], device)
    token = os.environ.get("HF_TOKEN")
    name = cfg["model"]
    if name.startswith("__tiny"):
        tok = AutoTokenizer.from_pretrained(TINY_TOKENIZER)
        model = tiny_model(name, len(tok)).to(dtype)
    else:
        tok = AutoTokenizer.from_pretrained(name, token=token)
        kw = dict(torch_dtype=dtype, token=token)
        if "gemma" in name.lower():
            kw["attn_implementation"] = "eager"     # Gemma-2 attention soft-capping needs eager attention
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok, device, dtype


def tiny_model(name: str, vocab: int):
    torch.manual_seed(0)
    if name == "__tiny_gemma2__":
        from transformers import Gemma2Config, Gemma2ForCausalLM
        c = Gemma2Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                         final_logit_softcapping=30.0, attn_logit_softcapping=50.0, sliding_window=64,
                         query_pre_attn_scalar=16, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        c._attn_implementation = "eager"
        return Gemma2ForCausalLM(c)
    if name == "__tiny_llama__":
        from transformers import LlamaConfig, LlamaForCausalLM
        c = LlamaConfig(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
        return LlamaForCausalLM(c)
    raise ValueError(name)


def final_norm(model):
    for path in ("model.norm", "model.model.norm", "transformer.ln_f"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise AttributeError("final norm not found")


def n_layers(model):
    return len(decoder_layers(model))


# ------------------------------------------------------------------ answer tokens
def _ids(tok, text):
    return tok(text, add_special_tokens=True)["input_ids"]


def _first_answer_token(tok, prompt_ids, prompt, word, sep=" "):
    """Tokens that follow the prompt when the text continues with sep + word.
    Returns (n_ws, first_token, all_answer_tokens): n_ws=1 when the tokenizer emits a bare whitespace token
    first (e.g. SentencePiece before CJK), in which case that token is moved into the prompt."""
    full = _ids(tok, prompt + sep + word)
    if full[: len(prompt_ids)] == prompt_ids:
        extra = full[len(prompt_ids):]
    else:  # boundary merge: fall back to the stand-alone tokenisation
        extra = tok(sep + word, add_special_tokens=False)["input_ids"]
    if not extra:
        return 0, None, []
    if tok.decode(extra[:1]).strip() == "" and len(extra) > 1:
        return 1, extra[1], extra[1:]
    return 0, extra[0], extra


def _partial(tok, t):
    return t is None or "�" in tok.decode([t])


def encode_item(tok, item: dict) -> dict:
    """Adds input_ids, target-token sets and tokenization covariates to an item (in place).
    The answer normally follows the prompt after one space. If that makes the first answer token a partial
    UTF-8 byte (byte-level BPE before CJK), the answer is attached without the space instead; items whose first
    token is still partial are flagged ``partial_first`` and excluded by the analysis."""
    prompt = item["prompt"]
    p_ids = _ids(tok, prompt)
    canon = item["answers"][0]
    sep = " "
    n_ws, first, toks = _first_answer_token(tok, p_ids, prompt, canon, sep)
    if _partial(tok, first):
        n2, f2, t2 = _first_answer_token(tok, p_ids, prompt, canon, "")
        if not _partial(tok, f2):
            sep, n_ws, first, toks = "", n2, f2, t2
    ids = p_ids + (_ids(tok, prompt + sep + canon)[len(p_ids):len(p_ids) + 1] if n_ws else [])

    def first_tokens(words):
        out = set()
        for w in words:
            nw, f, _ = _first_answer_token(tok, p_ids, prompt, w, sep)
            if n_ws and not nw:     # prompt already ends in whitespace: use the word without a leading space
                f = (tok(w, add_special_tokens=False)["input_ids"] or [None])[0]
            if f is not None:
                out.add(int(f))
        return sorted(out)

    tgt = first_tokens(item["answers"])
    en = first_tokens([item["answer_en"], item["answer_en"].capitalize()])
    src = first_tokens([item["src_word"]])
    item.update(
        input_ids=ids,
        tgt_ids=tgt,
        en_ids=en,
        answer_sep=sep,
        partial_first=_partial(tok, first),
        en_overlap=bool(set(tgt) & set(en)),
        copy_overlap=bool(set(tgt) & set(src)) and item["task"] != "repeat",
        ans_n_tokens=len(toks),
        ans_chars=len(canon),
        ans_chars_per_token=len(canon) / max(1, len(toks)),
        src_n_tokens=len(tok(item["src_word"], add_special_tokens=False)["input_ids"]),
        prompt_n_tokens=len(ids),
        ws_token=bool(n_ws),
    )
    return item


# ------------------------------------------------------------------ batching
def batches(items, batch_size, pad_id, device):
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        L = max(len(it["input_ids"]) for it in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, it in enumerate(chunk):
            n = len(it["input_ids"])
            ids[j, L - n:] = torch.tensor(it["input_ids"])
            att[j, L - n:] = 1
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        yield i, chunk, dict(input_ids=ids.to(device), attention_mask=att.to(device), position_ids=pos.to(device))


# ------------------------------------------------------------------ lens
def lens_logprobs(model, h):
    """Logit lens: final norm -> unembedding -> (Gemma-2) final soft-cap -> log-softmax. h: [B, d]."""
    x = final_norm(model)(h)
    logits = model.lm_head(x).float()
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return torch.log_softmax(logits, dim=-1)


def _out_tensor(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, new):
    if isinstance(out, tuple):
        return (new,) + tuple(out[1:])
    return new


def module_for(model, kind, li):
    layer = decoder_layers(model)[li]
    if kind == "resid":
        return layer
    if kind == "attn":
        for n in ("self_attn", "attention", "attn"):
            if hasattr(layer, n):
                return getattr(layer, n)
    if kind == "mlp":
        for n in ("mlp", "feed_forward"):
            if hasattr(layer, n):
                return getattr(layer, n)
    raise AttributeError(f"{kind} module not found in layer {li}")


class Capture:
    """Records the output of each decoder layer (residual stream after the layer).
    last_only=True keeps only the final position (for the lens); otherwise keeps [B, T, d] (for patching)."""

    def __init__(self, model, kinds=("resid",), last_only=True, to_cpu=False):
        self.model, self.kinds, self.last_only, self.to_cpu = model, kinds, last_only, to_cpu
        self.store = {}
        self.hooks = []

    def __enter__(self):
        for kind in self.kinds:
            for li in range(n_layers(self.model)):
                self.hooks.append(module_for(self.model, kind, li).register_forward_hook(self._mk(kind, li)))
        return self

    def _mk(self, kind, li):
        def hook(mod, inp, out):
            t = _out_tensor(out).detach()
            t = t[:, -1, :] if self.last_only else t
            self.store[(kind, li)] = t.to("cpu") if self.to_cpu else t
        return hook

    def __exit__(self, *a):
        for h in self.hooks:
            h.remove()


class Patch:
    """Replaces the output of one module (all positions) with a cached tensor during the forward pass."""

    def __init__(self, model, kind, li, value):
        self.mod = module_for(model, kind, li)
        self.value = value

    def __enter__(self):
        def hook(mod, inp, out):
            v = self.value.to(_out_tensor(out).device, _out_tensor(out).dtype)
            return _replace(out, v)
        self.h = self.mod.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


# ------------------------------------------------------------------ GPTQ calibration text
_FALLBACK = {
    "en": "The river flows through the old city and the market opens early in the morning. ",
    "fr": "La rivière traverse la vieille ville et le marché ouvre tôt le matin. ",
    "de": "Der Fluss fließt durch die alte Stadt und der Markt öffnet früh am Morgen. ",
    "es": "El río atraviesa la ciudad vieja y el mercado abre temprano por la mañana. ",
    "ru": "Река течёт через старый город, и рынок открывается рано утром. ",
    "hi": "नदी पुराने शहर से होकर बहती है और बाज़ार सुबह जल्दी खुलता है। ",
    "zh": "河流穿过老城，市场在清晨很早就开门。",
    "ja": "川は古い町を流れ、市場は朝早く開く。",
}


def calibration_text(lang: str, n_chars: int) -> str:
    """Wikipedia text for GPTQ calibration (en: wikitext-2). Falls back to a built-in sentence when offline;
    the fallback is logged because it makes GPTQ much weaker."""
    try:
        from datasets import load_dataset
        if lang == "en":
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            text = "\n\n".join(t for t in ds["text"] if t.strip())
        else:
            ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
            parts, n = [], 0
            for row in ds:
                parts.append(row["text"])
                n += len(row["text"])
                if n > n_chars:
                    break
            text = "\n\n".join(parts)
        return text[: n_chars * 2]
    except Exception as e:
        print(f"[calib] {lang}: dataset unavailable ({type(e).__name__}); using built-in fallback text", flush=True)
        return _FALLBACK.get(lang, _FALLBACK["en"]) * max(1, n_chars // 60)


def make_calib_fn(tok, cfg, langs):
    def fn(which):
        n, L = cfg["gptq_nsamples"], cfg["gptq_seqlen"]
        use = ["en"] if which == "en" else list(dict.fromkeys(["en"] + list(langs)))
        per = max(1, n // len(use))
        g = torch.Generator().manual_seed(cfg["seed"])
        out = []
        for lang in use:
            ids = tok(calibration_text(lang, per * L * 6), return_tensors="pt",
                      add_special_tokens=False)["input_ids"][0]
            for _ in range(per):
                s = int(torch.randint(0, max(1, len(ids) - L), (1,), generator=g))
                chunk = ids[s:s + L - 1]
                if tok.bos_token_id is not None:
                    chunk = torch.cat([torch.tensor([tok.bos_token_id]), chunk])
                out.append(chunk)
        m = min(len(c) for c in out)
        return [torch.stack([c[:m] for c in out[i:i + 8]]) for i in range(0, len(out), 8)]
    return fn
''',
# ============================== mlfrag/patching.py ==============================
'mlfrag/patching.py': r'''"""Activation patching: reference (full-precision) activations -> quantized run, one module at a time.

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
''',
# ============================== mlfrag/quant.py ==============================
'mlfrag/quant.py': r'''"""Simulated weight-only quantization on HuggingFace decoder layers (quantize -> dequantize in place).

Only the linear projections inside decoder layers are quantized (q/k/v/o, gate/up/down); embeddings,
the unembedding and norms stay in full precision (standard weight-only practice). The quantizers act on the
``nn.Linear`` layout ``[out_features, in_features]`` with groups along the input dim, like GPTQ / bitsandbytes.
Simulation isolates weight rounding from kernel numerics and keeps every hook working; the write-up must say
that real INT kernels can add further (activation/accumulation) error.
"""
from __future__ import annotations

import hashlib

import torch

NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0])


# ------------------------------------------------------------------ elementary quantizers ([out, in], fp32)
def _grid(bits):
    qmax = 2 ** (bits - 1) - 1
    return -qmax - 1, qmax


def quant_sym(x, scale, bits):
    lo, hi = _grid(bits)
    return torch.clamp(torch.round(x / scale), lo, hi) * scale


def sym_scale(x, bits):
    _, hi = _grid(bits)
    return (x.abs().amax(dim=-1, keepdim=True) / hi).clamp(min=1e-10)


def rtn(L, bits, group=128):
    """Round-to-nearest, symmetric absmax, per output channel (group<=0) or per group of input columns."""
    out_f, in_f = L.shape
    if group is None or group <= 0 or group >= in_f:
        return quant_sym(L, sym_scale(L, bits), bits)
    pad = (-in_f) % group
    Lp = torch.nn.functional.pad(L, (0, pad)) if pad else L
    G = Lp.reshape(out_f, -1, group)
    return quant_sym(G, sym_scale(G, bits), bits).reshape(out_f, -1)[:, :in_f]


def nf4(L, blocksize=64):
    """bitsandbytes-style NF4 (no double quant): row-major blocks of 64, absmax, nearest code."""
    flat = L.reshape(-1)
    n = flat.numel()
    pad = (-n) % blocksize
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    B = flat.reshape(-1, blocksize)
    absmax = B.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    code = NF4_CODE.to(L.device, L.dtype)
    idx = torch.bucketize(B / absmax, (code[1:] + code[:-1]) / 2)
    return (code[idx] * absmax).reshape(-1)[:n].reshape(L.shape)


def gauss_like(L, ref_err_norm, seed, name):
    """Unstructured control: W + N(0, s^2) with ||noise||_F equal to the reference quantization error norm."""
    h = int(hashlib.md5(f"{seed}:{name}".encode()).hexdigest()[:8], 16)
    g = torch.Generator(device="cpu").manual_seed(h)
    noise = torch.randn(L.shape, generator=g, dtype=torch.float32).to(L.device)
    return L + noise * (ref_err_norm / noise.norm().clamp(min=1e-12))


def gptq(L, H, bits, group=128, damp=0.01, blocksize=128):
    """GPTQ (Frantar et al. 2022) on the same symmetric grid as ``rtn``; H = sum x x^T of the layer input."""
    W = L.clone().float()
    H = H.clone().float()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    d = damp * torch.mean(torch.diag(H))
    eye = torch.eye(cols, device=H.device)
    for attempt in range(5):
        try:
            Hinv = torch.linalg.cholesky(H + d * (10 ** attempt) * eye)
            Hinv = torch.cholesky_inverse(Hinv)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except Exception:
            continue
    else:
        return rtn(L, bits, group)
    Q = torch.zeros_like(W)
    per_channel = group is None or group <= 0 or group >= cols
    scale = sym_scale(W, bits) if per_channel else None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if not per_channel and col % group == 0:
                g_end = min(col + group, cols)
                cur = torch.cat([W1[:, i:], W[:, i2:g_end]], dim=1) if g_end > i2 else W1[:, i:i + (g_end - col)]
                scale = sym_scale(cur, bits)
            w = W1[:, i]
            q = quant_sym(w.unsqueeze(1), scale, bits).squeeze(1)
            Q1[:, i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


# ------------------------------------------------------------------ model-level helpers
def decoder_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise AttributeError("cannot find decoder layers")


def quantizable_linears(model) -> dict:
    """name -> dict(layer, component, module) for every nn.Linear inside a decoder layer."""
    out = {}
    for li, layer in enumerate(decoder_layers(model)):
        for name, mod in layer.named_modules():
            if isinstance(mod, torch.nn.Linear):
                comp = "attn" if ("attn" in name or "attention" in name) else "mlp"
                out[f"layers.{li}.{name}"] = dict(layer=li, component=comp, module=mod, short=name)
    return out


def in_scope(info, spec):
    if spec.get("scope", "all") not in ("all", info["component"]):
        return False
    kl = spec.get("keep_layers")
    if kl and kl[0] <= info["layer"] <= kl[1]:
        return False
    return True


class WeightBank:
    """Holds the reference weights on CPU and writes any variant into the live model."""

    def __init__(self, model):
        self.model = model
        self.lin = quantizable_linears(model)
        self.ref = {k: v["module"].weight.detach().to("cpu", copy=True) for k, v in self.lin.items()}
        self.current = "base"

    @torch.no_grad()
    def restore(self):
        for k, v in self.lin.items():
            v["module"].weight.copy_(self.ref[k].to(v["module"].weight.device))
        self.current = "base"

    @torch.no_grad()
    def apply(self, spec: dict, calib_fn=None, log=print):
        """Write variant ``spec`` (see config.V) into the model, starting from the reference weights."""
        self.restore()
        kind = spec["kind"]
        if kind == "base":
            return
        if kind == "gptq":   # computed in place (not cached: a cache would cost one model copy of RAM)
            self._run_gptq(spec, calib_fn, log)
            self.current = spec["name"]
            return
        for k, info in self.lin.items():
            if not in_scope(info, spec):
                continue
            m = info["module"]
            W = m.weight.detach().float()
            if kind == "rtn":
                Q = rtn(W, spec["bits"], spec["group"])
            elif kind == "nf4":
                Q = nf4(W, spec["group"])
            elif kind == "gauss":
                err = (rtn(W, spec["bits"], 128) - W).norm()
                Q = gauss_like(W, err, spec["seed"], k)
            else:
                raise ValueError(kind)
            m.weight.copy_(Q.to(m.weight.dtype))
        self.current = spec["name"]

    @torch.no_grad()
    def _run_gptq(self, spec, calib_fn, log):
        """Sequential GPTQ: layer i is calibrated on inputs produced by the already-quantized layers < i."""
        assert calib_fn is not None, "GPTQ needs calibration batches"
        batches = calib_fn(spec.get("calib", "en"))
        layers = decoder_layers(self.model)
        dev = next(self.model.parameters()).device

        class _Stop(Exception):
            pass

        for li, layer in enumerate(layers):
            names = [k for k, v in self.lin.items() if v["layer"] == li and in_scope(v, spec)]
            if not names:
                continue
            H = {}
            hooks = []

            def mk(k):
                def hook(mod, inp, out):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                    H[k] = H.get(k, 0) + x.t() @ x
                return hook

            for k in names:
                hooks.append(self.lin[k]["module"].register_forward_hook(mk(k)))

            def stop(mod, inp, out):
                raise _Stop()

            hooks.append(layer.register_forward_hook(stop))
            try:
                for b in batches:
                    try:
                        self.model(input_ids=b.to(dev))
                    except _Stop:
                        pass
            finally:
                for h in hooks:
                    h.remove()
            for k in names:
                m = self.lin[k]["module"]
                Q = gptq(m.weight.detach().float(), H[k], spec["bits"], spec["group"], damp=spec.get("damp", 0.01))
                m.weight.copy_(Q.to(m.weight.dtype))       # sequential: later layers see quantized inputs
            if (li + 1) % 5 == 0 or li + 1 == len(layers):
                log(f"[gptq:{spec['name']}] layer {li + 1}/{len(layers)} done")
''',
# ============================== mlfrag/run.py ==============================
'mlfrag/run.py': r'''"""Orchestrator.   python -m mlfrag.run --preset course --out runs/course  [--overrides '{"n_per_pair": 30}']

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
''',
# ============================== mlfrag/stats.py ==============================
'mlfrag/stats.py': r'''"""Statistics: concept-clustered bootstrap, paired sign-flip permutation, Holm, OLS with cluster-robust SEs.

The resampling unit is the *concept* (a meaning shared by all languages), never the prompt: prompts of the
same concept are correlated, and language comparisons are paired within concepts.
"""
from __future__ import annotations

import numpy as np


def cluster_mean_ci(values, clusters, n_boot=2000, seed=0, alpha=0.05):
    """Mean of ``values`` with a percentile CI from resampling clusters (concepts) with replacement."""
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    uniq, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(1) / np.maximum(cnts[draws].sum(1), 1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi), int(len(uniq))


def paired_concept_diff(a_vals, a_conc, b_vals, b_conc, n_boot=2000, n_perm=5000, seed=0):
    """Mean over shared concepts of (mean_a(concept) - mean_b(concept)); bootstrap CI and two-sided sign-flip
    permutation p-value (null: no systematic difference within concepts)."""
    def per_concept(v, c):
        d = {}
        for x, k in zip(v, c):
            if np.isfinite(x):
                d.setdefault(k, []).append(x)
        return {k: float(np.mean(x)) for k, x in d.items()}
    A, B = per_concept(a_vals, a_conc), per_concept(b_vals, b_conc)
    keys = sorted(set(A) & set(B))
    if len(keys) < 3:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=len(keys))
    d = np.array([A[k] - B[k] for k in keys])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(1))
    p = (1 + (null >= abs(d.mean()) - 1e-15).sum()) / (n_perm + 1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), p=float(p), n=len(keys))


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def ols_cluster(df, formula, cluster):
    """OLS with concept-clustered SEs (statsmodels). Returns the fitted result, or None if unavailable."""
    try:
        import statsmodels.formula.api as smf
    except Exception:
        return None
    d = df.dropna(subset=[cluster])
    groups = d[cluster].astype("category").cat.codes
    try:
        return smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": groups})
    except Exception:
        return smf.ols(formula, data=d).fit()


def ratio_of_means_ci(num, den, clusters, n_boot=2000, seed=0):
    """sum(num)/sum(den) with concept-cluster bootstrap CI (robust normalised recovery)."""
    num, den, c = np.asarray(num, float), np.asarray(den, float), np.asarray(clusters)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den, c = num[ok], den[ok], c[ok]
    if len(num) == 0 or den.sum() == 0:
        return np.nan, np.nan, np.nan
    uniq, inv = np.unique(c, return_inverse=True)
    sn, sd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sn[draws].sum(1) / np.where(sd[draws].sum(1) == 0, np.nan, sd[draws].sum(1))
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return float(num.sum() / den.sum()), float(lo), float(hi)
''',
# ============================== tests/test_units.py ==============================
'tests/test_units.py': r'''"""Unit tests (CPU; tiny random models; only the ~1 MB tiny-Qwen2 tokenizer is downloaded/cached).

    python -m pytest tests -q
"""
import os
import sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mlfrag import config as C  # noqa: E402
from mlfrag import data as D  # noqa: E402
from mlfrag import quant as Q  # noqa: E402
from mlfrag import stats as S  # noqa: E402


# ------------------------------------------------------------------ quantizers
def test_rtn_grid_and_error():
    torch.manual_seed(0)
    W = torch.randn(32, 256)
    for bits in (8, 4, 3):
        Wq = Q.rtn(W, bits, 128)
        G = Wq.reshape(32, 2, 128)
        for r in range(32):
            for g in range(2):
                assert len(torch.unique(G[r, g])) <= 2 ** bits
    e8, e4, e3 = [(Q.rtn(W, b, 128) - W).norm() for b in (8, 4, 3)]
    assert e8 < e4 < e3
    assert (Q.rtn(W, 4, 128) - W).norm() <= (Q.rtn(W, 4, -1) - W).norm()   # groups help


def test_nf4_values_on_code():
    torch.manual_seed(0)
    W = torch.randn(4, 64)
    Wq = Q.nf4(W, 64)
    for r in range(4):
        s = W[r].abs().max()
        normed = (Wq[r] / s).unsqueeze(1)
        assert torch.min((normed - Q.NF4_CODE.unsqueeze(0)).abs(), dim=1).values.max() < 1e-5


def test_gauss_matches_norm():
    W = torch.randn(16, 128)
    err = (Q.rtn(W, 4, 128) - W).norm()
    G = Q.gauss_like(W, err, 0, "x")
    assert torch.isclose((G - W).norm(), err, rtol=1e-4)
    assert torch.equal(G, Q.gauss_like(W, err, 0, "x"))          # deterministic
    assert not torch.equal(G, Q.gauss_like(W, err, 1, "x"))


def test_gptq_beats_rtn_on_its_objective():
    torch.manual_seed(0)
    W = torch.randn(32, 128)
    X = torch.randn(512, 128) @ torch.randn(128, 128) * 0.3      # correlated inputs
    H = X.t() @ X
    for bits in (4, 3):
        qr, qg = Q.rtn(W, bits, 64), Q.gptq(W, H, bits, 64)
        obj = lambda Wq: ((X @ (Wq - W).t()) ** 2).sum()  # noqa: E731
        assert obj(qg) < obj(qr)


# ------------------------------------------------------------------ data / config
def test_prompts_balanced_and_matched():
    items = D.build_prompts(["en", "fr", "zh"], ["translate", "antonym", "repeat"], n_per_pair=5, templates=(0, 1))
    tr = [i for i in items if i["task"] == "translate"]
    assert len(tr) == 3 * 2 * 5 * 2
    assert all(i["src"] != i["tgt"] for i in tr)
    rp = [i for i in items if i["task"] == "repeat"]
    assert all(i["src"] == i["tgt"] and i["src_word"] == i["answers"][0] for i in rp)
    # same concept sample for both templates
    c0 = sorted(i["concept"] for i in tr if i["template"] == 0)
    c1 = sorted(i["concept"] for i in tr if i["template"] == 1)
    assert c0 == c1
    assert len({i["id"] for i in items}) == len(items)
    for row in D.NOUNS + D.ANTONYMS:
        assert set(row) == set(D.LANGS)


def test_variants_of():
    assert "दरवाजा" in D.variants_of("दरवाज़ा", "hi")
    assert "ребенок" in D.variants_of("ребёнок", "ru")
    assert D.variants_of("fleur", "fr")[:2] == ["fleur", "Fleur"]


def test_variant_registry_and_expand():
    reg = C.variant_registry(26)
    names = C.expand_variants(["base", "int4_keep*", "int4"], 26)
    assert names[0] == "base" and "int4" in names and sum(n.startswith("int4_keep") for n in names) == 4
    bands = [reg[n]["keep_layers"] for n in names if n.startswith("int4_keep")]
    assert bands[0][0] == 0 and bands[-1][1] == 25


# ------------------------------------------------------------------ stats
def test_stats():
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 1.0, 400)
    c = np.repeat(np.arange(100), 4)
    m, lo, hi, n = S.cluster_mean_ci(v, c)
    assert lo < m < hi and n == 100 and lo < 1.0 < hi
    a = rng.normal(0, 1, 50)
    r = S.paired_concept_diff(a - 1.0, np.arange(50), a, np.arange(50))
    assert abs(r["diff"] + 1.0) < 1e-9 and r["p"] < 0.01
    r = S.paired_concept_diff(a, np.arange(50), a, np.arange(50))
    assert r["p"] > 0.5
    p = S.holm([0.01, 0.04, 0.03, np.nan])
    assert np.isnan(p[3]) and p[0] == pytest.approx(0.03) and p[1] >= p[2]


# ------------------------------------------------------------------ model-level (tiny random Gemma-2 / Llama)
@pytest.fixture(scope="module", params=["__tiny_gemma2__", "__tiny_llama__"])
def tiny(request):
    from mlfrag import modeling as Mo
    cfg = C.make_config("cpu_smoke", {"model": request.param})
    model, tok, device, dtype = Mo.load(cfg)
    return model, tok, device


def _enc_items(tok, n=6):
    from mlfrag import modeling as Mo
    items = D.build_prompts(["en", "fr", "zh"], ["translate"], n_per_pair=1)[:n]
    return [Mo.encode_item(tok, it) for it in items]


def test_encode_items(tiny):
    model, tok, _ = tiny
    for it in _enc_items(tok):
        assert it["tgt_ids"] and it["input_ids"]
        assert it["en_ids"]


def test_lens_last_layer_equals_model_output(tiny):
    from mlfrag import modeling as Mo
    model, tok, device = tiny
    items = _enc_items(tok)
    for _, chunk, enc in Mo.batches(items, 3, tok.pad_token_id, device):
        with Mo.Capture(model, ("resid",), last_only=True) as cap:
            logits = model(**enc).logits[:, -1, :]
        lp_model = torch.log_softmax(logits.float(), -1)
        lp_lens = Mo.lens_logprobs(model, cap.store[("resid", Mo.n_layers(model) - 1)])
        assert torch.allclose(lp_model, lp_lens, atol=1e-4)


def test_left_padding_invariance(tiny):
    from mlfrag import modeling as Mo
    model, tok, device = tiny
    items = _enc_items(tok)
    single = []
    for it in items:
        for _, _, enc in Mo.batches([it], 1, tok.pad_token_id, device):
            single.append(model(**enc).logits[0, -1])
    for i0, chunk, enc in Mo.batches(items, len(items), tok.pad_token_id, device):
        batched = model(**enc).logits[:, -1]
    for j in range(len(items)):
        assert torch.allclose(single[j], batched[j], atol=1e-3)


def test_weightbank_roundtrip_and_keep(tiny):
    model, tok, _ = tiny
    bank = Q.WeightBank(model)
    reg = C.variant_registry(4)
    k0 = next(iter(bank.lin))
    w_ref = bank.lin[k0]["module"].weight.detach().clone()
    bank.apply(reg["int4"])
    assert not torch.equal(bank.lin[k0]["module"].weight, w_ref)
    bank.restore()
    assert torch.equal(bank.lin[k0]["module"].weight, w_ref)
    bank.apply(reg["int4_keep0-0"])
    for k, info in bank.lin.items():
        same = torch.equal(info["module"].weight.cpu(), bank.ref[k])
        assert same == (info["layer"] == 0)
    bank.apply(reg["int4_attn"])
    for k, info in bank.lin.items():
        assert torch.equal(info["module"].weight.cpu(), bank.ref[k]) == (info["component"] == "mlp")
    bank.restore()


def test_patching_full_restore(tiny):
    from mlfrag import patching as P
    model, tok, device = tiny
    items = _enc_items(tok)
    bank = Q.WeightBank(model)
    spec = C.variant_registry(4)["int3"]
    res = P.run(model, tok, bank, spec, items, device, 3, kinds=("resid", "attn", "mlp"), log=lambda *a: None)
    assert np.allclose(res["m_resid"][:, -1], res["m_ref"], atol=1e-4)    # restoring the final residual = reference
    assert not np.allclose(res["m_q"], res["m_ref"], atol=1e-6)            # INT3 actually changed something
    assert torch.equal(bank.lin[next(iter(bank.lin))]["module"].weight.cpu(), bank.ref[next(iter(bank.lin))])
''',
}
for rel, content in FILES.items():
    path = os.path.join(SRC, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
print(f"wrote {len(FILES)} files to {SRC}")
sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv", check=False)
import torch
assert torch.cuda.is_available(), "No GPU: set Accelerator = GPU in the notebook settings."
print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0), "| bf16 native:",
      torch.cuda.get_device_capability()[0] >= 8)
assert stream([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-x"]) == 0, "unit tests failed"

if RESUME_FROM and os.path.exists(RESUME_FROM) and not os.path.exists(OUT):
    shutil.copytree(RESUME_FROM, OUT)
    print("resumed from", RESUME_FROM)


def failures(out):
    lf = os.path.join(out, "logs", "run.log")
    return [l for l in open(lf, errors="replace")] if os.path.exists(lf) else []


# ---------------------------------------------------------------- 4. smoke
if RUN_SMOKE_FIRST and PRESET != "kaggle_smoke" and not os.path.exists(os.path.join(OUT, "config.json")):
    ts = time.time()
    code = stream([sys.executable, "-m", "mlfrag.run", "--preset", "kaggle_smoke", "--out", SMOKE_OUT,
                   "--overrides", json.dumps({k: v for k, v in OVERRIDES.items() if k in ("model", "dtype")})])
    bad = [l for l in failures(SMOKE_OUT) if "FAILED" in l]
    print(f"\nSMOKE finished in {(time.time() - ts) / 60:.1f} min, exit={code}, failures={len(bad)}")
    assert os.path.exists(os.path.join(SMOKE_OUT, "results", "report.md")), "smoke run produced no report; read the log above"

# ---------------------------------------------------------------- 5. main run
hours_left = SESSION_HOURS - (time.time() - T0) / 3600 - 0.4
code = stream([sys.executable, "-m", "mlfrag.run", "--preset", PRESET, "--out", OUT,
               "--overrides", json.dumps(OVERRIDES), "--hours", f"{max(0.3, hours_left):.2f}"])
print(f"\nMAIN exit={code}; FAILED lines: {[l.strip()[:120] for l in failures(OUT) if 'FAILED' in l]}")
if not glob.glob(os.path.join(OUT, "results", "report.md")):
    stream([sys.executable, "-m", "mlfrag.run", "--preset", PRESET, "--out", OUT, "--stages", "analysis"])

# ---------------------------------------------------------------- 6. show + zip
from IPython.display import Image, Markdown, display
rep = os.path.join(OUT, "results", "report.md")
if os.path.exists(rep):
    display(Markdown(open(rep, encoding="utf-8").read().split("## Appendix")[0]))
for png in sorted(glob.glob(os.path.join(OUT, "results", "figs", "*.png"))):
    display(Image(filename=png))
zip_base = "/kaggle/working/mlf_results"
tmp = "/kaggle/working/_mlf_zip"
shutil.rmtree(tmp, ignore_errors=True)
for sub in ("results", "logs", "timing"):
    if os.path.exists(os.path.join(OUT, sub)):
        shutil.copytree(os.path.join(OUT, sub), os.path.join(tmp, sub))
for f in ("config.json", "items.jsonl"):
    if os.path.exists(os.path.join(OUT, f)):
        shutil.copy(os.path.join(OUT, f), tmp)
shutil.make_archive(zip_base, "zip", tmp)
shutil.rmtree(tmp, ignore_errors=True)
print(f"\nDone in {(time.time() - T0) / 3600:.2f} h. Download {zip_base}.zip. Raw arrays stay in {OUT} "
      "(save the notebook version as a dataset to resume or re-analyse).")
