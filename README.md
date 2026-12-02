# Where Does Quantization Break Multilingual Computation?

**Question.** When a small multilingual LLM (Gemma-2-2B) is weight-quantized, does it lose more on non-English
output than on English output? If so, *where* in the network is the extra damage carried? And is it really about
language, rather than tokenization or generic numerical noise?

Marchisio et al. (2024) already showed that quantization hurts non-English text more. This project does not try
to rediscover that. Its contribution is the **mechanism**: localization by logit lens, activation patching and
weight-space "keep-band" ablations, plus controls that separate a language effect from tokenization and noise.

This project was chosen by an LLM-council review of two candidate projects (early-exit tax vs quantization
fragility). The council chose this one and cut its scope to what is feasible in 12 days on Kaggle. The early-exit
idea survives as a cheap extra analysis that reuses the same per-layer cache (section 5 of the report).

## Hypotheses (fixed before any Gemma result)

| | Claim | Test | Refuted if |
|---|---|---|---|
| **H1** | On items the full-precision model answers correctly, INT4 lowers log p(answer) more when the **output** language is not English. | Per language: mean Δlog p(lang) − Δlog p(en), paired by concept. 95% concept-bootstrap CI, sign-flip permutation p, Holm correction over languages. | Every CI covers 0, or the effect has the wrong sign. |
| **H2a** | The output-language effect survives tokenization controls. | Translate task: OLS `Δlogp ~ C(src) + C(tgt) + answer tokens + chars/token + source tokens + prompt length + baseline log p + whitespace-token + template`, concept-clustered SEs. Compare with the same model without controls. | The tgt coefficients vanish or change sign once the controls are added (agrees with arXiv 2611.00983). |
| **H2b** | It is not just copying a non-English token. | Language gap on `translate` minus the gap on the `repeat` (copy) task, paired by concept. | No difference. |
| **H2c** | It is caused by structured rounding, not by error of that size. | Gap under INT4 vs. gap under Gaussian noise with the same per-matrix error norm (3 seeds). | Gaussian noise produces the same gap. |

The following are descriptive, reported with CIs:
- the English-pivot readout B_l = log p_l(English word) − log p_l(target word), and its shift under INT4;
- the resolution layer;
- patching recovery curves (residual, attention-only and MLP-only, per layer);
- keep-band recovery (INT4 everywhere except one quarter of the layers);
- the early-exit tax.

**A null result is a result.** "No language-specific damage beyond tokenization" is reportable, because every
control is in place to support it.

## Design

| Piece | Choice and reason |
|---|---|
| Model | `google/gemma-2-2b` (26 layers). Run in fp32 on T4/P100 (no native bf16; fp16 overflows Gemma-2), with eager attention for soft-capping. The reference model is the full-precision checkpoint. |
| Languages | Core: en, fr, hi, zh (Latin, Devanagari, Han). The `full` preset adds de, es, ru, ja. |
| Tasks | `translate`: few-shot word translation, Wendler style, over **all ordered language pairs**, so input language and output language vary independently. `antonym`: monolingual few-shot. `repeat`: copy control. |
| Data | 137 noun concepts and 40 antonym pairs in 8 languages ([mlfrag/data.py](mlfrag/data.py)), with spelling alternates (nukta, ё, kana/kanji, capitalization), 2 prompt templates, and flags for ambiguous entries. **Not yet reviewed by native speakers.** Do this before submission. |
| Scoring | First answer token. Answers are attached after a space; if that yields a partial UTF-8 byte token, they are attached without the space, and still-ambiguous items are excluded. Items whose English and target first tokens coincide (e.g. fr *table*) are excluded from B_l. Items where the answer token equals the source token are excluded from H2a. |
| Variants | INT8, INT6, INT4 (g128 and per-channel), INT3, NF4 (RTN symmetric absmax); sequential GPTQ-4 with **English vs multilingual** calibration; 3 Gaussian matched-norm seeds; INT4 attention-only and MLP-only; INT4 with each layer quarter kept in full precision. All are simulated (quantize, then dequantize). |
| Metrics | Primary: Δlog p(answer) and flip rate **on items the reference answers correctly**. This avoids the floor effect of low-baseline languages. Also accuracy and KL(ref‖q) on the reference's top-512 tokens plus a tail bucket. |
| Statistics | Resampling unit = concept. Paired by concept across languages; Holm over languages within each (variant, task). |

## Run it

```bash
# local (CPU) — unit tests + tiny-model smoke run, no large download
pip install torch transformers pandas numpy scipy statsmodels matplotlib pytest datasets
USE_TF=0 python -m pytest tests -q
USE_TF=0 python -m mlfrag.run --preset cpu_smoke --out runs/smoke
# local pilot on a real small multilingual model (Qwen2.5-0.5B, ~2 GB RAM, ~1 h CPU)
USE_TF=0 python -m mlfrag.run --preset cpu_pilot --out runs/pilot

# Kaggle (the real run): build the one-cell notebook, paste it into a GPU notebook, add secret HF_TOKEN
python build_kaggle_cell.py         # -> kaggle/kaggle_cell.py
```

Outputs go to `<out>/results/`:
- `report.md`: all tables, hypothesis verdicts, sanity checks and figures;
- `summary.json`;
- `tables/*.csv`;
- `figs/F1..F7`.

Each stage is resumable, so rerunning skips finished variants. `--stages analysis` re-analyses without a GPU.

## Layout

```
mlfrag/
  data.py       concept table (8 languages), prompt templates, spelling alternates
  config.py     presets (cpu_smoke, cpu_pilot, kaggle_smoke, course, full, qwen3, llama) + variant registry
  quant.py      RTN / NF4 / Gaussian-matched / sequential GPTQ, WeightBank (exact restore, keep-bands, scopes)
  modeling.py   loading (fp32 on T4, eager attention), answer-token resolution, logit lens, capture/patch hooks
  evaluate.py   one lens pass per variant: per-layer log p(target), log p(English), confidence, argmax, KL
  patching.py   reference -> quantized activation patching (residual, attention, MLP; every layer)
  stats.py      concept-cluster bootstrap, paired sign-flip permutation, Holm, clustered OLS
  analysis.py   H1/H2 tests, lens curves, patching summaries, keep-band table, early-exit bridge, figures, report
  run.py        resumable orchestrator
tests/test_units.py   18 CPU tests (incl. lens == model output, padding invariance, full-restore patching)
kaggle/cell_template.py + build_kaggle_cell.py -> kaggle/kaggle_cell.py
```

## Compute (Gemma-2-2B, fp32, one T4)

| Stage | Approximate cost |
|---|---|
| Behaviour + lens | ~5k prompts (course preset: 12 translation pairs × 137 concepts × 2 templates, plus repeat and antonym) × 19 variants. About 6 min per variant, ~2 h in total. |
| GPTQ | a few minutes per variant |
| Patching | ~320 items × (1 + 3 × 26) forward passes, ~30 min |

These are estimates, ~3 h in total. The whole course preset is designed to fit one ~11 h Kaggle session. The notebook runs the smoke preset first and
prints the timings. If the budget is tight, pass `OVERRIDES={"templates": [0]}` or drop variants. The run stops
starting new variants near the time limit and resumes with `RESUME_FROM`.

## Plan to Dec 12

| Date | Work |
|---|---|
| Dec 1 | Native-speaker spot check of 50 concepts (hi, zh at minimum); fix `data.py`; set `drop_flagged` if needed. Kaggle `kaggle_smoke` run. |
| Dec 2 | **Go/no-go:** the `course` run (behaviour stage first). Check the H1 table. If there is no gap even at INT3/INT4, the paper becomes "where fragility does and does not live". |
| Dec 3–5 | Patching and the full course run; re-analysis; inspect B_l (is the English pivot visible in Gemma's lens?). |
| Dec 6 | **Start writing.** Figures F1 (H1), F2 (B_l), F4 (patching), F5 (H2a). |
| Dec 7–9 | Robustness: GPTQ-en vs GPTQ-ml, templates, drop flagged items. Optional: `qwen3` preset as a second model. |
| Dec 10–12 | Write-up, limitations, submit. |

**Stretch (NAACL SRW, Jan 11):** 8 languages (`full`), a second and third model, mechanism-guided mixed precision
(keep the most language-critical band at higher precision vs magnitude or random allocation at equal memory), and
real INT kernels.

## Limitations to state in the write-up

- Quantization is simulated (weights only). Real kernels add activation and accumulation error.
- The logit lens is observational. A positive B_l does not prove the model "translates through English".
- Patching shows where damage is **carried**, not why it **arises**.
- Single-token answers: first-token scoring differs in granularity across scripts. This is why the tokenization
  covariates and the copy control are in place.
- The vocabulary is basic concrete nouns and adjectives, drafted by hand and not yet native-verified.
- Possible contamination is irrelevant here (no benchmark is used), but the word lists are common.
