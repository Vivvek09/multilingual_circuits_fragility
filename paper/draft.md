# Where Does Quantization Break Multilingual Computation? Localizing Language-Specific Damage in Gemma-2-2B

*DSC291 project draft. Sections marked **[RESULT]** are filled from `results/report.md` after the Kaggle run.*

## Abstract

Weight quantization makes small LLMs deployable on-device, and prior work reports that it hurts non-English
languages more. We ask *where* that extra damage is carried and whether it is a property of language at all. We
use Gemma-2-2B, 4 languages (en, fr, hi, zh) and matched concepts across word translation (all ordered language
pairs), antonyms and a copy control. We compare INT8/6/4/3, NF4 and GPTQ variants against the full-precision model.
We measure (i) per-language damage on items the reference answers correctly, (ii) whether it survives tokenization
covariates, a copy-task control and matched-norm Gaussian noise, (iii) its localization via the logit lens,
activation patching and keep-band precision ablations. **[RESULT: one sentence per finding.]**

## 1. Introduction

- Motivation: multilingual on-device assistants run 4-bit models. If quantization degrades some languages more,
  it is both a fairness problem and an efficiency problem.
- Known: Marchisio et al. (2024) show that quantization harms non-Latin scripts most, and that automatic metrics
  understate it. Wendler et al. (2024) find English-like latent representations in Llama-2's middle layers.
- Gap: no work localizes the multilingual quantization gap inside the network, or separates it from
  tokenization (a recent confidence-stopping study attributes most of a Bangla–English compute gap to
  within-word surprisal, arXiv 2611.00983).
- Contributions:
  1. a concept-matched, input × output-language design that separates input routing from output realization;
  2. three controls against the "it's just tokenization or noise" explanation;
  3. causal localization via patching and keep-band ablations;
  4. a bridge to early exit: does quantization change the English-calibrated exit tax?

## 2. Background and related work

- Multilingual quantization: Marchisio et al. 2024 (arXiv 2407.03211); the multilingual quantization-tax line of work.
- Latent language and the logit lens: Wendler et al. 2024 (2402.10588); nostalgebraist 2020; tuned lens, Belrose
  et al. 2023 (2303.08112); Qian & Scherrer 2026 (2611.12538): English default → content → late
  target-language resolution.
- Early exit and confidence stopping: Kaplan 2026 (2609.14144); Wei et al. 2026 (2603.23701); arXiv 2611.00983.
- Quantizers: GPTQ (Frantar et al. 2022), NF4 (Dettmers et al. 2023).
- Activation patching: Meng et al. 2022; Heimersheim & Nanda 2024.

## 3. Method

**Data.**
- 137 noun concepts and 40 antonym pairs in en/fr/de/es/ru/hi/zh/ja; this study uses en/fr/hi/zh.
- Spelling alternates are accepted.
- Ambiguous entries are flagged.
- Native-speaker spot check: **[who / how many]**.

**Tasks.**
- `translate`: 4-shot "`Lang_s: w - Lang_t:`" over all 12 ordered pairs.
- `antonym`: 4-shot monolingual.
- `repeat`: copy control.
- Two prompt templates throughout.

**Scoring.**
- The first answer token, as a log-sum over the first tokens of every accepted spelling. The answer follows a
  space, or no space if the space would split a UTF-8 character.
- Items whose answer first token equals the English word's first token are excluded from lens analyses.

**Variants.**
- RTN symmetric absmax INT8 (per channel), INT6/INT4/INT3 (group 128), INT4 per channel, and NF4.
- Sequential GPTQ-4 with English or multilingual Wikipedia calibration.
- Gaussian noise with the per-matrix Frobenius norm of the INT4 error (3 seeds).
- INT4 restricted to attention or to the MLP.
- INT4 with one quarter of the layers kept in full precision.
- All quantization is simulated (quantize, then dequantize) on decoder-layer linear weights.

**Metrics.**
- Δlog p(answer) and flip rate on reference-correct items. This is the primary metric, and it avoids floor effects.
- Accuracy.
- KL(ref‖q) on the reference's top-512 tokens plus a tail bucket.

**Logit lens.**
- B_l = log p_l(en word) − log p_l(target word), with Gemma's final soft-cap applied. At the last layer the lens
  equals the model output (verified by a unit test).
- Resolution layer L_res: the first layer from which the lens top-1 stays the answer.

**Patching.**
- For 40 reference-correct items per (task, output language) cell, we replace one module's output at all
  positions with the reference's: the residual stream after layer l, or the attention or MLP output of layer l.
- Normalized recovery R = Σ(m_patch − m_q) / Σ(m_ref − m_q), computed over items with m_ref − m_q > 0.1 nats.

**Statistics.**
- 95% CIs come from a concept-cluster bootstrap.
- Language comparisons are paired by concept, with sign-flip permutation p-values and Holm correction.
- H2a uses OLS with concept-clustered SEs.

## 4. Results **[RESULT]**

**4.1 Is there a language-specific quantization gap? (H1; F1, H1 table)**
- Report Δlog p(lang) − Δlog p(en) for INT4 per language and task, with CIs.
- Report the dose–response INT8 → INT6 → INT4 → INT3.
- Report RTN vs GPTQ, and GPTQ calibrated on English vs multilingual text.

**4.2 Is it language, tokenization or noise? (H2; F5, controls table)**
- Input vs output coefficients, with and without covariates.
- The gap on translate vs repeat.
- INT4 vs Gaussian noise of matched norm.

**4.3 Where is it carried? (F2–F4, F6)**
- B_l curves, reference vs INT4. Does INT4 strengthen or prolong the English pivot for non-English targets?
- L_res shifts.
- Patching: the layer of half recovery (residual); the centre of mass of attention vs MLP recovery per language.
- Keep-band: which quarter, kept at full precision, recovers most of the loss for each language.

**4.4 Bridge: early exit (F7)**
- English-calibrated θ: the per-language tax, for the reference vs INT4.

## 5. Discussion

- How to read the results: if the damage concentrates in late layers and in output-language realization, then
  language-aware mixed precision (keep the late layers at higher precision) is the natural mitigation. Test this
  against random and magnitude allocations at equal memory (future work).
- If H2 fails: the "multilingual tax" is a tokenization tax, and the mitigation should target the tokenizer,
  not precision.

## 6. Limitations

- Simulated, weight-only quantization.
- One model.
- Four languages.
- Single-token lexical tasks.
- The logit lens is observational.
- Patching localizes where damage is carried, not its cause.
- A hand-drafted concept list.

## Appendix

- Full regression table.
- Per-template results.
- Flagged-item ablation.
- Compute and runtime.
