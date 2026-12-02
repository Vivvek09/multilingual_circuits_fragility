# Results summary — Gemma-2-2B `course` run (Kaggle T4, fp32, 2026-12-02)

5,024 prompts · 217 concepts (137 nouns + 80 antonym directions) · output languages en/fr/hi/zh · 18 variants ·
patching on 240 items · 207 min. Full report: [gemma2_2b_course/report.md](gemma2_2b_course/report.md).

**Sanity checks: all pass.**
- The lens top-1 at the last layer equals rank 0.
- Restoring the full residual stream reproduces the reference exactly (max diff 0.0).
- An English pivot is visible for all three non-English targets.

## Accuracy

| Variant | Top-1 acc | Mean KL(ref‖q) |
|---|---|---|
| Reference | 0.913 | 0 |
| INT8 / INT6 | 0.912 / 0.912 | 0.0005 / 0.003 |
| INT4 RTN g128 | 0.894 | 0.068 |
| NF4 | 0.895 | 0.034 |
| GPTQ-4 (en / multilingual calib.) | 0.903 / 0.896 | 0.070 / 0.047 |
| INT4 per-channel | 0.828 | 0.303 |
| INT3 | 0.713 | 1.11 |

## Hypotheses

**H1 — supported.**
- Under INT4, every non-English output language loses more log-probability than English.
- Every comparison is significant: Holm p ≤ 0.001, paired by concept.
- Δlog p on reference-correct items:

| Task | en | fr | hi | zh |
|---|---|---|---|---|
| translate | −0.03 | −0.09 | −0.16 | −0.10 |
| antonym | −0.04 | −0.23 | −0.40 | −0.16 |

- The gap holds for INT4 per-channel, INT3, NF4 and both GPTQ variants.
- GPTQ with multilingual calibration shrinks the gap but does not remove it.
- The effects are small in nats at INT4 and large at INT3 (hi antonym −2.8 vs en).

**H2a — partly supported.** After the tokenization covariates are added, the output-language effect:
- survives for fr (−0.055, p < 0.001) and zh (−0.065, p = 0.025);
- does not survive for hi (CI −0.18 to +0.11). Hindi answers average 2.4 tokens and are collinear with the covariates.

The input-language effect disappears for all languages: the damage is about the language being produced.

**H2b — supported.** The language gap on translation exceeds the gap on the copy task (paired by concept):

| Language | Translate gap minus copy gap | 95% CI | p |
|---|---|---|---|
| fr | −0.05 | [−0.09, −0.03] | < 0.001 |
| hi | −0.16 | [−0.22, −0.10] | < 0.001 |
| zh | −0.06 | [−0.09, −0.03] | < 0.001 |

The copy task is nearly unharmed (|Δ| ≤ 0.016). Emitting a non-English token is not, by itself, the problem.

**H2c — refuted.** Gaussian noise with the same per-matrix norm as the INT4 error gives about the same language gap:

| Language | Task | INT4 gap | Gaussian gap (mean of 3 seeds) |
|---|---|---|---|
| hi | translate | −0.13 | −0.11 |
| hi | antonym | −0.36 | −0.33 |
| fr | translate | −0.06 | −0.05 |

Non-English computation is more fragile to *any* weight perturbation of this size, not to the specific structure of rounding.

## Localization (descriptive)

**English pivot.**
- In the reference model's middle-to-late layers, the English word is far more likely than the target word: B_l peaks at 12–16 nats around layer 18–19.
- Non-English answers become the lens top-1 only around layer 24.5 of 26. English answers do so around layer 18–19.
- INT4 barely moves either quantity (+0.1 layer).

**Patching.**
- For translation into hi and zh, the damage is carried late:
  - the residual stream reaches half recovery at layer 21–22, vs 16 for fr;
  - 65–67% of local MLP recovery falls in the last third of layers, vs 38% for fr.

**Keep-band.**
- For translation, keeping layers 0–5 at full precision recovers 60% of English's INT4 loss but only 23–30% of non-English loss.
- Keeping layers 18–25 recovers 45–56% for fr/hi/zh but only 25% for en.
- Keeping all MLPs at full precision (INT4 on attention only) recovers 58–82% of the loss in every language. Most of the damage comes from quantized MLPs.

**Reading.**
- English answers are settled early, from the English-like middle representation.
- Non-English answers depend on a late "language realization" stage in layers ~18–25.
- That late stage is where the extra quantization damage lands.
- It is fragile to perturbation in general, not to rounding specifically.
- Implied mitigation to test next (SRW): keep the late-layer MLPs at higher precision for multilingual deployments.

## Early-exit bridge
- With a confidence threshold calibrated on English, exits happen at 90–99% of depth, so there is little speed-up.
- The per-language accuracy tax is largest for zh (0.14 for the reference, 0.15 for INT4).
- INT4 increases the hi tax on antonyms (0.01 → 0.05).

## Caveats
- Simulated weight-only quantization.
- One model.
- The concept table has not been checked by native speakers.
- The logit lens is observational.
- Patching shows where damage is carried, not why it arises.
