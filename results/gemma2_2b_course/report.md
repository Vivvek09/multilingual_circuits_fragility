# Multilingual quantization fragility — results

Model **google/gemma-2-2b**, compute dtype torch.float32 on Tesla T4; 5024 prompts, 217 concepts, output languages en, fr, hi, zh; variants: base, gauss4_s0, gauss4_s1, gauss4_s2, gptq4_en, gptq4_ml, int3, int4, int4_attn, int4_keep0-5, int4_keep12-17, int4_keep18-25, int4_keep6-11, int4_mlp, int4_pc, int6, int8, nf4.

All quantization is simulated (quantize→dequantize of decoder-layer linear weights). CIs are 95% concept-clustered bootstrap intervals; language comparisons are paired by concept.

## Sanity checks

- lens top-1 at the last layer is consistent with rank==0: True
- patching int4: restoring the residual stream after the last layer reproduces the reference log-prob (max |diff| = 0.00e+00; must be ~0)
- Wendler-style English pivot in middle layers (mean B_l>0 for non-English targets): 1.00 of languages (expected high for Llama-2-like models; reported, not assumed)

## Tokenization by output language

| tgt | ans_n_tokens | ans_chars_per_token | ws_token | en_overlap | copy_overlap |
|---|---|---|---|---|---|
| en | 1.00 | 4.68 | 0.00 | 1.00 | 0.01 |
| fr | 1.05 | 4.93 | 0.00 | 0.03 | 0.01 |
| hi | 2.39 | 1.97 | 0.00 | 0.00 | 0.00 |
| zh | 1.19 | 1.34 | 0.15 | 0.00 | 0.00 |

## 1. Behaviour (reference-correct items for Δlog p and flip rate)

| variant | task | tgt | n | base_acc | acc | dlp | dlp_lo | dlp_hi | flip | kl |
|---|---|---|---|---|---|---|---|---|---|---|
| gauss4_s0 | antonym | en | 160 | 0.931 | 0.925 | -0.049 | -0.068 | -0.031 | 0.013 | 0.042 |
| gauss4_s0 | antonym | fr | 160 | 0.781 | 0.719 | -0.225 | -0.291 | -0.169 | 0.088 | 0.177 |
| gauss4_s0 | antonym | hi | 160 | 0.725 | 0.662 | -0.306 | -0.429 | -0.197 | 0.147 | 0.179 |
| gauss4_s0 | antonym | zh | 160 | 0.919 | 0.887 | -0.171 | -0.229 | -0.121 | 0.061 | 0.089 |
| gptq4_en | antonym | en | 160 | 0.931 | 0.925 | -0.035 | -0.055 | -0.019 | 0.007 | 0.027 |
| gptq4_en | antonym | fr | 160 | 0.781 | 0.775 | -0.171 | -0.268 | -0.092 | 0.064 | 0.156 |
| gptq4_en | antonym | hi | 160 | 0.725 | 0.713 | -0.252 | -0.362 | -0.152 | 0.086 | 0.185 |
| gptq4_en | antonym | zh | 160 | 0.919 | 0.881 | -0.139 | -0.199 | -0.085 | 0.061 | 0.090 |
| gptq4_ml | antonym | en | 160 | 0.931 | 0.912 | -0.056 | -0.077 | -0.037 | 0.027 | 0.028 |
| gptq4_ml | antonym | fr | 160 | 0.781 | 0.738 | -0.182 | -0.263 | -0.116 | 0.064 | 0.127 |
| gptq4_ml | antonym | hi | 160 | 0.725 | 0.681 | -0.219 | -0.332 | -0.117 | 0.078 | 0.137 |
| gptq4_ml | antonym | zh | 160 | 0.919 | 0.844 | -0.133 | -0.175 | -0.093 | 0.088 | 0.054 |
| int3 | antonym | en | 160 | 0.931 | 0.863 | -0.392 | -0.484 | -0.311 | 0.087 | 0.316 |
| int3 | antonym | fr | 160 | 0.781 | 0.456 | -2.119 | -2.570 | -1.726 | 0.448 | 1.861 |
| int3 | antonym | hi | 160 | 0.725 | 0.219 | -3.123 | -3.457 | -2.784 | 0.716 | 2.293 |
| int3 | antonym | zh | 160 | 0.919 | 0.569 | -1.453 | -1.679 | -1.230 | 0.388 | 1.181 |
| int4 | antonym | en | 160 | 0.931 | 0.906 | -0.040 | -0.057 | -0.022 | 0.027 | 0.032 |
| int4 | antonym | fr | 160 | 0.781 | 0.725 | -0.225 | -0.384 | -0.111 | 0.096 | 0.166 |
| int4 | antonym | hi | 160 | 0.725 | 0.681 | -0.402 | -0.508 | -0.306 | 0.112 | 0.221 |
| int4 | antonym | zh | 160 | 0.919 | 0.881 | -0.162 | -0.213 | -0.115 | 0.061 | 0.083 |
| int4_pc | antonym | en | 160 | 0.931 | 0.912 | -0.093 | -0.158 | -0.044 | 0.047 | 0.087 |
| int4_pc | antonym | fr | 160 | 0.781 | 0.662 | -0.579 | -0.831 | -0.367 | 0.176 | 0.606 |
| int4_pc | antonym | hi | 160 | 0.725 | 0.588 | -0.716 | -0.934 | -0.533 | 0.224 | 0.530 |
| int4_pc | antonym | zh | 160 | 0.919 | 0.863 | -0.260 | -0.363 | -0.163 | 0.088 | 0.368 |
| int6 | antonym | en | 160 | 0.931 | 0.931 | -0.005 | -0.009 | -0.000 | 0.000 | 0.002 |
| int6 | antonym | fr | 160 | 0.781 | 0.769 | -0.010 | -0.020 | -0.001 | 0.024 | 0.007 |
| int6 | antonym | hi | 160 | 0.725 | 0.719 | -0.032 | -0.055 | -0.011 | 0.009 | 0.008 |
| int6 | antonym | zh | 160 | 0.919 | 0.931 | -0.005 | -0.013 | 0.002 | 0.000 | 0.003 |
| int8 | antonym | en | 160 | 0.931 | 0.931 | -0.001 | -0.003 | 0.000 | 0.000 | 0.000 |
| int8 | antonym | fr | 160 | 0.781 | 0.781 | 0.001 | -0.004 | 0.005 | 0.000 | 0.001 |
| int8 | antonym | hi | 160 | 0.725 | 0.719 | -0.002 | -0.009 | 0.005 | 0.017 | 0.001 |
| int8 | antonym | zh | 160 | 0.919 | 0.919 | -0.004 | -0.008 | 0.000 | 0.000 | 0.001 |
| nf4 | antonym | en | 160 | 0.931 | 0.912 | -0.025 | -0.039 | -0.012 | 0.027 | 0.014 |
| nf4 | antonym | fr | 160 | 0.781 | 0.762 | -0.070 | -0.123 | -0.025 | 0.056 | 0.068 |
| nf4 | antonym | hi | 160 | 0.725 | 0.713 | -0.175 | -0.247 | -0.111 | 0.069 | 0.074 |
| nf4 | antonym | zh | 160 | 0.919 | 0.900 | -0.044 | -0.086 | -0.008 | 0.034 | 0.038 |
| gauss4_s0 | repeat | en | 274 | 1.000 | 1.000 | -0.017 | -0.018 | -0.015 | 0.000 | 0.009 |
| gauss4_s0 | repeat | fr | 274 | 1.000 | 0.993 | -0.031 | -0.042 | -0.023 | 0.007 | 0.019 |
| gauss4_s0 | repeat | hi | 274 | 1.000 | 1.000 | -0.019 | -0.022 | -0.016 | 0.000 | 0.011 |
| gauss4_s0 | repeat | zh | 274 | 1.000 | 1.000 | -0.049 | -0.056 | -0.042 | 0.000 | 0.029 |
| gptq4_en | repeat | en | 274 | 1.000 | 1.000 | -0.007 | -0.009 | -0.006 | 0.000 | 0.004 |
| gptq4_en | repeat | fr | 274 | 1.000 | 1.000 | -0.008 | -0.013 | -0.003 | 0.000 | 0.014 |
| gptq4_en | repeat | hi | 274 | 1.000 | 1.000 | -0.005 | -0.007 | -0.004 | 0.000 | 0.004 |
| gptq4_en | repeat | zh | 274 | 1.000 | 1.000 | -0.015 | -0.019 | -0.011 | 0.000 | 0.008 |
| gptq4_ml | repeat | en | 274 | 1.000 | 1.000 | -0.002 | -0.004 | -0.001 | 0.000 | 0.005 |
| gptq4_ml | repeat | fr | 274 | 1.000 | 1.000 | -0.027 | -0.032 | -0.023 | 0.000 | 0.015 |
| gptq4_ml | repeat | hi | 274 | 1.000 | 1.000 | -0.002 | -0.003 | -0.001 | 0.000 | 0.002 |
| gptq4_ml | repeat | zh | 274 | 1.000 | 1.000 | -0.000 | -0.002 | 0.001 | 0.000 | 0.003 |
| int3 | repeat | en | 274 | 1.000 | 1.000 | -0.060 | -0.067 | -0.053 | 0.000 | 0.109 |
| int3 | repeat | fr | 274 | 1.000 | 0.993 | -0.235 | -0.272 | -0.200 | 0.007 | 0.223 |
| int3 | repeat | hi | 274 | 1.000 | 0.996 | -0.304 | -0.346 | -0.261 | 0.004 | 0.287 |
| int3 | repeat | zh | 274 | 1.000 | 1.000 | -0.168 | -0.201 | -0.138 | 0.000 | 0.150 |
| int4 | repeat | en | 274 | 1.000 | 1.000 | 0.001 | -0.000 | 0.002 | 0.000 | 0.004 |
| int4 | repeat | fr | 274 | 1.000 | 1.000 | -0.007 | -0.011 | -0.004 | 0.000 | 0.012 |
| int4 | repeat | hi | 274 | 1.000 | 1.000 | -0.006 | -0.007 | -0.004 | 0.000 | 0.004 |
| int4 | repeat | zh | 274 | 1.000 | 1.000 | -0.016 | -0.021 | -0.011 | 0.000 | 0.010 |
| int4_pc | repeat | en | 274 | 1.000 | 1.000 | 0.011 | 0.010 | 0.013 | 0.000 | 0.018 |
| int4_pc | repeat | fr | 274 | 1.000 | 1.000 | -0.023 | -0.034 | -0.014 | 0.000 | 0.037 |
| int4_pc | repeat | hi | 274 | 1.000 | 1.000 | -0.010 | -0.013 | -0.007 | 0.000 | 0.010 |
| int4_pc | repeat | zh | 274 | 1.000 | 0.971 | -0.065 | -0.110 | -0.029 | 0.029 | 0.086 |
| int6 | repeat | en | 274 | 1.000 | 1.000 | -0.002 | -0.002 | -0.001 | 0.000 | 0.000 |
| int6 | repeat | fr | 274 | 1.000 | 1.000 | 0.001 | -0.001 | 0.002 | 0.000 | 0.001 |
| int6 | repeat | hi | 274 | 1.000 | 1.000 | -0.002 | -0.002 | -0.001 | 0.000 | 0.000 |
| int6 | repeat | zh | 274 | 1.000 | 1.000 | -0.004 | -0.004 | -0.003 | 0.000 | 0.001 |
| int8 | repeat | en | 274 | 1.000 | 1.000 | 0.001 | 0.000 | 0.001 | 0.000 | 0.000 |
| int8 | repeat | fr | 274 | 1.000 | 1.000 | 0.003 | 0.002 | 0.003 | 0.000 | 0.000 |
| int8 | repeat | hi | 274 | 1.000 | 1.000 | -0.000 | -0.000 | 0.000 | 0.000 | 0.000 |
| int8 | repeat | zh | 274 | 1.000 | 1.000 | -0.001 | -0.001 | -0.001 | 0.000 | 0.000 |
| nf4 | repeat | en | 274 | 1.000 | 1.000 | -0.007 | -0.008 | -0.006 | 0.000 | 0.003 |
| nf4 | repeat | fr | 274 | 1.000 | 1.000 | -0.003 | -0.006 | -0.001 | 0.000 | 0.006 |
| nf4 | repeat | hi | 274 | 1.000 | 1.000 | -0.008 | -0.009 | -0.007 | 0.000 | 0.004 |
| nf4 | repeat | zh | 274 | 1.000 | 1.000 | -0.006 | -0.008 | -0.004 | 0.000 | 0.003 |
| gauss4_s0 | translate | en | 822 | 0.946 | 0.940 | -0.036 | -0.050 | -0.023 | 0.012 | 0.037 |
| gauss4_s0 | translate | fr | 822 | 0.923 | 0.892 | -0.119 | -0.149 | -0.090 | 0.045 | 0.092 |
| gauss4_s0 | translate | hi | 822 | 0.826 | 0.821 | -0.121 | -0.156 | -0.089 | 0.050 | 0.105 |
| gauss4_s0 | translate | zh | 822 | 0.895 | 0.837 | -0.191 | -0.227 | -0.158 | 0.077 | 0.104 |
| gptq4_en | translate | en | 822 | 0.946 | 0.942 | -0.052 | -0.066 | -0.039 | 0.014 | 0.038 |
| gptq4_en | translate | fr | 822 | 0.923 | 0.909 | -0.105 | -0.135 | -0.079 | 0.024 | 0.080 |
| gptq4_en | translate | hi | 822 | 0.826 | 0.811 | -0.126 | -0.170 | -0.083 | 0.056 | 0.124 |
| gptq4_en | translate | zh | 822 | 0.895 | 0.881 | -0.107 | -0.139 | -0.078 | 0.052 | 0.087 |
| gptq4_ml | translate | en | 822 | 0.946 | 0.939 | -0.023 | -0.036 | -0.012 | 0.013 | 0.026 |
| gptq4_ml | translate | fr | 822 | 0.923 | 0.915 | -0.056 | -0.079 | -0.038 | 0.014 | 0.051 |
| gptq4_ml | translate | hi | 822 | 0.826 | 0.814 | -0.068 | -0.093 | -0.042 | 0.044 | 0.071 |
| gptq4_ml | translate | zh | 822 | 0.895 | 0.856 | -0.099 | -0.125 | -0.075 | 0.046 | 0.062 |
| int3 | translate | en | 822 | 0.946 | 0.865 | -0.495 | -0.603 | -0.397 | 0.096 | 0.575 |
| int3 | translate | fr | 822 | 0.923 | 0.758 | -0.895 | -1.033 | -0.757 | 0.191 | 0.918 |
| int3 | translate | hi | 822 | 0.826 | 0.538 | -1.468 | -1.666 | -1.277 | 0.364 | 1.172 |
| int3 | translate | zh | 822 | 0.895 | 0.460 | -2.942 | -3.170 | -2.707 | 0.495 | 2.783 |
| int4 | translate | en | 822 | 0.946 | 0.940 | -0.029 | -0.044 | -0.016 | 0.018 | 0.035 |
| int4 | translate | fr | 822 | 0.923 | 0.911 | -0.087 | -0.116 | -0.061 | 0.025 | 0.068 |
| int4 | translate | hi | 822 | 0.826 | 0.793 | -0.158 | -0.210 | -0.111 | 0.074 | 0.126 |
| int4 | translate | zh | 822 | 0.895 | 0.863 | -0.100 | -0.128 | -0.073 | 0.052 | 0.079 |
| int4_pc | translate | en | 822 | 0.946 | 0.922 | -0.112 | -0.148 | -0.079 | 0.042 | 0.131 |
| int4_pc | translate | fr | 822 | 0.923 | 0.863 | -0.308 | -0.373 | -0.250 | 0.076 | 0.289 |
| int4_pc | translate | hi | 822 | 0.826 | 0.675 | -0.531 | -0.638 | -0.431 | 0.208 | 0.412 |
| int4_pc | translate | zh | 822 | 0.895 | 0.687 | -0.694 | -0.814 | -0.581 | 0.264 | 0.660 |
| int6 | translate | en | 822 | 0.946 | 0.949 | -0.005 | -0.008 | -0.002 | 0.000 | 0.002 |
| int6 | translate | fr | 822 | 0.923 | 0.927 | -0.007 | -0.011 | -0.003 | 0.001 | 0.003 |
| int6 | translate | hi | 822 | 0.826 | 0.822 | -0.013 | -0.022 | -0.006 | 0.010 | 0.005 |
| int6 | translate | zh | 822 | 0.895 | 0.893 | -0.013 | -0.019 | -0.007 | 0.004 | 0.004 |
| int8 | translate | en | 822 | 0.946 | 0.945 | -0.001 | -0.002 | 0.000 | 0.001 | 0.000 |
| int8 | translate | fr | 822 | 0.923 | 0.923 | -0.004 | -0.006 | -0.003 | 0.003 | 0.000 |
| int8 | translate | hi | 822 | 0.826 | 0.827 | -0.001 | -0.004 | 0.002 | 0.001 | 0.001 |
| int8 | translate | zh | 822 | 0.895 | 0.891 | -0.011 | -0.013 | -0.008 | 0.007 | 0.001 |
| nf4 | translate | en | 822 | 0.946 | 0.933 | -0.050 | -0.067 | -0.035 | 0.018 | 0.031 |
| nf4 | translate | fr | 822 | 0.923 | 0.922 | -0.041 | -0.053 | -0.029 | 0.013 | 0.032 |
| nf4 | translate | hi | 822 | 0.826 | 0.787 | -0.107 | -0.141 | -0.075 | 0.062 | 0.052 |
| nf4 | translate | zh | 822 | 0.895 | 0.855 | -0.111 | -0.134 | -0.089 | 0.052 | 0.051 |

## H1 — language-specific damage (Δlog p, language minus English, paired by concept, Holm)

| variant | task | lang | diff | lo | hi | p | p_holm | n |
|---|---|---|---|---|---|---|---|---|
| gauss4_s0 | antonym | fr | -0.193 | -0.265 | -0.118 | 0.000 | 0.001 | 62 |
| gauss4_s0 | antonym | hi | -0.267 | -0.391 | -0.154 | 0.000 | 0.001 | 59 |
| gauss4_s0 | antonym | zh | -0.101 | -0.153 | -0.051 | 0.001 | 0.001 | 73 |
| gauss4_s1 | antonym | fr | -0.240 | -0.476 | -0.069 | 0.001 | 0.001 | 62 |
| gauss4_s1 | antonym | hi | -0.349 | -0.545 | -0.190 | 0.000 | 0.001 | 59 |
| gauss4_s1 | antonym | zh | -0.102 | -0.157 | -0.052 | 0.001 | 0.001 | 73 |
| gauss4_s2 | antonym | fr | -0.110 | -0.189 | -0.047 | 0.000 | 0.001 | 62 |
| gauss4_s2 | antonym | hi | -0.444 | -0.676 | -0.267 | 0.000 | 0.001 | 59 |
| gauss4_s2 | antonym | zh | -0.086 | -0.141 | -0.032 | 0.003 | 0.003 | 73 |
| gptq4_en | antonym | fr | -0.184 | -0.341 | -0.061 | 0.001 | 0.001 | 62 |
| gptq4_en | antonym | hi | -0.207 | -0.336 | -0.103 | 0.000 | 0.001 | 59 |
| gptq4_en | antonym | zh | -0.111 | -0.166 | -0.061 | 0.000 | 0.001 | 73 |
| gptq4_ml | antonym | fr | -0.140 | -0.234 | -0.051 | 0.004 | 0.013 | 62 |
| gptq4_ml | antonym | hi | -0.174 | -0.300 | -0.057 | 0.005 | 0.013 | 59 |
| gptq4_ml | antonym | zh | -0.068 | -0.119 | -0.022 | 0.006 | 0.013 | 73 |
| int3 | antonym | fr | -1.806 | -2.299 | -1.346 | 0.000 | 0.001 | 62 |
| int3 | antonym | hi | -2.820 | -3.190 | -2.458 | 0.000 | 0.001 | 59 |
| int3 | antonym | zh | -1.016 | -1.252 | -0.771 | 0.000 | 0.001 | 73 |
| int4 | antonym | fr | -0.248 | -0.519 | -0.062 | 0.001 | 0.001 | 62 |
| int4 | antonym | hi | -0.363 | -0.477 | -0.261 | 0.000 | 0.001 | 59 |
| int4 | antonym | zh | -0.126 | -0.186 | -0.072 | 0.000 | 0.001 | 73 |
| int4_pc | antonym | fr | -0.570 | -0.908 | -0.305 | 0.000 | 0.001 | 62 |
| int4_pc | antonym | hi | -0.608 | -0.833 | -0.394 | 0.000 | 0.001 | 59 |
| int4_pc | antonym | zh | -0.150 | -0.268 | -0.028 | 0.011 | 0.011 | 73 |
| int6 | antonym | fr | -0.009 | -0.025 | 0.004 | 0.247 | 0.494 | 62 |
| int6 | antonym | hi | -0.029 | -0.055 | -0.007 | 0.008 | 0.023 | 59 |
| int6 | antonym | zh | 0.001 | -0.010 | 0.011 | 0.830 | 0.830 | 73 |
| int8 | antonym | fr | 0.002 | -0.004 | 0.008 | 0.606 | 1.000 | 62 |
| int8 | antonym | hi | -0.001 | -0.009 | 0.006 | 0.828 | 1.000 | 59 |
| int8 | antonym | zh | -0.003 | -0.007 | 0.002 | 0.271 | 0.813 | 73 |
| nf4 | antonym | fr | -0.080 | -0.145 | -0.026 | 0.008 | 0.016 | 62 |
| nf4 | antonym | hi | -0.134 | -0.209 | -0.068 | 0.001 | 0.002 | 59 |
| nf4 | antonym | zh | -0.021 | -0.065 | 0.016 | 0.322 | 0.322 | 73 |
| gauss4_s0 | repeat | fr | -0.014 | -0.026 | -0.006 | 0.000 | 0.001 | 137 |
| gauss4_s0 | repeat | hi | -0.003 | -0.006 | 0.001 | 0.169 | 0.169 | 137 |
| gauss4_s0 | repeat | zh | -0.032 | -0.039 | -0.025 | 0.000 | 0.001 | 137 |
| gauss4_s1 | repeat | fr | 0.009 | 0.003 | 0.015 | 0.003 | 0.003 | 137 |
| gauss4_s1 | repeat | hi | 0.025 | 0.023 | 0.028 | 0.000 | 0.001 | 137 |
| gauss4_s1 | repeat | zh | -0.030 | -0.040 | -0.022 | 0.000 | 0.001 | 137 |
| gauss4_s2 | repeat | fr | 0.019 | 0.015 | 0.023 | 0.000 | 0.001 | 137 |
| gauss4_s2 | repeat | hi | 0.009 | 0.006 | 0.012 | 0.000 | 0.001 | 137 |
| gauss4_s2 | repeat | zh | 0.003 | 0.000 | 0.007 | 0.032 | 0.032 | 137 |
| gptq4_en | repeat | fr | -0.000 | -0.006 | 0.005 | 0.936 | 0.936 | 137 |
| gptq4_en | repeat | hi | 0.002 | -0.000 | 0.004 | 0.087 | 0.174 | 137 |
| gptq4_en | repeat | zh | -0.007 | -0.011 | -0.004 | 0.000 | 0.001 | 137 |
| gptq4_ml | repeat | fr | -0.025 | -0.029 | -0.020 | 0.000 | 0.001 | 137 |
| gptq4_ml | repeat | hi | 0.001 | -0.001 | 0.002 | 0.476 | 0.476 | 137 |
| gptq4_ml | repeat | zh | 0.002 | 0.000 | 0.004 | 0.032 | 0.065 | 137 |
| int3 | repeat | fr | -0.175 | -0.211 | -0.139 | 0.000 | 0.001 | 137 |
| int3 | repeat | hi | -0.244 | -0.288 | -0.205 | 0.000 | 0.001 | 137 |
| int3 | repeat | zh | -0.109 | -0.141 | -0.078 | 0.000 | 0.001 | 137 |
| int4 | repeat | fr | -0.008 | -0.012 | -0.004 | 0.000 | 0.001 | 137 |
| int4 | repeat | hi | -0.007 | -0.008 | -0.005 | 0.000 | 0.001 | 137 |
| int4 | repeat | zh | -0.016 | -0.021 | -0.012 | 0.000 | 0.001 | 137 |
| int4_pc | repeat | fr | -0.034 | -0.045 | -0.026 | 0.000 | 0.001 | 137 |
| int4_pc | repeat | hi | -0.021 | -0.024 | -0.018 | 0.000 | 0.001 | 137 |
| int4_pc | repeat | zh | -0.076 | -0.119 | -0.039 | 0.000 | 0.001 | 137 |
| int6 | repeat | fr | 0.002 | 0.001 | 0.004 | 0.001 | 0.002 | 137 |
| int6 | repeat | hi | -0.000 | -0.001 | 0.000 | 0.497 | 0.497 | 137 |
| int6 | repeat | zh | -0.002 | -0.003 | -0.001 | 0.000 | 0.001 | 137 |
| int8 | repeat | fr | 0.002 | 0.002 | 0.003 | 0.000 | 0.001 | 137 |
| int8 | repeat | hi | -0.001 | -0.001 | -0.001 | 0.000 | 0.001 | 137 |
| int8 | repeat | zh | -0.001 | -0.002 | -0.001 | 0.000 | 0.001 | 137 |
| nf4 | repeat | fr | 0.004 | 0.001 | 0.006 | 0.001 | 0.004 | 137 |
| nf4 | repeat | hi | -0.001 | -0.002 | 0.000 | 0.195 | 0.390 | 137 |
| nf4 | repeat | zh | 0.001 | -0.001 | 0.003 | 0.234 | 0.390 | 137 |
| gauss4_s0 | translate | fr | -0.084 | -0.113 | -0.057 | 0.000 | 0.001 | 135 |
| gauss4_s0 | translate | hi | -0.096 | -0.139 | -0.055 | 0.000 | 0.001 | 124 |
| gauss4_s0 | translate | zh | -0.157 | -0.194 | -0.121 | 0.000 | 0.001 | 131 |
| gauss4_s1 | translate | fr | -0.078 | -0.105 | -0.054 | 0.000 | 0.001 | 135 |
| gauss4_s1 | translate | hi | -0.202 | -0.266 | -0.140 | 0.000 | 0.001 | 124 |
| gauss4_s1 | translate | zh | -0.156 | -0.190 | -0.122 | 0.000 | 0.001 | 131 |
| gauss4_s2 | translate | fr | -0.001 | -0.023 | 0.023 | 0.943 | 1.000 | 135 |
| gauss4_s2 | translate | hi | -0.102 | -0.152 | -0.055 | 0.000 | 0.001 | 124 |
| gauss4_s2 | translate | zh | 0.007 | -0.025 | 0.041 | 0.679 | 1.000 | 131 |
| gptq4_en | translate | fr | -0.061 | -0.092 | -0.033 | 0.000 | 0.001 | 135 |
| gptq4_en | translate | hi | -0.076 | -0.125 | -0.027 | 0.002 | 0.005 | 124 |
| gptq4_en | translate | zh | -0.051 | -0.085 | -0.019 | 0.003 | 0.005 | 131 |
| gptq4_ml | translate | fr | -0.034 | -0.059 | -0.011 | 0.000 | 0.001 | 135 |
| gptq4_ml | translate | hi | -0.048 | -0.075 | -0.019 | 0.001 | 0.001 | 124 |
| gptq4_ml | translate | zh | -0.083 | -0.113 | -0.057 | 0.000 | 0.001 | 131 |
| int3 | translate | fr | -0.403 | -0.521 | -0.283 | 0.000 | 0.001 | 135 |
| int3 | translate | hi | -1.062 | -1.268 | -0.861 | 0.000 | 0.001 | 124 |
| int3 | translate | zh | -2.402 | -2.631 | -2.173 | 0.000 | 0.001 | 131 |
| int4 | translate | fr | -0.060 | -0.093 | -0.030 | 0.000 | 0.001 | 135 |
| int4 | translate | hi | -0.162 | -0.234 | -0.103 | 0.000 | 0.001 | 124 |
| int4 | translate | zh | -0.076 | -0.111 | -0.047 | 0.000 | 0.001 | 131 |
| int4_pc | translate | fr | -0.192 | -0.248 | -0.137 | 0.000 | 0.001 | 135 |
| int4_pc | translate | hi | -0.472 | -0.577 | -0.373 | 0.000 | 0.001 | 124 |
| int4_pc | translate | zh | -0.602 | -0.740 | -0.476 | 0.000 | 0.001 | 131 |
| int6 | translate | fr | -0.003 | -0.008 | 0.002 | 0.240 | 0.240 | 135 |
| int6 | translate | hi | -0.011 | -0.022 | -0.001 | 0.033 | 0.066 | 124 |
| int6 | translate | zh | -0.008 | -0.015 | -0.001 | 0.019 | 0.056 | 131 |
| int8 | translate | fr | -0.004 | -0.005 | -0.002 | 0.000 | 0.001 | 135 |
| int8 | translate | hi | 0.000 | -0.003 | 0.004 | 0.810 | 0.810 | 124 |
| int8 | translate | zh | -0.010 | -0.013 | -0.007 | 0.000 | 0.001 | 131 |
| nf4 | translate | fr | 0.009 | -0.010 | 0.030 | 0.383 | 0.383 | 135 |
| nf4 | translate | hi | -0.070 | -0.102 | -0.035 | 0.000 | 0.001 | 124 |
| nf4 | translate | zh | -0.061 | -0.087 | -0.034 | 0.000 | 0.001 | 131 |

## H2 — controls

**(a) Input vs output language, with and without tokenization covariates** (translate, INT4, OLS on Δlog p with concept-clustered SEs; reference = English):


| model | side | lang | coef | lo | hi | p |
|---|---|---|---|---|---|---|
| no_controls | src | fr | -0.059 | -0.090 | -0.028 | 0.000 |
| no_controls | src | hi | -0.086 | -0.114 | -0.057 | 0.000 |
| no_controls | src | zh | -0.047 | -0.070 | -0.023 | 0.000 |
| no_controls | tgt | fr | -0.078 | -0.106 | -0.049 | 0.000 |
| no_controls | tgt | hi | -0.157 | -0.205 | -0.110 | 0.000 |
| no_controls | tgt | zh | -0.086 | -0.119 | -0.054 | 0.000 |
| with_controls | src | fr | -0.027 | -0.064 | 0.010 | 0.149 |
| with_controls | src | hi | 0.034 | -0.102 | 0.171 | 0.622 |
| with_controls | src | zh | -0.008 | -0.037 | 0.021 | 0.580 |
| with_controls | tgt | fr | -0.055 | -0.081 | -0.029 | 0.000 |
| with_controls | tgt | hi | -0.038 | -0.183 | 0.107 | 0.608 |
| with_controls | tgt | zh | -0.065 | -0.123 | -0.008 | 0.025 |


**(b, c) Gap vs English on the copy task and under matched-norm Gaussian noise** (INT4):


| lang | gap_translate | gap_translate_gauss | gap_antonym | gap_antonym_gauss | gap_repeat | gap_repeat_gauss | tr_minus_rep_diff | tr_minus_rep_lo | tr_minus_rep_hi | tr_minus_rep_p | tr_minus_rep_n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fr | -0.057 | -0.054 | -0.185 | -0.145 | -0.008 | 0.005 | -0.053 | -0.086 | -0.025 | 0.001 | 135 |
| hi | -0.129 | -0.114 | -0.363 | -0.331 | -0.007 | 0.010 | -0.155 | -0.224 | -0.095 | 0.000 | 124 |
| zh | -0.070 | -0.099 | -0.122 | -0.102 | -0.016 | -0.020 | -0.061 | -0.092 | -0.031 | 0.000 | 131 |

## 2. Logit lens: English-pivot readout B_l (translate, reference-correct, no en/target token overlap)

See F2/F3. Resolution layer (first layer from which the lens top-1 is the answer):


| variant | task | lang | L_res | lo | hi | n |
|---|---|---|---|---|---|---|
| base | antonym | en | 19.29 | 18.92 | 19.67 | 149 |
| base | antonym | fr | 24.46 | 24.19 | 24.69 | 125 |
| base | antonym | hi | 24.61 | 24.51 | 24.73 | 116 |
| base | antonym | zh | 24.65 | 24.54 | 24.75 | 147 |
| base | repeat | en | 18.04 | 17.88 | 18.19 | 274 |
| base | repeat | fr | 23.92 | 23.64 | 24.18 | 274 |
| base | repeat | hi | 23.20 | 23.07 | 23.32 | 274 |
| base | repeat | zh | 24.36 | 24.27 | 24.46 | 274 |
| base | translate | en | 18.08 | 17.79 | 18.35 | 778 |
| base | translate | fr | 24.53 | 24.24 | 24.75 | 759 |
| base | translate | hi | 24.58 | 24.50 | 24.66 | 679 |
| base | translate | zh | 24.82 | 24.76 | 24.87 | 736 |
| int8 | antonym | en | 19.33 | 18.96 | 19.72 | 149 |
| int8 | antonym | fr | 24.46 | 24.19 | 24.69 | 125 |
| int8 | antonym | hi | 24.63 | 24.52 | 24.75 | 116 |
| int8 | antonym | zh | 24.64 | 24.54 | 24.75 | 147 |
| int8 | repeat | en | 18.04 | 17.88 | 18.19 | 274 |
| int8 | repeat | fr | 23.92 | 23.63 | 24.17 | 274 |
| int8 | repeat | hi | 23.20 | 23.07 | 23.33 | 274 |
| int8 | repeat | zh | 24.36 | 24.28 | 24.46 | 274 |
| int8 | translate | en | 18.07 | 17.78 | 18.35 | 778 |
| int8 | translate | fr | 24.53 | 24.25 | 24.76 | 759 |
| int8 | translate | hi | 24.57 | 24.49 | 24.65 | 679 |
| int8 | translate | zh | 24.83 | 24.76 | 24.87 | 736 |
| int4 | antonym | en | 19.46 | 19.05 | 19.97 | 149 |
| int4 | antonym | fr | 24.58 | 24.32 | 24.83 | 125 |
| int4 | antonym | hi | 24.74 | 24.59 | 24.90 | 116 |
| int4 | antonym | zh | 24.79 | 24.68 | 24.89 | 147 |
| int4 | repeat | en | 18.11 | 17.95 | 18.24 | 274 |
| int4 | repeat | fr | 23.88 | 23.60 | 24.14 | 274 |
| int4 | repeat | hi | 23.27 | 23.13 | 23.39 | 274 |
| int4 | repeat | zh | 24.45 | 24.35 | 24.54 | 274 |
| int4 | translate | en | 18.32 | 18.04 | 18.61 | 778 |
| int4 | translate | fr | 24.56 | 24.29 | 24.77 | 759 |
| int4 | translate | hi | 24.69 | 24.60 | 24.78 | 679 |
| int4 | translate | zh | 24.90 | 24.83 | 24.95 | 736 |
| int3 | antonym | en | 20.10 | 19.54 | 20.64 | 149 |
| int3 | antonym | fr | 25.24 | 25.07 | 25.40 | 125 |
| int3 | antonym | hi | 25.62 | 25.48 | 25.76 | 116 |
| int3 | antonym | zh | 25.14 | 24.97 | 25.30 | 147 |
| int3 | repeat | en | 18.98 | 18.77 | 19.22 | 274 |
| int3 | repeat | fr | 24.04 | 23.76 | 24.28 | 274 |
| int3 | repeat | hi | 23.94 | 23.88 | 23.99 | 274 |
| int3 | repeat | zh | 24.34 | 24.24 | 24.42 | 274 |
| int3 | translate | en | 19.79 | 19.42 | 20.21 | 778 |
| int3 | translate | fr | 24.84 | 24.62 | 25.01 | 759 |
| int3 | translate | hi | 25.12 | 25.03 | 25.22 | 679 |
| int3 | translate | zh | 25.39 | 25.33 | 25.44 | 736 |

## 3. Activation patching (reference → quantized)

| variant | kind | task | lang | com_layer | late_share | peak_layer | peak_R | total_R | half_recovery_layer | final_R |
|---|---|---|---|---|---|---|---|---|---|---|
| int4 | attn | antonym | fr | 13.71 | 0.30 | 13.00 | 0.31 | 1.56 | – | – |
| int4 | attn | antonym | hi | 12.69 | 0.28 | 13.00 | 0.19 | 1.59 | – | – |
| int4 | attn | antonym | zh | 11.97 | 0.21 | 13.00 | 0.22 | 1.33 | – | – |
| int4 | attn | translate | fr | 15.51 | 0.46 | 25.00 | 0.30 | 1.35 | – | – |
| int4 | attn | translate | hi | 15.61 | 0.55 | 25.00 | 0.16 | 0.86 | – | – |
| int4 | attn | translate | zh | 16.89 | 0.58 | 18.00 | 0.11 | 0.86 | – | – |
| int4 | mlp | antonym | fr | 15.28 | 0.56 | 19.00 | 0.35 | 2.15 | – | – |
| int4 | mlp | antonym | hi | 13.86 | 0.50 | 24.00 | 0.20 | 2.36 | – | – |
| int4 | mlp | antonym | zh | 16.95 | 0.62 | 23.00 | 0.20 | 1.56 | – | – |
| int4 | mlp | translate | fr | 12.28 | 0.38 | 24.00 | 0.34 | 2.46 | – | – |
| int4 | mlp | translate | hi | 16.12 | 0.65 | 25.00 | 0.46 | 1.98 | – | – |
| int4 | mlp | translate | zh | 17.10 | 0.67 | 24.00 | 0.42 | 1.90 | – | – |
| int4 | resid | antonym | fr | – | – | – | – | – | 13.00 | 1.00 |
| int4 | resid | antonym | hi | – | – | – | – | – | 12.00 | 1.00 |
| int4 | resid | antonym | zh | – | – | – | – | – | 14.00 | 1.00 |
| int4 | resid | translate | fr | – | – | – | – | – | 16.00 | 1.00 |
| int4 | resid | translate | hi | – | – | – | – | – | 22.00 | 1.00 |
| int4 | resid | translate | zh | – | – | – | – | – | 21.00 | 1.00 |

## 4. Weight-space localization: INT4 with one layer band (or sub-module) kept in full precision

| variant | task | lang | recovered | lo | hi | int4_dlp | n |
|---|---|---|---|---|---|---|---|
| int4_keep0-5 | antonym | en | 0.260 | 0.064 | 0.474 | -0.040 | 149 |
| int4_keep0-5 | antonym | fr | 0.481 | 0.153 | 0.760 | -0.225 | 125 |
| int4_keep0-5 | antonym | hi | 0.296 | 0.197 | 0.399 | -0.402 | 116 |
| int4_keep0-5 | antonym | zh | 0.376 | 0.265 | 0.504 | -0.162 | 147 |
| int4_keep0-5 | translate | en | 0.598 | 0.385 | 0.793 | -0.029 | 778 |
| int4_keep0-5 | translate | fr | 0.233 | 0.116 | 0.361 | -0.087 | 759 |
| int4_keep0-5 | translate | hi | 0.302 | 0.210 | 0.439 | -0.158 | 679 |
| int4_keep0-5 | translate | zh | 0.269 | 0.157 | 0.390 | -0.100 | 736 |
| int4_keep6-11 | antonym | en | 0.236 | 0.049 | 0.440 | -0.040 | 149 |
| int4_keep6-11 | antonym | fr | -0.052 | -0.184 | 0.076 | -0.225 | 125 |
| int4_keep6-11 | antonym | hi | 0.229 | 0.174 | 0.309 | -0.402 | 116 |
| int4_keep6-11 | antonym | zh | -0.028 | -0.279 | 0.137 | -0.162 | 147 |
| int4_keep6-11 | translate | en | 0.111 | -0.039 | 0.263 | -0.029 | 778 |
| int4_keep6-11 | translate | fr | 0.138 | 0.079 | 0.205 | -0.087 | 759 |
| int4_keep6-11 | translate | hi | -0.087 | -0.168 | -0.025 | -0.158 | 679 |
| int4_keep6-11 | translate | zh | 0.006 | -0.084 | 0.079 | -0.100 | 736 |
| int4_keep12-17 | antonym | en | 0.564 | 0.377 | 0.879 | -0.040 | 149 |
| int4_keep12-17 | antonym | fr | 0.355 | 0.187 | 0.587 | -0.225 | 125 |
| int4_keep12-17 | antonym | hi | 0.226 | 0.146 | 0.299 | -0.402 | 116 |
| int4_keep12-17 | antonym | zh | 0.209 | 0.046 | 0.363 | -0.162 | 147 |
| int4_keep12-17 | translate | en | 0.062 | -0.126 | 0.228 | -0.029 | 778 |
| int4_keep12-17 | translate | fr | 0.197 | 0.095 | 0.290 | -0.087 | 759 |
| int4_keep12-17 | translate | hi | 0.193 | 0.096 | 0.308 | -0.158 | 679 |
| int4_keep12-17 | translate | zh | 0.275 | 0.181 | 0.388 | -0.100 | 736 |
| int4_keep18-25 | antonym | en | 0.255 | -0.020 | 0.497 | -0.040 | 149 |
| int4_keep18-25 | antonym | fr | 0.203 | -0.000 | 0.442 | -0.225 | 125 |
| int4_keep18-25 | antonym | hi | 0.489 | 0.401 | 0.603 | -0.402 | 116 |
| int4_keep18-25 | antonym | zh | 0.458 | 0.262 | 0.623 | -0.162 | 147 |
| int4_keep18-25 | translate | en | 0.254 | 0.103 | 0.402 | -0.029 | 778 |
| int4_keep18-25 | translate | fr | 0.453 | 0.302 | 0.561 | -0.087 | 759 |
| int4_keep18-25 | translate | hi | 0.559 | 0.423 | 0.673 | -0.158 | 679 |
| int4_keep18-25 | translate | zh | 0.537 | 0.403 | 0.659 | -0.100 | 736 |
| int4_attn | antonym | en | 0.781 | 0.517 | 1.143 | -0.040 | 149 |
| int4_attn | antonym | fr | 0.672 | 0.439 | 0.828 | -0.225 | 125 |
| int4_attn | antonym | hi | 0.815 | 0.732 | 0.907 | -0.402 | 116 |
| int4_attn | antonym | zh | 0.642 | 0.477 | 0.812 | -0.162 | 147 |
| int4_attn | translate | en | 0.581 | 0.345 | 0.772 | -0.029 | 778 |
| int4_attn | translate | fr | 0.706 | 0.597 | 0.794 | -0.087 | 759 |
| int4_attn | translate | hi | 0.770 | 0.680 | 0.872 | -0.158 | 679 |
| int4_attn | translate | zh | 0.730 | 0.631 | 0.832 | -0.100 | 736 |
| int4_mlp | antonym | en | 0.434 | 0.163 | 0.720 | -0.040 | 149 |
| int4_mlp | antonym | fr | 0.307 | 0.110 | 0.616 | -0.225 | 125 |
| int4_mlp | antonym | hi | 0.355 | 0.214 | 0.489 | -0.402 | 116 |
| int4_mlp | antonym | zh | 0.419 | 0.226 | 0.613 | -0.162 | 147 |
| int4_mlp | translate | en | 0.643 | 0.428 | 0.927 | -0.029 | 778 |
| int4_mlp | translate | fr | 0.319 | 0.200 | 0.440 | -0.087 | 759 |
| int4_mlp | translate | hi | 0.303 | 0.185 | 0.412 | -0.158 | 679 |
| int4_mlp | translate | zh | 0.339 | 0.227 | 0.459 | -0.100 | 736 |

## 5. Bridge to early exit: English-calibrated confidence exit (95% English fidelity)

| variant | task | lang | theta_en | depth_frac | fidelity | acc_full | acc_exit | tax | extra_layers_for_95 |
|---|---|---|---|---|---|---|---|---|---|
| base | antonym | en | 0.987 | 0.993 | 0.994 | 0.931 | 0.925 | 0.000 | 0.000 |
| base | antonym | fr | 0.987 | 0.990 | 0.988 | 0.781 | 0.769 | 0.006 | -0.069 |
| base | antonym | hi | 0.987 | 0.971 | 0.956 | 0.725 | 0.706 | 0.012 | -0.581 |
| base | antonym | zh | 0.987 | 0.901 | 0.850 | 0.919 | 0.787 | 0.125 | -0.056 |
| base | repeat | en | 0.971 | 0.931 | 0.989 | 1.000 | 0.989 | 0.000 | 0.000 |
| base | repeat | fr | 0.971 | 0.945 | 0.854 | 1.000 | 0.854 | 0.135 | 1.547 |
| base | repeat | hi | 0.971 | 0.963 | 0.982 | 1.000 | 0.982 | 0.007 | 0.620 |
| base | repeat | zh | 0.971 | 0.903 | 0.847 | 1.000 | 0.847 | 0.142 | 0.350 |
| base | translate | en | 0.979 | 0.986 | 0.995 | 0.946 | 0.942 | 0.000 | 0.000 |
| base | translate | fr | 0.979 | 0.978 | 0.920 | 0.923 | 0.848 | 0.071 | 0.157 |
| base | translate | hi | 0.979 | 0.998 | 0.991 | 0.826 | 0.818 | 0.004 | 0.207 |
| base | translate | zh | 0.979 | 0.904 | 0.849 | 0.895 | 0.747 | 0.144 | -1.066 |
| int8 | antonym | en | 0.987 | 0.988 | 0.988 | 0.931 | 0.925 | 0.000 | 0.000 |
| int8 | antonym | fr | 0.987 | 0.986 | 0.981 | 0.781 | 0.769 | 0.006 | -0.062 |
| int8 | antonym | hi | 0.987 | 0.980 | 0.969 | 0.719 | 0.700 | 0.013 | -0.206 |
| int8 | antonym | zh | 0.987 | 0.895 | 0.844 | 0.919 | 0.781 | 0.131 | 0.075 |
| int8 | repeat | en | 0.971 | 0.933 | 0.993 | 1.000 | 0.993 | 0.000 | 0.000 |
| int8 | repeat | fr | 0.971 | 0.945 | 0.839 | 1.000 | 0.839 | 0.153 | 1.482 |
| int8 | repeat | hi | 0.971 | 0.963 | 0.982 | 1.000 | 0.982 | 0.011 | 0.555 |
| int8 | repeat | zh | 0.971 | 0.903 | 0.847 | 1.000 | 0.847 | 0.146 | 0.277 |
| int8 | translate | en | 0.979 | 0.986 | 0.995 | 0.945 | 0.940 | 0.000 | 0.000 |
| int8 | translate | fr | 0.979 | 0.979 | 0.922 | 0.923 | 0.849 | 0.069 | 0.155 |
| int8 | translate | hi | 0.979 | 0.999 | 0.993 | 0.827 | 0.820 | 0.002 | 0.218 |
| int8 | translate | zh | 0.979 | 0.904 | 0.849 | 0.891 | 0.742 | 0.144 | -1.090 |
| int4 | antonym | en | 0.987 | 0.994 | 0.994 | 0.906 | 0.900 | 0.000 | 0.000 |
| int4 | antonym | fr | 0.987 | 0.986 | 0.981 | 0.725 | 0.725 | -0.006 | -0.225 |
| int4 | antonym | hi | 0.987 | 0.938 | 0.919 | 0.681 | 0.625 | 0.050 | 0.150 |
| int4 | antonym | zh | 0.987 | 0.877 | 0.812 | 0.881 | 0.706 | 0.169 | 0.025 |
| int4 | repeat | en | 0.971 | 0.920 | 0.967 | 1.000 | 0.967 | 0.000 | 0.000 |
| int4 | repeat | fr | 0.971 | 0.976 | 0.909 | 1.000 | 0.909 | 0.058 | 1.993 |
| int4 | repeat | hi | 0.971 | 0.885 | 0.880 | 1.000 | 0.880 | 0.088 | 0.690 |
| int4 | repeat | zh | 0.971 | 0.882 | 0.807 | 1.000 | 0.807 | 0.161 | 0.956 |
| int4 | translate | en | 0.971 | 0.970 | 0.982 | 0.940 | 0.923 | 0.000 | 0.000 |
| int4 | translate | fr | 0.971 | 0.961 | 0.888 | 0.911 | 0.803 | 0.091 | 0.614 |
| int4 | translate | hi | 0.971 | 0.992 | 0.977 | 0.793 | 0.775 | 0.001 | 0.560 |
| int4 | translate | zh | 0.971 | 0.900 | 0.827 | 0.863 | 0.697 | 0.148 | -0.616 |

## Figures

![F1_dlp_by_language.png](figs/F1_dlp_by_language.png)
![F1_flip_by_language.png](figs/F1_flip_by_language.png)
![F1_kl_by_language.png](figs/F1_kl_by_language.png)
![F2_english_pivot_B_l.png](figs/F2_english_pivot_B_l.png)
![F3_lens_probabilities_reference.png](figs/F3_lens_probabilities_reference.png)
![F4_patching_int4.png](figs/F4_patching_int4.png)
![F5_input_vs_output_language.png](figs/F5_input_vs_output_language.png)
![F6_keep_band_recovery.png](figs/F6_keep_band_recovery.png)
![F7_early_exit_accuracy_vs_depth.png](figs/F7_early_exit_accuracy_vs_depth.png)


## Appendix: full regression with controls

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:                    dlp   R-squared:                       0.119
Model:                            OLS   Adj. R-squared:                  0.115
Method:                 Least Squares   F-statistic:                     9.949
Date:                Wed, 02 Dec 2026   Prob (F-statistic):           2.06e-14
Time:                        05:23:36   Log-Likelihood:                 185.26
No. Observations:                2932   AIC:                            -342.5
Df Residuals:                    2918   BIC:                            -258.8
Df Model:                          13                                         
Covariance Type:              cluster                                         
=================================================================================================
                                    coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------
Intercept                         0.2399      0.164      1.461      0.144      -0.082       0.562
C(src, Treatment('en'))[T.fr]    -0.0273      0.019     -1.443      0.149      -0.064       0.010
C(src, Treatment('en'))[T.hi]     0.0344      0.070      0.493      0.622      -0.102       0.171
C(src, Treatment('en'))[T.zh]    -0.0081      0.015     -0.553      0.580      -0.037       0.021
C(tgt, Treatment('en'))[T.fr]    -0.0549      0.013     -4.138      0.000      -0.081      -0.029
C(tgt, Treatment('en'))[T.hi]    -0.0381      0.074     -0.514      0.608      -0.183       0.107
C(tgt, Treatment('en'))[T.zh]    -0.0654      0.029     -2.237      0.025      -0.123      -0.008
C(template)[T.1]                  0.0086      0.005      1.772      0.076      -0.001       0.018
ans_n_tokens                     -0.0118      0.020     -0.604      0.546      -0.050       0.026
ans_chars_per_token              -0.0068      0.006     -1.113      0.266      -0.019       0.005
src_n_tokens                     -0.0152      0.016     -0.943      0.346      -0.047       0.016
prompt_n_tokens                  -0.0039      0.004     -0.956      0.339      -0.012       0.004
base_lp                           0.2349      0.056      4.208      0.000       0.126       0.344
ws_token                          0.0728      0.039      1.878      0.060      -0.003       0.149
==============================================================================
Omnibus:                     2353.080   Durbin-Watson:                   1.963
Prob(Omnibus):                  0.000   Jarque-Bera (JB):           123523.265
Skew:                          -3.391   Prob(JB):                         0.00
Kurtosis:                      34.066   Cond. No.                     1.53e+03
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
[2] The condition number is large, 1.53e+03. This might indicate that there are
strong multicollinearity or other numerical problems.
```
