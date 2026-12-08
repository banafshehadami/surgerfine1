## Validation videos 41–48, TCN (tau = 0.8 unless stated)

| Group | Method | Accuracy | Jaccard | Precision | Recall | Edit | F1@50 | Segments | Changed s | Corr. prec. | Regression | Net s | Queries | s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Reference | Raw TCN | 91.64 | 77.62 | 87.91 | 87.82 | 28.85 | 35.90 | 28 | 0 | – | – | 0 | – | – |
| Reference | Rules, same segments | 92.16 | 78.80 | 89.11 | 88.02 | 39.69 | 47.30 | 21 | 351 | 64.10 | 35.90 | 99 | 166 | 0.00 |
| Reference | Oracle, same segments + validator | 95.36 | 88.54 | 93.99 | 93.69 | 84.83 | 84.70 | 9 | 790 | 97.59 | 1.52 | 759 | 166 | 0.00 |
| Prompt v1 | Text-only | 90.03 | 70.52 | 84.39 | 79.11 | 41.99 | 43.07 | 20 | 1183 | 33.98 | 61.62 | -327 | 166 | 3.55 |
| Prompt v1 | Text + frames | 90.86 | 71.52 | 84.09 | 79.84 | 52.94 | 53.58 | 16 | 1286 | 42.46 | 50.93 | -109 | 166 | 11.03 |
| Prompt v2 | Text-only (all text inputs) | 92.35 | 79.90 | 90.17 | 88.21 | 57.71 | 63.63 | 14 | 799 | 56.45 | 39.67 | 134 | 166 | 2.74 |
| Prompt v2 | Text + frames | 91.96 | 79.09 | 89.75 | 87.70 | 49.76 | 53.78 | 16 | 609 | 50.74 | 39.08 | 71 | 166 | 10.38 |
| Prompt v2 | Frames only (image-only) | 91.27 | 76.94 | 87.97 | 85.59 | 37.90 | 43.09 | 22 | 379 | 32.45 | 44.59 | -46 | 166 | 8.77 |
| Ablation (text-only v2) | − confidence | 91.31 | 73.10 | 84.48 | 82.43 | 56.33 | 56.17 | 13 | 899 | 44.94 | 49.28 | -39 | 166 | 2.47 |
| Ablation (text-only v2) | − timeline | 92.18 | 77.60 | 89.73 | 85.67 | 63.65 | 62.24 | 12 | 983 | 50.97 | 38.56 | 122 | 166 | 2.22 |
| Ablation (text-only v2) | − rules | 91.45 | 76.33 | 87.07 | 85.71 | 46.96 | 49.87 | 18 | 418 | 45.45 | 54.07 | -36 | 166 | 2.78 |
| Ablation (text-only v2) | − tool probabilities | 91.21 | 75.76 | 86.51 | 85.58 | 38.82 | 47.20 | 20 | 577 | 38.47 | 59.79 | -123 | 166 | 2.57 |
| Validator ablation | Text-only v2, no order check | 92.35 | 79.90 | 90.17 | 88.21 | 57.71 | 63.63 | 14 | 799 | 56.45 | 39.67 | 134 | 166 | 2.74 |
| Validator ablation | Text + frames v2, no order check | 92.05 | 79.17 | 89.82 | 87.76 | 50.42 | 54.13 | 16 | 651 | 52.23 | 38.25 | 91 | 166 | 10.38 |
| Validator ablation | Text-only v2, no confidence threshold (tau 0) | 92.04 | 79.00 | 90.01 | 87.40 | 64.68 | 67.06 | 12 | 885 | 51.53 | 44.97 | 58 | 166 | 2.74 |
| Validator ablation | Text + frames v2, tau 0 | 91.99 | 79.18 | 89.76 | 87.77 | 53.26 | 56.06 | 16 | 615 | 50.89 | 38.86 | 74 | 166 | 10.38 |

Validation was used to choose the prompt version and tau, so these numbers are optimistic; the TCN checkpoint was also selected on validation.
