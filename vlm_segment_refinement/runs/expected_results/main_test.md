## Test videos 49–80 (tau = 0.8, prompt v2, order check on)

| Group | Method | Accuracy | Jaccard | Precision | Recall | Edit | F1@50 | Segments | Changed s | Corr. prec. | Regression | Net s | Queries | s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TCN | Raw backbone | 91.16 | 76.96 | 85.64 | 88.60 | 30.59 | 39.59 | 34 | 0 | – | – | 0 | – | – |
| TCN | Rules, same segments | 91.58 | 78.41 | 87.12 | 88.30 | 39.50 | 48.69 | 26 | 1300 | 62.00 | 31.46 | 397 | 866 | 0.00 |
| TCN | VLM text-only (v2) | 90.62 | 75.23 | 85.78 | 84.88 | 46.95 | 55.35 | 21 | 2175 | 46.21 | 46.53 | -7 | 866 | 2.75 |
| TCN | VLM text + frames (v2) | 90.10 | 71.06 | 83.73 | 81.67 | 43.28 | 52.86 | 21 | 2369 | 39.64 | 56.27 | -394 | 866 | 10.09 |
| TCN | Oracle, same segments + validator | 93.58 | 85.77 | 92.31 | 92.35 | 78.15 | 82.18 | 14 | 2176 | 98.07 | 0.41 | 2125 | 866 | 0.00 |
| TCN | Viterbi (teammate) | 91.77 | 80.97 | – | – | – | 84.37 | – | – | – | – | – | – | – |
| TCN | GPT whole-video + confidence (teammate) | 91.75 | 78.66 | – | – | – | 73.49 | – | – | – | – | – | – | – |
| SurgicalMamba | Raw backbone | 94.50 | 81.24 | 88.33 | 89.91 | 43.42 | 53.33 | 19 | 0 | – | – | 0 | – | – |
| SurgicalMamba | Rules, same segments | 94.75 | 82.31 | 89.55 | 90.03 | 50.23 | 59.30 | 17 | 200 | 89.50 | 2.50 | 174 | 412 | 0.00 |
| SurgicalMamba | VLM text-only (v2) | 94.16 | 81.28 | 90.24 | 89.13 | 55.10 | 63.69 | 14 | 910 | 31.32 | 59.12 | -253 | 412 | 2.57 |
| SurgicalMamba | VLM text + frames (v2) | 93.07 | 75.36 | 88.80 | 83.10 | 62.29 | 69.70 | 11 | 1895 | 26.60 | 67.02 | -766 | 412 | 9.33 |
| SurgicalMamba | Oracle, same segments + validator | 95.80 | 86.51 | 93.17 | 91.92 | 89.48 | 89.50 | 8 | 1101 | 96.55 | 2.45 | 1036 | 412 | 0.00 |
| SurgicalMamba | Viterbi (teammate) | 95.04 | 83.84 | – | – | – | 90.93 | – | – | – | – | – | – | – |
| SurgicalMamba | GPT whole-video + confidence (teammate) | 94.86 | 83.32 | – | – | – | 83.84 | – | – | – | – | – | – | – |

Teammate rows report accuracy, Jaccard and F1@50 only. Oracle = majority ground-truth phase per queried segment (upper bound for this trigger and candidate set; uses labels, not a method). Corr. prec. / Regression = share of changed seconds that became correct / were correct before.
