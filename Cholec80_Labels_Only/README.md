# Cholec80 labels-only reproduction

**Scope:** one prompt per full video, containing predicted phase IDs and durations only. All 19 LLMs, both SurgicalMamba and TCN, held-out Cholec80 videos 49–80 (32 videos per condition; sampled at 1 fps). No confidence scores, tools, anatomy, images, Viterbi or separate thinking-on comparison. Qwen3.5 thinking is off. The two raw-backbone controls use no LLM.

## Reproduce the results offline

From the extracted ZIP root, with Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_labels_only.py --write-csv reproduced.csv
```

This needs no GPU, cluster access, weights or API keys. The verifier rebuilds the prompt text from the packaged labels, checks the prompt hashes against all saved replies, applies the original strict output parser, and scores against the reference phase labels. It checks all 40 rows against `Cholec80_Labels_Only_Results.csv`. Invalid LLM replies keep the raw backbone labels. Metrics are strict, averaged equally across videos. F1@50 is an additional segment diagnostic, not one of the four primary metrics.

## Where the files are

- `raw_outputs/<model>/mamba.jsonl` and `raw_outputs/<model>/tcn.jsonl`: archived replies per LLM, 32 records in each file. `response` is the model's raw returned text before parsing; `valid` is the archived parser result. Invalid replies are kept. `raw_outputs/source_manifest.csv` identifies the original cluster path and job ID.
- `exact_prompts/{mamba,tcn}-labels.jsonl`: actual prompt text for every video.
- `inputs/`: phase labels predicted by the two original backbones and scoring references. No surgical frames, weights, or credentials are included. This package reproduces the **refinement** step, not video-to-phase inference or training.

## Run a fresh labels-only LLM test

`rerun_labels_only.py` previews by default. Only add `--execute` when you intend to launch inference. On the original UCF cluster use the already installed GPU environment and cached weights; run inside a CUDA GPU allocation:

```bash
PY="$HOME/llm_eval/open_models_20261106/env/modern_vlm_v1/venv/bin/python"
model=qwen3-vl-4b
checkpoint=$(awk -F '\t' -v m="$model" '$1==m {print $2}' whole_timeline_raw_panel/checkpoints.tsv)
test -d "$checkpoint" && "$PY" rerun_labels_only.py --model "$model" --backbone mamba --video video70 --checkpoint "$checkpoint" --out fresh/qwen4b-mamba-v70 --execute
```

Omit `--video` to run 32 prompts and use `--backbone tcn` for the other backbone. Use a new output directory. The runner saves new replies, frame-level predictions, and per-video scores without replacing the archive. On a new CUDA host use Python 3.11 and `python -m pip install -r requirements-gpu.txt` in a new environment. For a new weight download, install `requirements-download.txt`, then run `python download_weights.py --model qwen3-vl-4b --execute`; it pins the original revision. Janus also needs the upstream source at `~/Janus` (https://github.com/deepseek-ai/Janus; original checkout commit `1daa72fa409002d40931bd7b36a9280362469ead`).

For a hosted model, set your own provider key with `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`. For example:

```bash
python rerun_labels_only.py --model openai --backbone mamba --video video70 --out fresh/gpt-mamba-v70 --execute
```

Use aliases `openai`, `claude`, or `gemini`. Hosted calls can incur charges. Fresh responses need not match the archived replies; offline verification does not call providers.

## Optional comparison: Viterbi alone, no LLM

`Cholec80_Viterbi_Only_Results.csv` contains just two rows: SurgicalMamba →
Viterbi and TCN → Viterbi. It uses the same held-out 32 videos (49–80), the
same 76,757 one-second samples, and the same metric aggregation as the
labels-only table. F1@50 is included as a diagnostic, not a headline metric.
The original labels-only CSV and per-model raw replies are unchanged.

To reproduce both Viterbi rows from stored backbone probabilities (CPU only,
no GPU, checkpoint, API, or downloads beyond NumPy):

```sh
python -m pip install -r requirements.txt
python verify_viterbi_only.py --write-csv reproduced_viterbi_only.csv
```

The runner decodes each full video from its seven per-frame probabilities
using log emissions and the archived start and transition probabilities.
It checks every decoded timeline against the original before scoring against
ground truth. The probabilities used for the transition model were estimated
from ground-truth sequences in videos 01–40 with a 0.5 pseudocount, and the
transition weight (4.0) was selected on videos 41–48. The held-out labels are
used only for scoring and never enter the decoder. This bundle reproduces the
test rows with the frozen parameters; it does not refit them or rerun backbone
inference. `viterbi_only/decoder.py` is the original decoder function;
`viterbi_only/original_tcn_eval_viterbi.py` is the original fit/tune script
for provenance and expects the original train/validation prediction bundle,
not included here. `viterbi_only/frozen_config.json` records the frozen
parameters, their source splits, and the original validation sweep.
