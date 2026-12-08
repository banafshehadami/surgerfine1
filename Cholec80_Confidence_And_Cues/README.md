# Cholec80: confidence and visual cues (one prompt per video)

This package uses the same layout as the labels-only release. It includes two retrospective whole-video conditions, with no Viterbi, images in the LLM prompt, or special Qwen thinking-on runs:

| Method flag | What the LLM sees |
| --- | --- |
| `scores` | Consecutive predicted phase runs; each run includes its mean predicted-phase score and the strongest alternate phase and mean score. These are not per-frame inputs or calibrated probabilities. |
| `objects` | The same confidence prompt plus YOLO tool presence summarized as runs of tool-code bitmasks, and DeepLabV3 tissue/anatomy presence summarized as named time intervals. The prompt defines the tool codes. It receives neither images nor masks. |

Both use SurgicalMamba and externally supplied TCN predictions on 32 held-out Cholec80 videos (49–80) at 1 Hz. The models return phase-duration segments; an invalid, missing or wrong-length response falls back to the raw backbone. Metrics are strict (no boundary tolerance), averaged across videos. F1@50 is a supplemental diagnostic where originally reported; the four main metrics are Accuracy, Jaccard, Precision and Recall.

## Verify the original results (CPU, no keys, weights or videos)

From this directory, use Python 3.10 or newer:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_confidence_and_cues.py --write-csv reproduced.csv
```

The verifier rebuilds the exact prompts from saved backbone probabilities and cue arrays, checks their SHA-256 against every archived reply, reparses the replies, and recomputes the 78 result rows (76 LLM rows plus 2 raw controls). Replies are under `raw_outputs/<model>/<backbone>-<method>.jsonl`; `raw_outputs/source_manifest.csv` records cluster job IDs and source paths. `exact_prompts/` contains the literal held-out prompt text. `object_cues_full/{yolo,anatomy}/` includes the archived numeric cues. No TCN checkpoint or raw videos are included.

## Generate fresh LLM replies

Open-weight inference requires Linux CUDA. Reuse the existing GPU environment where possible; `requirements-gpu.txt` documents the original Python 3.11/CUDA 12.6 package pins for a clean environment. The GPU dependency install has not been retested. Janus also needs the upstream source checked out at `~/Janus`. On a new machine install `requirements-download.txt`, then get the pinned snapshot with `python download_weights.py --model qwen3-vl-4b --execute` (omit `--execute` to preview).

```sh
# Dry run: check prompt manifest, no weights loaded and no API calls.
python rerun_refiner.py --model qwen3-vl-4b --backbone mamba --method scores --video video70

# Fresh inference from a local checkpoint; run inside a GPU allocation.
python rerun_refiner.py --model qwen3-vl-4b --backbone mamba --method scores --video video70 \
  --checkpoint /path/to/cached/checkpoint --out runs/qwen4b-mamba-scores --execute

# Hosted example, after setting your own OPENAI_API_KEY in the environment.
python rerun_refiner.py --model openai --backbone mamba --method objects --video video70 \
  --out runs/gpt-mamba-cues --execute
```

Change `--method` to `scores` or `objects`, `--backbone` to `mamba` or `tcn`, and omit `--video` to run all 32. Use new output directories. The 16 open IDs are in `model_revisions.tsv`, along with pinned source revisions; hosted IDs are `openai`, `claude`, and `gemini`. Hosted runs incur provider charges and aren’t guaranteed byte-identical to historical replies.

## Optional: regenerate detector inputs from the original frames

Not needed for replay or LLM inference: the prompt manifests and detector caches are already included. The archived detector launch and code live in `object_cues_full/` for provenance. The runnable held-out-only copies are in `generate_cues/`. Use a CUDA machine and a Cholec80 frame ZIP at `datasets/Cholec80_frames_videos_41-80_1fps.zip`, with entries such as `frames/video49/000000.jpg`. This ZIP is not included. Use the shared frame archive or prepare the identical 1 Hz input. The extraction scripts read members directly; there is no need to unpack the dataset.

```sh
python -m pip install -r requirements-cues.txt
mkdir -p weights
curl -fL https://huggingface.co/cesaraha/yolov8s-surgical-instrument-detection-cholec80/resolve/c1f30aa/yolov8s_cholec80.pt -o weights/yolo.pt
curl -fL https://github.com/mhjd/cholecseg8k-deeplabv3/releases/download/deeplabv3-baseline-checkpoint/best_deeplabv3_resnet50.pth -o weights/deeplab.pth
printf '%s\n' 'd6b0512e4f8fbc4a6d66689c25c76a2deb35baab69a237ba154896f942fd3c09  weights/yolo.pt' '3e30b6aba22ca81fa1a468dae0dfb80f1e1d0efb3ff3285000d0fb1e9a12ff9c  weights/deeplab.pth' | sha256sum -c -
python generate_cues/full_yolo.py detect generated/yolo weights/yolo.pt
python generate_cues/full_anatomy.py predict generated/anatomy weights/deeplab.pth
python verify_confidence_and_cues.py --yolo generated/yolo --anatomy generated/anatomy
```

YOLO uses a 0.25 detection cutoff; anatomy presence requires 0.5% predicted pixel coverage. The verifier checks whether regenerated cue text is identical to the original. The optional CUDA cue re-extraction commands were not run during packaging; only the replay from frozen inputs and the inference dry runs were checked.
