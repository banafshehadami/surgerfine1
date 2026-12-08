# Can Language Models Improve Surgical Phase Prediction? Training-Free LLM and VLM Refinement on Cholec80

CAP 5516 team project. Banafsheh Adami, Qingyang Liu, Shajedul Hasan Arman, University of Central Florida.

A phase model labels every second of a laparoscopic cholecystectomy video with one of seven phases. We keep that
model frozen and test whether language models can correct its mistakes **without any retraining**:

- **Whole-video LLM refiner:** one prompt per video with the predicted phase timeline (phase IDs and durations);
  the LLM returns a corrected timeline. 19 LLMs, open and hosted.
- **Segment VLM refiner:** a vision-language model (Qwen2.5-VL-7B) reviews only predicted segments shorter than
  60 s, with and without video frames; a rule-based validator decides whether each relabel is applied.
- **HMM + segment VLM refiner with reference frames:** Qwen2.5-VL (3B, or 7B in 4-bit) reviews doubtful segments of
  the HMM-smoothed TCN timeline, with frames from the segment and one labelled reference frame per candidate phase.
- **References:** raw predictions, Viterbi decoding, rules, and a label-using upper bound.

All methods are scored on the same 32 held-out test videos (49–80), 76,757 one-second samples per backbone.

---

## Repository layout and who made what

```
surgerfine1-main/
├── README.md                     this file
├── requirements.txt              CPU environment for all offline reproduction steps
├── hmm_vlm_refinement/           ResNet-50 + causal MS-TCN training, baselines (median, mode, HMM), HMM + VLM
│                                 refinement with reference frames, bootstrap, ablations, audit → hmm_vlm_refinement/README.md
├── Cholec80_Labels_Only/         whole-video LLM refiner (19 LLMs) and Viterbi  → Cholec80_Labels_Only/README.md
└── vlm_segment_refinement/       segment VLM refiner with validator             → vlm_segment_refinement/README.md
```

SurgicalMamba inference code: to be added by S. H. Arman.

**Branches:** `main` = all parts; `banafsheh` = HMM + VLM refinement (B. Adami); `teammates` = whole-video LLM
refiner and segment VLM refiner.

| Part | Created by | Uses (not modified, not redistributed) |
|---|---|---|
| ResNet-50 + causal MS-TCN backbone, baselines (median, mode, HMM), metrics (`hmm_vlm_refinement/`) | B. Adami (with Q. Liu, weeks 1–2). Own reimplementation in the style of TeCNO / MS-TCN; no code copied | PyTorch, torchvision ResNet-50 ImageNet weights |
| SurgicalMamba backbone | S. H. Arman (inference code: to be added) | SurgicalMamba source (pinned commit) and released checkpoint, downloaded at run time; `mamba_ssm` wheel |
| Whole-video LLM refiner (19 LLMs) and Viterbi (`Cholec80_Labels_Only/`) | Team: prompts, runners, parser, verifier, Viterbi decoder and saved replies (TODO: team to confirm individual credit) | Open LLM weights from Hugging Face (pinned revisions in `model_revisions.tsv`), hosted APIs, Janus source for the Janus models |
| Segment VLM refiner (`vlm_segment_refinement/`) | Method and validator design: B. Adami; implementation, Ollama runs with/without frames, validator statistics, oracle analysis: S. H. Arman | Qwen2.5-VL-7B through Ollama or Hugging Face transformers |
| HMM + VLM refinement with reference frames, bootstrap, ablations, audit (`hmm_vlm_refinement/`) | B. Adami | Qwen2.5-VL-3B / 7B-Instruct through Hugging Face transformers, bitsandbytes 4-bit |

No third-party source code is included in this repository, so there are no third-party license files to carry.
Downloaded components keep their own terms: Cholec80 is CC BY-NC-SA 4.0 (non-commercial); model weights follow
their model cards (Llama 3.2 requires accepting Meta's license on Hugging Face); the SurgicalMamba repository has
no license file, so its code is fetched from GitHub rather than copied here.

---

## 1. Installation

Offline reproduction needs only a CPU and Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional environments for re-running models (details in each part's README):

| To re-run | Environment |
|---|---|
| TCN training / inference, HMM + VLM refinement | `pip install -r hmm_vlm_refinement/requirements.txt` (PyTorch, one GPU; 16 GB is enough for the 7B model in 4-bit) |
| SurgicalMamba inference | SurgicalMamba inference code: to be added by S. H. Arman |
| Open LLMs (whole-video) | Linux, Python 3.11, CUDA 12.6, `Cholec80_Labels_Only/requirements-gpu.txt`, 48–80 GB GPU |
| Hosted LLMs | your own `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` (never stored in this repository) |
| Segment VLM | Ollama with `qwen2.5vl:7b` (any Mac or PC), or an NVIDIA GPU with ≥ 24 GB |

`ffmpeg` is needed for any step that reads video.

---

## 2. Data preparation

No videos, frames, model weights or keys are included. What is included:

- frozen phase predictions of both backbones (all refiners start from these);
- ground-truth phase labels for test videos 49–80 in `Cholec80_Labels_Only/inputs/ground_truth/`;
- all saved LLM/VLM replies, prompts and settings needed to rescore every result.

Cholec80 (80 videos, 7 phases, 7 tools) comes from CAMMA: https://camma.unistra.fr/datasets/ (request access,
CC BY-NC-SA 4.0). Split used everywhere: train 1–40, validation 41–48, test 49–80, 1 frame per second.

```bash
cd vlm_segment_refinement
# labels for videos 41–80 only (small text files, no videos):
python scripts/download_cholec80.py --ids 41-80 --annotations-only --workers 16
python scripts/make_labels.py --ids 41-80                     # → data/labels/videoXX.csv
# videos and 1 fps frames, only needed to re-run models (tens of GB; check sizes with --list):
python scripts/download_cholec80.py --ids 41-80 --annotations --workers 16
python scripts/extract_frames.py --ids 41-80                  # → data/frames/videoXX/000000.jpg (448×252)
```

The downloader fetches single files from the official ZIP with HTTP byte ranges, resumes after interruption and
checks every file's CRC. For TCN training, the full dataset is needed (`hmm_vlm_refinement/scripts/prepare_cholec80.py`).

---

## 3. Training

Only the TCN was trained by the team. SurgicalMamba uses the authors' released checkpoint, and both refiners are
training-free.

```bash
cd hmm_vlm_refinement
python scripts/prepare_cholec80.py --root /path/to/cholec80 --out data --size 250 --workers 8
python scripts/train_framenet.py --data data --out runs/base --epochs 4 --batch 64    # ResNet-50, ~1–2 h on 1 GPU
python scripts/train_tcn.py --base runs/base --data data --epochs 100                  # causal MS-TCN, minutes
```

Checkpoints are selected on validation videos 41–48. The trained checkpoints are not distributed; the exact
predictions they produced are included (see `hmm_vlm_refinement/README.md` for the full pipeline: `jobs/01_base.slurm`).

---

## 4. Inference (re-running the models)

```bash
# Phase models → per-second predictions (.npz)
python hmm_vlm_refinement/scripts/train_tcn.py ...             # writes runs/base/pred_tcn/ (see above)
# SurgicalMamba inference code: to be added by S. H. Arman.

# HMM + VLM refinement with reference frames: see hmm_vlm_refinement/README.md (jobs/04_val_improve.sh, jobs/05_test_improve.sh)

# Whole-video LLM refiner: one model, one backbone (preview without --execute)
cd Cholec80_Labels_Only
python download_weights.py --model qwen3-vl-4b --execute
python rerun_labels_only.py --model qwen3-vl-4b --backbone mamba --checkpoint <snapshot path> --out fresh/q4b-mamba --execute
python rerun_labels_only.py --model gemini --backbone tcn --out fresh/gemini-tcn --execute     # needs GEMINI_API_KEY

# Segment VLM refiner (Ollama), frozen settings
cd vlm_segment_refinement
ollama pull qwen2.5vl:7b && ollama create qwen2.5vl-8k -f Modelfile
VLM="--backend openai --base-url http://localhost:11434/v1 --model qwen2.5vl-8k"
python scripts/query_vlm.py --packets runs/packets/tcn_test.jsonl --out runs/tcn_test_full_v2 $VLM --prompt v2 --inputs full
python scripts/apply_decisions.py --packets runs/packets/tcn_test.jsonl --responses runs/tcn_test_full_v2 --tau 0.8
```

Fresh replies from LLMs/VLMs can differ from the saved ones (provider updates, quantization, hardware).

---

## 5. Evaluation: reproduce the main results (CPU only, a few minutes)

```bash
cd Cholec80_Labels_Only
python verify_labels_only.py --write-csv reproduced.csv            # 40 rows: 19 LLMs × 2 backbones + raw
python verify_viterbi_only.py --write-csv reproduced_viterbi.csv   # Viterbi rows
cd ../vlm_segment_refinement                                       # needs data/labels (section 2)
python scripts/make_tables.py                                      # → runs/results/*.md, *.csv
diff runs/results/main_test.md runs/expected_results/main_test.md
```

Expected console output: `PASS: 40 rows; 1216 raw replies checked, 897 usable; all metrics match at six decimals`
and `PASS: 64 decoded timelines match the originals exactly; both metric rows match at six decimals`, and no
difference for `main_test.md`. These scripts rebuild the prompts, check prompt hashes against the saved replies,
re-apply the parsers and validator, and rescore against the labels; they never call a model.

Metrics: accuracy, and per-phase precision, recall and Jaccard computed within each video and averaged over videos;
strict boundaries (no ±10 s tolerance). F1@50 (segmental F1 at 50% overlap) is a timeline-quality diagnostic.

---

## 6. Expected results (test videos 49–80)

Accuracy / Jaccard / precision / recall, and F1@50, in %:

| Method | SurgicalMamba | F1@50 | TCN | F1@50 |
|---|---|---|---|---|
| Raw predictions | 94.50 / 81.24 / 88.33 / 89.91 | 53.33 | 91.16 / 76.96 / 85.64 / 88.60 | 39.59 |
| Viterbi decoding | 95.04 / 83.84 / 91.90 / 90.75 | 90.93 | 91.77 / 80.97 / 89.64 / 90.13 | 84.37 |
| Whole-video LLM, best (Gemini 3.1 Pro Preview, labels only) | 95.43 / 84.21 / 91.17 / 90.92 | 92.34 | 93.24 / 79.94 / 87.62 / 89.74 | 85.66 |
| Segment VLM, text only (Qwen2.5-VL-7B) | 94.16 / 81.28 / 90.24 / 89.13 | 63.69 | 90.62 / 75.23 / 85.78 / 84.88 | 55.35 |
| Segment VLM, text + frames | 93.07 / 75.36 / 88.80 / 83.10 | 69.70 | 90.10 / 71.06 / 83.73 / 81.67 | 52.86 |
| Segment relabel with true labels (upper bound, not a method) | 95.80 / 86.51 / 93.17 / 91.92 | 89.50 | 93.58 / 85.77 / 92.31 / 92.35 | 82.18 |

Full tables: `Cholec80_Labels_Only/Cholec80_Labels_Only_Results.csv` (all 19 LLMs, usable-reply counts),
`Cholec80_Labels_Only/Cholec80_Viterbi_Only_Results.csv`, `vlm_segment_refinement/runs/expected_results/`
(VLM main table, validation ablations, validator decisions, help/hurt analysis),
`hmm_vlm_refinement/results/` (TCN baselines, HMM + VLM refinement, paired bootstrap, ablations).

Main findings: the best text-only LLM (Gemini) improves on both raw backbones and is close to Viterbi (higher
Jaccard on SurgicalMamba, lower on TCN), but most of the 19 LLMs do not improve on the raw predictions; giving raw frames to a local 7B VLM lowered per-second metrics; and
the gap to the upper bound shows that the bottleneck is the model's judgement, not which segments are reviewed.

### HMM + segment VLM refinement with reference frames (`hmm_vlm_refinement/`)

TCN backbone smoothed with an HMM; the VLM refines the HMM timeline. Accuracy, Edit score and segmental F1@25, in %
(test videos 49–80):

| Method | Acc | Edit | F1@25 |
|---|---|---|---|
| HMM | 90.8 | 68.1 | 78.6 |
| HMM + VLM (Qwen2.5-VL-7B, 4-bit) + 1 reference frame per phase | 91.0 | 79.5 | 87.2 |
| Difference (paired bootstrap over 32 test videos) | +0.17 [-1.13, +1.48], p = 0.80 | +11.4 [5.7, 16.8], p < 0.001 | +8.6 [5.2, 12.0], p < 0.001 |

Edit and F1@25 improve significantly; accuracy does not, and a mode filter on the TCN remains the most accurate
(91.7). Full tables: `hmm_vlm_refinement/results/`.

---

## 7. Final configurations and random seeds

| Component | Final configuration |
|---|---|
| TCN (`hmm_vlm_refinement/`) | ResNet-50 (ImageNet-1K V2), 4 epochs, batch 64, lr 1e-4; causal MS-TCN 2×10 layers, 64 ch, 100 epochs, lr 5e-4; best validation checkpoint. No fixed seed in the original run |
| SurgicalMamba | released `cholec80_release.pt`, upstream commit `f7708e7f…`, 1 fps, 224×224; no training |
| Viterbi | transitions estimated from ground truth of videos 1–40 (pseudocount 0.5); transition weight 4.0 chosen on videos 41–48 (`Cholec80_Labels_Only/viterbi_only/frozen_config.json`) |
| Whole-video LLMs | labels-only prompt (`exact_prompts/`); open models: greedy decoding, JSON-grammar-constrained output (xgrammar), Qwen3.5 thinking off, pinned revisions (`model_revisions.tsv`); hosted models: provider defaults, with low reasoning effort for Claude and Gemini and JSON-schema output where offered (`whole_timeline_raw_panel/provider.py`); invalid replies keep the raw labels |
| HMM + VLM with reference frames | Qwen2.5-VL-7B-Instruct, bitsandbytes 4-bit, 1 labelled reference frame per candidate phase (training videos, seed 0), prompt v1, threshold 0.8, segments < 60 s, on the HMM timeline; settings fixed on validation videos 41–48 before the test run |
| Segment VLM | Qwen2.5-VL-7B-Instruct, 4-bit Q4_K_M via Ollama, context 8,192; segments < 60 s; prompt v2; validator τ = 0.8 with phase-order check; greedy decoding, seed 0; settings frozen on validation videos 41–48 before one test run (`vlm_segment_refinement/runs/expected_results/settings.json`) |

---

## 8. Citations

- Cholec80: A. P. Twinanda et al., "EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos,"
  IEEE TMI, 2017. https://camma.unistra.fr/datasets/
- SurgicalMamba: S. Oh and S. Sun, "SurgicalMamba: Dual-Path SSD with State Regramming for Online Surgical Phase
  Recognition," arXiv:2605.14889, 2026. https://github.com/sukjuoh/Surgical-Mamba
- TeCNO: T. Czempiel et al., "TeCNO: Surgical Phase Recognition with Multi-Stage Temporal Convolutional Networks,"
  MICCAI, 2020. MS-TCN: Y. A. Farha and J. Gall, CVPR, 2019. ResNet: K. He et al., CVPR, 2016.
- Qwen2.5-VL: S. Bai et al., "Qwen2.5-VL Technical Report," 2025. https://github.com/QwenLM/Qwen2.5-VL
- Open LLMs: exact Hugging Face repositories and revisions in `Cholec80_Labels_Only/model_revisions.tsv`;
  Janus: https://github.com/deepseek-ai/Janus. Tools: Hugging Face transformers, xgrammar, Ollama, remotezip.

This is a research prototype for offline video annotation, not a clinical system.
