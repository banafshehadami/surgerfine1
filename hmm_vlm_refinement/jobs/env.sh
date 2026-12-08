# Shared settings for all jobs. Set CHOLEC80 to where you put the dataset (or export it before running).
export CHOLEC80=${CHOLEC80:-$HOME/datasets/cholec80}   # folder with videos/ phase_annotations/ tool_annotations/
export DATA=${DATA:-$PWD/data}                          # 1-fps frames go here (~10 GB)
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}               # Qwen2.5-VL-7B weights (~16 GB) download here
# Lab machine: conda env surg
source ~/miniconda3/etc/profile.d/conda.sh && conda activate surg
# or: source $PWD/.venv/bin/activate
