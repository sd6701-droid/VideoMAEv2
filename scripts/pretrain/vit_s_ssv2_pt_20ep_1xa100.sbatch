#!/bin/bash
# VideoMAE V2 ViT-S pre-training on SSv2, 20 epochs, 1x A100 (BigPurple).
# Submit from the repo root:  sbatch scripts/pretrain/vit_s_ssv2_pt_20ep_1xa100.sbatch
#
# Batch size: on V100 16GB, batch 8 x 2 views uses ~60% (~9.6GB, ~1-1.2GB per batch unit).
# A100 80GB: 32 per GPU uses ~38GB, plenty of headroom. On a 40GB A100 drop to --batch_size 24.
# LR is auto-scaled by total batch size (lr * bs / 256) in run_mae_pretraining.py.
# NOTE: the videomae-l40s env (PyTorch 2.x) also runs on A100 (sm_80).
#SBATCH --job-name=vit_s_ssv2_pt_20ep_1xa100
#SBATCH --partition=radiology               # BigPurple A100 nodes: 160 CPUs, ~1TB RAM, 4x A100 80GB, 28-day limit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1                   # <-- match the gres string sinfo shows
#SBATCH --cpus-per-task=40           # 1/4 of a node; data loading (video decode) is the bottleneck
#SBATCH --mem=200G                  # each worker prefetches 2 batches: 39 x 2 x ~1.2GB at bs64
#SBATCH --time=2-00:00:00            # 20 epochs; resubmit to resume if it runs out
#SBATCH --output=%x-%j.out

set -euo pipefail

eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/videomae-l40s

cd "${SLURM_SUBMIT_DIR}"

mkdir -p /gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_ssv2_pt_20ep_1xa100

# use however many GPUs Slurm actually gave us
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
WORKERS=$(( SLURM_CPUS_PER_TASK / NGPU - 1 ))
echo "GPUs: ${NGPU}, data workers per GPU: ${WORKERS}"

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
# export WANDB_MODE=offline         # uncomment if compute nodes have no internet

# --auto_resume is on by default: resubmitting continues from the last
# checkpoint-<epoch>.pth in output_dir. Keep the same GPU count when resuming.
# --save_ckpt_freq 1 -> checkpoint-0.pth ... checkpoint-19.pth, one after every epoch.
# All training settings (incl. wandb) live in the yaml; flags here override it.
python scripts/run_from_yaml.py scripts/pretrain/vit_s_ssv2_pt_20ep_1xa100.yaml \
  --num_workers "${WORKERS}" \
  --wandb_run_name "vit_s_ssv2_pt_20ep_1xa100_${SLURM_JOB_ID}"
