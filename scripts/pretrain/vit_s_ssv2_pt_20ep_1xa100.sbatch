#!/bin/bash
# VideoMAE V2 ViT-S pre-training on SSv2, 20 epochs, 1x A100 (BigPurple).
# Submit from the repo root:  sbatch scripts/pretrain/vit_s_ssv2_pt_20ep_1xa100.sbatch
#
# Batch size: on V100 16GB, batch 8 x 2 views uses ~60% (~9.6GB, ~1-1.2GB per batch unit).
# A100 80GB: 32 per GPU uses ~38GB, plenty of headroom. On a 40GB A100 drop to --batch_size 24.
# LR is auto-scaled by total batch size (lr * bs / 256) in run_mae_pretraining.py.
# NOTE: the videomae-l40s env (PyTorch 2.x) also runs on A100 (sm_80).
#SBATCH --job-name=vit_s_ssv2_pt_20ep_1xa100
#SBATCH --partition=a100_short              # BigPurple A100 partition (check: sinfo -o "%P %l %G" | grep a100)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1                   # <-- match the gres string sinfo shows
#SBATCH --cpus-per-task=16           # 15 video-decoding workers for the one GPU
#SBATCH --mem=64G
#SBATCH --time=24:00:00              # ~12-16 h expected for 20 epochs on 1x A100; must fit the partition limit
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
