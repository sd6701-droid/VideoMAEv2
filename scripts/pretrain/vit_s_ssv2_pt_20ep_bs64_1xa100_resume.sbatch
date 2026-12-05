#!/bin/bash
# RESUME the bs64 20-epoch ViT-S SSv2 pre-training (wandb run 6e3f61sn).
# Submit from the repo root:
#     sbatch scripts/pretrain/vit_s_ssv2_pt_20ep_bs64_1xa100_resume.sbatch
#
# auto_resume loads the newest checkpoint-N.pth in $OUT and continues at epoch N+1.
# Anything trained after the last checkpoint is redone, so stop old runs right
# after a checkpoint is written.
# --no_pin_mem: turns off the pinned-host-memory cache that grew ~2 GB at a time
# in the main process (the cause of the OOM kills).
#SBATCH --job-name=vit_s_ssv2_bs64_resume
#SBATCH --partition=radiology
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=40
#SBATCH --mem=400G
#SBATCH --time=7-00:00:00
#SBATCH --output=/gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_ssv2_pt_20ep_bs64_1xa100/slurm-%j.out

set -uo pipefail

eval "$(conda shell.bash hook)"
conda activate videomae

cd "${SLURM_SUBMIT_DIR}"

OUT=/gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_ssv2_pt_20ep_bs64_1xa100
mkdir -p "$OUT"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  latest ckpt: $(ls -t $OUT/checkpoint-*.pth 2>/dev/null | head -1)"

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# memory log in the background; stops when the job ends
bash scripts/monitor_mem.sh "$OUT/mem_${SLURM_JOB_ID}.log" 30 > /dev/null 2>&1 &

python scripts/run_from_yaml.py scripts/pretrain/vit_s_ssv2_pt_20ep_1xa100.yaml \
  --epochs 20 --warmup_epochs 2 --save_ckpt_freq 1 \
  --batch_size 64 --num_workers 32 --no_pin_mem \
  --output_dir "$OUT" --log_dir "$OUT" \
  --wandb_run_name vit_s_ssv2_pt_20ep_bs64_1xa100 --wandb_run_id 6e3f61sn \
  --wandb_tags ssv2 vit_s pretrain 1xa100 20ep bs64 \
  >> "$OUT/train_${SLURM_JOB_ID}.log" 2>&1
