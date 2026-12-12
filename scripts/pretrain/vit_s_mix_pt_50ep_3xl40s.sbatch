#!/bin/bash
# VideoMAE V2 ViT-S pre-training on the SSv2 + K400 + Diving48 datamix, 50 epochs, 3x L40S,
# batch 32/GPU. Submit from the repo root:
#     sbatch scripts/pretrain/vit_s_mix_pt_50ep_3xl40s.sbatch
#
# auto_resume is on: if the time limit hits, run the same sbatch again and it continues
# from the newest checkpoint-N.pth (saved every 5 epochs; keep 3 GPUs so batch / LR match).
# The mix list is built on first run if missing (scripts/data/build_mix_pretrain_list.py).
#SBATCH --job-name=vit_s_mix_pt_50ep_3xl40s
#SBATCH --partition=gl40s_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:3
#SBATCH --cpus-per-task=48           # 15 video-decoding workers per GPU (decode is the bottleneck)
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00
#SBATCH --output=/gpfs/scratch/sd6701/personal/salt/work_dir/slurm-vit_s_mix_pt_50ep_3xl40s-%j.out  # parent dir must exist at submit

set -uo pipefail

eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/videomae

cd "${SLURM_SUBMIT_DIR}"

OUT=/gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_mix_pt_50ep_3xl40s
LIST=/gpfs/scratch/sd6701/personal/salt/datasets/mix_ssv2_k400_diving48/pretrain_train.txt
mkdir -p "$OUT"

if [ ! -s "$LIST" ]; then
    python scripts/data/build_mix_pretrain_list.py --out "$LIST" || { echo "building $LIST failed"; exit 1; }
fi

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
WORKERS=$(( SLURM_CPUS_PER_TASK / NGPU - 1 ))
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  GPUs: ${NGPU}  workers/GPU: ${WORKERS}  videos: $(wc -l < $LIST)"
echo "latest ckpt: $(ls -t $OUT/checkpoint-*.pth 2>/dev/null | head -1)"
if [ "$NGPU" -ne 3 ]; then echo "expected 3 GPUs, got $NGPU"; exit 1; fi

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# memory log in the background; stops when the job ends
bash scripts/monitor_mem.sh "$OUT/mem_${SLURM_JOB_ID}.log" 60 > /dev/null 2>&1 &

python scripts/run_from_yaml.py scripts/pretrain/vit_s_mix_pt_50ep_3xl40s.yaml \
  --num_workers "${WORKERS}" \
  >> "$OUT/train.log" 2>&1
