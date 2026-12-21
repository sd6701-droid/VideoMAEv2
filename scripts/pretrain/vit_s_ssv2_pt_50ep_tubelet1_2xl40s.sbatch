#!/bin/bash
# VideoMAE V2 ViT-S pre-training on SSv2, 50 epochs, tubelet size 1, 2x L40S (gl40s_short, 24 h).
# Submit from the repo root:  sbatch scripts/pretrain/vit_s_ssv2_pt_50ep_tubelet1_2xl40s.sbatch
#
# auto_resume is on: if 24 h runs out, run the same sbatch again and it continues
# from the newest checkpoint-N.pth (keep 2 GPUs so the batch size / LR stay the same).
# Check node size first:  sinfo -p gl40s_short -o "%P %l %c %m %G"
#SBATCH --job-name=vit_s_ssv2_pt_50ep_tubelet1_2xl40s
#SBATCH --partition=gl40s_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=48           # 23 video-decoding workers per GPU (decode is the bottleneck)
#SBATCH --mem=256G                   # ~100-120 GB per GPU's loader; lower if the node has less RAM
#SBATCH --time=1-00:00:00
#SBATCH --output=/gpfs/scratch/sd6701/personal/salt/work_dir/slurm-vit_s_ssv2_pt_50ep_tubelet1_2xl40s-%j.out  # parent dir must exist at submit

set -uo pipefail

eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/videomae

cd "${SLURM_SUBMIT_DIR}"

OUT=/gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_ssv2_pt_50ep_tubelet1_2xl40s
mkdir -p "$OUT"

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
WORKERS=$(( SLURM_CPUS_PER_TASK / NGPU - 1 ))
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  GPUs: ${NGPU}  workers/GPU: ${WORKERS}"
if [ "$NGPU" -ne 2 ]; then echo "expected 2 GPUs, got $NGPU"; exit 1; fi
echo "latest ckpt: $(ls -t $OUT/checkpoint-*.pth 2>/dev/null | head -1)"

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# memory log in the background; stops when the job ends
bash scripts/monitor_mem.sh "$OUT/mem_${SLURM_JOB_ID}.log" 60 > /dev/null 2>&1 &

python scripts/run_from_yaml.py scripts/pretrain/vit_s_ssv2_pt_50ep_tubelet1_2xl40s.yaml \
  --num_workers "${WORKERS}" \
  >> "$OUT/train.log" 2>&1
