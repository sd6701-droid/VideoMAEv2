#!/bin/bash
# Linear (or kNN) probe of a vit_s_ssv2_pt_50ep_2xl40s checkpoint on SSv2, 1x A100.
# Submit from the repo root, probing the final checkpoint (checkpoint-49.pth):
#     sbatch --export=ALL,EP=49 scripts/probe/vit_s_ssv2_pt_50ep_2xl40s_probe.sbatch
#     sbatch --export=ALL,EP=49,MODE=knn scripts/probe/vit_s_ssv2_pt_50ep_2xl40s_probe.sbatch
# Re-submitting the same EP/MODE resumes the linear probe from <out-dir>/last.pth.
#SBATCH --job-name=probe_vmae_50ep
#SBATCH --partition=a100_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32           # video decoding is the bottleneck
#SBATCH --mem=200G                   # 128G was OOM-killed (30 workers x 2 x 1.2 GB batches + pinned cache)
#SBATCH --time=1-00:00:00            # must fit the partition limit (sinfo -p a100_short -o "%P %l")
#SBATCH --output=%x-%j.out

set -uo pipefail

EP=${EP:-49}                 # final checkpoint of the 50-epoch run
MODE=${MODE:-linear}

eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/videomae

cd "${SLURM_SUBMIT_DIR}"

SSV2=/gpfs/scratch/sd6701/personal/salt/datasets/ssv2
VID=$SSV2/20bn-something-something-v2
CK=/gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_ssv2_pt_50ep_2xl40s/checkpoint-${EP}.pth
PD=results/vmae_probe/50ep_2xl40s_ep${EP}_${MODE}
NW=$(( SLURM_CPUS_PER_TASK - 2 ))
mkdir -p "$PD"

if [ ! -f "$CK" ]; then
    echo "checkpoint not found: $CK"; exit 1
fi
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  mode: ${MODE}  ckpt: ${CK}  workers: ${NW}"

export OMP_NUM_THREADS=1

RESUME=""
[ "$MODE" = linear ] && [ -f "$PD/last.pth" ] && RESUME="--resume"

python eval_vmae_probe.py --mode "$MODE" $RESUME \
  --checkpoint "$CK" --data-root "$VID" \
  --train-manifest $SSV2/labels/train.json \
  --val-manifest $SSV2/labels/validation.json \
  --labels-file $SSV2/labels/labels.json \
  --epochs 10 --batch-size 128 --lr 1e-3 --num-workers "$NW" \
  --prefetch-factor 1 --no-pin-mem \
  --out-dir "$PD" \
  --wandb-run-name "${MODE}_vit_s_ssv2_pt_50ep_2xl40s_ep${EP}" \
  --wandb-tags ssv2 vit_s probe "$MODE" 50ep 2xl40s \
  >> "$PD.log" 2>&1
