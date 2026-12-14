#!/bin/bash
# Linear probe of a vit_s_mix_pt_50ep_3xl40s checkpoint (SSv2 + K400 + Diving48 pretraining)
# on SSv2, K400 or Diving48, 1x A100. Submit from the repo root, one job per dataset:
#     sbatch --export=ALL,DATASET=ssv2     scripts/probe/vit_s_mix_pt_50ep_3xl40s_probe.sbatch
#     sbatch --export=ALL,DATASET=k400     --cpus-per-task=48 scripts/probe/vit_s_mix_pt_50ep_3xl40s_probe.sbatch
#     sbatch --export=ALL,DATASET=diving48 scripts/probe/vit_s_mix_pt_50ep_3xl40s_probe.sbatch
# (EP=<n> for another checkpoint; default 49 = final). Re-submitting the same EP/DATASET
# resumes from <out-dir>/last.pth.
#
# Same protocol as the SSv2 linear probes here and the p-salt datamix probes
# (configs/appendix-exp/probe-datamix/probe_teacher_mix_7c9c6266_{ssv2,k400,diving48}_allframes.yaml):
# mean-pool linear head, Adam lr 1e-3, 10 epochs, bs 128, 16 frames, frame_step 2, 224 px,
# same manifests (K400 train_labeled_nonempty / val_labeled, Diving48 train_v2 / test_v2).
#SBATCH --job-name=probe_vmae_mix
#SBATCH --partition=a100_short,radiology   # starts on whichever has a free A100 first
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32           # video decoding is the bottleneck; use 48 for K400
#SBATCH --mem=200G                   # 128G was OOM-killed (30 workers x 2 x 1.2 GB batches + pinned cache)
#SBATCH --time=3-00:00:00            # a100_short limit; K400 (241k train clips) is the slow one
#SBATCH --output=%x-%j.out

set -uo pipefail

EP=${EP:-49}
DATASET=${DATASET:?set DATASET=ssv2, k400 or diving48}

eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/videomae

cd "${SLURM_SUBMIT_DIR}"

D=/gpfs/scratch/sd6701/personal/salt/datasets
case "$DATASET" in
  ssv2)
    DATA=(--data-root $D/ssv2/20bn-something-something-v2
          --train-manifest $D/ssv2/labels/train.json --val-manifest $D/ssv2/labels/validation.json
          --labels-file $D/ssv2/labels/labels.json --num-classes 174) ;;
  k400)
    DATA=(--train-manifest $D/k400/train_labeled_nonempty.csv --val-manifest $D/k400/val_labeled.csv
          --num-classes 400) ;;
  diving48)
    DATA=(--train-manifest $D/diving48/train_v2_labeled.csv --val-manifest $D/diving48/test_v2_labeled.csv
          --num-classes 48) ;;
  *) echo "unknown DATASET=$DATASET (ssv2, k400, diving48)"; exit 1 ;;
esac

CK=/gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_mix_pt_50ep_3xl40s/checkpoint-${EP}.pth
PD=results/vmae_probe/mix_50ep_3xl40s_ep${EP}_linear_${DATASET}
NW=$(( SLURM_CPUS_PER_TASK - 2 ))
mkdir -p "$PD"

if [ ! -f "$CK" ]; then
    echo "checkpoint not found: $CK"; exit 1
fi
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  dataset: ${DATASET}  ckpt: ${CK}  workers: ${NW}"

export OMP_NUM_THREADS=1

RESUME=""
[ -f "$PD/last.pth" ] && RESUME="--resume"

python eval_vmae_probe.py --mode linear --head linear $RESUME \
  --checkpoint "$CK" "${DATA[@]}" \
  --frames 16 --frame-step 2 --img-size 224 \
  --epochs 10 --batch-size 128 --lr 1e-3 --num-workers "$NW" \
  --prefetch-factor 1 --no-pin-mem \
  --out-dir "$PD" \
  --wandb-run-name "linear_${DATASET}_vit_s_mix_pt_50ep_3xl40s_ep${EP}" \
  --wandb-tags "$DATASET" vit_s probe linear mix 50ep 3xl40s \
  >> "$PD.log" 2>&1
