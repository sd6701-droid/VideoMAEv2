#!/bin/bash
# Linear (or kNN) probe of a vit_s_ssv2_pt_50ep_tubelet1_2xl40s checkpoint on SSv2, 1x A100.
# Submit from the repo root. Default = newest checkpoint-N.pth in the run folder:
#     sbatch scripts/probe/vit_s_ssv2_pt_50ep_tubelet1_2xl40s_probe.sbatch
#     sbatch --export=ALL,EP=49 scripts/probe/vit_s_ssv2_pt_50ep_tubelet1_2xl40s_probe.sbatch            # a specific one
#     sbatch --export=ALL,EP=49,MODE=knn scripts/probe/vit_s_ssv2_pt_50ep_tubelet1_2xl40s_probe.sbatch   # kNN instead
# Same protocol as the p-salt tubelet-1 teacher probe (05332252, linear, allframes): all 3136 tokens,
# 16 frames, frame_step 2, 10 epochs, bs 128, lr 1e-3, 28 workers, 1-batch prefetch.
# The frozen encoder runs in chunks of 32 clips: all 128 at once OOMs an 80 GB A100 (job 31310330).
# The head still trains on the full batch of 128.
# Re-submitting the same EP/MODE resumes the linear probe from <out-dir>/last.pth.
#SBATCH --job-name=probe_vmae_50ep_tube1
#SBATCH --partition=a100_short,radiology   # starts on whichever has a free A100 first
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32           # video decoding is the bottleneck
#SBATCH --mem=240G                   # 128G was OOM-killed (30 workers x 2 x 1.2 GB batches + pinned cache)
#SBATCH --time=3-00:00:00            # a100_short limit; resubmit with the same EP to resume
#SBATCH --output=%x-%j.out

set -uo pipefail

MODE=${MODE:-linear}

eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/videomae

cd "${SLURM_SUBMIT_DIR}"

SSV2=/gpfs/scratch/sd6701/personal/salt/datasets/ssv2
VID=$SSV2/20bn-something-something-v2
RUN=/gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_ssv2_pt_50ep_tubelet1_2xl40s
# EP unset -> highest-numbered checkpoint (49 = end of training)
EP=${EP:-$(ls "$RUN" | sed -nE 's/^checkpoint-([0-9]+)\.pth$/\1/p' | sort -n | tail -1)}
if [ -z "$EP" ]; then echo "no checkpoint-N.pth in $RUN"; exit 1; fi
CK=$RUN/checkpoint-${EP}.pth
PD=results/vmae_probe/50ep_tubelet1_2xl40s_ep${EP}_${MODE}
NW=$(( SLURM_CPUS_PER_TASK - 4 ))   # 28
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
  --head linear --num-classes 174 --frames 16 --frame-step 2 --img-size 224 \
  --epochs 10 --batch-size 128 --lr 1e-3 --num-workers "$NW" \
  --prefetch-factor 1 --no-pin-mem --encode-micro-batch 32 \
  --out-dir "$PD" \
  --wandb-run-name "${MODE}_vit_s_ssv2_pt_50ep_tubelet1_2xl40s_ep${EP}" \
  --wandb-tags ssv2 vit_s probe "$MODE" 50ep 2xl40s tubelet1 \
  >> "$PD.log" 2>&1
