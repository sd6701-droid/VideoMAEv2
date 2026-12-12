#!/bin/bash
# ATTENTIVE probe (V-JEPA 2 / SALT protocol head) of a vit_s_ssv2_pt_50ep_2xl40s
# checkpoint on SSv2, 1x A100. Attentive sibling of vit_s_ssv2_pt_50ep_2xl40s_probe.sbatch.
#     sbatch --export=ALL,EP=49 scripts/probe/vit_s_ssv2_pt_50ep_2xl40s_attnprobe.sbatch
# Re-submitting the same EP resumes from <out-dir>/last.pth (all heads + optimizers + schedulers).
#
# Head = attentive_probe.AttentiveClassifier (exact port of p-salt
# src/models_v2/attentive_pooler.py): 3 self-attn blocks + cross-attn query block + Linear,
# one head per (lr, wd), AdamW + cosine -> 0, best head on val reported.
# SHARED PROTOCOL with the p-salt student probes
#   configs/eval_probe_50ep/probe_student50ep_{framelocal_T_bidir_decbidir,salt}_attnpool_allframes.yaml
# -- 10 epochs, bs 128, lr {1e-3,3e-4,1e-4} x wd {0.01,0.1}, 4 blocks, 12 heads,
# 16 frames, frame_step 2, 224 px, single view. Change one, change all.
#SBATCH --job-name=attnprobe_vmae_50ep
#SBATCH --partition=a100_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32           # video decoding is the bottleneck
#SBATCH --mem=200G                   # 128G was OOM-killed (30 workers x 2 x 1.2 GB batches + pinned cache)
#SBATCH --time=3-00:00:00            # a100_short limit; resubmit to continue if it runs out
#SBATCH --output=%x-%j.out

set -uo pipefail

EP=${EP:-49}                 # final checkpoint of the 50-epoch run

eval "$(conda shell.bash hook)"
conda activate /gpfs/scratch/sd6701/conda-envs/videomae

cd "${SLURM_SUBMIT_DIR}"

SSV2=/gpfs/scratch/sd6701/personal/salt/datasets/ssv2
VID=$SSV2/20bn-something-something-v2
CK=/gpfs/scratch/sd6701/personal/salt/work_dir/vit_s_ssv2_pt_50ep_2xl40s/checkpoint-${EP}.pth
PD=results/vmae_probe/50ep_2xl40s_ep${EP}_attnpool
NW=$(( SLURM_CPUS_PER_TASK - 2 ))
mkdir -p "$PD"

if [ ! -f "$CK" ]; then
    echo "checkpoint not found: $CK"; exit 1
fi
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  head: attentive_pooler  ckpt: ${CK}  workers: ${NW}"

export OMP_NUM_THREADS=1

RESUME=""
[ -f "$PD/last.pth" ] && RESUME="--resume"

python eval_vmae_probe.py --mode linear --head attentive_pooler $RESUME \
  --checkpoint "$CK" --data-root "$VID" \
  --train-manifest $SSV2/labels/train.json \
  --val-manifest $SSV2/labels/validation.json \
  --labels-file $SSV2/labels/labels.json \
  --num-probe-blocks 4 --pooler-num-heads 12 \
  --lr-sweep 1e-3 3e-4 1e-4 --wd-sweep 0.01 0.1 --warmup-epochs 0 \
  --epochs 10 --batch-size 128 --head-micro-batch 32 --num-workers "$NW" \
  --prefetch-factor 1 --no-pin-mem \
  --out-dir "$PD" \
  --wandb-run-name "attnpool_vit_s_ssv2_pt_50ep_2xl40s_ep${EP}" \
  --wandb-tags ssv2 vit_s probe attentive_pooler 50ep 2xl40s \
  >> "$PD.log" 2>&1
