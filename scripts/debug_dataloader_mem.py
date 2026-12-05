"""Run ONLY the pre-training DataLoader (no model, no GPU) and watch memory.

Tells us whether memory grows with the number of videos decoded (a leak in
decoding / augmentation) or stays flat (then the OOM comes from elsewhere).

Usage (same flags as training; extras below):
    python scripts/debug_dataloader_mem.py \
        --data_path /gpfs/.../pretrain_train.txt --batch_size 64 --num_sample 2 \
        --num_workers 32 --max_batches 600 --report_every 25

Takes the same arguments as run_mae_pretraining.py plus:
    --max_batches   stop after this many batches (default 600)
    --report_every  print memory every N batches (default 25)
"""
import os
import sys
import time
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

import run_mae_pretraining as rmp  # noqa: E402
from dataset import build_pretraining_dataset  # noqa: E402
from utils import multiple_pretrain_samples_collate  # noqa: E402


def pop_int(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        val = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return val
    return default


def cgroup_gb():
    try:
        cg = [l for l in open('/proc/self/cgroup')
              if l.startswith('0::') or 'memory' in l][0].strip().split(':')[2]
        for f in (f'/sys/fs/cgroup/memory{cg}/memory.usage_in_bytes',
                  f'/sys/fs/cgroup{cg}/memory.current'):
            if os.path.exists(f):
                return int(open(f).read()) / 2**30
    except Exception:
        pass
    return float('nan')


def tree_rss_gb():
    """Summed RSS of this process and all its children (DataLoader workers)."""
    me = os.getpid()
    total = 0
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            # comm field "(name)" may contain spaces/parens: parse after last ')'
            ppid = int(open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[1])
            if int(pid) == me or ppid == me:
                for line in open(f'/proc/{pid}/status'):
                    if line.startswith('VmRSS:'):
                        total += int(line.split()[1])
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            continue
    return total / 2**20


def shm_gb():
    st = os.statvfs('/dev/shm')
    return (st.f_blocks - st.f_bfree) * st.f_frsize / 2**30


def main():
    max_batches = pop_int('--max_batches', 600)
    report_every = pop_int('--report_every', 25)
    args = rmp.get_args()

    # same derived fields main() sets (ViT-S/16, tubelet 2)
    patch = 16
    args.window_size = (args.num_frames // args.tubelet_size,
                        args.input_size // patch, args.input_size // patch)
    args.patch_size = (patch, patch)

    dataset = build_pretraining_dataset(args)
    collate = (partial(multiple_pretrain_samples_collate, fold=False)
               if args.num_sample > 1 else None)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        collate_fn=collate,
        persistent_workers=True)

    print(f'videos={len(dataset)} batch={args.batch_size} '
          f'num_sample={args.num_sample} workers={args.num_workers}')
    print(f"{'batch':>6} {'videos':>8} {'cgroup_GB':>10} {'rss_GB':>8} "
          f"{'shm_GB':>7} {'clips/s':>8}")
    t0 = time.time()
    for i, (images, _, _) in enumerate(loader, 1):
        del images
        if i % report_every == 0 or i == 1:
            vids = i * args.batch_size
            print(f'{i:6d} {vids:8d} {cgroup_gb():10.1f} {tree_rss_gb():8.1f} '
                  f'{shm_gb():7.1f} {vids / (time.time() - t0):8.1f}',
                  flush=True)
        if i >= max_batches:
            break


if __name__ == '__main__':
    main()
