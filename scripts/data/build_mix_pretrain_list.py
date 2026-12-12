"""Build a VideoMAE V2 pre-training list for the SSv2 + K400 + Diving48 datamix.

Same videos as the p-salt datamix teacher
(configs/appendix-exp/teacher-datamix/teacher_mix_ssv2_k400_diving48_*.yaml):
    SSv2     168,913  (existing VideoMAE list, '<path> 0 -1')
    K400     241,232  (train_labeled_nonempty.csv, '<path> <label>')
    Diving48  15,027  (train_v2_labeled.csv,      '<path> <label>')

Each output line is
    <abs video path> 0 -1 <frame stride>
HybridVideoMAE reads the optional 4th column as that video's frame stride, so one list
can mix 12 fps SSv2 (stride 2, as in the SSv2-only runs) with ~30 fps K400 / Diving48
(stride 4, VideoMAE's Kinetics default) -- the VideoMAE V2 hybrid convention.

    python scripts/data/build_mix_pretrain_list.py \\
        --out /gpfs/scratch/sd6701/personal/salt/datasets/mix_ssv2_k400_diving48/pretrain_train.txt
"""
import argparse
import os
import sys

D = '/gpfs/scratch/sd6701/personal/salt/datasets'


def read_paths(path, kind):
    """VideoMAE list ('<path> 0 -1 ...') or '<path> <label>' csv -> list of video paths."""
    out = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            p = line.split(' ')[0] if kind == 'list' else line.rsplit(' ', 1)[0]
            if kind == 'csv' and n == 1 and not os.path.splitext(p)[1]:
                continue                                   # header row
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ssv2-list', default=f'{D}/ssv2/pretrain_train.txt')
    ap.add_argument('--k400-csv', default=f'{D}/k400/train_labeled_nonempty.csv')
    ap.add_argument('--diving48-csv', default=f'{D}/diving48/train_v2_labeled.csv')
    ap.add_argument('--ssv2-stride', type=int, default=2)
    ap.add_argument('--k400-stride', type=int, default=4)
    ap.add_argument('--diving48-stride', type=int, default=4)
    ap.add_argument('--check-exists', action='store_true', help='drop (and report) missing/empty files')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    sources = [('ssv2', args.ssv2_list, 'list', args.ssv2_stride),
               ('k400', args.k400_csv, 'csv', args.k400_stride),
               ('diving48', args.diving48_csv, 'csv', args.diving48_stride)]
    lines, total = [], 0
    for name, path, kind, stride in sources:
        paths = read_paths(path, kind)
        bad = [p for p in paths if not os.path.isabs(p) or ' ' in p]
        if bad:
            sys.exit(f'{name}: {len(bad)} paths are relative or contain spaces '
                     f'(VideoMAE splits on spaces), e.g. {bad[0]!r}')
        if args.check_exists:
            keep = [p for p in paths if os.path.isfile(p) and os.path.getsize(p) > 0]
            if len(keep) != len(paths):
                print(f'{name}: dropped {len(paths) - len(keep)} missing/empty files')
            paths = keep
        print(f'{name:9s} {len(paths):7d} videos  stride {stride}  ({path})')
        total += len(paths)
        lines += [f'{p} 0 -1 {stride}\n' for p in paths]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        f.writelines(lines)
    print(f'total     {total:7d} videos -> {args.out}')


if __name__ == '__main__':
    main()
