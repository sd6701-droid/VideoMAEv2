"""
Frozen-encoder evaluation of VideoMAEv2 on SSv2: linear probe + kNN probe.
Port of the V-JEPA protocol (vjepa_probe.py / ssv2_knn.py) so numbers are comparable.

PLAN
====
Shared front half (both modes)
  1. parse_args / load_yaml_config : yaml keys = CLI flags with '-' -> '_', CLI overrides yaml.
  2. build_encoder                 : rebuild the pretraining model (models/modeling_pretrain, e.g.
                                     pretrain_videomae_small_patch16_224), load the ckpt strictly, keep only
                                     .encoder (decoder dropped); forward_features with no mask -> [B, N, D],
                                     freeze (eval + requires_grad=False). Returns (encoder, info).
  3. build_loader                  : SSv2 (.json) or K400 / Diving48 (.csv) train/val, 16 frames, frame_step 2,
                                     224px; uint8 clips, ImageNet mean/std applied on the GPU in encode.
                                     train: RandomResizedCrop scale (0.3,1.0), ratio (0.75,1.35), NO hflip.
                                     val  : deterministic resize + center crop.
                                     Yields (clip [B,3,T,H,W], label [B]).
  4. encode                        : bf16 autocast + no_grad -> tokens [B, N, D], N = (T/tubelet)*(H/p)^2 (number of tokens)
                                     (1568 for tubelet 2, patch 16, 224px). Optional --frame-indices.

Linear probe (--mode linear)
  5. heads                         : --head linear    : mean-pool over N -> Linear(D, num_classes),
                                                        Adam lr 1e-3, wd 0, no schedule.
                                     --head attentive : 1 nn.MultiheadAttention query -> Linear (same optimizer).
                                     --head attentive_pooler : V-JEPA AttentiveClassifier (attentive_probe.py,
                                                        exact port of p-salt src/models_v2/attentive_pooler.py):
                                                        num_probe_blocks-1 self-attn Blocks + cross-attn query
                                                        block + Linear; one head per (lr, wd) in
                                                        --lr-sweep x --wd-sweep, each AdamW (no decay on
                                                        biases/norms) + per-step warmup/cosine -> 0, all fed
                                                        the same frozen tokens. Same protocol as
                                                        vjepa_probe.py --probe-type attentive_pooler.
  6. run_epoch                     : one frozen encoder pass per batch, CE loss on every head.
  7. run_linear_probe              : epochs x (train pass + val pass), log loss/top1/top5,
                                     reported head each epoch = best val top-1 over heads (V-JEPA multihead
                                     protocol); best_head.pth on improvement, last.pth every epoch (--resume).
  8. report                        : best_val_top1.

kNN probe (--mode knn)
  5. extract_features              : val transform for BOTH splits, mean over N, L2-normalise -> [N_clips, D].
  6. knn_classify                  : cosine sim to train bank, top max_k, weights softmax(sim / T=0.07),
                                     sum one-hot labels of first k, argmax, for k in {10,20,100,200}.
  7. run_knn_probe                 : top-1, top-5, mean-per-class top-1 per k -> json (+ optional W&B).

VideoMAEv2-specific checks (step 2)
  - pretrain ckpts only: weights under 'model' as encoder.* / decoder.* / encoder_to_decoder.* / mask_token,
    plus the pretraining 'args' (model, decoder_depth, num_frames, tubelet_size).
  - tubelet / patch / embed dim read from encoder.patch_embed.proj.weight [D, C, t, p, p].
  - pos_embed is a fixed sinusoid table (not a parameter), so it is not in the ckpt.
  - tokens = encoder.forward_features(x, mask=all False): after the encoder's final 'norm'.
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------
# 1. Config
# ----------------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser("VideoMAEv2 frozen-encoder probe (linear / kNN) on SSv2")

    # --- general ---
    ap.add_argument("--config", type=str, default=None, help="yaml; keys = flags with '-' -> '_'")
    ap.add_argument("--mode", choices=["linear", "knn"], default="linear")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=str, default="results/vmae_probe")

    # --- Weights & Biases (on by default; same flags as the pretraining runs) ---
    ap.add_argument("--wandb-project", type=str, default="videomaev2")
    ap.add_argument("--wandb-entity", type=str, default=None)
    ap.add_argument("--wandb-run-name", "--run-name", dest="wandb_run_name", type=str, default=None,
                    help="default: <mode>_<ckpt dir>_<ckpt stem>")
    ap.add_argument("--wandb-run-id", type=str, default=None, help="continue an existing run")
    ap.add_argument("--wandb-tags", type=str, nargs="+", default=None)
    ap.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online",
                    help="offline if compute nodes have no internet (then `wandb sync`)")
    ap.add_argument("--wandb-log-every", type=int, default=20, help="train iterations between step logs")

    # --- encoder / checkpoint ---
    ap.add_argument("--checkpoint", type=str, default=None, help="local path or URL")
    ap.add_argument("--checkpoints", type=str, nargs="+", default=None,
                    help="kNN only: evaluate several checkpoints in sequence")
    ap.add_argument("--model", type=str, default="auto",
                    help="factory in models/modeling_pretrain.py, e.g. pretrain_videomae_small_patch16_224; "
                         "'auto' = from ckpt args, else from embed dim")
    ap.add_argument("--decoder-depth", type=int, default=None,
                    help="default: ckpt args, else counted from decoder weights")
    ap.add_argument("--model-key", type=str, default="model|module", help="'|'-separated keys to try")
    ap.add_argument("--frame-indices", type=int, nargs="+", default=None,
                    help="keep only tokens of these frames (default: all)")

    ap.add_argument("--encode-micro-batch", type=int, default=0,
                    help="run the frozen encoder in chunks of this many clips (same tokens, less GPU memory; "
                         "needed for tubelet 1 = 3136 tokens); 0 = whole batch")

    # --- data ---
    ap.add_argument("--data-root", type=str, default=None,
                    help="SSv2 video dir (<id>.webm); for .csv manifests only used to resolve relative paths")
    ap.add_argument("--video-ext", type=str, default="webm")
    ap.add_argument("--train-manifest", type=str, default=None,
                    help="SSv2 train.json, or a '<path> <label>' .csv (K400, Diving48)")
    ap.add_argument("--val-manifest", type=str, default=None, help="SSv2 validation.json or .csv")
    ap.add_argument("--labels-file", type=str, default=None, help="SSv2 labels.json")
    ap.add_argument("--num-classes", type=int, default=174)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch-factor", type=int, default=2,
                    help="batches each worker keeps ready; a 128-clip float32 batch is ~1.2 GB")
    ap.add_argument("--no-pin-mem", dest="pin_mem", action="store_false",
                    help="disable pinned host memory (its cache grows and never shrinks)")

    # --- linear probe ---
    ap.add_argument("--head", choices=["linear", "attentive", "attentive_pooler"], default="linear")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="default: 0 for linear/attentive (Adam), 0.01 for attentive_pooler (AdamW), "
                         "as in vjepa_probe.py")
    ap.add_argument("--num-probe-blocks", type=int, default=4,
                    help="attentive_pooler depth: (n-1) self-attn blocks + 1 cross-attn block (V-JEPA 2: 4)")
    ap.add_argument("--pooler-num-heads", type=int, default=12, help="attentive_pooler attention heads")
    ap.add_argument("--lr-sweep", type=float, nargs="+", default=None,
                    help="attentive_pooler: one head per (lr, wd) in --lr-sweep x --wd-sweep, best on val "
                         "is reported (V-JEPA multihead protocol). Default: just --lr.")
    ap.add_argument("--wd-sweep", type=float, nargs="+", default=None,
                    help="see --lr-sweep. Default: just --weight-decay.")
    ap.add_argument("--warmup-epochs", type=float, default=0.0,
                    help="attentive_pooler linear lr warmup, then cosine decay to 0 (per step)")
    ap.add_argument("--head-micro-batch", type=int, default=0,
                    help="run probe heads in chunks of this many clips with gradient accumulation "
                         "(same update as the full batch); 0 = whole batch. Bounds attention memory "
                         "on torch < 2.0, which has no fused attention")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--resume", action="store_true", help="resume from <out-dir>/last.pth")

    # --- kNN probe ---
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 100, 200])
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--knn-chunk", type=int, default=256, help="val rows per similarity matmul")

    args = ap.parse_args(argv)
    if args.config:
        args = load_yaml_config(args.config, ap, argv)
    return args


def load_yaml_config(path, parser, argv):
    """Load yaml, use it as defaults, then re-parse so explicit CLI flags win.

    Keys are flag names with '-' -> '_'. Unknown keys are an error in linear mode and
    ignored in knn mode (so one yaml can drive both).
    """
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg = {k.replace("-", "_"): v for k, v in cfg.items()}
    known = {a.dest for a in parser._actions}
    unknown = sorted(k for k in cfg if k not in known)
    parser.set_defaults(**{k: v for k, v in cfg.items() if k in known})
    args = parser.parse_args(argv)
    if unknown:
        if args.mode == "linear":
            parser.error(f"unknown keys in {path}: {unknown}")
        print(f"[config] ignoring keys not used by --mode {args.mode}: {unknown}")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------------------------
# 2. Encoder
# ----------------------------------------------------------------------------------------------
def load_raw_checkpoint(ckpt_path, model_key):
    """torch.load + pick the state_dict. Returns (full_state_dict, ckpt_epoch, ckpt_args or None).

    Strips wrapper prefixes ('module.', 'backbone.', '_orig_mod.' from torch.compile).
    """
    if ckpt_path.startswith(("http://", "https://")):
        ckpt = torch.hub.load_state_dict_from_url(ckpt_path, map_location="cpu")
    else:
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # ckpt holds argparse.Namespace
        except TypeError:                                                         # torch < 1.13
            ckpt = torch.load(ckpt_path, map_location="cpu")

    sd = ckpt
    for k in model_key.split("|"):
        if isinstance(ckpt, dict) and k in ckpt:
            sd = ckpt[k]
            print(f"[ckpt] using state_dict under key '{k}'")
            break
    ckpt_epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None
    ckpt_args = ckpt.get("args") if isinstance(ckpt, dict) else None
    if ckpt_epoch is not None:
        print(f"[ckpt] epoch {ckpt_epoch}")

    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    for wrap in ("module.", "backbone."):
        if all(k.startswith(wrap) for k in sd):
            sd = {k[len(wrap):]: v for k, v in sd.items()}
    return sd, ckpt_epoch, ckpt_args




_PRETRAIN_FACTORIES = {384: "pretrain_videomae_small_patch16_224", 768: "pretrain_videomae_base_patch16_224",
                       1024: "pretrain_videomae_large_patch16_224", 1280: "pretrain_videomae_huge_patch16_224",
                       1408: "pretrain_videomae_giant_patch14_224"}


class PretrainEncoder(nn.Module):
    """PretrainVisionTransformer.encoder with nothing masked -> all patch tokens [B, N, D].

    Calls the repo's own PretrainVisionTransformerEncoder.forward_features(x, mask): patch_embed
    -> + sinusoid pos_embed -> blocks -> norm. No CLS token; token order is (t, h, w).
    """

    def __init__(self, encoder, micro_batch=0):
        super().__init__()
        self.encoder = encoder
        self.micro_batch = micro_batch                           # 0 = whole batch at once

    def forward(self, x):                                        # [B, 3, T, H, W]
        mask = torch.zeros(x.size(0), self.encoder.patch_embed.num_patches,
                           dtype=torch.bool, device=x.device)    # False = visible
        mb = self.micro_batch or x.size(0)
        return torch.cat([self.encoder.forward_features(x[i:i + mb], mask[i:i + mb])
                          for i in range(0, x.size(0), mb)])     # [B, N, D]


def build_encoder(args, device):
    """Build the frozen VideoMAEv2 encoder. Returns (encoder, info).

    Same model call as run_mae_pretraining.py (create_model(args.model, all_frames, tubelet_size,
    decoder_depth)), using the args saved in the checkpoint; load the WHOLE checkpoint with
    strict=True, then keep only model.encoder (decoder, encoder_to_decoder, mask_token dropped).
    """
    from models import modeling_pretrain                        # needs timm; repo root on sys.path

    sd, ckpt_epoch, ck = load_raw_checkpoint(args.checkpoint, args.model_key)
    if "encoder.patch_embed.proj.weight" not in sd:
        raise KeyError("not a VideoMAEv2 pretrain checkpoint (no 'encoder.*' keys under the model key)")

    def ck_get(name):
        return getattr(ck, name, None) if ck is not None else None

    # pretraining settings from the ckpt args; fall back to the weights if the ckpt has no args
    pe = sd["encoder.patch_embed.proj.weight"]                  # [D, C, tubelet, p, p]
    model_name = ck_get("model") if args.model == "auto" else args.model
    model_name = model_name or _PRETRAIN_FACTORIES.get(pe.shape[0])
    tubelet = ck_get("tubelet_size") or pe.shape[2]
    decoder_depth = args.decoder_depth or ck_get("decoder_depth") or \
        len({int(k.split(".")[2]) for k in sd if k.startswith("decoder.blocks.")})
    if not model_name or not model_name.startswith("pretrain_"):
        raise ValueError(f"need a pretrain_videomae_* model, got {model_name!r}")
    if ck_get("num_frames") not in (None, args.frames):
        print(f"[ckpt] WARNING pretrained with {ck_get('num_frames')} frames, probing with --frames {args.frames}")
    if args.img_size != 224:
        raise ValueError("pretrain_videomae_* factories are fixed at img_size 224")

    model = getattr(modeling_pretrain, model_name)(
        all_frames=args.frames, tubelet_size=tubelet, decoder_depth=decoder_depth,
        drop_path_rate=0.0, with_cp=False)
    model.load_state_dict(sd, strict=True)                      # every encoder AND decoder key must match
    print(f"[ckpt] built {model_name} (tubelet={tubelet}, decoder_depth={decoder_depth}), loaded strict=True")

    enc = PretrainEncoder(model.encoder, args.encode_micro_batch).to(device).eval()
    del model                                                   # drop decoder, encoder_to_decoder, mask_token
    enc.requires_grad_(False)

    e = enc.encoder
    info = dict(embed_dim=e.embed_dim, patch_size=e.patch_embed.patch_size[0], tubelet_size=tubelet,
                depth=len(e.blocks), model=model_name, num_tokens=e.patch_embed.num_patches,
                ckpt_epoch=ckpt_epoch, decoder_depth=decoder_depth)
    return enc, info


# ----------------------------------------------------------------------------------------------
# 3. Data
# ----------------------------------------------------------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _resize(x, size):
    """Bilinear resize of [T, C, H, W] to size=(h, w); antialiased when this torch supports it (>= 1.11).

    Plain torch on purpose: older torchvision builds have no `antialias` argument.
    """
    try:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
    except TypeError:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _random_resized_crop_params(H, W, scale, ratio):
    """Same sampling as torchvision RandomResizedCrop.get_params. Returns (top, left, h, w)."""
    import math
    area = H * W
    log_r = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target = area * random.uniform(*scale)
        aspect = math.exp(random.uniform(*log_r))
        w = int(round(math.sqrt(target * aspect)))
        h = int(round(math.sqrt(target / aspect)))
        if 0 < w <= W and 0 < h <= H:
            return random.randint(0, H - h), random.randint(0, W - w), h, w
    in_ratio = W / H                                             # fallback: central crop
    if in_ratio < ratio[0]:
        w, h = W, int(round(W / ratio[0]))
    elif in_ratio > ratio[1]:
        h, w = H, int(round(H * ratio[1]))
    else:
        w, h = W, H
    return (H - h) // 2, (W - w) // 2, h, w


def read_csv_manifest(path, video_dir=None):
    """'<video path> <label>' per line, space-delimited, no header (K400 / Diving48; same format
    and parsing as p-salt VideoDataset's .csv branch). Relative paths are joined to video_dir."""
    samples = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            p, _, lab = line.rpartition(" ")
            if not p:
                raise ValueError(f"{path}:{n}: expected '<path> <label>', got {line!r}")
            if not os.path.isabs(p) and video_dir:
                p = os.path.join(video_dir, p)
            samples.append((p, int(lab)))
    return samples


class SSv2Dataset(torch.utils.data.Dataset):
    """Probe dataset: one clip per video, `frames` frames at stride `frame_step`.

    ann_file *.json : official SSv2 annotations ({"id": "78687", "template": "Holding [something]
                      ...", ...}); labels.json maps the template without brackets -> class index;
                      video file <video_dir>/<id>.<ext>.
    ann_file *.csv  : '<video path> <label>' lines (K400, Diving48); labels_file not used.
    Videos that fail to decode are replaced by another random video (warned), as p-salt's
    skip_decode_errors does; K400 has a few corrupt / 0-byte files.
    """

    def __init__(self, video_dir, ann_file, labels_file, frames=16, frame_step=2, img_size=224,
                 train=False, ext="webm", num_classes=None):
        if ann_file.endswith(".csv"):
            self.samples = read_csv_manifest(ann_file, video_dir)
        else:
            with open(labels_file) as f:
                label_map = {k: int(v) for k, v in json.load(f).items()}
            with open(ann_file) as f:
                ann = json.load(f)
            self.samples = []
            for a in ann:
                tmpl = a["template"].replace("[", "").replace("]", "")
                self.samples.append((os.path.join(video_dir, f"{a['id']}.{ext}"), label_map[tmpl]))
        if num_classes is not None:
            labs = [l for _, l in self.samples]
            if min(labs) < 0 or max(labs) >= num_classes:
                raise ValueError(f"{ann_file}: labels span [{min(labs)}, {max(labs)}] but "
                                 f"--num-classes is {num_classes}")
        # fail fast on a wrong --data-root / --video-ext instead of inside a DataLoader worker
        probe = random.Random(0).sample(self.samples, min(20, len(self.samples)))
        missing = [p for p, _ in probe if not os.path.isfile(p)]
        if len(missing) == len(probe):
            raise FileNotFoundError(
                f"none of {len(probe)} sampled videos exist, e.g. {missing[0]}. Check --data-root "
                f"(folder holding <id>.{ext}) and --video-ext, or the paths in the csv manifest.")
        if missing:
            print(f"[data] WARNING {len(missing)}/{len(probe)} sampled videos missing, e.g. {missing[0]}")
        self.frames, self.frame_step, self.img_size, self.train = frames, frame_step, img_size, train

    def __len__(self):
        return len(self.samples)

    def _frame_indices(self, n):
        span = (self.frames - 1) * self.frame_step + 1
        if self.train:
            start = random.randint(0, max(0, n - span))
        else:
            start = max(0, (n - span) // 2)                      # centre clip
        idx = start + np.arange(self.frames) * self.frame_step
        return np.clip(idx, 0, n - 1)                            # short videos: repeat last frame

    def _transform(self, x):                                     # x: [T, 3, H, W] float in [0, 1]
        s = self.img_size
        if self.train:                                           # same crop for every frame; no flip (SSv2)
            i, j, h, w = _random_resized_crop_params(x.shape[-2], x.shape[-1], (0.3, 1.0), (0.75, 1.35))
            x = _resize(x[..., i:i + h, j:j + w], (s, s))
        else:
            short = int(s * 256 / 224)                           # short side 256 for 224
            H, W = x.shape[-2:]
            x = _resize(x, (short, int(short * W / H)) if H <= W    # same rounding as torchvision
                        else (int(short * H / W), short))
            H, W = x.shape[-2:]
            top, left = int(round((H - s) / 2.0)), int(round((W - s) / 2.0))
            x = x[..., top:top + s, left:left + s]
        return x                                                 # [T, 3, s, s] float in ~[0, 1]

    def __getitem__(self, i):
        from decord import VideoReader, cpu
        for attempt in range(32):
            path, label = self.samples[i]
            try:
                vr = VideoReader(path, num_threads=1, ctx=cpu(0))
                frames = vr.get_batch(list(self._frame_indices(len(vr)))).asnumpy()   # [T, H, W, 3] uint8
                break
            except Exception as e:
                print(f"[data] WARNING failed to decode {path} ({type(e).__name__}: {str(e)[:120]}); "
                      f"using another video", flush=True)
                i = random.randrange(len(self.samples))
        else:
            raise RuntimeError("32 videos in a row failed to decode; check the manifest paths")
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)    # [T, 3, H, W]
        x = self._transform(x)
        # uint8 transport: 4x less worker / shared memory and host->GPU traffic than float32 (a K400
        # run with 46 workers was OOM-killed). Normalised on the GPU in encode(). Rounding to 1/255
        # after the resize is below the bf16 rounding the encoder applies to its input anyway.
        x = x.mul_(255).round_().clamp_(0, 255).to(torch.uint8)
        return x.permute(1, 0, 2, 3).contiguous(), label                       # [3, T, H, W] uint8


def build_loader(args, split, train_transform):
    """Loader yielding (clip [B,3,T,H,W] uint8, label [B] long); encode() normalises on the GPU.
    SSv2 .json manifests need --data-root and --labels-file; .csv manifests (K400, Diving48) do not."""
    ann = {"train": args.train_manifest, "val": args.val_manifest}[split]
    required = [(f"--{split}-manifest", ann)]
    if not (ann or "").endswith(".csv"):
        required += [("--data-root", args.data_root), ("--labels-file", args.labels_file)]
    for name, val in required:
        if not val:
            raise ValueError(f"{name} is required")
    ds = SSv2Dataset(args.data_root, ann, args.labels_file, args.frames, args.frame_step,
                     args.img_size, train=train_transform, ext=args.video_ext,
                     num_classes=args.num_classes)
    print(f"[data] {split}: {len(ds)} videos ({'train' if train_transform else 'val'} transform)")
    extra = {"prefetch_factor": args.prefetch_factor} if args.num_workers > 0 else {}  # torch 1.x rejects it at 0 workers
    return torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=train_transform, drop_last=False,
        num_workers=args.num_workers, pin_memory=args.pin_mem,
        # only the train loader keeps its workers between epochs: persistent val workers sat idle
        # holding their memory during the next train pass (K400 OOM at the start of epoch 1)
        persistent_workers=args.num_workers > 0 and split == "train", **extra)


# ----------------------------------------------------------------------------------------------
# 4. Forward
# ----------------------------------------------------------------------------------------------
def build_token_index(frame_indices, info, img_size, num_frames):
    """Indices into N for the requested frames (tokens ordered t, h, w). None -> all tokens.

    Frame f lives in temporal token t = f // tubelet; each t owns (img_size/patch)^2 tokens.
    """
    if frame_indices is None:
        return None
    tub, p = info["tubelet_size"], info["patch_size"]
    per_t = (img_size // p) ** 2
    n_t = num_frames // tub
    t_toks = sorted({f // tub for f in frame_indices})
    if any(not 0 <= t < n_t for t in t_toks):
        raise ValueError(f"frame_indices {frame_indices} out of range for {num_frames} frames")
    return torch.cat([torch.arange(t * per_t, (t + 1) * per_t) for t in t_toks])


@torch.no_grad()
def encode(encoder, clip, token_index=None):
    """uint8 clip [B,3,T,H,W] -> ImageNet-normalised -> bf16 autocast forward -> tokens [B, N, D] float32."""
    if clip.dtype == torch.uint8:
        mean = torch.tensor(IMAGENET_MEAN, device=clip.device).view(1, 3, 1, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=clip.device).view(1, 3, 1, 1, 1)
        clip = (clip.float().div_(255) - mean) / std
    with torch.autocast(device_type=clip.device.type, dtype=torch.bfloat16,
                        enabled=clip.device.type == "cuda"):
        tokens = encoder(clip)
    if token_index is not None:
        tokens = tokens[:, token_index.to(tokens.device)]
    return tokens.float()


# ----------------------------------------------------------------------------------------------
# Weights & Biases
# ----------------------------------------------------------------------------------------------
def init_wandb(args, info, mode, ckpt_path, run_id=None):
    """Start one W&B run for this probe + checkpoint. Returns the run, or None if disabled.

    Step metrics: 'step/*' vs global_step (train iterations), 'epoch/*' vs epoch, 'knn/*' vs ckpt_epoch.
    """
    if args.wandb_mode == "disabled":
        return None
    try:
        import wandb
    except ImportError as e:
        raise ImportError("wandb is not installed: `pip install wandb`, or pass --wandb-mode disabled") from e

    ckpt_dir = os.path.basename(os.path.dirname(os.path.abspath(ckpt_path))) if "://" not in ckpt_path else ""
    stem = os.path.splitext(os.path.basename(ckpt_path.rstrip("/")))[0]
    name = args.wandb_run_name or "_".join(x for x in (mode, ckpt_dir, stem) if x)
    config = {k: v for k, v in vars(args).items()
              if isinstance(v, (str, int, float, bool, list, tuple, type(None)))}
    config.update({f"encoder/{k}": v for k, v in info.items()})
    config.update(probe=mode, checkpoint=ckpt_path, ckpt_dir=ckpt_dir, ckpt_epoch=info.get("ckpt_epoch"))
    run_id = run_id or args.wandb_run_id
    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity, name=name,
        id=run_id, resume="allow" if run_id else None,
        tags=list(args.wandb_tags or []) + ["probe", mode, "ssv2"],
        mode=args.wandb_mode, dir=args.out_dir, config=config)
    run.define_metric("global_step")
    run.define_metric("epoch")
    run.define_metric("ckpt_epoch")
    run.define_metric("step/*", step_metric="global_step")
    run.define_metric("epoch/*", step_metric="epoch")
    run.define_metric("knn/*", step_metric="ckpt_epoch")
    print(f"[wandb] run {run.name} ({run.id}) mode={args.wandb_mode}")
    return run


# ----------------------------------------------------------------------------------------------
# Linear probe
# ----------------------------------------------------------------------------------------------
class ProbeHead(nn.Module):
    """Pool [B, N, D] -> [B, D] then Linear(D, num_classes).

    head='linear'           : mean pool over tokens
    head='attentive'        : learned query(ies) cross-attend to tokens, mean over queries
    head='attentive_pooler' : not here -- attentive_probe.AttentiveClassifier, built in build_heads
    """

    def __init__(self, embed_dim, num_classes, head="linear", num_heads=4, num_queries=1):
        super().__init__()
        if head not in ("linear", "attentive"):
            raise NotImplementedError(f"head={head!r} not implemented yet")
        self.head_type = head
        if head == "attentive":
            self.query = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
            nn.init.trunc_normal_(self.query, std=0.02)
            self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
            self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, tokens):                                   # [B, N, D]
        if self.head_type == "attentive":
            q = self.query.expand(tokens.size(0), -1, -1)        # [B, Q, D] # create ca 
            x, _ = self.attn(q, tokens, tokens)                  # [B, Q, D]
            pooled = self.norm(x.mean(dim=1))                    # [B, D]
        else:
            pooled = tokens.mean(dim=1)                          # [B, D]
        return self.fc(pooled)


@torch.no_grad()
def accuracy(logits, target, topk=(1, 5)):
    """Return list of correct counts (ints) for each k."""
    maxk = min(max(topk), logits.size(1))
    pred = logits.topk(maxk, dim=1).indices                      # [B, maxk]
    hit = pred.eq(target[:, None])                               # [B, maxk]
    return [int(hit[:, :min(k, maxk)].any(dim=1).sum()) for k in topk]



def run_epoch(encoder, heads, loader, optimizers, device, token_index, train, epoch=0, log_every=50,
              wb=None, wb_log_every=20, schedulers=None, head_amp=False, micro_batch=0):
    """One pass over `loader` for K parallel heads sharing each batch's frozen encoder pass.

    Encoder forward under no_grad (inside encode); every head forward (+ backward/step if train).
    `schedulers` (optional, one per head) step once per training batch. head_amp runs the heads
    under bf16 autocast (attentive_pooler: 3 self-attn blocks over all N tokens); the linear /
    attentive heads stay fp32 exactly as before.
    If wb is given and train=True, logs step/{loss,top1,top5,lr} of the currently best head every
    wb_log_every iterations against global_step = epoch * len(loader) + it.
    Returns a list of K dict(loss, top1, top5): loss averaged per sample, top-k in %.
    """
    for h in heads:
        h.train(train)
    K = len(heads)
    tag = "train" if train else "val"
    tot_loss, tot_top1, tot_top5, n = [0.0] * K, [0] * K, [0] * K, 0
    use_amp = head_amp and device.type == "cuda"

    for it, (clip, label) in enumerate(loader):
        clip = clip.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        tokens = encode(encoder, clip, token_index)              # [B, N, D] float32, frozen
        bs = label.size(0)
        n += bs
        batch = []
        # Heads run one after another on the same frozen tokens; each backward frees its graph
        # before the next head runs, so memory is bounded by one head.
        # micro_batch > 0: head forward/backward in chunks with gradient accumulation (same gradient
        # as the full batch, mean CE), to bound memory when attention is not fused (torch < 2).
        mb = micro_batch if micro_batch and micro_batch < bs else bs
        for i, h in enumerate(heads):
            if train:
                optimizers[i].zero_grad(set_to_none=True)
            loss_sum, c1, c5 = 0.0, 0, 0
            for s in range(0, bs, mb):
                tk, lb = tokens[s:s + mb], label[s:s + mb]
                with torch.set_grad_enabled(train), \
                        torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = h(tk)                               # [mb, num_classes]
                    loss = F.cross_entropy(logits.float(), lb, reduction="sum")
                if train:
                    (loss / bs).backward()
                loss_sum += loss.item()
                a1, a5 = accuracy(logits.detach().float(), lb, (1, 5))
                c1, c5 = c1 + a1, c5 + a5
            if train:
                optimizers[i].step()
                if schedulers is not None:
                    schedulers[i].step()
            tot_loss[i] += loss_sum
            tot_top1[i] += c1
            tot_top5[i] += c5
            batch.append((loss_sum / bs, c1, c5))

        bi = max(range(K), key=lambda j: tot_top1[j])            # best head so far this pass
        if wb is not None and train and wb_log_every and it % wb_log_every == 0:
            wb.log({"global_step": epoch * len(loader) + it, "step/loss": batch[bi][0],
                    "step/top1": 100.0 * batch[bi][1] / bs, "step/top5": 100.0 * batch[bi][2] / bs,
                    "step/lr": optimizers[bi].param_groups[0]["lr"]})
        if log_every and it % log_every == 0:
            which = f" [best of {K} heads: {bi}]" if K > 1 else ""
            print(f"[ep {epoch}] {tag} it {it}/{len(loader)} loss {tot_loss[bi] / n:.4f} "
                  f"top1 {100 * tot_top1[bi] / n:.2f} top5 {100 * tot_top5[bi] / n:.2f}{which}", flush=True)

    n = max(n, 1)
    return [dict(loss=tot_loss[i] / n, top1=100.0 * tot_top1[i] / n, top5=100.0 * tot_top5[i] / n)
            for i in range(K)]


def build_heads(args, info, device, steps_per_epoch):
    """Returns (heads, optimizers, schedulers or None, hparams [(lr, wd)], head_amp).

    linear / attentive: one ProbeHead + Adam(lr, wd), no schedule (unchanged protocol).
    attentive_pooler  : one V-JEPA AttentiveClassifier per (lr, wd) pair, each with AdamW (decay on
                        matrices only) and a per-step linear-warmup + cosine-to-0 schedule; identical
                        to vjepa_probe.py --probe-type attentive_pooler.
    """
    D = info["embed_dim"]
    if args.head != "attentive_pooler":
        wd = 0.0 if args.weight_decay is None else args.weight_decay
        head = ProbeHead(D, args.num_classes, args.head).to(device)
        return [head], [torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=wd)], None, \
            [(args.lr, wd)], False

    from attentive_probe import AttentiveClassifier
    if D % args.pooler_num_heads != 0:
        raise ValueError(f"--pooler-num-heads {args.pooler_num_heads} must divide embed_dim {D}")
    wd0 = 0.01 if args.weight_decay is None else args.weight_decay
    hparams = [(lr, wd) for lr in (args.lr_sweep or [args.lr]) for wd in (args.wd_sweep or [wd0])]
    heads, optimizers = [], []
    for lr, wd in hparams:
        h = AttentiveClassifier(embed_dim=D, num_heads=args.pooler_num_heads, depth=args.num_probe_blocks,
                                num_classes=args.num_classes,
                                use_activation_checkpointing=args.num_probe_blocks > 1).to(device)
        decay = [p for p in h.parameters() if p.ndim > 1]
        no_decay = [p for p in h.parameters() if p.ndim <= 1]   # biases, norms
        optimizers.append(torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                                             {"params": no_decay, "weight_decay": 0.0}], lr=lr))
        heads.append(h)

    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda) for o in optimizers]
    n_params = sum(p.numel() for p in heads[0].parameters())
    print(f"probe attentive_pooler: {len(heads)} head(s) x {n_params / 1e6:.2f}M params, "
          f"blocks={args.num_probe_blocks} heads={args.pooler_num_heads} (lr, wd)={hparams} "
          f"warmup_epochs={args.warmup_epochs} cosine->0", flush=True)
    return heads, optimizers, schedulers, hparams, True


def save_checkpoint(path, heads, optimizers, schedulers, epoch, best_top1, best_epoch=None, wandb_run_id=None):
    """Write heads + optimizers + schedulers + epoch + best; tmp file + rename so a crash never
    leaves a broken file."""
    tmp = path + ".tmp"
    torch.save(dict(heads=[h.state_dict() for h in heads], optimizers=[o.state_dict() for o in optimizers],
                    schedulers=None if schedulers is None else [s.state_dict() for s in schedulers],
                    epoch=epoch, best_top1=best_top1, best_epoch=best_epoch,
                    wandb_run_id=wandb_run_id), tmp)
    os.replace(tmp, path)


def run_linear_probe(args, encoder, info, device):
    """Train head for args.epochs; return best val top-1.

    Writes to args.out_dir:
      best_head.pth : head state_dict at best val top-1
      last.pth      : head + optimizer + epoch + best (used by --resume)
      log.jsonl     : one json line per epoch
    """
    train_loader = build_loader(args, "train", True)
    val_loader = build_loader(args, "val", False)
    token_index = build_token_index(args.frame_indices, info, args.img_size, args.frames)

    heads, optimizers, schedulers, hparams, head_amp = build_heads(args, info, device, len(train_loader))

    last_path = os.path.join(args.out_dir, "last.pth")
    best_path = os.path.join(args.out_dir, "best_head.pth")
    log_path = os.path.join(args.out_dir, "log.jsonl")

    start_epoch, best, best_epoch, run_id = 0, 0.0, None, None
    if args.resume and os.path.isfile(last_path):
        ck = torch.load(last_path, map_location="cpu")
        if "heads" in ck:
            if len(ck["heads"]) != len(heads):
                raise SystemExit(f"--resume: {last_path} has {len(ck['heads'])} heads, this run builds "
                                 f"{len(heads)} (changed --lr-sweep/--wd-sweep?)")
            for h, sd in zip(heads, ck["heads"]):
                h.load_state_dict(sd)
            for o, sd in zip(optimizers, ck["optimizers"]):
                o.load_state_dict(sd)
            if schedulers is not None and ck.get("schedulers"):
                for s, sd in zip(schedulers, ck["schedulers"]):
                    s.load_state_dict(sd)
        else:                                                     # last.pth from the single-head version
            heads[0].load_state_dict(ck["head"])
            optimizers[0].load_state_dict(ck["optimizer"])
        start_epoch, best = ck["epoch"] + 1, ck["best_top1"]
        best_epoch, run_id = ck.get("best_epoch"), ck.get("wandb_run_id")
        print(f"resumed from {last_path}: finished epoch {ck['epoch']}, best {best:.2f}")

    wb = init_wandb(args, info, "linear" if args.head == "linear" else args.head, args.checkpoint, run_id=run_id)
    if wb is not None:
        wb.summary["n_train"], wb.summary["n_val"] = len(train_loader.dataset), len(val_loader.dataset)

    K = len(heads)
    for epoch in range(start_epoch, args.epochs):
        tr_all = run_epoch(encoder, heads, train_loader, optimizers, device, token_index, True, epoch,
                           wb=wb, wb_log_every=args.wandb_log_every, schedulers=schedulers, head_amp=head_amp,
                           micro_batch=args.head_micro_batch)
        va_all = run_epoch(encoder, heads, val_loader, None, device, token_index, False, epoch,
                           head_amp=head_amp, micro_batch=args.head_micro_batch)

        # Reported head = best val top-1 this epoch (V-JEPA multihead protocol).
        bi = max(range(K), key=lambda j: va_all[j]["top1"])
        tr, va = tr_all[bi], va_all[bi]
        if va["top1"] > best:
            best, best_epoch = va["top1"], epoch
            torch.save(heads[bi].state_dict(), best_path)
        save_checkpoint(last_path, heads, optimizers, schedulers, epoch, best, best_epoch,
                        wandb_run_id=wb.id if wb is not None else None)

        rec = dict(epoch=epoch,
                   **{f"train_{k}": v for k, v in tr.items()},
                   **{f"val_{k}": v for k, v in va.items()},
                   best_val_top1=best)
        if K > 1:
            rec.update(best_head=bi, best_head_lr=hparams[bi][0], best_head_wd=hparams[bi][1],
                       val_top1_mean_heads=sum(v["top1"] for v in va_all) / K,
                       val_top1_per_head={f"lr{lr:g}_wd{wd:g}": va_all[i]["top1"]
                                          for i, (lr, wd) in enumerate(hparams)})
        print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if wb is not None:
            flat = {k: v for k, v in rec.items() if k not in ("epoch", "val_top1_per_head")}
            if K > 1:
                flat.update({f"heads/val_top1_{k}": v for k, v in rec["val_top1_per_head"].items()})
            wb.log({"epoch": epoch, **{f"epoch/{k}": v for k, v in flat.items()}})
            wb.summary["best_val_top1"], wb.summary["best_epoch"] = best, best_epoch

    if wb is not None:
        wb.finish()
    return best


# ----------------------------------------------------------------------------------------------
# kNN probe
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def extract_features(encoder, loader, device, token_index, log_every=50):
    """Mean over tokens, L2-normalise. Returns (feats [N_clips, D] float32, labels [N_clips] long), on device."""
    feats, labels = [], []
    for it, (clip, label) in enumerate(loader):
        tokens = encode(encoder, clip.to(device, non_blocking=True), token_index)   # [B, N, D]
        feats.append(F.normalize(tokens.mean(dim=1), dim=1))                     # [B, D]
        labels.append(label.to(device, non_blocking=True).long())
        if log_every and it % log_every == 0:
            print(f"  features it {it}/{len(loader)}", flush=True)
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def knn_classify(train_feats, train_labels, val_feats, val_labels, ks, temperature, num_classes, chunk):
    """DINOv2-style weighted kNN.

    Per val chunk: cosine sim to the bank (features are L2-normalised), take top max(ks) neighbours,
    weight w = softmax(sim / T), class score = sum of w over the first k neighbours with that label.
    Softmax over max_k vs over k only rescales each row, so the argmax / top-5 are the same.
    Returns {k: dict(top1, top5, mean_per_class_top1)} in %.
    """
    ks = sorted(ks)
    max_k = min(max(ks), train_feats.size(0))
    dev = val_feats.device
    top1 = {k: 0 for k in ks}
    top5 = {k: 0 for k in ks}
    cls_correct = {k: torch.zeros(num_classes, device=dev) for k in ks}
    cls_count = torch.bincount(val_labels, minlength=num_classes).float()

    for i in range(0, val_feats.size(0), chunk):
        v = val_feats[i:i + chunk]                                   # [c, D]
        y = val_labels[i:i + chunk]                                  # [c]
        sim, idx = (v @ train_feats.T).topk(max_k, dim=1)            # [c, max_k]
        w = (sim / temperature).softmax(dim=1)                       # [c, max_k]
        nb_labels = train_labels[idx]                                # [c, max_k]
        for k in ks:
            kk = min(k, max_k)
            scores = torch.zeros(v.size(0), num_classes, device=dev)
            scores.scatter_add_(1, nb_labels[:, :kk], w[:, :kk])     # [c, C]
            pred = scores.topk(min(5, num_classes), dim=1).indices   # [c, 5]
            hit1 = pred[:, 0].eq(y)
            top1[k] += int(hit1.sum())
            top5[k] += int(pred.eq(y[:, None]).any(dim=1).sum())
            cls_correct[k] += torch.bincount(y[hit1], minlength=num_classes).float()

    n = val_feats.size(0)
    present = cls_count > 0
    return {
        k: dict(top1=100.0 * top1[k] / n,
                top5=100.0 * top5[k] / n,
                mean_per_class_top1=100.0 * float((cls_correct[k][present] / cls_count[present]).mean()))
        for k in ks
    }


def run_knn_probe(args, encoder, info, device, ckpt_path):
    """Extract train (bank) + val features with the deterministic val transform, run kNN, save json.

    Returns results dict.
    """
    train_loader = build_loader(args, "train", False)                # no augmentation for the bank
    val_loader = build_loader(args, "val", False)
    token_index = build_token_index(args.frame_indices, info, args.img_size, args.frames)

    print("extracting train features (memory bank)")
    train_feats, train_labels = extract_features(encoder, train_loader, device, token_index)
    print("extracting val features")
    val_feats, val_labels = extract_features(encoder, val_loader, device, token_index)
    print(f"bank {tuple(train_feats.shape)}, val {tuple(val_feats.shape)}")

    per_k = knn_classify(train_feats, train_labels, val_feats, val_labels,
                         args.ks, args.temperature, args.num_classes, args.knn_chunk)

    stem = os.path.splitext(os.path.basename(ckpt_path.rstrip("/")))[0]
    results = dict(checkpoint=ckpt_path, temperature=args.temperature,
                   n_train=train_feats.size(0), n_val=val_feats.size(0),
                   embed_dim=info["embed_dim"], results={str(k): v for k, v in per_k.items()})

    out_path = os.path.join(args.out_dir, f"knn_{stem}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")

    wb = init_wandb(args, info, "knn", ckpt_path)
    if wb is not None:
        flat = {f"knn/k{k}/{m}": v for k, d in per_k.items() for m, v in d.items()}
        wb.log({"ckpt_epoch": info.get("ckpt_epoch") or 0, **flat})
        wb.summary.update(flat)
        wb.summary["n_train"], wb.summary["n_val"] = results["n_train"], results["n_val"]
        import wandb
        table = wandb.Table(columns=["k", "top1", "top5", "mean_per_class_top1"],
                            data=[[k, d["top1"], d["top5"], d["mean_per_class_top1"]] for k, d in per_k.items()])
        wb.log({"knn/table": table})
        wb.finish()

    return results


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(json.dumps(vars(args), indent=2))

    if args.mode == "linear":
        assert args.checkpoint, "--checkpoint is required for linear probe"
        encoder, info = build_encoder(args, device)
        print(f"encoder info: {info}")
        best = run_linear_probe(args, encoder, info, device)
        print(f"probe DONE best_val_top1={best:.2f}")

    else:  # knn
        ckpts = args.checkpoints or [args.checkpoint]
        assert ckpts and ckpts[0], "--checkpoint or --checkpoints is required"
        for ckpt in ckpts:
            args.checkpoint = ckpt
            encoder, info = build_encoder(args, device)
            print(f"[{ckpt}] encoder info: {info}")
            results = run_knn_probe(args, encoder, info, device, ckpt)
            print(json.dumps(results, indent=2))
            del encoder
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
