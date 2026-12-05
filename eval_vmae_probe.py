"""
Frozen-encoder evaluation of VideoMAEv2 on SSv2: linear probe + kNN probe.
Port of the V-JEPA protocol (vjepa_probe.py / ssv2_knn.py) so numbers are comparable.

PLAN
====
Shared front half (both modes)
  1. parse_args / load_yaml_config : yaml keys = CLI flags with '-' -> '_', CLI overrides yaml.
  2. build_encoder                 : load VideoMAEv2 ckpt -> models/modeling_finetune.VisionTransformer,
                                     wrap so forward returns patch tokens [B, N, D] (no pooling, no head),
                                     freeze (eval + requires_grad=False). Returns (encoder, info).
  3. build_loader                  : SSv2 train/val, 16 frames, frame_step 2, 224px, ImageNet mean/std.
                                     train: RandomResizedCrop scale (0.3,1.0), ratio (0.75,1.35), NO hflip.
                                     val  : deterministic resize + center crop.
                                     Yields (clip [B,3,T,H,W], label [B]).
  4. encode                        : bf16 autocast + no_grad -> tokens [B, N, D], N = (T/tubelet)*(H/p)^2
                                     (1568 for tubelet 2, patch 16, 224px). Optional --frame-indices.

Linear probe (--mode linear)
  5. ProbeHead                     : mean-pool over N -> Linear(D, num_classes)  (or attentive pooling).
  6. run_epoch                     : CE loss on head only, Adam lr 1e-3, wd 0, no schedule.
  7. run_linear_probe              : epochs x (train pass + val pass), log loss/top1/top5,
                                     save best_head.pth on val top-1 improvement, last.pth every epoch (--resume).
  8. report                        : best_val_top1.

kNN probe (--mode knn)
  5. extract_features              : val transform for BOTH splits, mean over N, L2-normalise -> [N_clips, D].
  6. knn_classify                  : cosine sim to train bank, top max_k, weights softmax(sim / T=0.07),
                                     sum one-hot labels of first k, argmax, for k in {10,20,100,200}.
  7. run_knn_probe                 : top-1, top-5, mean-per-class top-1 per k -> json (+ optional W&B).

VideoMAEv2-specific checks (step 2)
  - weights key: 'model' / 'module' (finetune) or 'model' with 'encoder.' prefix (pretrain ckpt).
  - tubelet 2, patch 16 by default; infer from patch_embed.proj.weight [D, C, t, p, p].
  - pos_embed is a fixed sinusoid table (not a parameter) -> missing key is expected.
  - --token-norm: which norm to apply to returned tokens (encoder 'norm', 'fc_norm', or none).
"""
import argparse
import json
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
                    help="factory name in models/modeling_finetune.py; 'auto' = pick from embed dim")
    ap.add_argument("--model-key", type=str, default="model|module", help="'|'-separated keys to try")
    ap.add_argument("--model-prefix", type=str, default="auto",
                    help="prefix to strip, e.g. 'encoder.'; 'auto' = detect ('' for none)")
    ap.add_argument("--tubelet-size", type=int, default=2)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--token-norm", choices=["auto", "norm", "fc_norm", "none"], default="auto",
                    help="norm applied to returned tokens; auto = fc_norm if the ckpt has it, else norm")
    ap.add_argument("--frame-indices", type=int, nargs="+", default=None,
                    help="keep only tokens of these frames (default: all)")

    # --- data ---
    ap.add_argument("--data-root", type=str, default=None, help="SSv2 video dir (<id>.webm)")
    ap.add_argument("--video-ext", type=str, default="webm")
    ap.add_argument("--train-manifest", type=str, default=None, help="SSv2 train.json")
    ap.add_argument("--val-manifest", type=str, default=None, help="SSv2 validation.json")
    ap.add_argument("--labels-file", type=str, default=None, help="SSv2 labels.json")
    ap.add_argument("--num-classes", type=int, default=174)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)

    # --- linear probe ---
    ap.add_argument("--head", choices=["linear", "attentive", "attentive_pooler"], default="linear")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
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
_DROP_PREFIXES = ("decoder", "encoder_to_decoder", "mask_token", "head.")
_V2_FACTORIES = {384: "vit_small_patch16_224", 768: "vit_base_patch16_224",
                 1024: "vit_large_patch16_224", 1280: "vit_huge_patch16_224",
                 1408: "vit_giant_patch14_224"}


def load_checkpoint_state_dict(ckpt_path, model_key, model_prefix="auto"):
    """Return a clean encoder state_dict (keys like 'patch_embed.proj.weight', 'blocks.0....').

    Handles finetune ckpts ({'model': vit sd}) and pretrain ckpts ({'model': {'encoder.*', 'decoder.*', ...}}).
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
    if ckpt_epoch is not None:
        print(f"[ckpt] epoch {ckpt_epoch}")

    # generic wrappers first
    for wrap in ("module.", "backbone."):
        if all(k.startswith(wrap) for k in sd):
            sd = {k[len(wrap):]: v for k, v in sd.items()}

    if model_prefix == "auto":
        model_prefix = "encoder." if "encoder.patch_embed.proj.weight" in sd else ""
    if model_prefix:
        sd = {k[len(model_prefix):]: v for k, v in sd.items() if k.startswith(model_prefix)}
        print(f"[ckpt] stripped prefix '{model_prefix}'")

    sd = {k: v for k, v in sd.items() if not k.startswith(_DROP_PREFIXES)}
    if "patch_embed.proj.weight" not in sd:
        raise KeyError(f"no 'patch_embed.proj.weight' after prefix handling; sample keys: {list(sd)[:10]}")
    return sd, ckpt_epoch


def infer_arch(state_dict):
    """Read arch from weights. patch_embed.proj.weight is [D, C, t, p, p]."""
    D, C, t, p, _ = state_dict["patch_embed.proj.weight"].shape
    depth = len({int(k.split(".")[1]) for k in state_dict if k.startswith("blocks.")})
    return dict(
        embed_dim=D, in_chans=C, tubelet_size=t, patch_size=p, depth=depth,
        has_fc_norm="fc_norm.weight" in state_dict,
        has_norm="norm.weight" in state_dict,
        learnable_pos_emb="pos_embed" in state_dict,
        layer_scale="blocks.0.gamma_1" in state_dict,
        cos_attn="blocks.0.attn.scale" in state_dict,
    )


class TokenEncoder(nn.Module):
    """Wraps modeling_finetune.VisionTransformer to return patch tokens [B, N, D].

    Mirrors VisionTransformer.forward_features but stops before pooling:
      patch_embed -> + pos_embed -> pos_drop -> blocks -> optional norm (per token_norm)
    No CLS token; token order is (t, h, w).
    """

    def __init__(self, vit, token_norm="norm"):
        super().__init__()
        self.vit = vit
        self.token_norm = token_norm

    def forward(self, x):                                        # [B, 3, T, H, W]
        v = self.vit
        x = v.patch_embed(x)                                     # [B, N, D]
        if v.pos_embed is not None:
            x = x + v.pos_embed.type_as(x).to(x.device)          # [1, N, D] broadcast
        x = v.pos_drop(x)
        for blk in v.blocks:
            x = blk(x)
        if self.token_norm == "norm":
            x = v.norm(x)
        elif self.token_norm == "fc_norm":
            x = v.fc_norm(x)
        return x


def build_encoder(args, device):
    """Build frozen VideoMAEv2 encoder. Returns (encoder, info)."""
    from models import modeling_finetune                        # needs timm; repo root on sys.path

    sd, ckpt_epoch = load_checkpoint_state_dict(args.checkpoint, args.model_key, args.model_prefix)
    arch = infer_arch(sd)

    model_name = args.model
    if model_name == "auto":
        if arch["embed_dim"] not in _V2_FACTORIES:
            raise ValueError(f"no factory for embed_dim {arch['embed_dim']}; pass --model")
        model_name = _V2_FACTORIES[arch["embed_dim"]]

    token_norm = args.token_norm
    if token_norm == "auto":
        token_norm = "fc_norm" if arch["has_fc_norm"] else ("norm" if arch["has_norm"] else "none")
    if token_norm == "fc_norm" and not arch["has_fc_norm"]:
        raise ValueError("--token-norm fc_norm but checkpoint has no fc_norm (pretrain ckpts only have 'norm')")
    if token_norm == "norm" and not arch["has_norm"]:
        raise ValueError("--token-norm norm but checkpoint has no final 'norm'")

    vit = getattr(modeling_finetune, model_name)(
        num_classes=1,                                          # 0 crashes in VisionTransformer.__init__
        img_size=args.img_size,
        all_frames=args.frames,
        tubelet_size=arch["tubelet_size"],
        use_mean_pooling=arch["has_fc_norm"],                   # False -> real 'norm', no fc_norm
        use_learnable_pos_emb=arch["learnable_pos_emb"],
        init_values=1.0 if arch["layer_scale"] else 0.0,        # actual gammas come from the ckpt
        cos_attn=arch["cos_attn"],
    )
    vit.head = nn.Identity()                                    # unused: TokenEncoder stops before pooling
    if vit.embed_dim != arch["embed_dim"] or len(vit.blocks) != arch["depth"]:
        raise ValueError(f"{model_name} (D={vit.embed_dim}, depth={len(vit.blocks)}) does not match "
                         f"checkpoint (D={arch['embed_dim']}, depth={arch['depth']})")
    if vit.patch_embed.patch_size[0] != arch["patch_size"]:
        raise ValueError(f"{model_name} patch {vit.patch_embed.patch_size} != ckpt patch {arch['patch_size']}")

    missing, unexpected = vit.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"missing keys when loading encoder: {missing}")
    if unexpected:
        print(f"[ckpt] WARNING unexpected keys ignored: {unexpected}")

    enc = TokenEncoder(vit, token_norm).to(device).eval()
    enc.requires_grad_(False)

    n_tokens = (args.frames // arch["tubelet_size"]) * (args.img_size // arch["patch_size"]) ** 2
    info = dict(embed_dim=arch["embed_dim"], patch_size=arch["patch_size"],
                tubelet_size=arch["tubelet_size"], depth=arch["depth"], model=model_name,
                token_norm=token_norm, num_tokens=n_tokens, ckpt_epoch=ckpt_epoch)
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


class SSv2Dataset(torch.utils.data.Dataset):
    """Official SSv2 annotations: something-something-v2-{train,validation}.json + -labels.json.

    Each annotation: {"id": "78687", "template": "Holding [something] next to [something]", ...};
    labels.json maps the template without brackets -> class index (as a string).
    Video file: <video_dir>/<id>.<ext>. One clip per video: `frames` frames, stride `frame_step`.
    """

    def __init__(self, video_dir, ann_file, labels_file, frames=16, frame_step=2, img_size=224,
                 train=False, ext="webm"):
        with open(labels_file) as f:
            label_map = {k: int(v) for k, v in json.load(f).items()}
        with open(ann_file) as f:
            ann = json.load(f)
        self.samples = []
        for a in ann:
            tmpl = a["template"].replace("[", "").replace("]", "")
            self.samples.append((os.path.join(video_dir, f"{a['id']}.{ext}"), label_map[tmpl]))
        # fail fast on a wrong --data-root / --video-ext instead of inside a DataLoader worker
        probe = random.Random(0).sample(self.samples, min(20, len(self.samples)))
        missing = [p for p, _ in probe if not os.path.isfile(p)]
        if len(missing) == len(probe):
            raise FileNotFoundError(
                f"none of {len(probe)} sampled videos exist, e.g. {missing[0]}. Check --data-root "
                f"(folder holding <id>.{ext}) and --video-ext; the paths in pretrain_train.txt show the real folder.")
        if missing:
            print(f"[data] WARNING {len(missing)}/{len(probe)} sampled videos missing, e.g. {missing[0]}")
        self.frames, self.frame_step, self.img_size, self.train = frames, frame_step, img_size, train
        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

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
        return (x - self.mean) / self.std

    def __getitem__(self, i):
        from decord import VideoReader, cpu
        path, label = self.samples[i]
        try:
            vr = VideoReader(path, num_threads=1, ctx=cpu(0))
            frames = vr.get_batch(list(self._frame_indices(len(vr)))).asnumpy()   # [T, H, W, 3] uint8
        except Exception as e:
            raise RuntimeError(f"failed to decode {path}: {e}") from e
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)    # [T, 3, H, W]
        x = self._transform(x)
        return x.permute(1, 0, 2, 3).contiguous(), label                       # [3, T, H, W]


def build_loader(args, split, train_transform):
    """SSv2 loader yielding (clip [B,3,T,H,W] float, ImageNet-normalised, label [B] long)."""
    ann = {"train": args.train_manifest, "val": args.val_manifest}[split]
    for name, val in [("--data-root", args.data_root), (f"--{split}-manifest", ann),
                      ("--labels-file", args.labels_file)]:
        if not val:
            raise ValueError(f"{name} is required")
    ds = SSv2Dataset(args.data_root, ann, args.labels_file, args.frames, args.frame_step,
                     args.img_size, train=train_transform, ext=args.video_ext)
    print(f"[data] {split}: {len(ds)} videos ({'train' if train_transform else 'val'} transform)")
    return torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=train_transform, drop_last=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0)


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
    """bf16 autocast forward -> tokens [B, N, D] (float32)."""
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
    head='attentive_pooler' : TODO V-JEPA AttentivePooler-style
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


def run_epoch(encoder, head, loader, optimizer, device, token_index, train, epoch=0, log_every=50,
              wb=None, wb_log_every=20):
    """One pass. Encoder forward under no_grad (inside encode), head forward/backward if train.

    If wb is given and train=True, logs step/{loss,top1,top5,lr} every wb_log_every iterations
    against global_step = epoch * len(loader) + it.
    Returns dict(loss, top1, top5): loss averaged per sample, top-k in %.
    """
    head.train(train)
    tag = "train" if train else "val"
    tot_loss, tot_top1, tot_top5, n = 0.0, 0, 0, 0

    for it, (clip, label) in enumerate(loader):
        clip = clip.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        tokens = encode(encoder, clip, token_index)              # [B, N, D] float32, frozen

        with torch.set_grad_enabled(train):
            logits = head(tokens)                                # [B, num_classes]
            loss = F.cross_entropy(logits, label)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        bs = label.size(0)
        c1, c5 = accuracy(logits.detach(), label, (1, 5))
        tot_loss += loss.item() * bs
        tot_top1 += c1
        tot_top5 += c5
        n += bs
        if wb is not None and train and wb_log_every and it % wb_log_every == 0:
            wb.log({"global_step": epoch * len(loader) + it, "step/loss": loss.item(),
                    "step/top1": 100.0 * c1 / bs, "step/top5": 100.0 * c5 / bs,
                    "step/lr": optimizer.param_groups[0]["lr"]})
        if log_every and it % log_every == 0:
            print(f"[ep {epoch}] {tag} it {it}/{len(loader)} loss {tot_loss / n:.4f} "
                  f"top1 {100 * tot_top1 / n:.2f} top5 {100 * tot_top5 / n:.2f}", flush=True)

    n = max(n, 1)
    return dict(loss=tot_loss / n, top1=100.0 * tot_top1 / n, top5=100.0 * tot_top5 / n)


def save_checkpoint(path, head, optimizer, epoch, best_top1, best_epoch=None, wandb_run_id=None):
    """Write head + optimizer + epoch + best; tmp file + rename so a crash never leaves a broken file."""
    tmp = path + ".tmp"
    torch.save(dict(head=head.state_dict(), optimizer=optimizer.state_dict(),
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

    head = ProbeHead(info["embed_dim"], args.num_classes, args.head).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    last_path = os.path.join(args.out_dir, "last.pth")
    best_path = os.path.join(args.out_dir, "best_head.pth")
    log_path = os.path.join(args.out_dir, "log.jsonl")

    start_epoch, best, best_epoch, run_id = 0, 0.0, None, None
    if args.resume and os.path.isfile(last_path):
        ck = torch.load(last_path, map_location="cpu")
        head.load_state_dict(ck["head"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch, best = ck["epoch"] + 1, ck["best_top1"]
        best_epoch, run_id = ck.get("best_epoch"), ck.get("wandb_run_id")
        print(f"resumed from {last_path}: finished epoch {ck['epoch']}, best {best:.2f}")

    wb = init_wandb(args, info, "linear", args.checkpoint, run_id=run_id)
    if wb is not None:
        wb.summary["n_train"], wb.summary["n_val"] = len(train_loader.dataset), len(val_loader.dataset)

    for epoch in range(start_epoch, args.epochs):
        tr = run_epoch(encoder, head, train_loader, optimizer, device, token_index, True, epoch,
                       wb=wb, wb_log_every=args.wandb_log_every)
        va = run_epoch(encoder, head, val_loader, None, device, token_index, False, epoch)

        if va["top1"] > best:
            best, best_epoch = va["top1"], epoch
            torch.save(head.state_dict(), best_path)
        save_checkpoint(last_path, head, optimizer, epoch, best, best_epoch,
                        wandb_run_id=wb.id if wb is not None else None)

        rec = dict(epoch=epoch,
                   **{f"train_{k}": v for k, v in tr.items()},
                   **{f"val_{k}": v for k, v in va.items()},
                   best_val_top1=best)
        print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if wb is not None:
            wb.log({"epoch": epoch, **{f"epoch/{k}": v for k, v in rec.items() if k != "epoch"}})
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
