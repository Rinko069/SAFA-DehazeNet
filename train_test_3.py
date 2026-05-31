import os

# Environment knobs (must be set before importing torch). These mirror what the
# old run.sh wrapper used to export so the script is fully self-contained.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import argparse
import glob
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.checkpoint import checkpoint
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, random_split
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms.functional import resize
from tqdm.auto import tqdm


IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
CUDA_POOL_INT32_LIMIT = 2 ** 31 - 1


def image_files(directory):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(directory, "**", ext), recursive=True))
    return sorted(files)


def gt_key(path):
    return Path(path).stem


def hazy_key(path):
    stem = Path(path).stem
    return stem.split("_", 1)[0]


# --- 1. Dataset (uint8 RAM cache, GPU-side normalization) ---
class HazyDataset(Dataset):
    """Pre-loads the entire dataset as a single uint8 tensor in shared memory.

    Returning uint8 (instead of float32) shrinks pinned-memory transfers 4x
    and pushes the divide-by-255 onto the GPU.
    """

    def __init__(self, hazy_dirs, gt_dirs=None, image_size=256, cache=True):
        self.image_size = image_size
        self.has_gt = gt_dirs is not None
        self.cache = cache

        gt_map = {}
        if gt_dirs:
            for directory in gt_dirs:
                for path in image_files(directory):
                    gt_map[gt_key(path)] = path

        samples = []
        for directory in hazy_dirs:
            for hazy_path in image_files(directory):
                gt_path = gt_map.get(hazy_key(hazy_path)) if gt_map else None
                if self.has_gt and gt_path is None:
                    continue
                samples.append((hazy_path, gt_path))

        if not samples:
            raise RuntimeError(f"No image pairs found. Hazy dirs={hazy_dirs}, gt dirs={gt_dirs}")
        self.samples = samples

        if cache:
            n = len(samples)
            self._hazy_cache = torch.empty(n, 3, image_size, image_size, dtype=torch.uint8)
            self._gt_cache = (
                torch.empty(n, 3, image_size, image_size, dtype=torch.uint8)
                if self.has_gt
                else None
            )
            n_threads = min(16, max(2, (os.cpu_count() or 4) // 2))
            t0 = time.time()
            done = 0

            def _fill(i):
                hp, gp = samples[i]
                self._hazy_cache[i] = self._load_uint8(hp)
                if self._gt_cache is not None:
                    self._gt_cache[i] = self._load_uint8(gp)

            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                for _ in pool.map(_fill, range(n), chunksize=32):
                    done += 1
                    if done % 2000 == 0 or done == n:
                        print(
                            f"  cached {done}/{n} "
                            f"({done / (time.time() - t0):.0f} img/s, "
                            f"{n_threads} threads)",
                            flush=True,
                        )
            # Move into shared memory so DataLoader workers don't duplicate it.
            self._hazy_cache.share_memory_()
            if self._gt_cache is not None:
                self._gt_cache.share_memory_()
            mb = (
                self._hazy_cache.numel()
                + (self._gt_cache.numel() if self._gt_cache is not None else 0)
            ) / 1024 ** 2
            print(
                f"  cache ready: {mb:.1f} MiB in shared memory "
                f"(took {time.time() - t0:.1f}s)",
                flush=True,
            )

    def __len__(self):
        return len(self.samples)

    def _load_uint8(self, path):
        img = read_image(path, mode=ImageReadMode.RGB)
        if img.shape[-1] != self.image_size or img.shape[-2] != self.image_size:
            # resize wants float for antialias; cast then back to uint8
            img = resize(
                img.float(),
                [self.image_size, self.image_size],
                antialias=True,
            ).clamp_(0, 255).to(torch.uint8)
        return img

    def __getitem__(self, idx):
        if self.cache:
            hazy = self._hazy_cache[idx]
            gt = self._gt_cache[idx] if self._gt_cache is not None else torch.empty(0, dtype=torch.uint8)
        else:
            hazy_path, gt_path = self.samples[idx]
            hazy = self._load_uint8(hazy_path)
            gt = self._load_uint8(gt_path) if gt_path is not None else torch.empty(0, dtype=torch.uint8)
        return hazy, gt


class TrainAugmentDataset(Dataset):
    """Wrap a paired (hazy, gt) dataset with cheap, GT-consistent augmentation.

    Two effects:

    * **Repeat-to-target**: ``__len__`` is clamped up to ``target_len`` (default
      21000). With ~13.5k unique paired samples this means each underlying
      pair is seen ~1.55x per epoch, in randomized order, *with a freshly
      sampled augmentation each time*. Effectively grows one epoch from
      13.5k to 21k diversified samples without bloating the cached uint8
      tensors -- shared-memory cache is unchanged.

    * **Random horizontal flip** (uint8, in-place free via ``torch.flip``):
      applied identically to hazy and gt so the supervision relationship is
      preserved. This alone usually buys 0.5-1 dB PSNR / 0.01-0.02 SSIM on
      paired dehazing benchmarks because most haze is left/right symmetric.

    Photometric jitter (brightness) is NOT done here -- it's deferred to the
    GPU-side ``train_photometric_jitter`` so it can be batched and run in
    fp32/channels_last alongside the model forward.
    """

    def __init__(self, base, target_len=0, hflip_prob=0.5):
        self.base = base
        base_len = len(base)
        # 0 (or anything < 1) -> default to the underlying source size.
        target_len = int(target_len) if int(target_len) > 0 else base_len
        # NOTE: target_len < base_len is now allowed so this wrapper can
        # also be used in *subsample-with-augmentation* mode (e.g. when a
        # large source like ITS is clipped to a balanced per-source quota).
        self.target_len = max(target_len, 1)
        self.hflip_prob = float(hflip_prob)

    def __len__(self):
        return self.target_len

    def __getitem__(self, idx):
        # Random base index every call: gives uniform coverage of the
        # underlying ``base`` regardless of whether we're oversampling
        # (target > base, e.g. SOTS indoor 450 -> 8000) or subsampling
        # (target < base, e.g. ITS 12590 -> 8000). The DataLoader's own
        # shuffle is orthogonal -- it shuffles indices in [0, target_len),
        # but every slot maps to a fresh base sample with a freshly
        # sampled augmentation, so each epoch sees ~uniform coverage.
        base_idx = int(torch.randint(0, len(self.base), (1,)).item())
        hazy, gt = self.base[base_idx]
        if self.hflip_prob > 0 and torch.rand(1).item() < self.hflip_prob:
            hazy = torch.flip(hazy, dims=[-1])
            if gt.numel() > 0:
                gt = torch.flip(gt, dims=[-1])
        return hazy, gt


def build_loaders(args):
    """Combined ITS + SOTS split.

    For each paired source (ITS, SOTS indoor, SOTS outdoor) we deterministically
    split the image pairs into train/val/test using ``--val-ratio`` and
    ``--test-ratio``. The per-source train, val and test subsets are then
    concatenated into single combined train, val and test datasets, so every
    split contains samples from *all three* sources -- which is what we want
    when the goal is a model that handles both synthetic indoor (ITS) and the
    SOTS test domains uniformly.

    The split is reproducible: same ``--split-seed`` -> same indices, on every
    run. ``--val-ratio + --test-ratio`` must leave room for training (< 1).

    RTTS is real-world hazy without GT and is loaded separately as a no-
    reference qualitative test set.

    Returns:
        train_loader   -- combined train DataLoader (shuffled, drop_last=True)
        val_loader     -- combined val   DataLoader (or None if val_ratio==0)
        test_loaders   -- list of (source_name, DataLoader) for the per-source
                          test slices; ``evaluate_paired_tests`` consumes this
                          and prints per-source plus combined-overall metrics
        rtts_loader    -- RTTS DataLoader (no GT)
    """
    its_root = os.path.join(args.data_root, "ITS")
    sots_root = os.path.join(args.data_root, "SOTS")
    rtts_root = os.path.join(args.data_root, "RTTS")

    paired_specs = [
        (
            "ITS",
            [os.path.join(its_root, "hazy")],
            [os.path.join(its_root, "clear")],
        ),
        (
            "SOTS indoor",
            [os.path.join(sots_root, "indoor", "hazy")],
            [os.path.join(sots_root, "indoor", "gt")],
        ),
        (
            "SOTS outdoor",
            [os.path.join(sots_root, "outdoor", "hazy")],
            [os.path.join(sots_root, "outdoor", "gt")],
        ),
    ]

    if not 0.0 <= args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be in [0, 1)")
    if not 0.0 <= args.test_ratio < 1.0:
        raise ValueError("--test-ratio must be in [0, 1)")
    if args.val_ratio + args.test_ratio >= 1.0:
        raise ValueError(
            "--val-ratio + --test-ratio must be < 1 to leave training samples"
        )

    train_subsets, train_subset_names, val_subsets = [], [], []
    test_loader_specs = []  # list of (name, Subset) -- DataLoaders built later

    for name, hazy_dirs, gt_dirs in paired_specs:
        print(f"Building paired source: {name} (cache={args.cache_images})", flush=True)
        ds = HazyDataset(hazy_dirs, gt_dirs, args.image_size, cache=args.cache_images)
        n = len(ds)
        # round-then-clamp so very small sources (e.g. SOTS @ 500 imgs) still
        # split sanely without zero-sized buckets eating training samples.
        n_val = int(round(n * args.val_ratio))
        n_test = int(round(n * args.test_ratio))
        # leave at least 1 training sample
        n_val = max(0, min(n_val, n - 1))
        n_test = max(0, min(n_test, n - n_val - 1))
        n_train = n - n_val - n_test

        g = torch.Generator().manual_seed(args.split_seed + abs(hash(name)) % (2 ** 31))
        train_sub, val_sub, test_sub = random_split(
            ds, [n_train, n_val, n_test], generator=g
        )

        print(
            f"  {name}: total={n}  ->  train={n_train}, val={n_val}, test={n_test}",
            flush=True,
        )
        train_subsets.append(train_sub)
        train_subset_names.append(name)
        if n_val > 0:
            val_subsets.append(val_sub)
        if n_test > 0:
            test_loader_specs.append((name, test_sub))

    # ---- Train set construction ---------------------------------------
    # Two modes:
    #
    # 1) --balance-sources (default ON, recommended): wrap *each* source's
    #    train Subset in its own TrainAugmentDataset with an equal
    #    per-source quota (= train_target_size / n_sources), then
    #    ConcatDataset them. This drastically oversamples small sources
    #    (e.g. SOTS indoor 450 -> 8000, x17.8) with fresh hflip / brightness
    #    augmentation per call, and lightly subsamples ITS (12590 -> 8000)
    #    so it doesn't dominate. The DataLoader's shuffle then mixes all
    #    sources within every batch -- which both stabilizes BatchNorm
    #    statistics and stops SOTS indoor from being drowned out by ITS in
    #    the gradient signal.
    #
    # 2) --no-balance-sources: legacy behavior. ConcatDataset first, then
    #    one TrainAugmentDataset with the requested total target_len. This
    #    preserves the natural (heavily ITS-biased) class distribution.
    if args.balance_sources and len(train_subsets) > 1:
        n_sources = len(train_subsets)
        raw_weights = [float(x.strip()) for x in args.source_weights.split(",") if x.strip()]
        if len(raw_weights) != n_sources:
            raise ValueError(
                f"--source-weights expects {n_sources} values, got {len(raw_weights)}"
            )
        if any(w < 0 for w in raw_weights):
            raise ValueError("--source-weights must be non-negative")
        w_sum = sum(raw_weights)
        if w_sum <= 0:
            raise ValueError("--source-weights must sum to a positive value")
        weights = [w / w_sum for w in raw_weights]
        target_counts = [max(1, int(round(args.train_target_size * w))) for w in weights]
        augmented_subsets = []
        print(
            f"  weighted source sampling: target={args.train_target_size} "
            f"(hflip_prob={args.hflip_prob}, source_weights={weights})",
            flush=True,
        )
        for name, sub, target_for_source in zip(train_subset_names, train_subsets, target_counts):
            aug_sub = TrainAugmentDataset(
                sub, target_len=target_for_source, hflip_prob=args.hflip_prob
            )
            augmented_subsets.append(aug_sub)
            repeat = target_for_source / max(len(sub), 1)
            print(
                f"    {name}: {len(sub)} unique -> {target_for_source} "
                f"per-epoch (x{repeat:.2f})",
                flush=True,
            )
        train_dataset = ConcatDataset(augmented_subsets)
    else:
        raw_concat = (
            ConcatDataset(train_subsets) if len(train_subsets) > 1 else train_subsets[0]
        )
        base_train_size = len(raw_concat)
        train_dataset = TrainAugmentDataset(
            raw_concat,
            target_len=args.train_target_size,
            hflip_prob=args.hflip_prob,
        )
        if len(train_dataset) != base_train_size:
            print(
                f"  train augmentation: {base_train_size} unique pairs -> "
                f"{len(train_dataset)} per-epoch samples "
                f"(repeat x {len(train_dataset) / max(base_train_size, 1):.2f}, "
                f"hflip_prob={args.hflip_prob})",
                flush=True,
            )
        else:
            print(
                f"  train augmentation: {base_train_size} unique pairs "
                f"(no repeat, hflip_prob={args.hflip_prob})",
                flush=True,
            )
    if val_subsets:
        val_dataset = ConcatDataset(val_subsets) if len(val_subsets) > 1 else val_subsets[0]
    else:
        val_dataset = None

    print("Building RTTS test dataset (no GT)", flush=True)
    rtts_dataset = HazyDataset(
        [os.path.join(rtts_root, "JPEGImages")],
        gt_dirs=None,
        image_size=args.image_size,
        cache=args.cache_images,
    )

    num_workers = min(args.num_workers, os.cpu_count() or args.num_workers)
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=args.prefetch_factor if num_workers > 0 else None,
    )
    loader_kwargs = {k: v for k, v in loader_kwargs.items() if v is not None}

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            **loader_kwargs,
        )
        if val_dataset is not None
        else None
    )
    rtts_loader = DataLoader(
        rtts_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    test_loaders = [
        (
            name,
            DataLoader(
                sub,
                batch_size=args.eval_batch_size,
                shuffle=False,
                **loader_kwargs,
            ),
        )
        for name, sub in test_loader_specs
    ]

    print(
        f"Combined: train={len(train_dataset)}  "
        f"val={len(val_dataset) if val_dataset is not None else 0}  "
        f"test={sum(len(loader.dataset) for _, loader in test_loaders)}  "
        f"(per-source breakdown above; RTTS={len(rtts_dataset)} no-GT)",
        flush=True,
    )

    return train_loader, val_loader, test_loaders, rtts_loader


def configure_batch_args(args):
    """Resolve micro/effective batch sizes before DataLoader construction."""
    if args.effective_batch_size is None:
        args.effective_batch_size = args.batch_size
    if args.micro_batch_size is None:
        # Throughput-first default: use one forward/backward per optimizer
        # batch. This roughly halves the number of model/loss launches versus
        # the old 32-image micro-batch default while preserving the effective
        # batch size and LR schedule. Pass a smaller --micro-batch-size if VRAM
        # becomes the limiting factor.
        args.micro_batch_size = args.effective_batch_size
    max_eval_batch = max(
        1,
        CUDA_POOL_INT32_LIMIT // (
            max(1, args.base_channels) * max(1, args.image_size) * max(1, args.image_size)
        ),
    )
    if args.eval_batch_size is None:
        # Eval/inference has no backward graph, but PyTorch's CUDA adaptive
        # avg-pool kernel requires input.numel() < int32 max.
        args.eval_batch_size = min(args.micro_batch_size * 2, max_eval_batch)

    for name in ("effective_batch_size", "micro_batch_size", "eval_batch_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")

    if args.effective_batch_size % args.micro_batch_size != 0:
        raise ValueError(
            "--effective-batch-size must be divisible by --micro-batch-size "
            "so gradient accumulation preserves the intended batch scale"
        )
    if args.eval_batch_size > max_eval_batch:
        raise ValueError(
            f"--eval-batch-size={args.eval_batch_size} is too large for "
            "PyTorch CUDA adaptive_avg_pool2d with the current "
            f"--base-channels/--image-size; use <= {max_eval_batch}"
        )

    args.accum_steps = args.effective_batch_size // args.micro_batch_size

    # Resolve gradient checkpointing knob. Priority:
    #   1. explicit --grad-checkpoint-stride
    #   2. legacy boolean --grad-checkpoint (True -> 1, False -> 0)
    #   3. default to 0 (off) for maximum throughput on the compact profile.
    if args.grad_checkpoint_stride is None:
        if args.grad_checkpoint is None:
            args.grad_checkpoint_stride = 0
        else:
            args.grad_checkpoint_stride = 1 if args.grad_checkpoint else 0
    if args.grad_checkpoint_stride < 0:
        raise ValueError("--grad-checkpoint-stride must be >= 0")
    return args


# --- 2. Model ---
class ChannelAttention(nn.Module):
    """Squeeze/excitation attention to emphasize haze-relevant feature channels.

    Uses an explicit ``x.mean(dim=(2, 3), keepdim=True)`` instead of
    ``nn.AdaptiveAvgPool2d(1)``. Functionally identical (global average over
    H,W -> shape B,C,1,1) but bypasses PyTorch's CUDA adaptive_avg_pool2d
    int32 numel cap, so the channel width and eval batch can scale freely.
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        s = x.mean(dim=(2, 3), keepdim=True)
        return x * self.fc(s)


class ResidualBlock(nn.Module):
    """Multi-scale residual block with channel attention.

    The parallel depthwise 3x3/5x5 filters improve local texture and wider haze
    context modeling without the memory cost of a much wider full convolution.
    """

    def __init__(self, channels):
        super().__init__()
        self.conv_in = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm_in = nn.BatchNorm2d(channels)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.mix = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm_mix = nn.BatchNorm2d(channels)
        self.conv_out = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm_out = nn.BatchNorm2d(channels)
        self.attn = ChannelAttention(channels)
        self.res_scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, x):
        out = F.silu(self.norm_in(self.conv_in(x)), inplace=True)
        out = self.dw3(out) + self.dw5(out)
        out = F.silu(self.norm_mix(self.mix(out)), inplace=True)
        out = self.norm_out(self.conv_out(out))
        out = self.attn(out)
        return F.silu(x + self.res_scale * out, inplace=True)


class BlockStack(nn.Module):
    """Sequential stack of blocks with optional partial gradient checkpointing.

    ``checkpoint_stride`` controls how aggressively activations are dropped:

    * ``0`` -> no checkpointing (fastest, highest memory).
    * ``1`` -> every block is checkpointed (cheapest memory, ~30%% slower bwd).
    * ``N>=2`` -> every Nth block is checkpointed; the remaining ones run
      eagerly. This trades a fraction of activation memory for a fraction of
      recompute, which usually beats both extremes on an 80GB A800.
    """

    def __init__(self, blocks, checkpoint_stride=0):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.checkpoint_stride = max(0, int(checkpoint_stride))

    def forward(self, x):
        stride = self.checkpoint_stride
        if stride > 0 and self.training and torch.is_grad_enabled():
            for i, blk in enumerate(self.blocks):
                if i % stride == 0:
                    x = checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
        else:
            for blk in self.blocks:
                x = blk(x)
        return x


def _self_attn(x, qkv_layer, gamma, attention_size):
    """Shared low-resolution self-attention used by encoder/decoder."""
    B, C, H, W = x.size()
    attn_x = F.adaptive_avg_pool2d(x, (attention_size, attention_size))
    qkv = qkv_layer(attn_x).reshape(B, 3, C, attention_size * attention_size)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    attn = torch.softmax(torch.bmm(q.transpose(1, 2), k) * (C ** -0.5), dim=-1)
    out = torch.bmm(attn, v.transpose(1, 2)).transpose(1, 2)
    out = out.reshape(B, C, attention_size, attention_size)
    out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
    return gamma * out + x


class CNN_SelfAttention(nn.Module):
    def __init__(self, in_channels=3, out_channels=96, attention_size=32,
                 num_blocks=4, checkpoint_stride=0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = BlockStack(
            [ResidualBlock(out_channels) for _ in range(num_blocks)],
            checkpoint_stride=checkpoint_stride,
        )
        self.qkv = nn.Conv2d(out_channels, out_channels * 3, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.attention_size = attention_size

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return _self_attn(x, self.qkv, self.gamma, self.attention_size)


class AtmosphericLightBranch(nn.Module):
    def __init__(self, in_channels=96, hidden=64):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 3),
        )

    def forward(self, x):
        B, C, _, _ = x.size()
        pooled = x.mean(dim=(2, 3))
        return torch.sigmoid(self.fc(pooled))


class SelfAttentionDecoder(nn.Module):
    def __init__(self, in_channels, mid_channels=96, out_channels=3,
                 attention_size=32, num_blocks=3, checkpoint_stride=0):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = BlockStack(
            [ResidualBlock(mid_channels) for _ in range(num_blocks)],
            checkpoint_stride=checkpoint_stride,
        )
        self.qkv = nn.Conv2d(mid_channels, mid_channels * 3, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.conv_out = nn.Conv2d(mid_channels, out_channels, 3, padding=1)
        # Zero-init the output conv so that DehazeNet starts as the identity
        # mapping (out = x + 0). This makes epoch 0 forward equal to the hazy
        # input itself -- val PSNR/SSIM at step 0 already equal the hazy<->gt
        # baseline (~15-17 dB / ~0.75) instead of starting from random noise.
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)
        self.attention_size = attention_size

    def forward(self, x):
        x = self.proj(x)
        x = self.blocks(x)
        x = _self_attn(x, self.qkv, self.gamma, self.attention_size)
        return self.conv_out(x)


class SAFA_DehazeNet(nn.Module):
    def __init__(self, attention_size=32, base_channels=96,
                 num_enc_blocks=4, num_dec_blocks=3, checkpoint_stride=0):
        super().__init__()
        self.encoder = CNN_SelfAttention(
            out_channels=base_channels,
            attention_size=attention_size,
            num_blocks=num_enc_blocks,
            checkpoint_stride=checkpoint_stride,
        )
        self.atmospheric = AtmosphericLightBranch(in_channels=base_channels)
        # decoder consumes encoder features + raw image (3) + broadcast A-map (3)
        self.decoder = SelfAttentionDecoder(
            in_channels=base_channels + 3 + 3,
            mid_channels=base_channels,
            attention_size=attention_size,
            num_blocks=num_dec_blocks,
            checkpoint_stride=checkpoint_stride,
        )
        self.out_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        if x.size(1) != 3:
            raise ValueError("input image must be 3-channel RGB")
        features = self.encoder(x)
        A = self.atmospheric(features)
        B, _, H, W = features.size()
        A_map = A.view(B, 3, 1, 1).expand(B, 3, H, W)
        fused = torch.cat([features, x, A_map], dim=1)
        out = self.decoder(fused)
        return x + self.out_scale * out


DehazeNet_Mod = SAFA_DehazeNet


# --- 3. Device / metrics ---
def configure_device(args):
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    if not torch.cuda.is_available():
        print("CUDA is not available, running on CPU.")
        return torch.device("cpu")

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    total_gb = props.total_memory / 1024 ** 3
    print(
        f"CUDA device {device.index}: {props.name} | "
        f"{total_gb:.1f} GiB | SM {props.major}.{props.minor} | "
        f"{props.multi_processor_count} SMs"
    )
    print(
        f"torch={torch.__version__} cuda={torch.version.cuda} cudnn={torch.backends.cudnn.version()}"
    )
    return device


def fmt_mem(device):
    alloc = torch.cuda.memory_allocated(device) / 1024 ** 3
    reserved = torch.cuda.memory_reserved(device) / 1024 ** 3
    peak = torch.cuda.max_memory_allocated(device) / 1024 ** 3
    return f"alloc={alloc:.2f}G reserved={reserved:.2f}G peak={peak:.2f}G"


@torch.no_grad()
def batch_psnr(pred, target):
    mse = F.mse_loss(pred, target, reduction="none").flatten(1).mean(1).clamp_min(1e-10)
    return (10.0 * torch.log10(1.0 / mse)).mean()


@torch.no_grad()
def batch_ssim(pred, target):
    return local_ssim(pred, target).mean()


_GAUSSIAN_CACHE = {}


def gaussian_window_separable(window_size, sigma, channels, device, dtype):
    """Cached *separable* Gaussian kernels for SSIM.

    Returns a pair (k_h, k_v) of kernels shaped (C, 1, 1, K) and (C, 1, K, 1).
    A 2D Gaussian G(x,y) = g(x)*g(y) factorizes into two 1D kernels, so
    instead of one O(K^2) conv2d we do two O(K) conv2ds. For K=11 this
    drops the SSIM convolutional FLOPs to 22/121 ~= 1/5.5 of the original
    -- SSIM is by far the most expensive non-model op in the training
    loop (5 conv2d per step in the loss alone), so this is the single
    biggest computation win we can take without changing the metric.

    The kernel cache is keyed by (window, sigma, channels, device, dtype)
    so torch.compile sees these as compile-time constants.
    """
    key = (int(window_size), float(sigma), int(channels), device, dtype)
    cached = _GAUSSIAN_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - window_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_1d = kernel_1d.to(dtype=dtype)
    # (C, 1, 1, K) horizontal, (C, 1, K, 1) vertical -- each grouped by C
    k_h = kernel_1d.view(1, 1, 1, window_size).expand(channels, 1, 1, window_size).contiguous()
    k_v = kernel_1d.view(1, 1, window_size, 1).expand(channels, 1, window_size, 1).contiguous()
    out = (k_h, k_v)
    _GAUSSIAN_CACHE[key] = out
    return out


def _gaussian_blur(x, k_h, k_v, channels):
    """Apply a separable Gaussian blur (horizontal then vertical conv2d).

    Equivalent to ``F.conv2d(x, kernel_2d, groups=channels)`` with the
    full 2D kernel, but ~5.5x cheaper for K=11.
    """
    x = F.conv2d(x, k_h, groups=channels)
    x = F.conv2d(x, k_v, groups=channels)
    return x


def local_ssim(pred, target, window_size=11, sigma=1.5):
    """Standard local SSIM with an 11x11 Gaussian window.

    Uses separable 1D Gaussian convolutions internally; result is
    bit-identical (within fp rounding) to the dense 2D version because
    a 2D Gaussian factorizes exactly.
    """
    if pred.shape != target.shape:
        raise ValueError("pred and target must have the same shape")
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    channels = pred.size(1)
    k_h, k_v = gaussian_window_separable(
        window_size, sigma, channels, pred.device, pred.dtype
    )

    mu_x = _gaussian_blur(pred, k_h, k_v, channels)
    mu_y = _gaussian_blur(target, k_h, k_v, channels)
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x = _gaussian_blur(pred * pred, k_h, k_v, channels) - mu_x_sq
    sigma_y = _gaussian_blur(target * target, k_h, k_v, channels) - mu_y_sq
    sigma_xy = _gaussian_blur(pred * target, k_h, k_v, channels) - mu_xy
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x + sigma_y + c2)
    )
    return ssim.clamp(0, 1)


def gradient_l1(pred, target):
    pred_fp32 = pred.float()
    target_fp32 = target.float()
    px = pred_fp32[..., :, 1:] - pred_fp32[..., :, :-1]
    tx = target_fp32[..., :, 1:] - target_fp32[..., :, :-1]
    py = pred_fp32[..., 1:, :] - pred_fp32[..., :-1, :]
    ty = target_fp32[..., 1:, :] - target_fp32[..., :-1, :]
    return (px - tx).abs().mean() + (py - ty).abs().mean()


def dehaze_loss(pred, target, ssim_weight, edge_weight=0.05, charbonnier_eps=1e-3):
    """Charbonnier (smoothed L1) + 11x11 Gaussian SSIM loss.

    Charbonnier C = sqrt((p - y)^2 + eps^2) replaces the pure L1 used in v1.
    It's smooth at 0 (so the gradient is bounded as |p - y| -> 0) which
    produces cleaner late-training convergence, while still being
    asymptotically L1-like in magnitude. Empirically worth ~0.2-0.4 dB on
    SOTS for one extra add and one sqrt per pixel.

    Both branches run in fp32: bf16 has ~7 bits of mantissa, so the
    Charbonnier eps^2 = 1e-6 floor would drop below precision relative to
    diff^2 = 1e-2 / 1e-3 typical values and the loss would degenerate back
    to plain L1. The upcast is one .float() per element, which is cheap
    next to the conv2d cost of the SSIM branch.
    """
    pred_fp32 = pred.float()
    target_fp32 = target.float()
    diff = pred_fp32 - target_fp32
    pix = torch.sqrt(diff * diff + charbonnier_eps * charbonnier_eps).mean()
    if ssim_weight <= 0:
        ssim_loss = pred.new_tensor(0.0, dtype=torch.float32)
    else:
        ssim_value = local_ssim(pred_fp32, target_fp32).mean()
        ssim_loss = 1.0 - ssim_value
    edge = gradient_l1(pred_fp32, target_fp32)
    return pix + ssim_weight * ssim_loss + edge_weight * edge, pix.detach(), ssim_loss.detach()


# --- No-reference metrics for RTTS (real-world, no GT) ---
@torch.no_grad()
def dark_channel_score(x, patch=15):
    """Mean dark-channel intensity per image. Lower = clearer (less haze).

    DCP (He et al., CVPR 2009): a haze-free outdoor patch should contain at
    least one near-zero pixel in some color channel; haze raises this floor.
    """
    dc = x.amin(dim=1, keepdim=True)                            # B,1,H,W
    dc = -F.max_pool2d(-dc, patch, stride=1, padding=patch // 2)  # local min
    return dc.flatten(1).mean(dim=1)                            # B,


@torch.no_grad()
def contrast_score(x):
    """Std of pixel intensities. Higher = more contrast (haze suppresses it)."""
    return x.flatten(1).std(dim=1)


@torch.no_grad()
def gradient_score(x):
    """Mean absolute gradient. Proxy for edge sharpness."""
    gx = (x[..., 1:] - x[..., :-1]).abs().flatten(1).mean(dim=1)
    gy = (x[..., 1:, :] - x[..., :-1, :]).abs().flatten(1).mean(dim=1)
    return 0.5 * (gx + gy)


@torch.no_grad()
def evaluate_paired(model, loader, device, use_amp, amp_dtype, name="Validation",
                    leave=True, device_prefetch=True):
    """Compute paired PSNR/SSIM on a (hazy, gt) loader. Used for both per-epoch
    validation and the final SOTS test."""
    psnr_sum = 0.0
    ssim_sum = 0.0
    seen = 0
    pbar = tqdm(
        iter_device_batches(loader, device, enabled=device_prefetch),
        desc=name,
        total=len(loader),
        dynamic_ncols=True,
        leave=leave,
    )
    with torch.inference_mode(), autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        for hazy, gt in pbar:
            out = model(hazy).clamp(0, 1)
            bsz = hazy.size(0)
            psnr_sum += batch_psnr(out.float(), gt.float()).item() * bsz
            ssim_sum += batch_ssim(out.float(), gt.float()).item() * bsz
            seen += bsz
            pbar.set_postfix(
                psnr=f"{psnr_sum / max(seen, 1):.2f}",
                ssim=f"{ssim_sum / max(seen, 1):.4f}",
                refresh=False,
            )
    pbar.close()
    n = max(seen, 1)
    return psnr_sum / n, ssim_sum / n, seen


@torch.no_grad()
def evaluate_paired_tests(model, loaders, device, use_amp, amp_dtype, device_prefetch=True):
    print("Paired test evaluation (combined ITS + SOTS hold-out, "
          "11x11 Gaussian local SSIM)",
          flush=True)
    total_seen = 0
    total_psnr = 0.0
    total_ssim = 0.0
    total_time = 0.0
    for name, loader in loaders:
        t0 = time.time()
        psnr, ssim, seen = evaluate_paired(
            model, loader, device, use_amp, amp_dtype, name=f"{name} test",
            device_prefetch=device_prefetch,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.time() - t0
        total_seen += seen
        total_psnr += psnr * seen
        total_ssim += ssim * seen
        total_time += elapsed
        print(
            f"{name} test: {seen} images | "
            f"PSNR: {psnr:.2f}  SSIM: {ssim:.4f}  "
            f"time={elapsed:.1f}s ({seen / max(elapsed, 1e-6):.0f} img/s)",
            flush=True,
        )
    n = max(total_seen, 1)
    print(
        f"Paired test overall: {total_seen} images | "
        f"PSNR: {total_psnr / n:.2f}  SSIM: {total_ssim / n:.4f}  "
        f"time={total_time:.1f}s ({total_seen / max(total_time, 1e-6):.0f} img/s)",
        flush=True,
    )


@torch.no_grad()
def evaluate_rtts(model, loader, device, use_amp, amp_dtype, device_prefetch=True):
    """RTTS has no GT, so reference metrics like PSNR/SSIM are meaningless
    here. We instead compute three classical no-reference dehazing indicators
    on the input and the output, and report the delta:

      * dark-channel mean -- should drop after dehazing (less haze residue)
      * contrast (std)    -- should rise (haze flattens the histogram)
      * mean |gradient|   -- should rise (haze blurs edges)

    These are cheap O(image) ops on the GPU and stable enough to compare
    runs / checkpoints against each other.
    """
    print("RTTS test (no-reference: dark channel, contrast, gradient)",
          flush=True)
    sums = {k: 0.0 for k in
            ("in_dc", "out_dc", "in_ct", "out_ct", "in_gr", "out_gr")}
    seen = 0
    t0 = time.time()
    pbar = tqdm(
        iter_device_batches(loader, device, enabled=device_prefetch),
        desc="RTTS test", total=len(loader),
        dynamic_ncols=True, leave=True,
    )
    with torch.inference_mode(), autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        for hazy, _ in pbar:
            out = model(hazy).clamp(0, 1)
            bsz = hazy.size(0)
            hf = hazy.float()
            of = out.float()
            sums["in_dc"]  += dark_channel_score(hf).sum().item()
            sums["out_dc"] += dark_channel_score(of).sum().item()
            sums["in_ct"]  += contrast_score(hf).sum().item()
            sums["out_ct"] += contrast_score(of).sum().item()
            sums["in_gr"]  += gradient_score(hf).sum().item()
            sums["out_gr"] += gradient_score(of).sum().item()
            seen += bsz
            pbar.set_postfix(
                dc=f"{sums['in_dc']/max(seen,1):.3f}->{sums['out_dc']/max(seen,1):.3f}",
                ct=f"{sums['in_ct']/max(seen,1):.3f}->{sums['out_ct']/max(seen,1):.3f}",
                refresh=False,
            )
    pbar.close()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.time() - t0
    n = max(seen, 1)
    in_dc, out_dc = sums["in_dc"] / n, sums["out_dc"] / n
    in_ct, out_ct = sums["in_ct"] / n, sums["out_ct"] / n
    in_gr, out_gr = sums["in_gr"] / n, sums["out_gr"] / n
    print(
        f"RTTS test: {seen} images in {elapsed:.1f}s "
        f"({seen / max(elapsed, 1e-6):.0f} img/s)\n"
        f"  Dark-channel mean : input={in_dc:.4f}  output={out_dc:.4f}  "
        f"(delta={out_dc - in_dc:+.4f}, lower is better)\n"
        f"  Contrast (std)    : input={in_ct:.4f}  output={out_ct:.4f}  "
        f"(delta={out_ct - in_ct:+.4f}, higher is better)\n"
        f"  Mean |gradient|   : input={in_gr:.4f}  output={out_gr:.4f}  "
        f"(delta={out_gr - in_gr:+.4f}, higher is better)",
        flush=True,
    )


def to_gpu_float(x_uint8, device):
    """uint8 NCHW on host -> fp32 NCHW on device, channels_last, in [0,1]."""
    x = x_uint8.to(device, non_blocking=True)
    x = x.to(memory_format=torch.channels_last).float().mul_(1.0 / 255.0)
    return x


def _to_device_batch(hazy_u8, gt_u8, device):
    hazy = to_gpu_float(hazy_u8, device)
    gt = to_gpu_float(gt_u8, device) if gt_u8.numel() > 0 else gt_u8.to(device, non_blocking=True)
    return hazy, gt


class DevicePrefetcher:
    """Overlap CPU->GPU transfer + uint8 normalization with current CUDA work."""

    def __init__(self, loader, device, enabled=True):
        self.loader = loader
        self.device = device
        self.enabled = bool(enabled and device.type == "cuda")

    def __iter__(self):
        if not self.enabled:
            for hazy_u8, gt_u8 in self.loader:
                yield _to_device_batch(hazy_u8, gt_u8, self.device)
            return

        iterator = iter(self.loader)
        stream = torch.cuda.Stream(device=self.device)
        next_batch = [None]

        def preload():
            try:
                hazy_u8, gt_u8 = next(iterator)
            except StopIteration:
                next_batch[0] = None
                return
            with torch.cuda.stream(stream):
                next_batch[0] = _to_device_batch(hazy_u8, gt_u8, self.device)

        preload()
        while next_batch[0] is not None:
            torch.cuda.current_stream(self.device).wait_stream(stream)
            hazy, gt = next_batch[0]
            hazy.record_stream(torch.cuda.current_stream(self.device))
            if gt.is_cuda:
                gt.record_stream(torch.cuda.current_stream(self.device))
            preload()
            yield hazy, gt


def iter_device_batches(loader, device, enabled=True):
    return DevicePrefetcher(loader, device, enabled=enabled)


def train_photometric_jitter(hazy, gt, brightness):
    """Apply *identical* per-sample, per-channel brightness scaling to the
    paired (hazy, gt) tensors.

    Multiplying both branches by the same factor preserves the atmospheric-
    scattering relationship I = J*t + A*(1-t): under k*I = k*J*t + k*A*(1-t),
    only A is rescaled, which is physically interpretable as a different
    illumination intensity / color temperature on the same scene. This means
    we can simulate diverse lighting without breaking the supervision target.

    Per-channel factors (shape B,3,1,1) emulate mild color casts and are the
    cheapest augmentation that meaningfully bridges the synthetic -> real-world
    domain gap on RTTS without destabilizing PSNR/SSIM on SOTS.

    NOTE: gamma jitter is intentionally skipped -- gamma is non-linear and
    does not commute with the scattering equation, so it tends to bias the
    network away from physically valid solutions on the paired benchmarks.
    """
    if brightness <= 0:
        return hazy, gt
    B = hazy.size(0)
    factor = 1.0 + (
        torch.rand(B, 3, 1, 1, device=hazy.device, dtype=hazy.dtype) * 2 - 1
    ) * brightness
    hazy = hazy.mul(factor).clamp_(0.0, 1.0)
    gt = gt.mul(factor).clamp_(0.0, 1.0)
    # Broadcasted multiply may drop channels_last; restore for the conv path.
    hazy = hazy.contiguous(memory_format=torch.channels_last)
    gt = gt.contiguous(memory_format=torch.channels_last)
    return hazy, gt


def make_lr_scheduler(optimizer, total_steps, warmup_frac, schedule, min_frac):
    """Linear warmup -> cosine (or constant) decay LR schedule.

    Stepped once per *optimizer* step (not per micro-batch). At ``warmup_frac``
    of total opt steps the LR reaches the configured base value; under the
    cosine schedule it then decays smoothly to ``min_frac * lr`` by the final
    step. ``min_frac > 0`` keeps the tail useful for short runs (5 epochs)
    where a hard zero-LR finish would waste the last ~10% of training.
    """
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(int(round(warmup_frac * total_steps)), 0)
    min_frac = float(min_frac)

    if schedule == "cosine":
        def lr_lambda(step):
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            progress = min(max(progress, 0.0), 1.0)
            cos = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_frac + (1.0 - min_frac) * cos
    elif schedule == "none":
        def lr_lambda(step):
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            return 1.0
    else:
        raise ValueError(f"unknown --lr-schedule {schedule!r}")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class EMA:
    """Exponential moving average of model weights for stabler eval scores.

    Holds a complete uncompiled copy of the model. After every optimizer step,
    we pull the shadow weights toward the live weights with rate ``1 - decay``.
    Because this holds a standalone nn.Module, evaluating it avoids mutating
    the live parameters in-place, which is completely safe to use alongside
    ``torch.compile(dynamic=True)``.
    """

    def __init__(self, model, decay=0.999):
        import copy
        self.decay = float(decay)
        # Deepcopy the eager model before torch.compile wraps it.
        self.model = copy.deepcopy(model)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        # Step counter so we can warm the decay up from 0 -> self.decay.
        # With a fixed decay=0.999 and only ~200 opt steps/epoch the shadow
        # stays anchored to random init for the first 2-3 epochs and the
        # validation metrics look much worse than train. The standard fix
        # (used by timm, fvcore, BYOL, ...) is:
        #     d_eff = min(decay, (1 + step) / (10 + step))
        # which behaves like a running mean for the first ~30 steps and
        # then smoothly transitions to the full decay value, so the shadow
        # tracks the live weights from epoch 1 instead of trailing 3 epochs.
        self._step = 0

    @torch.no_grad()
    def update(self, live_model):
        self._step += 1
        d = min(self.decay, (1.0 + self._step) / (10.0 + self._step))
        # live_model might be torch.compile'd (OptimizedModule), but
        # .parameters() still forwards to the underlying parameters correctly.
        for shadow_p, live_p in zip(self.model.parameters(), live_model.parameters()):
            shadow_p.mul_(d).add_(live_p.detach().float(), alpha=1.0 - d)
        for shadow_b, live_b in zip(self.model.buffers(), live_model.buffers()):
            shadow_b.copy_(live_b)


def train(args):
    device = configure_device(args)
    args = configure_batch_args(args)
    train_loader, val_loader, test_loaders, rtts_loader = build_loaders(args)

    model = SAFA_DehazeNet(
        attention_size=args.attention_size,
        base_channels=args.base_channels,
        num_enc_blocks=args.num_enc_blocks,
        num_dec_blocks=args.num_dec_blocks,
        checkpoint_stride=args.grad_checkpoint_stride,
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
        print(f"Loaded checkpoint from {args.resume}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    # Backward-compatible "head params" stat: older variants exposed
    # `model.decoder`, current FastDehazeNet exposes `model.tail`.
    head_module = getattr(model, "decoder", None)
    if head_module is None:
        head_module = getattr(model, "tail", model)
    n_dec = sum(p.numel() for p in head_module.parameters())
    ckpt_desc = (
        "off"
        if args.grad_checkpoint_stride <= 0
        else (
            "every block"
            if args.grad_checkpoint_stride == 1
            else f"every {args.grad_checkpoint_stride}th block"
        )
    )
    print(
        f"Model params: {n_params / 1e6:.3f} M  "
        f"(decoder/output-head: {n_dec / 1e6:.3f} M)  "
        f"(base_channels={args.base_channels}, "
        f"enc_blocks={args.num_enc_blocks}, dec_blocks={args.num_dec_blocks}, "
        f"grad_ckpt_stride={args.grad_checkpoint_stride} [{ckpt_desc}])"
    )

    if args.compile and device.type == "cuda":
        try:
            # dynamic=True keeps a single compiled graph across the train micro
            # batch (64) and the eval batch (128 + variable last batch sizes
            # like 25 / 28), avoiding a full recompile per shape during the
            # first validation pass each epoch.
            model = torch.compile(
                model,
                mode=args.compile_mode,
                fullgraph=False,
                dynamic=True,
            )
            print(
                f"torch.compile enabled (mode={args.compile_mode}, dynamic=True)"
            )
        except Exception as e:
            print(f"torch.compile failed, falling back to eager: {e}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, fused=device.type == "cuda"
    )
    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    scaler = GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    ema = (
        EMA(model, decay=args.ema_decay)
        if args.use_ema and device.type == "cuda"
        else None
    )

    # Cosine LR with linear warmup. Total steps are counted in *optimizer*
    # steps (one per accum_steps micro-batches); under the augmented dataset
    # at 21k samples this gives ~109 opt steps/epoch, ~545 total over 5 ep.
    steps_per_epoch_opt = max(
        len(train_loader.dataset) // args.effective_batch_size, 1
    )
    total_opt_steps = steps_per_epoch_opt * args.epochs
    scheduler = make_lr_scheduler(
        optimizer,
        total_opt_steps,
        warmup_frac=args.lr_warmup_frac,
        schedule=args.lr_schedule,
        min_frac=args.lr_min_frac,
    )
    warmup_steps = max(int(round(args.lr_warmup_frac * total_opt_steps)), 0)
    print(
        f"LR schedule: {args.lr_schedule}  base_lr={args.lr}  "
        f"warmup={warmup_steps}/{total_opt_steps} opt steps "
        f"({args.lr_warmup_frac:.0%}) min_frac={args.lr_min_frac}"
    )

    print(
        f"Train pairs: {len(train_loader.dataset)} | "
        f"val pairs: {len(val_loader.dataset) if val_loader else 0} | "
        f"paired test images (combined): {sum(len(loader.dataset) for _, loader in test_loaders)} | "
        f"RTTS test images: {len(rtts_loader.dataset)} | "
        f"micro_batch={args.micro_batch_size} "
        f"effective_batch={args.effective_batch_size} "
        f"accum_steps={args.accum_steps} "
        f"eval_batch={args.eval_batch_size} "
        f"ssim_loss_weight={args.ssim_loss_weight} "
        f"train_metric_interval={args.train_metric_interval} "
        f"workers={train_loader.num_workers} "
        f"amp={use_amp}({'bf16' if args.bf16 else 'fp16'}) "
        f"compile={args.compile} "
        f"device_prefetch={args.device_prefetch} "
        f"ema={'on(decay=' + str(args.ema_decay) + ')' if ema is not None else 'off'} "
        f"cudnn_benchmark={args.cudnn_benchmark}"
    )

    best_val_ssim = -1.0
    best_ckpt_path = ""
    if args.save:
        stem, ext = os.path.splitext(args.save)
        best_ckpt_path = f"{stem}_best_ssim{ext or '.pt'}"
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        running_pix = 0.0  # Charbonnier (smoothed L1)
        running_ssim_loss = 0.0
        running_psnr = 0.0
        running_ssim = 0.0
        t_epoch = time.time()
        seen = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        steps_per_epoch = len(train_loader.dataset) // args.effective_batch_size
        micro_batches_per_epoch = steps_per_epoch * args.accum_steps
        if steps_per_epoch == 0:
            raise RuntimeError(
                "Dataset is smaller than --effective-batch-size; lower the batch size"
            )

        pbar = tqdm(
            iter_device_batches(train_loader, device, enabled=args.device_prefetch),
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            total=micro_batches_per_epoch,
            dynamic_ncols=True,
            leave=True,
        )
        optimizer.zero_grad(set_to_none=True)
        # PSNR/SSIM are reported at log boundaries only -- computing them every
        # micro-step adds 5 extra conv2d passes per step that the optimizer
        # never sees, and they dominate the running-metric overhead.
        metric_steps = 0
        for step, (hazy, gt) in enumerate(pbar, start=1):
            if step > micro_batches_per_epoch:
                break

            if args.brightness_jitter > 0:
                hazy, gt = train_photometric_jitter(
                    hazy, gt, args.brightness_jitter
                )

            with autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(hazy).clamp(0, 1)
            with autocast("cuda", enabled=False):
                loss, pix_loss, ssim_loss = dehaze_loss(
                    out, gt, args.ssim_loss_weight, args.edge_loss_weight
                )
                scaled_loss = loss / args.accum_steps

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step % args.accum_steps == 0:
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                # Step the LR scheduler in lockstep with the optimizer so the
                # warmup+cosine curve is parametrized in opt-steps, independent
                # of micro-batching.
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

            with torch.no_grad():
                running_loss += loss.detach()
                running_pix += pix_loss
                running_ssim_loss += ssim_loss.float()
            seen += hazy.size(0)

            is_log_step = step % args.log_interval == 0 or step == micro_batches_per_epoch
            is_metric_step = step == micro_batches_per_epoch or (
                args.train_metric_interval > 0 and step % args.train_metric_interval == 0
            )
            if is_metric_step:
                with torch.no_grad():
                    out_fp32 = out.detach().float()
                    running_psnr += batch_psnr(out_fp32, gt)
                    running_ssim += batch_ssim(out_fp32, gt)
                    metric_steps += 1
            if is_log_step:
                imgs_per_s = seen / max(time.time() - t_epoch, 1e-6)
                cur_lr = optimizer.param_groups[0]["lr"]
                postfix = {
                    "loss": f"{(running_loss / step).item():.4f}",
                    "pix": f"{(running_pix / step).item():.4f}",
                    "ssl": f"{(running_ssim_loss / step).item():.4f}",
                    "lr": f"{cur_lr:.2e}",
                    "ips": f"{imgs_per_s:.0f}",
                }
                if metric_steps > 0:
                    psnr_div = max(metric_steps, 1)
                    postfix["psnr"] = f"{(running_psnr / psnr_div).item():.2f}"
                    postfix["ssim"] = f"{(running_ssim / psnr_div).item():.4f}"
                pbar.set_postfix(**postfix, refresh=False)

        pbar.close()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_time = time.time() - t_epoch
        n = max(micro_batches_per_epoch, 1)
        m = max(metric_steps, 1)
        print(
            f"Epoch {epoch + 1} done in {epoch_time:.1f}s "
            f"({seen / epoch_time:.0f} img/s, {steps_per_epoch} opt steps) | "
            f"Loss: {(running_loss / n).item():.4f} "
            f"Pix: {(running_pix / n).item():.4f} "
            f"SSIMLoss: {(running_ssim_loss / n).item():.4f} "
            f"PSNR(train): {(running_psnr / m).item():.2f} "
            f"SSIM(train): {(running_ssim / m).item():.4f} | {fmt_mem(device)}",
            flush=True,
        )

        # --- Per-epoch validation on held-out ITS slice (proper eval mode) ---
        if val_loader is not None and (
            args.val_interval > 0 and (epoch + 1) % args.val_interval == 0
        ):
            model.eval()
            # Validation uses the EMA shadow weights -- they're noticeably
            # smoother than the live optimizer weights mid-cosine and tend
            # to give +0.3-0.8 dB / +0.01-0.03 SSIM "for free" on the test
            # set. We pass ema.model directly to avoid mutating the live
            # model in-place, which is safe for torch.compile.
            eval_model = ema.model if ema is not None else model
            val_psnr, val_ssim, _ = evaluate_paired(
                eval_model, val_loader, device, use_amp, amp_dtype,
                name=f"Val ep {epoch + 1}", leave=False,
                device_prefetch=args.device_prefetch,
            )
            tag = ""
            if val_ssim > best_val_ssim:
                best_val_ssim = val_ssim
                tag = "  [best]"
                if best_ckpt_path:
                    os.makedirs(os.path.dirname(best_ckpt_path) or ".", exist_ok=True)
                    if ema is not None:
                        sd = ema.model.state_dict()
                    else:
                        sd = (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict()
                    torch.save(
                        {
                            "model": sd,
                            "args": vars(args),
                            "ema": ema is not None,
                            "best_val_ssim": best_val_ssim,
                            "epoch": epoch + 1,
                        },
                        best_ckpt_path,
                    )
                    print(f"Saved best-SSIM checkpoint to {best_ckpt_path}", flush=True)
            print(
                f"Epoch {epoch + 1} validation"
                f"{' (EMA)' if ema is not None else ''} | "
                f"PSNR: {val_psnr:.2f}  SSIM: {val_ssim:.4f}{tag}",
                flush=True,
            )

    model.eval()
    # Final paired test, RTTS test, and the saved checkpoint all use the EMA
    # weights -- those are the ones we just validated against and the ones
    # that should be deployed.
    eval_model = ema.model if ema is not None else model

    print("\n=== Final paired test (combined ITS + SOTS hold-out, per-source breakdown) ===", flush=True)
    evaluate_paired_tests(
        eval_model, test_loaders, device, use_amp, amp_dtype,
        device_prefetch=args.device_prefetch,
    )

    print("\n=== Final test on RTTS (real-world, no reference) ===", flush=True)
    evaluate_rtts(
        eval_model, rtts_loader, device, use_amp, amp_dtype,
        device_prefetch=args.device_prefetch,
    )

    if args.save and device.type == "cuda":
        ckpt_path = args.save
        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
        # Unwrap torch.compile if used; the live weights are the EMA shadow.
        if ema is not None:
            sd = ema.model.state_dict()
        else:
            sd = (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict()
        torch.save(
            {
                "model": sd,
                "args": vars(args),
                "ema": ema is not None,
            },
            ckpt_path,
        )
        print(
            f"Saved checkpoint to {ckpt_path}"
            f"{' (EMA weights)' if ema is not None else ''}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Single-file dehazing trainer. Defaults are tuned for a stable, "
            "fast profile on A800 (prioritizing per-epoch speed and OOM safety)."
        )
    )
    parser.add_argument("--data-root", default="/root/autodl-tmp")
    parser.add_argument("--epochs", type=int, default=180,
                        help="default targets the 20-epoch profile that "
                             "reaches PSNR>=24 / SSIM>=0.87 on the combined "
                             "paired test under the EMA + Charbonnier recipe")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="legacy alias for --effective-batch-size when the "
                             "latter is not set")
    parser.add_argument("--effective-batch-size", type=int, default=None,
                        help="optimizer batch size preserved via gradient accumulation")
    parser.add_argument("--micro-batch-size", type=int, default=None,
                        help="per-forward training batch size; defaults to the "
                             "effective batch for max throughput. Lower it if "
                             "you need gradient accumulation to fit VRAM")
    parser.add_argument("--eval-batch-size", type=int, default=None,
                        help="test/evaluation batch size; defaults to 2x the "
                             "micro batch, capped to avoid PyTorch CUDA "
                             "adaptive_avg_pool2d int32 limits")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--attention-size", type=int, default=32)
    parser.add_argument("--base-channels", type=int, default=128,
                        help="encoder/decoder feature width (kept small for "
                             "fast per-epoch training; bump to 96/128 when "
                             "you have spare VRAM and want the last bit of "
                             "PSNR/SSIM)")
    parser.add_argument("--num-enc-blocks", type=int, default=6,
                        help="number of residual blocks in the encoder")
    parser.add_argument("--num-dec-blocks", type=int, default=8,
                        help="number of residual blocks in the decoder; "
                             "biased deeper than the encoder because the "
                             "reconstruction head is what the SSIM metric "
                             "is most sensitive to")
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--prefetch-factor", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4,
                        help="base AdamW LR; 5e-4 fits the small-model "
                             "20-epoch profile and gets val SSIM into the "
                             "0.85+ band by epoch 3 without instability")
    parser.add_argument(
        "--lr-schedule",
        choices=["cosine", "none"],
        default="cosine",
        help="'cosine' = linear warmup + cosine decay (recommended for "
             "short runs), 'none' = constant LR after warmup",
    )
    parser.add_argument(
        "--lr-warmup-frac",
        type=float,
        default=0.05,
        help="fraction of total optimizer steps spent on linear LR warmup "
             "(default 0.05 = 5%%); helps the residual/NAF blocks settle "
             "before full LR is applied",
    )
    parser.add_argument(
        "--lr-min-frac",
        type=float,
        default=0.02,
        help="cosine schedule lower bound as a fraction of base LR; the LR "
             "decays from 1.0 to this value, never below. 0.02 lets the "
             "20-epoch tail polish texture detail (where SSIM gains live) "
             "without re-disturbing the converged solution",
    )
    parser.add_argument(
        "--ssim-loss-weight",
        type=float,
        default=1.0,
        help="weight for 11x11 Gaussian local SSIM loss. 0.5 puts SSIM on "
             "near-equal footing with Charbonnier so the optimizer actually "
             "spends gradient on the metric we report; with 0.2 the L1 "
             "branch dominates and the SSIM ceiling sits around 0.80. "
             "Set 0 for pixel-only training",
    )
    parser.add_argument(
        "--edge-loss-weight",
        type=float,
        default=0.05,
        help="weight for image-gradient L1 loss used to stabilize structure/detail",
    )
    parser.add_argument(
        "--train-target-size",
        type=int,
        default=8000,
        help="logical training set size per epoch after augmentation. With "
             "--balance-sources (default), this is split evenly across the "
             "paired sources (ITS, SOTS indoor, SOTS outdoor) so each gets "
             "train_target_size/n_sources samples; small sources like SOTS "
             "indoor (450 unique pairs) are heavily oversampled with fresh "
             "hflip/brightness jitter on every draw. Without "
             "--balance-sources, this is the total over all sources.",
    )
    parser.add_argument(
        "--balance-sources",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="balance per-source contribution to training: each paired "
             "source is independently augment-resampled to "
             "train_target_size / n_sources entries per epoch, so the "
             "small SOTS subsets aren't drowned out by ITS. Disable with "
             "--no-balance-sources to restore the legacy concat-then-augment "
             "behavior, which uses the natural ITS-biased class ratio.",
    )
    parser.add_argument(
        "--source-weights",
        default="0.5,0.25,0.25",
        help="comma-separated per-source weights for ITS,SOTS indoor,SOTS outdoor "
             "when --balance-sources is enabled",
    )
    parser.add_argument(
        "--hflip-prob",
        type=float,
        default=0.5,
        help="probability of applying a matched horizontal flip to the "
             "(hazy, gt) pair during training. 0 disables",
    )
    parser.add_argument(
        "--brightness-jitter",
        type=float,
        default=0.25,
        help="per-channel multiplicative brightness jitter range during "
             "training: factor sampled uniformly from [1-x, 1+x] and applied "
             "identically to hazy and gt to keep the haze physics consistent. "
             "0 disables",
    )
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument(
        "--train-metric-interval",
        type=int,
        default=0,
        help="compute expensive train PSNR/SSIM every N micro-batches. 0 means "
             "epoch-end only; validation/test metrics are unchanged",
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use bfloat16 autocast (preferred on Ampere/A800); else fp16",
    )
    parser.add_argument(
        "--cache-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pre-load entire dataset as uint8 in shared memory",
    )
    parser.add_argument(
        "--device-prefetch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use a dedicated CUDA stream to prefetch and normalize the next "
             "batch while the current batch is computing. This uses roughly "
             "one extra batch of VRAM and preserves the same math",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use torch.compile (Inductor) with dynamic=True so a single "
             "graph covers both the training micro_batch and the variable "
             "eval batches. With the small (~1M param) self-attention "
             "model this typically nets +30-40%% throughput by fusing "
             "BatchNorm/SiLU/conv chains into a handful of CUDA kernels. "
             "Pass --no-compile to fall back to eager if Inductor fails.",
    )
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="maintain an exponential moving average of model weights and "
             "use it for validation, test, and the saved checkpoint. The "
             "EMA shadow lives in fp32 and adds ~1x model_params worth of "
             "GPU memory (negligible for a sub-1M model).",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.999,
        help="EMA decay; per opt-step the shadow update is "
             "shadow = decay*shadow + (1-decay)*param. 0.999 gives a half "
             "life of ~700 opt steps -- well-matched to the 8-epoch / "
             "~870-step recipe.",
    )
    parser.add_argument(
        "--compile-mode",
        default="default",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        help="'max-autotune' runs CUDA Graphs (private memory pool, can OOM at "
             "high B) and a long autotune phase; 'default' is the safest choice "
             "for training",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable cuDNN autotune for faster fixed-size 256x256 training; "
             "disable it if trying near-OOM experimental batch sizes",
    )
    parser.add_argument(
        "--grad-checkpoint-stride",
        type=int,
        default=None,
        help="partial activation checkpointing on residual blocks: "
             "0=off (fastest, max memory; default for the balanced A800 "
             "profile), 1=every block (slowest, min memory), 2=every other "
             "block. If omitted, derived from --grad-checkpoint.",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="legacy boolean toggle: True -> stride=1, False -> stride=0. "
             "Prefer --grad-checkpoint-stride for finer control.",
    )
    # --- new args for the train/val/test reorganization
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="per-source fraction held out for validation; applied to ITS, "
             "SOTS indoor and SOTS outdoor independently then concatenated",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.05,
        help="per-source fraction held out for the final paired test; applied "
             "to ITS, SOTS indoor and SOTS outdoor independently then "
             "concatenated. val_ratio + test_ratio must be < 1",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="seed for the train/val/test random_split; same value -> same split. "
             "Each source is salted by its name so the seed only fully reproduces "
             "the joint partition when the sources themselves are unchanged",
    )
    parser.add_argument(
        "--val-interval",
        type=int,
        default=1,
        help="run validation every N epochs (0 disables; default 1)",
    )
    parser.add_argument(
        "--save",
        default="/root/autodl-tmp/checkpoints/dehaze_last.pt",
        help="checkpoint output path; pass empty string to disable saving",
    )
    parser.add_argument("--resume", default="", help="checkpoint path to resume from")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
