"""Train and export the tiny CUDA CNN denoiser.

Matches worker-kernels/denoiser.cu exactly:
Conv2d(9,16,3,pad=1)->ReLU->Conv2d(16,3,3,pad=1)->Sigmoid, then
out = clamp(0.72 * cnn + 0.28 * noisy_rgb, 0, 1).

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to train a convolutional neural network.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/frameworks/Convolutional neural networks.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to chain GPU image-processing passes with ping-pong textures.md

Raw binary export is little-endian fp32 concatenated as:
l1.weight OIHW, l1.bias, l2.weight OIHW, l2.bias. CUDA frame buffers are
pixel-major NHWC, but convolution weights stay PyTorch/CUDA-kernel OIHW.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset


IN_CHANNELS = 9
HIDDEN_CHANNELS = 16
OUT_CHANNELS = 3
SKIP_CNN_WEIGHT = 0.72
SKIP_RAW_WEIGHT = 0.28


@dataclass(frozen=True)
class FramePair:
    noisy: Path
    clean: Path


@dataclass(frozen=True)
class ExportManifest:
    format: str
    dtype: str
    tensor_order: list[str]
    architecture: dict[str, Any]
    element_counts: dict[str, int]
    total_elements: int
    total_bytes: int


class DenoiserCNN(nn.Module):
    """Two-layer denoiser with the same activations and skip blend as CUDA."""

    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Conv2d(IN_CHANNELS, HIDDEN_CHANNELS, 3, padding=1)
        self.l2 = nn.Conv2d(HIDDEN_CHANNELS, OUT_CHANNELS, 3, padding=1)
        nn.init.kaiming_normal_(self.l1.weight, nonlinearity="relu")
        nn.init.zeros_(self.l1.bias)
        nn.init.xavier_uniform_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 4 or features.shape[1] != IN_CHANNELS:
            raise ValueError(f"Expected NCHW with {IN_CHANNELS} channels, got {features.shape}")
        cnn = torch.sigmoid(self.l2(F.relu(self.l1(features))))
        return torch.clamp(SKIP_CNN_WEIGHT * cnn + SKIP_RAW_WEIGHT * features[:, :3], 0.0, 1.0)


class VGGPerceptualLoss(nn.Module):
    """Optional VGG feature loss; torchvision is imported only when requested."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        try:
            from torchvision.models import VGG16_Weights, vgg16
        except ImportError as exc:
            raise RuntimeError("Install torchvision or omit --perceptual-weight") from exc
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_FEATURES).features[:16].eval()
        for param in vgg.parameters():
            param.requires_grad_(False)
        self.features = vgg.to(device)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        return F.l1_loss(self.features((pred - self.mean) / self.std), self.features((target - self.mean) / self.std))


class FramePairDataset(Dataset[tuple[Tensor, Tensor]]):
    """Captured noisy_*.npy and clean_*.npy frame-pair loader."""

    def __init__(self, data_dir: Path, crop_size: int | None, augment: bool, normalize_normals: bool) -> None:
        self.pairs = discover_pairs(data_dir)
        self.crop_size = crop_size
        self.augment = augment
        self.normalize_normals = normalize_normals

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        pair = self.pairs[index]
        noisy = load_npy_frame(pair.noisy, IN_CHANNELS)
        clean = load_npy_frame(pair.clean, OUT_CHANNELS)
        if noisy.shape[1:] != clean.shape[1:]:
            raise ValueError(f"Frame size mismatch: {pair.noisy} {noisy.shape} vs {pair.clean} {clean.shape}")
        if self.normalize_normals and noisy[3:6].min() < -0.01:
            noisy = noisy.copy()
            noisy[3:6] = noisy[3:6] * 0.5 + 0.5
        noisy = np.clip(noisy, 0.0, 1.0).astype(np.float32, copy=False)
        clean = np.clip(clean, 0.0, 1.0).astype(np.float32, copy=False)
        if self.crop_size is not None:
            noisy, clean = random_crop(noisy, clean, self.crop_size)
        if self.augment:
            noisy, clean = random_flip(noisy, clean)
        return torch.from_numpy(noisy.copy()), torch.from_numpy(clean.copy())


def discover_pairs(data_dir: Path) -> list[FramePair]:
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Missing dataset directory: {data_dir}")
    pairs: list[FramePair] = []
    missing: list[str] = []
    for noisy in sorted(data_dir.glob("noisy_*.npy")):
        clean = noisy.with_name("clean_" + noisy.name.removeprefix("noisy_"))
        if clean.exists():
            pairs.append(FramePair(noisy, clean))
        else:
            missing.append(clean.name)
    if missing:
        raise FileNotFoundError(f"Missing clean files: {', '.join(missing[:5])}")
    if not pairs:
        raise FileNotFoundError(f"No noisy_*.npy / clean_*.npy pairs in {data_dir}")
    return pairs


def load_npy_frame(path: Path, channels: int) -> np.ndarray:
    array = np.asarray(np.load(path), dtype=np.float32)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"{path} must be CHW/HWC, got {array.shape}")
    if array.shape[0] == channels:
        chw = array
    elif array.shape[-1] == channels:
        chw = np.transpose(array, (2, 0, 1))
    else:
        raise ValueError(f"{path} must contain {channels} channels, got {array.shape}")
    if not np.isfinite(chw).all():
        raise ValueError(f"{path} contains NaN or Inf")
    return np.ascontiguousarray(chw, dtype=np.float32)


def random_crop(noisy: np.ndarray, clean: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    _, height, width = noisy.shape
    if size <= 0 or size > min(height, width):
        raise ValueError(f"Invalid crop size {size} for frame {width}x{height}")
    y = random.randint(0, height - size)
    x = random.randint(0, width - size)
    return noisy[:, y : y + size, x : x + size], clean[:, y : y + size, x : x + size]


def random_flip(noisy: np.ndarray, clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        noisy, clean = noisy[:, :, ::-1], clean[:, :, ::-1]
    if random.random() < 0.5:
        noisy, clean = noisy[:, ::-1, :], clean[:, ::-1, :]
    return noisy, clean


def split_dataset(dataset: FramePairDataset, fraction: float, seed: int) -> tuple[Subset[tuple[Tensor, Tensor]], Subset[tuple[Tensor, Tensor]]]:
    if len(dataset) < 2:
        raise ValueError("Need at least two frame pairs for validation split")
    if not 0.0 < fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1")
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    val_count = min(len(indices) - 1, max(1, round(len(indices) * fraction)))
    return Subset(dataset, indices[val_count:]), Subset(dataset, indices[:val_count])


def psnr(pred: Tensor, target: Tensor) -> float:
    mse = F.mse_loss(pred, target).item()
    return float("inf") if mse <= 0.0 else 10.0 * math.log10(1.0 / mse)


def make_loader(dataset: Dataset[tuple[Tensor, Tensor]], batch_size: int, shuffle: bool, workers: int) -> DataLoader[tuple[Tensor, Tensor]]:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available())


def run_epoch(
    model: DenoiserCNN,
    loader: DataLoader[tuple[Tensor, Tensor]],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    perceptual: VGGPerceptualLoss | None,
    perceptual_weight: float,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_psnr = 0.0
    batches = 0
    grad_context = torch.enable_grad() if training else torch.no_grad()
    with grad_context:
        for features, clean in loader:
            features = features.to(device, dtype=torch.float32, non_blocking=True)
            clean = clean.to(device, dtype=torch.float32, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            pred = model(features)
            loss = F.mse_loss(pred, clean)
            if perceptual is not None and perceptual_weight > 0.0:
                loss = loss + perceptual_weight * perceptual(pred, clean)
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item()
            total_psnr += psnr(pred.detach(), clean)
            batches += 1
    return total_loss / max(1, batches), total_psnr / max(1, batches)


def export_tensors(model: DenoiserCNN) -> list[np.ndarray]:
    model = model.cpu().eval()
    tensors = [
        model.l1.weight.detach().contiguous().numpy().astype(np.float32, copy=False),
        model.l1.bias.detach().contiguous().numpy().astype(np.float32, copy=False),
        model.l2.weight.detach().contiguous().numpy().astype(np.float32, copy=False),
        model.l2.bias.detach().contiguous().numpy().astype(np.float32, copy=False),
    ]
    for actual, expected in zip([t.shape for t in tensors], [(16, 9, 3, 3), (16,), (3, 16, 3, 3), (3,)], strict=True):
        if actual != expected:
            raise ValueError(f"Bad export tensor shape {actual}; expected {expected}")
    return tensors


def export_binary(model: DenoiserCNN, path: Path) -> ExportManifest:
    tensors = export_tensors(model)
    names = ["l1.weight", "l1.bias", "l2.weight", "l2.bias"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        for tensor in tensors:
            np.ascontiguousarray(tensor, dtype=np.float32).tofile(handle)
    counts = {name: int(tensor.size) for name, tensor in zip(names, tensors, strict=True)}
    total = sum(counts.values())
    manifest = ExportManifest(
        format="raw-concat-little-endian",
        dtype="float32",
        tensor_order=names,
        architecture={
            "input_channels": 9,
            "hidden_channels": 16,
            "output_channels": 3,
            "kernel": "3x3",
            "padding": 1,
            "weight_layout": "OIHW",
            "cuda_feature_layout": "NHWC",
            "skip_blend": {"cnn": SKIP_CNN_WEIGHT, "raw_rgb": SKIP_RAW_WEIGHT},
        },
        element_counts=counts,
        total_elements=total,
        total_bytes=total * np.dtype(np.float32).itemsize,
    )
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(asdict(manifest), indent=2) + "\n", encoding="utf-8")
    return manifest


def save_checkpoint(
    model: DenoiserCNN,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    path: Path,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "metrics": metrics,
            "architecture": "Conv2d(9,16,3,pad=1)->ReLU->Conv2d(16,3,3,pad=1)->Sigmoid+skip",
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/export the CUDA 9->16->3 denoiser")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--export-binary", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--perceptual-weight", type=float, default=0.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-normalize-normals", action="store_true")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return torch.device("cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu")


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0 or args.batch_size <= 0 or args.lr <= 0.0:
        raise ValueError("--epochs, --batch-size, and --lr must be positive")
    if args.workers < 0 or args.perceptual_weight < 0.0:
        raise ValueError("--workers and --perceptual-weight cannot be negative")


def main() -> None:
    args = parse_args()
    validate_args(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = choose_device(args.device)
    dataset = FramePairDataset(args.data_dir, args.crop_size, not args.no_augment, not args.no_normalize_normals)
    train_set, val_set = split_dataset(dataset, args.validation_fraction, args.seed)
    train_loader = make_loader(train_set, args.batch_size, True, args.workers)
    val_loader = make_loader(val_set, args.batch_size, False, args.workers)
    print(f"dataset pairs={len(dataset)} train={len(train_set)} val={len(val_set)} device={device}")

    model = DenoiserCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    perceptual = VGGPerceptualLoss(device) if args.perceptual_weight > 0.0 else None
    best_psnr = -float("inf")
    best_path = args.checkpoint_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_psnr = run_epoch(model, train_loader, device, optimizer, perceptual, args.perceptual_weight)
        val_loss, val_psnr = run_epoch(model, val_loader, device, None, perceptual, args.perceptual_weight)
        scheduler.step()
        metrics = {"train_loss": train_loss, "train_psnr": train_psnr, "val_loss": val_loss, "val_psnr": val_psnr}
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(model, optimizer, scheduler, best_path, epoch, metrics)
        if epoch == args.epochs or epoch % 5 == 0:
            save_checkpoint(model, optimizer, scheduler, args.checkpoint_dir / f"epoch_{epoch:04d}.pt", epoch, metrics)
        print(
            f"epoch={epoch:04d} lr={optimizer.param_groups[0]['lr']:.6g} "
            f"train_loss={train_loss:.6f} train_psnr={train_psnr:.2f} "
            f"val_loss={val_loss:.6f} val_psnr={val_psnr:.2f}"
        )

    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
    if args.export_binary is not None:
        manifest = export_binary(model, args.export_binary)
        print(f"exported={args.export_binary} dtype={manifest.dtype} bytes={manifest.total_bytes}")


if __name__ == "__main__":
    main()
