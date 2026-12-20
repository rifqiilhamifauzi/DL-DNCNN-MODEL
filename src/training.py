"""Training and validation pipeline for 17-layer DnCNN on Gamma-Corrected noisy images."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    create_dataloaders,
    discover_lol_pairs,
    download_lol_dataset,
    split_paired_dataset,
)
from src.dncnn import DnCNN, build_dncnn_from_config, load_checkpoint, save_checkpoint
from src.preprocessing import load_config, resolve_path


class CombinedDenoisingLoss(nn.Module):
    """Combined MSE + L1 loss to balance PSNR fidelity and sharp, artifact-free edges."""

    def __init__(self, l1_weight: float = 0.05) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.mse(pred, target) + self.l1_weight * self.l1(pred, target)


def build_loss_from_config(train_cfg: Dict[str, Any]) -> nn.Module:
    """Build training/validation loss module from training configuration."""
    loss_type = str(train_cfg.get("loss_type", "mse")).lower()
    if loss_type == "mse":
        return nn.MSELoss()
    if loss_type == "mse_l1":
        return CombinedDenoisingLoss(l1_weight=float(train_cfg.get("l1_weight", 0.05)))
    raise ValueError(f"Unsupported loss_type: {loss_type!r}")


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device if available and preferred, otherwise CPU fallback."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: DnCNN,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: Optional[float] = 1.0,
    show_progress: bool = True,
) -> float:
    """Run one training epoch and return mean MSE loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    iterator = tqdm(loader, desc="Train", leave=False) if show_progress else loader
    for batch in iterator:
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss encountered: {loss.item()}")

        loss.backward()
        if grad_clip_norm is not None and grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
        optimizer.step()

        batch_n = inputs.size(0)
        running_loss += float(loss.item()) * batch_n
        total_samples += batch_n

        if show_progress and isinstance(iterator, tqdm):
            iterator.set_postfix(loss=f"{loss.item():.6f}")

    if total_samples == 0:
        raise RuntimeError("Training DataLoader produced 0 samples.")
    return running_loss / total_samples


@torch.no_grad()
def validate_one_epoch(
    model: DnCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    show_progress: bool = True,
) -> float:
    """Run validation loop and return mean MSE loss."""
    model.eval()
    running_loss = 0.0
    total_samples = 0

    iterator = tqdm(loader, desc="Val", leave=False) if show_progress else loader
    for batch in iterator:
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite validation loss encountered: {loss.item()}")

        batch_n = inputs.size(0)
        running_loss += float(loss.item()) * batch_n
        total_samples += batch_n

        if show_progress and isinstance(iterator, tqdm):
            iterator.set_postfix(loss=f"{loss.item():.6f}")

    if total_samples == 0:
        raise RuntimeError("Validation DataLoader produced 0 samples.")
    return running_loss / total_samples


def plot_training_curves(
    history: Dict[str, List[float]],
    graphs_dir: Union[str, Path],
) -> Dict[str, Path]:
    """Generate and save Training Loss, Validation Loss, and Combined Loss Comparison plots."""
    out_dir = Path(graphs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_losses = history.get("train_loss", [])
    val_losses = history.get("val_loss", [])
    epochs = list(range(1, len(train_losses) + 1))

    saved: Dict[str, Path] = {}

    if train_losses:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(epochs, train_losses, marker="o", markersize=3, linewidth=2, color="#1f77b4")
        ax.set_title("DnCNN Training Loss (MSE)", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        p = out_dir / "training_loss.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        saved["training_loss"] = p

    if val_losses:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(epochs, val_losses, marker="s", markersize=3, linewidth=2, color="#d97706")
        ax.set_title("DnCNN Validation Loss (MSE)", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        p = out_dir / "validation_loss.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        saved["validation_loss"] = p

    if train_losses and val_losses:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(epochs, train_losses, marker="o", markersize=3, linewidth=2, label="Training Loss", color="#1f77b4")
        ax.plot(epochs, val_losses, marker="s", markersize=3, linewidth=2, label="Validation Loss", color="#d97706")
        ax.set_title("Training vs Validation Loss Comparison", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        p = out_dir / "loss_comparison.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        saved["loss_comparison"] = p

    return saved


def save_training_history(
    history: Dict[str, List[float]],
    evaluation_dir: Union[str, Path],
) -> Tuple[Path, Path]:
    """Persist training metrics history as CSV and JSON."""
    out_dir = Path(evaluation_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    df = pd.DataFrame(
        {
            "epoch": epochs,
            "train_loss": history.get("train_loss", []),
            "val_loss": history.get("val_loss", []),
            "lr": history.get("lr", []),
        }
    )
    csv_path = out_dir / "training_history.csv"
    json_path = out_dir / "training_history.json"
    df.to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return csv_path, json_path


def train_dncnn(
    config: Dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    base_dir: Optional[Union[str, Path]] = None,
    resume: bool = False,
    epochs_override: Optional[int] = None,
    show_progress: bool = True,
) -> Tuple[DnCNN, Dict[str, List[float]], Path]:
    """Train 17-layer DnCNN with validation tracking, LR scheduling, early stopping, and checkpoints."""
    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)

    device = get_device(prefer_cuda=True)
    paths_cfg = config.get("paths", {})
    train_cfg = config.get("training", {})

    best_ckpt_path = resolve_path(paths_cfg.get("best_model_path", "checkpoints/dncnn_best.pth"), base_dir)
    last_ckpt_path = resolve_path(paths_cfg.get("last_model_path", "checkpoints/dncnn_last.pth"), base_dir)
    graphs_dir = resolve_path(paths_cfg.get("graphs_dir", "outputs/graphs"), base_dir)
    eval_dir = resolve_path(paths_cfg.get("evaluation_dir", "outputs/evaluation"), base_dir)

    model = build_dncnn_from_config(config).to(device)
    criterion = build_loss_from_config(train_cfg)

    lr = float(train_cfg.get("learning_rate", 0.001))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    sched_cfg = train_cfg.get("scheduler", {})
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(sched_cfg.get("factor", 0.5)),
        patience=int(sched_cfg.get("patience", 5)),
        min_lr=float(sched_cfg.get("min_lr", 1e-6)),
    )

    es_cfg = train_cfg.get("early_stopping", {})
    es_enabled = bool(es_cfg.get("enabled", True))
    es_patience = int(es_cfg.get("patience", 12))
    es_min_delta = float(es_cfg.get("min_delta", 1e-6))

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 50))
    grad_clip_norm = train_cfg.get("grad_clip_norm", 1.0)

    start_epoch = 1
    best_val_loss = float("inf")
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "lr": []}

    if resume and last_ckpt_path.exists():
        model, ckpt = load_checkpoint(
            last_ckpt_path,
            device=device,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = ckpt.get("history", history)
        print(f"Resuming training from epoch {start_epoch} (best_val_loss={best_val_loss:.6f})")

    epochs_without_improvement = 0

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip_norm=grad_clip_norm,
            show_progress=show_progress,
        )
        val_loss = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            show_progress=show_progress,
        )

        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        improved = val_loss < (best_val_loss - es_min_delta)
        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            save_checkpoint(
                model=model,
                checkpoint_path=best_ckpt_path,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                history=history,
                config=config,
            )
        else:
            epochs_without_improvement += 1

        save_checkpoint(
            model=model,
            checkpoint_path=last_ckpt_path,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            history=history,
            config=config,
        )

        marker = " *BEST*" if improved else ""
        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] "
            f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | lr={current_lr:.2e}{marker}"
        )

        if es_enabled and epochs_without_improvement >= es_patience:
            print(f"Early stopping triggered at epoch {epoch} (no improvement for {es_patience} epochs).")
            break

    save_training_history(history, eval_dir)
    plot_training_curves(history, graphs_dir)

    if best_ckpt_path.exists():
        model, _ = load_checkpoint(best_ckpt_path, device=device, model=model)

    return model, history, best_ckpt_path


def main() -> None:
    """CLI entry point for end-to-end LOL dataset setup and DnCNN training."""
    parser = argparse.ArgumentParser(description="Train 17-layer DnCNN for Low-Light Denoising.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/dncnn_last.pth.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths_cfg = cfg["paths"]
    ds_cfg = cfg["dataset"]

    data_dir = resolve_path(paths_cfg["data_dir"])
    download_lol_dataset(
        target_dir=data_dir,
        gdrive_id=ds_cfg.get("gdrive_id", ""),
        mirror_urls=ds_cfg.get("mirror_urls", []),
    )

    pairs = discover_lol_pairs(data_dir, verify_images=True)
    split_ratios = ds_cfg["split_ratios"]
    splits = split_paired_dataset(
        pairs=pairs,
        train_ratio=float(split_ratios["train"]),
        val_ratio=float(split_ratios["val"]),
        test_ratio=float(split_ratios["test"]),
        seed=int(cfg["project"]["seed"]),
        splits_file=resolve_path(paths_cfg["splits_file"]),
    )

    train_loader, val_loader, _ = create_dataloaders(cfg, splits)
    train_dncnn(cfg, train_loader, val_loader, resume=args.resume, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
