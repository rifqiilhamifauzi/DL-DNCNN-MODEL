"""17-layer DnCNN architecture with residual learning for RGB image denoising.

Reference:
    Zhang et al., "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising",
    IEEE TIP 2017.

Formulation:
    x_hat = y - R(y)
    where y is the noisy (gamma-corrected) input image, R(y) is the predicted noise residual,
    and x_hat is the denoised clean reconstruction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """17-layer Deep Convolutional Neural Network for RGB residual denoising."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_filters: int = 64,
        depth: int = 17,
        kernel_size: int = 3,
        padding: int = 1,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if depth < 3:
            raise ValueError(f"DnCNN depth must be >= 3, got {depth}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_filters = num_filters
        self.depth = depth
        self.kernel_size = kernel_size
        self.padding = padding
        self.use_batchnorm = use_batchnorm

        layers: list[nn.Module] = []

        # Layer 1: Conv2D(3 -> 64, 3x3) + ReLU
        layers.append(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=num_filters,
                kernel_size=kernel_size,
                padding=padding,
                bias=True,
            )
        )
        layers.append(nn.ReLU(inplace=True))

        # Layers 2 to (depth - 1) [Layers 2-16 for depth=17]: Conv2D(64 -> 64) + BatchNorm + ReLU
        for _ in range(depth - 2):
            layers.append(
                nn.Conv2d(
                    in_channels=num_filters,
                    out_channels=num_filters,
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=not use_batchnorm,
                )
            )
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(num_filters, eps=1e-4, momentum=0.1))
            layers.append(nn.ReLU(inplace=True))

        # Layer 17: Conv2D(64 -> 3, 3x3) predicting the noise residual
        layers.append(
            nn.Conv2d(
                in_channels=num_filters,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            )
        )

        self.dncnn = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize convolutional and batch-normalization weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def predict_residual(self, y: torch.Tensor) -> torch.Tensor:
        """Predict the noise residual R(y) with identical spatial and channel dimensions."""
        return self.dncnn(y)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Return denoised image x_hat = y - R(y)."""
        if y.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(y.shape)}")
        if y.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {y.shape[1]}")
        residual = self.predict_residual(y)
        return y - residual

    def count_conv_layers(self) -> int:
        """Return the number of Conv2d layers in the network (should be 17)."""
        return sum(1 for m in self.dncnn.modules() if isinstance(m, nn.Conv2d))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def infer(self, y: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        """Run evaluation-mode inference on a tensor (B, C, H, W) or (C, H, W)."""
        was_training = self.training
        self.eval()
        try:
            single_input = y.ndim == 3
            batch = y.unsqueeze(0) if single_input else y
            out = self.forward(batch)
            if clamp:
                out = torch.clamp(out, 0.0, 1.0)
            return out.squeeze(0) if single_input else out
        finally:
            if was_training:
                self.train()


def build_dncnn_from_config(config: Optional[Dict[str, Any]] = None) -> DnCNN:
    """Construct a DnCNN model from a configuration dictionary."""
    model_cfg = (config or {}).get("model", {})
    return DnCNN(
        in_channels=int(model_cfg.get("in_channels", 3)),
        out_channels=int(model_cfg.get("out_channels", 3)),
        num_filters=int(model_cfg.get("num_filters", 64)),
        depth=int(model_cfg.get("depth", 17)),
        kernel_size=int(model_cfg.get("kernel_size", 3)),
        padding=int(model_cfg.get("padding", 1)),
        use_batchnorm=bool(model_cfg.get("use_batchnorm", True)),
    )


def save_checkpoint(
    model: DnCNN,
    checkpoint_path: Union[str, Path],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    best_val_loss: float = float("inf"),
    history: Optional[Dict[str, list[float]]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save model weights, optimizer/scheduler state, training history, and config."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_hparams": {
            "in_channels": model.in_channels,
            "out_channels": model.out_channels,
            "num_filters": model.num_filters,
            "depth": model.depth,
            "kernel_size": model.kernel_size,
            "padding": model.padding,
            "use_batchnorm": model.use_batchnorm,
        },
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "history": history or {"train_loss": [], "val_loss": [], "lr": []},
        "config": config or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(payload, path)
    return path


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[torch.device] = None,
    model: Optional[DnCNN] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
) -> Tuple[DnCNN, Dict[str, Any]]:
    """Load a DnCNN checkpoint safely onto CPU or CUDA device."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{path}'. Please train the model first or verify the checkpoint path."
        )

    target_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=target_device, weights_only=False)

    if model is None:
        hparams = checkpoint.get("model_hparams", {})
        model = DnCNN(
            in_channels=int(hparams.get("in_channels", 3)),
            out_channels=int(hparams.get("out_channels", 3)),
            num_filters=int(hparams.get("num_filters", 64)),
            depth=int(hparams.get("depth", 17)),
            kernel_size=int(hparams.get("kernel_size", 3)),
            padding=int(hparams.get("padding", 1)),
            use_batchnorm=bool(hparams.get("use_batchnorm", True)),
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return model, checkpoint
