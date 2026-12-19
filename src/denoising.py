"""End-to-end inference, denoising pipeline, and visual comparison generation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dncnn import DnCNN, load_checkpoint
from src.gamma_correction import gamma_correction, validate_gamma
from src.preprocessing import (
    denormalize_image,
    normalize_image,
    numpy_to_tensor,
    tensor_to_numpy,
)


PipelineMode = Literal["enhancement_only", "denoising_only", "enhancement_and_denoising"]
VALID_MODES = ("enhancement_only", "denoising_only", "enhancement_and_denoising")


@dataclass
class EnhancementResult:
    """Container for outputs and telemetry of a single enhancement/denoising pass."""

    original: np.ndarray            # uint8 RGB (H, W, 3)
    gamma_corrected: Optional[np.ndarray]  # uint8 RGB or None
    dncnn_output: Optional[np.ndarray]     # uint8 RGB or None
    final_image: np.ndarray         # uint8 RGB (H, W, 3)
    mode: PipelineMode
    gamma: float
    inference_time_ms: float
    device: str
    image_size: Tuple[int, int]     # (width, height)


class LowLightEnhancerDenoiser:
    """Integrated Gamma Correction + 17-layer DnCNN inference pipeline."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
        require_model: bool = False,
    ) -> None:
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.model: Optional[DnCNN] = None
        self.checkpoint_meta: Dict[str, object] = {}

        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            self.load_model(self.checkpoint_path)
        elif require_model:
            raise FileNotFoundError(
                f"Trained DnCNN checkpoint not found at '{self.checkpoint_path}'. "
                "Please train the model first so checkpoints/dncnn_best.pth is available."
            )

    @property
    def model_loaded(self) -> bool:
        """Return True if a trained DnCNN model is loaded and ready."""
        return self.model is not None

    def load_model(self, checkpoint_path: Union[str, Path]) -> None:
        """Load trained DnCNN weights from checkpoint."""
        path = Path(checkpoint_path)
        model, ckpt = load_checkpoint(path, device=self.device)
        model.eval()
        self.model = model
        self.checkpoint_path = path
        self.checkpoint_meta = {
            "epoch": ckpt.get("epoch"),
            "best_val_loss": ckpt.get("best_val_loss"),
            "model_hparams": ckpt.get("model_hparams", {}),
        }

    def _run_dncnn(self, image_float: np.ndarray) -> np.ndarray:
        """Run DnCNN inference on a [0, 1] float32 RGB image and return [0, 1] float32 output."""
        if self.model is None:
            raise RuntimeError(
                "DnCNN model checkpoint is not loaded. "
                "Ensure checkpoints/dncnn_best.pth exists before running denoising."
            )

        tensor = numpy_to_tensor(image_float).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred_tensor = self.model.infer(tensor, clamp=True)

        if pred_tensor.shape != tensor.shape:
            raise RuntimeError(
                f"DnCNN output shape {tuple(pred_tensor.shape)} does not match input {tuple(tensor.shape)}."
            )
        if not torch.all(torch.isfinite(pred_tensor)):
            raise FloatingPointError("DnCNN produced NaN or Inf values during inference.")

        return tensor_to_numpy(pred_tensor)

    def process(
        self,
        image: np.ndarray,
        gamma: float = 0.5,
        mode: PipelineMode = "enhancement_and_denoising",
    ) -> EnhancementResult:
        """Execute selected enhancement/denoising pipeline on a single RGB image."""
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        gamma_val = validate_gamma(gamma)

        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {arr.shape}")

        orig_uint8 = denormalize_image(arr)
        norm_float = normalize_image(orig_uint8)
        height, width = orig_uint8.shape[:2]

        start_time = time.perf_counter()

        gamma_uint8: Optional[np.ndarray] = None
        dncnn_uint8: Optional[np.ndarray] = None

        if mode == "enhancement_only":
            gamma_float = gamma_correction(norm_float, gamma=gamma_val, input_range="0-1")
            gamma_uint8 = denormalize_image(gamma_float)
            final_uint8 = gamma_uint8

        elif mode == "denoising_only":
            denoised_float = self._run_dncnn(norm_float)
            dncnn_uint8 = denormalize_image(denoised_float)
            final_uint8 = dncnn_uint8

        else:  # "enhancement_and_denoising": Gamma Correction -> DnCNN
            gamma_float = gamma_correction(norm_float, gamma=gamma_val, input_range="0-1")
            gamma_uint8 = denormalize_image(gamma_float)
            denoised_float = self._run_dncnn(gamma_float)
            dncnn_uint8 = denormalize_image(denoised_float)
            final_uint8 = dncnn_uint8

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return EnhancementResult(
            original=orig_uint8,
            gamma_corrected=gamma_uint8,
            dncnn_output=dncnn_uint8,
            final_image=final_uint8,
            mode=mode,
            gamma=gamma_val,
            inference_time_ms=elapsed_ms,
            device=str(self.device),
            image_size=(width, height),
        )


def _compute_crop_coords(
    height: int,
    width: int,
    zoom_box: Tuple[float, float, float, float] = (0.35, 0.35, 0.25, 0.25),
) -> Tuple[int, int, int, int]:
    """Convert normalized (x_frac, y_frac, w_frac, h_frac) box to integer pixel coordinates."""
    xf, yf, wf, hf = zoom_box
    x0 = max(0, min(width - 1, int(round(xf * width))))
    y0 = max(0, min(height - 1, int(round(yf * height))))
    cw = max(16, int(round(wf * width)))
    ch = max(16, int(round(hf * height)))
    x1 = min(width, x0 + cw)
    y1 = min(height, y0 + ch)
    return x0, y0, x1, y1


def save_side_by_side_comparison(
    panels: Dict[str, np.ndarray],
    save_path: Union[str, Path],
    zoom_box: Tuple[float, float, float, float] = (0.35, 0.35, 0.25, 0.25),
    title: Optional[str] = None,
) -> Path:
    """Save side-by-side image comparison with a zoomed crop row below for noise/sharpness inspection.

    Args:
        panels: Ordered dictionary mapping label -> image (e.g., Original, Gamma Corrected,
                DnCNN Output, Gamma + DnCNN, Ground Truth).
        save_path: Destination file path under outputs/comparisons/.
        zoom_box: Normalized (x, y, w, h) region for zoomed detail view.
        title: Optional figure title.
    """
    if not panels:
        raise ValueError("panels dictionary cannot be empty.")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = list(panels.keys())
    images = [denormalize_image(panels[k]) for k in labels]
    h, w = images[0].shape[:2]
    x0, y0, x1, y1 = _compute_crop_coords(h, w, zoom_box)

    n_cols = len(images)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.6 * n_cols, 6.8))
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for idx, (label, img) in enumerate(zip(labels, images)):
        ax_top = axes[0, idx]
        ax_top.imshow(img)
        rect = patches.Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            linewidth=1.5,
            edgecolor="#f59e0b",
            facecolor="none",
        )
        ax_top.add_patch(rect)
        ax_top.set_title(label, fontsize=10, fontweight="bold")
        ax_top.axis("off")

        ax_bot = axes[1, idx]
        crop = img[y0:y1, x0:x1]
        ax_bot.imshow(crop)
        ax_bot.set_title("Zoomed Detail", fontsize=9, color="#475569")
        ax_bot.axis("off")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path
