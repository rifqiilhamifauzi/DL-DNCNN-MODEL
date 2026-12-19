"""Gamma Correction module for low-light image brightness enhancement.

Implements the pixel intensity transformation:
    I_out = 255 * (I_in / 255) ** gamma
and its normalized [0, 1] equivalent:
    I_out = (I_in) ** gamma
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Literal, Optional, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ImageLike = Union[np.ndarray, Image.Image]
InputRange = Optional[Literal["0-1", "0-255"]]


def validate_gamma(gamma: float) -> float:
    """Validate that gamma is a finite, strictly positive real number."""
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float, np.floating, np.integer)):
        raise TypeError(f"gamma must be a numeric value, got {type(gamma).__name__}.")
    gamma_val = float(gamma)
    if not math.isfinite(gamma_val) or gamma_val <= 0.0:
        raise ValueError(f"gamma must be a finite number strictly greater than 0, got {gamma}.")
    return gamma_val


def gamma_correction(
    image: ImageLike,
    gamma: float,
    input_range: InputRange = None,
) -> np.ndarray:
    """Apply Gamma Correction to an RGB or grayscale image.

    Supports uint8 images in [0, 255], float images in [0, 1], float images in [0, 255],
    and PIL Images. Preserves spatial shape and channel count, guards against invalid
    pixel values, and guarantees finite output in a valid pixel range.

    Args:
        image: Input image as NumPy array (H, W) or (H, W, C) or PIL Image.
        gamma: Positive gamma exponent (< 1.0 brightens dark regions; 1.0 is identity).
        input_range: Optional explicit range ("0-1" or "0-255"). Auto-detected when None.

    Returns:
        Gamma-corrected NumPy array with the same range convention as input
        (uint8 [0, 255] for integer inputs; float32 [0, 1] or [0, 255] for float inputs).
    """
    gamma_val = validate_gamma(gamma)

    if isinstance(image, Image.Image):
        arr = np.asarray(image)
        was_pil = True
    elif isinstance(image, np.ndarray):
        arr = image
        was_pil = False
    else:
        raise TypeError(f"Unsupported image type: {type(image).__name__}.")

    if arr.size == 0:
        raise ValueError("Input image is empty.")
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")

    is_integer = np.issubdtype(arr.dtype, np.integer)

    if input_range not in (None, "0-1", "0-255"):
        raise ValueError(f"input_range must be None, '0-1', or '0-255', got {input_range!r}.")

    arr_float = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr_float)):
        raise ValueError("Input image contains NaN or Inf values.")

    if input_range == "0-255" or (input_range is None and is_integer):
        scale = 255.0
        normalized = np.clip(arr_float, 0.0, 255.0) / 255.0
        corrected = 255.0 * np.power(normalized, gamma_val)
        corrected = np.clip(corrected, 0.0, 255.0)
        if is_integer or was_pil:
            return np.rint(corrected).astype(np.uint8)
        return corrected.astype(np.float32)

    # Floating-point path: auto-detect [0, 255] float vs [0, 1] float
    if input_range is None and float(np.max(arr_float)) > 1.0 + 1e-5:
        normalized = np.clip(arr_float, 0.0, 255.0) / 255.0
        corrected = 255.0 * np.power(normalized, gamma_val)
        return np.clip(corrected, 0.0, 255.0).astype(np.float32)

    normalized = np.clip(arr_float, 0.0, 1.0)
    corrected = np.power(normalized, gamma_val)
    return np.clip(corrected, 0.0, 1.0).astype(np.float32)


def run_gamma_experiment(
    image: ImageLike,
    gammas: Iterable[float] = (0.4, 0.5, 0.6, 0.7, 1.0),
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Gamma Correction Parameter Comparison",
) -> dict[float, np.ndarray]:
    """Run Gamma Correction across multiple gamma values and optionally save visual grid.

    Args:
        image: Input RGB image (uint8 [0, 255] or float [0, 1]).
        gammas: Sequence of gamma values to evaluate.
        save_path: Optional output image file path for side-by-side comparison figure.
        title: Figure title when saving visual comparison.

    Returns:
        Dictionary mapping each gamma value to its corrected uint8 RGB image.
    """
    gamma_list = [validate_gamma(g) for g in gammas]
    if not gamma_list:
        raise ValueError("gammas must contain at least one value.")

    if isinstance(image, Image.Image):
        base_img = np.asarray(image.convert("RGB"))
    else:
        base_img = np.asarray(image)

    results: dict[float, np.ndarray] = {}
    for g in gamma_list:
        out = gamma_correction(base_img, g)
        if np.issubdtype(out.dtype, np.floating):
            max_val = float(np.max(out))
            if max_val <= 1.0 + 1e-5:
                out_uint8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
            else:
                out_uint8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
        else:
            out_uint8 = out
        results[g] = out_uint8

    if save_path is not None:
        save_file = Path(save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)

        n_cols = len(gamma_list) + 1
        fig, axes = plt.subplots(1, n_cols, figsize=(3.6 * n_cols, 4.0))
        if n_cols == 1:
            axes = [axes]

        if np.issubdtype(base_img.dtype, np.floating):
            orig_disp = np.clip(base_img * (255.0 if base_img.max() <= 1.0 + 1e-5 else 1.0), 0, 255).astype(np.uint8)
        else:
            orig_disp = base_img

        axes[0].imshow(orig_disp)
        axes[0].set_title("Input (Original)", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        for idx, g in enumerate(gamma_list, start=1):
            axes[idx].imshow(results[g])
            axes[idx].set_title(f"Gamma = {g:.1f}", fontsize=10, fontweight="bold")
            axes[idx].axis("off")

        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(save_file, dpi=180, bbox_inches="tight")
        plt.close(fig)

    return results
