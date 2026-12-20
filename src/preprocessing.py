"""Preprocessing, data augmentation, and controlled synthetic low-light/noise simulation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import yaml
from PIL import Image


def get_project_root() -> Path:
    """Return the repository root directory using pathlib."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path is not None else get_project_root() / "configs" / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid configuration structure in {path}")
    return cfg


def resolve_path(path_value: Union[str, Path], base_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve a relative path against project root (or base_dir), keeping absolute paths intact."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    root = Path(base_dir) if base_dir is not None else get_project_root()
    return (root / p).resolve()


def load_rgb_image(
    image_path: Union[str, Path],
    resize: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Read an image from disk as an RGB uint8 NumPy array (H, W, 3).

    Args:
        image_path: Path to image file.
        resize: Optional (height, width) target size.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if resize is not None:
            height, width = int(resize[0]), int(resize[1])
            if height <= 0 or width <= 0:
                raise ValueError(f"resize dimensions must be positive, got {resize}")
            rgb = rgb.resize((width, height), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.uint8)
    return arr


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize an image array from [0, 255] (or float) into float32 [0.0, 1.0]."""
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Cannot normalize an empty image.")

    if np.issubdtype(arr.dtype, np.integer):
        out = arr.astype(np.float32) / 255.0
    else:
        out = arr.astype(np.float32, copy=True)
        if not np.all(np.isfinite(out)):
            raise ValueError("Input image contains NaN or Inf values.")
        if float(np.max(out)) > 1.0 + 1e-5:
            out = out / 255.0

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def denormalize_image(image: np.ndarray) -> np.ndarray:
    """Convert a float32 [0.0, 1.0] (or [0, 255]) image array safely into uint8 [0, 255]."""
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Cannot denormalize an empty image.")
    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr, 0, 255).astype(np.uint8)

    arr_f = arr.astype(np.float32, copy=False)
    arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=1.0, neginf=0.0)
    if float(np.max(arr_f)) <= 1.0 + 1e-5 and float(np.min(arr_f)) >= -1e-5:
        arr_f = arr_f * 255.0
    return np.clip(np.rint(arr_f), 0, 255).astype(np.uint8)


def paired_random_crop(
    img_a: np.ndarray,
    img_b: np.ndarray,
    crop_size: int = 40,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly crop an identical (crop_size x crop_size) patch from two aligned images."""
    if img_a.shape[:2] != img_b.shape[:2]:
        raise ValueError(f"Image spatial dimensions must match: {img_a.shape[:2]} vs {img_b.shape[:2]}")
    if crop_size <= 0:
        raise ValueError(f"crop_size must be positive, got {crop_size}")

    generator = rng if rng is not None else np.random.default_rng()
    h, w = img_a.shape[:2]

    # Reflection padding when image is smaller than crop_size
    pad_h = max(0, crop_size - h)
    pad_w = max(0, crop_size - w)
    if pad_h > 0 or pad_w > 0:
        pad_spec = ((0, pad_h), (0, pad_w), (0, 0)) if img_a.ndim == 3 else ((0, pad_h), (0, pad_w))
        img_a = np.pad(img_a, pad_spec, mode="reflect")
        img_b = np.pad(img_b, pad_spec, mode="reflect")
        h, w = img_a.shape[:2]

    top = int(generator.integers(0, h - crop_size + 1)) if h > crop_size else 0
    left = int(generator.integers(0, w - crop_size + 1)) if w > crop_size else 0

    patch_a = np.ascontiguousarray(img_a[top : top + crop_size, left : left + crop_size])
    patch_b = np.ascontiguousarray(img_b[top : top + crop_size, left : left + crop_size])
    return patch_a, patch_b


def paired_geometric_augment(
    img_a: np.ndarray,
    img_b: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    horizontal_flip: bool = True,
    vertical_flip: bool = True,
    rotate: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply identical random flips and 90/180/270 rotations to both input and target."""
    if img_a.shape[:2] != img_b.shape[:2]:
        raise ValueError(f"Image spatial dimensions must match: {img_a.shape[:2]} vs {img_b.shape[:2]}")

    generator = rng if rng is not None else np.random.default_rng()
    out_a = img_a
    out_b = img_b

    if horizontal_flip and bool(generator.integers(0, 2)):
        out_a = np.fliplr(out_a)
        out_b = np.fliplr(out_b)

    if vertical_flip and bool(generator.integers(0, 2)):
        out_a = np.flipud(out_a)
        out_b = np.flipud(out_b)

    if rotate:
        k = int(generator.integers(0, 4))  # 0, 90, 180, 270 degrees
        if k > 0:
            out_a = np.rot90(out_a, k=k, axes=(0, 1))
            out_b = np.rot90(out_b, k=k, axes=(0, 1))

    return np.ascontiguousarray(out_a), np.ascontiguousarray(out_b)


def simulate_lowlight(
    clean_image: np.ndarray,
    gamma_sim: float = 0.5,
    lowlight_scale: float = 1.0,
    mode: str = "inverse_gamma",
) -> np.ndarray:
    """Simulate a low-light dark image from a normalized [0, 1] clean normal-light image.

    In 'inverse_gamma' mode, applies I_dark = clip(lowlight_scale * (I_clean ** (1 / gamma_sim)), 0, 1),
    which matches the inverse of Gamma Correction with gamma=gamma_sim while allowing subtle
    exposure scaling. In 'linear_scale' mode, applies I_dark = clip(lowlight_scale * I_clean, 0, 1).
    """
    clean_f = normalize_image(clean_image)
    if gamma_sim <= 0.0:
        raise ValueError(f"gamma_sim must be > 0, got {gamma_sim}")
    if lowlight_scale <= 0.0:
        raise ValueError(f"lowlight_scale must be > 0, got {lowlight_scale}")

    if mode == "inverse_gamma":
        dark = lowlight_scale * np.power(np.clip(clean_f, 0.0, 1.0), 1.0 / float(gamma_sim))
    elif mode == "linear_scale":
        dark = lowlight_scale * clean_f
    else:
        raise ValueError(f"Unsupported lowlight simulation mode: {mode!r}")

    return np.clip(dark, 0.0, 1.0).astype(np.float32)


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float = 25.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add zero-mean Gaussian noise with standard deviation `sigma` (on [0, 255] scale) to [0, 1] image."""
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    img_f = normalize_image(image)
    if sigma == 0.0:
        return img_f

    generator = rng if rng is not None else np.random.default_rng()
    sigma_norm = float(sigma) / 255.0
    noise = generator.normal(loc=0.0, scale=sigma_norm, size=img_f.shape).astype(np.float32)
    noisy = np.clip(img_f + noise, 0.0, 1.0).astype(np.float32)
    return noisy


def add_realistic_sensor_noise(
    image: np.ndarray,
    sigma: float = 25.0,
    shot_scale: float = 0.0,
    correlated_noise_weight: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add mixed readout Gaussian, signal-dependent shot, and spatially correlated noise."""
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    if shot_scale < 0.0:
        raise ValueError(f"shot_scale must be non-negative, got {shot_scale}")

    img_f = normalize_image(image)
    if sigma == 0.0 and shot_scale == 0.0:
        return img_f

    generator = rng if rng is not None else np.random.default_rng()
    read_std = float(sigma) / 255.0
    shot_std = float(shot_scale) * np.sqrt(np.clip(img_f, 0.0, 1.0))
    total_std = np.sqrt(read_std ** 2 + shot_std ** 2).astype(np.float32)

    raw_noise = generator.normal(loc=0.0, scale=1.0, size=img_f.shape).astype(np.float32)
    if correlated_noise_weight > 0.0:
        w = float(np.clip(correlated_noise_weight, 0.0, 1.0))
        blurred = cv2.GaussianBlur(raw_noise, (3, 3), sigmaX=0.8)
        # Re-normalize blurred noise variance so amplitude stays consistent
        b_std = float(np.std(blurred))
        if b_std > 1e-6:
            blurred = blurred / b_std
        raw_noise = (1.0 - w) * raw_noise + w * blurred

    noisy = np.clip(img_f + raw_noise * total_std, 0.0, 1.0).astype(np.float32)
    return noisy


def add_jpeg_compression_artifact(
    image: np.ndarray,
    quality: int = 75,
) -> np.ndarray:
    """Apply in-memory JPEG compression round-trip to simulate real photo compression artifacts."""
    q = int(np.clip(quality, 10, 100))
    uint8_rgb = denormalize_image(image)
    pil_img = Image.fromarray(uint8_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as decoded:
        decoded_rgb = np.asarray(decoded.convert("RGB"), dtype=np.uint8)
    return normalize_image(decoded_rgb)


def simulate_lowlight_and_noise(
    clean_image: np.ndarray,
    gamma_sim: float = 0.5,
    sigma: float = 25.0,
    lowlight_scale: float = 1.0,
    mode: str = "inverse_gamma",
    rng: Optional[np.random.Generator] = None,
    noise_mode: str = "gaussian",
    shot_scale: float = 0.0,
    correlated_noise_weight: float = 0.0,
    jpeg_quality: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a controlled synthetic (noisy_lowlight, clean) pair from a normal-light image."""
    clean_f = normalize_image(clean_image)
    dark = simulate_lowlight(
        clean_f,
        gamma_sim=gamma_sim,
        lowlight_scale=lowlight_scale,
        mode=mode,
    )
    if noise_mode == "gaussian":
        noisy_dark = add_gaussian_noise(dark, sigma=sigma, rng=rng)
    elif noise_mode == "realistic":
        noisy_dark = add_realistic_sensor_noise(
            dark,
            sigma=sigma,
            shot_scale=shot_scale,
            correlated_noise_weight=correlated_noise_weight,
            rng=rng,
        )
    else:
        raise ValueError(f"Unsupported noise_mode: {noise_mode!r}")

    if jpeg_quality is not None:
        noisy_dark = add_jpeg_compression_artifact(noisy_dark, quality=jpeg_quality)

    return noisy_dark, clean_f


def numpy_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert (H, W, C) float32 [0, 1] RGB image to (C, H, W) torch.FloatTensor."""
    img_f = normalize_image(image)
    if img_f.ndim == 2:
        img_f = img_f[:, :, None]
    chw = np.transpose(img_f, (2, 0, 1)).copy()
    return torch.from_numpy(chw).float()


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert (C, H, W) or (1, C, H, W) torch.Tensor in [0, 1] to (H, W, C) float32 array."""
    t = tensor.detach().cpu()
    if t.ndim == 4:
        if t.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for single-image conversion, got {t.shape}")
        t = t.squeeze(0)
    if t.ndim != 3:
        raise ValueError(f"Expected 3D (C, H, W) tensor, got shape {tuple(t.shape)}")
    hwc = np.transpose(t.numpy(), (1, 2, 0)).astype(np.float32)
    return np.clip(np.nan_to_num(hwc, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def save_rgb_image(image: np.ndarray, output_path: Union[str, Path]) -> Path:
    """Save an RGB image (float [0, 1] or uint8 [0, 255]) to disk using OpenCV/PIL."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    uint8_rgb = denormalize_image(image)
    bgr = cv2.cvtColor(uint8_rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(out_file), bgr)
    if not ok:
        raise IOError(f"Failed to write image to {out_file}")
    return out_file
