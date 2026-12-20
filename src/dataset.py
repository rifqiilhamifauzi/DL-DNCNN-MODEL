"""LOL Dataset download, discovery, leakage-free splitting, and PyTorch Dataset classes."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import requests
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.gamma_correction import gamma_correction
from src.preprocessing import (
    load_rgb_image,
    normalize_image,
    numpy_to_tensor,
    paired_geometric_augment,
    paired_random_crop,
    simulate_lowlight_and_noise,
)


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImagePair:
    """Represents a verified low-light / normal-light image pair."""

    pair_id: str
    low_path: str
    high_path: str
    subset: str = "lol"


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Extract zip archive while preventing zip-slip path traversal."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    target_root = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_root / member.filename).resolve()
            if not str(member_path).startswith(str(target_root)):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
        zf.extractall(target_root)


def _download_with_requests(url: str, destination: Path, timeout: int = 60) -> None:
    """Stream-download a file with tqdm progress bar."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with destination.open("wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=f"Downloading {destination.name}"
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def download_lol_dataset(
    target_dir: Union[str, Path],
    gdrive_id: str = "157bjO1_cFuSd0HWDUuAmcHRJDVyWpDBB",
    mirror_urls: Optional[Sequence[str]] = None,
    force: bool = False,
) -> Path:
    """Download and extract the LOL dataset if not already available locally.

    Checks if valid image pairs already exist in `target_dir` to avoid redundant downloads.
    Supports Google Drive (`gdown`) and fallback HTTPS mirror URLs.
    """
    dest = Path(target_dir)
    if not force and dest.exists():
        existing = discover_lol_pairs(dest, verify_images=False)
        if existing:
            return dest

    dest.mkdir(parents=True, exist_ok=True)
    archive_path = dest.parent / "LOLdataset_download.zip"

    downloaded = False
    errors: List[str] = []

    if gdrive_id:
        try:
            import gdown  # type: ignore

            url = f"https://drive.google.com/uc?id={gdrive_id}"
            result = gdown.download(url, str(archive_path), quiet=False, fuzzy=True)
            if result and archive_path.exists() and zipfile.is_zipfile(archive_path):
                downloaded = True
            else:
                errors.append("gdown did not produce a valid zip archive.")
        except Exception as exc:
            errors.append(f"gdown download failed: {exc}")

    if not downloaded and mirror_urls:
        for url in mirror_urls:
            try:
                _download_with_requests(url, archive_path)
                if archive_path.exists() and zipfile.is_zipfile(archive_path):
                    downloaded = True
                    break
                errors.append(f"Mirror URL did not produce a valid zip archive: {url}")
            except Exception as exc:
                errors.append(f"Mirror download failed ({url}): {exc}")

    if not downloaded:
        joined = " | ".join(errors) if errors else "No download sources configured."
        raise RuntimeError(
            f"Unable to automatically download LOL dataset into '{dest}'. Details: {joined}. "
            "You can manually download LOLdataset.zip from https://daooshee.github.io/BMVC2018website/ "
            "and extract it into the configured data directory."
        )

    _safe_extract_zip(archive_path, dest)
    if archive_path.exists():
        archive_path.unlink()

    pairs = discover_lol_pairs(dest, verify_images=False)
    if not pairs:
        raise RuntimeError(f"Extracted archive into '{dest}', but no valid low/high image pairs were found.")
    return dest


def import_lol_dataset(source_dir: Union[str, Path], target_dir: Union[str, Path]) -> Path:
    """Import an existing local or Google Drive LOL dataset directory or zip archive."""
    src = Path(source_dir)
    dst = Path(target_dir)
    if not src.exists():
        raise FileNotFoundError(f"Dataset source not found: {src}")

    if src.is_file() and zipfile.is_zipfile(src):
        _safe_extract_zip(src, dst)
        return dst

    if src.is_dir():
        pairs = discover_lol_pairs(src, verify_images=False)
        if not pairs:
            raise ValueError(f"Directory '{src}' does not contain valid LOL low/high image pairs.")
        if src.resolve() != dst.resolve():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        return dst

    raise ValueError(f"Unsupported dataset import source: {src}")


def _list_images_by_stem(folder: Path) -> Dict[str, Path]:
    """Return sorted mapping {stem: path} for all supported images inside a directory."""
    files: Dict[str, Path] = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            files[p.stem] = p
    return files


def discover_lol_pairs(
    dataset_dir: Union[str, Path],
    verify_images: bool = True,
) -> List[ImagePair]:
    """Recursively discover and validate aligned (low, high) pairs in a LOL dataset folder."""
    root = Path(dataset_dir)
    if not root.exists():
        return []

    pairs: List[ImagePair] = []
    seen_ids: set[str] = set()

    # Search for any directory containing both 'low' and 'high' subdirectories
    candidate_parents: List[Path] = []
    if (root / "low").is_dir() and (root / "high").is_dir():
        candidate_parents.append(root)
    for subdir in sorted(root.rglob("*")):
        if subdir.is_dir() and (subdir / "low").is_dir() and (subdir / "high").is_dir():
            if subdir not in candidate_parents:
                candidate_parents.append(subdir)

    for parent in candidate_parents:
        subset_name = parent.name if parent != root else "lol"
        low_map = _list_images_by_stem(parent / "low")
        high_map = _list_images_by_stem(parent / "high")
        common_stems = sorted(set(low_map.keys()) & set(high_map.keys()))

        for stem in common_stems:
            low_p = low_map[stem]
            high_p = high_map[stem]
            if verify_images:
                low_arr = load_rgb_image(low_p)
                high_arr = load_rgb_image(high_p)
                if low_arr.shape != high_arr.shape:
                    raise ValueError(
                        f"Dimension mismatch in pair '{stem}': low={low_arr.shape} vs high={high_arr.shape}"
                    )

            pair_id = f"{subset_name}_{stem}"
            if pair_id in seen_ids:
                pair_id = f"{subset_name}_{len(pairs)}_{stem}"
            seen_ids.add(pair_id)
            pairs.append(
                ImagePair(
                    pair_id=pair_id,
                    low_path=str(low_p),
                    high_path=str(high_p),
                    subset=subset_name,
                )
            )

    return pairs


def split_paired_dataset(
    pairs: Sequence[ImagePair],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    splits_file: Optional[Union[str, Path]] = None,
) -> Dict[str, List[ImagePair]]:
    """Split verified image pairs into train/val/test without scene or pair leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-4):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")
    if len(pairs) < 3:
        raise ValueError(f"Need at least 3 image pairs to split into train/val/test, got {len(pairs)}")

    sorted_pairs = sorted(pairs, key=lambda p: p.pair_id)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(sorted_pairs))

    n_total = len(sorted_pairs)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - 2)
        n_val = 1

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    splits = {
        "train": [sorted_pairs[int(i)] for i in train_idx],
        "val": [sorted_pairs[int(i)] for i in val_idx],
        "test": [sorted_pairs[int(i)] for i in test_idx],
    }

    if splits_file is not None:
        out_path = Path(splits_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {k: [asdict(p) for p in v] for k, v in splits.items()}
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"seed": seed, "splits": serializable}, f, indent=2)

    return splits


def load_splits(splits_file: Union[str, Path]) -> Dict[str, List[ImagePair]]:
    """Load saved pair splits from JSON manifest."""
    path = Path(splits_file)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    raw_splits = data["splits"]
    return {
        split_name: [ImagePair(**item) for item in items]
        for split_name, items in raw_splits.items()
    }


class SyntheticLowLightDenoisingDataset(Dataset):
    """Controlled supervised synthetic dataset for Gamma + DnCNN training and evaluation.

    Pipeline per sample:
        1. Read clean normal-light image (ground truth).
        2. During training: apply paired 40x40 random crop + geometric augmentations.
           During validation/test: no random crop or random geometric augmentation.
        3. Simulate low-light illumination reduction + additive Gaussian noise.
        4. Apply Gamma Correction on the noisy low-light image.
        5. Return (gamma_corrected_noisy_input, clean_ground_truth_target).
    """

    def __init__(
        self,
        pairs: Sequence[ImagePair],
        split: str = "train",
        patch_size: int = 40,
        patches_per_image: int = 16,
        resize: Optional[Tuple[int, int]] = None,
        lowlight_mode: str = "inverse_gamma",
        lowlight_scale_range: Tuple[float, float] = (0.85, 1.00),
        gammas: Sequence[float] = (0.4, 0.5, 0.6, 0.7),
        sigma_levels: Sequence[float] = (10.0, 15.0, 25.0, 35.0, 50.0),
        horizontal_flip: bool = True,
        vertical_flip: bool = True,
        rotate_90_180_270: bool = True,
        seed: int = 42,
        fixed_gamma: Optional[float] = None,
        fixed_sigma: Optional[float] = None,
        normal_light_prob: float = 0.0,
        bright_exposure_range: Tuple[float, float] = (1.0, 1.0),
        realistic_noise_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")
        if not pairs:
            raise ValueError("pairs cannot be empty.")

        self.pairs = list(pairs)
        self.split = split
        self.patch_size = int(patch_size)
        self.patches_per_image = int(patches_per_image) if split == "train" else 1
        self.resize = resize
        self.lowlight_mode = lowlight_mode
        self.lowlight_scale_range = (float(lowlight_scale_range[0]), float(lowlight_scale_range[1]))
        self.gammas = [float(g) for g in gammas]
        self.sigma_levels = [float(s) for s in sigma_levels]
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.rotate_90_180_270 = rotate_90_180_270
        self.seed = int(seed)
        self.fixed_gamma = float(fixed_gamma) if fixed_gamma is not None else None
        self.fixed_sigma = float(fixed_sigma) if fixed_sigma is not None else None
        self.normal_light_prob = float(np.clip(normal_light_prob, 0.0, 1.0))
        self.bright_exposure_range = (float(bright_exposure_range[0]), float(bright_exposure_range[1]))
        self.realistic_noise_cfg = dict(realistic_noise_cfg) if realistic_noise_cfg else {}

        # Pre-cache clean normalized images in memory when dataset size is moderate (LOL has <= 500 images)
        self._cache: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.pairs) * self.patches_per_image

    def _get_clean_image(self, pair_idx: int) -> np.ndarray:
        if pair_idx not in self._cache:
            img_uint8 = load_rgb_image(self.pairs[pair_idx].high_path, resize=self.resize)
            self._cache[pair_idx] = normalize_image(img_uint8)
        return self._cache[pair_idx]

    def __getitem__(self, index: int) -> Dict[str, Any]:
        pair_idx = index // self.patches_per_image if self.split == "train" else index
        pair = self.pairs[pair_idx]
        clean = self._get_clean_image(pair_idx)

        if self.split == "train":
            rng = np.random.default_rng()
            clean_patch, _ = paired_random_crop(clean, clean, crop_size=self.patch_size, rng=rng)
            clean_patch, _ = paired_geometric_augment(
                clean_patch,
                clean_patch,
                rng=rng,
                horizontal_flip=self.horizontal_flip,
                vertical_flip=self.vertical_flip,
                rotate=self.rotate_90_180_270,
            )

            is_normal_light = self.fixed_gamma is None and float(rng.random()) < self.normal_light_prob
            if is_normal_light:
                gamma_val = 1.0
                low_scale = 1.0
                b_min, b_max = self.bright_exposure_range
                if b_max > b_min or abs(b_min - 1.0) > 1e-6:
                    exp_gain = float(rng.uniform(b_min, b_max))
                    clean_patch = np.clip(clean_patch * exp_gain, 0.0, 1.0).astype(np.float32)
            else:
                gamma_val = self.fixed_gamma if self.fixed_gamma is not None else float(rng.choice(self.gammas))
                low_scale = float(rng.uniform(self.lowlight_scale_range[0], self.lowlight_scale_range[1]))

            sigma_val = self.fixed_sigma if self.fixed_sigma is not None else float(rng.choice(self.sigma_levels))

            noise_mode = "gaussian"
            shot_scale = 0.0
            corr_weight = 0.0
            jpeg_quality: Optional[int] = None
            if self.realistic_noise_cfg.get("enabled", False):
                if float(rng.random()) < float(self.realistic_noise_cfg.get("poisson_prob", 0.0)):
                    noise_mode = "realistic"
                    s_min, s_max = self.realistic_noise_cfg.get("shot_scale_range", [0.005, 0.025])
                    shot_scale = float(rng.uniform(float(s_min), float(s_max)))
                if float(rng.random()) < float(self.realistic_noise_cfg.get("correlated_noise_prob", 0.0)):
                    noise_mode = "realistic"
                    w_min, w_max = self.realistic_noise_cfg.get("correlated_noise_weight_range", [0.25, 0.65])
                    corr_weight = float(rng.uniform(float(w_min), float(w_max)))
                if float(rng.random()) < float(self.realistic_noise_cfg.get("jpeg_prob", 0.0)):
                    q_min, q_max = self.realistic_noise_cfg.get("jpeg_quality_range", [60, 95])
                    jpeg_quality = int(rng.integers(int(q_min), int(q_max) + 1))
        else:
            # Deterministic evaluation/validation with NO random crop or augmentation
            rng = np.random.default_rng(self.seed + pair_idx)
            clean_patch = clean
            gamma_val = (
                self.fixed_gamma
                if self.fixed_gamma is not None
                else float(self.gammas[pair_idx % len(self.gammas)])
            )
            sigma_val = (
                self.fixed_sigma
                if self.fixed_sigma is not None
                else float(self.sigma_levels[pair_idx % len(self.sigma_levels)])
            )
            low_scale = 1.0
            noise_mode = "gaussian"
            shot_scale = 0.0
            corr_weight = 0.0
            jpeg_quality = None

        noisy_low, clean_target = simulate_lowlight_and_noise(
            clean_patch,
            gamma_sim=gamma_val,
            sigma=sigma_val,
            lowlight_scale=low_scale,
            mode=self.lowlight_mode,
            rng=rng,
            noise_mode=noise_mode,
            shot_scale=shot_scale,
            correlated_noise_weight=corr_weight,
            jpeg_quality=jpeg_quality,
        )
        gamma_noisy = gamma_correction(noisy_low, gamma=gamma_val, input_range="0-1")

        return {
            "input": numpy_to_tensor(gamma_noisy),
            "target": numpy_to_tensor(clean_target),
            "noisy_low": numpy_to_tensor(noisy_low),
            "gamma": torch.tensor(gamma_val, dtype=torch.float32),
            "sigma": torch.tensor(sigma_val, dtype=torch.float32),
            "pair_id": pair.pair_id,
        }


class LOLPairedEvaluationDataset(Dataset):
    """Dataset wrapper for real LOL (low-light, normal-light) pairs for enhancement evaluation."""

    def __init__(
        self,
        pairs: Sequence[ImagePair],
        resize: Optional[Tuple[int, int]] = None,
    ) -> None:
        if not pairs:
            raise ValueError("pairs cannot be empty.")
        self.pairs = list(pairs)
        self.resize = resize

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        pair = self.pairs[index]
        low_img = normalize_image(load_rgb_image(pair.low_path, resize=self.resize))
        high_img = normalize_image(load_rgb_image(pair.high_path, resize=self.resize))
        return {
            "low": numpy_to_tensor(low_img),
            "high": numpy_to_tensor(high_img),
            "pair_id": pair.pair_id,
            "low_path": pair.low_path,
            "high_path": pair.high_path,
        }


def create_dataloaders(
    config: Dict[str, Any],
    splits: Dict[str, List[ImagePair]],
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build PyTorch DataLoaders for train, validation, and synthetic test splits."""
    prep_cfg = config.get("preprocessing", {})
    sim_cfg = config.get("simulation", {})
    train_cfg = config.get("training", {})
    seed = int(config.get("project", {}).get("seed", 42))

    resize_raw = prep_cfg.get("resize")
    resize = (int(resize_raw[0]), int(resize_raw[1])) if resize_raw else None
    aug_cfg = prep_cfg.get("augment", {})

    train_dataset = SyntheticLowLightDenoisingDataset(
        pairs=splits["train"],
        split="train",
        patch_size=int(prep_cfg.get("patch_size", 40)),
        patches_per_image=int(prep_cfg.get("patches_per_image", 16)),
        resize=resize,
        lowlight_mode=str(sim_cfg.get("lowlight_mode", "inverse_gamma")),
        lowlight_scale_range=tuple(sim_cfg.get("lowlight_scale_range", [0.85, 1.0])),
        gammas=sim_cfg.get("train_gammas", [0.4, 0.5, 0.6, 0.7]),
        sigma_levels=sim_cfg.get("sigma_levels", [10.0, 15.0, 25.0, 35.0, 50.0]),
        horizontal_flip=bool(aug_cfg.get("horizontal_flip", True)),
        vertical_flip=bool(aug_cfg.get("vertical_flip", True)),
        rotate_90_180_270=bool(aug_cfg.get("rotate_90_180_270", True)),
        seed=seed,
        normal_light_prob=float(sim_cfg.get("normal_light_prob", 0.0)),
        bright_exposure_range=tuple(sim_cfg.get("bright_exposure_range", [1.0, 1.0])),
        realistic_noise_cfg=sim_cfg.get("realistic_noise", {}),
    )

    val_gammas = sim_cfg.get("val_gammas", sim_cfg.get("train_gammas", [0.4, 0.5, 0.6, 0.7]))
    val_dataset = SyntheticLowLightDenoisingDataset(
        pairs=splits["val"],
        split="val",
        resize=resize,
        lowlight_mode=str(sim_cfg.get("lowlight_mode", "inverse_gamma")),
        gammas=val_gammas,
        sigma_levels=sim_cfg.get("sigma_levels", [10.0, 15.0, 25.0, 35.0, 50.0]),
        seed=seed + 1000,
        fixed_gamma=sim_cfg.get("val_gamma", 0.5),
        fixed_sigma=sim_cfg.get("val_sigma", 25.0),
    )

    test_dataset = SyntheticLowLightDenoisingDataset(
        pairs=splits["test"],
        split="test",
        resize=resize,
        lowlight_mode=str(sim_cfg.get("lowlight_mode", "inverse_gamma")),
        gammas=sim_cfg.get("train_gammas", [0.4, 0.5, 0.6, 0.7]),
        sigma_levels=sim_cfg.get("sigma_levels", [10.0, 15.0, 25.0, 35.0, 50.0]),
        seed=seed + 2000,
        fixed_gamma=sim_cfg.get("test_gamma", 0.5),
        fixed_sigma=sim_cfg.get("test_sigma", 25.0),
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    batch_size = int(train_cfg.get("batch_size", 32))
    cfg_workers = int(train_cfg.get("num_workers", 2))
    num_workers = 0 if os.name == "nt" else cfg_workers

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
