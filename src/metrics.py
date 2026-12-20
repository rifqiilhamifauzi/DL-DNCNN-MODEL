"""Quantitative image quality metrics (PSNR, SSIM) and scenario evaluation pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.dataset import ImagePair, LOLPairedEvaluationDataset
from src.denoising import save_side_by_side_comparison
from src.dncnn import DnCNN
from src.gamma_correction import gamma_correction
from src.preprocessing import (
    add_realistic_sensor_noise,
    add_jpeg_compression_artifact,
    load_rgb_image,
    normalize_image,
    numpy_to_tensor,
    resolve_path,
    simulate_lowlight_and_noise,
    tensor_to_numpy,
)


def _prepare_pair_for_metric(
    reference: np.ndarray,
    prediction: np.ndarray,
    data_range: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Validate shapes, check finiteness, and harmonize numeric scales for PSNR/SSIM."""
    ref = np.asarray(reference)
    pred = np.asarray(prediction)
    if ref.shape != pred.shape:
        raise ValueError(f"Reference and prediction shapes must match: {ref.shape} vs {pred.shape}")
    if ref.size == 0:
        raise ValueError("Cannot compute metric on empty images.")

    ref_f = ref.astype(np.float64, copy=False)
    pred_f = pred.astype(np.float64, copy=False)
    if not (np.all(np.isfinite(ref_f)) and np.all(np.isfinite(pred_f))):
        raise ValueError("Images contain NaN or Inf values.")

    if data_range is not None:
        dr = float(data_range)
        if np.issubdtype(ref.dtype, np.integer) and dr == 1.0:
            ref_f = ref_f / 255.0
        if np.issubdtype(pred.dtype, np.integer) and dr == 1.0:
            pred_f = pred_f / 255.0
        return ref_f, pred_f, dr

    # Auto-harmonize: convert integer or [0, 255] float to [0, 1] float
    if np.issubdtype(ref.dtype, np.integer) or float(np.max(ref_f)) > 1.0 + 1e-5:
        ref_f = ref_f / 255.0
    if np.issubdtype(pred.dtype, np.integer) or float(np.max(pred_f)) > 1.0 + 1e-5:
        pred_f = pred_f / 255.0

    ref_f = np.clip(ref_f, 0.0, 1.0)
    pred_f = np.clip(pred_f, 0.0, 1.0)
    return ref_f, pred_f, 1.0


def calculate_psnr(
    reference: np.ndarray,
    prediction: np.ndarray,
    data_range: Optional[float] = None,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between reference and prediction."""
    ref_f, pred_f, dr = _prepare_pair_for_metric(reference, prediction, data_range=data_range)
    if np.allclose(ref_f, pred_f, atol=1e-12):
        return float("inf")
    return float(peak_signal_noise_ratio(ref_f, pred_f, data_range=dr))


def calculate_ssim(
    reference: np.ndarray,
    prediction: np.ndarray,
    data_range: Optional[float] = None,
) -> float:
    """Compute Structural Similarity Index (SSIM) between reference and prediction."""
    ref_f, pred_f, dr = _prepare_pair_for_metric(reference, prediction, data_range=data_range)
    min_dim = min(ref_f.shape[0], ref_f.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else max(3, min_dim - 1))
    channel_axis = -1 if ref_f.ndim == 3 else None
    return float(
        structural_similarity(
            ref_f,
            pred_f,
            data_range=dr,
            channel_axis=channel_axis,
            win_size=win_size,
        )
    )


@torch.no_grad()
def _infer_numpy(model: DnCNN, image_float: np.ndarray, device: torch.device) -> np.ndarray:
    """Run model.infer on a [0, 1] float32 RGB image and return [0, 1] float32 array."""
    model.eval()
    tensor = numpy_to_tensor(image_float).unsqueeze(0).to(device)
    out = model.infer(tensor, clamp=True)
    return tensor_to_numpy(out)


def plot_scenario_metrics(
    summary_df: pd.DataFrame,
    gamma_df: pd.DataFrame,
    graphs_dir: Union[str, Path],
) -> Dict[str, Path]:
    """Generate PSNR and SSIM bar/line comparison graphs for E1-E5."""
    out_dir = Path(graphs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    if not summary_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        scenarios = summary_df["scenario"].tolist()
        psnr_vals = summary_df["mean_psnr"].tolist()
        ssim_vals = summary_df["mean_ssim"].tolist()
        colors = ["#64748b", "#0ea5e9", "#6366f1", "#f59e0b"]

        axes[0].bar(scenarios, psnr_vals, color=colors[: len(scenarios)], width=0.55)
        axes[0].set_title("Mean PSNR Across Scenarios (E1 - E4)", fontweight="bold")
        axes[0].set_ylabel("PSNR (dB)")
        axes[0].tick_params(axis="x", rotation=15)
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)
        for i, v in enumerate(psnr_vals):
            axes[0].text(i, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

        axes[1].bar(scenarios, ssim_vals, color=colors[: len(scenarios)], width=0.55)
        axes[1].set_title("Mean SSIM Across Scenarios (E1 - E4)", fontweight="bold")
        axes[1].set_ylabel("SSIM")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].tick_params(axis="x", rotation=15)
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
        for i, v in enumerate(ssim_vals):
            axes[1].text(i, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

        fig.tight_layout()
        p = out_dir / "scenario_psnr_ssim_comparison.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved["scenario_comparison"] = p

    if not gamma_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        gammas = gamma_df["gamma"].tolist()
        axes[0].plot(gammas, gamma_df["mean_psnr"], marker="o", linewidth=2, color="#f59e0b")
        axes[0].set_title("E5: Gamma + DnCNN PSNR vs Gamma", fontweight="bold")
        axes[0].set_xlabel("Gamma Value")
        axes[0].set_ylabel("Mean PSNR (dB)")
        axes[0].grid(True, linestyle="--", alpha=0.4)

        axes[1].plot(gammas, gamma_df["mean_ssim"], marker="s", linewidth=2, color="#0ea5e9")
        axes[1].set_title("E5: Gamma + DnCNN SSIM vs Gamma", fontweight="bold")
        axes[1].set_xlabel("Gamma Value")
        axes[1].set_ylabel("Mean SSIM")
        axes[1].grid(True, linestyle="--", alpha=0.4)

        fig.tight_layout()
        p = out_dir / "gamma_ablation_e5.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved["gamma_ablation_e5"] = p

    return saved


def evaluate_scenarios(
    model: DnCNN,
    test_pairs: Sequence[ImagePair],
    config: Dict[str, Any],
    device: Optional[torch.device] = None,
    base_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Evaluate E1-E5 rigorously against clean ground truth on the test split.

    Scenarios:
        E1: Noisy Input (simulated low-light + Gaussian noise)
        E2: Gamma Correction only
        E3: DnCNN without Gamma Correction
        E4: Gamma Correction + DnCNN (default/test gamma)
        E5: Gamma Correction + DnCNN across gamma values [0.4, 0.5, 0.6, 0.7, 1.0]
    """
    if not test_pairs:
        raise ValueError("test_pairs cannot be empty.")

    target_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(target_device)
    model.eval()

    paths_cfg = config.get("paths", {})
    prep_cfg = config.get("preprocessing", {})
    sim_cfg = config.get("simulation", {})
    gamma_cfg = config.get("gamma_correction", {})
    eval_cfg = config.get("evaluation", {})

    eval_dir = resolve_path(paths_cfg.get("evaluation_dir", "outputs/evaluation"), base_dir)
    graphs_dir = resolve_path(paths_cfg.get("graphs_dir", "outputs/graphs"), base_dir)
    comp_dir = resolve_path(paths_cfg.get("comparisons_dir", "outputs/comparisons"), base_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    resize_raw = prep_cfg.get("resize")
    resize = (int(resize_raw[0]), int(resize_raw[1])) if resize_raw else None
    seed = int(config.get("project", {}).get("seed", 42)) + 2000
    test_gamma = float(sim_cfg.get("test_gamma", 0.5))
    test_sigma = float(sim_cfg.get("test_sigma", 25.0))
    lowlight_mode = str(sim_cfg.get("lowlight_mode", "inverse_gamma"))
    ablation_gammas = [float(g) for g in gamma_cfg.get("test_values", [0.4, 0.5, 0.6, 0.7, 1.0])]
    zoom_box = tuple(float(x) for x in eval_cfg.get("zoom_box", [0.35, 0.35, 0.25, 0.25]))
    max_visual = int(eval_cfg.get("max_visual_samples", 5))

    per_image_rows: List[Dict[str, Any]] = []
    e5_rows: List[Dict[str, Any]] = []
    saved_comparisons: List[Path] = []

    for idx, pair in enumerate(test_pairs):
        clean = normalize_image(load_rgb_image(pair.high_path, resize=resize))
        rng = np.random.default_rng(seed + idx)

        noisy_low, clean_gt = simulate_lowlight_and_noise(
            clean,
            gamma_sim=test_gamma,
            sigma=test_sigma,
            lowlight_scale=1.0,
            mode=lowlight_mode,
            rng=rng,
        )

        # E1: Noisy Input
        e1_img = noisy_low
        # E2: Gamma Correction
        e2_img = gamma_correction(noisy_low, gamma=test_gamma, input_range="0-1")
        # E3: DnCNN without Gamma Correction
        e3_img = _infer_numpy(model, noisy_low, target_device)
        # E4: Gamma Correction + DnCNN
        e4_img = _infer_numpy(model, e2_img, target_device)

        scenario_outputs = {
            "E1: Noisy Input": e1_img,
            "E2: Gamma Correction": e2_img,
            "E3: DnCNN Only": e3_img,
            "E4: Gamma + DnCNN": e4_img,
        }

        for scen_name, pred_img in scenario_outputs.items():
            per_image_rows.append(
                {
                    "pair_id": pair.pair_id,
                    "scenario": scen_name,
                    "gamma": test_gamma if "Gamma" in scen_name else 1.0,
                    "sigma": test_sigma,
                    "psnr": calculate_psnr(clean_gt, pred_img, data_range=1.0),
                    "ssim": calculate_ssim(clean_gt, pred_img, data_range=1.0),
                }
            )

        # E5: Gamma variation with Gamma + DnCNN on the same noisy low-light input
        for g in ablation_gammas:
            g_img = gamma_correction(noisy_low, gamma=g, input_range="0-1")
            g_dncnn_img = _infer_numpy(model, g_img, target_device)
            e5_rows.append(
                {
                    "pair_id": pair.pair_id,
                    "gamma": g,
                    "sigma": test_sigma,
                    "psnr": calculate_psnr(clean_gt, g_dncnn_img, data_range=1.0),
                    "ssim": calculate_ssim(clean_gt, g_dncnn_img, data_range=1.0),
                }
            )

        if idx < max_visual:
            comp_file = comp_dir / f"comparison_{pair.pair_id}.png"
            save_side_by_side_comparison(
                panels={
                    "Original (Noisy Low-Light)": e1_img,
                    f"Gamma Corrected (g={test_gamma})": e2_img,
                    "DnCNN Only": e3_img,
                    "Gamma + DnCNN": e4_img,
                    "Ground Truth": clean_gt,
                },
                save_path=comp_file,
                zoom_box=zoom_box,
                title=f"Visual Comparison - {pair.pair_id} (sigma={test_sigma})",
            )
            saved_comparisons.append(comp_file)

    per_image_df = pd.DataFrame(per_image_rows)
    e5_per_image_df = pd.DataFrame(e5_rows)

    summary_df = (
        per_image_df.groupby("scenario", sort=False)
        .agg(
            mean_psnr=("psnr", "mean"),
            std_psnr=("psnr", "std"),
            mean_ssim=("ssim", "mean"),
            std_ssim=("ssim", "std"),
            n_images=("pair_id", "count"),
        )
        .reset_index()
    )

    gamma_summary_df = (
        e5_per_image_df.groupby("gamma", sort=True)
        .agg(
            mean_psnr=("psnr", "mean"),
            std_psnr=("psnr", "std"),
            mean_ssim=("ssim", "mean"),
            std_ssim=("ssim", "std"),
            n_images=("pair_id", "count"),
        )
        .reset_index()
    )

    per_image_csv = eval_dir / "per_image_metrics.csv"
    summary_csv = eval_dir / "scenario_evaluation_summary.csv"
    e5_csv = eval_dir / "gamma_ablation_e5.csv"
    per_image_df.to_csv(per_image_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    gamma_summary_df.to_csv(e5_csv, index=False)

    graph_paths = plot_scenario_metrics(summary_df, gamma_summary_df, graphs_dir)

    return {
        "per_image_df": per_image_df,
        "summary_df": summary_df,
        "gamma_summary_df": gamma_summary_df,
        "files": {
            "per_image_csv": per_image_csv,
            "summary_csv": summary_csv,
            "e5_csv": e5_csv,
            "graphs": graph_paths,
            "comparisons": saved_comparisons,
        },
    }


def evaluate_lol_paired(
    model: DnCNN,
    lol_pairs: Sequence[ImagePair],
    gamma: float = 0.5,
    device: Optional[torch.device] = None,
    output_dir: Union[str, Path] = "outputs",
    resize: Optional[Tuple[int, int]] = None,
    max_visual_samples: int = 5,
) -> Dict[str, Any]:
    """Supplementary evaluation on real LOL (low-light, normal-light) test pairs.

    Note on methodology:
        Real LOL pairs differ in camera exposure time, ISO gain, and real sensor noise
        distribution compared to controlled synthetic AWGN training data. Therefore, PSNR/SSIM
        against normal-light LOL references reflect both illumination mismatch and denoising.
    """
    target_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(target_device)
    model.eval()

    out_root = Path(output_dir)
    eval_dir = out_root / "evaluation"
    comp_dir = out_root / "comparisons"
    eval_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    dataset = LOLPairedEvaluationDataset(lol_pairs, resize=resize)
    rows: List[Dict[str, Any]] = []
    saved_visuals: List[Path] = []

    for idx in range(len(dataset)):
        sample = dataset[idx]
        low_np = tensor_to_numpy(sample["low"])
        high_np = tensor_to_numpy(sample["high"])
        pair_id = str(sample["pair_id"])

        gamma_np = gamma_correction(low_np, gamma=gamma, input_range="0-1")
        dncnn_only_np = _infer_numpy(model, low_np, target_device)
        gamma_dncnn_np = _infer_numpy(model, gamma_np, target_device)

        rows.append(
            {
                "pair_id": pair_id,
                "gamma": gamma,
                "psnr_low_input": calculate_psnr(high_np, low_np, data_range=1.0),
                "ssim_low_input": calculate_ssim(high_np, low_np, data_range=1.0),
                "psnr_gamma_only": calculate_psnr(high_np, gamma_np, data_range=1.0),
                "ssim_gamma_only": calculate_ssim(high_np, gamma_np, data_range=1.0),
                "psnr_gamma_dncnn": calculate_psnr(high_np, gamma_dncnn_np, data_range=1.0),
                "ssim_gamma_dncnn": calculate_ssim(high_np, gamma_dncnn_np, data_range=1.0),
            }
        )

        if idx < max_visual_samples:
            comp_file = comp_dir / f"lol_real_{pair_id}.png"
            save_side_by_side_comparison(
                panels={
                    "LOL Low-Light Input": low_np,
                    f"Gamma Corrected (g={gamma})": gamma_np,
                    "DnCNN Only": dncnn_only_np,
                    "Gamma + DnCNN": gamma_dncnn_np,
                    "LOL Normal-Light Ref": high_np,
                },
                save_path=comp_file,
                title=f"Real LOL Pair Enhancement - {pair_id}",
            )
            saved_visuals.append(comp_file)

    df = pd.DataFrame(rows)
    csv_path = eval_dir / "lol_real_paired_evaluation.csv"
    df.to_csv(csv_path, index=False)

    return {
        "df": df,
        "csv_path": csv_path,
        "comparisons": saved_visuals,
        "limitation_note": (
            "LOL real pairs capture physical exposure differences and non-Gaussian sensor noise; "
            "exposure mismatch between Gamma(low) and normal-light reference can lower pixelwise PSNR "
            "even when visual brightness and noise suppression improve."
        ),
    }


def evaluate_normal_light_denoising(
    model: DnCNN,
    test_pairs: Sequence[ImagePair],
    config: Dict[str, Any],
    device: Optional[torch.device] = None,
    base_dir: Optional[Union[str, Path]] = None,
    sigma: float = 15.0,
    shot_scale: float = 0.015,
    jpeg_quality: Optional[int] = 80,
) -> Dict[str, Any]:
    """Evaluate Denoising Only mode on normal-light images with realistic sensor + JPEG noise."""
    if not test_pairs:
        raise ValueError("test_pairs cannot be empty.")

    target_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(target_device)
    model.eval()

    paths_cfg = config.get("paths", {})
    prep_cfg = config.get("preprocessing", {})
    eval_dir = resolve_path(paths_cfg.get("evaluation_dir", "outputs/evaluation"), base_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    resize_raw = prep_cfg.get("resize")
    resize = (int(resize_raw[0]), int(resize_raw[1])) if resize_raw else None
    seed = int(config.get("project", {}).get("seed", 42)) + 3000

    rows: List[Dict[str, Any]] = []
    for idx, pair in enumerate(test_pairs):
        clean = normalize_image(load_rgb_image(pair.high_path, resize=resize))
        rng = np.random.default_rng(seed + idx)
        noisy = add_realistic_sensor_noise(
            clean,
            sigma=sigma,
            shot_scale=shot_scale,
            correlated_noise_weight=0.35,
            rng=rng,
        )
        if jpeg_quality is not None:
            noisy = add_jpeg_compression_artifact(noisy, quality=jpeg_quality)

        denoised = _infer_numpy(model, noisy, target_device)
        rows.append(
            {
                "pair_id": pair.pair_id,
                "psnr_noisy": calculate_psnr(clean, noisy, data_range=1.0),
                "ssim_noisy": calculate_ssim(clean, noisy, data_range=1.0),
                "psnr_denoised": calculate_psnr(clean, denoised, data_range=1.0),
                "ssim_denoised": calculate_ssim(clean, denoised, data_range=1.0),
            }
        )

    df = pd.DataFrame(rows)
    summary_df = pd.DataFrame(
        [
            {
                "condition": "Normal-Light Noisy Input",
                "mean_psnr": float(df["psnr_noisy"].mean()),
                "mean_ssim": float(df["ssim_noisy"].mean()),
                "n_images": len(df),
            },
            {
                "condition": "Normal-Light DnCNN Only",
                "mean_psnr": float(df["psnr_denoised"].mean()),
                "mean_ssim": float(df["ssim_denoised"].mean()),
                "n_images": len(df),
            },
        ]
    )
    csv_path = eval_dir / "normal_light_denoising_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    return {"df": df, "summary_df": summary_df, "csv_path": csv_path}
