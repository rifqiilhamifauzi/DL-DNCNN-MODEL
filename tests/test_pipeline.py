"""Comprehensive unit and integration tests for LOWLIGHT ENHANCEMENT AND DENOISING SYSTEM."""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.dataset import (
    LOLPairedEvaluationDataset,
    SyntheticLowLightDenoisingDataset,
    discover_lol_pairs,
    split_paired_dataset,
)
from src.denoising import LowLightEnhancerDenoiser, save_side_by_side_comparison
from src.dncnn import DnCNN, load_checkpoint, save_checkpoint
from src.gamma_correction import gamma_correction, run_gamma_experiment, validate_gamma
from src.metrics import calculate_psnr, calculate_ssim, evaluate_normal_light_denoising, evaluate_scenarios
from src.preprocessing import (
    add_jpeg_compression_artifact,
    add_realistic_sensor_noise,
    load_config,
    paired_geometric_augment,
    paired_random_crop,
    simulate_lowlight_and_noise,
)
from src.training import train_dncnn, train_one_epoch, validate_one_epoch


def _create_synthetic_lol_dir(root: Path, n_pairs: int = 8, size: tuple[int, int] = (64, 64)) -> Path:
    """Create a small temporary LOL-formatted dataset directory for testing."""
    low_dir = root / "our485" / "low"
    high_dir = root / "our485" / "high"
    low_dir.mkdir(parents=True, exist_ok=True)
    high_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    h, w = size
    for i in range(1, n_pairs + 1):
        # Smooth gradient + geometric pattern as clean ground truth
        grad_x = np.linspace(0.2, 0.9, w, dtype=np.float32)[None, :]
        grad_y = np.linspace(0.15, 0.85, h, dtype=np.float32)[:, None]
        clean = np.stack(
            [
                np.broadcast_to(grad_x, (h, w)),
                np.broadcast_to(grad_y, (h, w)),
                0.5 * (grad_x + grad_y),
            ],
            axis=-1,
        )
        clean = np.clip(clean + rng.normal(0, 0.02, clean.shape), 0.0, 1.0)
        clean_uint8 = np.rint(clean * 255.0).astype(np.uint8)
        low_uint8 = np.rint((clean ** 2.0) * 255.0).astype(np.uint8)

        Image.fromarray(clean_uint8).save(high_dir / f"{i:03d}.png")
        Image.fromarray(low_uint8).save(low_dir / f"{i:03d}.png")

    return root


def test_gamma_correction_ranges_and_validation(tmp_path: Path) -> None:
    uint8_img = np.array([[[0, 64, 128], [192, 255, 32]]], dtype=np.uint8)
    for g in (0.4, 0.5, 0.6, 0.7, 1.0):
        out = gamma_correction(uint8_img, g)
        assert out.dtype == np.uint8
        assert out.shape == uint8_img.shape
        assert np.all((out >= 0) & (out <= 255))

    # Identity at gamma=1.0
    assert np.array_equal(gamma_correction(uint8_img, 1.0), uint8_img)

    # Float [0, 1] consistency with uint8 [0, 255]
    float_img = uint8_img.astype(np.float32) / 255.0
    out_f = gamma_correction(float_img, 0.5)
    assert out_f.dtype == np.float32
    assert out_f.shape == float_img.shape
    assert np.all(np.isfinite(out_f))
    assert np.all((out_f >= 0.0) & (out_f <= 1.0))

    with pytest.raises(ValueError):
        validate_gamma(0.0)
    with pytest.raises(ValueError):
        validate_gamma(-0.5)
    with pytest.raises(ValueError):
        gamma_correction(uint8_img, float("nan"))

    exp_file = tmp_path / "gamma_exp.png"
    results = run_gamma_experiment(uint8_img.repeat(20, axis=0).repeat(20, axis=1), save_path=exp_file)
    assert set(results.keys()) == {0.4, 0.5, 0.6, 0.7, 1.0}
    assert exp_file.exists()


def test_dncnn_17_layers_shape_and_residual() -> None:
    model = DnCNN(in_channels=3, out_channels=3, num_filters=64, depth=17)
    assert model.count_conv_layers() == 17

    y = torch.rand(2, 3, 40, 40)
    model.eval()
    with torch.no_grad():
        r = model.predict_residual(y)
        x_hat = model(y)

    assert r.shape == y.shape
    assert x_hat.shape == y.shape
    assert torch.allclose(x_hat, y - r, atol=1e-6)
    assert torch.all(torch.isfinite(x_hat))


def test_preprocessing_paired_crop_and_augment() -> None:
    rng = np.random.default_rng(7)
    img_a = rng.uniform(0, 1, size=(60, 80, 3)).astype(np.float32)
    img_b = img_a.copy()

    crop_a, crop_b = paired_random_crop(img_a, img_b, crop_size=40, rng=rng)
    assert crop_a.shape == (40, 40, 3)
    assert np.array_equal(crop_a, crop_b)

    aug_a, aug_b = paired_geometric_augment(crop_a, crop_b, rng=rng)
    assert aug_a.shape == (40, 40, 3)
    assert np.array_equal(aug_a, aug_b)

    noisy, clean = simulate_lowlight_and_noise(crop_a, gamma_sim=0.5, sigma=25.0, rng=rng)
    assert noisy.shape == clean.shape == (40, 40, 3)
    assert np.all(np.isfinite(noisy))
    assert float(noisy.min()) >= 0.0 and float(noisy.max()) <= 1.0


def test_dataset_loading_and_leakage_free_split(tmp_path: Path) -> None:
    data_dir = _create_synthetic_lol_dir(tmp_path / "LOL", n_pairs=10, size=(64, 64))
    pairs = discover_lol_pairs(data_dir, verify_images=True)
    assert len(pairs) == 10

    splits = split_paired_dataset(
        pairs,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        splits_file=tmp_path / "splits.json",
    )
    train_ids = {p.pair_id for p in splits["train"]}
    val_ids = {p.pair_id for p in splits["val"]}
    test_ids = {p.pair_id for p in splits["test"]}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == 10

    train_ds = SyntheticLowLightDenoisingDataset(splits["train"], split="train", patch_size=40, patches_per_image=2)
    sample_train = train_ds[0]
    assert sample_train["input"].shape == (3, 40, 40)
    assert sample_train["target"].shape == (3, 40, 40)

    # Validation split must be deterministic across repeated accesses (no random augmentations)
    val_ds = SyntheticLowLightDenoisingDataset(splits["val"], split="val", fixed_gamma=0.5, fixed_sigma=25.0)
    v1 = val_ds[0]
    v2 = val_ds[0]
    assert torch.allclose(v1["input"], v2["input"])
    assert torch.allclose(v1["target"], v2["target"])

    lol_ds = LOLPairedEvaluationDataset(splits["test"])
    assert lol_ds[0]["low"].shape == (3, 64, 64)


def test_training_one_batch_validation_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    data_dir = _create_synthetic_lol_dir(tmp_path / "LOL", n_pairs=6, size=(48, 48))
    pairs = discover_lol_pairs(data_dir, verify_images=True)
    splits = split_paired_dataset(pairs, seed=42)

    train_ds = SyntheticLowLightDenoisingDataset(splits["train"], split="train", patch_size=40, patches_per_image=1)
    val_ds = SyntheticLowLightDenoisingDataset(splits["val"], split="val", fixed_gamma=0.5, fixed_sigma=25.0)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=2, shuffle=False)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=1, shuffle=False)

    cfg = load_config()
    cfg["paths"]["best_model_path"] = str(tmp_path / "checkpoints" / "dncnn_best.pth")
    cfg["paths"]["last_model_path"] = str(tmp_path / "checkpoints" / "dncnn_last.pth")
    cfg["paths"]["graphs_dir"] = str(tmp_path / "outputs" / "graphs")
    cfg["paths"]["evaluation_dir"] = str(tmp_path / "outputs" / "evaluation")
    cfg["training"]["epochs"] = 2

    model = DnCNN()
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    t_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, show_progress=False)
    v_loss = validate_one_epoch(model, val_loader, criterion, device, show_progress=False)
    assert np.isfinite(t_loss) and t_loss >= 0.0
    assert np.isfinite(v_loss) and v_loss >= 0.0

    # Full short training call + checkpoint verification
    trained_model, history, best_path = train_dncnn(
        cfg, train_loader, val_loader, base_dir=tmp_path, epochs_override=2, show_progress=False
    )
    assert best_path.exists()
    assert len(history["train_loss"]) == 2
    assert len(history["val_loss"]) == 2

    loaded_model, ckpt = load_checkpoint(best_path, device=device)
    assert ckpt["epoch"] in (1, 2)
    x = torch.rand(1, 3, 40, 40)
    trained_model.eval()
    loaded_model.eval()
    with torch.no_grad():
        assert torch.allclose(trained_model(x), loaded_model(x), atol=1e-6)


def test_psnr_ssim_and_scenario_evaluation(tmp_path: Path) -> None:
    ref = np.full((32, 32, 3), 0.5, dtype=np.float32)
    noisy = np.clip(ref + np.random.default_rng(0).normal(0, 0.05, ref.shape), 0.0, 1.0).astype(np.float32)

    assert calculate_psnr(ref, ref) == float("inf")
    assert np.isclose(calculate_ssim(ref, ref), 1.0, atol=1e-5)

    psnr_val = calculate_psnr(ref, noisy)
    ssim_val = calculate_ssim(ref, noisy)
    assert 15.0 < psnr_val < 40.0
    assert 0.0 < ssim_val < 1.0

    with pytest.raises(ValueError):
        calculate_psnr(ref, noisy[:16])

    data_dir = _create_synthetic_lol_dir(tmp_path / "LOL", n_pairs=4, size=(48, 48))
    pairs = discover_lol_pairs(data_dir, verify_images=True)

    cfg = load_config()
    cfg["paths"]["evaluation_dir"] = str(tmp_path / "outputs" / "evaluation")
    cfg["paths"]["graphs_dir"] = str(tmp_path / "outputs" / "graphs")
    cfg["paths"]["comparisons_dir"] = str(tmp_path / "outputs" / "comparisons")
    cfg["evaluation"]["max_visual_samples"] = 1

    model = DnCNN()
    res = evaluate_scenarios(model, pairs[:2], cfg, device=torch.device("cpu"), base_dir=tmp_path)
    assert set(res["summary_df"]["scenario"]) == {
        "E1: Noisy Input",
        "E2: Gamma Correction",
        "E3: DnCNN Only",
        "E4: Gamma + DnCNN",
    }
    assert len(res["gamma_summary_df"]) == 5
    assert res["files"]["summary_csv"].exists()
    assert res["files"]["e5_csv"].exists()
    assert len(res["files"]["comparisons"]) == 1


def test_single_image_inference_and_missing_checkpoint(tmp_path: Path) -> None:
    img = np.random.default_rng(9).integers(0, 255, size=(48, 48, 3), dtype=np.uint8)

    # Without checkpoint: enhancement_only works; denoising raises explicit error
    no_model_pipe = LowLightEnhancerDenoiser(checkpoint_path=tmp_path / "missing.pth", require_model=False)
    assert not no_model_pipe.model_loaded
    enh_res = no_model_pipe.process(img, gamma=0.5, mode="enhancement_only")
    assert enh_res.final_image.shape == img.shape

    with pytest.raises(RuntimeError):
        no_model_pipe.process(img, gamma=0.5, mode="enhancement_and_denoising")

    # Save checkpoint and test all 3 modes
    ckpt_path = tmp_path / "dncnn_best.pth"
    save_checkpoint(DnCNN(), ckpt_path, epoch=1, best_val_loss=0.01)

    pipe = LowLightEnhancerDenoiser(checkpoint_path=ckpt_path, require_model=True)
    for mode in ("enhancement_only", "denoising_only", "enhancement_and_denoising"):
        res = pipe.process(img, gamma=0.5, mode=mode)  # type: ignore[arg-type]
        assert res.final_image.shape == img.shape
        assert res.final_image.dtype == np.uint8
        assert res.inference_time_ms >= 0.0

    comp_path = tmp_path / "side_by_side.png"
    save_side_by_side_comparison({"Original": img, "Enhanced": res.final_image}, comp_path)
    assert comp_path.exists()


def test_streamlit_app_compiles_and_renders() -> None:
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parent.parent
    for rel_path in ("app/app.py", "app.py"):
        app_path = root / rel_path
        py_compile.compile(str(app_path), doraise=True)

        at = AppTest.from_file(str(app_path), default_timeout=20)
        at.run()
        assert not at.exception, f"{rel_path} raised exceptions: {at.exception}"
        assert len(at.radio) >= 1
        assert len(at.slider) >= 1


def test_multidomain_normal_light_training_and_eval(tmp_path: Path) -> None:
    data_dir = _create_synthetic_lol_dir(tmp_path / "LOL", n_pairs=14, size=(48, 48))
    pairs = discover_lol_pairs(data_dir, verify_images=True)
    splits = split_paired_dataset(pairs, seed=42)

    rng = np.random.default_rng(11)
    clean = np.full((40, 40, 3), 0.75, dtype=np.float32)
    real_noisy = add_realistic_sensor_noise(
        clean, sigma=15.0, shot_scale=0.02, correlated_noise_weight=0.4, rng=rng
    )
    jpeg_img = add_jpeg_compression_artifact(real_noisy, quality=75)
    assert real_noisy.shape == jpeg_img.shape == (40, 40, 3)
    assert float(jpeg_img.min()) >= 0.0 and float(jpeg_img.max()) <= 1.0

    # normal_light_prob=1.0 guarantees gamma=1.0 normal-light samples
    normal_ds = SyntheticLowLightDenoisingDataset(
        splits["train"],
        split="train",
        patch_size=40,
        patches_per_image=2,
        normal_light_prob=1.0,
        bright_exposure_range=(0.9, 1.2),
        realistic_noise_cfg={
            "enabled": True,
            "poisson_prob": 1.0,
            "correlated_noise_prob": 1.0,
            "jpeg_prob": 1.0,
        },
    )
    sample = normal_ds[0]
    assert np.isclose(float(sample["gamma"].item()), 1.0)
    assert sample["input"].shape == sample["target"].shape == (3, 40, 40)

    cfg = load_config()
    cfg["paths"]["evaluation_dir"] = str(tmp_path / "outputs" / "evaluation")
    from src.dataset import create_dataloaders
    from src.training import build_loss_from_config

    train_loader, val_loader, _ = create_dataloaders(cfg, splits, pin_memory=False)
    val_gammas = [float(b["gamma"].item()) for b in val_loader]
    assert 0.5 in val_gammas and 1.0 in val_gammas
    loss_fn = build_loss_from_config(cfg["training"])
    batch = next(iter(train_loader))
    assert float(loss_fn(batch["input"], batch["target"]).item()) >= 0.0

    res = evaluate_normal_light_denoising(DnCNN(), splits["test"], cfg, device=torch.device("cpu"), base_dir=tmp_path)
    assert res["csv_path"].exists()
    assert set(res["summary_df"]["condition"]) == {"Normal-Light Noisy Input", "Normal-Light DnCNN Only"}
