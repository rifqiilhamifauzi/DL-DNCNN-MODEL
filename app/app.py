"""Streamlit application: LOWLIGHT AI - Image Enhancement & Denoising."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image

# Ensure repository root is importable regardless of launch directory
_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE if (_HERE / "configs" / "config.yaml").exists() else _HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.denoising import LowLightEnhancerDenoiser, PipelineMode
from src.metrics import calculate_psnr, calculate_ssim
from src.preprocessing import load_config, resolve_path


CUSTOM_CSS = """
<style>
    :root {
        --bg-canvas: #0e131a;
        --bg-surface: #161d27;
        --bg-elevated: #1e2734;
        --border-subtle: #2b3748;
        --text-primary: #f1f5f9;
        --text-secondary: #cbd5e1;
        --accent-amber: #f59e0b;
        --accent-amber-hover: #d97706;
    }

    .stApp {
        background-color: var(--bg-canvas);
        color: var(--text-primary);
    }

    section[data-testid="stSidebar"] {
        background-color: var(--bg-surface);
        border-right: 1px solid var(--border-subtle);
    }

    .app-header {
        padding: 1.1rem 1.4rem;
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        margin-bottom: 1.25rem;
    }

    .app-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }

    .app-subtitle {
        font-size: 0.94rem;
        color: var(--text-secondary);
        margin: 0;
    }

    .telemetry-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }

    .telemetry-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }

    .telemetry-value {
        font-size: 1.05rem;
        font-weight: 600;
        color: var(--text-primary);
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    .status-pill-ok {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: rgba(16, 185, 129, 0.16);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .status-pill-warn {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: rgba(245, 158, 11, 0.16);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.38);
    }

    div.stButton > button[kind="primary"] {
        background-color: var(--accent-amber);
        color: #0b0f14;
        font-weight: 700;
        border: none;
        min-height: 44px;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: var(--accent-amber-hover);
        color: #0b0f14;
    }

    div.stDownloadButton > button {
        min-height: 44px;
        border: 1px solid var(--border-subtle);
    }
</style>
"""


@st.cache_resource(show_spinner=False)
def load_pipeline(checkpoint_str: str) -> LowLightEnhancerDenoiser:
    """Load and cache the enhancement/denoising pipeline."""
    ckpt_path = Path(checkpoint_str)
    return LowLightEnhancerDenoiser(checkpoint_path=ckpt_path, require_model=False)


def _image_to_png_bytes(img_uint8: np.ndarray) -> bytes:
    """Encode an RGB uint8 NumPy array to PNG bytes for download."""
    buf = io.BytesIO()
    Image.fromarray(img_uint8).save(buf, format="PNG")
    return buf.getvalue()


def _render_telemetry_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="telemetry-card">
            <div class="telemetry-label">{label}</div>
            <div class="telemetry-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="LOWLIGHT AI - Image Enhancement & Denoising",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    default_ckpt = resolve_path(config["paths"]["best_model_path"], PROJECT_ROOT)
    pipeline = load_pipeline(str(default_ckpt))

    st.markdown(
        """
        <div class="app-header">
            <div class="app-title">LOWLIGHT AI - Image Enhancement &amp; Denoising</div>
            <p class="app-subtitle">
                Pipeline kombinasi Gamma Correction dan 17-layer DnCNN Residual Learning untuk peningkatan kecerahan dan pengurangan noise citra low-light.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Controls
    with st.sidebar:
        st.subheader("Pipeline Configuration")

        if pipeline.model_loaded:
            st.markdown('<span class="status-pill-ok">Model Ready: dncnn_best.pth</span>', unsafe_allow_html=True)
            epoch_info = pipeline.checkpoint_meta.get("epoch", "-")
            val_loss = pipeline.checkpoint_meta.get("best_val_loss")
            val_str = f"{val_loss:.6f}" if isinstance(val_loss, float) else "-"
            st.caption(f"Device: `{pipeline.device}` | Best Epoch: `{epoch_info}` | Val MSE: `{val_str}`")
        else:
            st.markdown('<span class="status-pill-warn">Checkpoint Not Found</span>', unsafe_allow_html=True)
            st.error(
                f"Model terlatih belum ditemukan di `{default_ckpt.relative_to(PROJECT_ROOT)}`. "
                "Jalankan notebook/training pipeline terlebih dahulu untuk menghasilkan `dncnn_best.pth`. "
                "Mode `Enhancement Only` tetap dapat digunakan."
            )

        st.divider()

        mode_label = st.radio(
            "Processing Mode",
            options=[
                "Enhancement + Denoising",
                "Enhancement Only",
                "Denoising Only",
            ],
            index=0,
            help="Enhancement + Denoising menjalankan Gamma Correction terlebih dahulu, kemudian DnCNN.",
        )

        mode_map: dict[str, PipelineMode] = {
            "Enhancement Only": "enhancement_only",
            "Denoising Only": "denoising_only",
            "Enhancement + Denoising": "enhancement_and_denoising",
        }
        selected_mode = mode_map[mode_label]

        if "gamma_slider" not in st.session_state:
            st.session_state["gamma_slider"] = float(config["gamma_correction"].get("default_gamma", 0.5))

        st.markdown("**Gamma Preset**")
        preset_row_1 = st.columns(3)
        for col, preset_val in zip(preset_row_1, [0.4, 0.5, 0.6]):
            if col.button(f"{preset_val:.1f}", key=f"preset_{preset_val}", use_container_width=True):
                st.session_state["gamma_slider"] = preset_val
        preset_row_2 = st.columns(2)
        for col, preset_val in zip(preset_row_2, [0.7, 1.0]):
            if col.button(f"{preset_val:.1f}", key=f"preset_{preset_val}", use_container_width=True):
                st.session_state["gamma_slider"] = preset_val

        gamma_value = st.slider(
            "Gamma Value",
            min_value=0.10,
            max_value=2.00,
            step=0.05,
            key="gamma_slider",
            disabled=(selected_mode == "denoising_only"),
            help="Nilai gamma < 1.0 mencerahkan area gelap sesuai rumus I_out = 255 * (I_in / 255)^gamma.",
        )

        st.divider()
        eval_mode = st.checkbox(
            "Dataset Evaluation Mode (Ground Truth Reference)",
            value=False,
            help="Aktifkan hanya jika Anda memiliki citra Ground Truth bersih yang sesuai untuk menghitung PSNR & SSIM objektif.",
        )

        gt_file = None
        if eval_mode:
            gt_file = st.file_uploader(
                "Upload Ground Truth Reference",
                type=["jpg", "jpeg", "png"],
                key="gt_uploader",
            )

    # Main Input Section
    uploaded_file = st.file_uploader(
        "Upload Low-Light Image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="input_uploader",
    )

    if uploaded_file is None:
        st.info(
            "Unggah gambar low-light berformat JPG, JPEG, atau PNG untuk memulai proses Gamma Correction dan DnCNN Denoising."
        )
        return

    try:
        pil_img = Image.open(uploaded_file).convert("RGB")
        orig_np = np.asarray(pil_img, dtype=np.uint8)
    except Exception as exc:
        st.error(f"Gagal membaca gambar yang diunggah: {exc}")
        return

    height, width = orig_np.shape[:2]
    channels = orig_np.shape[2] if orig_np.ndim == 3 else 1
    file_kb = len(uploaded_file.getvalue()) / 1024.0

    # Metadata Strip
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _render_telemetry_card("Resolution", f"{width} x {height} px")
    with m2:
        _render_telemetry_card("Channels", f"{channels} (RGB)")
    with m3:
        _render_telemetry_card("File Size", f"{file_kb:.1f} KB")
    with m4:
        _render_telemetry_card("Active Gamma", f"{gamma_value:.2f}" if selected_mode != "denoising_only" else "N/A")

    st.write("")

    requires_dncnn = selected_mode in ("denoising_only", "enhancement_and_denoising")
    can_process = (not requires_dncnn) or pipeline.model_loaded

    action_col, status_col = st.columns([1, 2])
    with action_col:
        process_clicked = st.button(
            "Process Image",
            type="primary",
            disabled=not can_process,
            use_container_width=True,
        )
    with status_col:
        if not can_process:
            st.warning(
                "Mode ini memerlukan model `checkpoints/dncnn_best.pth`. "
                "Pilih mode `Enhancement Only` atau latih model terlebih dahulu."
            )

    # Track file identity so stale results do not stay attached to a new upload
    file_signature = f"{uploaded_file.name}_{len(uploaded_file.getvalue())}_{selected_mode}_{gamma_value:.2f}"
    if process_clicked:
        with st.spinner("Menjalankan pemrosesan citra..."):
            try:
                result = pipeline.process(orig_np, gamma=gamma_value, mode=selected_mode)
                st.session_state["last_result"] = result
                st.session_state["last_signature"] = file_signature
            except Exception as exc:
                st.error(f"Terjadi kesalahan saat memproses gambar: {exc}")
                return

    last_result = st.session_state.get("last_result")
    has_current_result = last_result is not None and st.session_state.get("last_signature") == file_signature

    if not has_current_result:
        st.subheader("Original Image Preview")
        st.image(orig_np, caption=f"Original Input ({width} x {height})", use_container_width=True)
        return

    # Show telemetry after processing
    st.success(
        f"Pemrosesan selesai | Mode: {mode_label} | Waktu Inferensi: {last_result.inference_time_ms:.2f} ms | Device: {last_result.device}"
    )

    # Stage Previews
    st.subheader("Pipeline Stage Outputs")
    if selected_mode == "enhancement_only":
        c1, c2 = st.columns(2)
        with c1:
            st.image(last_result.original, caption="1. Original Input", use_container_width=True)
        with c2:
            st.image(last_result.final_image, caption=f"2. Gamma Correction (gamma={gamma_value:.2f})", use_container_width=True)

    elif selected_mode == "denoising_only":
        c1, c2 = st.columns(2)
        with c1:
            st.image(last_result.original, caption="1. Original Input", use_container_width=True)
        with c2:
            st.image(last_result.final_image, caption="2. DnCNN Output (Denoising Only)", use_container_width=True)

    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(last_result.original, caption="1. Original Input", use_container_width=True)
        with c2:
            st.image(
                last_result.gamma_corrected,
                caption=f"2. Gamma Correction (gamma={gamma_value:.2f})",
                use_container_width=True,
            )
        with c3:
            st.image(last_result.final_image, caption="3. Final Output (Gamma + DnCNN)", use_container_width=True)

    # Before & After + Zoom Detail Inspector
    st.subheader("Before & After Inspection")
    b_col, a_col = st.columns(2)
    with b_col:
        st.image(last_result.original, caption="Before (Original)", use_container_width=True)
    with a_col:
        st.image(last_result.final_image, caption=f"After ({mode_label})", use_container_width=True)

    with st.expander("Zoomed Crop Inspector (Noise & Detail Verification)", expanded=False):
        zx = st.slider("Horizontal Crop Center (%)", min_value=15, max_value=85, value=50)
        zy = st.slider("Vertical Crop Center (%)", min_value=15, max_value=85, value=50)
        crop_frac = 0.25
        cw = max(32, int(width * crop_frac))
        ch = max(32, int(height * crop_frac))
        cx = int(width * (zx / 100.0))
        cy = int(height * (zy / 100.0))
        x0 = max(0, min(width - cw, cx - cw // 2))
        y0 = max(0, min(height - ch, cy - ch // 2))

        zc1, zc2 = st.columns(2)
        with zc1:
            st.image(last_result.original[y0 : y0 + ch, x0 : x0 + cw], caption="Before Crop", use_container_width=True)
        with zc2:
            st.image(last_result.final_image[y0 : y0 + ch, x0 : x0 + cw], caption="After Crop", use_container_width=True)

    # Quantitative Evaluation Notice
    st.subheader("Quantitative Evaluation (PSNR & SSIM)")
    if eval_mode and gt_file is not None:
        try:
            gt_np = np.asarray(Image.open(gt_file).convert("RGB"), dtype=np.uint8)
            if gt_np.shape != last_result.final_image.shape:
                st.error(
                    f"Ukuran Ground Truth {gt_np.shape[:2]} tidak cocok dengan gambar input {last_result.final_image.shape[:2]}."
                )
            else:
                psnr_in = calculate_psnr(gt_np, last_result.original)
                ssim_in = calculate_ssim(gt_np, last_result.original)
                psnr_out = calculate_psnr(gt_np, last_result.final_image)
                ssim_out = calculate_ssim(gt_np, last_result.final_image)

                qc1, qc2, qc3, qc4 = st.columns(4)
                with qc1:
                    _render_telemetry_card("Input PSNR", f"{psnr_in:.2f} dB")
                with qc2:
                    _render_telemetry_card("Input SSIM", f"{ssim_in:.4f}")
                with qc3:
                    _render_telemetry_card("Output PSNR", f"{psnr_out:.2f} dB")
                with qc4:
                    _render_telemetry_card("Output SSIM", f"{ssim_out:.4f}")
        except Exception as exc:
            st.error(f"Gagal mengevaluasi metrik terhadap Ground Truth: {exc}")
    elif eval_mode and gt_file is None:
        st.info("Unggah gambar Ground Truth yang sesuai pada sidebar untuk menghitung PSNR dan SSIM objektif.")
    else:
        st.caption(
            "Metrik objektif PSNR dan SSIM tidak ditampilkan untuk unggahan foto bebas tanpa Ground Truth referensi."
        )

    # Download Final Result
    st.write("")
    stem = Path(uploaded_file.name).stem
    png_bytes = _image_to_png_bytes(last_result.final_image)
    st.download_button(
        label="Download Enhanced Image (PNG)",
        data=png_bytes,
        file_name=f"{stem}_{selected_mode}_g{gamma_value:.2f}.png",
        mime="image/png",
        use_container_width=False,
    )


if __name__ == "__main__":
    main()
