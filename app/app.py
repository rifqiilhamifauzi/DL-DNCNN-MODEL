"""Streamlit application: LOWLIGHT AI - Image Enhancement & Denoising."""

from __future__ import annotations

import io
import sys
from pathlib import Path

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
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --navy: #111820;
  --navy-2: #151d26;
  --panel: #1b222b;
  --gold: #d7b36b;
  --gold-bright: #f0d79c;
  --ivory: #eee9df;
  --muted: #b9b8b5;
  --line: rgba(215,179,107,.42);
}

html, body, [class*="css"] { font-family: 'Cormorant Garamond', Georgia, serif; }

.stApp {
  color: var(--ivory);
  background-color: var(--navy);
  background-image:
    radial-gradient(ellipse at 72% 83%, rgba(166,126,63,.17), transparent 26%),
    radial-gradient(ellipse at 18% 95%, rgba(166,126,63,.12), transparent 25%),
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1400 360'%3E%3Cg fill='none' stroke='%23c9a45e' stroke-opacity='.48' stroke-width='1'%3E%3Cpath d='M0 280 C220 90 330 330 560 250 S900 170 1400 40'/%3E%3Cpath d='M0 292 C220 102 330 342 560 262 S900 182 1400 52' stroke-opacity='.25'/%3E%3Cpath d='M0 304 C220 114 330 354 560 274 S900 194 1400 64' stroke-opacity='.2'/%3E%3Cpath d='M0 316 C220 126 330 366 560 286 S900 206 1400 76' stroke-opacity='.16'/%3E%3C/g%3E%3C/svg%3E");
  background-repeat: no-repeat;
  background-position: center bottom;
  background-size: 100% 48%, 100% 45%, 100% 43%;
}

[data-testid="stHeader"] { background: transparent; }

/* Main content: let Streamlit resize the available area when the sidebar toggles. */
section.main > div.block-container {
  width: 100% !important;
  max-width: 1600px !important;
  margin-left: auto !important;
  margin-right: auto !important;
  padding-top: 2.1rem;
  padding-bottom: 3rem;
  box-sizing: border-box;
}

/* Sidebar: fixed width only while expanded. When collapsed, release all
   width constraints so Streamlit can give the main canvas the full viewport. */
section[data-testid="stSidebar"][aria-expanded="true"],
section[data-testid="stSidebar"][aria-expanded="true"] > div,
section[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarContent"] {
  width: 390px !important;
  min-width: 390px !important;
  max-width: 390px !important;
  box-sizing: border-box !important;
}
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #171f28 0%, #111820 100%) !important;
  border-right: 0 !important;
}
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: transparent !important;
}
section[data-testid="stSidebar"][aria-expanded="true"] {
  flex: 0 0 390px !important;
}
section[data-testid="stSidebar"][aria-expanded="true"] > div { padding: 1.1rem 1.35rem 2rem; }
section[data-testid="stSidebar"][aria-expanded="true"] * { font-family: 'Cormorant Garamond', Georgia, serif; }

/* Explicitly avoid a leftover fixed-width sidebar in collapsed state. */
section[data-testid="stSidebar"][aria-expanded="false"] {
  width: 0 !important;
  min-width: 0 !important;
  max-width: 0 !important;
  flex: 0 0 0 !important;
  border-right: 0 !important;
}
section[data-testid="stSidebar"][aria-expanded="false"] > div {
  width: 0 !important;
  min-width: 0 !important;
  max-width: 0 !important;
  padding: 0 !important;
  overflow: hidden !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
.section-heading { color: var(--gold-bright) !important; font-weight: 600; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] label { color: var(--ivory); font-size: 1.05rem; }

.brand {
  display:flex; align-items:center; gap:15px;
  padding: 5px 0 22px; margin-bottom:20px;
  border-bottom:0 !important;
}
.brand-mark {
  width:58px; height:58px; flex:0 0 58px; border-radius:50%;
  border:1px solid var(--gold);
  display:grid; place-items:center;
  color:var(--gold-bright);
  font-family:Georgia,serif;
  font-size:30px;
  background:radial-gradient(circle,rgba(215,179,107,.17),transparent 70%);
  box-shadow:inset 0 0 18px rgba(215,179,107,.08);
}
.brand-mark::before { content:"✦"; }
.brand-title { color:var(--gold-bright); font-size:1.85rem; line-height:1; letter-spacing:.5px; }
.brand-subtitle { color:#e4ded2; font-size:1.05rem; margin-top:5px; }

.hero {
  text-align:center;
  padding:2.1rem .8rem 2.3rem;
  width:100%;
  max-width:1120px;
  margin-left:auto;
  margin-right:auto;
  box-sizing:border-box;
}
.hero-title {
  color:var(--gold-bright); font-size:clamp(3.4rem,5vw,4.6rem);
  line-height:1; font-weight:600; letter-spacing:1px; margin:0;
}
.hero-subtitle { color:#e8e8e9; font-size:clamp(1.8rem,2.6vw,2.45rem); line-height:1.2; margin-top:.35rem; }
.hero-rule { display:none !important; }
.hero-description { color:#e0dedb; font-size:1.45rem; line-height:1.35; max-width:940px; margin:auto; }
.section-heading { font-size:1.55rem; margin:1.1rem 0 .65rem; }

.status-pill-ok {
  display:block; padding:.45rem .7rem; border-radius:8px;
  background:rgba(22,112,83,.28); color:#8ce0bf;
  border:1px solid rgba(66,190,145,.38); font-size:1.03rem;
}
.status-pill-warn {
  display:block; padding:.45rem .7rem; border-radius:8px;
  background:rgba(145,91,32,.20); color:#f2ce8b;
  border:1px solid rgba(215,179,107,.4);
}
.telemetry-card {
  background:rgba(29,36,45,.88); border:1px solid var(--line);
  border-radius:9px; padding:.8rem 1rem; min-height:72px;
}
.telemetry-label { color:#c9c2b5; font-size:.82rem; margin-bottom:.2rem; }
.telemetry-value { color:var(--gold-bright); font-size:1.12rem; font-weight:600; }

div[data-testid="stFileUploader"] {
  background:rgba(27,34,43,.82);
  border:1.5px dashed var(--gold) !important;
  border-radius:13px; padding:1rem 1.15rem;
}
div[data-testid="stFileUploader"] section {
  border:0 !important; background:transparent !important; padding:0 !important;
}
/* Vertically center the upload button and the file-format/size text. */
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
  display:flex !important;
  align-items:center !important;
}
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] > div {
  align-items:center !important;
}
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] {
  display:flex !important;
  align-items:center !important;
  align-self:center !important;
  min-height:46px;
}
div[data-testid="stFileUploader"] button {
  background:linear-gradient(135deg,#e7c77f,#b98d45) !important;
  color:#ffffff !important; border:1px solid #f0d79c !important;
  border-radius:11px !important; min-height:46px;
  font-family:'Cormorant Garamond',Georgia,serif !important;
  font-size:1.15rem !important; font-weight:600 !important;
  gap:.45rem !important;
}
div[data-testid="stFileUploader"] button svg,
div[data-testid="stFileUploader"] button svg path {
  color:#ffffff !important; fill:none !important; stroke:#ffffff !important;
}
div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] [data-testid="stMarkdownContainer"],
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"],
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] * {
  color:#ffffff !important;
}
div[data-testid="stFileUploader"] button p,
div[data-testid="stFileUploader"] button span {
  color:#ffffff !important; line-height:1.15 !important;
}
div[data-testid="stFileUploader"] button svg { flex:0 0 auto; }

div.stButton > button {
  border:1px solid rgba(215,179,107,.65) !important;
  border-radius:9px !important; background:#292e34 !important;
  color:#f1e8d7 !important; font-family:'Cormorant Garamond',Georgia,serif !important;
  font-size:1.05rem !important; min-height:40px;
}
div.stButton > button:hover { border-color:var(--gold-bright) !important; color:var(--gold-bright) !important; }
div.stButton > button[kind="primary"] {
  background:linear-gradient(135deg,#e9c97f,#b98c43) !important;
  color:#17191d !important; border:0 !important; font-weight:700 !important;
}
div.stDownloadButton > button {
  background:linear-gradient(135deg,#e9c97f,#b98c43) !important;
  color:#17191d !important; border:0 !important; border-radius:9px !important;
}
div[data-testid="stAlert"] {
  background:rgba(91,76,52,.42) !important;
  border:1px solid rgba(215,179,107,.34) !important;
  border-radius:12px !important; color:#f0e7d7 !important;
}
div[data-testid="stAlert"] p { color:#f0e7d7 !important; font-size:1.12rem; }
.upload-note {
  background:rgba(91,76,52,.42); border:1px solid rgba(215,179,107,.34);
  border-radius:12px; padding:1.1rem 1.35rem; color:#f0e7d7;
  font-size:1.15rem; line-height:1.35; margin-top:1.2rem;
}
div[data-testid="stRadio"] label, div[data-testid="stCheckbox"] label { color:#eee9df !important; }
div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
  background:var(--gold-bright) !important; border-color:var(--gold-bright) !important;
}
div[data-testid="stSlider"] [data-baseweb="slider"] div[data-testid="stSliderTrack"] {
  background:var(--gold) !important;
}

/* Help / question-mark icons */
[data-testid="stTooltipIcon"],
[data-testid="stTooltipIcon"] *,
button[aria-label*="Help"],
button[aria-label*="help"],
button[title*="Help"],
button[title*="help"] {
  color:#ffffff !important;
}
[data-testid="stTooltipIcon"] svg,
[data-testid="stTooltipIcon"] svg *,
button[aria-label*="Help"] svg,
button[aria-label*="help"] svg,
button[title*="Help"] svg,
button[title*="help"] svg {
  color:#ffffff !important;
  fill:none !important;
  stroke:#ffffff !important;
}

/* Remove horizontal divider lines in the sidebar. */
section[data-testid="stSidebar"] hr { border:0 !important; opacity:0 !important; }
hr { border-color:var(--line) !important; }
.stCaption, [data-testid="stCaptionContainer"] { color:#c7c2b9 !important; }

/* Sidebar expand/collapse controls: white icon, gold outline.
   Position is left to Streamlit so it follows the sidebar state. */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] *,
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapsedControl"] * {
  color:#ffffff !important;
}
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg {
  color:#ffffff !important;
  fill:none !important;
  stroke:#ffffff !important;
}
[data-testid="stSidebarCollapsedControl"] button {
  color:#ffffff !important;
  background:#171f28 !important;
  border:1px solid #d7b36b !important;
  border-radius:8px !important;
  opacity:1 !important;
  box-shadow:0 2px 8px rgba(0,0,0,.25) !important;
}
[data-testid="stSidebarCollapsedControl"] button:hover {
  background:#292e34 !important;
  border-color:#f0d79c !important;
}

/* Preserve Streamlit's Material Symbols font so icon names render as icons. */
.material-symbols-rounded,
.material-symbols-outlined,
.material-icons,
.material-icons-outlined,
span[data-testid="stIconMaterial"],
[data-testid="stIconMaterial"] {
  font-family:"Material Symbols Rounded","Material Symbols Outlined",
              "Material Icons",sans-serif !important;
  font-weight:normal !important;
  font-style:normal !important;
  letter-spacing:normal !important;
  text-transform:none !important;
  white-space:nowrap !important;
  word-wrap:normal !important;
  direction:ltr !important;
  -webkit-font-feature-settings:"liga";
  -webkit-font-smoothing:antialiased;
}

/* Uploader text and icon */
div[data-testid="stFileUploader"],
div[data-testid="stFileUploader"] *,
div[data-testid="stFileUploaderDropzone"],
div[data-testid="stFileUploaderDropzone"] * {
  color:#ffffff !important;
}
div[data-testid="stFileUploader"] button {
  color:#ffffff !important;
}
div[data-testid="stFileUploader"] button span:not([data-testid="stIconMaterial"]),
div[data-testid="stFileUploader"] button p {
  color:#ffffff !important;
  font-family:'Cormorant Garamond',Georgia,serif !important;
  line-height:1.15 !important;
}
div[data-testid="stFileUploader"] button [data-testid="stIconMaterial"],
div[data-testid="stFileUploader"] button .material-symbols-rounded,
div[data-testid="stFileUploader"] button .material-icons {
  color:#ffffff !important;
  font-family:"Material Symbols Rounded","Material Icons",sans-serif !important;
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
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    default_ckpt = resolve_path(config["paths"]["best_model_path"], PROJECT_ROOT)
    pipeline = load_pipeline(str(default_ckpt))

    # Sidebar: brand and pipeline controls
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
                <div class="brand-mark"></div>
                <div>
                    <div class="brand-title">LOWLIGHT AI</div>
                    <div class="brand-subtitle">Image Enhancement &amp; Denoising</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-heading">Pipeline Configuration</div>', unsafe_allow_html=True)

        if pipeline.model_loaded:
            st.markdown(
                '<div class="status-pill-ok">✓ &nbsp; Model Ready: dncnn_best.pth</div>',
                unsafe_allow_html=True,
            )
            epoch_info = pipeline.checkpoint_meta.get("epoch", "-")
            val_loss = pipeline.checkpoint_meta.get("best_val_loss")
            val_str = f"{val_loss:.6f}" if isinstance(val_loss, (float, int)) else "-"
            st.caption(f"Device: `{pipeline.device}`  ·  Best Epoch: `{epoch_info}`  ·  Val MSE: `{val_str}`")
        else:
            st.markdown(
                '<div class="status-pill-warn">! &nbsp; Checkpoint Not Found</div>',
                unsafe_allow_html=True,
            )
            st.error(
                f"Model terlatih belum ditemukan di `{default_ckpt.relative_to(PROJECT_ROOT)}`. "
                "Mode Enhancement Only tetap dapat digunakan."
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
            help="Nilai gamma < 1.0 mencerahkan area gelap.",
        )

        st.divider()
        eval_mode = st.checkbox(
            "Dataset Evaluation Mode (Ground Truth Reference)",
            value=False,
            help="Aktifkan jika memiliki citra Ground Truth bersih yang sesuai untuk menghitung PSNR dan SSIM.",
        )

        gt_file = None
        if eval_mode:
            gt_file = st.file_uploader(
                "Upload Ground Truth Reference",
                type=["jpg", "jpeg", "png"],
                key="gt_uploader",
            )

    # Main hero
    st.markdown(
        """
        <div class="hero">
            <h1 class="hero-title">LOWLIGHT AI</h1>
            <div class="hero-subtitle">Image Enhancement &amp; Denoising</div>
            <p class="hero-description">
                Pipeline kombinasi Gamma Correction dan 17-layer DnCNN Residual Learning
                untuk peningkatan kecerahan dan pengurangan noise citra low-light.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Upload Low-Light Image (JPG, JPEG, PNG)</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Pilih gambar yang ingin diproses",
        type=["jpg", "jpeg", "png"],
        key="input_uploader",
        help="Format JPG, JPEG, atau PNG.",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.markdown(
            """
            <div class="upload-note">
                <strong>ⓘ</strong> &nbsp; Unggah gambar low-light berformat JPG, JPEG, atau PNG
                untuk memulai proses Gamma Correction dan DnCNN Denoising.
            </div>
            """,
            unsafe_allow_html=True,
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

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _render_telemetry_card("Resolution", f"{width} × {height} px")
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
            "✦  Process Image",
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
        st.markdown('<div class="section-heading">Original Image Preview</div>', unsafe_allow_html=True)
        st.image(orig_np, caption=f"Original Input ({width} × {height})", use_container_width=True)
        return

    st.success(
        f"Pemrosesan selesai | Mode: {mode_label} | "
        f"Waktu Inferensi: {last_result.inference_time_ms:.2f} ms | Device: {last_result.device}"
    )

    st.markdown('<div class="section-heading">Pipeline Stage Outputs</div>', unsafe_allow_html=True)
    if selected_mode == "enhancement_only":
        c1, c2 = st.columns(2)
        with c1:
            st.image(last_result.original, caption="1. Original Input", use_container_width=True)
        with c2:
            st.image(
                last_result.final_image,
                caption=f"2. Gamma Correction (gamma={gamma_value:.2f})",
                use_container_width=True,
            )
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

    st.markdown('<div class="section-heading">Before &amp; After Inspection</div>', unsafe_allow_html=True)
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
            st.image(last_result.original[y0:y0 + ch, x0:x0 + cw], caption="Before Crop", use_container_width=True)
        with zc2:
            st.image(last_result.final_image[y0:y0 + ch, x0:x0 + cw], caption="After Crop", use_container_width=True)

    st.markdown('<div class="section-heading">Quantitative Evaluation (PSNR &amp; SSIM)</div>', unsafe_allow_html=True)
    if eval_mode and gt_file is not None:
        try:
            gt_np = np.asarray(Image.open(gt_file).convert("RGB"), dtype=np.uint8)
            if gt_np.shape != last_result.final_image.shape:
                st.error(
                    f"Ukuran Ground Truth {gt_np.shape[:2]} tidak cocok "
                    f"dengan gambar input {last_result.final_image.shape[:2]}."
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
