# LOWLIGHT ENHANCEMENT AND DENOISING SYSTEM

Sistem peningkatan kualitas citra *low-light* berbasis **Gamma Correction** dan **17-Layer DnCNN (Deep Convolutional Neural Network)** dengan *residual learning* menggunakan **PyTorch**.

---

## Arsitektur & Konsep Utama

Pipeline pemrosesan utama mengikuti urutan berikut:

```text
Input Image -> Preprocessing -> Gamma Correction -> DnCNN Denoising -> Enhanced Image -> Evaluation
```

1. **Gamma Correction** (`src/gamma_correction.py`)
   Meningkatkan kecerahan area gelap menggunakan transformasi intensitas piksel:
   $$I_{out} = 255 \times \left(\frac{I_{in}}{255}\right)^\gamma$$
   Nilai gamma yang diuji pada eksperimen: `0.4`, `0.5`, `0.6`, `0.7`, dan `1.0`.

2. **DnCNN 17-Layer Residual Learning** (`src/dncnn.py`)
   - **Layer 1**: `Conv2d(3 -> 64, 3x3, padding=1)` + `ReLU`
   - **Layer 2 - 16**: `Conv2d(64 -> 64, 3x3, padding=1)` + `BatchNorm2d(momentum=0.1)` + `ReLU`
   - **Layer 17**: `Conv2d(64 -> 3, 3x3, padding=1)`
   - **Total Parameter Trainable**: `558,400`
   - **Residual Reconstruction**:
     $$\hat{x} = y - \mathcal{R}(y)$$
     dengan $y$ adalah citra hasil Gamma Correction, $\mathcal{R}(y)$ adalah estimasi *noise residual* dari DnCNN, dan $\hat{x}$ adalah citra hasil *denoising*.

---

## Struktur Proyek

```text
DnCNN-LowLight2/
├── app/
│   └── app.py                              # Aplikasi Streamlit utama: LOWLIGHT AI
├── app.py                                  # Root entrypoint wrapper (memanggil app/app.py)
├── checkpoints/
│   ├── .gitkeep
│   └── dncnn_best.pth                      # Model DnCNN terbaik hasil training
├── configs/
│   └── config.yaml                         # Konfigurasi dataset, noise, model, & training
├── notebooks/
│   └── lowlight_dncnn_experiment.ipynb     # Notebook eksperimen Google Colab (4 fase)
├── outputs/
│   ├── comparisons/                        # Visualisasi side-by-side & zoom detail
│   ├── enhanced/                           # Hasil enhancement individual
│   ├── evaluation/
│   │   ├── training_history.csv            # Log loss & learning rate per epoch
│   │   └── training_history.json
│   └── graphs/
│       ├── training_loss.png               # Kurva Training Loss (MSE)
│       ├── validation_loss.png             # Kurva Validation Loss (MSE)
│       ├── loss_comparison.png             # Perbandingan Training vs Validation Loss
│       └── dncnn_training_validation_loss.png
├── src/
│   ├── __init__.py
│   ├── dataset.py                          # Download LOL, split 70/15/15, PyTorch Dataset
│   ├── denoising.py                        # Pipeline inferensi & visualisasi perbandingan
│   ├── dncnn.py                            # Arsitektur DnCNN 17 layer & checkpoint utils
│   ├── gamma_correction.py                 # Modul Gamma Correction & eksperimen gamma
│   ├── metrics.py                          # PSNR, SSIM, evaluasi skenario E1-E5
│   ├── preprocessing.py                    # Crop 40x40, augmentasi, simulasi low-light & noise
│   └── training.py                         # Loop training, validasi, scheduler, early stopping
├── tests/
│   └── test_pipeline.py                    # Unit & integration tests (pytest)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Alur Metodologi (Data Understanding -> Data Preparation -> Modeling -> Evaluation)

Seluruh proyek dan notebook (`notebooks/lowlight_dncnn_experiment.ipynb`) disusun mengikuti alur 4 tahap berikut:

| Tahap | Cakupan Implementasi | Modul Terkait |
| :--- | :--- | :--- |
| **1. Data Understanding** | Unduh & ekstrak LOL dataset, verifikasi pasangan `low`/`high`, inspeksi resolusi, kanal RGB, statistik intensitas piksel, dan histogram kecerahan. | `src/dataset.py`, `src/preprocessing.py` |
| **2. Data Preparation** | Pembagian bebas kebocoran (`70%` train / `15%` val / `15%` test), *random crop* `40x40`, augmentasi geometris identik, simulasi *low-light* + noise Gaussian multi-sigma, serta eksperimen Gamma Correction (`0.4, 0.5, 0.6, 0.7, 1.0`). | `src/dataset.py`, `src/preprocessing.py`, `src/gamma_correction.py` |
| **3. Modeling** | Arsitektur **17-Layer DnCNN** dengan *residual learning* ($\hat{x} = y - \mathcal{R}(y)$), uji dimensi & identitas residual, training (MSE Loss, Adam `lr=0.001`, `ReduceLROnPlateau`, Early Stopping), dan validasi. | `src/dncnn.py`, `src/training.py` |
| **4. Evaluation** | Evaluasi kuantitatif **PSNR & SSIM** pada 5 skenario (**E1-E5**), evaluasi tambahan pasangan LOL asli beserta analisis keterbatasan, visualisasi *side-by-side* + *zoomed detail*, ekspor CSV/grafik, dan deployment UI Streamlit. | `src/metrics.py`, `src/denoising.py`, `app/app.py` |

---

## Metodologi Dataset & Pelatihan

Dataset utama menggunakan **LOL (Low-Light Image Enhancement Dataset)**:
- Referensi: https://daooshee.github.io/BMVC2018website/
- Pembagian dataset dilakukan berdasarkan **pasangan/scene** (`70%` training, `15%` validation, `15%` testing) untuk mencegah *data leakage*.

### Controlled Synthetic Denoising Pipeline
Karena pasangan *low-light* dan *normal-light* pada dataset LOL memiliki perbedaan *exposure* dan karakteristik sensor kamera, pelatihan DnCNN menggunakan pipeline sintetis yang terkontrol (`configs/config.yaml`):
1. Mengambil citra *normal-light* bersih sebagai *ground truth*.
2. Mengaplikasikan *random crop* `40x40` dan augmentasi geometris identik (flip horizontal, flip vertikal, rotasi 90/180/270 derajat) **khusus data training**.
3. Mensimulasikan kondisi *low-light* (`lowlight_mode: inverse_gamma`, `lowlight_scale_range: [1.00, 1.00]`) dan menambahkan *noise* Gaussian multi-sigma (`5.0, 10.0, 15.0, 25.0, 35.0`).
4. Menerapkan Gamma Correction (`train_gammas: [0.4, 0.5, 0.6, 0.7]`) pada citra *noisy* tersebut.
5. Melatih DnCNN untuk merekonstruksi citra bersih dari citra *gamma-corrected noisy* (`MSE Loss`, optimizer `Adam`, `lr=0.001`, `batch_size=32`, `ReduceLROnPlateau`, `EarlyStopping`).

Evaluasi tambahan pada pasangan asli LOL (`low` vs `high`) juga disediakan pada `src/metrics.py` disertai catatan keterbatasan perbedaan *exposure*.

---

## Hasil Eksperimen & Verifikasi Saat Ini

### 1. Hasil Training Model (`checkpoints/dncnn_best.pth` & `outputs/evaluation/training_history.csv`)
- **Model Tersimpan**: `checkpoints/dncnn_best.pth` (`558,400` parameter, `BatchNorm2d(momentum=0.1)`).
- **Checkpoint Terbaik (`dncnn_best.pth`)**:
  - Epoch awal (Epoch 1): `train_loss = 0.026114`, `val_loss = 0.016310` (`lr = 0.001`)
  - Epoch terbaik (Epoch 47): `train_loss = 0.001137`, **`best_val_loss = 0.001224`** (`lr = 0.00025`)
  - Uji stabilitas kanal warna dalam `model.eval()` pada masukan abu-abu netral `0.25`: `[0.2479, 0.2491, 0.2521]` (stabil tanpa pergeseran warna).
- **Log Training (`outputs/evaluation/training_history.csv`, 49 epoch)**:
  - Epoch 1: `train_loss = 0.025423`, `val_loss = 0.016402`, `lr = 0.001`
  - Epoch 49: `train_loss = 0.001084`, `val_loss = 0.001191`, `lr = 0.00025`
  - Kurva Training vs Validation Loss tersedia pada [`outputs/graphs/loss_comparison.png`](outputs/graphs/loss_comparison.png):

![Training vs Validation Loss Comparison](outputs/graphs/loss_comparison.png)

### 2. Status Evaluasi Kuantitatif (PSNR & SSIM Skenario E1 - E5)
Pipeline evaluasi (`evaluate_scenarios` dan `evaluate_lol_paired` di `src/metrics.py`) siap dijalankan pada Phase 4 notebook (`notebooks/lowlight_dncnn_experiment.ipynb`). Pada direktori lokal saat ini, file hasil evaluasi kuantitatif (`scenario_evaluation_summary.csv`, `gamma_ablation_e5.csv`, `per_image_metrics.csv`, serta visualisasi `outputs/comparisons/`) belum diekspor ke lokal dan akan terisi otomatis setelah Phase 4 notebook dijalankan atau disalin dari Google Drive.

### 3. Hasil Unit & Integration Testing (`tests/test_pipeline.py`)
Seluruh 8 pengujian pada `tests/test_pipeline.py` lulus (`8 passed`):
- Validasi Gamma Correction & rentang nilai piksel (`0.4, 0.5, 0.6, 0.7, 1.0`).
- Verifikasi arsitektur DnCNN 17 layer, kesamaan dimensi input-output, dan identitas residual `x_hat = y - R(y)`.
- Verifikasi *paired random crop* `40x40`, augmentasi geometris identik, serta deterministik validation/test loader.
- Verifikasi pembagian dataset bebas kebocoran (`70/15/15`).
- Verifikasi training loop, validation loop, serta simpan/muat checkpoint.
- Verifikasi kalkulasi PSNR/SSIM dan ekspor skenario E1–E5 pada data uji sintetis.
- Verifikasi inferensi satu gambar (`enhancement_only`, `denoising_only`, `enhancement_and_denoising`) serta penanganan checkpoint hilang.
- Verifikasi kompilasi dan render aplikasi Streamlit (`app/app.py` dan `app.py`) via `AppTest`.

---

## Instalasi Lokal

1. Buat dan aktifkan virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

2. Pasang seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```

---

## Cara Penggunaan

### 1. Menjalankan Eksperimen di Google Colab (Direkomendasikan untuk Training GPU)
1. Unggah proyek ke Google Drive pada folder `MyDrive/LOWLIGHT-ENHANCEMENT/`.
2. Buka `notebooks/lowlight_dncnn_experiment.ipynb` di Google Colab dengan runtime **GPU**.
3. Jalankan seluruh cell secara berurutan dari Phase 1 sampai Phase 4.
4. Dataset, checkpoint terbaik (`checkpoints/dncnn_best.pth`), tabel CSV, dan grafik evaluasi akan tersimpan otomatis di Google Drive.

### 2. Training via CLI Lokal
```bash
python -m src.training --config configs/config.yaml
```
Untuk melanjutkan training dari checkpoint terakhir (`checkpoints/dncnn_last.pth`):
```bash
python -m src.training --config configs/config.yaml --resume
```

### 3. Menjalankan Aplikasi Streamlit
Pastikan model hasil training tersedia di `checkpoints/dncnn_best.pth` untuk mengaktifkan mode *Denoising Only* dan *Enhancement + Denoising* (mode *Enhancement Only* tetap dapat dijalankan langsung tanpa checkpoint):
```bash
streamlit run app.py
# atau
streamlit run app/app.py
```

### 4. Menjalankan Pengujian (Unit & Integration Tests)
```bash
pytest tests/test_pipeline.py -v
```

---

## Skenario Evaluasi Kuantitatif (PSNR & SSIM)

Modul `src/metrics.py` mengevaluasi lima skenario pada himpunan *testing* terhadap *ground truth* yang sesuai:
- **E1**: Noisy Input
- **E2**: Gamma Correction
- **E3**: DnCNN tanpa Gamma Correction
- **E4**: Gamma Correction + DnCNN
- **E5**: Gamma Correction + DnCNN dengan variasi nilai gamma (`0.4, 0.5, 0.6, 0.7, 1.0`)

Target file ekspor evaluasi:
- `outputs/evaluation/scenario_evaluation_summary.csv`
- `outputs/evaluation/gamma_ablation_e5.csv`
- `outputs/evaluation/per_image_metrics.csv`
- `outputs/graphs/scenario_psnr_ssim_comparison.png`
- `outputs/graphs/gamma_ablation_e5.png`
- `outputs/comparisons/`
