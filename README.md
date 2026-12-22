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
│   └── dncnn_best.pth                      # Model DnCNN terbaik (Epoch 55)
├── configs/
│   └── config.yaml                         # Konfigurasi dataset, noise, model, & training
├── notebooks/
│   └── lowlight_dncnn_experiment.ipynb     # Notebook eksperimen Google Colab (4 tahap)
├── outputs/
│   ├── comparisons/                        # 14 gambar perbandingan side-by-side & zoom detail
│   ├── enhanced/                           # Hasil enhancement individual
│   ├── evaluation/
│   │   ├── training_history.csv            # Log loss & learning rate (60 epoch)
│   │   ├── training_history.json
│   │   ├── scenario_evaluation_summary.csv # Ringkasan PSNR & SSIM skenario E1-E4
│   │   ├── gamma_ablation_e5.csv           # Ablasi gamma E5 (0.4, 0.5, 0.6, 0.7, 1.0)
│   │   ├── per_image_metrics.csv           # Metrik per citra uji (75 x 4 baris)
│   │   └── lol_real_paired_evaluation.csv  # Evaluasi tambahan 75 pasang LOL asli
│   └── graphs/
│       ├── training_loss.png               # Kurva Training Loss
│       ├── validation_loss.png             # Kurva Validation Loss
│       ├── loss_comparison.png             # Perbandingan Training vs Validation Loss
│       ├── training_validation_loss.png    # Grafik loss dengan penanda epoch terbaik
│       ├── learning_rate_schedule.png      # Grafik perubahan learning rate
│       ├── scenario_psnr_ssim_comparison.png # Grafik batang PSNR & SSIM E1-E4
│       └── gamma_ablation_e5.png           # Grafik PSNR & SSIM ablasi gamma E5
├── src/
│   ├── __init__.py
│   ├── dataset.py                          # Download LOL, split 70/15/15, PyTorch Dataset
│   ├── denoising.py                        # Pipeline inferensi & visualisasi perbandingan
│   ├── dncnn.py                            # Arsitektur DnCNN 17 layer & checkpoint utils
│   ├── gamma_correction.py                 # Modul Gamma Correction & eksperimen gamma
│   ├── metrics.py                          # PSNR, SSIM, evaluasi skenario E1-E5
│   ├── preprocessing.py                    # Crop 40x40, augmentasi, simulasi low-light & noise
│   └── training.py                         # Training loop, loss MSE+L1, scheduler, early stopping
├── tests/
│   └── test_pipeline.py                    # 9 unit & integration tests (pytest)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Alur Metodologi (Data Understanding -> Data Preparation -> Modeling -> Evaluation)

Seluruh proyek dan notebook (`notebooks/lowlight_dncnn_experiment.ipynb`) disusun mengikuti alur 4 tahap berikut:

| Tahap | Cakupan Implementasi | Modul Terkait |
| :--- | :--- | :--- |
| **1. Data Understanding** | Unduh & ekstrak LOL dataset (`500` pasang, `400x600`), verifikasi pasangan `low`/`high`, inspeksi resolusi, kanal RGB, statistik intensitas piksel, dan histogram kecerahan. | `src/dataset.py`, `src/preprocessing.py` |
| **2. Data Preparation** | Pembagian bebas kebocoran (`350` train / `75` val / `75` test), *random crop* `40x40` (`24` patch/citra), augmentasi geometris identik, simulasi multi-domain (*low-light* + *normal-light* `35%`) dengan noise Gaussian & sensor realistis, serta eksperimen Gamma Correction (`0.4, 0.5, 0.6, 0.7, 1.0`). | `src/dataset.py`, `src/preprocessing.py`, `src/gamma_correction.py` |
| **3. Modeling** | Arsitektur **17-Layer DnCNN** dengan *residual learning* ($\hat{x} = y - \mathcal{R}(y)$), uji dimensi & identitas residual, training (`60 epoch`, loss `MSE + 0.05 * L1`, Adam `lr=0.001`, `ReduceLROnPlateau`, Early Stopping), dan validasi. | `src/dncnn.py`, `src/training.py` |
| **4. Evaluation** | Evaluasi kuantitatif **PSNR & SSIM** pada 5 skenario (**E1-E5**), evaluasi tambahan `75` pasang LOL asli beserta analisis keterbatasan, visualisasi *side-by-side* + *zoomed detail*, ekspor CSV/grafik, dan aplikasi Streamlit. | `src/metrics.py`, `src/denoising.py`, `app/app.py` |

---

## Metodologi Dataset & Pelatihan

Dataset utama menggunakan **LOL (Low-Light Image Enhancement Dataset)**:
- Referensi: https://daooshee.github.io/BMVC2018website/
- Pembagian dataset dilakukan berdasarkan **pasangan/scene** (`70%` training = `350`, `15%` validation = `75`, `15%` testing = `75`) untuk mencegah *data leakage*.

### Controlled Multi-Domain Synthetic Denoising Pipeline
Pelatihan DnCNN menggunakan konfigurasi pada `configs/config.yaml`:
1. Mengambil citra *normal-light* bersih sebagai *ground truth*.
2. Mengaplikasikan *random crop* `40x40` (`24` patch per citra) dan augmentasi geometris identik (flip horizontal, flip vertikal, rotasi 90/180/270 derajat) **khusus data training**.
3. Mensimulasikan kondisi *low-light* (`train_gammas: [0.4, 0.5, 0.6, 0.7]`) serta kondisi pencahayaan normal (`normal_light_prob: 0.35`, `gamma = 1.0`, `bright_exposure_range: [0.80, 1.35]`).
4. Menambahkan *noise* Gaussian multi-sigma (`0.0, 5.0, 10.0, 15.0, 25.0, 35.0`) serta simulasi derau sensor realistis (Poisson shot noise, derau berkorelasi spasial, dan artefak kompresi JPEG).
5. Menerapkan Gamma Correction pada citra *noisy*, lalu melatih DnCNN menggunakan **Combined Loss (`MSE + 0.05 * L1`)**, optimizer `Adam` (`lr=0.001`), `batch_size=32`, `epochs=60`, `ReduceLROnPlateau`, dan `EarlyStopping` (`patience=15`).

---

## Hasil Eksperimen & Verifikasi

### 1. Hasil Training Model (`checkpoints/dncnn_best.pth` & `outputs/evaluation/training_history.csv`)
- **Model Tersimpan**: `checkpoints/dncnn_best.pth` (`558,400` parameter, `BatchNorm2d(momentum=0.1)`, loss `MSE + 0.05 * L1`).
- **Log Training (`60 epoch`)**:
  - Epoch 1: `train_loss = 0.019498`, `val_loss = 0.017449`, `lr = 0.001`
  - **Epoch terbaik (Epoch 55)**: `train_loss = 0.001931`, **`best_val_loss = 0.001868`**, `lr = 0.00025`
  - Epoch 60: `train_loss = 0.001825`, `val_loss = 0.001903`, `lr = 0.00025`
  - Uji stabilitas kanal warna dalam `model.eval()` pada masukan abu-abu netral `0.25`: **`[0.25, 0.25, 0.25]`** (stabil tanpa pergeseran warna).

![Training vs Validation Loss Comparison](outputs/graphs/loss_comparison.png)

### 2. Evaluasi Kuantitatif Skenario E1 - E4 (`75` Citra Uji, $\sigma = 25$, $\gamma = 0.5$)
Sumber: `outputs/evaluation/scenario_evaluation_summary.csv`

| Skenario | Mean PSNR (dB) | Std PSNR | Mean SSIM | Std SSIM |
| :--- | :---: | :---: | :---: | :---: |
| **E1: Noisy Input** | 13.03 | 0.81 | 0.2053 | 0.0613 |
| **E2: Gamma Correction** | 18.28 | 1.33 | 0.2328 | 0.0754 |
| **E3: DnCNN Only** | 13.74 | 0.73 | 0.6361 | 0.1134 |
| **E4: Gamma + DnCNN** | **30.83** | **2.58** | **0.8278** | **0.0744** |

![Scenario PSNR and SSIM Comparison](outputs/graphs/scenario_psnr_ssim_comparison.png)

### 3. Uji Ablasi Gamma E5 (`Gamma + DnCNN` pada `75` Citra Uji)
Sumber: `outputs/evaluation/gamma_ablation_e5.csv`

| Gamma ($\gamma$) | Mean PSNR (dB) | Std PSNR | Mean SSIM | Std SSIM |
| :---: | :---: | :---: | :---: | :---: |
| 0.4 | 22.83 | 0.96 | 0.8021 | 0.0834 |
| **0.5** | **30.83** | **2.58** | **0.8278** | **0.0744** |
| 0.6 | 23.93 | 0.74 | 0.8219 | 0.0742 |
| 0.7 | 19.48 | 0.61 | 0.7907 | 0.0809 |
| 1.0 | 13.74 | 0.73 | 0.6361 | 0.1134 |

![Gamma Ablation E5](outputs/graphs/gamma_ablation_e5.png)

### 4. Evaluasi Tambahan pada Pasangan LOL Asli (`75` Pasang Uji)
Sumber: `outputs/evaluation/lol_real_paired_evaluation.csv`

| Tahap | Mean PSNR (dB) | Mean SSIM |
| :--- | :---: | :---: |
| Low-Light Input | 7.48 | 0.1739 |
| Gamma Only ($\gamma = 0.5$) | 11.40 | 0.5111 |
| **Gamma + DnCNN** | **11.42** | **0.5431** |

*(Catatan metodologi: pasangan LOL asli memiliki perbedaan exposure fisik kamera dan karakteristik derau sensor non-Gaussian sehingga selisih pencahayaan global memengaruhi PSNR piksel meskipun kebersihan dan struktur citra meningkat.)*

### 5. Hasil Unit & Integration Testing (`tests/test_pipeline.py`)
Seluruh **9 pengujian** pada `tests/test_pipeline.py` lulus (`9 passed`):
- Validasi Gamma Correction & rentang nilai piksel (`0.4, 0.5, 0.6, 0.7, 1.0`).
- Verifikasi arsitektur DnCNN 17 layer, kesamaan dimensi input-output, dan identitas residual `x_hat = y - R(y)`.
- Verifikasi *paired random crop* `40x40`, augmentasi geometris identik, serta deterministik validation/test loader.
- Verifikasi pembagian dataset bebas kebocoran (`70/15/15`).
- Verifikasi training loop, validation loop, serta simpan/muat checkpoint.
- Verifikasi kalkulasi PSNR/SSIM dan ekspor skenario E1–E5 pada data uji sintetis.
- Verifikasi inferensi satu gambar (`enhancement_only`, `denoising_only`, `enhancement_and_denoising`) serta penanganan checkpoint hilang.
- Verifikasi kompilasi dan render aplikasi Streamlit (`app/app.py` dan `app.py`) via `AppTest`.
- Verifikasi pelatihan dan evaluasi multi-domain *normal-light* (`test_multidomain_normal_light_training_and_eval`).

---

## Instalasi & Cara Penggunaan

1. **Aktivasi virtual environment & instalasi dependensi:**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Menjalankan eksperimen di Google Colab:**
   Unggah proyek ke `MyDrive/LOWLIGHT-ENHANCEMENT/`, buka `notebooks/lowlight_dncnn_experiment.ipynb` dengan runtime **GPU**, lalu jalankan cell secara berurutan dari Tahap 1 sampai Tahap 4.
3. **Training via CLI lokal:**
   ```bash
   python -m src.training --config configs/config.yaml
   ```
4. **Menjalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   # atau
   streamlit run app/app.py
   ```
5. **Menjalankan seluruh pengujian:**
   ```bash
   pytest tests/test_pipeline.py -v
   ```
