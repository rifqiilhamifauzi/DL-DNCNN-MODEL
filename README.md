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
   Nilai gamma yang diuji pada eksperimen awal: `0.4`, `0.5`, `0.6`, `0.7`, dan `1.0`.

2. **DnCNN 17-Layer Residual Learning** (`src/dncnn.py`)
   - **Layer 1**: `Conv2d(3 -> 64, 3x3, padding=1)` + `ReLU`
   - **Layer 2 - 16**: `Conv2d(64 -> 64, 3x3, padding=1)` + `BatchNorm2d` + `ReLU`
   - **Layer 17**: `Conv2d(64 -> 3, 3x3, padding=1)`
   - **Residual Reconstruction**:
     $$\hat{x} = y - \mathcal{R}(y)$$
     dengan $y$ adalah citra hasil Gamma Correction, $\mathcal{R}(y)$ adalah estimasi *noise residual* dari DnCNN, dan $\hat{x}$ adalah citra hasil *denoising*.

---

## Struktur Proyek

```text
DnCNN-LowLight2/
├── app/
│   └── app.py                          # Aplikasi Streamlit: LOWLIGHT AI
├── checkpoints/
│   └── .gitkeep                        # Lokasi penyimpanan dncnn_best.pth
├── configs/
│   └── config.yaml                     # Konfigurasi dataset, noise, model, & training
├── notebooks/
│   └── lowlight_dncnn_experiment.ipynb # Notebook eksperimen Google Colab
├── outputs/
│   ├── enhanced/                       # Hasil enhancement individual
│   ├── comparisons/                    # Visualisasi side-by-side & zoom detail
│   ├── graphs/                         # Grafik loss & perbandingan PSNR/SSIM
│   └── evaluation/                     # Tabel evaluasi CSV & training history
├── src/
│   ├── __init__.py
│   ├── dataset.py                      # Download LOL, split 70/15/15, PyTorch Dataset
│   ├── denoising.py                    # Pipeline inferensi & visualisasi perbandingan
│   ├── dncnn.py                        # Arsitektur DnCNN 17 layer & checkpoint utils
│   ├── gamma_correction.py             # Modul Gamma Correction & eksperimen gamma
│   ├── metrics.py                      # PSNR, SSIM, evaluasi skenario E1-E5
│   ├── preprocessing.py                # Crop 40x40, augmentasi, simulasi low-light & noise
│   └── training.py                     # Loop training, validasi, scheduler, early stopping
├── tests/
│   └── test_pipeline.py                # Unit & integration tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Metodologi Dataset & Pelatihan

Dataset utama menggunakan **LOL (Low-Light Image Enhancement Dataset)**:
- Referensi: https://daooshee.github.io/BMVC2018website/
- Pembagian dataset dilakukan berdasarkan **pasangan/scene** (`70%` training, `15%` validation, `15%` testing) untuk mencegah *data leakage*.

### Controlled Synthetic Denoising Pipeline
Karena pasangan *low-light* dan *normal-light* pada dataset LOL memiliki perbedaan *exposure* dan karakteristik sensor kamera, pelatihan DnCNN menggunakan pipeline sintetis yang terkontrol:
1. Mengambil citra *normal-light* bersih sebagai *ground truth*.
2. Mengaplikasikan *random crop* `40x40` dan augmentasi geometris identik (flip horizontal, flip vertikal, rotasi 90/180/270 derajat) pada data training saja.
3. Mensimulasikan kondisi *low-light* dan menambahkan *noise* Gaussian multi-sigma (`10, 15, 25, 35, 50`).
4. Menerapkan Gamma Correction pada citra *noisy* tersebut.
5. Melatih DnCNN untuk merekonstruksi citra bersih dari citra *gamma-corrected noisy* (`MSE Loss`, optimizer `Adam`, `lr=0.001`).

Evaluasi tambahan pada pasangan asli LOL (`low` vs `high`) juga disediakan pada `src/metrics.py` disertai catatan keterbatasan perbedaan *exposure*.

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
1. Unggah proyek ke Google Drive atau clone ke `/content/LOWLIGHT-ENHANCEMENT`.
2. Buka `notebooks/lowlight_dncnn_experiment.ipynb` di Google Colab dengan runtime **GPU**.
3. Jalankan seluruh cell secara berurutan (Section 1 sampai 15).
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

Hasil diekspor ke:
- `outputs/evaluation/scenario_evaluation_summary.csv`
- `outputs/evaluation/gamma_ablation_e5.csv`
- `outputs/evaluation/per_image_metrics.csv`
- `outputs/graphs/scenario_psnr_ssim_comparison.png`
- `outputs/graphs/gamma_ablation_e5.png`
- `outputs/comparisons/`
