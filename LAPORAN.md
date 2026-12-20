# Laporan Proyek Deep Learning: Peningkatan Kualitas dan Denoising Citra Low-Light Menggunakan Gamma Correction dan 17-Layer DnCNN

**Link Source Code:** [https://github.com/rifqiilhamifauzi/DL-DNCNN-MODEL](https://github.com/rifqiilhamifauzi/DL-DNCNN-MODEL)

---

## 1. Arsitektur Metode/Model dan Dataset

### 1.1 Pipeline dan Arsitektur Model
Sistem ini menggabungkan **Gamma Correction** (`src/gamma_correction.py`) untuk meningkatkan kecerahan awal dan **17-Layer DnCNN** (`src/dncnn.py`) berbasis *residual learning* untuk meredam *noise* setelah pencerahan maupun pada citra *normal-light* (*Denoising Only*):

```text
Input Image -> Preprocessing -> [Optional: Gamma Correction] -> 17-Layer DnCNN -> Enhanced Image -> Evaluation
```

- **Gamma Correction**: Transformasi non-linear $I_{\text{out}} = 255 \times (I_{\text{in}} / 255)^\gamma$ (atau $I_{\text{in}}^\gamma$ pada $[0,1]$). Nilai $\gamma < 1.0$ mengangkat detail area gelap, tetapi juga memperkuat derau bayangan sehingga memerlukan denoising lanjutan.
- **17-Layer DnCNN**: Jaringan konvolusional RGB (`kernel_size=3x3`, `padding=1`, `64` filter, inisialisasi *Kaiming normal*, total **558.400 parameter trainable**):
  - **Layer 1**: `Conv2d(3 -> 64)` + `ReLU`
  - **Layer 2–16 (15 blok)**: `Conv2d(64 -> 64, bias=False)` + `BatchNorm2d(eps=1e-4, momentum=0.1)` + `ReLU`
  - **Layer 17**: `Conv2d(64 -> 3, bias=False)`
  - **Residual Learning**: Model memprediksi peta noise $\mathcal{R}(y)$ dan merekonstruksi citra bersih $\hat{x} = y - \mathcal{R}(y)$ untuk menjaga stabilitas warna dan detail struktural.

### 1.2 Dataset dan Pipeline Pelatihan Multi-Domain
Dataset utama adalah **LOL (*Low-Light Image Enhancement*) Dataset** (BMVC 2018) berisi **500 pasangan citra** (`our485`: 485 pasang; `eval15`: 15 pasang) beresolusi **400 × 600 piksel** RGB. Pada skala `[0, 255]`, rata-rata intensitas *low-light* adalah **15,23 ± 10,83** (1,99–83,59), sedangkan *normal-light* **116,02 ± 26,08** (53,49–192,03).

Dataset dibagi bebas kebocoran (*leakage-free*) per `pair_id` (`seed=42`) dengan rasio **70% / 15% / 15%**: **350 pasang train**, **75 pasang validasi**, dan **75 pasang testing**. Untuk mendukung mode *Enhancement + Denoising* (*low-light*) sekaligus *Denoising Only* (*normal-light*), pelatihan menerapkan **Multi-Domain Synthetic Pipeline** (`src/dataset.py`, `src/preprocessing.py`):
- **Training**: *Random crop* `40 × 40` (`24 patch/citra`, 8.400 patch/epoch) + augmentasi geometris identik (*flip* horizontal/vertikal, rotasi 90°/180°/270°). Sebanyak **65% sampel** disimulasikan sebagai *low-light* (`inverse_gamma` dengan $\gamma \in \{0.4, 0.5, 0.6, 0.7\}$), sedangkan **35% sampel** merupakan citra *normal-light* ($\gamma = 1.0$) dengan variasi eksposur terang (`[0.80, 1.35]`). Derau mencakup $\sigma \in \{0, 5, 10, 15, 25, 35\}$ beserta simulasi *Poisson-Gaussian shot noise* (`45%`), *spatially correlated noise* (`35%`), dan kompresi JPEG (`35%`, kualitas `60–95`).
- **Validasi & Testing**: Validasi deterministik menggabungkan $\gamma \in \{0.5, 1.0\}$ ($\sigma = 25.0$) pada resolusi penuh `400 × 600`, sedangkan pengujian E1–E5 dievaluasi pada resolusi penuh tanpa augmentasi.

---

## 2. Skenario Eksperimen dan Konfigurasi

Pelatihan ulang dijalankan sesuai `configs/config.yaml` (`60 epoch`, loss gabungan `MSE + 0.05 * L1`), lalu dievaluasi pada **75 citra uji** ($\sigma_{\text{test}} = 25.0$, $\gamma_{\text{test}} = 0.5$) menggunakan **PSNR (dB)** dan **SSIM** (`src/metrics.py`):

| Konfigurasi Pelatihan | Nilai | Skenario Pengujian ($n = 75$) | Keterangan |
| :--- | :--- | :--- | :--- |
| Loss & Optimizer | `MSE + 0.05*L1`, `Adam(lr=0.001)`, clip `1.0` | **E1: Noisy Input** | Input gelap ber-noise ($\sigma=25.0$) |
| Batch & Epoch | `batch_size=32`, maks `60 epoch` | **E2: Gamma Correction** | Hanya Gamma Correction ($\gamma=0.5$) |
| LR Scheduler | `ReduceLROnPlateau(factor=0.5, p=5)` | **E3: DnCNN Only** | DnCNN langsung tanpa Gamma ($\gamma=1.0$) |
| Early Stopping | `patience=15`, `min_delta=1e-6` | **E4: Gamma + DnCNN** | Gamma ($\gamma=0.5$) + 17-Layer DnCNN |
| Validasi Campuran | `val_gammas = [0.5, 1.0]`, $\sigma_{\text{val}} = 25.0$ | **E5 & Real LOL** | Ablasi $\gamma \in \{0.4..1.0\}$ & 75 pasang LOL nyata |

---

## 3. Hasil Eksperimen

### 3.1 Hasil Pelatihan
Pelatihan berjalan penuh **60 epoch**: `train_loss` (`MSE + 0.05*L1`) turun dari `0,019498` (Epoch 1) menjadi `0,001825` (Epoch 60), dan `val_loss` campuran (`gamma=0.5` & `1.0`) turun dari `0,017449` menjadi `0,001903`. Scheduler menurunkan `lr` menjadi `0,0005` (Epoch 17) dan `0,00025` (Epoch 54). Model terbaik (`checkpoints/dncnn_best.pth`) tercapai pada **Epoch 55** dengan **`best_val_loss = 0,001868`** (`train_loss = 0,001931`).

![Perbandingan Training vs Validation Loss](outputs/graphs/loss_comparison.png)

### 3.2 Hasil Evaluasi Kuantitatif (E1–E5 dan Pasangan LOL Nyata)

| Skenario E1–E4 ($n=75, \sigma=25.0$) | Mean PSNR ± Std (dB) | Mean SSIM ± Std | Ablasi E5 ($\gamma$) | Mean PSNR ± Std (dB) | Mean SSIM ± Std |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **E1: Noisy Input** | 13,03 ± 0,81 | 0,2053 ± 0,0613 | **0.4** | 22,83 ± 0,96 | 0,8021 ± 0,0834 |
| **E2: Gamma Correction** | 18,28 ± 1,33 | 0,2328 ± 0,0754 | **0.5 (Optimal)** | **30,83 ± 2,58** | **0,8278 ± 0,0744** |
| **E3: DnCNN Only** | 13,74 ± 0,73 | 0,6361 ± 0,1134 | **0.6** | 23,93 ± 0,74 | 0,8219 ± 0,0742 |
| **E4: Gamma + DnCNN** | **30,83 ± 2,58** | **0,8278 ± 0,0744** | **0.7** | 19,48 ± 0,61 | 0,7907 ± 0,0809 |
| — | — | — | **1.0 (Tanpa Gamma)** | 13,74 ± 0,73 | 0,6361 ± 0,1134 |

Pada **Evaluasi Tambahan Pasangan LOL Nyata** ($n = 75$, $\gamma = 0.5$): **LOL Low Input** memperoleh PSNR **7,48 ± 2,68 dB** (SSIM **0,1739 ± 0,1555**), **Gamma Only** memperoleh PSNR **11,40 ± 3,77 dB** (SSIM **0,5111 ± 0,1740**), dan **Gamma + DnCNN** meningkat mengungguli keduanya pada **PSNR 11,42 ± 3,78 dB** (SSIM **0,5431 ± 0,1602**).

![Perbandingan PSNR dan SSIM Skenario E1-E4](outputs/graphs/scenario_psnr_ssim_comparison.png)

![Ablasi Nilai Gamma pada Skenario E5](outputs/graphs/gamma_ablation_e5.png)

---

## 4. Analisis dan Pembahasan

### 4.1 Perbandingan Performa, Kelebihan, dan Kekurangan
- **Interpretasi E1–E5**: Pada E2, Gamma Correction menaikkan PSNR **+5,25 dB** (13,03 → 18,28 dB), tetapi SSIM tetap rendah (0,2328) karena noise bayangan ikut teregang. Pada E3, pelatihan multi-domain + loss `MSE + L1` menaikkan SSIM DnCNN Only menjadi **0,6361** (lebih tinggi dibanding model awal 0,5873). Sinergi penuh pada **E4** melonjakkan performa menjadi **30,83 dB** dan **SSIM 0,8278** (+17,80 dB terhadap E1). Ablasi E5 menegaskan $\gamma = 0.5$ sebagai titik optimal.
- **Kelebihan**: Ringan (558.400 parameter), mendukung resolusi bebas (*fully convolutional*), stabil terhadap warna baik pada area gelap/sedang (input netral `0.25` → `[0.25, 0.25, 0.25]`) maupun terang (`0.85` → `[0.851, 0.8494, 0.8526]`), serta kini terlatih menghadapi derau *shot/correlated/JPEG* untuk mode *Denoising Only* pada aplikasi Streamlit (`app/app.py`).
- **Kekurangan**: Nilai $\gamma$ masih bersifat manual/statis; fungsi loss berbasis piksel masih berpotensi menghaluskan tekstur ultra-halus; serta cakupan adegan *normal-light* tetap bersumber dari patch LOL.

### 4.2 Analisis Hasil yang Berhasil dan Gagal
- **Berhasil**: Pada E4, skor tertinggi diraih oleh `our485_216` (**PSNR 35,69 dB**, **SSIM 0,9162**), `our485_126` (**PSNR 35,52 dB**, **SSIM 0,9144**), dan `our485_592` (**PSNR 32,59 dB**, **SSIM 0,8404**). Pada visualisasi `comparison_our485_592.png`, derau warna kasar pada panel *Gamma Corrected* berhasil dibersihkan secara menyeluruh oleh *Gamma + DnCNN* dengan detail tirai tetap tajam. Pada pasangan LOL nyata, `our485_724` mencapai **PSNR 22,50 dB** (SSIM **0,7337**) dan `our485_342` mencapai **SSIM 0,8685** (PSNR **21,96 dB**).
- **Kurang Optimal / Gagal**: Pada E4, skor terendah terjadi pada `eval15_493` (**PSNR 22,88 dB**, **SSIM 0,5670**) karena tekstur detail padat sedikit terhaluskan. Pada LOL nyata, adegan sangat gelap seperti `our485_211` (**PSNR 5,47 dB**, SSIM 0,2714), `our485_46` (**PSNR 5,85 dB**, SSIM 0,2559), `our485_107` (**PSNR 6,48 dB**, SSIM 0,2104), dan `our485_38` (`lol_real_our485_38.png`) tetap lebih redup dibanding referensi *normal-light* karena eksposur awal terlalu ekstrem bagi $\gamma = 0.5$.

![Visualisasi Perbandingan E1-E4 pada our485_592](outputs/comparisons/comparison_our485_592.png)

![Contoh Kasus Kurang Optimal pada LOL Nyata our485_38](outputs/comparisons/lol_real_our485_38.png)

---

## 5. Keterbatasan dan Evaluasi

1. **Domain Gap & Sumber Variasi Citra**: Meski sudah dilengkapi simulasi *Poisson-Gaussian* dan kompresi JPEG, seluruh patch latih masih berasal dari adegan dalam ruangan dataset LOL sehingga ragam tekstur *outdoor*/terang masih terbatas.
2. **Gamma Statis Non-Adaptif**: Eksponen tunggal $\gamma = 0.5$ tidak dapat menyesuaikan kebutuhan pencahayaan citra ekstrem gelap secara otomatis (intensitas minimum LOL mencapai 1,99/255).
3. **Keterbatasan Metrik Pixelwise**: PSNR pada pasangan LOL nyata sensitif terhadap selisih kecerahan global terhadap referensi kamera meskipun kebersihan visual meningkat.

---

## 6. Kesimpulan

1. Pipeline **E4: Gamma Correction ($\gamma = 0.5$) + 17-Layer DnCNN** dengan pelatihan multi-domain dan `MSE + 0.05*L1` mencapai performa terbaik dengan **PSNR 30,83 ± 2,58 dB** dan **SSIM 0,8278 ± 0,0744** pada uji terukur ($\sigma = 25.0$), melampaui input ber-noise (13,03 dB / 0,2053), Gamma saja (18,28 dB / 0,2328), dan DnCNN saja (13,74 dB / 0,6361).
2. Penambahan sampel *normal-light* ($\gamma = 1.0$), eksposur terang, `sigma=0.0`, serta simulasi derau realistis/JPEG tidak menurunkan kualitas *low-light*, bahkan meningkatkan kinerja pada uji E4 maupun pasangan LOL nyata (**PSNR 11,42 dB**, **SSIM 0,5431**).
3. Pengembangan lanjutan disarankan menggunakan estimasi gamma adaptif dan dataset *real-noise* eksternal (mis. SIDD/BSD400).

---

## 7. Link Source Code

- **GitHub Repository**: [https://github.com/rifqiilhamifauzi/DL-DNCNN-MODEL](https://github.com/rifqiilhamifauzi/DL-DNCNN-MODEL)
- **Verifikasi Kode**: Seluruh modul (`src/`, `configs/`, `notebooks/`, `app/app.py`) teruji melalui `pytest tests/test_pipeline.py -v` dengan hasil **9/9 pengujian lulus**.
