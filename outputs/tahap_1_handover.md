# PROJECT HANDOVER / MEMORY DOCUMENT: TAHAP 1
## Computer Vision Project — Image Forensics: Real vs Fake Image (DeepFake) Classification Based on CNN

**Tujuan Dokumen:** Menjadi konteks utama (*project memory*) yang lengkap, presisi, dan berbasis data empiris bagi AI assistant / model lain untuk melanjutkan implementasi ke **Tahap 2 (Dataset Splitting, Preprocessing, & DataLoader)** dan tahap-tahap selanjutnya tanpa kehilangan konteks teknis yang telah diverifikasi.

**Status Proyek Saat Ini:** **Tahap 1 SELESAI PENUH**. Verifikasi lingkungan lokal dan audit dataset aktual di Kaggle telah tuntas 100%.

---

## 1. IDENTITAS & BATASAN RUANG LINGKUP

* **Judul Proyek:** *Image Forensics Real vs Fake Image (DeepFake) Classification based on Convolutional Neural Network (CNN)*
* **Mata Kuliah:** Computer Vision (Proyek Kelompok Mahasiswa Informatika).
* **Fokus Mutlak:** **Level 1 — Single-Image Binary Classification (REAL vs FAKE)**.
  * Input: 1 citra wajah statis.
  * Output: Klasifikasi biner (REAL atau FAKE) beserta skor probabilitas (Softmax).
  * Arsitektur Baseline: **MobileNetV2** dengan pendekatan *Transfer Learning* (PyTorch / torchvision).
* **Batasan Disiplin:**
  * **Level 2 (Quality Assessment & Robustness)** dan **Level 3 (Video Deepfake Analysis)** DITANGGUHKAN hingga Level 1 selesai diuji, dievaluasi pada test set independen, dan didokumentasikan.
  * Definisi FAKE terikat secara saintifik pada teknik manipulasi deepfake wajah pada dataset, bukan klaim keaslian universal.

---

## 2. LINGKUNGAN KERJA & PEMBAGIAN TUGAS

Karena laptop lokal menggunakan kartu grafis terintegrasi (**AMD Radeon Vega 8**, tanpa NVIDIA CUDA), diputuskan arsitektur kerja *hybrid*:

1. **Komputer Lokal (`C:\Users\USER\Music\Comvis`):**
   * Berfungsi sebagai basis repositori Git, manajemen dependensi lokal, pengujian modul kode modular, pengetesan inferensi citra tunggal berbasis CPU, dan antarmuka akhir (Streamlit).
   * **Virtual Environment (`.venv`):** Python 3.12.5 (64-bit) dengan dependensi CPU-only:
     * `torch==2.14.1+cpu`, `torchvision==0.29.1+cpu`
     * `Pillow==12.3.0`, `opencv-python==5.0.0.93`, `pandas==3.0.6`
     * `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `pyyaml==6.0.3`, `tqdm==4.70.1`
     * *Smoke Test Status:* **SUKSES**. Forward pass MobileNetV2 dengan input `[1, 3, 224, 224]` pada CPU menghasilkan output logit `[1, 1000]`.
2. **Kaggle Notebook (Cloud GPU):**
   * Berfungsi untuk komputasi berat: memuat dataset 14 GB, pembagian split data, pelatihan model transfer learning (akselerasi GPU Tesla T4/P100), dan evaluasi batch.

---

## 3. HASIL EMPIRIS AUDIT DATASET KAGGLE (GROUND TRUTH)

* **Dataset Target:** [adham7elmy/faceforencispp-extracted-frames](https://www.kaggle.com/datasets/adham7elmy/faceforencispp-extracted-frames) (~14 GB).
* **Jalur Mount di Kaggle:** `/kaggle/input/datasets/adham7elmy/faceforencispp-extracted-frames/`
* **Metode Audit:** Dilakukan secara *in-memory* langsung dari direktori baca-saja `/kaggle/input/` tanpa menyalin file 14 GB ke `/kaggle/working/`.

### A. Rincian Distribusi Kelas Aktual (Hasil Eksekusi Kaggle)
| Kategori | Jumlah Citra | Format | Resolusi Asli | Contoh Folder (Video ID) | Contoh File |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`real`** | **31.949** | `.png` (100%) | 256 × 256 | `000` | `000.png` |
| **`fake_Deepfakes`** | **31.843** | `.png` (100%) | 256 × 256 | `000_003` | `000.png` |
| **`fake_Face2Face`** | **31.949** | `.png` (100%) | 256 × 256 | `000_003` | `000.png` |
| **`fake_FaceShifter`** | **31.924** | `.png` (100%) | 256 × 256 | `000_003` | `000.png` |
| **`fake_FaceSwap`** | **31.954** | `.png` (100%) | 256 × 256 | `000_003` | `000.png` |
| **`fake_NeuralTextures`** | **31.931** | `.png` (100%) | 256 × 256 | `000_003` | `000.png` |
| **TOTAL POPULASI** | **191.550** | **.png** | **256 × 256** | — | — |

* **Kualitas Citra:** Mode warna 100% RGB, **0 corrupt** dari seluruh sampel byte yang diuji.

### B. Temuan Ilmiah Krusial untuk Tahap Berikutnya

1. **Struktur Hierarki Dataset:**
   $$\text{Root} \;\longrightarrow\; [\text{real} \mid \text{fake}] \;\longrightarrow\; [\text{Sub-kategori Manipulasi}] \;\longrightarrow\; [\text{ID Video Sumber}] \;\longrightarrow\; [\text{Nomor Frame}].\text{png}$$
2. **Bukti Mutlak Pencegahan Kebocoran Data (*Anti-Data Leakage*):**
   * Folder `real` diberi nama nomor ID video asli FaceForensics++ (contoh: `000`).
   * Seluruh folder manipulasi (`fake_*`) diberi nama pasangan video target dan sumber (contoh: `000_003`).
   * **Aturan Split:** Pembagian Train/Val/Test **WAJIB berbasis ID Video** (`video_id`), bukan mengacak frame secara individual. Jika video `000` masuk Test set, maka `real/000` dan seluruh manipulasi `fake_*/000_...` tidak boleh ada di Training set.
3. **Ketimpangan Kelas (*Class Imbalance*):**
   * Kelas Asli (`real`): 31.949 citra.
   * Total 5 Kelas Manipulasi (`fake_*`): 159.601 citra (Rasio ~1 : 5).
   * **Keputusan:** Diperlukan strategi *balanced sub-sampling* (misalnya mengambil subset seimbang: 5.000 REAL vs 5.000 FAKE, di mana 5.000 FAKE dibagi merata @ 1.000 citra dari 5 metode manipulasi).

---

## 4. STRUKTUR DIREKTORI LOKAL SAAT INI

```text
C:\Users\USER\Music\Comvis\
├── .git/                                 # Repositori lokal (branch master, 0 commits)
├── .venv/                                # Virtual environment Python 3.12.5 (teruji)
├── Comvis - Deepfake Detection/          # Subfolder clone remote tim (branch main, commit 13dc5f3)
├── data/
│   ├── raw/                              # .gitkeep
│   └── processed/                        # .gitkeep
├── notebooks/
│   └── 01_dataset_audit_kaggle.ipynb     # Notebook audit dataset Kaggle (tersinkronisasi)
├── outputs/
│   ├── audit_summary.csv                 # Rekap data faktual hasil audit Kaggle
│   └── .gitkeep
├── src/
│   └── __init__.py                       # Package marker
├── .gitignore                            # Mengabaikan .venv, data mentah besar, cache, *.pth
├── README.md                             # Dokumentasi proyek
└── requirements.txt                      # Dependensi CPU lokal
```

---

## 5. STATUS GIT & RENCANA MIGRASI TERENCANA

Saat ini terdapat dua repositori Git tersarang (*nested*):
1. **Root `C:\Users\USER\Music\Comvis\.git`**: branch `master`, 0 commit, belum ada remote.
2. **Subfolder `Comvis - Deepfake Detection/.git`**: branch `main`, 1 commit (`13dc5f3 Initial commit` berisi `.gitattributes`), remote `https://github.com/Ragiara/Comvis---Deepfake-Detection.git`.

**Rencana Migrasi Bersih yang Disepakati (Tinggal Eksekusi):**
1. Salin `.gitattributes` dari subfolder ke root.
2. Hapus subfolder `Comvis - Deepfake Detection/`.
3. Ganti nama branch root ke `main` (`git branch -M main`).
4. Pasang remote origin (`git remote add origin https://github.com/Ragiara/Comvis---Deepfake-Detection.git`).
5. Lakukan `git fetch origin main` dan rebase/commit file Tahap 1 di atas commit `13dc5f3`.
6. Push bersih ke remote kelompok tanpa opsi `--force`.

---

## 6. LANGKAH LANGSUNG BERIKUTNYA (TAHAP 2 & TAHAP 3)

Model AI yang melanjutkan tugas ini harus berfokus pada:
1. **Tahap 2 (Dataset Sub-sampling & Split Metadata):**
   * Menentukan ukuran sampel seimbang untuk baseline: Rekomendasi **10.000 citra** (5.000 REAL vs 5.000 FAKE @ 1.000 dari Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures).
   * Menulis skrip pembagian data dengan rasio **70% Train : 15% Val : 15% Test** berbasis **ID Video** (menghasilkan `train.csv`, `val.csv`, `test.csv`).
2. **Tahap 3 (Data Pipeline & PyTorch DataLoader):**
   * Preprocessing: Resize citra dari `256 × 256` ke `224 × 224`.
   * Normalisasi ImageNet standar: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
   * Augmentasi ringan hanya pada training set (misal: RandomHorizontalFlip).
   * PyTorch Dataset kustom yang membaca jalur citra dari metadata CSV.
