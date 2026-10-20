# Image Forensics: Real vs Fake Image (DeepFake) Classification Based on CNN

Proyek Computer Vision untuk klasifikasi biner citra wajah:
- **REAL**: Wajah asli manusia
- **FAKE**: Wajah hasil manipulasi deepfake

## Target Level 1
Fokus implementasi saat ini adalah klasifikasi citra statis menggunakan Convolutional Neural Network (CNN) dengan pendekatan Transfer Learning (*baseline* MobileNetV2).

## Lingkungan Kerja
- **Kaggle Notebook**: Digunakan untuk audit dataset dan pelatihan model berbasis GPU (T4/P100).
- **Lokal (`Comvis`)**: Digunakan untuk arsitektur kode, manajemen dependensi, dan inferensi citra baru.

## Struktur Direktori Minimal
- `data/` : Folder data lokal (hanya sampel kecil, bukan dataset penuh 14 GB).
- `notebooks/` : Notebook eksperimen dan audit data.
- `src/` : Modul kode sumber Python.
- `outputs/` : Grafik metrik, visualisasi, dan laporan eksperimen.
