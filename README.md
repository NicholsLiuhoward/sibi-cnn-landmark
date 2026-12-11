# Klasifikasi Huruf SIBI dengan CNN dan Landmark MediaPipe

Proyek mata kuliah **IS794 Deep Learning** (kelas IS794-B-EN, Group 1), Program Studi Sistem Informasi, Universitas Multimedia Nusantara.

---

## 📋 Overview

Sistem Isyarat Bahasa Indonesia (SIBI) dipakai komunitas tuli di Indonesia, tetapi tidak semua orang mengenalnya. Proyek ini mengenali huruf **A sampai Z** dari satu foto tangan.

- **Tujuan**: membangun CNN dari awal yang akurat dan cukup ringan untuk dijalankan lokal lewat webcam.
- **Dataset**: 1.472 foto primer hasil pengambilan sendiri oleh kelompok, 26 kelas.
- **Metode**: CNN dua cabang. Cabang gambar membaca crop tangan grayscale 192 x 192. Cabang landmark membaca 21 titik tangan (63 nilai) dari MediaPipe. Keduanya digabung sebelum softmax 26 kelas.
- **Hasil**: akurasi uji naik dari 61,57% (baseline foto utuh) menjadi **96,76%** (209 dari 216 foto).

### Key Features

- **Dua cabang input**: gambar crop tangan dan landmark MediaPipe digabung di dalam model (feature-level fusion, 128 + 32 = 160 fitur).
- **CNN dari awal**: tiga Conv2D (24, 48, 96 filter), dua max pooling, dropout, Dense 128. Total 28.374.266 parameter.
- **Demo webcam lokal**: aplikasi web yang menampilkan tiga huruf dengan skor tertinggi.
- **Pembagian data bebas kebocoran sederhana**: duplikat MD5 dibuang, split stratified (seed 42), augmentasi hanya pada data latih.

---

## 🎯 Key Contributions

- Crop tangan dan cabang landmark menaikkan akurasi uji **26,39 poin** pada foto uji dan learning rate yang sama (61,57% ke 87,96%).
- Learning rate Adam 0,001 dengan dropout menaikkan hasil akhir ke 96,76%, dan macro F1 dari 0,6065 ke 0,9671.
- Huruf yang mirip membaik: M dari 2/7 ke 7/7 benar, N dari 4/7 ke 7/7 benar.
- Aplikasi webcam lokal yang bisa dijalankan dengan satu file `.bat`.

---

## Project Architecture / Research Workflow

Alur penelitian mengikuti tahap CRISP-DM.

<p align="center">
  <img src="docs/gambar_3a_alur.png" alt="Alur penelitian CRISP-DM" width="800">
</p>

Arsitektur model akhir.

<p align="center">
  <img src="docs/gambar_3b_arsitektur.png" alt="Arsitektur model dua cabang" width="800">
</p>

| Tahap | Masukan | Keluaran |
|---|---|---|
| Persiapan data | 1.472 foto | 1.440 foto bersih, split 979 / 245 / 216 |
| Praproses | foto + MediaPipe | crop 192 x 192 grayscale + vektor 63 landmark |
| Pemodelan | crop + landmark | probabilitas 26 huruf |
| Deployment | webcam | tiga huruf dengan skor tertinggi |

Teknologi: Python, TensorFlow/Keras 2.15.1, MediaPipe, OpenCV, NumPy.

---

## 🚀 Installation

### Requirements

- Python 3.9 sampai 3.11 (TensorFlow 2.15.1 tidak mendukung Python 3.12)
- Windows (untuk `Jalankan_Demo.bat`) atau sistem lain dengan menjalankan `python app.py`
- Webcam
- Tidak butuh GPU

### Setup

1. Clone repository:
```bash
git lfs install
git clone https://github.com/NicholsLiuhoward/sibi-cnn-landmark.git
cd sibi-cnn-landmark
```
File model `.keras` disimpan dengan Git LFS, jadi pastikan Git LFS terpasang sebelum clone.

2. Buat environment:
```bash
py -3.10 -m venv .venv
.venv\Scripts\activate
```
Atau dengan conda:
```bash
conda create -n sibi python=3.10
conda activate sibi
```

3. Pasang dependensi:
```bash
pip install -r requirements.txt
```

4. Jalankan demo:
```bash
python app.py
```
Di Windows bisa langsung klik `Jalankan_Demo.bat`. Setelah muncul "Demo siap", buka http://127.0.0.1:8766, klik **Nyalakan webcam**, lalu tampilkan satu tangan. Jika port 8766 dipakai, jalankan `python app.py --port 8767`.

---

## 📊 Dataset Preparation

### Dataset SIBI Huruf A sampai Z

Dataset adalah **data primer**: foto isyarat tangan yang diambil sendiri oleh anggota kelompok.

- **Sumber**: pengambilan foto oleh kelompok.
- **Jumlah sampel**: 1.472 foto, 26 kelas (A sampai Z), 50 sampai 67 foto per huruf.
- **Setelah cleaning**: 1.440 foto (2 duplikat MD5 dan 30 foto dengan kecerahan ekstrem dibuang).
- **Pembagian**: 979 latih, 245 validasi, 216 uji (stratified, seed 42).
- **Format**: foto gambar, satu folder per huruf.

| Split | Jumlah foto |
|---|---|
| Latih | 979 |
| Validasi | 245 |
| Uji | 216 |

**Contoh sampel** (satu foto per huruf dari dataset, nama file `<huruf>_<nomor>.jpg`, dipotong persegi hanya untuk tampilan ini).

<p align="center">
  <img src="docs/contoh_dataset.jpg" alt="Contoh foto dataset SIBI A sampai Z" width="800">
</p>

### Download

**Dataset**: [Google Drive](https://drive.google.com/drive/folders/1qsIv9Dz73vA5XUyeKnk9X09VKbrSF39U)

Susunan folder setelah diunduh (letakkan di root repo dengan nama `dataset/` atau `SIBI DATASETS/`, karena notebook membaca salah satu dari keduanya lewat variabel `DATASET_DIR`):
```
dataset/
├── A/
├── B/
├── ...
└── Z/
```

---

## 🏋️ Training

Pelatihan dilakukan di notebook `notebooks/Project_Rill_Final_Hasil_Run.ipynb` (jalankan dari atas ke bawah; pastikan folder dataset bernama `dataset/` atau `SIBI DATASETS/` di root repo).

| Parameter | Nilai |
|---|---|
| Optimizer | Adam, learning rate 0,001 |
| Loss | categorical cross-entropy |
| Batch size | 32 |
| Epoch maksimum | 100 |
| Augmentasi | rotasi 15°, geser 10%, zoom 10% (hanya data latih) |
| Dropout | 0,35 setelah Conv2D kedua, 0,25 setelah pooling kedua |
| Early stopping | berhenti jika loss validasi tidak membaik selama 10 epoch |
| Epoch terbaik | 38 (berhenti di epoch 48) |
| Perangkat | CPU cukup |

---

## 📊 Results

| Model | Akurasi uji |
|---|---|
| Baseline (foto utuh) | 61,57% |
| Crop tangan + landmark, Adam 0,0001 | 87,96% |
| **Model akhir (dropout, Adam 0,001)** | **96,76%** (209 dari 216) |

Macro F1 naik dari 0,6065 menjadi 0,9671. Jumlah salah di confusion matrix turun dari 83 menjadi 7. Huruf V masih paling lemah (6 dari 8).

**Catatan jujur**
- Hasil diuji pada satu split dan satu seed. Ada 33 kelompok foto yang mirip dan bisa muncul di data latih dan uji, sehingga angka bisa terlalu optimis.
- Skor di aplikasi webcam adalah keyakinan satu cuplikan terbaik per huruf, bukan akurasi. Huruf J dan Z belum punya cuplikan webcam.
- Demo webcam menggabungkan CNN dengan pengklasifikasi kecil berbasis posisi jari (bobot 25%). Angka 96,76% memakai CNN saja.

**Perbandingan dengan jurnal acuan**: Rebrastya et al. (2025) melaporkan 87,10% (Test 3, 24 kelas, offline). Dataset dan jumlah kelas berbeda, jadi perbandingan ini hanya deskriptif.


### Visualisasi hasil

**Confusion matrix pada 216 foto uji** (baris: huruf sebenarnya, kolom: tebakan model).

| Baseline (83 salah) | Model akhir (7 salah) |
|---|---|
| <img src="docs/hasil_cm_baseline.png" alt="Confusion matrix baseline" width="420"> | <img src="docs/hasil_cm_model_akhir.png" alt="Confusion matrix model akhir" width="420"> |

**Perbandingan learning rate Adam** (cross-entropy validasi, model dropout yang sama). Adam 0,001 mencapai loss 0,1844 di epoch 38 dan berhenti di epoch 48; Adam 0,0001 mencapai batas 100 epoch dengan loss 0,5634. Bagian kurva yang terputus disebabkan log epoch yang tidak tersimpan di notebook.

<p align="center">
  <img src="docs/hasil_learning_rate.png" alt="Perbandingan learning rate Adam" width="800">
</p>

**Tampilan demo webcam.** Skor yang tampil adalah keyakinan model pada satu tangkapan, bukan akurasi.

<p align="center">
  <img src="docs/demo_webcam.png" alt="Tampilan demo webcam" width="800">
</p>
---

## 🏗️ Project Structure

```
sibi-cnn-landmark/
├── app.py                  # server demo webcam
├── Jalankan_Demo.bat       # launcher Windows
├── requirements.txt        # dependensi Python
├── models/
│   ├── sibi_deployment.keras          # model CNN (Git LFS)
│   ├── label_sibi.json                # label 26 huruf
│   ├── hand_landmarker.task           # model MediaPipe Hand Landmarker
│   └── sibi_landmark_webcam.npz       # pengklasifikasi posisi jari
├── web/                    # antarmuka browser (HTML, CSS, JS)
├── notebooks/
│   └── Project_Rill_Final_Hasil_Run.ipynb  # pelatihan dan evaluasi (beserta hasil run)
└── docs/                   # diagram alur dan arsitektur
```

---

## 📝 Citation

Jurnal acuan arsitektur baseline:

Rebrastya et al. (2025). Optimization of Convolutional Neural Network Algorithm for sign language recognition. *International Journal of Advanced Computer Science and Applications (IJACSA)*, 16(9). https://doi.org/10.14569/IJACSA.2025.0160969

---

## 🙏 Acknowledgments

- **Big Data Lab, Program Studi Sistem Informasi, Universitas Multimedia Nusantara (UMN)**.
- Ilustrasi abjad SIBI pada antarmuka: Maharsi (2018), melalui repositori Universitas Dinamika.
- Anggota kelompok: Sujata Mulyana, Revasya Salma Regina, William Eka Saputra, Nichols Liuhoward, Nikki Tirta Iwan.

---

## 📧 Contact

Untuk pertanyaan atau masalah, buka issue di GitHub repository ini.
