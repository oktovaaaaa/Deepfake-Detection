# Deteksi Berita Hoaks Berbahasa Indonesia

Proyek mata kuliah **AI untuk Deteksi Misinformasi dan Deepfake**.
Klasifikasi teks berita/unggahan media sosial berbahasa Indonesia menjadi **valid (1)** atau **hoaks (0)**,
dengan membandingkan model klasik, IndoBERT, dan model hybrid **IndoBERT + BiLSTM**.

## Struktur

```
├── training/
│   ├── gabung_dataset.py            # menggabungkan & membersihkan dataset mentah -> merged/
│   ├── gabung_dataset_v2.py         # dataset versi 2 (label & kebocoran diperbaiki) -> merged_v2/
│   ├── training_deteksi_hoaks.py    # training & evaluasi semua model (Python)
│   ├── training_v2.py               # training & evaluasi dataset versi 2
│   ├── grafik_v2.py                 # grafik dari hasil training_v2.py
│   └── training_deteksi_hoaks.ipynb # isi sama, versi notebook
├── app/
│   ├── web_deteksi_hoaks.py         # server web (FastAPI)
│   └── halaman.html                 # tampilan web
├── Dataset Certan Fake News/
│   ├── merged/                      # versi 1: train.csv, val.csv, test.csv, ringkasan.txt
│   └── merged_v2/                   # versi 2: idem + uji_klaim.csv (tidak ada di repo)
└── requirements.txt
```

## Dataset

76.134 data hasil gabungan 7 dataset publik hoaks Indonesia
(TurnBackHoax, Komdigi, CNN/Kompas/Tempo/Antara/Detik, IDNHoaxCorpus, Indonesia Political Hoax, dll.).

| Split | Jumlah | Valid (1) | Hoaks (0) |
|---|---|---|---|
| Train (80%) | 60.914 | 31.276 | 29.638 |
| Validation (10%) | 7.616 | 3.911 | 3.705 |
| Test (10%) | 7.604 | 3.903 | 3.701 |

Kolom: `text`, `label`, `source`. Split terstratifikasi per label dan sumber.
Rincian pembersihan dan jumlah per sumber ada di `Dataset Certan Fake News/merged/ringkasan.txt`.

Data mentah tidak disimpan di repo karena ukurannya besar. Untuk membuat ulang `merged/`,
letakkan data mentah di `Dataset Certan Fake News/` lalu jalankan `python training/gabung_dataset.py`.

## Dataset versi 2 (`merged_v2/`)

Versi 1 punya masalah yang membuat skor test terlalu tinggi: panjang teks membocorkan label, sebagian teks di test
hampir sama dengan teks di train, dan sebagian klarifikasi TurnBackHoax yang benar ikut dilabeli hoaks. Versi 2 memperbaikinya:

- label TurnBackHoax mengikuti penanda di judul (`[SALAH]`, `[BENAR]`, dll.); yang ambigu dibuang
- teks yang mirip selalu berada di split yang sama, dan yang hampir sama dibuang
- panjang teks valid disamakan dengan panjang teks hoaks, dan jejak khas media dihapus

| Berkas | Jumlah | Valid (1) | Hoaks (0) |
|---|---|---|---|
| `train.csv` | 49.204 | 29.255 | 19.949 |
| `val.csv` | 6.177 | 3.658 | 2.519 |
| `test.csv` | 6.123 | 3.649 | 2.474 |
| `uji_klaim.csv` | 506 | 253 | 253 |

`uji_klaim.csv` berisi klaim yang sudah diperiksa pemeriksa fakta. Setiap situs punya jumlah valid dan hoaks yang sama,
sehingga label tidak bisa ditebak dari sumbernya. **Ini data uji utama.**

**Keterbatasan:** di train/val/test, sebagian besar sumber masih hanya berisi satu label. Skor di `test.csv` karena itu
tetap terlalu optimistis dan harus dilaporkan bersama hasil `uji_klaim.csv` dan uji lintas sumber (E2).

Folder ini tidak ada di repo karena sebagian sumber tambahannya tidak mencantumkan lisensi. Buat dengan
`python training/gabung_dataset_v2.py` (butuh data mentah), atau minta salinannya ke anggota tim.

## Model

| Model | Keterangan |
|---|---|
| Baseline panjang teks | Hanya jumlah kata, untuk mengukur bias dataset |
| TF-IDF + Logistic Regression / SVM | Baseline klasik |
| IndoBERT | `indobenchmark/indobert-base-p1`, fine-tuning |
| IndoBERT + BiLSTM | Model usulan (hybrid) + tuning hyperparameter E3 (`grid_search_results.csv`) |

Evaluasi pada data test: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, dan akurasi per sumber.

## Menjalankan

```bash
pip install -r requirements.txt
python training/training_deteksi_hoaks.py
```

Disarankan memakai GPU. Hasil (tabel perbandingan, grafik, checkpoint model) tersimpan di `training/hasil_training/`.

**Server (berjalan di background):**
```bash
tmux new -s hoaks
python training/training_deteksi_hoaks.py 2>&1 | tee log_training.txt
```

**Dataset versi 2** (salin dulu `merged_v2/` ke server):
```bash
python training/training_v2.py --cek     # uji cepat, pastikan semua jalan
tmux new -s hoaks_v2
python -u training/training_v2.py 2>&1 | tee training/hasil_training/log_v2.txt
```
Skrip ini lebih dulu memilih learning rate (1e-5, 2e-5, 3e-5) untuk IndoBERT dan IndoBERT + BiLSTM dengan cara yang sama,
memakai data validasi. Hyperparameter lain mengikuti hasil E3.

Hasil ada di `training/hasil_training/v2/`: `tuning_lr.csv`, rata-rata 3 seed, recall valid dan hoaks, serta uji lintas sumber.
Kalau terputus, jalankan perintah yang sama; bagian yang sudah selesai dilewati.

Grafik (kurva training, tuning, perbandingan model, confusion matrix, ROC/PR, lintas sumber) dibuat otomatis di
`training/hasil_training/v2/grafik/`. Untuk membuat ulang tanpa training: `python training/grafik_v2.py`.

### Hasil dataset versi 2

Rata-rata 3 seed untuk model IndoBERT. Learning rate terpilih dari data validasi: 3e-5 untuk keduanya.

| Model | Akurasi test | Macro-F1 test | Akurasi `uji_klaim` | Macro-F1 `uji_klaim` |
|---|---|---|---|---|
| TF-IDF + LogReg | 0,937 | 0,935 | 0,615 | 0,589 |
| TF-IDF + SVM | 0,944 | 0,942 | 0,627 | **0,607** |
| IndoBERT | 0,967 | **0,966** | 0,607 | 0,564 |
| IndoBERT + BiLSTM | 0,967 | 0,965 | 0,625 | 0,591 |

- BiLSTM tidak menambah skor di test. Di `uji_klaim` selisihnya kecil dan selang kepercayaannya tumpang tindih.
- Di klaim baru semua model turun jauh. IndoBERT + BiLSTM mengenali 91% klaim hoaks, tetapi hanya 34% klaim benar.

**Google Colab:** upload folder `merged` ke `MyDrive/certan/merged`, buka `training/training_deteksi_hoaks.ipynb`,
pilih runtime GPU, lalu *Run all*.

## Web

```bash
python -m uvicorn app.web_deteksi_hoaks:app --port 8001
```

Buka `http://localhost:8001`. Butuh `indobert_bilstm.pt` dan `indobert_bilstm_config.json` di `training/hasil_training/v2/`
(tidak ada di repo karena ukurannya sekitar 500 MB). Jalan juga tanpa GPU.
Skor di bawah 99% ditampilkan sebagai "Belum pasti", karena di rentang itu tebakan model hampir sama dengan menebak acak.
