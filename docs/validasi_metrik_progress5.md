# Validasi Tabel Hasil dan Pencatatan Metrik — Progress 5

**Proyek:** Deteksi Hoaks Berbahasa Indonesia Menggunakan Model Hibrida IndoBERT–BiLSTM dan Evaluasi Generalisasi Lintas Sumber  
**Kelompok:** 07 — D3 Teknologi Informasi, Institut Teknologi Del  
**Penyusun pemeriksaan:** Laura Aurelia (42324027)  
**Tanggal:** 1 Desember 2026  
**Ruang lingkup:** Pemeriksaan konsistensi aritmetika angka yang sudah tercantum pada *LAPORAN PROGRES KE 5_revisi.docx*, khususnya skenario E1. Pemeriksaan ini **bukan** pelatihan ulang model dan **belum** merupakan audit mandiri terhadap seluruh file hasil eksekusi server.

## 1. Tujuan

1. Memeriksa konsistensi jumlah data dan pembagian train/validation/test yang digunakan pada laporan Progress 5.
2. Mendokumentasikan angka metrik E1 yang telah dicantumkan kelompok agar mudah ditelusuri.
3. Memeriksa konsistensi perhitungan macro-F1 berdasarkan F1 per kelas yang terlihat pada lampiran laporan.
4. Mencatat perbedaan konvensi label dan keterbatasan bukti eksperimen sebelum pelaporan final.

## 2. Sumber pemeriksaan

- `LAPORAN PROGRES KE 5_revisi.docx`: Bagian 1–4, Tabel 4 dan Lampiran Gambar L4.1–L4.4 (dokumen kerja kelompok).
- `training/hasil_training/log_training.txt`: disebut sebagai sumber metrik dalam laporan, tetapi **isinya belum diperiksa langsung dalam validasi ini**.
- `training/hasil_training/perbandingan_model.csv` dan `training/hasil_training/akurasi_per_sumber.csv`: target pemeriksaan silang setelah tersedia pada repository atau diberikan oleh tim pemodelan.
- Repositori: https://github.com/oktovaaaaa/Deepfake-Detection

> Angka di bawah merupakan *transkripsi dan pemeriksaan aritmetika* dari laporan kelompok, bukan hasil training yang dijalankan oleh penyusun dokumen ini.

## 3. Validasi jumlah data dan pembagian

| Subset | Fakta / valid | Hoaks | Total | Proporsi dari 76.134 |
|---|---:|---:|---:|---:|
| Train | 31.276 | 29.638 | 60.914 | 80,01% |
| Validation | 3.911 | 3.705 | 7.616 | 10,00% |
| Test | 3.903 | 3.701 | 7.604 | 9,99% |
| **Total** | **39.090** | **37.044** | **76.134** | **100,00%** |

**Pemeriksaan:** 60.914 + 7.616 + 7.604 = **76.134**; 39.090 + 37.044 = **76.134**. Jumlah tiap kelas dan pembagian data konsisten dengan statistik yang ditampilkan dalam lampiran laporan. Proporsi mendekati rasio target 80:10:10.

## 4. Rekap metrik baseline E1 dari laporan

Evaluasi dilaporkan pada **7.604 sampel test**. Angka berikut disalin dari Tabel 4 Progress 5.

| Model | Accuracy | Macro-F1 | Precision hoaks | Recall hoaks | F1 hoaks | Status bukti dalam laporan |
|---|---:|---:|---:|---:|---:|---|
| Baseline panjang teks | 0,8260 | 0,8246 | 0,8681 | 0,7576 | 0,8091 | Tabel 4; Gambar L4.1–L4.2 |
| TF-IDF + Logistic Regression | 0,9661 | 0,9661 | 0,9510 | 0,9808 | 0,9657 | Tabel 4; Gambar L4.3 |
| TF-IDF + SVM | 0,9670 | 0,9670 | 0,9547 | 0,9787 | 0,9665 | Tabel 4; Gambar L4.4 |
| IndoBERT | — | — | — | — | — | Dilaporkan masih berjalan |
| IndoBERT–BiLSTM | — | — | — | — | — | Dilaporkan menunggu E3 / pelatihan |

**Pemeriksaan keterkaitan macro-F1 dengan F1 setiap kelas** menggunakan F1 kelas valid pada lampiran:

| Model | F1 hoaks (laporan) | F1 valid (lampiran) | Rerata dua F1 | Macro-F1 (Tabel 4) |
|---|---:|---:|---:|---:|
| Panjang teks | 0,8091 | 0,8402 | 0,82465 | 0,8246 |
| TF-IDF + LogReg | 0,9657 | 0,9664 | 0,96605 | 0,9661 |
| TF-IDF + SVM | 0,9665 | 0,9675 | 0,96700 | 0,9670 |

Selisih pembulatan pada tampilan empat desimal wajar: nilai yang sudah dibulatkan per kelas belum tentu menghasilkan digit akhir yang sama dengan perhitungan dari nilai mentah.

**Perbandingan sementara:** TF-IDF + SVM memiliki macro-F1 **0,0009** (0,09 poin persentase) lebih tinggi daripada TF-IDF + Logistic Regression, menurut angka yang tercantum. Selisih kecil ini **belum** membuktikan perbedaan signifikan secara statistik.

## 5. Pemeriksaan konsistensi label

**Temuan yang perlu ditindaklanjuti:** Dokumen Progress 5 menyatakan **1 = valid/fakta dan 0 = hoaks**, sedangkan laporan Progress 2–3 sebelumnya mencatat **0 = fakta dan 1 = hoaks**. Lampiran Progress 5 melaporkan jumlah kelas dalam istilah *valid* dan *hoaks*, tetapi lampiran saja belum membuktikan pemetaan angka label yang dipakai dalam kode training terbaru.

**Tindakan pemeriksaan sebelum laporan dinyatakan final:**

1. Periksa pemetaan label aktual pada file `train.csv`, `val.csv`, `test.csv` terbaru serta skrip penggabungan dataset.
2. Periksa urutan kelas dan penentuan kelas positif untuk `precision`, `recall`, `F1 hoaks`, serta confusion matrix pada kode evaluasi.
3. Jika pemetaan memang berubah, jelaskan perubahan tersebut pada laporan dan pastikan semua checkpoint/hasil evaluasi memakai pemetaan yang sama. Jangan hanya membalik keterangan label di laporan.

## 6. Status skenario eksperimen

| Skenario | Status menurut laporan Progress 5 | Catatan untuk validasi lanjutan |
|---|---|---|
| E1 — Perbandingan model | Tiga baseline selesai; IndoBERT dan hibrida belum lengkap | Nilai yang tersedia dirangkum di atas |
| E2 — Generalisasi lintas sumber | Belum dijalankan | Tidak ada macro-F1 lintas sumber yang bisa divalidasi |
| E3 — Tuning hyperparameter | Tuning C model klasik selesai; tuning hibrida sedang menunggu/berjalan | Nilai terbaik hibrida harus berasal dari `grid_search_results.csv` setelah tersedia |
| E4 — Ablasi arsitektur | Belum dijalankan | Tidak mengisi metrik perkiraan |
| E5 — Ablasi pembersihan teks | Belum dijalankan | Tidak mengisi metrik perkiraan |

## 7. Kesimpulan validasi dan batasan

- **Konsisten secara aritmetika:** total data, distribusi dua kelas, pembagian 80:10:10, dan perhitungan macro-F1 dari angka empat desimal pada lampiran.
- **Hasil E1 yang tersedia:** macro-F1 panjang teks **0,8246**, TF-IDF + LogReg **0,9661**, dan TF-IDF + SVM **0,9670**.
- **Belum diverifikasi secara mandiri:** isi file log/CSV hasil training, prediksi per sampel, reproduksibilitas nilai metrik, dan hasil E2–E5.
- **Perlu tindak lanjut:** pastikan konsistensi konvensi label antara data, kode evaluasi, dan laporan sebelum publikasi metrik final.
