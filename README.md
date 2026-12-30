# Portofolio Workshop Kecerdasan Komputasional — Aisha Sabina

Dashboard portofolio interaktif berbasis **Streamlit** yang merangkum hasil tugas dan eksperimen **Workshop Kecerdasan Komputasional** oleh **Aisha Sabina (3123600058)**. Seluruh data, metrik, kurva pelatihan, dan visualisasi diekstrak secara statis dari 11 file `.ipynb` tanpa menjalankan ulang notebook ataupun melakukan pelatihan ulang model.

## Daftar Modul & Notebook

| No | Menu Navigasi | File Notebook | Kategori | Ringkasan Hasil Utama |
| :-: | :--- | :--- | :--- | :--- |
| 01 | `01 · Single Layer Perceptron` | `SingleLayerPercepton.ipynb` | Neural Network Dasar | AND & OR 100%, Iris 90%, analisis linear inseparability XOR (50%) |
| 02 | `02 · Multi-Layer Perceptron` | `Multi_LayerPerceptron (1).ipynb` | Neural Network Dasar | Akurasi 100% pada XOR, Iris, Ruspini, dan Digit |
| 03 | `03 · Optimasi Parameter NN` | `NN_parameters.ipynb` | Eksperimen Hyperparameter | ReLU 7 HU pada XOR (100%), 24 HU & Miu 5.0 pada 7-Segment (SSE 0.007376) |
| 04 | `04 · Studi Kasus 1 (Digit)` | `studi_kasus_1.ipynb` | Studi Kasus | Tuning HU, Miu, dan Epoch (100% akurasi, loss terendah 0.002299) |
| 05 | `05 · Studi Kasus 2 (Klasifikasi Biner)` | `studi_kasus_2 (1).ipynb` | Studi Kasus | Evaluasi multi-metrik 303 sampel (Akurasi puncak 99.34%, F1 99.39%) |
| 06 | `06 · UTS (MLP vs RNN Kata)` | `UTS (1).ipynb` | Evaluasi Tengah Semester | Prediksi rantai kata sekuensial (MLP 100% & SimpleRNN loss 0.000054) |
| 07 | `07 · CNN Digit Recognizer` | `CNN (1).ipynb` | Computer Vision | Klasifikasi MNIST 42.000 sampel (Baseline 98.79% → Best CNN 99.50%+) |
| 08 | `08 · Image Retrieval (CNN)` | `image_retrieval (3).ipynb` | Computer Vision | Mengatasi overfit (50% → 100% Val Acc) & benchmark M1–M5 (M5 RMSprop F1 1.00) |
| 09 | `09 · RNN Prediksi Harga Emas` | `RNN (1).ipynb` | Time Series & Sequence | Prediksi harga emas 25 Sep 2025: Rp 2.167.947 vs aktual Rp 2.171.000 |
| 10 | `10 · LSTM Sentimen IMDB` | `LSTM_IMDB (1).ipynb` | Natural Language Processing | 50.000 ulasan IMDB: Tuned LSTM 90% & ungguli SimpleRNN (89.26% vs 86.74%) |
| 11 | `11 · LSTM Ekspor Komoditas` | `LSTM_Ekspor_Produk (4).ipynb` | Time Series & Sequence | 224 eksperimen pada 14 komoditas (Look-Back 42 vs 12 & proyeksi 2026) |

## Struktur Folder

```text
computational-intelligence/
├── .streamlit/
│   └── config.toml           # Konfigurasi tema light editorial (#FAF9F6)
├── assets/
│   └── images/               # 25 gambar hasil output notebook (.png)
├── data/
│   └── notebooks_data.json   # Ringkasan metadata, metrik, epoch, & tabel hasil
├── app.py                    # Aplikasi utama Streamlit
├── extract_notebooks.py      # Skrip ekstraksi statis file .ipynb
├── requirements.txt          # Daftar dependensi Python
└── README.md                 # Dokumentasi proyek
```

## Tech Stack

- **Dashboard & UI:** Streamlit (`base = "light"`, custom editorial CSS dengan tipografi *Instrument Serif*, *Plus Jakarta Sans*, dan *JetBrains Mono*)
- **Visualisasi Interaktif:** Plotly (`plotly_white` template dengan kontras teks gelap `#1E1B18`)
- **Pengolahan Data & Ekstraksi:** Python Standard Library (`json`, `ast`, `base64`, `re`), Pandas, Pillow

## Cara Menjalankan Secara Lokal

1. Pastikan Python 3.10+ sudah terpasang, lalu install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Opsional)* Jika ada pembaruan pada file `.ipynb`, jalankan ulang ekstraktor statis:
   ```bash
   python extract_notebooks.py
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
