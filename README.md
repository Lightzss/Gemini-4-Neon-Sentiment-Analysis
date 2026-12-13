<div align="center">

# ******GEMINI 4 NEON SENTIMENT ANALYSIS******

**Analisis sentimen tweet berbahasa Inggris tentang Gemini 4 Neon, dari *scraping* di X hingga perbandingan 13 model *Machine Learning*, *Deep Learning*, *Transformer*, dan *Ensemble*.**

<br/>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Selenium](https://img.shields.io/badge/Selenium-Scraping-43B02A?style=for-the-badge&logo=selenium&logoColor=white)](https://selenium.dev)
[![License](https://img.shields.io/badge/License-All%20Rights%20Reserved-red?style=for-the-badge)](./README.md)
[![Version](https://img.shields.io/badge/Version-1.0.0-brightgreen?style=for-the-badge)](./README.md)

</div>

---

## Daftar Isi

- [Tentang Proyek](#tentang-proyek)
- [Hasil Utama](#hasil-utama)
- [Dataset](#dataset)
- [Alur Kerja](#alur-kerja)
- [Preprocessing](#preprocessing)
- [Perbandingan Model](#perbandingan-model)
- [Temuan dan Rekomendasi](#temuan-dan-rekomendasi)
- [Cara Menjalankan](#cara-menjalankan)
- [Struktur Folder](#struktur-folder)
- [Keterbatasan](#keterbatasan)
- [Lisensi dan Data](#lisensi-dan-data)

## Tentang Proyek

Perilisan Gemini 4 Neon pada November 2026 memicu banyak reaksi di X: pujian, perbandingan dengan model pesaing, keluhan kuota, dan pertanyaan cara pakai. Proyek ini mengukur sebaran sentimen tersebut dan menguji seberapa jauh model bisa membacanya.

| Label | Definisi |
|---|---|
| Positif | Mendukung, menyukai, atau memuji Gemini 4 Neon atau Google |
| Negatif | Tidak menyukai, mencemooh, atau membandingkan secara merendahkan |
| Netral | Bertanya, bersikap netral, atau membahas kelebihan dan kekurangan sekaligus |

## Hasil Utama

| | |
|---|---|
| Model final | RoBERTa base (Twitter), `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| *F1-macro* (test) | **0.749** (selang kepercayaan 95%: 0.694 sampai 0.798) |
| *Accuracy* (test) | 0.765 |
| AUC *macro* (test) | 0.899 |
| Ukuran data test | 281 tweet |

*Stacking* memperoleh skor *validation* tertinggi (0.667 berbanding 0.649). Selisihnya masih dalam satu simpangan baku *bootstrap*, sehingga aturan seleksi memilih RoBERTa: satu model (sekitar 249 MB) dibanding sembilan model (sekitar 479 MB).

## Dataset

| Tahap | Berkas | Jumlah |
|---|---|---|
| Tautan tweet induk | `scraping/dataset/links_v1.csv` | 409 baris |
| Hasil *scraping* mentah | `scraping/dataset/tweets_v1.csv` dan `.xlsx` | 3.079 baris |
| Data berlabel manual | `notebook/tweets_v1_labeled.xlsx` | 1.880 baris |
| Setelah duplikat dibuang | dibuat di notebook | 1.873 tweet |

Tweet yang tidak relevan atau membutuhkan konteks gambar dibuang sebelum pemodelan.

**Sebaran label:** Positif 861 (45,97%), Negatif 525 (28,03%), Netral 487 (26,00%).

## Alur Kerja

```mermaid
flowchart LR
    A[Scraping X] --> B[Filter dan pelabelan manual]
    B --> C[Preprocessing]
    C --> D[EDA]
    D --> E[Split 70 / 15 / 15]
    E --> F[Pelatihan 13 model]
    F --> G[Seleksi pada validation]
    G --> H[Evaluasi pada test]
    H --> I[Rekomendasi]
```

Flowchart rinci proses *scraping* ada di `scraping/flowchart_scraping_nlp.drawio`.

## Preprocessing

Logika *preprocessing* berada di `notebook/neon_preprocessing.py`:

- Emoji, tanda tanya, tanda seru, dan kata kasar dipertahankan.
- Kata negasi tidak diperlakukan sebagai *stopword*.
- Simbol seperti `>`, `<`, `*`, tanda kutip, dan panah diubah menjadi token bernama.
- Relasi peringkat antar model diubah menjadi token seperti `_neon_beats_rival_`.
- Nama model, singkatan, dan *slang* dinormalisasi.

| Input | Output `clean_text` |
|---|---|
| `Neon >>> Opus` | `neon _gtgt_ opus _neon_beats_rival_` |
| `not cheaper at all?? 😭` | `not cheaper ? _multi_ 😭` |

Model *transformer* memakai `bert_text`, yaitu pembersihan minimal yang menjaga huruf besar, emoji, dan tanda baca.

## Perbandingan Model

Urutan berdasarkan *F1-macro* pada data test.

| Model | Kelompok | Accuracy | F1-macro | AUC-macro |
|---|---|---|---|---|
| **RoBERTa base (Twitter)** | Transformer | **0.765** | **0.749** | 0.899 |
| Stacking (LogReg) | Ensemble | 0.762 | 0.746 | 0.899 |
| Weighted voting | Ensemble | 0.737 | 0.712 | 0.872 |
| Soft voting (top-3) | Ensemble | 0.719 | 0.701 | 0.883 |
| Soft voting (all) | Ensemble | 0.726 | 0.700 | 0.856 |
| Logistic Regression | ML klasik | 0.658 | 0.637 | 0.798 |
| SVC | ML klasik | 0.651 | 0.621 | 0.799 |
| BiLSTM | Deep Learning | 0.630 | 0.612 | 0.776 |
| BERT base | Transformer | 0.626 | 0.611 | 0.810 |
| Random Forest | ML klasik | 0.626 | 0.598 | 0.772 |
| Complement Naive Bayes | ML klasik | 0.626 | 0.596 | 0.805 |
| BiGRU | Deep Learning | 0.609 | 0.593 | 0.778 |
| Naive Bayes (*baseline*) | ML klasik | 0.637 | 0.570 | 0.799 |

## Temuan dan Rekomendasi

- Sentimen positif memimpin, tetapi porsinya bergerak dari sekitar 38% sampai 59% pada uji sensitivitas. Perlakukan 46% sebagai angka yang belum pasti.
- Porsi positif turun dari sekitar 52% pada balasan satu jam pertama menjadi sekitar 32% setelah satu hari.
- Keluhan berpusat pada perbandingan dengan Opus dan Fable di bidang *coding*, serta pada kuota dan biaya.

| Tema | Porsi negatif | Rekomendasi |
|---|---|---|
| Kuota, biaya, *limit* (n=293) | 43% | Tampilkan pemakaian kuota dan jelaskan cara menghitungnya |
| *Coding* (n=190) | 38% | Prioritaskan keandalan alur *agentic coding* |
| *Benchmark* (n=50) | 36% | Sertakan tugas dunia nyata dan metodologi terbuka |

## Cara Menjalankan

### Prasyarat

- Python 3.12
- GPU NVIDIA dengan CUDA (notebook menetapkan `DEVICE = torch.device("cuda")`)
- Google Chrome (hanya untuk *scraping*)
- Koneksi internet untuk mengunduh model Hugging Face dan korpus NLTK

### 1. Notebook analisis

```bash
git clone https://github.com/Lightzss/Gemini-4-Neon-Sentiment-Analysis.git
cd Gemini-4-Neon-Sentiment-Analysis

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install torch transformers scikit-learn scipy numpy pandas openpyxl matplotlib seaborn wordcloud nltk jupyter

cd notebook
jupyter notebook Gemini_Neon_Sentiment_Analysis.ipynb
```

Pasang `torch` versi CUDA yang sesuai dengan *driver* kamu melalui petunjuk di [pytorch.org](https://pytorch.org/get-started/locally/).

Jalankan seluruh sel secara berurutan. Notebook menulis ulang `neon_preprocessing.py` lewat `%%writefile`, jadi ubah modul tersebut dari sel notebook agar perubahan tidak tertimpa.

### 2. Inferensi

Berkas model `.pkl` tidak disertakan di repositori. Latih model terlebih dahulu, lalu ubah `SAMPLE_TWEET` pada bagian 10. Contoh keluaran model final:

```text
Tweet    : it's not cheaper. Quite opposite - at least on 20$ plan.
Prediksi : Negatif (0.796)
```

Muat hanya berkas `.pkl` yang kamu buat sendiri, karena `pickle` bisa menjalankan kode saat berkas dibuka.

### 3. Scraping (opsional)

```bash
pip install undetected-chromedriver selenium webdriver-manager lingua-language-detector setuptools pandas openpyxl

cd scraping
jupyter notebook twitter.ipynb
```

- Login ke X secara manual di jendela browser yang terbuka.
- Notebook meminta durasi *scraping* dalam jam.
- `dataset/links_v1.csv` ditimpa, sedangkan `dataset/tweets_v1.csv` ditambah. Cadangkan keduanya sebelum menjalankan ulang.
- Selektor halaman X sering berubah, sehingga kode mungkin perlu disesuaikan.
- Otomasi pengambilan data dapat melanggar ketentuan layanan X. Periksa ketentuan yang berlaku sebelum menjalankannya.

## Struktur Folder

```text
.
├── Assets/
│   └── logo.png
├── notebook/
│   ├── Gemini_Neon_Sentiment_Analysis.ipynb
│   ├── neon_preprocessing.py
│   └── tweets_v1_labeled.xlsx
├── scraping/
│   ├── dataset/
│   │   ├── links_v1.csv
│   │   ├── tweets_v1.csv
│   │   └── tweets_v1.xlsx
│   ├── flowchart_scraping_nlp.drawio
│   └── twitter.ipynb
└── README.md
```

## Keterbatasan

- Model final masih salah pada sekitar seperempat tweet test.
- Model kesulitan dengan sarkasme, perbandingan tersirat, dan balasan yang maknanya bergantung pada tweet induk.
- Pembagian data secara acak membuat balasan dari tweet induk yang sama bisa muncul di train dan test. Skor pada tweet induk baru kemungkinan lebih rendah.
- Data hanya mencakup tweet berbahasa Inggris pada periode awal perilisan, sehingga tidak mewakili seluruh pengguna.
- Label dibuat manual dan repositori tidak memuat ukuran kesepakatan antar pelabel.

## Lisensi dan Data

Hak cipta kode dan analisis dilindungi (*All Rights Reserved*). Teks tweet tetap milik penulis masing-masing dan tidak termasuk dalam klaim tersebut.
