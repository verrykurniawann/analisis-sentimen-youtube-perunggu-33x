
# Analisis Sentimen Komentar YouTube pada Lagu "33x" Band Perunggu

Aplikasi berbasis web untuk melakukan analisis sentimen komentar YouTube pada lagu "33x" karya Band Perunggu menggunakan metode Multinomial Naive Bayes.

Project ini merupakan hasil pengembangan tugas akhir (skripsi) pada Program Studi Informatika, Universitas Indraprasta PGRI.

## Tentang Project

Penelitian ini bertujuan untuk mengetahui kecenderungan sentimen pendengar terhadap lagu "33x" melalui komentar pengguna YouTube.

Sistem dikembangkan menggunakan Python dan Flask untuk mengolah komentar, melakukan klasifikasi sentimen, serta menyajikan hasil analisis dalam bentuk dashboard, visualisasi, dan laporan PDF.

## Sumber Dataset

Dataset diperoleh dari komentar pada dua video YouTube:

1. https://youtu.be/hbL5jQCw3As
2. https://youtu.be/cUnYmncAvP4

Pengumpulan data menggunakan YouTube Data API v3.

Jumlah dataset penelitian: 3.917 komentar.

## Metode Penelitian

Tahapan penelitian meliputi:

1. Pengumpulan data komentar YouTube.
2. Pelabelan sentimen menggunakan IndoBERT.
3. Text preprocessing.
4. Pembobotan kata menggunakan TF-IDF.
5. Pembagian data dengan rasio 80:20.
6. Klasifikasi menggunakan Multinomial Naive Bayes.
7. Evaluasi model.

## Hasil Penelitian

Berdasarkan hasil penelitian:

| Keterangan | Hasil |
|---|---:|
| Total komentar | 3.917 |
| Sentimen positif | 2.927 |
| Sentimen negatif | 990 |
| Data pengujian | 784 |
| Accuracy | 75,00% |
| Weighted Precision | 78,78% |
| Weighted Recall | 75,00% |
| Weighted F1-Score | 67,30% |

## Fitur Aplikasi

- Dashboard analisis sentimen.
- Upload dataset komentar CSV.
- Auto labeling menggunakan IndoBERT.
- Text preprocessing.
- Perhitungan TF-IDF.
- Pembagian data training dan testing.
- Klasifikasi Multinomial Naive Bayes.
- Evaluasi model.
- Confusion matrix.
- Visualisasi distribusi sentimen.
- WordCloud.
- Pembuatan laporan PDF.

## Teknologi

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Transformers (IndoBERT)
- NLTK
- Sastrawi
- TF-IDF
- Matplotlib
- Seaborn
- WordCloud
- ReportLab
- HTML dan CSS

## Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/analisis-sentimen-youtube-perunggu-33x.git
```

### 2. Masuk ke Folder Project

```bash
cd analisis-sentimen-youtube-perunggu-33x
```

### 3. Buat Virtual Environment

```bash
python -m venv venv
```

### 4. Aktifkan Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Jalankan Aplikasi

```bash
python app.py
```

### 7. Buka Aplikasi

```text
http://127.0.0.1:5000
```

## Author

**Verry Kurniawan**

Fresh Graduate Informatika  
Universitas Indraprasta PGRI

Project Skripsi - Analisis Sentimen Komentar YouTube pada Lagu "33x" Band Perunggu Menggunakan Metode Naive Bayes.
