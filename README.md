# Sentimen komentar tentang MBG

Aplikasi Streamlit yang menaksir sentimen (negatif, netral, positif) dari satu komentar YouTube berbahasa Indonesia tentang Program Makan Bergizi Gratis.

- Data: 5.935 komentar YouTube hasil scraping
- Model: Random Forest (100 pohon) + TF-IDF unigram dan bigram
- Akurasi data uji: 67,54%
- Pembersihan teks: stopword removal dan stemming dengan Sastrawi

## Struktur

```text
app.py                   Antarmuka Streamlit
engine.py                Prediktor berbasis NumPy (tanpa scikit-learn)
model_portable.npz       Bobot Random Forest + bobot IDF
vocab.json               Kosakata TF-IDF
requirements.txt         streamlit, numpy, Sastrawi
.streamlit/config.toml   Tema
MBG_Sentiment_Analysis.ipynb   Notebook training
```

## Kenapa tidak memakai pickle

`model.pkl` dan `vectorizer.pkl` dibuat dengan scikit-learn 1.6.1. File pickle hanya bisa dibaca versi yang cocok, sehingga aplikasi gagal di server yang memasang versi lain (`TypeError` di `sklearn.tree._tree.Tree.__cinit__`). Model kini diekspor ke format array biasa, dan hasil prediksinya sudah dicocokkan dengan model asli (selisih maksimum sekitar 1e-7).

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```
