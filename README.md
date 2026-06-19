# midterm-machine-learning-uas

# Final Term – Machine Learning: End-to-End Deep Learning Pipelines

## 👤 Identitas

| | |
|---|---|
| **Nama** | _Erdi Jova Pradana_ |
| **Kelas** | _TK-47-04_ |
| **NIM** | _101032300027_ |
| **Mata Kuliah** | Machine Learning |

---

## 📌 Tujuan Repository

Repository ini berisi tugas individu **"Hands-On End-to-End Models Machine Learning"** yang mengimplementasikan **dua pipeline deep learning end-to-end** menggunakan **TensorFlow/Keras** (tanpa model machine learning klasik seperti Random Forest/XGBoost/Logistic Regression sebagai model prediksi utama), dengan hyperparameter tuning menggunakan **Optuna** dan experiment tracking menggunakan **MLflow**.

---

## 📂 Struktur Repository

```
.
├── README.md
├── 01_fraud_detection_deep_learning.ipynb
└── 02_song_year_regression_deep_learning.ipynb
```

| File | Task | Tipe Model |
|---|---|---|
| `01_fraud_detection_deep_learning.ipynb` | Klasifikasi biner — deteksi transaksi fraud (`isFraud`) | MLP (Multi-Layer Perceptron) |
| `02_song_year_regression_deep_learning.ipynb` | Regresi — prediksi tahun rilis lagu dari fitur audio | MLP (Multi-Layer Perceptron) |

---

## 1️⃣ Notebook: Fraud Detection (`01_fraud_detection_deep_learning.ipynb`)

### Overview
Memprediksi probabilitas sebuah transaksi online bersifat fraud menggunakan data transaksi & identitas (`train_transaction.csv`, `train_identity.csv`).

### Pipeline
1. Data loading & EDA (cek class imbalance, missing value)
2. Preprocessing: drop kolom missing tinggi, label encoding kategorik, scaling numerik (StandardScaler), train/val/test split (stratified)
3. Penanganan class imbalance dengan `class_weight`
4. Model: MLP (Dense + BatchNormalization + Dropout), output sigmoid
5. Hyperparameter tuning dengan Optuna (n_layers, units, dropout_rate, learning_rate, batch_size)
6. Experiment tracking dengan MLflow (nested run per trial + final run)
7. Evaluasi pada test set

### Hasil Evaluasi (Test Set)

| Metrik | Nilai |
|---|---|
| Accuracy | `____` |
| Precision | `____` |
| Recall | `____` |
| F1-Score | `____` |
| ROC-AUC | `____` |
| PR-AUC | `____` |

> ⚠️ Isi tabel di atas dengan nilai dari `test_metrics` setelah notebook dijalankan. Karena data sangat imbalance (fraud hanya minoritas kecil dari total transaksi), **Recall** dan **PR-AUC** lebih representatif untuk menilai performa dibanding Accuracy saja.

### Kesimpulan Singkat
_Lihat bagian "Kesimpulan" di akhir notebook untuk analisis lengkap (performa model, hyperparameter paling berpengaruh, trade-off precision-recall, dan langkah lanjutan)._

---

## 2️⃣ Notebook: Song Year Regression (`02_song_year_regression_deep_learning.ipynb`)

### Overview
Memprediksi tahun rilis sebuah lagu (`year`) berdasarkan 90 fitur audio numerik (timbre) dari `midterm-regresi-dataset.csv`.

### Pipeline
1. Data loading & EDA (distribusi target, cek outlier)
2. Preprocessing: handle missing value, capping outlier (IQR), scaling fitur & target (StandardScaler), train/val/test split
3. Model: MLP (Dense + Dropout), output linear
4. Hyperparameter tuning dengan Optuna (objective: minimalkan validation MSE)
5. Experiment tracking dengan MLflow
6. Evaluasi pada test set (metrik dikembalikan ke skala tahun asli)
7. Interpretasi model dengan **LIME** (kontribusi fitur per sample)

### Hasil Evaluasi (Test Set)

| Metrik | Nilai |
|---|---|
| MSE | `____` |
| RMSE | `____` tahun |
| MAE | `____` tahun |
| R² | `____` |

> ⚠️ Isi tabel di atas dengan nilai dari `test_metrics` setelah notebook dijalankan. RMSE/MAE dapat dibaca langsung sebagai "rata-rata kesalahan prediksi dalam tahun".

### Kesimpulan Singkat
_Lihat bagian "Kesimpulan" di akhir notebook untuk analisis lengkap (akurasi prediksi, hyperparameter paling berpengaruh, fitur audio paling berkontribusi berdasarkan LIME, dan langkah lanjutan)._

---

## 🛠️ Tech Stack

- **Deep Learning**: TensorFlow / Keras
- **Hyperparameter Tuning**: Optuna
- **Experiment Tracking**: MLflow
- **Model Interpretability**: LIME (notebook regresi)
- **Preprocessing & Metrics only** (bukan sebagai model prediksi): scikit-learn (`StandardScaler`, `LabelEncoder`, `train_test_split`, metrics)
- **Visualisasi**: Matplotlib, Seaborn

---

## ▶️ Cara Menjalankan

1. Buka notebook (`.ipynb`) yang diinginkan di **Google Colab**.
2. Pastikan dataset sudah ada di Google Drive kamu.
3. Jalankan cell pertama (install dependencies) dan cell mount Google Drive.
4. **Edit bagian konfigurasi path** (`BASE_PATH` / `DATA_PATH`) sesuai lokasi dataset di Drive kamu — gunakan cell `!ls -la` yang sudah disediakan untuk memastikan nama file yang benar.
5. Jalankan seluruh cell secara berurutan dari atas ke bawah (Runtime > Run all).
6. Disarankan menggunakan **GPU runtime** (Runtime > Change runtime type > GPU) agar training lebih cepat.
7. Jika RAM Colab tidak cukup (khusus notebook fraud detection), turunkan `SAMPLE_FRAC` di cell konfigurasi.
8. Untuk melihat dashboard perbandingan eksperimen MLflow, jalankan di terminal:
   ```bash
   mlflow ui
   ```
   lalu buka `http://localhost:5000` di browser.

---

## 📚 Dataset

- **Fraud Detection**: IEEE-CIS Fraud Detection dataset (`train_transaction.csv`, `train_identity.csv`) — data transaksi online dengan label `isFraud`.
- **Song Year Regression**: dataset fitur audio (timbre) lagu dengan target tahun rilis (`midterm-regresi-dataset.csv`), mirip struktur Million Song Dataset / YearPredictionMSD.

Dataset tidak disertakan langsung di repository ini (ukuran besar) — silakan sediakan sendiri sesuai path yang dikonfigurasi di masing-masing notebook.
