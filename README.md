# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding
Jaya Jaya Institut merupakan institusi pendidikan tinggi yang telah berdiri sejak tahun 2000 dan memiliki reputasi yang baik dalam mencetak lulusan berkualitas. Namun, institusi ini menghadapi tantangan serius berupa **tingginya angka dropout mahasiswa** yang berdampak pada reputasi dan keberlanjutan institusi.

### Permasalahan Bisnis
1. Tingginya angka dropout mahasiswa yang mencapai sekitar 32% dari total mahasiswa.
2. Belum adanya sistem deteksi dini (early warning system) untuk mengidentifikasi mahasiswa yang berisiko dropout.
3. Kurangnya pemahaman tentang faktor-faktor utama yang menyebabkan mahasiswa dropout.

### Cakupan Proyek
1. Melakukan analisis eksplorasi data (EDA) untuk memahami karakteristik dan pola mahasiswa dropout.
2. Membangun model machine learning untuk memprediksi status mahasiswa (Dropout, Enrolled, Graduate).
3. Membuat prototype aplikasi Streamlit sebagai sistem prediksi interaktif.
4. Menyediakan rekomendasi action items berdasarkan temuan analisis.

### Persiapan

Sumber data: [Student Performance Dataset](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance)

Setup environment:

# Buat virtual environment
```
python -m venv edutech-env
source edutech-env/bin/activate    # Linux/Mac
edutech-env\Scripts\activate       # Windows
```

# Install dependensi
```
pip install -r requirements.txt
```

## Business Dashboard

Dashboard dibuat menggunakan **Metabase** untuk memberikan gambaran visual kepada manajemen mengenai kondisi dropout mahasiswa di institusi. Dashboard menampilkan:

- **KPI Utama** — Total Mahasiswa (4.424), Jumlah Dropout (1.421), dan Dropout Rate (32,12%).
- **Distribusi Status Mahasiswa** — Pie chart yang menunjukkan proporsi Dropout (32,1%), Graduate (49,9%), dan Enrolled (18%).
- **Analisis Faktor Risiko Dropout** — Visualisasi dropout rate berdasarkan berbagai variabel:
  - **Scholarship Status** — Mahasiswa tanpa beasiswa memiliki dropout rate lebih tinggi.
  - **Tuition Fees** — Mahasiswa dengan SPP tidak lancar memiliki dropout rate sangat tinggi.
  - **Debtor Status** — Mahasiswa yang memiliki hutang lebih cenderung dropout.
  - **Gender** — Laki-laki memiliki dropout rate lebih tinggi dibanding perempuan.
  - **Marital Status** — Analisis dropout berdasarkan status pernikahan.
- **Performa Akademik** — Rata-rata nilai kurikulum semester 1 & 2 per status, serta rasio mata kuliah enrolled vs approved.
- **Demografi** — Distribusi usia saat enrollment per status mahasiswa.

**Link dashboard:** [Akses Dashboard di sini](https://metabase.muu.my.id/public/dashboard/0f45ac53-a5ac-4803-bbe8-33b7d1070406)

- email: `nf.apriyanto@gmail.com`
- password: `anto1234`

## Menjalankan Sistem Machine Learning
Prototype sistem machine learning dibangun menggunakan **Streamlit** dan dapat diakses melalui:

**Link Streamlit:** [Akses Prototype di sini](https://metabase.muu.my.id/public/dashboard/0f45ac53-a5ac-4803-bbe8-33b7d1070406)

```bash
streamlit run app.py
```

**Fitur Prototype:**
1. **Form Manual** — Input data mahasiswa satu per satu melalui form interaktif untuk mendapatkan prediksi status.
2. **Upload CSV** — Upload file CSV berisi data banyak mahasiswa sekaligus untuk prediksi batch, dengan opsi download hasil.

**Pipeline Prediksi:**
```
Data Input → StandardScaler → PCA Transform → Model Predict → Hasil (Dropout/Enrolled/Graduate)
```

**Artefak Model yang Digunakan:**
- `model_best.joblib` — Model terbaik hasil GridSearchCV
- `scaler.joblib` — StandardScaler (fit pada training data)
- `pca.joblib` — PCA transformer (95% explained variance)
- `label_encoder.joblib` — LabelEncoder untuk target variable

## Conclusion
Berdasarkan analisis yang dilakukan, diperoleh beberapa temuan penting:

1. **Distribusi Status:** Dataset terdiri dari sekitar 32% Dropout, 18% Enrolled, dan 50% Graduate. Proporsi dropout yang tinggi menunjukkan perlunya intervensi segera.

2. **Faktor Risiko Dropout:**
   - Mahasiswa yang **tidak membayar SPP tepat waktu** (Tuition fees not up to date) memiliki risiko dropout jauh lebih tinggi.
   - Mahasiswa **tanpa beasiswa** (non-scholarship holder) lebih rentan dropout.
   - **Nilai kurikulum semester 1 dan 2** yang rendah (terutama jumlah mata kuliah yang disetujui/approved) merupakan indikator kuat risiko dropout.
   - Mahasiswa **debtor** (memiliki hutang) memiliki proporsi dropout yang lebih tinggi.
   - **Usia saat enrollment** yang lebih tua cenderung berkorelasi dengan dropout.

3. **Performa Model:** Model machine learning berhasil dibangun dengan pipeline StandardScaler → PCA (95% variance) → Model klasifikasi, dioptimasi menggunakan GridSearchCV dengan 5-fold cross-validation.

4. **PCA:** Berhasil mereduksi dimensi dari 36 fitur ke jumlah komponen yang lebih sedikit sambil mempertahankan 95% informasi (variance).

### Rekomendasi Action Items

1. **Implementasi Early Warning System:** Deploy model prediksi ini sebagai sistem peringatan dini yang terintegrasi dengan sistem akademik institusi. Fokus pada deteksi mahasiswa berisiko dropout sedini mungkin (idealnya di semester pertama).

2. **Program Bantuan Keuangan:** Perluas program beasiswa dan keringanan biaya bagi mahasiswa yang teridentifikasi berisiko dropout karena masalah keuangan (debtor, tuition fees tidak up to date).

3. **Pendampingan Akademik:** Buat program mentoring/tutoring khusus untuk mahasiswa yang menunjukkan performa akademik rendah di semester 1, karena nilai semester awal merupakan prediktor kuat status akhir.

4. **Monitoring Berkala:** Lakukan evaluasi model secara berkala (setiap semester) dengan data terbaru untuk menjaga akurasi prediksi.

5. **Dashboard Monitoring:** Bangun dashboard real-time (Metabase) untuk memantau distribusi risiko dropout secara agregat, sehingga pimpinan dapat mengambil keputusan berbasis data.

## Struktur File

| File | Deskripsi |
|------|-----------|
| `notebook.ipynb` | Notebook analisis dan training model |
| `app.py` | Aplikasi Streamlit (prototype) |
| `requirements.txt` | Daftar dependencies Python |
| `Dockerfile` | Konfigurasi Docker untuk deployment |
| `data.csv` | Dataset mahasiswa |
| `model_best.joblib` | Model terbaik (hasil training) |
| `scaler.joblib` | StandardScaler artifact |
| `pca.joblib` | PCA transformer artifact |
| `label_encoder.joblib` | LabelEncoder artifact |
