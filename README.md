# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

Jaya Jaya Institut merupakan institusi pendidikan perguruan tinggi yang telah berdiri sejak tahun 2000 dan telah mencetak banyak lulusan bereputasi baik. Namun, institusi ini masih menghadapi permasalahan serius berupa tingginya angka mahasiswa yang tidak menyelesaikan pendidikannya (*dropout*), yaitu mencapai **32,12% (1.421 dari 4.424 mahasiswa)**.

### Permasalahan Bisnis
1. Tingginya tingkat *dropout* berdampak langsung pada reputasi institusi, efisiensi operasional, serta keberlanjutan pendapatan biaya pendidikan.
2. Manajemen kampus belum memiliki sistem pemantauan terpusat untuk melihat faktor-faktor utama pemicu *dropout* (finansial, performa akademik awal, dan sebaran program studi).
3. Diperlukan sistem deteksi dini berbasis *machine learning* agar mahasiswa yang berisiko *dropout*—khususnya yang masih berstatus aktif (*Enrolled*)—dapat segera diidentifikasi dan diberikan bimbingan khusus sebelum memutuskan keluar.

### Cakupan Proyek
1. **Data Understanding & Exploratory Data Analysis (EDA):** Menganalisis kualitas data serta pola pembeda antara mahasiswa `Dropout` dan `Graduate` dari aspek finansial, demografi, dan performa akademik semester 1–2.
2. **Data Preparation & Feature Selection:** Memformulasikan target klasifikasi biner (`Dropout` vs `Graduate`), memilih 15 fitur paling berdampak, serta membangun `ColumnTransformer` *preprocessing pipeline* (`StandardScaler` & `OneHotEncoder`).
3. **Modeling & Evaluation:** Membandingkan tiga algoritma klasifikasi (*Logistic Regression*, *Random Forest*, dan *Gradient Boosting*) menggunakan *5-Fold Stratified Cross-Validation* dengan fokus pada metrik **Recall**, **F1-Score kelas Dropout**, dan **ROC-AUC**.
4. **Business Dashboard:** Membangun *dashboard* interaktif menggunakan **Looker Studio** untuk memonitor performa siswa, faktor risiko finansial, dan daftar pantauan mahasiswa aktif berisiko tinggi.
5. **Deployment Prototype Machine Learning:** Membangun aplikasi web interaktif menggunakan **Streamlit** dan men-*deploy*-nya ke **Streamlit Community Cloud** agar dapat diakses secara *remote*.

### Live Demo – Streamlit Application

Aplikasi prediksi risiko *dropout* mahasiswa dapat diakses secara online melalui tautan berikut:

**[Open Streamlit Application](https://data-science-dicoding-final.streamlit.app/)**

### Persiapan

**Sumber data:** [Students' Performance Dataset — Dicoding Academy](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md)

**Setup environment:**

```bash
# 1. Buat dan aktifkan virtual environment (opsional namun disarankan)
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 2. Install seluruh library yang dibutuhkan
pip install -r requirements.txt
```