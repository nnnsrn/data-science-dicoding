from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Jaya Jaya Institut — Deteksi Risiko Dropout",
    page_icon="🎓",
    layout="wide"
)

COURSE_MAP = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)"
}
COURSE_NAME_TO_ID = {v: k for k, v in COURSE_MAP.items()}


@st.cache_resource
def load_model():
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "model" / "dropout_model_pipeline.joblib",
        base_dir / "dropout_model_pipeline.joblib",
    ]
    for path in candidates:
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError(
        "File model 'dropout_model_pipeline.joblib' tidak ditemukan di folder 'model/' maupun root."
    )


model = load_model()

st.title("🎓 Sistem Deteksi Dini Risiko Dropout Mahasiswa")
st.markdown(
    "**Jaya Jaya Institut** — Prototype Machine Learning untuk memprediksi probabilitas "
    "dropout mahasiswa berdasarkan profil demografi, status finansial, dan performa akademik semester 1–2."
)
st.divider()

with st.form("dropout_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Profil & Program Studi")
        course_name = st.selectbox("Program Studi", list(COURSE_NAME_TO_ID.keys()), index=6)
        age = st.number_input("Usia saat Mendaftar", min_value=17, max_value=70, value=20, step=1)
        gender = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
        attendance = st.selectbox("Waktu Kuliah", ["Reguler (Siang)", "Kelas Malam"])
        admission_grade = st.number_input("Nilai Masuk (0–200)", min_value=0.0, max_value=200.0, value=125.0, step=0.5)
        prev_grade = st.number_input("Nilai Pendidikan Sebelumnya (0–200)", min_value=0.0, max_value=200.0, value=130.0, step=0.5)

    with col2:
        st.subheader("💳 Status Finansial")
        tuition_up_to_date = st.selectbox("Pembayaran Biaya Kuliah Lancar?", ["Ya (Lancar)", "Tidak (Menunggak)"])
        debtor = st.selectbox("Memiliki Tunggakan / Utang (Debtor)?", ["Tidak", "Ya"])
        scholarship = st.selectbox("Penerima Beasiswa?", ["Tidak", "Ya"])

        st.info(
            "💡 **Catatan:** Status pembayaran biaya kuliah dan tunggakan merupakan "
            "indikator risiko finansial terkuat dalam model."
        )

    with col3:
        st.subheader("📚 Performa Akademik (Sem 1 & 2)")
        sem1_enrolled = st.number_input("Mata Kuliah Diambil (Sem 1)", min_value=0, max_value=30, value=6, step=1)
        sem1_approved = st.number_input("Mata Kuliah Lulus (Sem 1)", min_value=0, max_value=30, value=5, step=1)
        sem1_grade = st.number_input("Rata-rata Nilai Sem 1 (0–20)", min_value=0.0, max_value=20.0, value=12.5, step=0.1)

        sem2_enrolled = st.number_input("Mata Kuliah Diambil (Sem 2)", min_value=0, max_value=30, value=6, step=1)
        sem2_approved = st.number_input("Mata Kuliah Lulus (Sem 2)", min_value=0, max_value=30, value=5, step=1)
        sem2_grade = st.number_input("Rata-rata Nilai Sem 2 (0–20)", min_value=0.0, max_value=20.0, value=12.5, step=0.1)

    submitted = st.form_submit_button("🔍 Prediksi Risiko Dropout", use_container_width=True, type="primary")

if submitted:
    input_df = pd.DataFrame([{
        "Age_at_enrollment": age,
        "Admission_grade": admission_grade,
        "Previous_qualification_grade": prev_grade,
        "Curricular_units_1st_sem_enrolled": sem1_enrolled,
        "Curricular_units_1st_sem_approved": sem1_approved,
        "Curricular_units_1st_sem_grade": sem1_grade,
        "Curricular_units_2nd_sem_enrolled": sem2_enrolled,
        "Curricular_units_2nd_sem_approved": sem2_approved,
        "Curricular_units_2nd_sem_grade": sem2_grade,
        "Course": COURSE_NAME_TO_ID[course_name],
        "Tuition_fees_up_to_date": 1 if tuition_up_to_date.startswith("Ya") else 0,
        "Scholarship_holder": 1 if scholarship == "Ya" else 0,
        "Debtor": 1 if debtor == "Ya" else 0,
        "Gender": 1 if gender == "Laki-laki" else 0,
        "Daytime_evening_attendance": 1 if attendance.startswith("Reguler") else 0,
    }])

    prob_dropout = float(model.predict_proba(input_df)[0][1])
    prob_pct = prob_dropout * 100

    st.divider()
    st.subheader("📊 Hasil Prediksi")

    m1, m2 = st.columns(2)
    m1.metric("Probabilitas Dropout", f"{prob_pct:.1f}%")

    if prob_dropout >= 0.65:
        m2.metric("Kategori Risiko", "🔴 Risiko Tinggi (High Risk)")
        st.error(
            "**Rekomendasi Tindakan:** Segera jadwalkan sesi konseling akademik dengan dosen wali, "
            "evaluasi beban SKS, dan tawarkan skema keringanan/cicilan biaya kuliah jika terdapat tunggakan."
        )
    elif prob_dropout >= 0.35:
        m2.metric("Kategori Risiko", "🟡 Risiko Sedang (Medium Risk)")
        st.warning(
            "**Rekomendasi Tindakan:** Lakukan pemantauan berkala di pertengahan semester, "
            "berikan akses mentoring/tutor sebaya, dan cek kendala administrasi mahasiswa."
        )
    else:
        m2.metric("Kategori Risiko", "🟢 Risiko Rendah (Low Risk)")
        st.success(
            "**Rekomendasi Tindakan:** Performa mahasiswa tergolong stabil. "
            "Pertahankan motivasi belajar dan dorong partisipasi dalam program pengembangan akademik."
        )

    st.progress(min(max(prob_dropout, 0.0), 1.0))