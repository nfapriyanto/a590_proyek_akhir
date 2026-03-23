import streamlit as st
import pandas as pd
import numpy as np
import joblib

# === Load Artifacts ===
@st.cache_resource
def load_artifacts():
    model = joblib.load('./model/model_best.joblib')
    scaler = joblib.load('./model/scaler.joblib')
    pca = joblib.load('./model/pca.joblib')
    le = joblib.load('./model/label_encoder.joblib')
    return model, scaler, pca, le

model, scaler, pca, le = load_artifacts()

# === Page Config ===
st.set_page_config(page_title="Prediksi Status Mahasiswa - Jaya Jaya Institut", page_icon="🎓", layout="wide")
st.title("🎓 Prediksi Status Mahasiswa")
st.markdown("**Jaya Jaya Institut** — Sistem Prediksi Dropout, Enrolled, atau Graduate")
st.markdown("---")

# === Feature Names (36 features from dataset, all columns except 'Status') ===
FEATURE_NAMES = [
    'Marital_status', 'Application_mode', 'Application_order', 'Course',
    'Daytime_evening_attendance', 'Previous_qualification', 'Previous_qualification_grade',
    'Nacionality', 'Mothers_qualification', 'Fathers_qualification',
    'Mothers_occupation', 'Fathers_occupation', 'Admission_grade', 'Displaced',
    'Educational_special_needs', 'Debtor', 'Tuition_fees_up_to_date', 'Gender',
    'Scholarship_holder', 'Age_at_enrollment', 'International',
    'Curricular_units_1st_sem_credited', 'Curricular_units_1st_sem_enrolled',
    'Curricular_units_1st_sem_evaluations', 'Curricular_units_1st_sem_approved',
    'Curricular_units_1st_sem_grade', 'Curricular_units_1st_sem_without_evaluations',
    'Curricular_units_2nd_sem_credited', 'Curricular_units_2nd_sem_enrolled',
    'Curricular_units_2nd_sem_evaluations', 'Curricular_units_2nd_sem_approved',
    'Curricular_units_2nd_sem_grade', 'Curricular_units_2nd_sem_without_evaluations',
    'Unemployment_rate', 'Inflation_rate', 'GDP'
]

# === Sidebar: Input Method ===
st.sidebar.header("📋 Metode Input")
input_method = st.sidebar.radio("Pilih metode input:", ["Form Manual", "Upload CSV"])

if input_method == "Form Manual":
    st.subheader("📝 Masukkan Data Mahasiswa")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Data Pribadi**")
        marital_status = st.selectbox("Marital Status", [1, 2, 3, 4, 5, 6], help="1=Single, 2=Married, 3=Widower, 4=Divorced, 5=Facto union, 6=Legally separated")
        gender = st.selectbox("Gender", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        age = st.number_input("Age at Enrollment", min_value=17, max_value=70, value=20)
        nacionality = st.number_input("Nacionality (code)", min_value=1, max_value=200, value=1)
        international = st.selectbox("International", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        displaced = st.selectbox("Displaced", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        educational_special_needs = st.selectbox("Educational Special Needs", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

    with col2:
        st.markdown("**Data Akademik**")
        application_mode = st.number_input("Application Mode", min_value=1, max_value=60, value=1)
        application_order = st.number_input("Application Order", min_value=0, max_value=9, value=1)
        course = st.number_input("Course (code)", min_value=1, max_value=10000, value=9254)
        daytime_evening = st.selectbox("Daytime/Evening Attendance", [0, 1], format_func=lambda x: "Evening" if x == 0 else "Daytime")
        prev_qualification = st.number_input("Previous Qualification (code)", min_value=1, max_value=50, value=1)
        prev_qualification_grade = st.number_input("Previous Qualification Grade", min_value=0.0, max_value=200.0, value=130.0)
        admission_grade = st.number_input("Admission Grade", min_value=0.0, max_value=200.0, value=130.0)

    with col3:
        st.markdown("**Data Keuangan & Keluarga**")
        mothers_qualification = st.number_input("Mother's Qualification (code)", min_value=1, max_value=50, value=1)
        fathers_qualification = st.number_input("Father's Qualification (code)", min_value=1, max_value=50, value=1)
        mothers_occupation = st.number_input("Mother's Occupation (code)", min_value=0, max_value=200, value=5)
        fathers_occupation = st.number_input("Father's Occupation (code)", min_value=0, max_value=200, value=5)
        debtor = st.selectbox("Debtor", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        tuition = st.selectbox("Tuition Fees Up to Date", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        scholarship = st.selectbox("Scholarship Holder", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

    st.markdown("---")
    st.subheader("📊 Data Kurikulum & Ekonomi")
    col4, col5 = st.columns(2)

    with col4:
        st.markdown("**Semester 1**")
        cu1_credited = st.number_input("1st Sem Credited", min_value=0, max_value=30, value=0)
        cu1_enrolled = st.number_input("1st Sem Enrolled", min_value=0, max_value=30, value=6)
        cu1_evaluations = st.number_input("1st Sem Evaluations", min_value=0, max_value=50, value=6)
        cu1_approved = st.number_input("1st Sem Approved", min_value=0, max_value=30, value=5)
        cu1_grade = st.number_input("1st Sem Grade", min_value=0.0, max_value=20.0, value=12.0)
        cu1_without_eval = st.number_input("1st Sem Without Evaluations", min_value=0, max_value=20, value=0)

    with col5:
        st.markdown("**Semester 2**")
        cu2_credited = st.number_input("2nd Sem Credited", min_value=0, max_value=30, value=0)
        cu2_enrolled = st.number_input("2nd Sem Enrolled", min_value=0, max_value=30, value=6)
        cu2_evaluations = st.number_input("2nd Sem Evaluations", min_value=0, max_value=50, value=6)
        cu2_approved = st.number_input("2nd Sem Approved", min_value=0, max_value=30, value=5)
        cu2_grade = st.number_input("2nd Sem Grade", min_value=0.0, max_value=20.0, value=12.0)
        cu2_without_eval = st.number_input("2nd Sem Without Evaluations", min_value=0, max_value=20, value=0)

    st.markdown("**Indikator Ekonomi Makro**")
    col6, col7, col8 = st.columns(3)
    with col6:
        unemployment = st.number_input("Unemployment Rate (%)", min_value=0.0, max_value=30.0, value=10.8)
    with col7:
        inflation = st.number_input("Inflation Rate (%)", min_value=-5.0, max_value=20.0, value=1.4)
    with col8:
        gdp = st.number_input("GDP", min_value=-10.0, max_value=10.0, value=1.74)

    # Build input array
    input_data = np.array([[
        marital_status, application_mode, application_order, course,
        daytime_evening, prev_qualification, prev_qualification_grade,
        nacionality, mothers_qualification, fathers_qualification,
        mothers_occupation, fathers_occupation, admission_grade, displaced,
        educational_special_needs, debtor, tuition, gender,
        scholarship, age, international,
        cu1_credited, cu1_enrolled, cu1_evaluations, cu1_approved, cu1_grade, cu1_without_eval,
        cu2_credited, cu2_enrolled, cu2_evaluations, cu2_approved, cu2_grade, cu2_without_eval,
        unemployment, inflation, gdp
    ]])

    if st.button("🔮 Prediksi Status", type="primary", use_container_width=True):
        # Pipeline: scale -> PCA -> predict
        scaled = scaler.transform(input_data)
        pca_transformed = pca.transform(scaled)
        prediction = model.predict(pca_transformed)
        proba = model.predict_proba(pca_transformed)[0]
        label = le.inverse_transform(prediction)[0]

        st.markdown("---")
        st.subheader("📌 Hasil Prediksi")

        color_map = {"Dropout": "🔴", "Enrolled": "🟡", "Graduate": "🟢"}
        icon = color_map.get(label, "⚪")

        st.markdown(f"### {icon} Status Prediksi: **{label}**")

        st.markdown("**Probabilitas per Kelas:**")
        prob_df = pd.DataFrame({
            'Status': le.classes_,
            'Probabilitas': [f"{p:.2%}" for p in proba]
        })
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

        if label == "Dropout":
            st.error("⚠️ Mahasiswa ini diprediksi **berisiko Dropout**. Segera lakukan intervensi!")
        elif label == "Graduate":
            st.success("✅ Mahasiswa ini diprediksi akan **Lulus** dengan baik.")
        else:
            st.warning("📌 Mahasiswa ini masih **Enrolled**. Pantau perkembangan akademiknya.")

else:
    st.subheader("📂 Upload Data CSV")
    st.markdown("Upload file CSV dengan 36 kolom fitur (tanpa kolom `Status`). Separator: `;`")

    uploaded = st.file_uploader("Pilih file CSV", type=['csv'])
    if uploaded is not None:
        try:
            df_input = pd.read_csv(uploaded, sep=';')
            st.write(f"Data berhasil dimuat: **{df_input.shape[0]} baris**, **{df_input.shape[1]} kolom**")
            st.dataframe(df_input.head(), use_container_width=True)

            if st.button("🔮 Prediksi Semua", type="primary", use_container_width=True):
                X_input = df_input[FEATURE_NAMES].values
                scaled = scaler.transform(X_input)
                pca_transformed = pca.transform(scaled)
                predictions = model.predict(pca_transformed)
                probas = model.predict_proba(pca_transformed)
                labels = le.inverse_transform(predictions)

                df_result = df_input.copy()
                df_result['Prediksi_Status'] = labels
                for i, cls in enumerate(le.classes_):
                    df_result[f'Prob_{cls}'] = probas[:, i].round(4)

                st.markdown("---")
                st.subheader("📌 Hasil Prediksi")
                st.dataframe(df_result, use_container_width=True)

                # Summary
                st.markdown("**Ringkasan Prediksi:**")
                summary = pd.DataFrame(df_result['Prediksi_Status'].value_counts()).reset_index()
                summary.columns = ['Status', 'Jumlah']
                st.dataframe(summary, use_container_width=True, hide_index=True)

                # Download
                csv = df_result.to_csv(index=False, sep=';')
                st.download_button("📥 Download Hasil Prediksi (CSV)", csv, "hasil_prediksi.csv", "text/csv")

        except Exception as e:
            st.error(f"Error: {e}")

st.markdown("---")
st.caption("© 2025 Jaya Jaya Institut — Sistem Prediksi Status Mahasiswa | Powered by Streamlit")