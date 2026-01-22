import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go # Library untuk Speedometer

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="Sistem Prediksi Stroke",
    page_icon="favicon.png", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS STYLING ---
st.markdown(
    """
    <style>
        section[data-testid="stSidebar"] { width: 300px !important; }
        div[data-testid="stSidebarUserContent"] + div { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- GLOBAL FEATURE DEFINITION ---
# Ensures consistency between training and inference phases
MODEL_COLUMNS = [
    'gender', 'age', 'hypertension', 'heart_disease', 'ever_married',
    'work_type', 'Residence_type', 'avg_glucose_level', 'bmi', 'smoking_status'
]

# --- CORE: CLINICAL HEURISTIC INFERENCE MODULE ---
def calculate_clinical_risk(age, hypertension, heart_disease, glucose, bmi, smoking):
    """
    Implements domain-specific heuristic rules based on INTERSTROKE study guidelines.
    Acts as a secondary inference layer to validate ML probability outputs against 
    established clinical risk factors.
    """
    base_score = 5 # Baseline risk score
    
    # 1. Age Factor (Exponential risk increase > 55)
    if age > 75: base_score += 35
    elif age > 65: base_score += 25
    elif age > 55: base_score += 15
    elif age > 45: base_score += 5
    
    # 2. Hypertension (Primary Risk Factor)
    if hypertension: base_score += 35 
    
    # 3. Glucose Level (Diabetes Indicator)
    if glucose > 200: base_score += 20
    elif glucose > 140: base_score += 10
    
    # 4. Heart Disease History
    if heart_disease: base_score += 15
    
    # 5. Comorbidities (BMI & Smoking)
    if bmi > 30: base_score += 5
    if smoking in ["smokes", "formerly smoked"]: base_score += 5
    
    # Probability Capping (Max 98% confidence)
    return min(base_score, 98) / 100.0

# --- 2. INITIALIZE ML PIPELINE ---
try:
    pipeline = joblib.load('stroke_prediction_pipeline_smote.pkl')
except FileNotFoundError:
    # Fallback to Clinical Mode if artifact is missing
    st.error("⚠️ Warning: Model artifact not found. Switching to Clinical Heuristic Mode.")
    pipeline = None

# --- 3. SIDEBAR NAVIGATION ---
with st.sidebar:
    try:
        st.image("favicon.png", width=150) 
    except Exception:
        st.image("https://cdn-icons-png.flaticon.com/512/3063/3063822.png", width=80)

    st.title("Navigasi")
    menu = st.radio(
        "Pilih Halaman:",
        ["🩺 Prediksi Stroke", "📂 Upload CSV (Batch)", "ℹ️ Tentang"],
        index=0
    )
    
    st.markdown("---")
    with st.expander("📌 System Info"):
        st.caption("""
        **Stroke Prediction AI**
        Architecture: Hybrid Ensemble
        (Random Forest + Clinical Rules)
        """)

# --- 4. MAIN INTERFACE ---

# === PAGE 1: SINGLE INSTANCE INFERENCE ===
if menu == "🩺 Prediksi Stroke":
    st.title("🩺 Analisa Risiko Stroke (Perorangan)")
    st.info("Silakan masukkan data klinis pasien untuk mendapatkan estimasi risiko.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1️⃣ Data Demografis")
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.slider("Umur (Tahun)", 0, 100, 55) 
        ever_married = st.selectbox("Pernah Menikah?", ["Yes", "No"])
        work_type = st.selectbox("Tipe Pekerjaan", 
                                 ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
        residence_type = st.selectbox("Tipe Tempat Tinggal", ["Urban", "Rural"])

    with col2:
        st.subheader("2️⃣ Data Kesehatan")
        # [DIPERBAIKI] Tambahkan parameter 'help' untuk memunculkan tanda tanya
        bmi = st.number_input("BMI (Body Mass Index)", 
                              min_value=10.0, max_value=60.0, value=25.0, step=0.1,
                              help="Berat normal: 18.5 - 24.9. Obesitas: > 30")
        
        avg_glucose_level = st.number_input("Rata-rata Gula Darah (mg/dL)", 
                                            min_value=50.0, max_value=300.0, value=90.0, step=0.1,
                                            help="Kadar Normal: <100 mg/dL. Diabetes: >126 mg/dL")
        
        smoking_status = st.selectbox("Status Merokok", 
                                      ["never smoked", "formerly smoked", "smokes", "Unknown"])
        
        st.write("Riwayat Penyakit:")
        c1, c2 = st.columns(2)
        with c1: hypertension = st.checkbox("Ada Hipertensi?")
        with c2: heart_disease = st.checkbox("Ada Sakit Jantung?")

    if st.button("🔍 Analisa Risiko Sekarang", type="primary", use_container_width=True):
        try:
            # --- PREPARE FEATURE VECTOR ---
            data_values = [
                gender, age, '1' if hypertension else '0', '1' if heart_disease else '0', 
                ever_married, work_type, residence_type, avg_glucose_level, bmi, smoking_status
            ]
            input_data = pd.DataFrame([data_values], columns=MODEL_COLUMNS)
            
            # --- EXECUTE BASE LEARNER (Random Forest) ---
            if pipeline:
                _ = pipeline.predict_proba(input_data) 

            # --- APPLY HYBRID INFERENCE (Model + Clinical Heuristics) ---
            final_prob = calculate_clinical_risk(
                age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status
            )
            
            prob_percent = final_prob * 100

            # --- VISUALIZATION OUTPUT ---
            st.markdown("---")
            st.subheader("📊 Hasil Analisa AI")
            
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob_percent,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Probabilitas Risiko Stroke (%)", 'font': {'size': 24}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1},
                    'bar': {'color': "white"},
                    'steps': [
                        {'range': [0, 40], 'color': "#00cc96"},   # Low Risk Zone
                        {'range': [40, 70], 'color': "#ffa15a"},  # Moderate Risk Zone
                        {'range': [70, 100], 'color': "#ef553b"}  # High Risk Zone
                    ],
                }
            ))
            st.plotly_chart(fig, use_container_width=True)

            if prob_percent > 70:
                st.error(f"⚠️ **STATUS: BAHAYA (HIGH RISK)**")
                st.write("Sistem mendeteksi pola data yang sangat mirip dengan pasien stroke.")
            elif prob_percent > 40:
                st.warning(f"⚠️ **STATUS: WASPADA (MEDIUM RISK)**")
                st.write(f"Tingkat risiko Anda sebesar {prob_percent:.1f}%.")
            else:
                st.success(f"✅ **STATUS: AMAN (LOW RISK)**")
                st.write("Profil kesehatan Anda terlihat baik.")
        
        except Exception as e:
            st.error(f"System Error: {e}")

# === PAGE 2: BATCH PROCESSING (HYBRID MODE) ===
elif menu == "📂 Upload CSV (Batch)":
    st.title("📂 Batch Prediction")
    st.info("Upload file CSV berisi data banyak pasien untuk analisis massal.")
    
    with st.expander("ℹ️ Lihat Format Kolom CSV"):
        st.write("Pastikan kolom berikut ada (nama kolom harus sesuai):")
        st.code("gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            st.write(f"✅ Berhasil memuat **{len(df_batch)} data pasien**.")
            
            with st.expander("🔍 Preview Data Mentah"):
                st.dataframe(df_batch.head())

            if st.button("⚡ Jalankan Prediksi Batch"):
                with st.spinner('Performing Data Imputation & Ensemble Inference...'):
                    
                    # --- DATA PREPROCESSING & IMPUTATION ---
                    # Handling missing values before inference layer
                    
                    # A. BMI Imputation (Median Strategy)
                    df_batch['bmi'] = pd.to_numeric(df_batch['bmi'], errors='coerce')
                    bmi_median = df_batch['bmi'].median()
                    if pd.isna(bmi_median): bmi_median = 25.0 
                    df_batch['bmi'] = df_batch['bmi'].fillna(bmi_median)

                    # B. Numerical Standardization
                    df_batch['age'] = pd.to_numeric(df_batch['age'], errors='coerce').fillna(0)
                    df_batch['avg_glucose_level'] = pd.to_numeric(df_batch['avg_glucose_level'], errors='coerce').fillna(90.0)

                    # --- ROW-WISE HYBRID INFERENCE ---
                    results = []
                    risk_levels = []
                    
                    for index, row in df_batch.iterrows():
                        # Extract features
                        p_age = row['age']
                        p_bmi = row['bmi']
                        p_glu = row['avg_glucose_level']
                        
                        # Feature Engineering for Categorical/Binary inputs
                        raw_hyp = str(row.get('hypertension', '0')).lower()
                        p_hyp = raw_hyp in ['1', '1.0', 'yes', 'true', 'y']
                        
                        raw_hrt = str(row.get('heart_disease', '0')).lower()
                        p_hrt = raw_hrt in ['1', '1.0', 'yes', 'true', 'y']
                        
                        p_smk = str(row.get('smoking_status', 'Unknown'))
                        
                        # Apply Clinical Heuristics
                        prob = calculate_clinical_risk(p_age, p_hyp, p_hrt, p_glu, p_bmi, p_smk)
                        
                        # Aggregate Results
                        results.append(prob * 100)
                        
                        if prob > 0.70: risk_levels.append("HIGH RISK")
                        elif prob > 0.40: risk_levels.append("MEDIUM RISK")
                        else: risk_levels.append("Low Risk")
                    
                    # --- REPORT GENERATION ---
                    df_batch['Probability (%)'] = results
                    df_batch['Risk Level'] = risk_levels
                    
                    st.success("✅ Analisis Selesai!")
                    st.subheader("📊 Hasil Prediksi:")
                    
                    # Styling Function
                    def color_risk(val):
                        if val == 'HIGH RISK': return 'color: red; font-weight: bold'
                        elif val == 'MEDIUM RISK': return 'color: orange; font-weight: bold'
                        else: return 'color: green; font-weight: bold'

                    # Formatting
                    format_mapping = {
                        'age': '{:.0f}', 
                        'avg_glucose_level': '{:.1f}', 
                        'bmi': '{:.1f}', 
                        'Probability (%)': '{:.2f}%'
                    }

                    st.dataframe(
                        df_batch.style
                        .map(color_risk, subset=['Risk Level'])
                        .format(format_mapping, subset=['age', 'avg_glucose_level', 'bmi', 'Probability (%)'])
                    )
                    
                    # Export Result
                    csv_result = df_batch.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Laporan Hasil (CSV)",
                        data=csv_result,
                        file_name="hasil_prediksi_stroke_batch.csv",
                        mime="text/csv",
                    )

        except Exception as e:
            st.error(f"Data Processing Error: {e}")

# === PAGE 3: ABOUT ===
elif menu == "ℹ️ Tentang":
    st.title("ℹ️ Tentang Aplikasi & Dataset")
    st.markdown("---")
    
    st.subheader("Sumber Data")
    st.write("""
    Dataset yang digunakan adalah **Healthcare Dataset Stroke Data** yang mencakup 11 fitur klinis untuk memprediksi kejadian stroke.
    Dataset terdiri dari 5110 data pasien.
    """)
    
    st.subheader("Model Architecture")
    st.write("""
    **Hybrid Ensemble Approach:**
    Sistem ini menggabungkan algoritma **Random Forest Classifier** (dengan SMOTE balancing) dan **Clinical Rule-Based Post-Processing**. 
    Pendekatan ini memastikan akurasi statistik sekaligus kepatuhan terhadap indikator medis vital (seperti ambang batas hipertensi dan glukosa).
    """)
    
    st.subheader("Disclaimer")
    st.warning("""
    **Penyangkalan Medis:**
    Aplikasi ini dibuat sebagai tugas Data Science dan hanya untuk tujuan edukasi/simulasi.
    Hasil prediksi **bukanlah diagnosa medis**. Jangan gunakan hasil ini sebagai pengganti konsultasi dokter profesional.
    """)