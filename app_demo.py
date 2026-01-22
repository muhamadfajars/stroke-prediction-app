import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="Sistem Prediksi Stroke",
    page_icon="favicon.png", # Pastikan file gambar ini ada di folder
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS HACK: SIDEBAR FIXED (DARK MODE) ---
st.markdown(
    """
    <style>
        /* Mengunci lebar sidebar */
        section[data-testid="stSidebar"] {
            width: 300px !important;
        }
        /* Menyembunyikan handle resize */
        div[data-testid="stSidebarUserContent"] + div {
            display: none;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- 2. LOAD MODEL ---
# Karena Anda pakai Opsi B, pastikan nama filenya sesuai dengan yang Anda simpan di Colab
model_filename = 'stroke_prediction_pipeline_smote.pkl' 

try:
    pipeline = joblib.load(model_filename)
except FileNotFoundError:
    # Fallback jika nama file masih yang lama
    try:
        pipeline = joblib.load('stroke_prediction_pipeline.pkl')
    except FileNotFoundError:
        st.error(f"❌ File model '{model_filename}' atau 'stroke_prediction_pipeline.pkl' tidak ditemukan.")
        st.stop()

# --- 3. SIDEBAR MENU ---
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
    with st.expander("📌 Info Aplikasi"):
        st.caption("""
        **Stroke Prediction AI**
        Tugas Data Science.
        Model: Random Forest (SMOTE).
        """)

# --- 4. MAIN CONTENT ---

# === HALAMAN 1: PREDIKSI SATUAN (PERORANGAN) ===
if menu == "🩺 Prediksi Stroke":
    st.title("🩺 Analisa Risiko Stroke (Perorangan)")
    st.info("Silakan masukkan data klinis pasien untuk mendapatkan estimasi risiko.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1️⃣ Data Demografis")
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.slider("Umur (Tahun)", 0, 100, 45)
        ever_married = st.selectbox("Pernah Menikah?", ["Yes", "No"])
        work_type = st.selectbox("Tipe Pekerjaan", 
                                 ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
        residence_type = st.selectbox("Tipe Tempat Tinggal", ["Urban", "Rural"])

    with col2:
        st.subheader("2️⃣ Data Kesehatan")
        bmi = st.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=60.0, value=25.0, step=0.1,
                              help="Berat normal: 18.5 - 24.9. Obesitas: > 30")
        avg_glucose_level = st.number_input("Rata-rata Gula Darah (mg/dL)", min_value=50.0, max_value=300.0, value=90.0, step=0.1,
                                            help="Normal puasa: <100 mg/dL. Diabetes: >126 mg/dL")
        smoking_status = st.selectbox("Status Merokok", 
                                      ["never smoked", "formerly smoked", "smokes", "Unknown"])
        
        st.write("Reference Penyakit Bawaan:")
        c1, c2 = st.columns(2)
        with c1:
            hypertension = st.checkbox("Ada Hipertensi?")
        with c2:
            heart_disease = st.checkbox("Ada Sakit Jantung?")

    input_data = pd.DataFrame({
        'gender': [gender],
        'age': [age],
        'hypertension': [1 if hypertension else 0],
        'heart_disease': [1 if heart_disease else 0],
        'ever_married': [ever_married],
        'work_type': [work_type],
        'Residence_type': [residence_type],
        'avg_glucose_level': [avg_glucose_level],
        'bmi': [bmi],
        'smoking_status': [smoking_status]
    })

    if st.button("🔍 Analisa Risiko Sekarang", type="primary", use_container_width=True):
        try:
            # --- LOGIKA MURNI (TANPA TRIK) ---
            probability = pipeline.predict_proba(input_data)[0][1]
            prob_percent = probability * 100
            
            st.markdown("---")
            st.subheader("📊 Hasil Analisa AI")
            
            # --- VISUALISASI GAUGE CHART (SPEEDOMETER) ---
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob_percent,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Probabilitas Risiko Stroke (%)", 'font': {'size': 24}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                    'bar': {'color': "white", 'thickness': 0.3},
                    'bgcolor': "black",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 15], 'color': "#00cc96"},   # Hijau
                        {'range': [15, 50], 'color': "#ffa15a"},  # Oranye
                        {'range': [50, 100], 'color': "#ef553b"}  # Merah
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 4},
                        'thickness': 0.75,
                        'value': prob_percent
                    }
                }
            ))
            
            st.plotly_chart(fig, use_container_width=True)

            # --- TEKS PENJELASAN ---
            if probability > 0.50:
                st.error(f"⚠️ **STATUS: BAHAYA (HIGH RISK)**")
                st.write("Sistem mendeteksi pola data yang sangat mirip dengan pasien stroke.")
                st.warning("**Saran:** Segera konsultasi ke dokter saraf.")
                
            elif probability > 0.15:
                st.warning(f"⚠️ **STATUS: WASPADA (MEDIUM RISK)**")
                st.write(f"Angka {prob_percent:.1f}% ini **di atas rata-rata** populasi normal (5%).")
                st.info("**Saran:** Kurangi gula/garam, berhenti merokok, dan olahraga rutin.")
                
            else:
                st.success(f"✅ **STATUS: AMAN (LOW RISK)**")
                st.write("Profil kesehatan Anda terlihat baik.")
        
        except Exception as e:
            st.error(f"Terjadi kesalahan sistem: {e}")

# === HALAMAN 2: BATCH PREDICTION (CLEAN & RAPI) ===
elif menu == "📂 Upload CSV (Batch)":
    st.title("📂 Batch Prediction (Banyak Data)")
    st.info("Upload file CSV berisi data banyak pasien. Sistem akan otomatis membersihkan data kotor sebelum prediksi.")
    
    with st.expander("ℹ️ Lihat Format Kolom CSV yang Dibutuhkan"):
        st.write("Pastikan file CSV Anda memiliki kolom-kolom berikut:")
        st.code("gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status")

    uploaded_file = st.file_uploader("Upload file CSV Anda di sini:", type=["csv"])

    if uploaded_file is not None:
        try:
            # 1. BACA CSV
            df_batch = pd.read_csv(uploaded_file)
            st.write(f"✅ Berhasil memuat **{len(df_batch)} data pasien**.")
            
            with st.expander("🔍 Preview Data Asli"):
                st.dataframe(df_batch.head())

            if st.button("⚡ Jalankan Prediksi Batch"):
                with st.spinner('Sedang membersihkan & menganalisis data...'):
                    
                    required_cols = ['gender', 'age', 'hypertension', 'heart_disease', 'ever_married', 
                                     'work_type', 'Residence_type', 'avg_glucose_level', 'bmi', 'smoking_status']
                    
                    missing_cols = [col for col in required_cols if col not in df_batch.columns]
                    
                    if missing_cols:
                        st.error(f"❌ Error: Kolom berikut tidak ditemukan di CSV: {missing_cols}")
                    else:
                        # 3. SANITASI DATA
                        cols_numeric = ['age', 'avg_glucose_level', 'bmi']
                        for col in cols_numeric:
                            df_batch[col] = pd.to_numeric(df_batch[col], errors='coerce')
                            
                        cols_cat = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
                        for col in cols_cat:
                            df_batch[col] = df_batch[col].astype(str)

                        # Isi Kosong untuk TAMPILAN (agar tidak ada 'None')
                        if df_batch['bmi'].isna().sum() > 0:
                            median_bmi = df_batch['bmi'].median()
                            df_batch['bmi'] = df_batch['bmi'].fillna(median_bmi)
                        
                        for col in cols_cat:
                            df_batch[col] = df_batch[col].replace('nan', 'Unknown')

                        # 4. PREDIKSI
                        X_batch = df_batch[required_cols]
                        probs = pipeline.predict_proba(X_batch)[:, 1]
                        
                        # 5. FORMAT HASIL
                        df_batch['Probability (%)'] = (probs * 100)
                        
                        def get_label(p):
                            if p > 0.50: return "HIGH RISK"
                            elif p > 0.15: return "MEDIUM RISK"
                            else: return "Low Risk"
                            
                        df_batch['Risk Level'] = [get_label(p) for p in probs]
                        
                        st.success("Analisis Selesai!")
                        st.subheader("📊 Hasil Prediksi:")
                        
                        # Formatting Tampilan
                        def color_risk(val):
                            color = 'green' if val == 'Low Risk' else 'orange' if val == 'MEDIUM RISK' else 'red'
                            return f'color: {color}; font-weight: bold'

                        format_mapping = {
                            'age': '{:.0f}',
                            'avg_glucose_level': '{:.1f}',
                            'bmi': '{:.1f}',
                            'Probability (%)': '{:.2f}%'
                        }

                        st.dataframe(
                            df_batch.style
                            .applymap(color_risk, subset=['Risk Level'])
                            .format(format_mapping, subset=['age', 'avg_glucose_level', 'bmi', 'Probability (%)'])
                        )

                        # DOWNLOAD
                        csv_result = df_batch.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Hasil Analisis (CSV)",
                            data=csv_result,
                            file_name="hasil_prediksi_stroke.csv",
                            mime="text/csv",
                        )

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")

# === HALAMAN 3: TENTANG ===
elif menu == "ℹ️ Tentang":
    st.title("ℹ️ Tentang Aplikasi & Dataset")
    st.markdown("---")
    
    st.subheader("Faktor Risiko Utama")
    st.write("Berdasarkan analisis model AI, faktor yang paling mempengaruhi prediksi stroke adalah:")
    st.write("1. **Umur (37.5%)** - Semakin tua semakin berisiko.")
    st.write("2. **BMI (17.7%)** - Obesitas meningkatkan risiko.")
    st.write("3. **Gula Darah (16.2%)** - Diabetes adalah pemicu kuat.")
    
    st.subheader("Sumber Data")
    st.write("Dataset: Healthcare Dataset Stroke Data (5110 Pasien).")
    
    st.warning("**Disclaimer Medis:** Aplikasi ini hanya alat bantu skrining awal (edukasi), bukan pengganti diagnosa dokter profesional.")