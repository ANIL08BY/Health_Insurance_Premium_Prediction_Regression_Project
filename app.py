import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Sağlık Sigortası Primi Tahmini", page_icon="🏥", layout="centered")

# Hugging Face Model Repo ID'si
HF_REPO_ID = "Anl08By/Health_Insurance_Premium_Prediction"

MODEL_FILES = {
    "Gradient Boosting": "Gradient_Boosting.joblib",
    "Random Forest Regressor": "Random_Forest.joblib",
    "XGBRegressor": "XGBRegressor.joblib",
    "Deep Learning (ANN)": "ANN_Model.keras",
    "Ridge": "Ridge.joblib",
    "Linear Regression": "Linear_Regression.joblib",
    "KNeighbors Regressor": "KNeighbors.joblib",
    "Decision Tree": "Decision_Tree.joblib",
    "Extra Tree": "Extra_Tree.joblib",
    "ElasticNet": "ElasticNet.joblib",
    "Lasso": "Lasso.joblib"
}

@st.cache_resource
def load_preprocessors():
    scaler_path = hf_hub_download(repo_id=HF_REPO_ID, filename="scaler.joblib")
    cols_path = hf_hub_download(repo_id=HF_REPO_ID, filename="feature_columns.joblib")
    return joblib.load(scaler_path), joblib.load(cols_path)

@st.cache_resource
def load_selected_model(model_name):
    filename = MODEL_FILES[model_name]
    model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    if filename.endswith(".keras"):
        return tf.keras.models.load_model(model_path)
    return joblib.load(model_path)

st.title("🏥 Sağlık Sigortası Primi Tahmin Uygulaması")
st.write("Sigortalı adayının demografik ve sağlık bilgilerini girerek yıllık tahmini poliçe tutarını (USD) hesaplayın.")

selected_model_name = st.selectbox("Tahmin Modelini Seçin", list(MODEL_FILES.keys()))

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Yaş (age)", 18, 80, 32)
    sex = st.selectbox("Cinsiyet (sex)", ["female", "male"])
    bmi = st.number_input("Vücut Kitle İndeksi (BMI)", min_value=14.0, max_value=55.0, value=26.5, step=0.1)

with col2:
    children = st.selectbox("Çocuk Sayısı (children)", [0, 1, 2, 3, 4, 5], index=0)
    smoker_label = st.selectbox("Sigara Kullanımı (smoker)", ["Hayır (no)", "Evet (yes)"])
    region = st.selectbox("Bölge (region)", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Sigorta Primini Hesapla", type="primary"):
    scaler, feature_columns = load_preprocessors()
    model = load_selected_model(selected_model_name)

    # Notebook'taki Feature Engineering adımları
    smoker = 1 if "yes" in smoker_label else 0
    is_obese = 1 if bmi >= 30.0 else 0
    obese_smoker = is_obese * smoker
    bmi_age_ratio = bmi / age
    has_children = 1 if children > 0 else 0

    input_dict = {
        'age': age,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'is_obese': is_obese,
        'obese_smoker': obese_smoker,
        'bmi_age_ratio': bmi_age_ratio,
        'has_children': has_children,
        'sex_male': (sex == "male"),
        'region_northwest': (region == "northwest"),
        'region_southeast': (region == "southeast"),
        'region_southwest': (region == "southwest"),
        'age_group_Adult': (30 < age <= 45),
        'age_group_Middle_Aged': (45 < age <= 60),
        'age_group_Senior': (age > 60)
    }

    input_df = pd.DataFrame([input_dict])
    input_df = input_df.reindex(columns=feature_columns, fill_value=False)

    scaled_input = scaler.transform(input_df)

    if selected_model_name == "Deep Learning (ANN)":
        pred_log = float(model.predict(scaled_input, verbose=0).flatten()[0])
    else:
        pred_log = float(model.predict(scaled_input)[0])

    # Eğitimde np.log(y) kullanıldığı için np.exp ile gerçek tutara çeviriyoruz
    predicted_charge = np.exp(pred_log)
    st.success(f"**{selected_model_name}** Tahmini Yıllık Sigorta Primi: **${predicted_charge:,.2f}**")