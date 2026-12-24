# 🏥 Health Insurance Premium Prediction (Sağlık Sigortası Primi Tahmini)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-health-insurance-prediction.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-green)

Bireylerin yaş, cinsiyet, Vücut Kitle İndeksi (BMI), çocuk sayısı, sigara kullanım alışkanlığı ve yaşadıkları bölge bilgilerine dayanarak yıllık tahmini sağlık sigortası poliçe maliyetini (USD) hesaplayan Makine Öğrenmesi ve Derin Öğrenme projesidir.

🔗 **Canlı Uygulama (Live Demo):** [https://anil-health-insurance-prediction.streamlit.app/](https://anil-health-insurance-prediction.streamlit.app/)

---

## 📌 Proje Özeti ve Özellik Mühendisliği (Feature Engineering)

Sağlık harcamalarındaki doğrusal olmayan risk çarpanlarını yakalayabilmek için veri setine özel öznitelikler eklenmiştir:

- **Hedef Değişken Dönüşümü:** Sigorta primlerindeki (`charges`) yüksek çarpıklığı stabilize etmek için modeller $\ln(y)$ dönüşümüyle eğitilmiş, kullanıcı arayüzünde $\exp(\hat{y})$ ile gerçek USD tutarına dönüştürülmüştür.
- **Risk Etkileşim Özellikleri:**
  - `is_obese`: Vücut Kitle İndeksinin klinik obezite sınırında ($\text{BMI} \ge 30$) olma durumu
  - `obese_smoker`: Sigara kullanımı ve obezitenin birleşik yüksek risk etkileşimi ($\text{is\_obese} \times \text{smoker}$)
  - `bmi_age_ratio`: Yaş başına düşen BMI oranı ($\text{bmi} / \text{age}$)
  - `has_children`: Bakmakla yükümlü olunan çocuk varlığı
  - `age_group`: Yaşa bağlı risk segmentasyonu (_Adult_, _Middle_Aged_, _Senior_)

---

## 🤖 Kullanılan Modeller (11 Farklı Model)

Canlı Streamlit arayüzünde kullanıcı tarafından seçilebilen **10 Geleneksel Makine Öğrenmesi** modeli ve **1 Derin Öğrenme (ANN)** modeli yer almaktadır:

1. **Gradient Boosting Regressor**
2. **Random Forest Regressor**
3. **XGBRegressor**
4. **Deep Learning (Keras / TensorFlow ANN)**
5. **Ridge Regression**
6. **Linear Regression**
7. **K-Neighbors Regressor (KNN)**
8. **Decision Tree Regressor**
9. **Extra Tree Regressor**
10. **ElasticNet**
11. **Lasso Regression**

> **Mimari Notu:** Tüm eğitilmiş modeller ve ön işleme nesneleri **Hugging Face Model Hub** üzerinde barındırılmakta olup Streamlit Cloud üzerinde dinamik olarak yüklenmektedir.

---

## 📂 Depo Yapısı

```text
├── Health_Insurance_Premium_Prediction_Regression_Project_Solution.ipynb  # EDA, FE ve model eğitimi
├── app.py                                                        # Streamlit web uygulaması
├── requirements.txt                                              # Gerekli Python kütüphaneleri
└── README.md                                                     # Proje dokümantasyonu
```

---

## 🚀 Yerel Kurulum (Local Setup)

Projeyi kendi bilgisayarınızda çalıştırmak için:

```bash
git clone https://github.com/ANIL08BY/Health_Insurance_Premium_Prediction_Regression_Project.git
cd Health_Insurance_Premium_Prediction_Regression_Project
pip install -r requirements.txt
streamlit run app.py
```
