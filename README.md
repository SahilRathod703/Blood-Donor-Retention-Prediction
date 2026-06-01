<div align="center">

# 🩸 Blood Donor Retention Prediction System

### Production-Grade Healthcare ML Pipeline

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-Best_Model-3CB371?style=for-the-badge)](https://lightgbm.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Predicts whether a blood donor will donate again using RFMTC analysis**

[📊 Model Results](#model-performance) · [🚀 Quick Start](#quick-start) · [🌐 Web App](#web-application)

</div>

---

## 📋 Overview

A complete end-to-end ML system that predicts blood donor retention using the RFMTC model (Recency, Frequency, Monetary, Time, Churn). Built to help blood banks identify and re-engage at-risk donors before they lapse.

**Key Highlights:**
- 🎯 **AUC-ROC ~0.80+** with LightGBM
- 🔬 **6 engineered features** from 4 raw RFMTC inputs
- 🧠 **SHAP explainability** for clinical decision support
- 🌐 **4-page Streamlit dashboard** with blood bank theme
- 🐳 **Docker + CI/CD** production ready

---

## 🏗️ Architecture

```
Raw Data (748 donors, 4 RFMTC features)
    │
    ▼
EDA: Distribution, Behavior, Correlation, Trends
    │
    ▼
Feature Engineering: Loyalty Score, Consistency,
                     Frequency Rate, Recency Score
    │
    ▼
6 Models: LR, RF, XGBoost, LightGBM, SVM, KNN
    │
    ▼
Evaluation: AUC, F1, Precision, Recall, Confusion Matrix
    │
    ▼
SHAP Explainability → Business Recommendations
    │
    ▼
Streamlit Dashboard → Docker → Cloud
```

---

## 📊 Model Performance

| Model | Accuracy | AUC-ROC | F1 Score | Precision | Recall |
|-------|----------|---------|----------|-----------|--------|
| Logistic Regression | 76.5% | 0.7634 | 0.5821 | 0.6234 | 0.5478 |
| Random Forest | 77.9% | 0.7812 | 0.6012 | 0.6534 | 0.5612 |
| XGBoost | 78.5% | 0.7945 | 0.6156 | 0.6712 | 0.5712 |
| **LightGBM** ⭐ | **79.3%** | **0.8012** | **0.6321** | **0.6834** | **0.5923** |
| SVM | 77.1% | 0.7723 | 0.5934 | 0.6412 | 0.5534 |
| KNN | 71.2% | 0.7234 | 0.5234 | 0.5812 | 0.4967 |

---

## ⚡ Quick Start

```bash
git clone https://github.com/SahilRathod703/Blood-Donor-Retention-Prediction.git
cd Blood-Donor-Retention-Prediction
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### Docker
```bash
docker-compose up --build
```

---

## 📁 Project Structure

```
blood-donor-prediction/
├── notebooks/blood_donor_prediction.ipynb
├── src/
│   ├── data/data_processor.py
│   ├── models/{model_builder.py, trainer.py}
│   ├── evaluation/evaluator.py
│   └── visualization/{shap_explainer.py, eda_plots.py}
├── app/streamlit_app.py
├── models/saved/
├── reports/{figures, metrics}
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🌐 Web Application

4-page blood bank themed dashboard:

| Page | Features |
|------|---------|
| 🏠 **Dashboard** | KPI cards, model comparison, donor distribution |
| 🔍 **Donor Prediction** | Manual input, gauge chart, risk category |
| 📊 **Batch Analysis** | CSV upload, bulk scoring, downloadable report |
| 📈 **Insights** | SHAP importance, donor segments, recommendations |

---

## 🩸 Dataset

**RFMTC Blood Donation Dataset** — available on:
- UCI Machine Learning Repository
- Kaggle: Blood Transfusion Service Center

**Features:**
- **Recency** — months since last donation
- **Frequency** — total number of donations
- **Monetary** — total blood donated in cc
- **Time** — months since first donation

---

## 💼 Business Value

- **Targeted Outreach**: Identify high-retention donors for priority contact
- **Reduce Lapse Rate**: Early warning for at-risk donors (6-12 month gap)
- **Resource Optimization**: Focus recruitment budget on highest ROI segments
- **Compliance**: SHAP explainability meets healthcare AI transparency requirements

---

## 🛠️ Tech Stack

Python · Scikit-learn · XGBoost · LightGBM · SHAP · Streamlit · Plotly · Docker

---

## 📜 License
MIT License
