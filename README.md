# Customer Churn Prediction System 📉

## 📌 Project Overview
This project is an industry-oriented Machine Learning pipeline designed to predict customer churn (the likelihood of a customer leaving a service). [cite_start]It identifies high-risk customers based on behavioral signals like support tickets, tenure, and contract status, allowing businesses to take proactive retention actions [cite: 4, 8, 408-410].

## 🛠️ Tech Stack
* **Language:** Python 3.11+
* [cite_start]**ML Model:** Random Forest Classifier (with balanced class weights) [cite: 422]
* [cite_start]**Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib [cite: 86]
* [cite_start]**Evaluation:** Precision, Recall, and F1-Score [cite: 423-425]

## 🏗️ Project Architecture
The pipeline follows a modular workflow:
1. [cite_start]**Data Generation:** Simulating 2,000 customer records with specific churn drivers[cite: 14, 137].
2. [cite_start]**Preprocessing:** Feature selection and handling data imbalance[cite: 431].
3. [cite_start]**Modeling:** Training a Random Forest to distinguish between churners and loyalists [cite: 55-56].
4. [cite_start]**Explainability:** Visualizing feature importance to find business drivers [cite: 4, 426-428].

## 📊 Key Results & Insights
* [cite_start]**Top Driver:** Support Tickets and Contract Status were found to be the strongest predictors of churn[cite: 428].
* [cite_start]**Business Metric:** The model focuses on **Recall** to ensure at-risk customers are not missed by the retention team[cite: 425].



## 🚀 How to Run
1. **Clone the Repo:**
   `git clone https://github.com/AnindyaSundarLayek/Customer-Churn-Prediction.git`
2. **Setup Environment:**
   `python -m venv .venv`
   `.\.venv\Scripts\activate`
3. **Install Dependencies:**
   `pip install -r requirements.txt`
4. **Run Simulation:**
   `python src/predict.py`

## 🌍 Industry Use Cases
[cite_start]This model maps directly to retention strategies in **Telecom, SaaS, and Fintech** sectors where reducing churn by even 5% can significantly increase long-term revenue [cite: 133, 395-397].