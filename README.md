# Machine Learning Classifiers: Credit Worthiness & Disease Recurrence

This repository contains two independent, end-to-end Machine Learning classification projects implemented in Jupyter Notebooks. Both implementations follow rigorous data processing workflows—including feature engineering, categorical encoding, feature scaling, and multi-model benchmarking.

## 📂 Repository Contents

* **`CreditWorthy_final.ipynb`**: A binary classification model designed to assess bank customer creditworthiness based on financial indicators.
* **`DiseaseClassifier_Final.ipynb`**: A medical predictive modeling project evaluating breast cancer recurrence using patient demographic and clinical data.

---

## 💳 Project 1: Credit Worthiness Assessment (`CreditWorthy_final.ipynb`)

### 📌 Project Overview
This project simulates bank customer financial attributes to build a binary classification pipeline determining whether an applicant is "Creditworthy" (`1`) or "Not Creditworthy" (`0`). The labeling strategy introduces an explicit conditional logical boundary to test how effectively different classification models handle deterministic risk rules.

### ⚙️ Workflow & Technical Highlights
* **Data Simulation**: Synthesized 100 customer profiles tracking `Income`, `Debt`, `PaymentHistory` (0–3 defaults), and `Employment_Years`.
* **Feature Engineering**: Derived a custom domain feature—**Debt-to-Income Ratio (`Debt_Income_Ratio`)**—to boost predictive performance.
* **Data Preparation**: Utilized Scikit-Learn’s `StandardScaler` to handle magnitude variations across features before passing them to the linear models.
* **Models Evaluated**: Logistic Regression, Decision Tree Classifier, and Random Forest Classifier.

### 📊 Model Performance Comparison
Evaluated on a 30% holdout test dataset:

| Metric | Logistic Regression | Decision Tree | Random Forest |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 80.0% | 90.0% | **90.0%** |
| **Precision (Class 1)** | 100% | 100% | **100%** |
| **Recall (Class 1)** | 40.0% | 70.0% | **70.0%** |
| **F1-Score (Class 1)**| 57.1% | 82.3% | **82.3%** |
| **ROC-AUC Score** | **98.0%** | 85.0% | 97.5% |

* **Key Finding**: While Random Forest and Decision Trees reached the highest overall accuracy (90%), **Logistic Regression achieved a near-perfect ROC-AUC (98%)**, demonstrating superior probabilistic separation across risk groups.

---

## 🧬 Project 2: Breast Cancer Recurrence Classifier (`DiseaseClassifier_Final.ipynb`)

### 📌 Project Overview
Using clinical datasets sourced directly from the **UCI Machine Learning Repository (ID: 14)**, this notebook constructs a classification ecosystem to forecast tumor recurrence events (`recurrence-events` vs. `no-recurrence-events`). 

### ⚙️ Workflow & Technical Highlights
* **Automated Data Retrieval**: Fetches clinical feature metrics directly from the UCI repository using `ucimlrepo`.
* **Categorical Encoding**: Transformed descriptive non-numeric entries (e.g., age intervals, menopause status, and margins) into sparse mathematical vectors via One-Hot Encoding (`pd.get_dummies`), resulting in a 31-column feature space.
* **Target Stratification**: Employed stratified sampling (`stratify=y`) during the `train_test_split` phase to keep minority-class target frequencies uniform across experimental distributions.
* **Models Benchmarked**: Random Forest, XGBoost Classifier (`XGBClassifier`), Logistic Regression, and Support Vector Machines (`SVC`).

### 📊 Model Performance Benchmark

| Rank | Model Classifier | Validation Accuracy |
| :--- | :--- | :--- |
| **1** | **Random Forest** | **74.42%** |
| **2** | Logistic Regression | 69.77% |
| **3** | Support Vector Machine (SVM) | 69.77% |
| **4** | XGBoost (XGB) | 68.60% |

* **Key Finding**: Ensemble methods (**Random Forest**) outmatched standard gradient-boosted and linear configurations, yielding an optimal F1-score landscape across complex medical features.

---

## 🛠️ Requirements & Installation

To run these notebooks locally, clone this repository and install the necessary dependencies:

```bash
# Clone the repository
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name

# Install required packages
pip install pandas numpy scikit-learn xgboost ucimlrepo
