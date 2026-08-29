# 🚢 Titanic Survival Prediction using Ensemble Methods

An end-to-end machine learning project evaluating **Decision Trees**, **Bagging Classifiers**, and **Random Forests** to predict passenger survival on the Titanic dataset using `scikit-learn`.

---

## 📌 Project Overview & Objective
The goal of this project is to predict passenger survival based on demographic and voyage features (such as age, sex, ticket class, and fare). It explores ensemble techniques to demonstrate how bootstrapped aggregation and feature subspace sampling improve model performance and stability over single estimators.

---

## 📊 Performance Benchmark

| Model | Base Estimator | Accuracy / Performance Metric |
| :--- | :--- | :--- |
| **Random Forest** | Decision Tree (Ensemble) | **83.15%** *(OOB Score)* / **81.72%** *(Test Accuracy)* |
| **Bagging Classifier** | Logistic Regression | **79.48%** *(Test Accuracy)* |
| **Bagging Classifier** | Decision Tree | **76.87%** *(Test Accuracy)* |

---

## 🛠️ Key Techniques & Workflow
* **Data Preprocessing:** Imputed missing values in `age` (median) and `embarked` (most frequent).
* **Feature Encoding:** Encoded categorical features (`sex`, `embarked`) using `OrdinalEncoder`.
* **Leakage Prevention:** Fitted all imputers and encoders strictly on the training set before transforming test data.
* **Ensemble Learning:** Evaluated single decision tree baseline performance against aggregated ensembles (Bagging & Random Forest).

---

## 💻 Tech Stack & Requirements
* **Language:** Python 3.x
* **Libraries:** `pandas`, `seaborn`, `matplotlib`, `scikit-learn`

### Installation
```bash
pip install pandas seaborn matplotlib scikit-learn
