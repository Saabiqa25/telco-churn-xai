# Telecom churn prediction with explainable AI

Five models compared on the IBM Telco data; the best-balanced one is deployed in a Streamlit dashboard with SHAP, LIME and Deep SHAP explanations. Final-year project.

![Deployed dashboard, batch scoring view](figures/dashboard.jpg)

## Problem

Telecom operators lose revenue to churn, but black-box models are hard for retention teams to trust. The goal was an accurate churn model whose individual predictions a non-technical user can understand.

## Approach

Followed CRISP-DM on the public [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset (about 7,000 customers):

1. **Preparation:** cleaning, encoding, scaling, and SMOTE for class imbalance (`01_main_preprocessing.ipynb`).
2. **Modelling:** logistic regression, random forest, XGBoost, an MLP (Keras) and an SVM. Each was tuned with grid search and decision-threshold tuning (`0X_Optimization_*.ipynb`), then refit and evaluated (`0X.1_Final_*.ipynb`).
3. **Explainability:** global and per-customer explanations with SHAP, LIME and Deep SHAP.
4. **Deployment:** a Streamlit + Plotly dashboard with single-customer and batch scoring, model evaluation and explanation views (`app.py`).

The SVM was chosen for deployment on its balance of recall, precision and stability rather than the highest single metric.

## Results (final model comparison)

| Model | Metric | Value |
|---|---|---|
| SVM (deployed) | ROC-AUC | 0.856 |
| SVM (deployed) | Recall / precision | 0.72 / 0.60 |
| Logistic regression | Recall (highest of the five) | 0.821 |

![Deep SHAP summary of churn drivers](figures/deep_shap/deep_shap_summary_beeswarm_test.png)

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app loads the deployed SVM from `models/svm/` and the sample files in `data/`. The notebooks expect the processed splits in `data/processed/`; adjust the file paths at the top of each notebook if you move them.

## Repository layout

```
app.py                Streamlit dashboard
notebooks/            preprocessing, tuning and final models (LR, RF, XGBoost, MLP, SVM)
models/svm/           deployed model, scaler, feature names, decision threshold
data/                 IBM Telco data, processed splits and dashboard sample files
figures/              dashboard screenshot, model comparison, Deep SHAP plots
```

## My role

Sole author: data preparation, all five models, tuning, explainability and the dashboard.
