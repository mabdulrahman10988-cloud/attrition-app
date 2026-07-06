# Employee Attrition Predictor

A machine learning web app that predicts whether an employee is at risk of leaving a company, built with scikit-learn and Streamlit.

**Live demo:** [https://attrition-app-fq8neksxpyf7ygyz8vyu64.streamlit.app/]

## What it does
The app takes an employee's details (job role, overtime, income, satisfaction scores, tenure, etc.) and predicts their risk of leaving, so HR teams can intervene early with at-risk employees.

## Dataset
IBM HR Analytics Employee Attrition dataset (1,470 employees, 35 features). The target is imbalanced — only ~16% of employees left.

## The machine learning story
This project is a case study in why **accuracy is misleading on imbalanced data**.

- A model predicting "everyone stays" would score ~84% accuracy while being useless.
- My first Random Forest scored 84% accuracy but caught only **9% of actual leavers** (recall = 0.09).
- The problem was hidden by accuracy and only revealed by the **confusion matrix** and **recall**.
- I fixed it by **lowering the decision threshold to 0.25** (using `predict_proba`), which raised leaver recall from **9% to 47%** — trading a small accuracy drop for a model that actually catches at-risk employees.

## Techniques used
- Data cleaning (dropped constant/ID columns identified via `nunique()`)
- `ColumnTransformer` to route columns: `OneHotEncoder` for text, `StandardScaler` for numbers
- `Pipeline` bundling preprocessing + model (prevents data leakage)
- `cross_val_score` for trustworthy evaluation
- Confusion matrix + classification report to expose the imbalance problem
- Decision-threshold tuning to optimize for recall on the rare class

## Tech stack
Python, pandas, scikit-learn, Streamlit


