# Customer Churn Prediction & Retention Intelligence System

End-to-end machine learning project that predicts which telecom customers are likely to churn, estimates churn probability, explains the drivers, and recommends retention actions. The decision threshold is chosen by expected business value rather than by default.

**Status: work in progress.** No model results are reported yet. This README is updated as each milestone is completed and verified.

## Business problem

A telecom company is losing subscribers. It has a limited retention budget, so it needs to know which customers to contact and what to offer. The system ranks customers by churn probability, assigns risk tiers, explains each prediction, and suggests a retention action.

## Dataset

IBM's extended Telco customer churn sample: a fictional telecom with 7,043 California customers. The raw data file is not stored in this repository. Download and verification instructions will be added once data ingestion is implemented.

## Planned approach

- Data validation and a leakage audit (outcome-related columns such as churn reason and churn score are excluded from the model features)
- Exploratory data analysis translated into business insights
- A single scikit-learn pipeline (preprocessing + model) so training and prediction use identical logic
- Comparison of Logistic Regression, Decision Tree, Random Forest and, if justified, XGBoost
- Evaluation beyond accuracy: precision, recall, F1, ROC-AUC, precision-recall curve, cross-validation
- Cost-sensitive threshold selection with adjustable, clearly labelled cost assumptions
- Explainability with feature importance and SHAP
- A Streamlit app for interactive predictions

## Limitations (known so far)

- The data is simulated, so real-world performance cannot be inferred from it.
- IBM's documentation describes the churn window inconsistently (last month vs this quarter), so this project predicts which customer profiles resemble past churners, not churn within a fixed future window.
- Customer lifetime value in the data has no stated currency or horizon; business cost assumptions will be explicit and adjustable.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn, Streamlit, pytest, Git.

## License

To be decided.
