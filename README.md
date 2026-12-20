# Customer Churn Prediction & Retention Intelligence System

End-to-end machine learning project that predicts which telecom customers are likely to churn, estimates churn probability, explains the drivers, and recommends retention actions. The decision threshold is chosen by expected business value rather than by default.

**Status: work in progress.** No model results are reported yet. This README is updated as each milestone is completed and verified.

## Business problem

A telecom company is losing subscribers. It has a limited retention budget, so it needs to know which customers to contact and what to offer. The system ranks customers by churn probability, assigns risk tiers, explains each prediction, and suggests a retention action.

## Dataset

IBM's extended Telco customer churn sample: a fictional telecom with 7,043 California customers. The raw data file is not stored in this repository. Download and verification instructions will be added once data ingestion is implemented.

## Exploratory data analysis

Findings from `notebooks/02_eda.ipynb`, computed on the 7,043-customer IBM Telco sample (simulated data; copy obtained from a third-party repository). About 1 in 4 customers churned (1,869, or 26.5%), so accuracy alone would be a poor metric. All results are descriptive: the dataset records what customers chose, not what happens when a company changes their choice, so none of these patterns are causal claims.

**Churn rate by contract type**

![Churn rate by contract type](reports/figures/churn_by_contract.png)

Month-to-month customers are 55% of the base but account for 1,655 of the 1,869 churners (about 89%). The gap persists within every tenure band.

**Churn rate by months as a customer**

![Churn rate by tenure](reports/figures/churn_by_tenure.png)

Each bar is the share of customers at that tenure who are churners (not a first-year survival rate). Bands have unequal widths, and the 11 customers with zero tenure are omitted.

**Churn rate by monthly-charges quartile and internet type**

![Churn rate by price band and internet type](reports/figures/churn_by_price_and_internet.png)

Across all customers churn rises with the bill, but within each internet type it falls as the bill rises, and fiber customers churn far more than DSL customers at comparable bills. Cells with fewer than 100 customers are omitted. A likely explanation is that higher bills within a type reflect more add-on services, which go with lower churn; this has not been tested.

**What leavers said**

![Stated reasons for leaving](reports/figures/churn_top_reasons.png)

Stated reasons are what customers said when leaving, not measured causes. No reason exceeds about 10% of churners, and the top ten cover about 75%. This column exists only for churners, so it informs retention actions and is never used as a model input.

**Other verified findings**
- Electronic-check payers churn at 45.3% against 15.2–19.1% for other methods, and this gap holds within each contract type.
- Customers without Online Security (41.8% vs 14.6%) or Tech Support (41.6% vs 15.2%) churn far more.

**Leakage decisions.** `Churn Reason` (present only for churners) and `Churn Score` are excluded from model inputs. Churn Score separates the classes almost perfectly (single-column AUC 0.942, with churners never below 65 and stayers never above 80), which suggests it was built with knowledge of the outcome.

**Data handling.** The raw dataset is not committed. Notebook outputs contain aggregates only.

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
