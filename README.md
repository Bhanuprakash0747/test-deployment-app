# Adult Income Classification ML Project

## Problem Statement
Predict whether a person's income exceeds 50K per year using demographic data.

## Dataset
Adult Census Income Dataset from Kaggle  
Contains demographic and employment details.

## Models Used
- Logistic Regression
- Decision Tree
- KNN
- Naive Bayes
- Random Forest
- XGBoost

## Evaluation Metrics

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|------|----------|-----|----------|-------|----|-----|
| Logistic Regression | 0.822 | 0.859 | 0.744 | 0.460 | 0.568 | 0.486 |
| Decision Tree | 0.813 | 0.752 | 0.631 | 0.630 | 0.631 | 0.505 |
| KNN | 0.825 | 0.858 | 0.676 | 0.596 | 0.633 | 0.521 |
| Naive Bayes | 0.798 | 0.859 | 0.709 | 0.347 | 0.466 | 0.394 |
| Random Forest | 0.855 | 0.906 | 0.750 | 0.645 | 0.694 | 0.603 |
| XGBoost | 0.868 | 0.926 | 0.772 | 0.681 | 0.724 | 0.640 |

## Observations
- XGBoost performed best overall
- Random Forest also strong
- Naive Bayes weakest due to feature dependency assumptions

## Deployment
Deployed using Streamlit Community Cloud
