# Customer Churn Prediction and Retention Optimization

## Project Overview

Customer churn presents a significant challenge for
subscription-based businesses, affecting revenue,
profitability, and long-term customer relationships.

This project demonstrates an end-to-end data science
approach to predicting customer churn, identifying
high-risk customer segments, and optimizing retention
strategies through machine learning, statistical
analysis, and economic decision modeling.

The analysis uses 6,000 synthetic customer records
to simulate a telecommunications business environment.

## Technologies and Tools

- Python
- Pandas and NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Jupyter Notebook
- Git and GitHub

## Core Competencies Demonstrated

- Exploratory Data Analysis (EDA)
- Synthetic Data Generation
- Statistical Hypothesis Testing
- Feature Engineering
- Machine Learning Classification
- Hyperparameter Optimization
- Cross-Validation
- Model Explainability
- Customer Risk Segmentation
- Cost-Benefit Analysis
- Business Decision Optimization


## Results
- 6,000 independently simulated customers; 17.77% churn prevalence.
- Selected model: logistic; holdout ROC-AUC 0.7631, average precision 0.4608.
- Accuracy 79.00%, recall 51.17%, precision 42.41% at validation-selected threshold 0.28.
- Simulated net retention value across 1,200 holdout customers: USD 1,821 for targeted outreach, compared with a loss of USD 4,815 for contacting everyone and USD 0 for no outreach. These are simulated estimates, not realized savings.

![Model comparison](figures/models.png)
![ROC curve](figures/roc_curve.png)
![Decision threshold](figures/threshold.png)

## Method
Seeded synthetic data generation; stratified 60/20/20 train/validation/test split; training-only EDA and chi-square test; five-fold training cross-validation with average precision selection and hyperparameter tuning; logistic regression with fold-fitted scaling, random forest, histogram gradient boosting and dummy baseline. Validation selects the outreach threshold; the holdout evaluates the frozen policy. Permutation importance measures predictive dependence, not causality. Risk bands are descriptive, not calibrated guarantees.

## Retention economics
Assume $12 per contact, $180 retained contribution and 25% success among customers who would otherwise churn. Scenario value = $45 times contacted actual churners minus $12 times all contacts. Threshold search uses validation labels only. No intervention was observed or randomized; test these assumptions in a pilot before deployment.

## Data dictionary
All records are fictional. `tenure_months`: subscription age; `monthly_fee`: dollars per month; `outages_90d`, `support_calls_90d`, `late_payments_90d`: event counts; `annual_contract`: binary contract flag; `usage_gb`: simulated usage; `churn`: simulated binary outcome. The generator encodes hypothesized effects and an interaction; usage is a noise feature. No IBM records or course assignment code are included.

## Reproduce
Use Python 3.13 (tested environment dependencies are pinned). From the repository root:

```bash
pip install -r requirements.txt
python src/run_analysis.py
jupyter notebook
```

Open `notebooks/Customer_Churn_Analysis.ipynb`. The script regenerates the dataset, CSV metrics and figures. The PDF is a snapshot of the supplied run.

## Deliverables
- [Notebook](notebooks/Customer_Churn_Analysis.ipynb)
- [Analysis script](src/run_analysis.py)
- [Synthetic dataset](data/customers.csv)
- [Business report](reports/Retention_Report.pdf)
- [Cross-validation results](reports/model_cv_metrics.csv)
- [Holdout metrics](reports/holdout_metrics.csv)
- [Risk segments](reports/risk_segments.csv)
- [Feature importance](reports/feature_importance.csv)
- [Hypothesis test](reports/hypothesis_test.csv)

## Limitations and next steps
Synthetic outcomes reflect assumptions, not actual customer behavior. Random splitting does not validate future time periods. Probability calibration, real-world external validation, intervention experiments and sensitivity analysis are needed before operational use. Do not interpret feature importance or contract associations as causal. Review and understand the code before presenting it.


