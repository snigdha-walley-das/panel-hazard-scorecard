# panel-hazard-scorecard# panel-hazard-scorecard
# Longitudinal Credit Risk & Panel Hazard Scorecard

**Author:** Snigdha Das, Ph.D.  
**Tools:** Python (`pandas`, `statsmodels`, `xgboost`, `scikit-learn`), SQL (`DuckDB`)

## Objective
Model single-family mortgage default risk over a 36-month longitudinal loan-level panel ($N = 12,000$ loans; ~380,000+ loan-month observations) and quantify portfolio sensitivity under macroeconomic unemployment shocks.

## Methodology & Validation (SR 11-7 Aligned)
1. **SQL Cohort & Window Feature Engineering:** Used `DuckDB` SQL window functions (`LAG`, `PARTITION BY`) to construct vintage delinquency summaries and lagged macroeconomic indicators.
2. **Discrete-Time Hazard GLM vs. XGBoost:** Trained a parametric logistic hazard benchmark alongside a gradient-boosted challenger model, validating out-of-time performance on holdout origination vintages via **ROC-AUC** and **Kolmogorov-Smirnov (KS)** statistics.
3. **Macroeconomic Stress Testing:** Simulated a +3.0 percentage point unemployment shock to project stressed annualized default hazard curves across loan age.

![Mortgage Stress Hazard Curve](mortgage_stress_hazard_curve.png)
