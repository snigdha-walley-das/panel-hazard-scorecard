install.packages("reticulate")
# ==============================================================================
# Longitudinal Credit Risk & Panel Hazard Scorecard (Freddie Mac Style)
# Author: Snigdha Das, Ph.D.
# Stack: Python (pandas, statsmodels, xgboost, scikit-learn) + SQL (DuckDB)
# ==============================================================================

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, roc_curve

np.random.seed(42)

# ------------------------------------------------------------------------------
# 1. SIMULATE REALISTIC FREDDIE MAC LOAN ORIGINATION & MONTHLY PANEL DATA
# ------------------------------------------------------------------------------
n_loans = 12000
max_months = 36  # 3-year longitudinal performance window (2022 - 2024)

originations = pd.DataFrame({
    "loan_id": [f"FM-{i:06d}" for i in range(1, n_loans + 1)],
    "orig_year": np.random.choice([2022, 2023], size=n_loans, p=[0.6, 0.4]),
    "fico_score": np.clip(np.random.normal(735, 52, n_loans).round(), 580, 850),
    "orig_ltv": np.clip(np.random.normal(78, 14, n_loans).round(1), 30, 97),
    "orig_dti": np.clip(np.random.normal(36, 9, n_loans).round(1), 10, 55),
    "orig_upb": np.random.lognormal(mean=12.6, sigma=0.45, size=n_loans).round(-3),
    "orig_rate": np.clip(np.random.normal(6.1, 0.85, n_loans).round(3), 3.25, 8.25),
    "property_state": np.random.choice(["NC", "VA", "MD", "NY", "TX", "CA"], size=n_loans)
})

# Macro time-series path over 36 months (unemployment rate & 30-yr market rate)
macro_calendar = pd.DataFrame({
    "loan_age": np.arange(1, max_months + 1),
    "macro_unemp_rate": np.linspace(3.5, 4.8, max_months) + np.random.normal(0, 0.08, max_months),
    "market_mtg_rate": np.linspace(5.5, 6.9, max_months) + np.random.normal(0, 0.12, max_months)
})

# Expand into longitudinal loan-month panel
panel = originations.merge(macro_calendar, how="cross")
panel["calendar_year"] = panel["orig_year"] + (panel["loan_age"] - 1) // 12
panel["rate_spread"] = panel["orig_rate"] - panel["market_mtg_rate"]  # Prepayment incentive

# Discrete-time hazard data-generating process (90+ days delinquent = Default)
# Non-linear risk amplification when high LTV meets rising unemployment
logit_hazard = (
    -4.8
    - 0.014 * (panel["fico_score"] - 700)
    + 0.032 * (panel["orig_ltv"] - 75)
    + 0.025 * (panel["orig_dti"] - 35)
    + 0.42 * (panel["macro_unemp_rate"] - 3.5)
    + 0.015 * ((panel["orig_ltv"] > 80) * (panel["macro_unemp_rate"] - 3.5) * 10)
    + 0.45 * np.log(panel["loan_age"])
    - 0.012 * panel["loan_age"]
)
panel["true_pd"] = 1 / (1 + np.exp(-logit_hazard))
panel["default_event"] = np.random.binomial(1, panel["true_pd"])

# Keep observations only up to the first default event (absorbing state)
panel["cum_default"] = panel.groupby("loan_id")["default_event"].cumsum()
panel = panel[(panel["cum_default"] == 0) | ((panel["cum_default"] == 1) & (panel["default_event"] == 1))].copy()
panel.drop(columns=["cum_default", "true_pd"], inplace=True)

print(f"Total Longitudinal Loan-Month Observations: {len(panel):,}")

# ------------------------------------------------------------------------------
# 2. SQL DATA ENGINEERING & COHORT VINTAGE ANALYSIS (DUCKDB)
# ------------------------------------------------------------------------------
con = duckdb.connect()
con.register("loan_panel", panel)

vintage_summary = con.execute("""
    WITH feature_engineered AS (
        SELECT
            *,
            CASE
                WHEN fico_score < 660 THEN 'Subprime (<660)'
                WHEN fico_score < 740 THEN 'Near-Prime (660-739)'
                ELSE 'Prime (740+)'
            END AS credit_tier,
            LAG(macro_unemp_rate, 3) OVER (PARTITION BY loan_id ORDER BY loan_age) AS unemp_lag_3m
        FROM loan_panel
    )
    SELECT
        orig_year,
        credit_tier,
        COUNT(DISTINCT loan_id) AS total_loans,
        COUNT(*) AS loan_months,
        SUM(default_event) AS total_defaults,
        ROUND(100.0 * SUM(default_event) / COUNT(DISTINCT loan_id), 2) AS cumulative_default_pct
    FROM feature_engineered
    GROUP BY orig_year, credit_tier
    ORDER BY orig_year, credit_tier;
""").df()

print("\n=== SQL Cohort Vintage Default Summary ===")
print(vintage_summary.to_string(index=False))

# ------------------------------------------------------------------------------
# 3. OUT-OF-TIME TRAIN / VALIDATION SPLIT (SR 11-7 REGULATORY STANDARD)
# ------------------------------------------------------------------------------
# Train on 2022 originations; Validate Out-of-Time on 2023 originations
train_df = panel[panel["orig_year"] == 2022].copy()
test_df = panel[panel["orig_year"] == 2023].copy()

# ------------------------------------------------------------------------------
# 4. MODEL 1: DISCRETE-TIME HAZARD GLM (LOGISTIC REGRESSION BENCHMARK)
# ------------------------------------------------------------------------------
formula = (
    "default_event ~ fico_score + orig_ltv + orig_dti + macro_unemp_rate + "
    "I(orig_ltv * macro_unemp_rate) + np.log(loan_age) + loan_age"
)
logit_model = smf.logit(formula, data=train_df).fit(disp=False)
test_df["pred_pd_glm"] = logit_model.predict(test_df)

# ------------------------------------------------------------------------------
# 5. MODEL 2: GRADIENT BOOSTED TREES (XGBOOST CHALLENGER MODEL)
# ------------------------------------------------------------------------------
features = ["fico_score", "orig_ltv", "orig_dti", "orig_upb", "orig_rate", "loan_age", "macro_unemp_rate"]
xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42,
    eval_metric="logloss"
)
xgb_model.fit(train_df[features], train_df["default_event"])
test_df["pred_pd_xgb"] = xgb_model.predict_proba(test_df[features])[:, 1]

# ------------------------------------------------------------------------------
# 6. MODEL VALIDATION: ROC-AUC & KOLMOGOROV-SMIRNOV (KS) STATISTIC
# ------------------------------------------------------------------------------
def compute_ks(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return np.max(tpr - fpr)

for name, col in [("Discrete-Time Hazard GLM", "pred_pd_glm"), ("XGBoost Challenger", "pred_pd_xgb")]:
    auc = roc_auc_score(test_df["default_event"], test_df[col])
    ks = compute_ks(test_df["default_event"], test_df[col])
    print(f"{name:28s} | Out-of-Time ROC-AUC: {auc:.4f} | KS Statistic: {ks:.4f}")

# ------------------------------------------------------------------------------
# 7. MACROECONOMIC STRESS TEST SIMULATION (CCAR / DFAST SEVERE SHOCK)
# ------------------------------------------------------------------------------
# Simulate a +3.0 percentage point unemployment shock across the validation portfolio
stress_df = test_df.copy()
stress_df["macro_unemp_rate"] = stress_df["macro_unemp_rate"] + 3.0
stress_df["stressed_pd_glm"] = logit_model.predict(stress_df)

# Aggregate monthly annualized default rate under Baseline vs. Severely Adverse Shock
curve_df = stress_df.groupby("loan_age")[["pred_pd_glm", "stressed_pd_glm"]].mean() * 12 * 100

plt.figure(figsize=(8.5, 5))
plt.plot(curve_df.index, curve_df["pred_pd_glm"], label="Baseline Macro Scenario", linewidth=2.2, color="#1f77b4")
plt.plot(curve_df.index, curve_df["stressed_pd_glm"], label="Severely Adverse (+3% Unemployment Shock)",
         linewidth=2.2, linestyle="--", color="#d62728")
plt.title("Single-Family Mortgage Default Hazard Curve: Baseline vs. Macro Stress Scenario", fontsize=12, fontweight="bold")
plt.xlabel("Loan Age (Months Since Origination)", fontsize=10)
plt.ylabel("Annualized Default Hazard Rate (%)", fontsize=10)
plt.legend(frameon=True)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("mortgage_stress_hazard_curve.png", dpi=300)
print("\nSaved stress-testing plot: mortgage_stress_hazard_curve.png")
