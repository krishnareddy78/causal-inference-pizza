# Causal Inference — Pizza Promotion → Fuel Volume Lift

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org/)
[![SciPy](https://img.shields.io/badge/SciPy-statistics-8CAAE6)](https://scipy.org/)
[![BigQuery](https://img.shields.io/badge/BigQuery-analytics-4285F4)](https://cloud.google.com/bigquery)

Applied **Difference-in-Differences (DiD)** to estimate the causal lift of a Casey's in-app $3 pizza discount on fuel volume. Isolated a **3.5% causal lift** in weekly fuel gallons attributable to the promotion, controlling for store-level confounders via Propensity Score Matching.

---

## Research Design

```
Question: Does a $3 in-app pizza discount causally increase fuel purchases?

Design:
  Treatment group:  Stores receiving in-app pizza promotion (opted-in markets)
  Control group:    PSM-matched stores with no promotion
  Pre-period:       8 weeks before promotion launch
  Post-period:      8 weeks after promotion launch
  Outcome:          Weekly fuel gallons sold per store

Identification:
  DiD assumption: treated & control stores would have followed
  parallel trends in fuel sales absent the promotion.
  Verified via placebo pre-trend test.
```

## Results

```
DiD 2×2 Table:

                  Pre-Period   Post-Period     Δ
  Treated stores:   12,400       13,050      +650 gal/wk
  Control stores:   12,380       12,210      -170 gal/wk
  ────────────────────────────────────────────────────
  DiD ATT:                                  +820 gal/wk

  ATT = +820 gal/week/store  (3.5% lift)
  SE  = 94 gal (clustered bootstrap)
  95% CI: [635, 1,005]
  p-value: 0.0003  ✓ Statistically significant

  Parallel trends test: p = 0.42 ✓ Assumption holds
```

## Methodology

1. **Propensity Score Matching** — logistic regression on pre-treatment store characteristics (store size, region, baseline fuel volume, urban/rural) to find comparable control stores and reduce selection bias

2. **DiD estimation** — canonical 2×2 estimator with cluster-robust bootstrap standard errors at the store level

3. **Parallel trends validation** — placebo test splitting pre-period at midpoint; the intervention effect is zero in the placebo period (p=0.42), supporting the key identifying assumption

4. **Robustness checks** — trimmed sample (drop top/bottom 5% on baseline fuel), alternative control group constructions

## Usage

```python
from src.did_analysis import DifferenceInDifferences, PropensityScoreMatcher

# Match stores on pre-treatment observables
matcher = PropensityScoreMatcher(caliper=0.05)
df_with_ps = matcher.fit_predict(df, covariates=["store_sqft", "region", "baseline_fuel"])
matched_df = matcher.match(df_with_ps)

# Estimate causal effect
did = DifferenceInDifferences(significance_level=0.05, n_bootstrap=1000)
result = did.estimate(matched_df, outcome_col="fuel_gallons_weekly")

print(f"ATT: {result.att:.1f} gal/wk ({result.att_pct:.1%})")
print(f"p-value: {result.p_value:.4f}")
print(f"Parallel trends satisfied: {result.parallel_trends_satisfied}")
```

## Tech Stack

Python, SciPy, pandas, scikit-learn (PSM), BigQuery (data source), matplotlib
