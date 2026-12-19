# Credit Risk Analysis

End-to-end credit default prediction project in a single executed Jupyter notebook:
**EDA → data cleaning → feature engineering → baseline models → hyperparameter
optimisation → cross-validation → held-out test evaluation → threshold tuning,
feature-engineering ablation, permutation importance & conclusions.**

📓 [`credit_risk_default_prediction.ipynb`](credit_risk_default_prediction.ipynb) —
all outputs and plots are embedded, so the notebook can be read without running it.

---

## Dataset

Source: [**Credit Risk Dataset on Kaggle**](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
by Lao Tse (CC0: Public Domain). The CSV used here is stored in
[`data/credit_risk_dataset.csv`](data/credit_risk_dataset.csv).

| Column | Meaning |
|---|---|
| `person_age` | Borrower age (years) |
| `person_income` | Annual income |
| `person_home_ownership` | RENT / OWN / MORTGAGE / OTHER |
| `person_emp_length` | Employment length (years) |
| `loan_intent` | Loan purpose (6 categories) |
| `loan_grade` | Ordinal loan grade A (best) → G (worst) |
| `loan_amnt` | Loan amount |
| `loan_int_rate` | Interest rate (%) |
| `loan_status` | **Target** — 1 = default, 0 = non-default |
| `loan_percent_income` | Loan amount as a fraction of income |
| `cb_person_default_on_file` | Historical default on file (Y/N) |
| `cb_person_cred_hist_length` | Credit history length (years) |

Raw size: **32,581 rows × 12 columns**; default rate **21.82%** (3.58 : 1 imbalance).

---

## Workflow

1. **EDA**
   - Data quality: missing values (`loan_int_rate` 9.56%, `person_emp_length` 2.75%),
     165 exact duplicates, 5 ages above 100, 2 impossible employment lengths (123 years),
     9 incomes above $1M.
   - Target balance, numeric distributions and skew, numeric/categorical default rates,
     Spearman correlations, Cramér's V associations, and consistency between
     `loan_percent_income` and `loan_amnt / person_income`.
2. **Cleaning & split**
   - Drop exact duplicates and ages > 100; treat impossible employment lengths as missing.
   - Stratified 80/20 train/test split **before** preprocessing (25,928 train / 6,483 test).
   - Median imputation + missing indicators fitted inside every CV pipeline.
3. **Feature engineering**
   - `loan_percent_income_gap`, `emp_to_age`, `cred_hist_to_age`, `income_per_cred_year`,
     `log_income`, `log_loan_amnt`.
   - Ordinal encoding for `loan_grade`; one-hot encoding for nominal categories;
     scaling only for Logistic Regression.
4. **Baseline models**
   - Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, XGBoost.
5. **Hyperparameter optimisation**
   - `RandomizedSearchCV` with stratified 5-fold CV, scoring = ROC-AUC.
6. **Validation & test**
   - 5-fold CV comparison of tuned models; selection by CV ROC-AUC; single held-out
     test-set evaluation.
7. **Extras**
   - OOF threshold tuning for the best model, raw-vs-engineered feature ablation,
     calibration curve and permutation importance.

---

## Results

### Best model: XGBoost

| Stage | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | KS | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5-fold CV (train) | **0.9539 ± 0.0021** | **0.9139 ± 0.0047** | — | — | — | — | — | — |
| Held-out test (threshold 0.50) | **0.9545** | **0.9146** | 0.9395 | 0.9613 | 0.7539 | 0.8451 | 0.7790 | 0.0490 |

Tuned XGBoost configuration: `n_estimators=400`, `max_depth=5`, `learning_rate=0.08`,
`subsample=0.9`, `colsample_bytree=1.0`, `min_child_weight=1`, `gamma=0.5`,
`reg_lambda=0.5`, `scale_pos_weight=1`.

### Tuned model comparison (held-out test set, threshold 0.50)

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.9539** | **0.9139** | **0.9545** | **0.9146** | 0.9395 | 0.8451 |
| HistGradientBoosting | 0.9500 | 0.9081 | 0.9483 | 0.9074 | **0.9406** | **0.8461** |
| Random Forest | 0.9438 | 0.9012 | 0.9441 | 0.9010 | 0.9311 | 0.8275 |
| Decision Tree | 0.9233 | 0.8652 | 0.9187 | 0.8619 | 0.9141 | 0.7930 |
| Logistic Regression | 0.8857 | 0.7397 | 0.8825 | 0.7367 | 0.8100 | 0.6476 |

### Key findings

- **Strongest EDA signals:** `loan_int_rate` (Spearman +0.320), `loan_percent_income`
  (+0.316), `person_income` (−0.272) and `loan_grade`.
- **Loan grade default gradient:** A 10.0% → B 16.3% → C 20.7% → D 59.0% →
  E 64.4% → F 70.5% → G 98.4%.
- **Feature engineering:** small but consistent CV gain for XGBoost — ROC-AUC
  0.9510 → 0.9539 and PR-AUC 0.9090 → 0.9139 (raw → engineered).
- **Threshold tuning:** OOF-selected threshold 0.54 slightly reduced test F1 vs 0.50
  (0.8420 vs 0.8451), so the default 0.50 threshold was retained.
- **Top permutation-importance drivers (test ROC-AUC drop):**
  `loan_percent_income` (0.102), `person_home_ownership` (0.082), `person_income` (0.081),
  `loan_grade` (0.071), `loan_intent` (0.037), `loan_percent_income_gap` (0.020).
- **Caveats:** static 32.4k-row dataset with synthetic-looking outliers and no time
  dimension; the held-out test set is only 6,483 rows, so small metric differences are
  within sampling noise. This is a portfolio-analysis prototype, not a production credit
  decision system.

---

## How to run

```bash
git clone https://github.com/ChetanThosar/Credit-Risk-Analysis.git
cd Credit-Risk-Analysis

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter lab credit_risk_default_prediction.ipynb
# …or run headlessly (committed outputs were produced this way, ~14 min on 12 CPU cores):
jupyter nbconvert --to notebook --execute --inplace credit_risk_default_prediction.ipynb
```

The dataset is already in `data/` — no Kaggle account is needed to reproduce the notebook.

---

## Repository structure

```
Credit-Risk-Analysis/
├── README.md
├── credit_risk_default_prediction.ipynb   # EDA → FE → tuning → XGBoost results
├── data/
│   └── credit_risk_dataset.csv
├── requirements.txt
└── .gitignore
```
