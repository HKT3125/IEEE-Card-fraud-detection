# Cost-Sensitive Card-Not-Present (CNP) Fraud Detection

End-to-end machine learning and economic decision framework for **Card-Not-Present (CNP) payment fraud screening** on the IEEE-CIS Fraud Detection dataset (**590,540 transactions across 182 days**).

Rather than optimizing purely for leaderboard ROC-AUC at a naive `0.50` cutoff, this project answers a real payment-risk decision:

> **Should a payment processor replace its rule-based CNP fraud screen with a machine-learning model, and at what exact decline threshold $\tau^*$ to minimize total business cost?**

---

## Executive Summary

| Key Metric (31-Day Untouched Test Set: 89,326 txns) | Result |
|---|---|
| **Best Model** | Tuned LightGBM (`C4`) at cost-optimal threshold `τ* = 0.055` |
| **Total 31-Day Cost** | **USD 254,547** vs. **USD 521,134** (Rule Engine) & **USD 524,066** (Approve All) |
| **Net Saving vs. Rule Engine** | **USD 266,587 (-51.2%)** in 31 days (~USD 257,987 / 30 days) |
| **Statistical Confidence (95% CI)** | USD 239,556 – 292,872 (txn bootstrap) \| **USD 222,017 – 312,722** (day-block bootstrap) |
| **Fraud Blocked** | **70.5%** of fraud cases / **72.2%** of fraud dollar value |
| **Legitimate False-Decline Rate** | **7.86%** (guardrail cap: `< 11.8%` weekly) |
| **Impact of Threshold Optimization Alone** | Saves **USD 93,913 / month (-27%)** vs. the same LightGBM at default `0.50` (USD 348,460) |
| **Robustness** | Positive savings across **9/9 cost scenarios (42.5% – 57.9%)** and **5/5 test weeks** |

![Validation Cost Curve & Test-Period Total Cost Comparison](reports/figures/fig07_cost_curve_and_test_costs.png)

---

## Business Framing & Cost Matrix

In payment fraud, errors are highly asymmetric — missing a fraudulent order costs far more than declining a legitimate one:

| Error Type | Economic Cost Assumption |
|---|---|
| **False Negative (Missed Fraud)** | `100% of TransactionAmt + USD 15` chargeback fee |
| **False Positive (False Decline)** | `USD 10 + 3% of TransactionAmt` customer friction / lost-order cost |

Because a missed fraud typically costs **>10x** a false decline, using the default `0.50` probability cutoff leaves **65.4% of fraud dollars** unblocked. Optimizing the decision threshold directly against expected dollar cost on a chronological validation set yields **`τ* = 0.055`**.

---

## Methodology & Experimental Rigor

### 1. Leakage-Free Chronological Split
To mirror real production deployment and prevent temporal data leakage, all models and thresholds are evaluated on strictly future periods:

| Split | Period | Transactions | Fraud Cases | Fraud Rate | Total Fraud Value |
|---|---|---:|---:|---:|---:|
| **Train** | Days 1–121 | 417,559 | 14,721 | 3.53% | USD 2,156,344 |
| **Validation** *(tuning & `τ*` selection)* | Days 122–151 | 83,655 | 2,828 | 3.38% | USD 450,145 |
| **Test** *(untouched final evaluation)* | Days 152–182 | 89,326 | 3,114 | 3.49% | USD 477,356 |

### 2. Key EDA Findings
* **Severe Class Imbalance & Informative Missingness:** Overall fraud rate is **3.50%** across 430+ raw transaction/identity features; transactions with identity metadata present have a **7.85%** fraud rate vs. **2.09%** when absent.
* **High-Risk Segments:** Product `C` (**11.69%** fraud rate), `mobile` devices (**10.17%**), and `credit` cards (**6.68%** vs. **2.43%** for debit).
* **Hourly Rate vs. Volume Paradox:** Fraud rate spikes during low-volume hours (`05:00–09:00`, peaking at **10.61%** at `07:00`), whereas **53.4%** of total fraud cases occur during peak-volume hours (`16:00–23:00`), highlighting why scalable automated ML scoring is essential.

![Transaction Volume vs. Fraud Rate by Hour](reports/figures/fig02_fraud_by_hour.png)

### 3. Two-Round Evaluation Protocol
1. **Round 1 — Threshold-Independent Ranking (Validation Set):** Evaluated primarily with **PR-AUC** (plus ROC-AUC) due to 3.5% class imbalance, comparing imbalance strategies (`none` vs. `scale_pos_weight` vs. undersampling) and model families. Keeping native probabilities (`none`) + post-hoc cost-optimal thresholding outperformed aggressive resampling/reweighting on PR-AUC (**0.597** vs. **0.578** and **0.567**).
2. **Round 2 — Economic Impact (Untouched 31-Day Test Set):** Evaluated every model at its validation-selected `τ*` vs. naive `0.50`, benchmarked against a 4-rule **Rule Engine** and an **Approve-All** baseline.

---

## Results Summary (31-Day Test Period)

| Model & Policy | Threshold | Val PR-AUC | Recall (Cases) | Fraud USD Blocked | False Decline Rate | Total Cost (USD) | Saving vs. Rules |
|---|---:|---:|---:|---:|---:|---:|---:|
| **C4 LightGBM (tuned) @ `τ*`** | **0.055** | **0.613** | **70.5%** | **72.2%** | **7.86%** | **254,547** | **+51.2% (USD 266,587)** |
| C3 LightGBM (default) @ `τ*` | 0.030 | 0.612 | 73.4% | 75.4% | 9.04% | 253,697 | +51.3% (USD 267,437) |
| C2 XGBoost @ `τ*` | 0.050 | 0.550 | 66.9% | 64.7% | 6.89% | 277,838 | +46.7% (USD 243,296) |
| C1 Random Forest @ `τ*` | 0.400 | 0.456 | 65.9% | 64.5% | 9.56% | 314,886 | +39.6% (USD 206,248) |
| C4 LightGBM (tuned) @ `0.50` *(naive)* | 0.500 | 0.613 | 43.5% | 34.6% | 0.73% | 348,460 | +33.1% (USD 172,674) |
| B2 Logistic Regression @ `τ*` | 0.680 | 0.380 | 58.9% | 53.4% | 9.27% | 367,013 | +29.6% (USD 154,121) |
| B1 Rule Engine *(baseline)* | — | 0.067 | 7.1% | 7.8% | 0.81% | 521,134 | 0.0% (USD 0) |
| B0 Approve All | — | — | 0.0% | 0.0% | 0.00% | 524,066 | -0.6% (-USD 2,932) |

> **Key Takeaway:** Choosing the right cost-sensitive threshold matters as much as model selection — `Random Forest @ τ*` (USD 314.9k) outperforms `LightGBM @ 0.50` (USD 348.5k). Between the two top LightGBM models, `C4 LightGBM (tuned)` achieves essentially identical total cost while lowering legitimate customer false declines by **1.18 percentage points** (7.86% vs. 9.04%).

![Out-of-Time ROC and Precision-Recall Curves on Test Set](reports/figures/fig08_roc_pr_test.png)

---

## Robustness, Explainability & Production Rollout

* **Cost-Assumption Sensitivity (9 Scenarios):** Varying chargeback fees (USD 10 / 15 / 25) and fixed false-decline costs (USD 5 / 10 / 20), savings vs. the rule engine remain strongly positive between **42.5% and 57.9%**.
* **Temporal Stability:** Net savings vs. rules are positive in **all 5 test weeks** (USD 38.3k – USD 79.8k per week; USD 2,146 – USD 4,727 saved per 1,000 transactions).
* **Within-Day Correlation Check:** Day-block bootstrapping widens the 95% CI from `[USD 240k, USD 293k]` to **`[USD 222k, USD 313k]`**, confirming within-day attack clustering while still demonstrating a conservative lower bound well above zero (100% positive bootstraps).

![Weekly Stability and Threshold Mis-specification Sensitivity](reports/figures/fig09_sensitivity_time_threshold.png)

* **Model Drivers:** Engineered behavioral count features (`P_emaildomain_prev_txn_count`, `card1_prev_txn_count`, `addr1_prev_txn_count`) combine with Vesta engineered (`V`) features, `C` counts, and `D` time deltas to carry the majority of split gain.

![Top 20 Features and Feature Group Gain Importance](reports/figures/fig10_feature_importance.png)

* **Recommended Deployment Plan:**
  1. Deploy `C4 LightGBM (tuned)` in **shadow mode for 4 weeks** alongside the existing rule engine to validate live latency and score calibration.
  2. Transition to live decisioning at **`τ* = 0.055`** (or a tiered policy: auto-decline `> 0.50`, step-up 3DS/OTP challenge for gray-zone scores `0.055 – 0.50`).
  3. Enforce a **weekly false-decline guardrail `< 11.8%`** and **re-estimate `τ*` monthly** to adapt to fraud drift.

---

## Repository Structure

```text
├── .gitignore                                 # Excludes raw Kaggle CSVs, .venv, drafts & caches
├── README.md                                  # Project overview, key findings & reproduction guide
├── requirements.txt                           # Reproducible Python dependencies
├── code/
│   └── cost_sensitive_fraud_detection.ipynb   # Full end-to-end pipeline (EDA, modeling, τ* tuning & robustness)
├── data/
│   └── README.md                              # Dataset source, download instructions & split schema
├── reports/
│   └── figures/                               # Selected publication-ready charts embedded in README
└── outputs/
    ├── executive_summary.txt                  # Concise run summary
    └── tables/                                # Lightweight audit CSVs backing all reported metrics
```

**Full Analysis & Code:** [code/cost_sensitive_fraud_detection.ipynb](code/cost_sensitive_fraud_detection.ipynb)

---

## How to Reproduce

1. **Clone the repository**
   ```bash
   git clone https://github.com/HKT3125/IEEE-Card-fraud-detection.git
   cd IEEE-Card-fraud-detection
   ```
2. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # macOS / Linux:      source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Download the dataset**
   Follow [data/README.md](data/README.md) to download `train_transaction.csv` and `train_identity.csv` from Kaggle and place them in the project root (or update `DATA_DIR` in cell 2 of the notebook).
4. **Run the notebook**
   Open and run `code/cost_sensitive_fraud_detection.ipynb` from top to bottom (`SEED = 42` is fixed for reproducibility). All summary tables and figures are exported to `outputs/`.

---

## Tech Stack

* **Languages & Libraries:** Python, Pandas, NumPy, SciPy, Scikit-learn, LightGBM, XGBoost, Matplotlib, Seaborn
* **Dataset:** [IEEE-CIS Fraud Detection (Kaggle)](https://www.kaggle.com/c/ieee-fraud-detection)
