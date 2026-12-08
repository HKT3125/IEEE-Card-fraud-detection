# Dataset Instructions

Raw dataset files are excluded from this repository due to GitHub file size limits (~1.3 GB total).

## Download Source

Download the **IEEE-CIS Fraud Detection** dataset from Kaggle:
https://www.kaggle.com/c/ieee-fraud-detection/data

## Required Files

Place the following training files in the project root (or set `DATA_DIR` in [code/cost_sensitive_fraud_detection.ipynb](../code/cost_sensitive_fraud_detection.ipynb) to point to `data/`):

| File | Rows | Columns | Description |
|---|---:|---:|---|
| `train_transaction.csv` | 590,540 | 394 | Transaction-level records (`TransactionDT`, `TransactionAmt`, `ProductCD`, `card1–6`, `addr`, `dist`, `C`, `D`, `M`, `V` features, and target `isFraud`) |
| `train_identity.csv` | 144,233 | 41 | Device & network identity signals (`DeviceType`, `DeviceInfo`, `id_01–38`), left-joined on `TransactionID` |

## Chronological Split Used in This Project

| Split | Days (`TransactionDT`) | Transactions | Fraud Rate |
|---|---|---:|---:|
| Train | Days 1–121 | 417,559 | 3.53% |
| Validation | Days 122–151 | 83,655 | 3.38% |
| Test *(untouched)* | Days 152–182 | 89,326 | 3.49% |
