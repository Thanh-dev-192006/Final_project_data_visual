# Data source

- Dataset: Telco Customer Churn (IBM sample data, 21-column version), file `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
- Source: Kaggle, uploaded by BlastChar, version 1 (last updated 2018-02-23):
  https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- The Kaggle page describes the data as "IBM Sample Data Sets" and links to IBM's newer version:
  https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113
  (this project uses the Kaggle 21-column file, not the newer IBM version).
- Licence (as shown on the Kaggle page): "Data files © Original Authors". Used here for non-commercial coursework.
- Accessed: 7 Dec 2026 (licence and metadata checked through the Kaggle dataset API).
- Content: 7,043 rows × 21 columns; target `Churn` (26.54% Yes). Columns: customer ID, demographics
  (gender, SeniorCitizen, Partner, Dependents), services (phone, multiple lines, internet, online security,
  online backup, device protection, tech support, streaming TV, streaming movies), account (tenure, contract,
  paperless billing, payment method, monthly charges, total charges).
- Known defect: 11 blank `TotalCharges` strings (all tenure 0, none churned); the cleaning functions live in `src/preprocess.py`.
- The file is kept unmodified; `scripts/01_prepare_data.py` runs those cleaning functions and writes the processed train/test files.
