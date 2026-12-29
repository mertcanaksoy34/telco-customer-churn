# Dataset

Place your copy of the Telco Customer Churn dataset in this folder as `telco_customer_churn.csv`.

The supplied CSV has 7,043 rows and 21 columns. It includes one row per customer, a unique `customerID`, a `Churn` label of `Yes` or `No`, and 19 input features.

The header and every local CSV record matched the IBM-published sample in order. The two files have different byte representations. [IBM Labs source CSV](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).

| File | SHA-256 |
| --- | --- |
| Local training copy | `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a` |
| IBM-published copy | `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` |

Run commands from the project root. Training uses this path by default and accepts an explicit `--data` path. The EDA and explainability notebooks use the default path.

Git and Docker exclude the raw data. The test suite creates its own small synthetic fixtures.
