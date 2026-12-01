# Data Directory Policy

Commercial and exchange-licensed order-book datasets (e.g., Databento MBO/MBP-10) are strictly excluded from version control via `.gitignore`.

- Store local raw downloads and processed Parquet streams under `data/raw/` and `data/processed/` (both gitignored).
- Only small synthetic fixtures for unit testing belong in `data/synthetic/`.
