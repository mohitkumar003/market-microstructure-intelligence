# Data Directory Policy

Commercial, exchange-licensed, and third-party non-redistributable datasets (e.g., Databento MBO/MBP-10, raw LOBSTER ITCH CSV files) are strictly excluded from version control via `.gitignore` and are never redistributed in this repository.

- Store local raw downloads (including `data/raw/lobster/` for independently obtained LOBSTER sample CSVs) and processed Parquet streams under `data/raw/` and `data/processed/` (both gitignored).
- Only small synthetic fixtures for unit testing belong in `data/synthetic/`.
