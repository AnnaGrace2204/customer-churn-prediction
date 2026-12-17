from pathlib import Path


# Root directory of the project, derived from this file's location.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Path to the raw Telco customer churn workbook.
RAW_DATA_PATH: Path = PROJECT_ROOT / "data" / "raw" / "Telco_customer_churn.xlsx"

# Seed used for reproducible random operations.
RANDOM_SEED: int = 42

# Name of the customer identifier column.
ID_COLUMN: str = "CustomerID"

# Name of the target column.
TARGET_COLUMN: str = "Churn Value"

# Name of the total charges column.
TOTAL_CHARGES_COLUMN: str = "Total Charges"

# Name of the tenure column.
TENURE_COLUMN: str = "Tenure Months"

# Expected number of rows in the dataset.
EXPECTED_ROWS: int = 7043

# Expected number of columns in the dataset.
EXPECTED_COLUMNS: int = 33
