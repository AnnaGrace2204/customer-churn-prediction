import logging
from pathlib import Path

import pandas as pd

from churn.config import (
    EXPECTED_COLUMNS,
    EXPECTED_ROWS,
    ID_COLUMN,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TENURE_COLUMN,
    TOTAL_CHARGES_COLUMN,
)


logger = logging.getLogger(__name__)

def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw customer churn workbook and normalize Total Charges."""
    if not path.exists():
        raise FileNotFoundError(
            f"The raw data file is missing at {path}. It is git-ignored and "
            "must be downloaded separately."
        )

    df = pd.read_excel(path, sheet_name=0)
    df[TOTAL_CHARGES_COLUMN] = pd.to_numeric(
        df[TOTAL_CHARGES_COLUMN], errors="coerce"
    )

    logger.info(
        "Loaded raw data shape %s; Total Charges NaN count %d",
        df.shape,
        int(df[TOTAL_CHARGES_COLUMN].isna().sum()),
    )
    return df


class DataValidationError(ValueError):
    """Raised when raw customer data fails validation."""


def validate_raw_data(df: pd.DataFrame) -> None:
    """Validate raw data and raise DataValidationError describing failures."""
    required_columns = (
        ID_COLUMN,
        TARGET_COLUMN,
        TOTAL_CHARGES_COLUMN,
        TENURE_COLUMN,
    )
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise DataValidationError(
            "Missing required columns: " + ", ".join(missing_columns)
        )

    failures = []

    if df.shape[0] != EXPECTED_ROWS or df.shape[1] != EXPECTED_COLUMNS:
        failures.append(
            "Shape mismatch: got "
            f"{df.shape[0]} rows and {df.shape[1]} columns; expected "
            f"{EXPECTED_ROWS} rows and {EXPECTED_COLUMNS} columns"
        )

    if not df[ID_COLUMN].is_unique:
        duplicate_id_rows = int(df[ID_COLUMN].duplicated(keep=False).sum())
        failures.append(
            f"{ID_COLUMN} values are not unique: {duplicate_id_rows} rows "
            "participate in duplicate IDs"
        )

    duplicate_row_count = int(df.duplicated(keep=False).sum())
    if duplicate_row_count:
        failures.append(
            f"Found {duplicate_row_count} rows participating in fully duplicated rows"
        )

    invalid_target_count = int((~df[TARGET_COLUMN].isin([0, 1])).sum())
    if invalid_target_count:
        failures.append(
            f"{TARGET_COLUMN} contains {invalid_target_count} values other than 0 and 1"
        )

    if not pd.api.types.is_numeric_dtype(df[TOTAL_CHARGES_COLUMN].dtype):
        failures.append(f"{TOTAL_CHARGES_COLUMN} is not a numeric dtype")

    tenure_not_zero = df[TENURE_COLUMN].ne(0).fillna(True)
    inconsistent_count = int(
        (df[TOTAL_CHARGES_COLUMN].isna() & tenure_not_zero).sum()
    )
    if inconsistent_count:
        failures.append(
            f"Found {inconsistent_count} rows with NaN {TOTAL_CHARGES_COLUMN} "
            f"and {TENURE_COLUMN} not 0"
        )

    if failures:
        raise DataValidationError(
            "Data validation failed:\n- " + "\n- ".join(failures)
        )
