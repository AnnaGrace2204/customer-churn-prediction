import numpy as np
import pandas as pd
import pytest

from churn.config import (
    EXPECTED_COLUMNS,
    EXPECTED_ROWS,
    ID_COLUMN,
    TARGET_COLUMN,
    TENURE_COLUMN,
    TOTAL_CHARGES_COLUMN,
)
from churn.data import DataValidationError, validate_raw_data


@pytest.fixture
def valid_df() -> pd.DataFrame:
    """Build a valid raw data DataFrame from the configured constants."""
    indices = np.arange(EXPECTED_ROWS)
    tenure = indices % 72
    total_charges = tenure.astype(float) * 10.0
    total_charges[tenure == 0] = np.nan

    df = pd.DataFrame(
        {
            ID_COLUMN: [f"customer-{i}" for i in range(EXPECTED_ROWS)],
            TARGET_COLUMN: indices % 2,
            TOTAL_CHARGES_COLUMN: total_charges,
            TENURE_COLUMN: tenure,
        }
    )

    required_count = 4
    for i in range(EXPECTED_COLUMNS - required_count):
        df[f"filler_{i}"] = "constant"

    return df


def test_valid_df_passes(valid_df: pd.DataFrame) -> None:
    """A configured valid DataFrame passes validation."""
    assert validate_raw_data(valid_df) is None


def test_dropping_last_row_raises_shape_mismatch(valid_df: pd.DataFrame) -> None:
    """Dropping the last row raises a shape mismatch error."""
    with pytest.raises(DataValidationError, match="Shape mismatch"):
        validate_raw_data(valid_df.iloc[:-1])


def test_dropping_filler_zero_raises_shape_mismatch(valid_df: pd.DataFrame) -> None:
    """Dropping filler_0 raises a shape mismatch error."""
    with pytest.raises(DataValidationError, match="Shape mismatch"):
        validate_raw_data(valid_df.drop(columns=["filler_0"]))


def test_dropping_id_column_raises_missing_required(valid_df: pd.DataFrame) -> None:
    """Dropping the ID column raises a missing required columns error."""
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_raw_data(valid_df.drop(columns=[ID_COLUMN]))


def test_duplicate_id_raises_not_unique(valid_df: pd.DataFrame) -> None:
    """A duplicate ID raises a not unique error."""
    valid_df.loc[1, ID_COLUMN] = valid_df.loc[0, ID_COLUMN]
    with pytest.raises(DataValidationError, match="not unique"):
        validate_raw_data(valid_df)


def test_appended_duplicate_row_raises_fully_duplicated(valid_df: pd.DataFrame) -> None:
    """Appending a copy of row zero raises a fully duplicated rows error."""
    df = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="fully duplicated rows"):
        validate_raw_data(df)


def test_invalid_target_raises_other_than_zero_one(valid_df: pd.DataFrame) -> None:
    """An invalid target value raises an allowed values error."""
    valid_df.loc[0, TARGET_COLUMN] = 2
    with pytest.raises(DataValidationError, match="other than 0 and 1"):
        validate_raw_data(valid_df)


def test_string_total_charges_raises_numeric_dtype(valid_df: pd.DataFrame) -> None:
    """String total charges raises a numeric dtype error."""
    valid_df[TOTAL_CHARGES_COLUMN] = valid_df[TOTAL_CHARGES_COLUMN].astype(str)
    with pytest.raises(DataValidationError, match="not a numeric dtype"):
        validate_raw_data(valid_df)


def test_total_charges_nan_with_positive_tenure_raises(valid_df: pd.DataFrame) -> None:
    """NaN charges with positive tenure raises an inconsistency error."""
    tenure_positive = valid_df[TENURE_COLUMN] > 0
    row_index = valid_df.index[tenure_positive][0]
    valid_df.loc[row_index, TOTAL_CHARGES_COLUMN] = np.nan
    with pytest.raises(DataValidationError, match="not 0"):
        validate_raw_data(valid_df)


def test_multiple_defects_report_together(valid_df: pd.DataFrame) -> None:
    """Multiple defects are reported in one validation error."""
    valid_df.loc[0, TARGET_COLUMN] = 2
    df = valid_df.drop(columns=["filler_0"])
    with pytest.raises(DataValidationError) as excinfo:
        validate_raw_data(df)
    message = str(excinfo.value)
    assert "other than 0 and 1" in message
    assert "Shape mismatch" in message
