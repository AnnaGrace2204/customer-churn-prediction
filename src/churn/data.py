import logging
from pathlib import Path

import pandas as pd

from churn.config import RAW_DATA_PATH, TOTAL_CHARGES_COLUMN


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
