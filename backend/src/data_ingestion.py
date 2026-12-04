"""Data Ingestion and Schema Validation Module.

Provides functions to locate, ingest, and validate survey datasets.
"""

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_PATH = BASE_DIR / "data" / "processed" / "preprocessed_all_subjects_dataset.csv"
DEFAULT_CLEANED_PATH = BASE_DIR / "data" / "processed" / "cleaned_student_learning_dataset.csv"
DEFAULT_RAW_PATH = BASE_DIR / "data" / "raw" / "original_dataset.csv"

def load_dataset(filepath: Optional[Path] = None, use_cleaned: bool = False) -> pd.DataFrame:
    """Load dataset from path or fallback to default paths."""
    if filepath is not None:
        target_path = Path(filepath)
    elif use_cleaned and DEFAULT_CLEANED_PATH.exists():
        target_path = DEFAULT_CLEANED_PATH
    elif DEFAULT_PROCESSED_PATH.exists():
        target_path = DEFAULT_PROCESSED_PATH
    else:
        target_path = DEFAULT_RAW_PATH
        
    if not target_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {target_path}")
        
    df = pd.read_csv(target_path)
    print(f"[Data Ingestion] Successfully loaded {df.shape[0]} records with {df.shape[1]} columns from {target_path.name}")
    return df

def validate_dataset_schema(df: pd.DataFrame) -> Tuple[bool, list]:
    """Validate that core demographic columns are present."""
    required_cols = ["Gender", "Course Type", "Year of Study", "Age Group"]
    missing = [c for c in required_cols if c not in df.columns]
    is_valid = len(missing) == 0
    return is_valid, missing

if __name__ == "__main__":
    df = load_dataset()
    valid, missing = validate_dataset_schema(df)
    print(f"[Validation] Schema valid: {valid} (Missing: {missing})")
