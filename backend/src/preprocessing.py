"""Data Preprocessing Module for Teaching Methodology Effectiveness Project.

Handles:
1. Dataset loading and schema inspection.
2. Data quality checks (missing values, duplicates, outliers).
3. Missing value and duplicate handling.
4. Categorical encoding (preserving original features).
5. 3-Class interest target variable creation (Low, Medium, High).
6. Exporting the cleaned, validated dataset for EDA and ML modeling.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DATA_PATH = BASE_DIR / "data" / "processed" / "preprocessed_all_subjects_dataset.csv"
OUTPUT_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_student_learning_dataset.csv"

# The 7 core computer science subjects
SUBJECTS = [
    "Database Management Systems (DBMS)",
    "Data Structures & Algorithms",
    "Object-Oriented Programming (OOP)",
    "Operating Systems",
    "Computer Networks",
    "Mathematics for Computing",
    "Software Engineering"
]

def load_data(filepath: Path = INPUT_DATA_PATH) -> pd.DataFrame:
    """Load the original CSV dataset into a pandas DataFrame."""
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    df = pd.read_csv(filepath)
    print(f"[Step 1] Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns.")
    return df

def perform_data_quality_audit(df: pd.DataFrame) -> Dict[str, object]:
    """Inspect missing values, duplicates, and data types."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_report = pd.DataFrame({"Missing_Count": missing, "Percentage": missing_pct})
    missing_report = missing_report[missing_report["Missing_Count"] > 0]
    
    exact_duplicates = df.duplicated().sum()
    
    report = {
        "total_records": len(df),
        "total_columns": len(df.columns),
        "missing_columns": missing_report.to_dict(orient="index"),
        "duplicate_records": int(exact_duplicates)
    }
    print("[Step 2 & 3] Data Quality Audit Completed:")
    print(f" - Missing Columns detected: {list(report['missing_columns'].keys())}")
    print(f" - Duplicate Records: {exact_duplicates}")
    return report

def clean_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-informative columns (Timestamp) and remove duplicates if any."""
    cleaned = df.copy()
    
    # 1. Handle Timestamp: All 1,000 values are NaN and timestamps do not impact learning interest
    if "Timestamp" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Timestamp"])
        print("[Step 4] Dropped uninformative 'Timestamp' column (100% missing values).")
        
    # 2. Check and remove any duplicate records
    init_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    dups_removed = init_rows - len(cleaned)
    print(f"[Step 5] Duplicate handling: {dups_removed} duplicates removed. Remaining rows: {len(cleaned)}.")
    
    return cleaned

def encode_demographics(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Encode demographic categorical variables into numeric representations while preserving originals."""
    cleaned = df.copy()
    mappings = {}
    
    # Age Group encoding ('18-21': 0, '22-25': 1)
    if "Age Group" in cleaned.columns and "Age_Group_Encoded" not in cleaned.columns:
        age_map = {"18-21": 0, "22-25": 1}
        cleaned["Age_Group_Encoded"] = cleaned["Age Group"].map(age_map)
        mappings["Age Group"] = age_map
        print("[Step 6] Created 'Age_Group_Encoded' (18-21 -> 0, 22-25 -> 1).")
        
    # Year of Study encoding ('1st Year': 0, '2nd Year': 1, '3rd Year': 2)
    if "Year of Study" in cleaned.columns and "Year_of_Study_Encoded" not in cleaned.columns:
        year_map = {"1st Year": 0, "2nd Year": 1, "3rd Year": 2}
        cleaned["Year_of_Study_Encoded"] = cleaned["Year of Study"].map(year_map)
        mappings["Year of Study"] = year_map
        print("[Step 6] Created 'Year_of_Study_Encoded' (1st Year -> 0, 2nd Year -> 1, 3rd Year -> 2).")
        
    return cleaned, mappings

def map_score_to_3class(score: int) -> str:
    """Map 1-5 integer score to 3-class target: Low, Medium, High."""
    if score in [1, 2]:
        return "Low"
    elif score == 3:
        return "Medium"
    elif score in [4, 5]:
        return "High"
    return "Unknown"

def prepare_interest_target_variables(df: pd.DataFrame, subjects: List[str] = SUBJECTS) -> pd.DataFrame:
    """Create 3-class target categories (Low, Medium, High) and numeric target codes for each subject."""
    cleaned = df.copy()
    class_map = {"Low": 0, "Medium": 1, "High": 2}
    
    print("[Step 8] Creating 3-class interest targets (1-2: Low, 3: Medium, 4-5: High):")
    for subj in subjects:
        score_col = f"{subj} - Interest Level_Score"
        target_cat_col = f"{subj} - Interest_Target_3Class"
        target_code_col = f"{subj} - Interest_Target_Code"
        
        if score_col in cleaned.columns:
            cleaned[target_cat_col] = cleaned[score_col].apply(map_score_to_3class)
            cleaned[target_code_col] = cleaned[target_cat_col].map(class_map)
            dist = cleaned[target_cat_col].value_counts().to_dict()
            print(f" - {subj}: High={dist.get('High', 0)}, Medium={dist.get('Medium', 0)}, Low={dist.get('Low', 0)}")
        else:
            print(f" [Warning] Score column not found for: {subj}")
            
    return cleaned

def validate_and_save(df: pd.DataFrame, output_path: Path = OUTPUT_DATA_PATH) -> pd.DataFrame:
    """Final quality validation and export of cleaned dataset."""
    # Step 9: Final Validation
    null_count = df.isnull().sum().sum()
    dup_count = df.duplicated().sum()
    print("[Step 9] Final Validation Results:")
    print(f" - Total Records : {df.shape[0]}")
    print(f" - Total Columns : {df.shape[1]}")
    print(f" - Total Nulls   : {null_count}")
    print(f" - Total Dups    : {dup_count}")
    
    if null_count > 0:
        raise ValueError(f"Cleaned dataset still contains {null_count} null values!")
        
    # Step 10: Save Dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[Step 10] Cleaned dataset saved successfully to: {output_path.name}")
    return df

def run_preprocessing_pipeline() -> pd.DataFrame:
    """Run end-to-end preprocessing pipeline."""
    print("=" * 70)
    print(" MCA MAJOR PROJECT: DATA PREPROCESSING PIPELINE ")
    print("=" * 70)
    raw_df = load_data()
    perform_data_quality_audit(raw_df)
    clean_df = clean_missing_and_duplicates(raw_df)
    encoded_df, _ = encode_demographics(clean_df)
    target_df = prepare_interest_target_variables(encoded_df)
    final_df = validate_and_save(target_df)
    print("=" * 70)
    return final_df

if __name__ == "__main__":
    run_preprocessing_pipeline()
