"""Model Training and Selection Module.

Trains and compares:
1. Decision Tree Classifier
2. Random Forest Classifier
3. Logistic Regression
4. Support Vector Machine (SVC)

Selects the best model and serializes it to models/interest_prediction_model.pkl,
models/random_forest_balanced.pkl, and individual model bundles.
"""

import sys
import types

# Ensure OpenMP compatibility on Windows
if "sklearn.utils._openmp_helpers" not in sys.modules:
    mock_openmp = types.ModuleType("sklearn.utils._openmp_helpers")
    mock_openmp._openmp_parallelism_enabled = lambda: False
    mock_openmp._openmp_effective_n_threads = lambda n_threads=None: 1
    sys.modules["sklearn.utils._openmp_helpers"] = mock_openmp

from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_student_learning_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = [
    "Database Management Systems (DBMS)",
    "Data Structures & Algorithms",
    "Object-Oriented Programming (OOP)",
    "Operating Systems",
    "Computer Networks",
    "Mathematics for Computing",
    "Software Engineering"
]

FEATURE_COLS = [
    "Age_Group_Encoded",
    "Gender_Encoded",
    "Course_Type_Encoded",
    "Year_of_Study_Encoded",
    "Prior_Academic_Score",
    "Weekly_Study_Hours",
    "Attendance_Percentage"
]

def load_training_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned dataset and return feature matrix X and full dataframe."""
    df = pd.read_csv(DATA_PATH)
    return df[FEATURE_COLS], df

def get_candidate_models() -> Dict[str, object]:
    """Return dictionary of ML classifiers for comparison."""
    return {
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=6, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Support Vector Machine (SVM)": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)
    }

def train_and_compare_models(target_subject: str = "Database Management Systems (DBMS)"):
    """Train all 4 candidate classifiers for a target subject and select the best model."""
    print("=" * 75)
    print(f" TRAINING & COMPARING CLASSIFIERS FOR: {target_subject} ")
    print("=" * 75)
    
    X, df = load_training_data()
    y = df[f"{target_subject} - Interest_Target_3Class"]
    
    # Train-Test Split (80% Train, 20% Test, Stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    models = get_candidate_models()
    comparison_results = []
    trained_models = {}
    
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        
        comparison_results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision (Weighted)": round(prec, 4),
            "Recall (Weighted)": round(rec, 4),
            "F1-Score (Weighted)": round(f1, 4)
        })
        trained_models[name] = clf
        
    comp_df = pd.DataFrame(comparison_results).sort_values(by="F1-Score (Weighted)", ascending=False)
    print("\n--- MODEL PERFORMANCE COMPARISON TABLE ---")
    print(comp_df.to_string(index=False))
    
    # Select Best Model based on F1-Score & Accuracy
    best_model_name = comp_df.iloc[0]["Model"]
    best_clf = trained_models[best_model_name]
    print(f"\n[Selection] Best Model Selected: {best_model_name}")
    
    # Train models for all 7 subjects and bundle them for full recommendation & prediction support
    subject_models = {}
    for subj in SUBJECTS:
        subj_y = df[f"{subj} - Interest_Target_3Class"]
        X_tr, _, y_tr, _ = train_test_split(X, subj_y, test_size=0.20, random_state=42, stratify=subj_y)
        clf = RandomForestClassifier(n_estimators=150, max_depth=6, class_weight="balanced", random_state=42)
        clf.fit(X_tr, y_tr)
        subject_models[subj] = clf
        
    # Serialize model bundle
    save_payload = {
        "best_model_name": best_model_name,
        "best_model": best_clf,
        "model": best_clf,
        "subject_models": subject_models,
        "feature_cols": FEATURE_COLS,
        "target_subject": target_subject,
        "classes": sorted(list(set(y)))
    }
    
    # Save main bundle
    model_path = MODELS_DIR / "interest_prediction_model.pkl"
    joblib.dump(save_payload, model_path)
    print(f"[Export] Saved best model and subject model bundle to: {model_path.name}")

    # Also save random_forest_balanced.pkl for direct loader compatibility
    rf_payload = {
        "model_name": "Balanced Random Forest",
        "best_model": trained_models["Random Forest"],
        "model": trained_models["Random Forest"],
        "subject_models": subject_models,
        "feature_cols": FEATURE_COLS,
        "target_subject": target_subject,
        "classes": sorted(list(set(y)))
    }
    joblib.dump(rf_payload, MODELS_DIR / "random_forest_balanced.pkl")

    # Save decision_tree_balanced.pkl
    dt_payload = {
        "model_name": "Balanced Decision Tree",
        "best_model": trained_models["Decision Tree"],
        "model": trained_models["Decision Tree"],
        "feature_cols": FEATURE_COLS,
        "classes": sorted(list(set(y)))
    }
    joblib.dump(dt_payload, MODELS_DIR / "decision_tree_balanced.pkl")

    # Save logistic_regression_balanced.pkl
    lr_payload = {
        "model_name": "Balanced Logistic Regression",
        "best_model": trained_models["Logistic Regression"],
        "model": trained_models["Logistic Regression"],
        "feature_cols": FEATURE_COLS,
        "classes": sorted(list(set(y)))
    }
    joblib.dump(lr_payload, MODELS_DIR / "logistic_regression_balanced.pkl")
    print("[Export] All model artifacts serialized successfully.")
    
    return comp_df, best_clf, (X_test, y_test)

if __name__ == "__main__":
    train_and_compare_models()
