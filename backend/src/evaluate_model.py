"""Model Evaluation and Diagnostics Module.

Computes:
1. Accuracy, Precision, Recall, Macro/Weighted F1-Score on Holdout Test Set.
2. Full Multi-Class Classification Report.
3. Confusion Matrix Visualization (saved to visualizations/confusion_matrix.png).
4. Feature Importance & Influence Analysis (saved to visualizations/feature_importance.png).
5. Cross-Subject Prediction Diagnostics across all 7 academic subjects.
"""

import os
import sys
import types
from pathlib import Path
from typing import Optional

# Ensure OpenMP compatibility on Windows
if "sklearn.utils._openmp_helpers" not in sys.modules:
    mock_openmp = types.ModuleType("sklearn.utils._openmp_helpers")
    mock_openmp._openmp_parallelism_enabled = lambda: False
    mock_openmp._openmp_effective_n_threads = lambda n_threads=None: 1
    sys.modules["sklearn.utils._openmp_helpers"] = mock_openmp

# Set matplotlib cache directory to workspace to avoid Windows permission warnings
BASE_DIR = Path(__file__).resolve().parent.parent
os.environ["MPLCONFIGDIR"] = str(BASE_DIR / ".mplcache")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_student_learning_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
VIZ_DIR = BASE_DIR / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

def evaluate_best_model(model_path: Optional[Path] = None):
    """Load serialized model, evaluate on holdout test set, and generate diagnostic plots."""
    target_path = model_path or (MODELS_DIR / "interest_prediction_model.pkl")
    if not target_path.exists():
        raise FileNotFoundError(f"Model file not found at {target_path}. Run train_model.py first.")
        
    bundle = joblib.load(target_path)
    model = bundle.get("best_model") or bundle.get("model")
    model_name = bundle.get("best_model_name", "Balanced Random Forest")
    target_subject = bundle.get("target_subject", "Database Management Systems (DBMS)")
    feature_cols = bundle.get("feature_cols", [
        "Age_Group_Encoded", "Gender_Encoded", "Course_Type_Encoded", "Year_of_Study_Encoded",
        "Prior_Academic_Score", "Weekly_Study_Hours", "Attendance_Percentage"
    ])
    classes = bundle.get("classes", ["High", "Medium", "Low"])
    
    print("=" * 75)
    print(f" EVALUATING BEST MODEL: {model_name} for {target_subject} ")
    print("=" * 75)
    
    df = pd.read_csv(DATA_PATH)
    X = df[feature_cols]
    y = df[f"{target_subject} - Interest_Target_3Class"]
    
    # 80/20 Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Predict on unseen test set
    labels = ["High", "Medium", "Low"]
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    
    print(f"\n[Test Set Performance]")
    print(f"Accuracy   : {acc*100:.2f}%")
    print(f"Macro F1   : {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    
    # 1. Classification Report
    report = classification_report(y_test, y_pred, labels=labels, zero_division=0)
    print("\n--- CLASSIFICATION REPORT (UNSEEN TEST DATA) ---")
    print(report)
    
    # 2. Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=True)
    plt.title(f"Holdout Test Confusion Matrix: {model_name}\nAccuracy: {acc*100:.1f}% | Subject: {target_subject}", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Learning Interest Level", fontsize=11)
    plt.ylabel("Actual Learning Interest Level", fontsize=11)
    plt.tight_layout()
    cm_path = VIZ_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Evaluation] Saved Confusion Matrix to: {cm_path.name}")
    
    # 3. Feature Importance Plot (Coefficients or Gini Importances)
    feature_display_map = {
        "Age_Group_Encoded": "Age Group",
        "Gender_Encoded": "Gender",
        "Course_Type_Encoded": "Course Type",
        "Year_of_Study_Encoded": "Year of Study",
        "Prior_Academic_Score": "Prior Marks (%)",
        "Weekly_Study_Hours": "Weekly Study Hours",
        "Attendance_Percentage": "Attendance Rate (%)"
    }
    clean_feature_names = [feature_display_map.get(col, col) for col in feature_cols]
    
    if hasattr(model, "feature_importances_"):
        weights = model.feature_importances_
        metric_label = "Relative Feature Importance"
    elif hasattr(model, "coef_"):
        weights = np.mean(np.abs(model.coef_), axis=0)
        metric_label = "Mean Absolute Coefficient Weight"
    else:
        weights = np.ones(len(clean_feature_names)) / len(clean_feature_names)
        metric_label = "Normalized Weight"
        
    fi_df = pd.DataFrame({
        "Feature": clean_feature_names,
        "Importance Weight": weights
    }).sort_values(by="Importance Weight", ascending=False)
    
    plt.figure(figsize=(8, 4.5))
    palette = sns.color_palette("viridis", len(fi_df))
    sns.barplot(data=fi_df, x="Importance Weight", y="Feature", hue="Feature", palette=palette, legend=False)
    plt.title(f"Predictor Feature Importance ({model_name})", fontsize=12, fontweight="bold")
    plt.xlabel(metric_label, fontsize=11)
    plt.ylabel("Student Attribute", fontsize=11)
    plt.tight_layout()
    fi_path = VIZ_DIR / "feature_importance.png"
    plt.savefig(fi_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Evaluation] Saved Feature Importance to: {fi_path.name}")
    
    # 4. Cross-Subject Diagnostics
    subject_models = bundle.get("subject_models", {})
    if subject_models:
        print("\n--- CROSS-SUBJECT PREDICTION EVALUATION ---")
        subj_rows = []
        for subj, s_clf in subject_models.items():
            subj_target = f"{subj} - Interest_Target_3Class"
            if subj_target in df.columns:
                s_y = df[subj_target]
                _, s_X_te, _, s_y_te = train_test_split(X, s_y, test_size=0.20, random_state=42, stratify=s_y)
                s_pred = s_clf.predict(s_X_te)
                s_acc = accuracy_score(s_y_te, s_pred)
                s_f1_w = f1_score(s_y_te, s_pred, average="weighted", zero_division=0)
                subj_rows.append({
                    "Subject": subj,
                    "Accuracy": f"{s_acc*100:.1f}%",
                    "Weighted F1": round(s_f1_w, 4)
                })
        print(pd.DataFrame(subj_rows).to_string(index=False))
        
    print("=" * 75)
    return report, fi_df

if __name__ == "__main__":
    evaluate_best_model()
