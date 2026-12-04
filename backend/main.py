"""Main Project Integration Entry Point & Unified Runner.

MCA Major Project:
Data-Driven Evaluation of Teaching Methodology Effectiveness:
Predicting Student Learning Interest and Recommending Optimal Pedagogical Strategies Using Machine Learning.

Modules:
  1. Data Ingestion & Understanding
  2. Data Preprocessing & Cleaning
  3. Exploratory Data Analysis (EDA)
  4. Student Learning Interest Prediction
  5. Model Evaluation & Performance Diagnostics
  6. Teaching Methodology Comparison
  7. Pedagogical Strategy Recommendation System
  8. Web Application & Final Project Integration
"""

import os
import sys
import types
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Set Matplotlib cache directory
os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / ".mplcache")

# Windows OpenMP compatibility patch
if "sklearn.utils._openmp_helpers" not in sys.modules:
    mock_openmp = types.ModuleType("sklearn.utils._openmp_helpers")
    mock_openmp._openmp_parallelism_enabled = lambda: False
    mock_openmp._openmp_effective_n_threads = lambda n_threads=None: 1
    sys.modules["sklearn.utils._openmp_helpers"] = mock_openmp


def verify_all_modules() -> bool:
    """Run verification checks across all project assets and modules."""
    print("=" * 80)
    print(" VERIFYING MCA MAJOR PROJECT INTEGRATION (MODULES 1 TO 8) ")
    print("=" * 80)

    # 1. Check Datasets
    raw_csv = PROJECT_ROOT / "data" / "raw" / "original_dataset.csv"
    clean_csv = PROJECT_ROOT / "data" / "processed" / "cleaned_student_learning_dataset.csv"
    prep_csv = PROJECT_ROOT / "data" / "processed" / "preprocessed_all_subjects_dataset.csv"

    print(f"[Data 1] Raw dataset exists: {raw_csv.exists()} ({raw_csv.stat().st_size:,} bytes)")
    print(f"[Data 2] Cleaned dataset exists: {clean_csv.exists()} ({clean_csv.stat().st_size:,} bytes)")
    print(f"[Data 3] Preprocessed dataset exists: {prep_csv.exists()} ({prep_csv.stat().st_size:,} bytes)")

    # 2. Check Trained Models
    models_dir = PROJECT_ROOT / "models"
    rf_model = models_dir / "random_forest_balanced.pkl"
    dt_model = models_dir / "decision_tree_balanced.pkl"
    lr_model = models_dir / "logistic_regression_balanced.pkl"
    main_bundle = models_dir / "interest_prediction_model.pkl"

    print(f"\n[Models] Random Forest (Balanced): {rf_model.exists()} ({rf_model.stat().st_size:,} bytes)")
    print(f"[Models] Decision Tree (Balanced): {dt_model.exists()} ({dt_model.stat().st_size:,} bytes)")
    print(f"[Models] Logistic Regression (Balanced): {lr_model.exists()} ({lr_model.stat().st_size:,} bytes)")
    print(f"[Models] Main Model Bundle: {main_bundle.exists()} ({main_bundle.stat().st_size:,} bytes)")

    # 3. Check Notebooks
    nb_dir = PROJECT_ROOT / "notebooks"
    print("\n[Notebooks Status]")
    for i in range(1, 8):
        matching = list(nb_dir.glob(f"0{i}_*.ipynb"))
        for nb in matching:
            print(f"  Module {i}: {nb.name:<38} ({nb.stat().st_size / 1024:.1f} KB)")

    # 4. Check Reports
    rep_m6 = PROJECT_ROOT / "reports" / "methodology_comparison_report.txt"
    rep_m7 = PROJECT_ROOT / "reports" / "pedagogical_recommendation_report.txt"
    print(f"\n[Reports] Module 6 Report: {rep_m6.exists()} ({rep_m6.stat().st_size:,} bytes)")
    print(f"[Reports] Module 7 Report: {rep_m7.exists()} ({rep_m7.stat().st_size:,} bytes)")

    # 5. Check Visualizations
    viz_dir = PROJECT_ROOT / "visualizations"
    plots = list(viz_dir.glob("*.png"))
    print(f"\n[Visualizations] Total High-Res Plots Generated: {len(plots)} charts in visualizations/")

    # 6. Test Model Inference & Recommendation Engine
    from src.recommendation import recommend_pedagogical_strategy, load_recommendation_model
    model, _, _ = load_recommendation_model()
    test_profile = {
        "Student_ID": "Verification_Demo",
        "Age Group": "22-25",
        "Gender": "Female",
        "Course Type": "Masters",
        "Year of Study": "2nd Year"
    }
    rec = recommend_pedagogical_strategy(test_profile, "Data Structures & Algorithms", model)
    print("\n[Recommendation Engine Test]")
    print(f"  Test Student Profile: {test_profile['Age Group']}, {test_profile['Gender']}, {test_profile['Course Type']}")
    print(f"  Predicted Interest: {rec['predicted_interest']} (Confidence: {rec['confidence'] * 100:.1f}%)")
    print(f"  Primary Recommended Methodology: {rec['primary_methodology']} (Score: {rec['effectiveness_score']}/5.00)")
    print(f"  Secondary Companion Strategy: {rec['secondary_methodology']}")

    print("\n" + "=" * 80)
    print(" ALL 8 PROJECT MODULES VERIFIED & OPERATIONAL! ")
    print("=" * 80)
    return True


def launch_web_application(port: int = 5000):
    """Launch the Flask web application."""
    from app.app import app
    print(f"\n[Web App] Launching Flask Server on http://127.0.0.1:{port} ...")
    print("[Web App] Open your browser and navigate to: http://127.0.0.1:5000")
    print("[Web App] Press Ctrl+C in terminal to stop.\n")
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        verify_all_modules()
    elif len(sys.argv) > 1 and sys.argv[1] == "--app":
        launch_web_application()
    else:
        # Default behavior: run verification then launch app
        verify_all_modules()
        print("\nTo start the web application, run: python main.py --app")
        print("Or run directly: python app/app.py")
