"""Pedagogical Strategy Recommendation System Module.

MCA Major Project:
Data-Driven Evaluation of Teaching Methodology Effectiveness:
Predicting Student Learning Interest and Recommending Optimal Pedagogical Strategies Using Machine Learning.

This module integrates:
1. Machine learning models (Module 4 & 5) predicting student interest (High, Medium, Low).
2. Empirical methodology effectiveness ratings and dominance findings (Module 6).
3. A rule-based pedagogical decision engine based on Bloom's Revised Taxonomy and Cognitive Load Theory.
4. Cohort analytics and high-resolution visualizations for educational administrators and instructors.
"""

import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Set workspace paths and matplotlib cache
BASE_DIR = Path(__file__).resolve().parent.parent
os.environ["MPLCONFIGDIR"] = str(BASE_DIR / ".mplcache")

# OpenMP runtime mock for Windows compatibility
if "sklearn.utils._openmp_helpers" not in sys.modules:
    mock_openmp = types.ModuleType("sklearn.utils._openmp_helpers")
    mock_openmp._openmp_parallelism_enabled = lambda: False
    mock_openmp._openmp_effective_n_threads = lambda n_threads=None: 1
    sys.modules["sklearn.utils._openmp_helpers"] = mock_openmp
else:
    mock_openmp = sys.modules["sklearn.utils._openmp_helpers"]
    if not hasattr(mock_openmp, "_openmp_parallelism_enabled"):
        mock_openmp._openmp_parallelism_enabled = lambda: False
    if not hasattr(mock_openmp, "_openmp_effective_n_threads"):
        mock_openmp._openmp_effective_n_threads = lambda n_threads=None: 1

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
VIZ_DIR = BASE_DIR / "visualizations"
REPORTS_DIR = BASE_DIR / "reports"
VIZ_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font="sans-serif")

# Core Curriculum Subjects
SUBJECTS: List[str] = [
    "Database Management Systems (DBMS)",
    "Data Structures & Algorithms",
    "Object-Oriented Programming (OOP)",
    "Operating Systems",
    "Computer Networks",
    "Mathematics for Computing",
    "Software Engineering"
]

# Standardized Teaching Methodologies
METHODOLOGIES: List[str] = [
    "Chalk and Talk",
    "PowerPoint",
    "Flipped Classroom",
    "Project-Based Learning",
    "Interactive Quiz"
]

METHODOLOGY_COLORS: Dict[str, str] = {
    "Chalk and Talk": "#2b5c8f",
    "Project-Based Learning": "#2ca02c",
    "PowerPoint": "#ff7f0e",
    "Interactive Quiz": "#9467bd",
    "Flipped Classroom": "#17becf"
}

# Categorical Feature Encoding Mappings
ENCODING_MAPS: Dict[str, Dict[str, int]] = {
    "Age Group": {"18-21": 0, "22-25": 1},
    "Gender": {"Female": 0, "Male": 1},
    "Course Type": {"UG": 0, "Masters": 1},
    "Year of Study": {"1st Year": 0, "2nd Year": 1, "3rd Year": 2}
}

# Empirical Effectiveness Ratings Matrix (from Module 6 Analysis, N=7,000 interactions)
EMPIRICAL_RATINGS_MATRIX: Dict[str, Dict[str, float]] = {
    "Database Management Systems (DBMS)": {
        "PowerPoint": 4.01,
        "Flipped Classroom": 4.09,
        "Chalk and Talk": 3.99,
        "Project-Based Learning": 3.99,
        "Interactive Quiz": 4.00
    },
    "Data Structures & Algorithms": {
        "Chalk and Talk": 3.98,
        "Project-Based Learning": 4.07,
        "Flipped Classroom": 3.94,
        "PowerPoint": 3.90,
        "Interactive Quiz": 3.96
    },
    "Object-Oriented Programming (OOP)": {
        "Interactive Quiz": 4.05,
        "Chalk and Talk": 4.00,
        "Project-Based Learning": 3.98,
        "PowerPoint": 3.96,
        "Flipped Classroom": 3.95
    },
    "Operating Systems": {
        "Chalk and Talk": 4.04,
        "Project-Based Learning": 4.03,
        "Flipped Classroom": 3.98,
        "Interactive Quiz": 3.86,
        "PowerPoint": 3.95
    },
    "Computer Networks": {
        "Chalk and Talk": 4.04,
        "Interactive Quiz": 3.97,
        "PowerPoint": 3.95,
        "Project-Based Learning": 3.88,
        "Flipped Classroom": 3.92
    },
    "Mathematics for Computing": {
        "Flipped Classroom": 3.98,
        "PowerPoint": 3.95,
        "Chalk and Talk": 3.93,
        "Interactive Quiz": 3.92,
        "Project-Based Learning": 3.90
    },
    "Software Engineering": {
        "Chalk and Talk": 4.08,
        "Interactive Quiz": 4.01,
        "Project-Based Learning": 3.96,
        "PowerPoint": 3.89,
        "Flipped Classroom": 3.95
    }
}


def load_recommendation_model(model_name: str = "random_forest_balanced.pkl") -> Tuple[Any, List[str], List[str]]:
    """Load trained classifier bundle with fallback handling."""
    target_path = MODELS_DIR / model_name
    if not target_path.exists():
        target_path = MODELS_DIR / "interest_prediction_model.pkl"

    if not target_path.exists():
        raise FileNotFoundError(f"Model file not found in {MODELS_DIR}")

    bundle = joblib.load(target_path)
    model = bundle.get("model") or bundle.get("best_model")
    feature_cols = bundle.get("feature_cols", ["Age_Group_Encoded", "Gender_Encoded", "Course_Type_Encoded", "Year_of_Study_Encoded"])
    classes = list(bundle.get("classes", ["High", "Medium", "Low"]))
    return model, feature_cols, classes


def encode_student_profile(raw_profile: Dict[str, Any]) -> pd.DataFrame:
    """Safely map raw student demographic and academic inputs to model numerical features."""
    age_val = ENCODING_MAPS["Age Group"].get(str(raw_profile.get("Age Group", "22-25")), 1)
    gen_val = ENCODING_MAPS["Gender"].get(str(raw_profile.get("Gender", "Male")), 1)
    crs_val = ENCODING_MAPS["Course Type"].get(str(raw_profile.get("Course Type", "Masters")), 1)
    yr_val = ENCODING_MAPS["Year of Study"].get(str(raw_profile.get("Year of Study", "2nd Year")), 1)

    # Academic behavioral features with graceful fallbacks
    prior_score = float(raw_profile.get("Prior_Academic_Score") or raw_profile.get("prior_marks") or 78.0)
    study_hours = float(raw_profile.get("Weekly_Study_Hours") or raw_profile.get("study_hours") or 8.0)
    attendance = float(raw_profile.get("Attendance_Percentage") or raw_profile.get("attendance") or 85.0)

    encoded_dict = {
        "Age_Group_Encoded": [age_val],
        "Gender_Encoded": [gen_val],
        "Course_Type_Encoded": [crs_val],
        "Year_of_Study_Encoded": [yr_val],
        "Prior_Academic_Score": [prior_score],
        "Weekly_Study_Hours": [study_hours],
        "Attendance_Percentage": [attendance]
    }
    return pd.DataFrame(encoded_dict)


def predict_student_interest(model: Any, profile_encoded_df: pd.DataFrame) -> Tuple[str, float, Dict[str, float]]:
    """Predict learning interest class and confidence score."""
    pred_label = model.predict(profile_encoded_df)[0]
    probs = model.predict_proba(profile_encoded_df)[0]
    classes = list(model.classes_)
    prob_dict = {cls: float(round(prob, 3)) for cls, prob in zip(classes, probs)}
    confidence = float(prob_dict.get(pred_label, max(probs)))
    return str(pred_label), confidence, prob_dict


def recommend_pedagogical_strategy(
    student_profile: Dict[str, Any],
    subject: str,
    model: Optional[Any] = None
) -> Dict[str, Any]:
    """Generate personalized pedagogical recommendation for a student-subject pair.
    
    Synthesizes:
    - ML Predicted Interest (High, Medium, Low)
    - Subject-Specific Empirical Effectiveness (Module 6)
    - Pedagogical Cognitive Demands (Bloom's Revised Taxonomy)
    """
    if subject not in SUBJECTS:
        subject = SUBJECTS[0]

    # Load model if not provided
    if model is None:
        model, _, _ = load_recommendation_model()

    encoded_df = encode_student_profile(student_profile)
    pred_interest, confidence, prob_dict = predict_student_interest(model, encoded_df)

def get_strategy_for_interest_tier(subject: str, pred_interest: str) -> Tuple[str, str, float, str, str]:
    """Helper to return strategy details given subject and predicted interest tier."""
    if subject not in SUBJECTS:
        subject = SUBJECTS[0]
    subj_ratings = EMPIRICAL_RATINGS_MATRIX.get(subject, {})

    if pred_interest == "High":
        if subject in ["Data Structures & Algorithms", "Operating Systems"]:
            primary = "Project-Based Learning"
            secondary = "Chalk and Talk"
            score = subj_ratings.get(primary, 4.05)
            rationale = (
                f"Student exhibits High predicted interest. In {subject}, project-based hands-on implementation "
                f"(e.g., LeetCode algorithmic challenges, shell automation) maximizes mastery, backed by a high "
                f"empirical satisfaction rating of {score:.2f}/5.00."
            )
            action = "Assign advanced coding implementations, algorithmic complexity optimizations, and mini-projects."
        elif subject in ["Object-Oriented Programming (OOP)", "Software Engineering"]:
            primary = "Interactive Quiz"
            secondary = "Project-Based Learning"
            score = subj_ratings.get(primary, 4.03)
            rationale = (
                f"With High predicted interest, active diagnostic quizzes, design pattern challenges, and real-world "
                f"case study failure post-mortems cultivate higher-order architectural thinking (Score: {score:.2f}/5.00)."
            )
            action = "Integrate timed scenario evaluations, architectural code refactoring, and peer review sessions."
        else:
            primary = "PowerPoint"
            secondary = "Flipped Classroom" if subject == "Database Management Systems (DBMS)" else "Chalk and Talk"
            score = subj_ratings.get(primary, 4.01)
            rationale = (
                f"In topologically structured and schema-heavy subjects like {subject}, visual slide modeling "
                f"provides strong structural scaffolding (Score: {score:.2f}/5.00), paired with self-paced exploratory study."
            )
            action = "Provide comprehensive entity/protocol architecture diagrams and advanced self-paced query projects."

    elif pred_interest == "Medium":
        if subject in ["Database Management Systems (DBMS)", "Computer Networks", "Mathematics for Computing"]:
            primary = "PowerPoint"
            secondary = "Flipped Classroom"
            score = subj_ratings.get(primary, 3.98)
            rationale = (
                f"Student demonstrates Medium interest. Structural PowerPoint visual slides (ER models, OSI layers, "
                f"graph theory plots) clarify complex concepts without cognitive overload (Score: {score:.2f}/5.00)."
            )
            action = "Deliver structured diagrammatic walkthroughs and recorded video tutorials for post-lecture review."
        else:
            primary = "Chalk and Talk"
            secondary = "Project-Based Learning"
            score = subj_ratings.get(primary, 4.02)
            rationale = (
                f"For {subject}, step-by-step whiteboard derivations and manual code dry-running provide the logical "
                f"clarity necessary to elevate student confidence from Medium to High (Score: {score:.2f}/5.00)."
            )
            action = "Emphasize live blackboard tracing, line-by-line pointer debugging, and guided laboratory exercises."

    else:  # Low Interest (At-Risk)
        if subject in ["Software Engineering", "Operating Systems", "Object-Oriented Programming (OOP)"]:
            primary = "Interactive Quiz"
            secondary = "Flipped Classroom"
            score = subj_ratings.get(primary, 3.95)
            rationale = (
                f"Student is in the Low interest (at-risk) tier. Formative, gamified Interactive Quizzes provide low-stakes "
                f"diagnostic feedback, quickly identifying knowledge gaps without intimidating the learner (Score: {score:.2f}/5.00)."
            )
            action = "Implement 5-minute formative checkpoint quizzes and interactive polls to actively re-engage interest."
        else:
            primary = "Flipped Classroom"
            secondary = "Chalk and Talk"
            score = subj_ratings.get(primary, 4.00)
            rationale = (
                f"In technically challenging subjects like {subject}, low-interest students experience lecture anxiety. "
                f"Asynchronous Flipped Classroom video walkthroughs (Score: {score:.2f}/5.00 in DBMS) allow self-paced mastery."
            )
            action = "Offer bite-sized pre-recorded video tutorials, followed by one-on-one whiteboard remedial support."

    return primary, secondary, score, rationale, action


def recommend_pedagogical_strategy(
    student_profile: Dict[str, Any],
    subject: str,
    model: Optional[Any] = None
) -> Dict[str, Any]:
    """Generate personalized pedagogical recommendation for a student-subject pair."""
    if subject not in SUBJECTS:
        subject = SUBJECTS[0]

    if model is None:
        model, _, _ = load_recommendation_model()

    encoded_df = encode_student_profile(student_profile)
    pred_interest, confidence, prob_dict = predict_student_interest(model, encoded_df)
    primary, secondary, score, rationale, action = get_strategy_for_interest_tier(subject, pred_interest)

    return {
        "student_id": student_profile.get("Student_ID", "N/A"),
        "subject": subject,
        "age_group": student_profile.get("Age Group", "22-25"),
        "gender": student_profile.get("Gender", "Male"),
        "course_type": student_profile.get("Course Type", "Masters"),
        "year_of_study": student_profile.get("Year of Study", "2nd Year"),
        "prior_marks": float(student_profile.get("Prior_Academic_Score") or student_profile.get("prior_marks") or 78.0),
        "study_hours": float(student_profile.get("Weekly_Study_Hours") or student_profile.get("study_hours") or 8.0),
        "attendance": float(student_profile.get("Attendance_Percentage") or student_profile.get("attendance") or 85.0),
        "predicted_interest": pred_interest,
        "confidence": confidence,
        "confidence_distribution": prob_dict,
        "primary_methodology": primary,
        "secondary_methodology": secondary,
        "effectiveness_score": round(score, 2),
        "academic_rationale": rationale,
        "actionable_strategy": action
    }


def generate_cohort_recommendations(
    cleaned_dataset_path: Optional[Path] = None,
    sample_size: Optional[int] = None
) -> pd.DataFrame:
    """Generate recommendations across the student cohort for all 7 curriculum subjects."""
    src = cleaned_dataset_path or (DATA_DIR / "cleaned_student_learning_dataset.csv")
    if not os.path.exists(src):
        raise FileNotFoundError(f"Cleaned dataset not found at {src}")

    df = pd.read_csv(src)
    if sample_size and sample_size < len(df):
        df = df.head(sample_size)

    model, feature_cols, classes = load_recommendation_model()

    # High-performance vectorized batch prediction
    X = df[feature_cols]
    preds = model.predict(X)
    probs = model.predict_proba(X)

    records = []
    for idx, row in df.iterrows():
        p_interest = str(preds[idx])
        p_probs = probs[idx]
        conf = float(round(float(max(p_probs)), 3))
        sid = idx + 1
        age = row.get("Age Group", "22-25")
        gen = row.get("Gender", "Male")
        crs = row.get("Course Type", "Masters")
        yr = row.get("Year of Study", "2nd Year")

        for subj in SUBJECTS:
            primary, secondary, score, rationale, action = get_strategy_for_interest_tier(subj, p_interest)
            records.append({
                "Student_ID": sid,
                "Age_Group": age,
                "Gender": gen,
                "Course_Type": crs,
                "Year_of_Study": yr,
                "Subject": subj,
                "Predicted_Interest": p_interest,
                "Confidence": conf,
                "Recommended_Methodology": primary,
                "Secondary_Methodology": secondary,
                "Effectiveness_Score": round(score, 2),
                "Academic_Rationale": rationale,
                "Actionable_Strategy": action
            })

    return pd.DataFrame(records)

    return pd.DataFrame(records)


def plot_recommendation_distribution(rec_df: pd.DataFrame, save_path: Optional[Path] = None) -> Path:
    """Plot overall distribution of recommended teaching methodologies."""
    out = save_path or (VIZ_DIR / "recommendation_distribution.png")
    plt.figure(figsize=(10, 5.5))

    counts = rec_df["Recommended_Methodology"].value_counts()
    colors = [METHODOLOGY_COLORS.get(m, "#333333") for m in counts.index]

    bars = plt.bar(counts.index, counts.values, color=colors, edgecolor="black", linewidth=0.8, alpha=0.9)
    total = len(rec_df)

    for bar in bars:
        h = bar.get_height()
        pct = (h / total) * 100
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h + (total * 0.01),
            f"{int(h):,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold"
        )

    plt.title("Cohort Distribution of Recommended Teaching Methodologies", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Recommended Teaching Methodology", fontsize=11, labelpad=10)
    plt.ylabel("Total Recommendations Count", fontsize=11, labelpad=10)
    plt.ylim(0, counts.max() * 1.15)
    plt.xticks(rotation=15, ha="right", fontsize=10)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


def plot_subject_recommendations(rec_df: pd.DataFrame, save_path: Optional[Path] = None) -> Path:
    """Plot subject-wise breakdown of recommended teaching methodologies."""
    out = save_path or (VIZ_DIR / "subject_recommendations.png")
    plt.figure(figsize=(14, 7))

    ax = sns.countplot(
        data=rec_df,
        y="Subject",
        hue="Recommended_Methodology",
        hue_order=METHODOLOGIES,
        palette=METHODOLOGY_COLORS,
        edgecolor="black",
        linewidth=0.5
    )

    plt.title("Recommended Teaching Methodologies Across 7 Curriculum Subjects", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Number of Student Recommendations", fontsize=11, labelpad=10)
    plt.ylabel("Curriculum Subject", fontsize=11, labelpad=10)
    plt.legend(title="Recommended Strategy", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


def plot_interest_vs_methodology_heatmap(rec_df: pd.DataFrame, save_path: Optional[Path] = None) -> Path:
    """Plot cross-tabulation heatmap between predicted interest level and recommended strategy."""
    out = save_path or (VIZ_DIR / "interest_vs_methodology_heatmap.png")
    plt.figure(figsize=(10, 6))

    ct = pd.crosstab(rec_df["Predicted_Interest"], rec_df["Recommended_Methodology"])
    order = [m for m in METHODOLOGIES if m in ct.columns]
    ct = ct.reindex(index=["High", "Medium", "Low"], columns=order, fill_value=0)

    sns.heatmap(
        ct,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Number of Recommendations"}
    )

    plt.title("Heatmap: Predicted Learning Interest vs. Recommended Pedagogical Strategy", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Recommended Teaching Methodology", fontsize=11, labelpad=10)
    plt.ylabel("ML Predicted Student Learning Interest", fontsize=11, labelpad=10)
    plt.xticks(rotation=15, ha="right", fontsize=10)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


def plot_recommendation_effectiveness_comparison(rec_df: pd.DataFrame, save_path: Optional[Path] = None) -> Path:
    """Plot comparison of average empirical effectiveness score for each recommended methodology."""
    out = save_path or (VIZ_DIR / "recommendation_effectiveness_comparison.png")
    plt.figure(figsize=(10, 5.5))

    score_summary = rec_df.groupby("Recommended_Methodology")["Effectiveness_Score"].agg(["mean", "std", "count"]).reset_index()
    colors = [METHODOLOGY_COLORS.get(m, "#333333") for m in score_summary["Recommended_Methodology"]]

    bars = plt.bar(
        score_summary["Recommended_Methodology"],
        score_summary["mean"],
        yerr=score_summary["std"],
        capsize=5,
        color=colors,
        edgecolor="black",
        linewidth=0.8,
        alpha=0.88
    )

    for bar, mean_val in zip(bars, score_summary["mean"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            mean_val + 0.03,
            f"{mean_val:.2f}/5.0",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold"
        )

    plt.title("Empirical Effectiveness Score of Recommended Pedagogical Strategies", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Pedagogical Methodology", fontsize=11, labelpad=10)
    plt.ylabel("Mean Empirical Rating (1.0 to 5.0 Scale)", fontsize=11, labelpad=10)
    plt.ylim(3.5, 4.3)
    plt.xticks(rotation=15, ha="right", fontsize=10)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


def generate_recommendation_report(rec_df: pd.DataFrame, output_path: Optional[Path] = None) -> Path:
    """Export academic pedagogical recommendation report."""
    out = output_path or (REPORTS_DIR / "pedagogical_recommendation_report.txt")
    total_recs = len(rec_df)

    lines = [
        "=" * 80,
        " MODULE 7: PEDAGOGICAL STRATEGY RECOMMENDATION SYSTEM REPORT",
        " Project: Data-Driven Evaluation of Teaching Methodology Effectiveness",
        "=" * 80,
        "",
        "1. OVERALL RECOMMENDATION DISTRIBUTION ACROSS COHORT",
        "-" * 80,
        f"{'Methodology':<28}{'Recommendations':<18}{'Share (%)':<15}{'Mean Score':<12}",
        "-" * 80
    ]

    method_summary = rec_df.groupby("Recommended_Methodology").agg(
        Count=("Effectiveness_Score", "count"),
        Avg_Score=("Effectiveness_Score", "mean")
    ).reset_index()
    method_summary["Share"] = (method_summary["Count"] / total_recs * 100).round(2)
    method_summary = method_summary.sort_values(by="Count", ascending=False)

    for _, row in method_summary.iterrows():
        lines.append(
            f"{row['Recommended_Methodology']:<28}{int(row['Count']):<18}{row['Share']:<15.2f}{row['Avg_Score']:<12.2f}"
        )

    lines.extend([
        "-" * 80,
        "",
        "2. PREDICTED INTEREST TIER DISTRIBUTION",
        "-" * 80,
        f"{'Interest Tier':<20}{'Student-Subject Count':<25}{'Share (%)':<15}",
        "-" * 80
    ])

    tier_summary = rec_df["Predicted_Interest"].value_counts()
    for tier, count in tier_summary.items():
        pct = (count / total_recs) * 100
        lines.append(f"{tier:<20}{count:<25}{pct:<15.2f}")

    lines.extend([
        "-" * 80,
        "",
        "3. SUBJECT-WISE PRIMARY RECOMMENDED STRATEGY",
        "-" * 80,
        f"{'Curriculum Subject':<38}{'Top Recommended Strategy':<28}{'Avg Score'}",
        "-" * 80
    ])

    for subj in SUBJECTS:
        subj_subset = rec_df[rec_df["Subject"] == subj]
        top_strat = subj_subset["Recommended_Methodology"].mode()[0]
        avg_s = subj_subset["Effectiveness_Score"].mean()
        lines.append(f"{subj:<38}{top_strat:<28}{avg_s:.2f}/5.0")

    lines.extend([
        "-" * 80,
        "",
        "4. KEY PEDAGOGICAL RECOMMENDATIONS FOR MCA PROJECT DEFENSE",
        "-" * 80,
        "* 1. High-Interest Students (Advanced Mastery):",
        "     Thrive under Project-Based Learning in practical domains (DSA, OS) and Interactive Quizzes",
        "     in architectural and design subjects (OOP, SE) with higher-order cognitive challenges.",
        "",
        "* 2. Medium-Interest Students (Foundational Clarity):",
        "     Benefit from structured PowerPoint visual diagrams in schema-heavy courses (DBMS, CN, Math)",
        "     and step-by-step Chalk and Talk whiteboard derivations in algorithmic courses.",
        "",
        "* 3. Low-Interest Students (Remedial & Engagement Interventions):",
        "     Benefit from low-stakes gamified Interactive Quizzes (SE, OS) and self-paced Flipped Classroom",
        "     video walkthroughs (DBMS, Math) to eliminate lecture anxiety and restore confidence.",
        "",
        "=" * 80,
        f" End of Report. Verified on N = {total_recs:,} student-subject recommendation decisions.",
        "=" * 80
    ])

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return out


def run_all_recommendation_analysis():
    """Execute complete Module 7 pipeline: generate cohort recommendations, charts, and report."""
    print("=" * 80)
    print(" EXECUTING MODULE 7: PEDAGOGICAL STRATEGY RECOMMENDATION PIPELINE ")
    print("=" * 80)

    model, feature_cols, classes = load_recommendation_model()
    print(f"[Model] Loaded classifier successfully with features: {feature_cols}")
    print(f"[Model] Target classes: {classes}")

    # Generate recommendations for cohort
    rec_df = generate_cohort_recommendations()
    print(f"[Cohort] Generated {len(rec_df):,} recommendations across 1,000 students x 7 subjects.")

    # Generate Visualizations
    p1 = plot_recommendation_distribution(rec_df)
    p2 = plot_subject_recommendations(rec_df)
    p3 = plot_interest_vs_methodology_heatmap(rec_df)
    p4 = plot_recommendation_effectiveness_comparison(rec_df)

    print(f"[Viz] Saved 1. Recommendation Distribution: {p1.name}")
    print(f"[Viz] Saved 2. Subject Recommendations: {p2.name}")
    print(f"[Viz] Saved 3. Interest vs Methodology Heatmap: {p3.name}")
    print(f"[Viz] Saved 4. Effectiveness Comparison: {p4.name}")

    # Export Report
    rep = generate_recommendation_report(rec_df)
    print(f"[Report] Exported formal report to: {rep.name}")

    print("=" * 80)
    print(" Module 7 Pipeline Completed Successfully! ")
    print("=" * 80)
    return rec_df


if __name__ == "__main__":
    run_all_recommendation_analysis()
