"""Exploratory Data Analysis (EDA) Module.

Generates:
1. Demographic distributions (Age Group, Gender, Course Type, Year of Study).
2. Subject-wise 3-class interest distributions (Low, Medium, High).
3. Subject comparison boxplots (1-5 Likert scale analysis).
4. Methodology / study mode preference comparisons.
5. Demographic and subject interest correlation heatmaps.
"""

from pathlib import Path
from typing import Optional
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_student_learning_dataset.csv"
VIZ_DIR = BASE_DIR / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = [
    "Database Management Systems (DBMS)",
    "Data Structures & Algorithms",
    "Object-Oriented Programming (OOP)",
    "Operating Systems",
    "Computer Networks",
    "Mathematics for Computing",
    "Software Engineering"
]

SHORT_NAMES = ["DBMS", "DSA", "OOP", "OS", "CN", "Maths", "SE"]

def plot_demographics(df: pd.DataFrame, output_path: Optional[Path] = None):
    """Plot 4-panel demographic distribution."""
    out = output_path or (VIZ_DIR / "demographic_distribution.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.countplot(data=df, x="Gender", hue="Gender", legend=False, ax=axes[0, 0], palette=["#4A90E2", "#50E3C2"])
    axes[0, 0].set_title("Gender Distribution")
    axes[0, 0].set_ylabel("Number of Students")

    sns.countplot(data=df, x="Course Type", hue="Course Type", legend=False, ax=axes[0, 1], palette=["#F5A623", "#9013FE"])
    axes[0, 1].set_title("Course Type (Masters vs. UG)")
    axes[0, 1].set_ylabel("Number of Students")

    sns.countplot(data=df, x="Year of Study", hue="Year of Study", order=["1st Year", "2nd Year", "3rd Year"], legend=False, ax=axes[1, 0], palette="Blues_r")
    axes[1, 0].set_title("Year of Study Distribution")
    axes[1, 0].set_ylabel("Number of Students")

    sns.countplot(data=df, x="Age Group", hue="Age Group", legend=False, ax=axes[1, 1], palette=["#7ED321", "#BD10E0"])
    axes[1, 1].set_title("Age Group Distribution")
    axes[1, 1].set_ylabel("Number of Students")

    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {out.name}")

def plot_interest_distribution(df: pd.DataFrame, output_path: Optional[Path] = None):
    """Plot stacked bar chart of 3-class interest distributions across subjects."""
    out = output_path or (VIZ_DIR / "interest_distribution.png")
    counts = []
    for s in SUBJECTS:
        c = df[f"{s} - Interest_Target_3Class"].value_counts()
        counts.append({"High": c.get("High", 0), "Medium": c.get("Medium", 0), "Low": c.get("Low", 0)})
    tdf = pd.DataFrame(counts, index=SHORT_NAMES)
    
    tdf.plot(kind="bar", stacked=True, color=["#2ECC71", "#F1C40F", "#E74C3C"], figsize=(12, 6))
    plt.title("Subject-Wise Student Learning Interest Distribution (3-Class: Low, Medium, High)")
    plt.xlabel("Computer Science Subject")
    plt.ylabel("Number of Students (out of 1,000)")
    plt.xticks(rotation=0)
    plt.legend(title="Interest Level", loc="lower right")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {out.name}")

def plot_subject_comparison(df: pd.DataFrame, output_path: Optional[Path] = None):
    """Plot boxplot comparing 1-5 Likert score distributions across all 7 subjects."""
    out = output_path or (VIZ_DIR / "subject_comparison.png")
    score_cols = [f"{s} - Interest Level_Score" for s in SUBJECTS]
    melted = df.melt(value_vars=score_cols, var_name="Subject", value_name="Score")
    melted["Subject"] = melted["Subject"].str.replace(" - Interest Level_Score", "").map(dict(zip(SUBJECTS, SHORT_NAMES)))
    
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=melted, x="Subject", y="Score", hue="Subject", legend=False, palette="Set3", showmeans=True,
                meanprops={"marker": "D", "markerfacecolor": "red", "markeredgecolor": "black", "markersize": "7"})
    plt.title("Comparative Analysis of Student Interest Scores Across Subjects (Mean = Red Diamond)")
    plt.xlabel("Subject")
    plt.ylabel("Interest Score (1 to 5 Likert Scale)")
    plt.ylim(0.5, 5.5)
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {out.name}")

def plot_methodology_comparison(df: pd.DataFrame, output_path: Optional[Path] = None):
    """Plot top preferred study approaches per subject."""
    out = output_path or (VIZ_DIR / "methodology_comparison.png")
    study_ways = []
    for subj, sname in zip(SUBJECTS, SHORT_NAMES):
        col = f"{subj} - Preferred Study Way"
        top_modes = df[col].value_counts().head(3)
        for mode, cnt in top_modes.items():
            study_ways.append({"Subject": sname, "Study Mode": mode, "Students": cnt})

    sw_df = pd.DataFrame(study_ways)
    plt.figure(figsize=(14, 8))
    sns.barplot(data=sw_df, x="Students", y="Study Mode", hue="Subject", dodge=False)
    plt.title("Top Preferred Learning & Pedagogical Study Modes Reported by Students")
    plt.xlabel("Number of Student Preferences")
    plt.ylabel("Study Methodology / Learning Activity")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {out.name}")

def plot_correlation_matrix(df: pd.DataFrame, output_path: Optional[Path] = None):
    """Plot correlation matrix between student demographics and subject interest scores."""
    out = output_path or (VIZ_DIR / "correlation_matrix.png")
    corr_cols = [
        "Age_Group_Encoded", "Gender_Encoded", "Course_Type_Encoded", "Year_of_Study_Encoded"
    ] + [f"{s} - Interest Level_Score" for s in SUBJECTS]

    rename_corr = {f"{s} - Interest Level_Score": SHORT_NAMES[i] for i, s in enumerate(SUBJECTS)}
    rename_corr.update({
        "Age_Group_Encoded": "Age Group",
        "Gender_Encoded": "Gender",
        "Course_Type_Encoded": "Course",
        "Year_of_Study_Encoded": "Year"
    })

    corr_df = df[corr_cols].rename(columns=rename_corr).corr()
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5)
    plt.title("Correlation Matrix: Student Demographics & Subject Interest Scores")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {out.name}")

def run_all_eda():
    """Execute complete EDA pipeline and save all figures."""
    print("=" * 60)
    print(" Running Exploratory Data Analysis (EDA) Pipeline ")
    print("=" * 60)
    df = pd.read_csv(DATA_PATH)
    plot_demographics(df)
    plot_interest_distribution(df)
    plot_subject_comparison(df)
    plot_methodology_comparison(df)
    plot_correlation_matrix(df)
    print("=" * 60)

if __name__ == "__main__":
    run_all_eda()
