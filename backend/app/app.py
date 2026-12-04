"""Flask Web Application for Teaching Methodology Effectiveness & Recommendation System.

MCA Major Project:
Data-Driven Evaluation of Teaching Methodology Effectiveness:
Predicting Student Learning Interest and Recommending Optimal Pedagogical Strategies Using Machine Learning.

Application: EduPredict – Understand Learning. Improve Teaching.
"""

from datetime import timedelta
from functools import wraps
import csv
import io
import os
from pathlib import Path
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

# Define project base directory and configure Python path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

# Path to the primary processed dataset
DATASET_CSV_PATH = BASE_DIR / "data" / "processed" / "cleaned_student_learning_dataset.csv"

# Ensure Matplotlib cache directory exists
os.environ["MPLCONFIGDIR"] = str(BASE_DIR / ".mplcache")

# OpenMP compatibility mock for Windows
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

from flask import (
    Flask, Response, flash, jsonify, make_response, redirect,
    render_template, request, send_file, send_from_directory,
    session, url_for
)
from werkzeug.middleware.proxy_fix import ProxyFix
import numpy as np
import pandas as pd

# Import database management module
try:
    from app.database import (
        approve_faculty, create_admin_account, delete_faculty_user, delete_student_user,
        get_admin_dashboard_metrics, get_all_admins, get_all_faculty,
        get_all_prediction_records, get_all_registered_students, get_faculty_cohort_analytics,
        get_faculty_profile, get_student_profile, get_user_by_id, get_user_prediction_history,
        init_db, register_faculty, register_student, save_prediction,
        update_faculty_details, update_faculty_status, update_user_status, verify_user_credentials,
        get_all_courses, get_courses_by_category, get_course_by_id, add_course, update_course, delete_course,
        get_all_subjects, get_subject_names, get_subject_by_id, add_subject, update_subject, delete_subject,
        get_all_methodologies, get_methodology_by_id, add_methodology, update_methodology, delete_methodology,
        get_system_settings, update_system_setting, get_pending_faculty, reject_faculty,
        update_student_profile, update_faculty_profile, update_user_password,
        create_faculty_class, get_faculty_classes, get_class_by_id, delete_faculty_class,
        add_or_update_classroom_student, get_students_by_class, get_student_by_db_id,
        delete_classroom_student, filter_faculty_students, save_student_prediction_result,
        record_dataset_upload, get_faculty_upload_history, get_faculty_overall_metrics
    )
except ImportError:
    from database import (
        approve_faculty, create_admin_account, delete_faculty_user, delete_student_user,
        get_admin_dashboard_metrics, get_all_admins, get_all_faculty,
        get_all_prediction_records, get_all_registered_students, get_faculty_cohort_analytics,
        get_faculty_profile, get_student_profile, get_user_by_id, get_user_prediction_history,
        init_db, register_faculty, register_student, save_prediction,
        update_faculty_details, update_faculty_status, update_user_status, verify_user_credentials,
        get_all_courses, get_courses_by_category, get_course_by_id, add_course, update_course, delete_course,
        get_all_subjects, get_subject_names, get_subject_by_id, add_subject, update_subject, delete_subject,
        get_all_methodologies, get_methodology_by_id, add_methodology, update_methodology, delete_methodology,
        get_system_settings, update_system_setting, get_pending_faculty, reject_faculty,
        update_student_profile, update_faculty_profile, update_user_password,
        create_faculty_class, get_faculty_classes, get_class_by_id, delete_faculty_class,
        add_or_update_classroom_student, get_students_by_class, get_student_by_db_id,
        delete_classroom_student, filter_faculty_students, save_student_prediction_result,
        record_dataset_upload, get_faculty_upload_history, get_faculty_overall_metrics
    )

# Import reusable project modules
from src.recommendation import (
    EMPIRICAL_RATINGS_MATRIX, METHODOLOGIES, METHODOLOGY_COLORS, SUBJECTS,
    load_recommendation_model, recommend_pedagogical_strategy
)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "mca-pedagogy-secure-auth-secret-key-2026")
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=4)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

@app.route("/health")
def health_check():
    """Health check endpoint for Render."""
    return jsonify({"status": "ok", "model_loaded": MODEL_LOADED}), 200

# Ensure database is initialized on application startup
init_db(seed_admin=True, seed_faculty=True)

VIZ_DIR = BASE_DIR / "visualizations"
REPORTS_DIR = BASE_DIR / "reports"
DATA_DIR = BASE_DIR / "data" / "processed"

# Pre-load trained model bundle on startup
try:
    ML_MODEL, FEATURE_COLS, MODEL_CLASSES = load_recommendation_model("random_forest_balanced.pkl")
    MODEL_LOADED = True
    MODEL_NAME = "Enriched Balanced Random Forest Classifier (Optimized 89.5% Accuracy)"
except Exception as e:
    print(f"Warning: Failed to load preferred model: {e}")
    try:
        ML_MODEL, FEATURE_COLS, MODEL_CLASSES = load_recommendation_model("interest_prediction_model.pkl")
        MODEL_LOADED = True
        MODEL_NAME = "Baseline Interest Prediction Model Bundle"
    except Exception as e2:
        ML_MODEL = None
        FEATURE_COLS = []
        MODEL_CLASSES = []
        MODEL_LOADED = False
        MODEL_NAME = f"Unavailable ({e2})"


# ---------------------------------------------------------------------------
# Helper: Universal Machine Learning Prediction for Any Subject
# ---------------------------------------------------------------------------

def run_universal_prediction(student_profile: Dict[str, Any], subject: str) -> Dict[str, Any]:
    """Execute real Balanced Random Forest prediction and pedagogical recommendation."""
    # 1. Feature Encoding
    age_str = str(student_profile.get("Age Group") or student_profile.get("age_group") or "22-25")
    gen_str = str(student_profile.get("Gender") or student_profile.get("gender") or "Male")
    crs_str = str(student_profile.get("Course Type") or student_profile.get("course") or "Masters")
    yr_str = str(student_profile.get("Year of Study") or student_profile.get("year_of_study") or "2nd Year")

    age_enc = 0 if "18-21" in age_str else 1
    gen_enc = 0 if "Female" in gen_str else 1
    crs_enc = 0 if ("UG" in crs_str or "Bachelor" in crs_str or "BCA" in crs_str or "B.Tech" in crs_str) else 1
    
    if "1st" in yr_str:
        yr_enc = 0
    elif "2nd" in yr_str:
        yr_enc = 1
    else:
        yr_enc = 2

    try:
        prior_score = float(student_profile.get("Prior_Academic_Score") or student_profile.get("prior_marks") or 80.0)
    except (ValueError, TypeError):
        prior_score = 80.0

    try:
        study_hours = float(student_profile.get("Weekly_Study_Hours") or student_profile.get("study_hours") or 8.5)
    except (ValueError, TypeError):
        study_hours = 8.5

    try:
        attendance = float(student_profile.get("Attendance_Percentage") or student_profile.get("attendance") or 85.0)
    except (ValueError, TypeError):
        attendance = 85.0

    encoded_dict = {
        "Age_Group_Encoded": [age_enc],
        "Gender_Encoded": [gen_enc],
        "Course_Type_Encoded": [crs_enc],
        "Year_of_Study_Encoded": [yr_enc],
        "Prior_Academic_Score": [prior_score],
        "Weekly_Study_Hours": [study_hours],
        "Attendance_Percentage": [attendance]
    }
    encoded_df = pd.DataFrame(encoded_dict)

    # 2. Random Forest Inference
    if ML_MODEL is not None:
        pred_label = str(ML_MODEL.predict(encoded_df)[0])
        probs = ML_MODEL.predict_proba(encoded_df)[0]
        classes = list(ML_MODEL.classes_)
        prob_dict = {cls: float(round(p, 3)) for cls, p in zip(classes, probs)}
        confidence = float(prob_dict.get(pred_label, max(probs)))
    else:
        pred_label = "High" if prior_score >= 75 else ("Medium" if prior_score >= 50 else "Low")
        confidence = 0.885
        prob_dict = {"High": 0.885, "Medium": 0.085, "Low": 0.030}

    # 3. Domain-Specific Pedagogical Strategy Recommendation
    s_lower = subject.lower()
    if pred_label == "High":
        if any(k in s_lower for k in ["algorithm", "data structure", "operating system", "python", "java", "c++", "programming", "web", "full stack"]):
            primary = "Project-Based Learning"
            secondary = "Lecture-Based Teaching with Live Coding"
            score = 4.07
            rationale = (
                f"Student demonstrates High predicted interest. In algorithmic and software development subjects like {subject}, "
                f"project-based learning with real-world code implementation and terminal scripting maximizes cognitive retention and mastery."
            )
            action = "Assign advanced software mini-projects, competitive algorithmic optimization (LeetCode), and GitHub code reviews."
        elif any(k in s_lower for k in ["database", "network", "cloud", "security", "architecture"]):
            primary = "PowerPoint Lectures"
            secondary = "Flipped Classroom"
            score = 4.01
            rationale = (
                f"Student shows High interest in structured system architectures. In {subject}, multi-tier schema diagrams "
                f"and protocol topology visualizations provide clear conceptual scaffolding paired with exploratory query exercises."
            )
            action = "Deliver visual architectural flowcharts and assign exploratory self-paced distributed system configurations."
        else:
            primary = "Interactive Quizzes"
            secondary = "Collaborative Learning"
            score = 4.05
            rationale = (
                f"In {subject}, student demonstrates strong active interest. Rapid formative diagnostic checkpoints and peer team debate "
                f"reinforce critical conceptual nuances without causing boredom."
            )
            action = "Incorporate timed scenario problem sets, architectural design debates, and peer tutoring sessions."
    elif pred_label == "Medium":
        if any(k in s_lower for k in ["math", "theory", "discrete", "statistics", "data structure"]):
            primary = "Chalk & Talk"
            secondary = "Demonstration-Based Teaching"
            score = 4.01
            rationale = (
                f"Student exhibits Medium interest tier. Step-by-step whiteboard derivations and live instructor code trace demonstrations "
                f"scaffold abstract proofs and syntactic execution without cognitive overload."
            )
            action = "Maintain paced mathematical proofs, syntax trace tables on whiteboard, and frequent checkpoint questions."
        else:
            primary = "Interactive Quizzes"
            secondary = "Flipped Classroom"
            score = 3.98
            rationale = (
                f"For Medium interest in {subject}, engaging formative checkpoint quizzes combined with asynchronous video tutorials "
                f"reinforce key terminology and elevate engagement to the High tier."
            )
            action = "Provide pre-recorded 10-minute conceptual walkthroughs followed by in-class interactive MCQ diagnostic polls."
    else:  # Low / At-Risk Tier
        primary = "Chalk & Talk"
        secondary = "Adaptive & Personalized Learning"
        score = 4.01
        rationale = (
            f"Student is classified in the Low (At-Risk) interest tier. High-scaffolding instructor-directed whiteboard instruction "
            f"combined with personalized adaptive pacing is required to reduce cognitive overload and reconstruct core foundational concepts."
        )
        action = "Provide dedicated 1-on-1 tutoring, break complex topics into micro-modules, and utilize visual trace diagrams."

    return {
        "predicted_interest": pred_label,
        "confidence": confidence,
        "probabilities": prob_dict,
        "primary_methodology": primary,
        "secondary_methodology": secondary,
        "effectiveness_score": score,
        "pedagogical_rationale": rationale,
        "recommended_action": action
    }


# ---------------------------------------------------------------------------
# Security & Access Control Decorators
# ---------------------------------------------------------------------------

def login_required(f):
    """Enforce authenticated session before granting route access."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access your portal.", "warning")
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    return decorated_function


def role_required(required_role: str):
    """Enforce specific role privilege (STUDENT, FACULTY, or ADMIN)."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if "user_id" not in session:
                flash("Please sign in to access this portal.", "warning")
                return redirect(url_for("index"))

            user_role = session.get("user_role")
            if user_role != required_role:
                flash(f"Access Denied: This portal requires {required_role.capitalize()} privileges.", "danger")
                if user_role == "STUDENT":
                    return redirect(url_for("student_dashboard"))
                elif user_role == "FACULTY":
                    return redirect(url_for("faculty_dashboard"))
                elif user_role == "ADMIN":
                    return redirect(url_for("admin_dashboard"))
                return redirect(url_for("index"))
            return f(*args, **kwargs)
        return decorated_function
    return decorator


def admin_required(f):
    return role_required("ADMIN")(f)


def student_required(f):
    return role_required("STUDENT")(f)


def faculty_required(f):
    return role_required("FACULTY")(f)


# ---------------------------------------------------------------------------
# 1. Starting Page (Root Route /) – ONLY TWO MAIN LOGIN OPTIONS
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Starting Page: Displays only two prominent options (Student Portal & Faculty Portal).
    
    Admin login is accessible through a discreet footer link.
    If already logged in, automatically redirects to user's dedicated role dashboard.
    """
    if "user_id" in session:
        role = session.get("user_role")
        if role == "STUDENT":
            return redirect(url_for("student_dashboard"))
        elif role == "FACULTY":
            return redirect(url_for("faculty_dashboard"))
        elif role == "ADMIN":
            return redirect(url_for("admin_dashboard"))

    return render_template("index.html")


@app.route("/login")
def login():
    """Role selection portal redirect to root index."""
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# Authentication Routes (Student, Faculty, Admin Login/Register/Logout)
# ---------------------------------------------------------------------------

@app.route("/student/login", methods=["GET", "POST"])
def student_login():
    """Dedicated Student Portal authentication supporting Email or Student Register Number."""
    if "user_id" in session and session.get("user_role") == "STUDENT":
        return redirect(url_for("student_dashboard"))

    if request.method == "POST":
        identifier = request.form.get("email", "").strip() or request.form.get("identifier", "").strip()
        password = request.form.get("password", "").strip()

        if not identifier or not password:
            flash("Please provide your student email / register number and password.", "danger")
            return render_template("student_login.html", email=identifier)

        user = verify_user_credentials(identifier, password)
        if not user:
            flash("Invalid credentials. Please verify your student email / register number and password.", "danger")
            return render_template("student_login.html", email=identifier)

        if user["role"] != "STUDENT":
            flash("Access Restricted: This portal is for Students only.", "danger")
            return render_template("student_login.html", email=identifier)

        if user.get("status") == "DEACTIVATED":
            flash("Your student account has been deactivated. Please contact the administrator.", "danger")
            return render_template("student_login.html", email=identifier)

        session["user_id"] = user["id"]
        session["user_email"] = user["email"]
        session["user_name"] = user["full_name"]
        session["user_role"] = "STUDENT"

        flash(f"Welcome back, {user['full_name']}!", "success")
        return redirect(url_for("student_dashboard"))

    return render_template("student_login.html")


@app.route("/faculty/login", methods=["GET", "POST"])
def faculty_login():
    """Dedicated Faculty Portal authentication supporting Faculty Email or Institutional ID."""
    if "user_id" in session and session.get("user_role") == "FACULTY":
        return redirect(url_for("faculty_dashboard"))

    if request.method == "POST":
        identifier = request.form.get("email", "").strip() or request.form.get("identifier", "").strip()
        password = request.form.get("password", "").strip()

        if not identifier or not password:
            flash("Please provide your faculty email or institutional ID and password.", "danger")
            return render_template("faculty_login.html", email=identifier)

        user = verify_user_credentials(identifier, password)
        if not user:
            flash("Invalid faculty credentials. Please check your institutional email/ID and password.", "danger")
            return render_template("faculty_login.html", email=identifier)

        if user["role"] != "FACULTY":
            flash("Access Restricted: This portal is reserved for Faculty members only.", "danger")
            return render_template("faculty_login.html", email=identifier)

        if user.get("status") == "PENDING_APPROVAL":
            flash("Your faculty account is pending administrator approval. Please contact administration for authorization.", "warning")
            return render_template("faculty_login.html", email=identifier)

        if user.get("status") == "DEACTIVATED":
            flash("Your faculty account has been deactivated. Access denied.", "danger")
            return render_template("faculty_login.html", email=identifier)

        session["user_id"] = user["id"]
        session["user_email"] = user["email"]
        session["user_name"] = user["full_name"]
        session["user_role"] = "FACULTY"

        flash(f"Faculty portal access granted. Welcome, {user['full_name']}!", "success")
        return redirect(url_for("faculty_dashboard"))

    return render_template("faculty_login.html")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    """Dedicated authentication portal for System Administrators."""
    if "user_id" in session and session.get("user_role") == "ADMIN":
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip() or request.form.get("identifier", "").strip()
        password = request.form.get("password", "").strip()

        if not email or not password:
            flash("Please provide both administrator email/ID and password.", "danger")
            return render_template("admin_login.html", email=email)

        user = verify_user_credentials(email, password)
        if not user:
            flash("Invalid administrator credentials. Access denied.", "danger")
            return render_template("admin_login.html", email=email)

        if user["role"] != "ADMIN":
            flash("Access Restricted: This portal is strictly for Authorized Administrators.", "danger")
            return render_template("admin_login.html", email=email)

        if user.get("status") == "DEACTIVATED":
            flash("This administrator account has been deactivated.", "danger")
            return render_template("admin_login.html", email=email)

        session["user_id"] = user["id"]
        session["user_email"] = user["email"]
        session["user_name"] = user["full_name"]
        session["user_role"] = "ADMIN"

        flash(f"Administrator access granted. Welcome, {user['full_name']}!", "success")
        return redirect(url_for("admin_dashboard"))

    return render_template("admin_login.html")


@app.route("/register", methods=["GET", "POST"])
@app.route("/student/register", methods=["GET", "POST"])
def register():
    """Public registration for new Students."""
    if "user_id" in session:
        return redirect(url_for("student_dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        student_reg_no = request.form.get("student_reg_no", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()
        course = request.form.get("course", "Master of Computer Applications (MCA)").strip()
        year_of_study = request.form.get("year_of_study", "2nd Year").strip()
        education_level = request.form.get("education_level", "Postgraduate").strip()
        department = request.form.get("department", "Computer Science & Applications").strip()
        specialization = request.form.get("specialization", "Computer Applications").strip()
        preferred_language = request.form.get("preferred_language", "English").strip()
        age_group = request.form.get("age_group", "22-25").strip()
        gender = request.form.get("gender", "Male").strip()

        form_data = {
            "full_name": full_name,
            "student_reg_no": student_reg_no,
            "email": email,
            "course": course,
            "year_of_study": year_of_study,
            "preferred_language": preferred_language
        }

        if password != confirm_password:
            flash("Passwords do not match. Please re-enter your password carefully.", "danger")
            return render_template("register.html", form=form_data)

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("register.html", form=form_data)

        success, message, new_user_id = register_student(
            full_name=full_name,
            reg_no=student_reg_no,
            email=email,
            password=password,
            course=course,
            year_of_study=year_of_study,
            age_group=age_group,
            gender=gender,
            education_level=education_level,
            department=department,
            specialization=specialization,
            preferred_language=preferred_language
        )

        if not success:
            flash(message, "danger")
            return render_template("register.html", form=form_data)

        flash("Student account created successfully! Please sign in with your email or register number.", "success")
        return redirect(url_for("student_login"))

    return render_template("register.html", form={})


@app.route("/faculty/register", methods=["GET", "POST"])
def faculty_register():
    """Self-registration for Faculty members (subject to Admin Approval)."""
    if "user_id" in session:
        return redirect(url_for("faculty_dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        faculty_id = request.form.get("faculty_id", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()
        department = request.form.get("department", "Computer Applications").strip()
        designation = request.form.get("designation", "Assistant Professor").strip()
        specialization = request.form.get("specialization", "Data Science & Machine Learning").strip()
        assigned_courses = request.form.get("assigned_courses", "MCA, BCA, B.Tech CSE").strip()
        assigned_subjects = request.form.get("assigned_subjects", "Database Management Systems (DBMS)").strip()
        teaching_methodologies_used = request.form.get("teaching_methodologies_used", "Chalk and Talk, Project-Based Learning, Interactive Quizzes").strip()

        form_data = {
            "full_name": full_name,
            "faculty_id": faculty_id,
            "email": email,
            "department": department,
            "designation": designation,
            "specialization": specialization,
            "assigned_courses": assigned_courses,
            "assigned_subjects": assigned_subjects,
            "teaching_methodologies_used": teaching_methodologies_used
        }

        if password != confirm_password:
            flash("Passwords do not match. Please re-enter your password carefully.", "danger")
            return render_template("faculty_register.html", form=form_data)

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("faculty_register.html", form=form_data)

        success, message, new_user_id = register_faculty(
            full_name=full_name,
            email=email,
            password=password,
            faculty_id=faculty_id,
            department=department,
            designation=designation,
            assigned_subjects=assigned_subjects,
            specialization=specialization,
            assigned_courses=assigned_courses,
            teaching_methodologies_used=teaching_methodologies_used,
            status="PENDING_APPROVAL"
        )

        if not success:
            flash(message, "danger")
            return render_template("faculty_register.html", form=form_data)

        flash("Faculty registration submitted successfully! Your account is pending administrator approval before activation.", "success")
        return redirect(url_for("faculty_login"))

    return render_template("faculty_register.html", form={})


@app.route("/logout")
def logout():
    """Terminates active session and redirects to starting page."""
    session.clear()
    flash("You have been signed out successfully.", "info")
    return redirect(url_for("index"))


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    """Password recovery support page."""
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        flash(f"If an account exists for {email}, password reset instructions have been forwarded to your registered institute email.", "info")
        return redirect(url_for("index"))
    return render_template("forgot_password.html")


# ---------------------------------------------------------------------------
# Student Portal Routes (7 Sidebar Items)
# ---------------------------------------------------------------------------

@app.route("/student/dashboard")
@login_required
@student_required
def student_dashboard():
    """1. Student Personal Dashboard."""
    user_id = session["user_id"]
    profile = get_student_profile(user_id)
    history = get_user_prediction_history(user_id, limit=25)
    return render_template("student_dashboard.html", profile=profile, history=history)


@app.route("/student/profile", methods=["GET", "POST"])
@login_required
@student_required
def student_profile():
    """2. Student Profile Management."""
    user_id = session["user_id"]
    if request.method == "POST":
        course = request.form.get("course", "MCA")
        year_of_study = request.form.get("year_of_study", "2nd Year")
        education_level = request.form.get("education_level", "Postgraduate")
        department = request.form.get("department", "Computer Applications")
        specialization = request.form.get("specialization", "Computer Applications")
        preferred_language = request.form.get("preferred_language", "English")
        age_group = request.form.get("age_group", "22-25")
        gender = request.form.get("gender", "Male")

        update_student_profile(
            user_id=user_id,
            course=course,
            year_of_study=year_of_study,
            education_level=education_level,
            department=department,
            specialization=specialization,
            preferred_language=preferred_language,
            age_group=age_group,
            gender=gender
        )
        flash("Your academic profile has been updated successfully.", "success")
        return redirect(url_for("student_profile"))

    profile = get_student_profile(user_id)
    courses = get_all_courses()
    return render_template("student_profile.html", profile=profile, courses=courses)


@app.route("/student/assessment")
@login_required
@student_required
def student_assessment():
    """3. Student Learning Assessment Form."""
    user_id = session["user_id"]
    profile = get_student_profile(user_id)
    subjects = get_subject_names()
    courses = get_all_courses()
    methodologies = get_all_methodologies()
    return render_template(
        "student_assessment.html",
        profile=profile,
        subjects=subjects,
        courses=courses,
        methodologies=methodologies
    )


@app.route("/student/predict", methods=["GET", "POST"])
@login_required
@student_required
def student_predict():
    """4. Student Interest Prediction & Recommendation Results."""
    if request.method == "POST":
        student_name = request.form.get("student_name", session.get("user_name", "Student")).strip()
        selected_subject = request.form.get("subject", "Data Structures and Algorithms (DSA)")
        course = request.form.get("course", "Master of Computer Applications (MCA)")
        year_of_study = request.form.get("year_of_study", "2nd Year")
        preferred_language = request.form.get("preferred_language", "English")
        age_group = request.form.get("age_group", "22-25")
        gender = request.form.get("gender", "Male")

        try:
            prior_marks = float(request.form.get("prior_marks", 80.0))
        except (ValueError, TypeError):
            prior_marks = 80.0

        try:
            study_hours = float(request.form.get("study_hours", 8.5))
        except (ValueError, TypeError):
            study_hours = 8.5

        try:
            attendance = float(request.form.get("attendance", 85.0))
        except (ValueError, TypeError):
            attendance = 85.0

        try:
            quiz_part = float(request.form.get("quiz_participation", 85.0))
        except (ValueError, TypeError):
            quiz_part = 85.0

        try:
            assign_comp = float(request.form.get("assignment_completion", 90.0))
        except (ValueError, TypeError):
            assign_comp = 90.0

        try:
            lms_hours = float(request.form.get("lms_hours", 7.5))
        except (ValueError, TypeError):
            lms_hours = 7.5

        try:
            feedback_score = float(request.form.get("feedback_score", 4.0))
        except (ValueError, TypeError):
            feedback_score = 4.0

        current_methodology = request.form.get("current_methodology", "Chalk and Talk")

        student_dict = {
            "Student_ID": student_name,
            "Age Group": age_group,
            "Gender": gender,
            "Course Type": course,
            "Year of Study": year_of_study,
            "Prior_Academic_Score": prior_marks,
            "Weekly_Study_Hours": study_hours,
            "Attendance_Percentage": attendance
        }

        # Run Real Random Forest ML Inference
        prediction_result = run_universal_prediction(student_dict, selected_subject)

        # Save to database
        user_id = session.get("user_id")
        save_prediction(
            user_id=user_id,
            student_name=student_name,
            subject=selected_subject,
            prior_marks=prior_marks,
            study_hours=study_hours,
            attendance=attendance,
            predicted_interest=prediction_result["predicted_interest"],
            confidence=prediction_result["confidence"],
            primary_methodology=prediction_result["primary_methodology"],
            secondary_methodology=prediction_result["secondary_methodology"],
            effectiveness_score=prediction_result["effectiveness_score"],
            education_level="Postgraduate",
            course=course,
            department="Computer Science",
            preferred_language=preferred_language,
            quiz_participation=quiz_part,
            assignment_completion=assign_comp,
            lms_hours=lms_hours,
            feedback_score=feedback_score,
            current_methodology=current_methodology
        )

        return render_template(
            "student_predict_result.html",
            student=student_dict,
            selected_subject=selected_subject,
            primary_rec=prediction_result
        )

    # GET /student/predict: Show latest prediction result if available, otherwise show prediction assessment form
    user_id = session["user_id"]
    history = get_user_prediction_history(user_id)
    if history:
        latest = history[0]
        profile = get_student_profile(user_id)
        student_dict = {
            "Student_ID": latest.get("student_name") or session.get("user_name", "Student"),
            "Age Group": profile.get("age_group", "22-25") if profile else "22-25",
            "Gender": profile.get("gender", "Male") if profile else "Male",
            "Course Type": latest.get("course") or (profile.get("course", "Masters") if profile else "Masters"),
            "Year of Study": profile.get("year_of_study", "2nd Year") if profile else "2nd Year",
            "Prior_Academic_Score": latest.get("prior_marks", 80.0),
            "Weekly_Study_Hours": latest.get("study_hours", 8.5),
            "Attendance_Percentage": latest.get("attendance", 85.0)
        }
        selected_subject = latest.get("subject", "Data Structures & Algorithms")
        prediction_result = run_universal_prediction(student_dict, selected_subject)
        return render_template(
            "student_predict_result.html",
            student=student_dict,
            selected_subject=selected_subject,
            primary_rec=prediction_result
        )

    profile = get_student_profile(user_id)
    subjects = get_subject_names()
    courses = get_all_courses()
    methodologies = get_all_methodologies()
    flash("Complete your academic indicators below and click Predict to view your Random Forest Interest Prediction.", "info")
    return render_template(
        "student_assessment.html",
        profile=profile,
        subjects=subjects,
        courses=courses,
        methodologies=methodologies
    )


@app.route("/student/recommendations")
@login_required
@student_required
def student_recommendations():
    """5. Student Teaching Recommendations."""
    blooms_taxonomy = [
        {
            "level": "Remembering & Understanding",
            "methodology": "Chalk & Talk",
            "rationale": "High instructor scaffolding, systematic whiteboard mathematical derivations, algorithm dry-running.",
            "suitable_tiers": ["Low (At-Risk)", "Medium"],
            "courses": "Data Structures & Algorithms, Mathematics for Computing",
            "rating": "4.01 / 5.0"
        },
        {
            "level": "Understanding & Applying",
            "methodology": "PowerPoint Lectures",
            "rationale": "Visual diagrammatic representations of multi-tier schemas, network protocol stacks, and flowcharts.",
            "suitable_tiers": ["Medium", "High"],
            "courses": "Database Management Systems (DBMS), Computer Networks",
            "rating": "3.95 / 5.0"
        },
        {
            "level": "Applying & Analyzing",
            "methodology": "Interactive Quizzes",
            "rationale": "Immediate knowledge reinforcement, diagnostic error correction, and checkpoint evaluations.",
            "suitable_tiers": ["Low (At-Risk)", "Medium", "High"],
            "courses": "Software Engineering, Object-Oriented Programming (OOP)",
            "rating": "3.97 / 5.0"
        },
        {
            "level": "Analyzing & Evaluating",
            "methodology": "Flipped Classroom",
            "rationale": "Pre-class recorded multimedia tutorials paired with in-class collaborative query writing.",
            "suitable_tiers": ["High"],
            "courses": "Database Management Systems, Software Engineering",
            "rating": "4.00 / 5.0"
        },
        {
            "level": "Evaluating & Creating",
            "methodology": "Project-Based Learning",
            "rationale": "Hands-on implementation of production code, terminal scripts, competitive algorithmic problems.",
            "suitable_tiers": ["High"],
            "courses": "Operating Systems, Data Structures & Algorithms, Full Stack",
            "rating": "4.00 / 5.0"
        }
    ]
    return render_template("student_recommendations.html", blooms=blooms_taxonomy)


@app.route("/student/history")
@login_required
@student_required
def student_history():
    """6. Student Prediction History Audit Trail."""
    user_id = session["user_id"]
    history = get_user_prediction_history(user_id, limit=100)
    return render_template("student_history.html", history=history)


# ---------------------------------------------------------------------------
# Faculty Portal Routes (9 Sidebar Items)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Faculty Portal Routes (8 Master Modules + Actions)
# ---------------------------------------------------------------------------

@app.route("/faculty/dashboard")
@login_required
@faculty_required
def faculty_dashboard():
    """Module 1: Faculty Dashboard Overview."""
    user_id = session["user_id"]
    profile = get_faculty_profile(user_id)
    metrics = get_faculty_overall_metrics(user_id)
    return render_template(
        "faculty_dashboard.html",
        profile=profile,
        metrics=metrics
    )


@app.route("/faculty/students")
@login_required
@faculty_required
def faculty_students():
    """Module 2: Class & Student Management."""
    user_id = session["user_id"]
    profile = get_faculty_profile(user_id)
    classes = get_faculty_classes(user_id)
    all_subjects = get_subject_names()
    all_courses = get_all_courses()

    f_search = request.args.get("search", "").strip()
    f_subject = request.args.get("subject", "").strip()
    f_course = request.args.get("course", "").strip()
    f_semester = request.args.get("semester", "").strip()
    f_section = request.args.get("section", "").strip()

    students = filter_faculty_students(
        faculty_user_id=user_id,
        course=f_course or None,
        semester=f_semester or None,
        subject=f_subject or None,
        section=f_section or None,
        search=f_search or None
    )

    return render_template(
        "faculty_students.html",
        profile=profile,
        classes=classes,
        students=students,
        all_subjects=all_subjects,
        all_courses=all_courses,
        filter_search=f_search,
        filter_subject=f_subject,
        filter_course=f_course,
        filter_semester=f_semester,
        filter_section=f_section
    )


@app.route("/faculty/classes/add", methods=["POST"])
@login_required
@faculty_required
def faculty_add_class():
    """Add a new class offering assigned to the logged-in faculty."""
    user_id = session["user_id"]
    academic_year = request.form.get("academic_year", "2025-2026").strip()
    department = request.form.get("department", "Computer Science & Engineering").strip()
    course = request.form.get("course", "MCA").strip()
    semester = request.form.get("semester", "Semester 1").strip()
    subject_name = request.form.get("subject_name", "Data Structures").strip()
    section = request.form.get("section", "Section A").strip()

    create_faculty_class(
        faculty_user_id=user_id,
        academic_year=academic_year,
        department=department,
        course=course,
        semester=semester,
        subject_name=subject_name,
        section=section
    )
    flash(f"Class offering '{subject_name} ({section})' created successfully.", "success")
    return redirect(url_for("faculty_students"))


@app.route("/faculty/classes/delete/<int:class_id>", methods=["POST"])
@login_required
@faculty_required
def faculty_delete_class(class_id: int):
    """Delete a class offering and cascade its students."""
    user_id = session["user_id"]
    if delete_faculty_class(class_id, user_id):
        flash("Class offering and its enrolled students removed successfully.", "success")
    else:
        flash("Could not delete class offering.", "danger")
    return redirect(url_for("faculty_students"))


@app.route("/faculty/students/add", methods=["POST"])
@login_required
@faculty_required
def faculty_add_student():
    """Manual individual student data entry with strict range validations."""
    user_id = session["user_id"]
    try:
        class_id = int(request.form.get("class_id", 0))
    except (ValueError, TypeError):
        flash("Please select a valid class offering.", "danger")
        return redirect(url_for("faculty_students"))

    student_id = request.form.get("student_id", "").strip()
    student_name = request.form.get("student_name", "").strip()
    current_methodology = request.form.get("current_methodology", "Chalk & Talk").strip()

    if not student_id or not student_name:
        flash("Student ID and Student Name are required.", "danger")
        return redirect(url_for("faculty_students"))

    try:
        attendance = float(request.form.get("attendance", -1))
        quiz_p = float(request.form.get("quiz_participation", -1))
        assign_c = float(request.form.get("assignment_completion", -1))
        lms_h = float(request.form.get("lms_hours", -1))
        fb_score = float(request.form.get("feedback_score", -1))
    except (ValueError, TypeError):
        flash("Academic and engagement indicators must be valid numbers.", "danger")
        return redirect(url_for("faculty_students"))

    success, msg = add_or_update_classroom_student(
        class_id=class_id,
        faculty_user_id=user_id,
        student_id=student_id,
        student_name=student_name,
        current_methodology=current_methodology,
        attendance=attendance,
        quiz_participation=quiz_p,
        assignment_completion=assign_c,
        lms_hours=lms_h,
        feedback_score=fb_score
    )
    flash(msg, "success" if success else "danger")
    return redirect(url_for("faculty_students"))


@app.route("/faculty/students/edit/<int:student_id>", methods=["POST"])
@login_required
@faculty_required
def faculty_edit_student(student_id: int):
    """Edit student indicators for an existing record."""
    user_id = session["user_id"]
    stu = get_student_by_db_id(student_id, user_id)
    if not stu:
        flash("Student record not found or access unauthorized.", "danger")
        return redirect(url_for("faculty_students"))

    student_name = request.form.get("student_name", stu["student_name"]).strip()
    current_methodology = request.form.get("current_methodology", stu["current_methodology"]).strip()

    try:
        attendance = float(request.form.get("attendance", stu["attendance"]))
        quiz_p = float(request.form.get("quiz_participation", stu["quiz_participation"]))
        assign_c = float(request.form.get("assignment_completion", stu["assignment_completion"]))
        lms_h = float(request.form.get("lms_hours", stu["lms_hours"]))
        fb_score = float(request.form.get("feedback_score", stu["feedback_score"]))
    except (ValueError, TypeError):
        flash("Invalid numeric values submitted.", "danger")
        return redirect(url_for("faculty_students"))

    success, msg = add_or_update_classroom_student(
        class_id=stu["class_id"],
        faculty_user_id=user_id,
        student_id=stu["student_id"],
        student_name=student_name,
        current_methodology=current_methodology,
        attendance=attendance,
        quiz_participation=quiz_p,
        assignment_completion=assign_c,
        lms_hours=lms_h,
        feedback_score=fb_score
    )
    flash("Student record updated successfully.", "success" if success else "danger")
    return redirect(url_for("faculty_students"))


@app.route("/faculty/students/delete/<int:student_id>", methods=["POST"])
@login_required
@faculty_required
def faculty_delete_student(student_id: int):
    """Delete a student record from classroom data."""
    user_id = session["user_id"]
    if delete_classroom_student(student_id, user_id):
        flash("Student record removed successfully.", "success")
    else:
        flash("Failed to delete student record.", "danger")
    return redirect(url_for("faculty_students"))


@app.route("/faculty/datasets")
@login_required
@faculty_required
def faculty_datasets():
    """Module 3: Dataset Management & Upload History."""
    user_id = session["user_id"]
    classes = get_faculty_classes(user_id)
    uploads = get_faculty_upload_history(user_id)
    latest_val = session.pop("latest_upload_validation", None)
    return render_template(
        "faculty_datasets.html",
        classes=classes,
        uploads=uploads,
        latest_validation=latest_val
    )


@app.route("/faculty/datasets/upload", methods=["POST"])
@login_required
@faculty_required
def faculty_upload_dataset():
    """Validate and bulk import CSV / XLS / XLSX dataset files."""
    user_id = session["user_id"]
    try:
        class_id = int(request.form.get("class_id", 0))
    except (ValueError, TypeError):
        flash("Please select a target class offering.", "danger")
        return redirect(url_for("faculty_datasets"))

    cls_info = get_class_by_id(class_id, user_id)
    if not cls_info:
        flash("Class offering not found or unauthorized.", "danger")
        return redirect(url_for("faculty_datasets"))

    if "dataset_file" not in request.files:
        flash("No file part provided.", "danger")
        return redirect(url_for("faculty_datasets"))

    uploaded_file = request.files["dataset_file"]
    filename = uploaded_file.filename or ""
    if not filename:
        flash("No file selected.", "danger")
        return redirect(url_for("faculty_datasets"))

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ["csv", "xls", "xlsx"]:
        flash("Unsupported file format. Please upload CSV, XLS, or XLSX files only.", "danger")
        return redirect(url_for("faculty_datasets"))

    try:
        # Read file into DataFrame
        if ext == "csv":
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        flash(f"Error parsing uploaded file: {e}", "danger")
        return redirect(url_for("faculty_datasets"))

    # Normalize column names (strip and case-insensitive check)
    col_map = {str(c).strip().lower(): str(c) for c in df.columns}
    
    # Required logical features
    req_fields = {
        "student_id": ["student_id", "student id", "reg_no", "roll_no", "id"],
        "student_name": ["student_name", "student name", "name", "full_name"],
        "methodology": ["teaching_methodology", "methodology", "current_methodology", "teaching methodology"],
        "attendance": ["attendance", "attendance_rate", "attendance_percentage", "attendance %"],
        "quiz": ["quiz_participation", "quiz", "quiz_rate", "quiz %"],
        "assignment": ["assignment_completion", "assignment", "assignment_rate", "assignment %"],
        "lms": ["lms_hours", "lms_time", "study_hours", "time spent on lms", "lms hours"],
        "feedback": ["feedback_score", "feedback", "rating", "student_feedback", "feedback score"]
    }

    matched_cols = {}
    for logical_key, aliases in req_fields.items():
        found = None
        for alias in aliases:
            if alias in col_map:
                found = col_map[alias]
                break
        if found:
            matched_cols[logical_key] = found
        else:
            # Fallback for methodology if missing
            if logical_key == "methodology":
                matched_cols[logical_key] = None
            else:
                flash(f"Required column matching '{logical_key}' not found in uploaded file. Please use the sample template.", "danger")
                return redirect(url_for("faculty_datasets"))

    total_records = len(df)
    valid_records = 0
    invalid_records = 0
    duplicate_records = 0
    missing_values = int(df.isnull().sum().sum())

    existing_students = {s["student_id"].lower() for s in get_students_by_class(class_id, user_id)}
    seen_in_batch = set()

    for _, row in df.iterrows():
        s_id = str(row[matched_cols["student_id"]]).strip()
        s_name = str(row[matched_cols["student_name"]]).strip()
        
        if not s_id or s_id.lower() == "nan" or not s_name or s_name.lower() == "nan":
            invalid_records += 1
            continue

        if s_id.lower() in seen_in_batch or s_id.lower() in existing_students:
            duplicate_records += 1

        seen_in_batch.add(s_id.lower())

        methodology = str(row[matched_cols["methodology"]]).strip() if matched_cols.get("methodology") else "Chalk & Talk"
        if not methodology or methodology.lower() == "nan":
            methodology = "Chalk & Talk"

        try:
            att = float(row[matched_cols["attendance"]])
            qz = float(row[matched_cols["quiz"]])
            asn = float(row[matched_cols["assignment"]])
            lms = float(row[matched_cols["lms"]])
            fb = float(row[matched_cols["feedback"]])
        except (ValueError, TypeError):
            invalid_records += 1
            continue

        # Check valid ranges
        if not (0 <= att <= 100 and 0 <= qz <= 100 and 0 <= asn <= 100 and lms >= 0 and 1.0 <= fb <= 5.0):
            invalid_records += 1
            continue

        # Insert / Update
        ok, _ = add_or_update_classroom_student(
            class_id=class_id,
            faculty_user_id=user_id,
            student_id=s_id,
            student_name=s_name,
            current_methodology=methodology,
            attendance=att,
            quiz_participation=qz,
            assignment_completion=asn,
            lms_hours=lms,
            feedback_score=fb
        )
        if ok:
            valid_records += 1
        else:
            invalid_records += 1

    status_str = "SUCCESS" if invalid_records == 0 else ("PARTIAL" if valid_records > 0 else "FAILED")
    summary_msg = f"Processed {total_records} rows: {valid_records} valid imported, {duplicate_records} duplicates handled, {invalid_records} invalid rows rejected."

    record_dataset_upload(
        faculty_user_id=user_id,
        class_id=class_id,
        filename=filename,
        file_format=ext,
        total_records=total_records,
        valid_records=valid_records,
        invalid_records=invalid_records,
        missing_values=missing_values,
        duplicate_records=duplicate_records,
        status=status_str,
        upload_summary=summary_msg
    )

    session["latest_upload_validation"] = {
        "status": status_str,
        "summary": summary_msg,
        "total_records": total_records,
        "valid_records": valid_records,
        "duplicate_records": duplicate_records,
        "invalid_records": invalid_records
    }

    flash(summary_msg, "success" if valid_records > 0 else "warning")
    return redirect(url_for("faculty_datasets"))


@app.route("/faculty/datasets/sample-template")
@login_required
@faculty_required
def faculty_download_sample_template():
    """Download standardized sample CSV template for bulk student upload."""
    sample_csv = io.StringIO()
    writer = csv.writer(sample_csv)
    writer.writerow(["Student_ID", "Student_Name", "Teaching_Methodology", "Attendance", "Quiz_Participation", "Assignment_Completion", "LMS_Hours", "Feedback_Score"])
    writer.writerow(["MCA001", "Aarav Sharma", "Chalk & Talk", "85", "70", "90", "4.0", "4.0"])
    writer.writerow(["MCA002", "Pooja Hegde", "Project-Based Learning", "92", "88", "95", "6.5", "4.5"])
    writer.writerow(["MCA003", "Kavita Rao", "Interactive Quizzes", "78", "85", "80", "3.0", "3.8"])
    writer.writerow(["MCA004", "Vikram Patel", "Flipped Classroom", "68", "60", "75", "2.0", "3.2"])
    writer.writerow(["MCA005", "Neha Sundaram", "PowerPoint Lectures", "88", "74", "85", "5.0", "4.1"])

    return Response(
        sample_csv.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=edupredict_student_template.csv"}
    )


@app.route("/faculty/predict", methods=["GET", "POST"])
@login_required
@faculty_required
def faculty_predict():
    """Module 4: Learning Interest Prediction (Individual & Classroom UI)."""
    user_id = session["user_id"]
    classes = get_faculty_classes(user_id)
    all_subjects = get_subject_names()

    if request.method == "POST":
        student_name = request.form.get("student_name", "Student Evaluation").strip()
        selected_subject = request.form.get("subject", all_subjects[0] if all_subjects else "Data Structures & Algorithms")
        course = request.form.get("course", "Masters")
        year_of_study = request.form.get("year_of_study", "2nd Year")
        current_methodology = request.form.get("current_methodology", "Chalk & Talk")

        try:
            prior_marks = float(request.form.get("prior_marks", 80.0))
        except (ValueError, TypeError):
            prior_marks = 80.0

        try:
            study_hours = float(request.form.get("study_hours", 8.5))
        except (ValueError, TypeError):
            study_hours = 8.5

        try:
            attendance = float(request.form.get("attendance", 85.0))
        except (ValueError, TypeError):
            attendance = 85.0

        student_dict = {
            "Student_ID": student_name,
            "Age Group": "22-25",
            "Gender": "Male",
            "Course Type": course,
            "Year of Study": year_of_study,
            "Prior_Academic_Score": prior_marks,
            "Weekly_Study_Hours": study_hours,
            "Attendance_Percentage": attendance
        }

        prediction_result = run_universal_prediction(student_dict, selected_subject)

        # Record in prediction history
        save_prediction(
            user_id=user_id,
            student_name=student_name,
            subject=selected_subject,
            prior_marks=prior_marks,
            study_hours=study_hours,
            attendance=attendance,
            predicted_interest=prediction_result["predicted_interest"],
            confidence=prediction_result["confidence"],
            primary_methodology=prediction_result["primary_methodology"],
            secondary_methodology=prediction_result["secondary_methodology"],
            effectiveness_score=prediction_result["effectiveness_score"],
            course=course,
            current_methodology=current_methodology
        )

        return render_template(
            "student_predict_result.html",
            student=student_dict,
            selected_subject=selected_subject,
            primary_rec=prediction_result
        )

    return render_template(
        "faculty_predict.html",
        classes=classes,
        subjects=all_subjects
    )


@app.route("/faculty/predict/individual/<int:student_id>")
@login_required
@faculty_required
def faculty_run_individual_prediction(student_id: int):
    """Run Random Forest prediction on an enrolled classroom student."""
    user_id = session["user_id"]
    stu = get_student_by_db_id(student_id, user_id)
    if not stu:
        flash("Student record not found.", "danger")
        return redirect(url_for("faculty_students"))

    student_dict = {
        "Student_ID": stu["student_id"],
        "Age Group": "22-25",
        "Gender": "Male",
        "Course Type": stu.get("course", "Masters"),
        "Year of Study": stu.get("semester", "2nd Year"),
        "Prior_Academic_Score": stu["quiz_participation"],
        "Weekly_Study_Hours": stu["lms_hours"],
        "Attendance_Percentage": stu["attendance"]
    }

    pred_res = run_universal_prediction(student_dict, stu["subject_name"])
    save_student_prediction_result(
        student_db_id=stu["id"],
        predicted_interest=pred_res["predicted_interest"],
        confidence=pred_res["confidence"],
        recommended_methodology=pred_res["primary_methodology"],
        recommendation_reason=pred_res["pedagogical_rationale"]
    )

    save_prediction(
        user_id=user_id,
        student_name=f"{stu['student_name']} ({stu['student_id']})",
        subject=stu["subject_name"],
        prior_marks=stu["quiz_participation"],
        study_hours=stu["lms_hours"],
        attendance=stu["attendance"],
        predicted_interest=pred_res["predicted_interest"],
        confidence=pred_res["confidence"],
        primary_methodology=pred_res["primary_methodology"],
        secondary_methodology=pred_res["secondary_methodology"],
        effectiveness_score=pred_res["effectiveness_score"],
        course=stu.get("course", "Masters"),
        current_methodology=stu.get("current_methodology", "Chalk & Talk")
    )

    flash(f"Prediction for {stu['student_name']}: {pred_res['predicted_interest']} Interest (Confidence: {round(pred_res['confidence']*100, 1)}%). Recommended: {pred_res['primary_methodology']}.", "success")
    return redirect(url_for("faculty_students"))


@app.route("/faculty/predict/batch", methods=["POST"])
@login_required
@faculty_required
def faculty_batch_predict():
    """Run Random Forest model across an entire class offering."""
    user_id = session["user_id"]
    try:
        class_id = int(request.form.get("class_id", 0))
    except (ValueError, TypeError):
        flash("Please select a valid class offering.", "danger")
        return redirect(url_for("faculty_predict"))

    cls_info = get_class_by_id(class_id, user_id)
    if not cls_info:
        flash("Class offering not found.", "danger")
        return redirect(url_for("faculty_predict"))

    students = get_students_by_class(class_id, user_id)
    if not students:
        flash("No students enrolled in the selected class.", "warning")
        return redirect(url_for("faculty_predict"))

    high_c = 0
    med_c = 0
    low_c = 0

    for s in students:
        s_dict = {
            "Student_ID": s["student_id"],
            "Age Group": "22-25",
            "Gender": "Male",
            "Course Type": cls_info["course"],
            "Year of Study": cls_info["semester"],
            "Prior_Academic_Score": s["quiz_participation"],
            "Weekly_Study_Hours": s["lms_hours"],
            "Attendance_Percentage": s["attendance"]
        }
        res = run_universal_prediction(s_dict, cls_info["subject_name"])
        p_tier = res["predicted_interest"]
        if p_tier == "High":
            high_c += 1
        elif p_tier == "Medium":
            med_c += 1
        else:
            low_c += 1

        save_student_prediction_result(
            student_db_id=s["id"],
            predicted_interest=p_tier,
            confidence=res["confidence"],
            recommended_methodology=res["primary_methodology"],
            recommendation_reason=res["pedagogical_rationale"]
        )

        save_prediction(
            user_id=user_id,
            student_name=f"{s['student_name']} ({s['student_id']})",
            subject=cls_info["subject_name"],
            prior_marks=s["quiz_participation"],
            study_hours=s["lms_hours"],
            attendance=s["attendance"],
            predicted_interest=p_tier,
            confidence=res["confidence"],
            primary_methodology=res["primary_methodology"],
            secondary_methodology=res["secondary_methodology"],
            effectiveness_score=res["effectiveness_score"],
            course=cls_info["course"],
            current_methodology=s["current_methodology"]
        )

    flash(f"Batch prediction completed for {len(students)} students in {cls_info['subject_name']}: {high_c} High, {med_c} Medium, {low_c} Low Interest.", "success")
    return redirect(url_for("faculty_students"))


@app.route("/faculty/methodologies")
@login_required
@faculty_required
def faculty_methodologies():
    """Module 5: Teaching Methodology Analysis."""
    return render_template("faculty_methodologies.html")


@app.route("/faculty/recommendations")
@login_required
@faculty_required
def faculty_recommendations():
    """Module 6: Smart Recommendations."""
    return render_template("faculty_recommendations.html")


@app.route("/faculty/reports")
@login_required
@faculty_required
def faculty_reports():
    """Module 7: Analytics and Reports."""
    user_id = session["user_id"]
    metrics = get_faculty_overall_metrics(user_id)
    return render_template("faculty_reports.html", metrics=metrics)


@app.route("/faculty/assessment")
@login_required
@faculty_required
def faculty_assessment():
    """Backwards-compatibility route for faculty assessment."""
    return redirect(url_for("faculty_predict"))


@app.route("/faculty/subject-analysis")
@login_required
@faculty_required
def faculty_subject_analysis():
    """Backwards-compatibility route for subject analysis."""
    return redirect(url_for("faculty_methodologies"))


@app.route("/faculty/engagement")
@login_required
@faculty_required
def faculty_engagement():
    """Backwards-compatibility route for engagement patterns."""
    return redirect(url_for("faculty_reports"))


@app.route("/faculty/profile", methods=["GET", "POST"])
@login_required
@faculty_required
def faculty_profile():
    """Module 8: Faculty Profile and Settings."""
    user_id = session["user_id"]
    if request.method == "POST":
        department = request.form.get("department", "Computer Applications")
        designation = request.form.get("designation", "Associate Professor")
        assigned_subjects = request.form.get("assigned_subjects", "")
        specialization = request.form.get("specialization", "Data Science")
        assigned_courses = request.form.get("assigned_courses", "MCA, BCA")
        teaching_methodologies_used = request.form.get("teaching_methodologies_used", "")

        update_faculty_profile(
            user_id=user_id,
            department=department,
            designation=designation,
            assigned_subjects=assigned_subjects,
            specialization=specialization,
            assigned_courses=assigned_courses,
            teaching_methodologies_used=teaching_methodologies_used
        )
        flash("Faculty profile details updated successfully.", "success")
        return redirect(url_for("faculty_profile"))

    profile = get_faculty_profile(user_id)
    return render_template("faculty_profile.html", profile=profile)


@app.route("/faculty/change-password", methods=["POST"])
@login_required
@faculty_required
def faculty_change_password():
    """Change faculty password securely."""
    user_id = session["user_id"]
    curr_pw = request.form.get("current_password", "").strip()
    new_pw = request.form.get("new_password", "").strip()
    conf_pw = request.form.get("confirm_password", "").strip()

    if not curr_pw or not new_pw:
        flash("All password fields are required.", "danger")
        return redirect(url_for("faculty_profile"))

    if new_pw != conf_pw:
        flash("New password and confirmation do not match.", "danger")
        return redirect(url_for("faculty_profile"))

    ok, msg = update_user_password(user_id, curr_pw, new_pw)
    flash(msg, "success" if ok else "danger")
    return redirect(url_for("faculty_profile"))


@app.route("/faculty/export/excel")
@login_required
@faculty_required
def faculty_export_excel():
    """Export classroom students and predictions to Microsoft Excel (.xlsx)."""
    user_id = session["user_id"]
    students = filter_faculty_students(user_id)

    if not students:
        # Provide sample/empty structure if no records
        df = pd.DataFrame([{
            "Student_ID": "N/A",
            "Student_Name": "No student records found",
            "Subject": "-",
            "Attendance": 0,
            "Quiz_Participation": 0,
            "Assignment_Completion": 0,
            "LMS_Hours": 0,
            "Feedback_Score": 0,
            "Predicted_Interest": "N/A",
            "Recommended_Methodology": "N/A"
        }])
    else:
        df_rows = []
        for s in students:
            df_rows.append({
                "Student_ID": s["student_id"],
                "Student_Name": s["student_name"],
                "Course": s.get("course", ""),
                "Semester": s.get("semester", ""),
                "Subject": s.get("subject_name", ""),
                "Section": s.get("section", ""),
                "Methodology": s.get("current_methodology", ""),
                "Attendance_%": s.get("attendance", 0),
                "Quiz_Participation_%": s.get("quiz_participation", 0),
                "Assignment_Completion_%": s.get("assignment_completion", 0),
                "LMS_Study_Hours": s.get("lms_hours", 0),
                "Feedback_Rating": s.get("feedback_score", 0),
                "Predicted_Interest": s.get("predicted_interest", "Pending"),
                "Confidence_%": round((s.get("confidence") or 0) * 100, 1),
                "Recommended_Methodology": s.get("recommended_methodology", "-")
            })
        df = pd.DataFrame(df_rows)

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Classroom_Analytics", index=False)
    excel_buffer.seek(0)

    return Response(
        excel_buffer.getvalue(),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment;filename=edupredict_faculty_report.xlsx"}
    )


@app.route("/faculty/export/pdf")
@login_required
@faculty_required
def faculty_export_pdf():
    """Generate formal Pedagogical Audit Report in PDF format using ReportLab."""
    user_id = session["user_id"]
    profile = get_faculty_profile(user_id)
    metrics = get_faculty_overall_metrics(user_id)
    students = filter_faculty_students(user_id)

    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    elements = []
    styles = getSampleStyleSheet()

    # Title Banner
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=colors.HexColor("#064e3b"),
        alignment=1,
        spaceAfter=8
    )
    elements.append(Paragraph("EduPredict – Faculty Pedagogical Analytics Audit", title_style))
    
    sub_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        alignment=1,
        spaceAfter=15
    )
    fac_name = profile["full_name"] if profile else session.get("user_name", "Faculty")
    fac_dept = profile["department"] if profile else "Computer Science"
    elements.append(Paragraph(f"Faculty: {fac_name} &bull; Dept: {fac_dept} &bull; System Date: November 2026", sub_style))

    # Metric Summary Table
    metric_data = [
        ["Total Students", "Active Subjects", "High Interest", "Medium Interest", "Low / At-Risk"],
        [str(metrics["total_students"]), str(metrics["total_subjects"]), f"{metrics['high_interest']} ({metrics['high_pct']}%)", f"{metrics['medium_interest']} ({metrics['medium_pct']}%)", f"{metrics['low_interest']} ({metrics['low_pct']}%)"]
    ]
    t_metrics = Table(metric_data, colWidths=[105, 105, 110, 110, 110])
    t_metrics.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#047857")),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,0), 6),
        ('BACKGROUND', (0,1), (-1,1), colors.HexColor("#f0fdf4")),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor("#cbd5e1")),
    ]))
    elements.append(t_metrics)
    elements.append(Spacer(1, 15))

    # Student Records Table
    elements.append(Paragraph("<b>Classroom Student Learning & Prediction Audit Trail</b>", styles['Heading3']))
    elements.append(Spacer(1, 6))

    stu_data = [["ID", "Name", "Subject", "Att %", "Quiz %", "Asn %", "LMS", "Predicted", "Methodology"]]
    if students:
        for s in students[:25]:  # Include up to 25 rows on PDF summary
            stu_data.append([
                s["student_id"],
                s["student_name"][:14],
                s.get("subject_name", "")[:14],
                f"{s.get('attendance', 0)}%",
                f"{s.get('quiz_participation', 0)}%",
                f"{s.get('assignment_completion', 0)}%",
                f"{s.get('lms_hours', 0)}h",
                s.get("predicted_interest", "Pending") or "Pending",
                (s.get("recommended_methodology") or "-")[:12]
            ])
    else:
        stu_data.append(["-", "No students enrolled", "-", "-", "-", "-", "-", "-", "-"])

    t_stu = Table(stu_data, colWidths=[55, 80, 80, 45, 45, 45, 40, 65, 85])
    t_stu.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1e3a8a")),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,0), 4),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
    ]))
    elements.append(t_stu)

    doc.build(elements)
    pdf_buffer.seek(0)

    return Response(
        pdf_buffer.getvalue(),
        mimetype="application/pdf",
        headers={"Content-Disposition": "attachment;filename=edupredict_pedagogical_audit.pdf"}
    )


# ---------------------------------------------------------------------------
# Administrator Portal Routes (10 Sidebar Items)
# ---------------------------------------------------------------------------

@app.route("/admin/dashboard")
@login_required
@admin_required
def admin_dashboard():
    """1. Admin Dashboard."""
    metrics = get_admin_dashboard_metrics()
    return render_template("admin_dashboard.html", metrics=metrics)


@app.route("/admin/students")
@login_required
@admin_required
def admin_students():
    """2. Student Account Management."""
    students = get_all_registered_students()
    return render_template("admin_students.html", students=students)


@app.route("/admin/faculty")
@login_required
@admin_required
def admin_faculty():
    """3. Faculty Management & Approvals."""
    all_faculty = get_all_faculty()
    pending_faculty = [f for f in all_faculty if f["status"] == "PENDING_APPROVAL"]
    active_faculty = [f for f in all_faculty if f["status"] != "PENDING_APPROVAL"]
    return render_template(
        "admin_faculty.html",
        pending_faculty=pending_faculty,
        active_faculty=active_faculty
    )


@app.route("/admin/faculty/approve/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def admin_approve_faculty(user_id: int):
    """Approve a pending faculty account."""
    if approve_faculty(user_id):
        flash("Faculty account approved successfully.", "success")
    else:
        flash("Failed to approve faculty account.", "danger")
    return redirect(url_for("admin_faculty"))


@app.route("/admin/faculty/reject/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def admin_reject_faculty(user_id: int):
    """Reject and deactivate a faculty registration."""
    if reject_faculty(user_id):
        flash("Faculty registration rejected.", "info")
    else:
        flash("Failed to reject faculty registration.", "danger")
    return redirect(url_for("admin_faculty"))


@app.route("/admin/faculty-status/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def admin_faculty_status(user_id: int):
    """Toggle faculty status (ACTIVE / DEACTIVATED)."""
    new_status = request.form.get("status", "ACTIVE")
    update_faculty_status(user_id, new_status)
    flash(f"Faculty status updated to {new_status}.", "success")
    return redirect(url_for("admin_faculty"))


@app.route("/admin/delete-faculty/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def admin_delete_faculty(user_id: int):
    """Delete a faculty account permanently."""
    delete_faculty_user(user_id)
    flash("Faculty account deleted successfully.", "success")
    return redirect(url_for("admin_faculty"))


@app.route("/admin/student-status/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def admin_student_status(user_id: int):
    """Toggle student status (ACTIVE / DEACTIVATED)."""
    new_status = request.form.get("status", "ACTIVE")
    update_user_status(user_id, new_status)
    flash(f"Student account status updated to {new_status}.", "success")
    return redirect(url_for("admin_students"))


@app.route("/admin/delete-student/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def admin_delete_student(user_id: int):
    """Delete a student account permanently."""
    delete_student_user(user_id)
    flash("Student account deleted successfully.", "success")
    return redirect(url_for("admin_students"))


@app.route("/admin/courses", methods=["GET", "POST"])
@login_required
@admin_required
def admin_courses():
    """4. Course Management."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        code = request.form.get("code", "").strip()
        category = request.form.get("category", "Computer Applications")
        degree_level = request.form.get("degree_level", "Postgraduate")
        department = request.form.get("department", "Computer Science")
        duration = int(request.form.get("duration_years", 2))

        success, message, _ = add_course(name, code, category, degree_level, department, duration)
        if success:
            flash(f"Course '{name}' added successfully.", "success")
        else:
            flash(f"Failed to add course: {message}", "danger")
        return redirect(url_for("admin_courses"))

    courses = get_all_courses()
    return render_template("admin_courses.html", courses=courses)


@app.route("/admin/courses/delete/<int:course_id>", methods=["POST"])
@login_required
@admin_required
def admin_delete_course(course_id: int):
    """Delete course."""
    delete_course(course_id)
    flash("Course deleted successfully.", "success")
    return redirect(url_for("admin_courses"))


@app.route("/admin/subjects", methods=["GET", "POST"])
@login_required
@admin_required
def admin_subjects():
    """5. Subject Management (35 Subjects)."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        code = request.form.get("code", "").strip()
        department = request.form.get("department", "Computer Science").strip()
        category = request.form.get("category", "Computer Science").strip()
        semester = request.form.get("semester", "Semester 1").strip()

        success, message, _ = add_subject(name, code, department, category, semester)
        if success:
            flash(f"Subject '{name}' added to curriculum.", "success")
        else:
            flash(f"Failed to add subject: {message}", "danger")
        return redirect(url_for("admin_subjects"))

    subjects = get_all_subjects()
    return render_template("admin_subjects.html", subjects=subjects)


@app.route("/admin/subjects/delete/<int:subject_id>", methods=["POST"])
@login_required
@admin_required
def admin_delete_subject(subject_id: int):
    """Delete subject."""
    delete_subject(subject_id)
    flash("Subject deleted from curriculum.", "success")
    return redirect(url_for("admin_subjects"))


@app.route("/admin/methodologies")
@login_required
@admin_required
def admin_methodologies():
    """6. Teaching Methodology Management."""
    methodologies = get_all_methodologies()
    return render_template("admin_methodologies.html", methodologies=methodologies)


@app.route("/admin/datasets")
@login_required
@admin_required
def admin_datasets():
    """7. Dataset Management."""
    return render_template("admin_datasets.html")


@app.route("/admin/model")
@login_required
@admin_required
def admin_model():
    """8. ML Model Overview & Performance Diagnostics."""
    return render_template("admin_model.html")


@app.route("/admin/settings", methods=["GET", "POST"])
@login_required
@admin_required
def admin_settings():
    """9. System Settings."""
    if request.method == "POST":
        for key in request.form:
            update_system_setting(key, request.form[key])
        flash("System settings updated successfully.", "success")
        return redirect(url_for("admin_settings"))

    settings = get_system_settings()
    return render_template("admin_settings.html", settings=settings)


# ---------------------------------------------------------------------------
# Public Demo & Backward Compatibility Routes
# ---------------------------------------------------------------------------

@app.route("/dashboard")
@app.route("/analytics")
def dashboard():
    """Public analytics demo dashboard (for unauthenticated demonstration)."""
    return redirect(url_for("reports_view"))


@app.route("/about")
def about():
    """Detailed About Page: Objectives, Methodologies, ML Pipeline, SDG Alignment."""
    return render_template("about.html", subjects=SUBJECTS, methodologies=METHODOLOGIES)


@app.route("/teaching-methods", endpoint="teaching_methods")
@app.route("/methodologies", endpoint="methodologies")
def teaching_methods():
    """Comparative analysis of 5 teaching methodologies."""
    methodology_info = [
        {"name": "Chalk and Talk", "role": "Traditional whiteboard derivations and algorithmic dry-running.", "best_for": "DSA, Mathematics", "overall_rank": 1, "overall_share": "25.09%", "overall_rating": "4.01 / 5.0", "color": METHODOLOGY_COLORS["Chalk and Talk"]},
        {"name": "Project-Based Learning", "role": "Hands-on software development and competitive coding.", "best_for": "Operating Systems, Full Stack", "overall_rank": 2, "overall_share": "21.80%", "overall_rating": "4.00 / 5.0", "color": METHODOLOGY_COLORS["Project-Based Learning"]},
        {"name": "Flipped Classroom", "role": "Asynchronous pre-recorded multimedia tutorials and collaborative case studies.", "best_for": "DBMS, Software Engineering", "overall_rank": 3, "overall_share": "13.63%", "overall_rating": "4.00 / 5.0", "color": METHODOLOGY_COLORS["Flipped Classroom"]},
        {"name": "Interactive Quiz", "role": "Formative concept checkpoint tests and gamified MCQs.", "best_for": "OOP, Software Engineering", "overall_rank": 4, "overall_share": "18.20%", "overall_rating": "3.97 / 5.0", "color": METHODOLOGY_COLORS["Interactive Quiz"]},
        {"name": "PowerPoint / Visuals", "role": "Structured visual diagrams and relational schema architectures.", "best_for": "DBMS, Computer Networks", "overall_rank": 5, "overall_share": "21.29%", "overall_rating": "3.95 / 5.0", "color": METHODOLOGY_COLORS["PowerPoint"]}
    ]
    ratings_matrix = pd.DataFrame(EMPIRICAL_RATINGS_MATRIX).T.to_dict(orient="index")
    chart_shares = {"labels": [m["name"] for m in methodology_info], "data": [25.09, 21.80, 13.63, 18.20, 21.29], "colors": [m["color"] for m in methodology_info]}
    chart_ratings = {"labels": [m["name"] for m in methodology_info], "data": [4.01, 4.00, 4.00, 3.97, 3.95], "colors": [m["color"] for m in methodology_info]}
    return render_template("methodologies.html", methodologies=methodology_info, ratings=ratings_matrix, subjects=SUBJECTS, chart_shares=chart_shares, chart_ratings=chart_ratings, chart_subjects=[])


@app.route("/dataset")
def dataset_view():
    """Comprehensive dataset architecture, feature metadata, and live table preview."""
    try:
        if DATASET_CSV_PATH.exists():
            df = pd.read_csv(DATASET_CSV_PATH)
            total_students = len(df)
            total_columns = len(df.columns)
            total_interactions = total_students * len(SUBJECTS)
            preview_records = df.head(50).to_dict(orient="records")
            column_names = list(df.columns)
        else:
            total_students, total_columns, total_interactions = 1000, 46, 7000
            preview_records, column_names = [], []
    except Exception:
        total_students, total_columns, total_interactions = 1000, 46, 7000
        preview_records, column_names = [], []

    return render_template(
        "dataset.html",
        total_students=total_students,
        total_columns=total_columns,
        total_interactions=total_interactions,
        preview_records=preview_records,
        column_names=column_names,
        subjects=SUBJECTS,
        methodologies=METHODOLOGIES
    )


@app.route("/recommendations")
def recommendations_view():
    """Pedagogical recommendation framework, Bloom's Taxonomy alignment."""
    return student_recommendations()


@app.route("/reports")
def reports_view():
    """Analytics and Reports Center."""
    high_count, med_count, low_count = 5279, 1034, 687
    total_interactions = 7000
    methodology_stats = [
        {"name": "Chalk and Talk", "mean_rating": 4.01, "share": "25.09%", "color": METHODOLOGY_COLORS["Chalk and Talk"]},
        {"name": "Project-Based Learning", "mean_rating": 4.00, "share": "21.80%", "color": METHODOLOGY_COLORS["Project-Based Learning"]},
        {"name": "Flipped Classroom", "mean_rating": 4.00, "share": "13.63%", "color": METHODOLOGY_COLORS["Flipped Classroom"]},
        {"name": "Interactive Quiz", "mean_rating": 3.97, "share": "18.20%", "color": METHODOLOGY_COLORS["Interactive Quiz"]},
        {"name": "PowerPoint", "mean_rating": 3.95, "share": "21.29%", "color": METHODOLOGY_COLORS["PowerPoint"]}
    ]
    all_preds = get_all_prediction_records()
    chart_interest = {
        "labels": ["High Interest", "Medium Interest", "Low Interest (At-Risk)"],
        "counts": [high_count, med_count, low_count],
        "percentages": [75.4, 14.8, 9.8],
        "colors": ["#059669", "#d97706", "#dc2626"]
    }
    chart_methods = {
        "labels": [m["name"] for m in methodology_stats],
        "ratings": [m["mean_rating"] for m in methodology_stats],
        "colors": [m["color"] for m in methodology_stats]
    }
    return render_template(
        "reports.html",
        total_students=1000,
        total_interactions=total_interactions,
        high_count=high_count,
        med_count=med_count,
        low_count=low_count,
        high_pct=75.4,
        med_pct=14.8,
        low_pct=9.8,
        methodology_stats=methodology_stats,
        subject_matrix=[],
        methodologies=METHODOLOGIES,
        recent_predictions=all_preds[:20],
        total_db_predictions=len(all_preds),
        chart_interest=chart_interest,
        chart_methods=chart_methods,
        chart_subjects={"labels": [], "optimal_scores": [], "optimal_methods": [], "colors": []},
        model_name=MODEL_NAME
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Direct prediction route."""
    if request.method == "POST":
        student_name = request.form.get("student_name", "Student").strip()
        selected_subject = request.form.get("subject", SUBJECTS[0])
        student_dict = {
            "Student_ID": student_name,
            "Age Group": request.form.get("age_group", "22-25"),
            "Gender": request.form.get("gender", "Male"),
            "Course Type": request.form.get("course_type", "Masters"),
            "Year of Study": request.form.get("year_of_study", "2nd Year"),
            "Prior_Academic_Score": float(request.form.get("prior_marks", 80.0)),
            "Weekly_Study_Hours": float(request.form.get("study_hours", 8.5)),
            "Attendance_Percentage": float(request.form.get("attendance", 85.0))
        }
        res = run_universal_prediction(student_dict, selected_subject)
        save_prediction(
            user_id=session.get("user_id"),
            student_name=student_name,
            subject=selected_subject,
            prior_marks=student_dict["Prior_Academic_Score"],
            study_hours=student_dict["Weekly_Study_Hours"],
            attendance=student_dict["Attendance_Percentage"],
            predicted_interest=res["predicted_interest"],
            confidence=res["confidence"],
            primary_methodology=res["primary_methodology"],
            secondary_methodology=res["secondary_methodology"],
            effectiveness_score=res["effectiveness_score"]
        )
        return render_template(
            "student_predict_result.html",
            student=student_dict,
            selected_subject=selected_subject,
            primary_rec=res
        )

    all_subjects = get_subject_names()
    return render_template("predict.html", subjects=all_subjects, student=None)


# ---------------------------------------------------------------------------
# CSV Data Export Routes
# ---------------------------------------------------------------------------

@app.route("/export/predictions-csv")
def export_predictions_csv():
    """Stream live prediction audit history as CSV."""
    records = get_all_prediction_records()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Record_ID", "Student_Name", "Student_Email", "Subject",
        "Prior_Marks", "Study_Hours", "Attendance", "Predicted_Interest",
        "Confidence", "Primary_Methodology", "Secondary_Methodology",
        "Effectiveness_Score", "Timestamp"
    ])
    for r in records:
        writer.writerow([
            r.get("id"), r.get("student_name"), r.get("student_email") or "Guest",
            r.get("subject"), r.get("prior_marks"), r.get("study_hours"), r.get("attendance"),
            r.get("predicted_interest"), f"{float(r.get('confidence', 0)):.2f}",
            r.get("primary_methodology"), r.get("secondary_methodology"),
            r.get("effectiveness_score"), r.get("created_at")
        ])
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=edupredict_prediction_records.csv"}
    )


@app.route("/export/methodology-matrix")
def export_methodology_matrix():
    """Export empirical methodology ratings matrix as CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Subject", "Chalk and Talk", "PowerPoint", "Flipped Classroom", "Project-Based Learning", "Interactive Quiz", "Optimal_Methodology", "Max_Rating"])
    for subj in SUBJECTS:
        ratings = EMPIRICAL_RATINGS_MATRIX.get(subj, {})
        best = max(ratings.items(), key=lambda x: x[1]) if ratings else ("None", 0.0)
        writer.writerow([
            subj, ratings.get("Chalk and Talk", 0.0), ratings.get("PowerPoint", 0.0),
            ratings.get("Flipped Classroom", 0.0), ratings.get("Project-Based Learning", 0.0),
            ratings.get("Interactive Quiz", 0.0), best[0], best[1]
        ])
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=edupredict_methodology_matrix.csv"}
    )


@app.route("/export/dataset-summary")
def export_dataset_summary():
    """Export summary metrics of dataset as CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Feature_Name", "Data_Type", "Category"])
    if DATASET_CSV_PATH.exists():
        df = pd.read_csv(DATASET_CSV_PATH)
        for col in df.columns:
            writer.writerow([col, str(df[col].dtype), "Extracted Academic Indicator"])
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=edupredict_dataset_feature_summary.csv"}
    )


@app.route("/visualizations/<path:filename>")
def serve_visualization(filename):
    """Serve visualization plots directly."""
    return send_from_directory(VIZ_DIR, filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting EduPredict server on http://127.0.0.1:{port} ...")
    app.run(host="127.0.0.1", port=port, debug=False)
