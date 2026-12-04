"""Database Module for User Authentication, Profiles, Courses, Subjects, Methodologies, and Prediction History.

Uses SQLite with secure parameterized queries and Werkzeug password hashing.
Provides role-based tables:
- users: Base credentials with role enforcement ('STUDENT', 'FACULTY', 'ADMIN')
- student_profiles: Academic details (reg no, course, year of study, department, language)
- faculty_profiles: Academic details (dept, designation, assigned subjects, methodologies)
- prediction_history: Audit trail of pedagogical predictions per student
- courses: Master course catalogue across Engineering, Computer Applications, Other
- subjects: Master curriculum catalogue (31+ subjects)
- teaching_methodologies: 20 teaching methodologies with empirical & pedagogical metadata
- system_settings: System configuration key-value store
"""

import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "database"
DB_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DB_DIR / "pedagogy_system.db"


def get_db_connection() -> sqlite3.Connection:
    """Return a thread-safe connection to the SQLite database with Row factory."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(seed_admin: bool = True, seed_faculty: bool = True):
    """Initialize SQLite tables, perform non-destructive migrations, and seed default data."""
    with get_db_connection() as conn:
        cursor = conn.cursor()

        # 1. Users Table (supporting STUDENT, FACULTY, ADMIN)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('STUDENT', 'FACULTY', 'ADMIN')),
                full_name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                institutional_id TEXT UNIQUE,
                status TEXT DEFAULT 'ACTIVE' CHECK(status IN ('ACTIVE', 'PENDING_APPROVAL', 'DEACTIVATED'))
            );
        """)

        # Gracefully upgrade columns in users table
        cursor.execute("PRAGMA table_info(users);")
        user_cols = [col[1] for col in cursor.fetchall()]
        if "institutional_id" not in user_cols:
            try:
                cursor.execute("ALTER TABLE users ADD COLUMN institutional_id TEXT UNIQUE;")
            except Exception:
                pass
        if "status" not in user_cols:
            try:
                cursor.execute("ALTER TABLE users ADD COLUMN status TEXT DEFAULT 'ACTIVE';")
            except Exception:
                pass

        # 2. Student Profiles Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS student_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER UNIQUE NOT NULL,
                student_reg_no TEXT UNIQUE NOT NULL,
                course TEXT NOT NULL,
                year_of_study TEXT NOT NULL,
                age_group TEXT DEFAULT '22-25',
                gender TEXT DEFAULT 'Male',
                education_level TEXT DEFAULT 'Postgraduate',
                department TEXT DEFAULT 'Computer Science & Applications',
                specialization TEXT DEFAULT 'Computer Applications',
                preferred_language TEXT DEFAULT 'English',
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
        """)

        cursor.execute("PRAGMA table_info(student_profiles);")
        profile_cols = [col[1] for col in cursor.fetchall()]
        if "age_group" not in profile_cols:
            cursor.execute("ALTER TABLE student_profiles ADD COLUMN age_group TEXT DEFAULT '22-25';")
        if "gender" not in profile_cols:
            cursor.execute("ALTER TABLE student_profiles ADD COLUMN gender TEXT DEFAULT 'Male';")
        if "education_level" not in profile_cols:
            cursor.execute("ALTER TABLE student_profiles ADD COLUMN education_level TEXT DEFAULT 'Postgraduate';")
        if "department" not in profile_cols:
            cursor.execute("ALTER TABLE student_profiles ADD COLUMN department TEXT DEFAULT 'Computer Science & Applications';")
        if "specialization" not in profile_cols:
            cursor.execute("ALTER TABLE student_profiles ADD COLUMN specialization TEXT DEFAULT 'Computer Applications';")
        if "preferred_language" not in profile_cols:
            cursor.execute("ALTER TABLE student_profiles ADD COLUMN preferred_language TEXT DEFAULT 'English';")

        # 3. Faculty Profiles Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS faculty_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER UNIQUE NOT NULL,
                faculty_id TEXT UNIQUE NOT NULL,
                department TEXT NOT NULL,
                designation TEXT NOT NULL,
                assigned_subjects TEXT NOT NULL,
                specialization TEXT DEFAULT 'Data Engineering & Machine Learning',
                assigned_courses TEXT DEFAULT 'MCA, BCA, B.Tech CSE',
                teaching_methodologies_used TEXT DEFAULT 'Chalk and Talk, Project-Based Learning, Interactive Quizzes',
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
        """)

        cursor.execute("PRAGMA table_info(faculty_profiles);")
        fac_cols = [col[1] for col in cursor.fetchall()]
        if "specialization" not in fac_cols:
            cursor.execute("ALTER TABLE faculty_profiles ADD COLUMN specialization TEXT DEFAULT 'Data Engineering & Machine Learning';")
        if "assigned_courses" not in fac_cols:
            cursor.execute("ALTER TABLE faculty_profiles ADD COLUMN assigned_courses TEXT DEFAULT 'MCA, BCA, B.Tech CSE';")
        if "teaching_methodologies_used" not in fac_cols:
            cursor.execute("ALTER TABLE faculty_profiles ADD COLUMN teaching_methodologies_used TEXT DEFAULT 'Chalk and Talk, Project-Based Learning, Interactive Quizzes';")

        # 4. Prediction History Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                student_name TEXT,
                subject TEXT NOT NULL,
                prior_marks REAL,
                study_hours REAL,
                attendance REAL,
                predicted_interest TEXT NOT NULL,
                confidence REAL,
                primary_methodology TEXT NOT NULL,
                secondary_methodology TEXT NOT NULL,
                effectiveness_score REAL,
                education_level TEXT,
                course TEXT,
                department TEXT,
                preferred_language TEXT DEFAULT 'English',
                quiz_participation REAL DEFAULT 80.0,
                assignment_completion REAL DEFAULT 85.0,
                lms_hours REAL DEFAULT 6.0,
                feedback_score REAL DEFAULT 4.0,
                current_methodology TEXT DEFAULT 'Chalk and Talk',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE SET NULL
            );
        """)

        cursor.execute("PRAGMA table_info(prediction_history);")
        pred_cols = [col[1] for col in cursor.fetchall()]
        if "education_level" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN education_level TEXT;")
        if "course" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN course TEXT;")
        if "department" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN department TEXT;")
        if "preferred_language" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN preferred_language TEXT DEFAULT 'English';")
        if "quiz_participation" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN quiz_participation REAL DEFAULT 80.0;")
        if "assignment_completion" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN assignment_completion REAL DEFAULT 85.0;")
        if "lms_hours" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN lms_hours REAL DEFAULT 6.0;")
        if "feedback_score" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN feedback_score REAL DEFAULT 4.0;")
        if "current_methodology" not in pred_cols:
            cursor.execute("ALTER TABLE prediction_history ADD COLUMN current_methodology TEXT DEFAULT 'Chalk and Talk';")

        # 5. Master Courses Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                code TEXT UNIQUE NOT NULL,
                category TEXT NOT NULL CHECK(category IN ('Engineering', 'Computer Applications', 'Other')),
                degree_level TEXT NOT NULL CHECK(degree_level IN ('Undergraduate', 'Postgraduate', 'Diploma', 'Other')),
                department TEXT NOT NULL,
                duration_years INTEGER DEFAULT 4,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # 6. Master Subjects Table (31+ Subjects)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS subjects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                code TEXT UNIQUE NOT NULL,
                department TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'Computer Science',
                semester TEXT DEFAULT 'Semester 1',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # 7. Master Teaching Methodologies Table (20 Methodologies)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS teaching_methodologies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT NOT NULL,
                approach TEXT NOT NULL,
                advantages TEXT NOT NULL,
                suitable_subjects TEXT NOT NULL,
                target_interest_level TEXT NOT NULL,
                empirical_rating REAL DEFAULT 4.00,
                is_empirical_evaluated INTEGER DEFAULT 0,
                implementation_suggestions TEXT NOT NULL,
                color TEXT DEFAULT '#1e40af',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # 8. Master System Settings Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS system_settings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                setting_key TEXT UNIQUE NOT NULL,
                setting_value TEXT NOT NULL,
                description TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # 9. Faculty Classes Management Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS classes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                faculty_user_id INTEGER NOT NULL,
                academic_year TEXT NOT NULL,
                department TEXT NOT NULL,
                course TEXT NOT NULL,
                semester TEXT NOT NULL,
                subject_name TEXT NOT NULL,
                section TEXT NOT NULL,
                total_students INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (faculty_user_id) REFERENCES users (id) ON DELETE CASCADE
            );
        """)

        # 10. Classroom Student Learning Data Table (Individual & Batch)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS classroom_students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                class_id INTEGER NOT NULL,
                faculty_user_id INTEGER NOT NULL,
                student_id TEXT NOT NULL,
                student_name TEXT NOT NULL,
                current_methodology TEXT DEFAULT 'Chalk and Talk',
                attendance REAL NOT NULL CHECK(attendance >= 0 AND attendance <= 100),
                quiz_participation REAL NOT NULL CHECK(quiz_participation >= 0 AND quiz_participation <= 100),
                assignment_completion REAL NOT NULL CHECK(assignment_completion >= 0 AND assignment_completion <= 100),
                lms_hours REAL NOT NULL CHECK(lms_hours >= 0),
                feedback_score REAL NOT NULL CHECK(feedback_score >= 1.0 AND feedback_score <= 5.0),
                predicted_interest TEXT,
                confidence REAL,
                recommended_methodology TEXT,
                recommendation_reason TEXT,
                prediction_date TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(class_id, student_id),
                FOREIGN KEY (class_id) REFERENCES classes (id) ON DELETE CASCADE,
                FOREIGN KEY (faculty_user_id) REFERENCES users (id) ON DELETE CASCADE
            );
        """)

        # 11. Faculty Bulk Dataset Uploads History Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS dataset_uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                faculty_user_id INTEGER NOT NULL,
                class_id INTEGER,
                filename TEXT NOT NULL,
                file_format TEXT NOT NULL,
                total_records INTEGER DEFAULT 0,
                valid_records INTEGER DEFAULT 0,
                invalid_records INTEGER DEFAULT 0,
                missing_values INTEGER DEFAULT 0,
                duplicate_records INTEGER DEFAULT 0,
                status TEXT DEFAULT 'COMPLETED',
                upload_summary TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (faculty_user_id) REFERENCES users (id) ON DELETE CASCADE,
                FOREIGN KEY (class_id) REFERENCES classes (id) ON DELETE SET NULL
            );
        """)

        conn.commit()

        # Seed initial administrator if not present
        if seed_admin:
            cursor.execute("SELECT id FROM users WHERE email = ?", ("admin@pedagogy.edu",))
            existing_admin = cursor.fetchone()
            if not existing_admin:
                admin_pw_hash = generate_password_hash("Admin@Pedagogy2026", method="pbkdf2:sha256")
                cursor.execute("""
                    INSERT INTO users (email, password_hash, role, full_name, institutional_id, status)
                    VALUES (?, ?, 'ADMIN', ?, 'ADM-2026-001', 'ACTIVE')
                """, ("admin@pedagogy.edu", admin_pw_hash, "System Administrator"))
                conn.commit()
                print("[DB] Initial administrator seeded: admin@pedagogy.edu")

        # Seed default faculty member if not present
        if seed_faculty:
            cursor.execute("SELECT id FROM users WHERE email = ?", ("faculty@pedagogy.edu",))
            existing_faculty = cursor.fetchone()
            if not existing_faculty:
                fac_pw_hash = generate_password_hash("Faculty@Pedagogy2026", method="pbkdf2:sha256")
                cursor.execute("""
                    INSERT INTO users (email, password_hash, role, full_name, institutional_id, status)
                    VALUES (?, ?, 'FACULTY', ?, 'FAC-2026-001', 'ACTIVE')
                """, ("faculty@pedagogy.edu", fac_pw_hash, "Dr. Ramesh Kumar (Faculty)"))
                fac_id = cursor.lastrowid
                cursor.execute("""
                    INSERT INTO faculty_profiles (user_id, faculty_id, department, designation, assigned_subjects, specialization, assigned_courses)
                    VALUES (?, 'FAC-2026-001', 'Computer Applications', 'Associate Professor',
                            'Database Management Systems (DBMS), Data Structures & Algorithms, Operating Systems',
                            'Database Architecture & Distributed Systems', 'MCA, BCA, B.Tech CSE')
                """, (fac_id,))
                conn.commit()
                print("[DB] Initial faculty seeded: faculty@pedagogy.edu")

        # Seed Courses Catalogue
        cursor.execute("SELECT COUNT(*) FROM courses;")
        if cursor.fetchone()[0] == 0:
            courses_data = [
                # Engineering
                ("Computer Science & Engineering (B.E./B.Tech)", "CSE", "Engineering", "Undergraduate", "Computer Science & Engineering", 4),
                ("Information Science & Engineering (B.E./B.Tech)", "ISE", "Engineering", "Undergraduate", "Information Science", 4),
                ("Information Technology (B.Tech)", "IT", "Engineering", "Undergraduate", "Information Technology", 4),
                ("Artificial Intelligence & Machine Learning (B.Tech)", "AIML", "Engineering", "Undergraduate", "AI & ML", 4),
                ("Data Science (B.Tech)", "DS", "Engineering", "Undergraduate", "Data Science", 4),
                ("Cyber Security (B.Tech)", "CS-SEC", "Engineering", "Undergraduate", "Cyber Security", 4),
                ("Electronics & Communication Engineering (B.E./B.Tech)", "ECE", "Engineering", "Undergraduate", "Electronics & Communication", 4),
                ("Electrical & Electronics Engineering (B.E./B.Tech)", "EEE", "Engineering", "Undergraduate", "Electrical Engineering", 4),
                ("Mechanical Engineering (B.E./B.Tech)", "MECH", "Engineering", "Undergraduate", "Mechanical Engineering", 4),
                ("Civil Engineering (B.E./B.Tech)", "CIVIL", "Engineering", "Undergraduate", "Civil Engineering", 4),
                # Computer Applications
                ("Bachelor of Computer Applications (BCA)", "BCA", "Computer Applications", "Undergraduate", "Computer Applications", 3),
                ("Master of Computer Applications (MCA)", "MCA", "Computer Applications", "Postgraduate", "Computer Applications", 2),
                ("B.Sc. Computer Science", "BSC-CS", "Computer Applications", "Undergraduate", "Computer Science", 3),
                ("M.Sc. Computer Science", "MSC-CS", "Computer Applications", "Postgraduate", "Computer Science", 2),
                ("B.Sc. Information Technology", "BSC-IT", "Computer Applications", "Undergraduate", "Information Technology", 3),
                ("M.Sc. Information Technology", "MSC-IT", "Computer Applications", "Postgraduate", "Information Technology", 2),
                ("B.Tech Computer Science", "BTECH-CS", "Computer Applications", "Undergraduate", "Computer Science", 4),
                ("M.Tech Computer Science", "MTECH-CS", "Computer Applications", "Postgraduate", "Computer Science", 2),
                ("Diploma in Computer Science", "DIP-CS", "Computer Applications", "Diploma", "Computer Science", 3),
                # Other
                ("Bachelor of Business Administration (BBA)", "BBA", "Other", "Undergraduate", "Management Studies", 3),
                ("Bachelor of Commerce (B.Com)", "BCOM", "Other", "Undergraduate", "Commerce", 3),
                ("Bachelor of Arts (BA)", "BA", "Other", "Undergraduate", "Humanities & Arts", 3),
                ("Master of Arts (MA)", "MA", "Other", "Postgraduate", "Humanities & Arts", 2),
                ("Bachelor of Science - Other (B.Sc.)", "BSC-OTH", "Other", "Undergraduate", "Applied Sciences", 3),
                ("Master of Science - Other (M.Sc.)", "MSC-OTH", "Other", "Postgraduate", "Applied Sciences", 2)
            ]
            cursor.executemany("""
                INSERT INTO courses (name, code, category, degree_level, department, duration_years)
                VALUES (?, ?, ?, ?, ?, ?)
            """, courses_data)
            conn.commit()
            print(f"[DB] Seeded {len(courses_data)} academic courses.")

        # Seed Subjects Catalogue (35 Subjects)
        cursor.execute("SELECT COUNT(*) FROM subjects;")
        if cursor.fetchone()[0] == 0:
            subjects_data = [
                ("Programming in C", "CS-101", "Computer Science", "Programming & Core", "Semester 1"),
                ("Programming in C++", "CS-102", "Computer Science", "Programming & Core", "Semester 2"),
                ("Java Programming", "CS-201", "Computer Science", "Programming & Core", "Semester 3"),
                ("Python Programming", "CS-202", "Computer Science", "Programming & Core", "Semester 3"),
                ("Data Structures and Algorithms (DSA)", "CS-203", "Computer Science", "Core Data Structures", "Semester 3"),
                ("Design and Analysis of Algorithms (DAA)", "CS-204", "Computer Science", "Core Algorithms", "Semester 4"),
                ("Database Management Systems (DBMS)", "CS-205", "Computer Science", "Database Systems", "Semester 4"),
                ("Operating Systems (OS)", "CS-301", "Computer Science", "Systems & Hardware", "Semester 5"),
                ("Computer Networks (CN)", "CS-302", "Computer Science", "Networks & Distributed", "Semester 5"),
                ("Software Engineering (SE)", "CS-303", "Computer Science", "Software Engineering", "Semester 5"),
                ("Web Development", "CS-304", "Computer Science", "Web & Full Stack", "Semester 5"),
                ("Full Stack Development", "CS-305", "Computer Science", "Web & Full Stack", "Semester 6"),
                ("Artificial Intelligence (AI)", "CS-401", "Computer Science", "Artificial Intelligence", "Semester 6"),
                ("Machine Learning (ML)", "CS-402", "Computer Science", "Data Science & AI", "Semester 6"),
                ("Deep Learning", "CS-403", "Computer Science", "Data Science & AI", "Semester 7"),
                ("Data Mining and Data Warehousing", "CS-404", "Computer Science", "Data Science & AI", "Semester 6"),
                ("Big Data Analytics", "CS-405", "Computer Science", "Data Science & AI", "Semester 7"),
                ("Cloud Computing", "CS-406", "Computer Science", "Systems & Cloud", "Semester 7"),
                ("Cyber Security and Ethical Hacking", "CS-407", "Computer Science", "Security & Cryptography", "Semester 7"),
                ("Cryptography and Network Security", "CS-408", "Computer Science", "Security & Cryptography", "Semester 6"),
                ("Computer Organization and Architecture (COA)", "CS-206", "Computer Science", "Systems & Hardware", "Semester 3"),
                ("Theory of Computation (TOC)", "CS-306", "Computer Science", "Theoretical Computing", "Semester 5"),
                ("Compiler Design", "CS-307", "Computer Science", "Systems & Hardware", "Semester 6"),
                ("Object-Oriented Programming (OOP)", "CS-207", "Computer Science", "Programming & Core", "Semester 3"),
                ("Mobile Application Development", "CS-409", "Computer Science", "Application Development", "Semester 6"),
                ("Internet of Things (IoT)", "CS-410", "Computer Science", "Embedded & IoT", "Semester 7"),
                ("Blockchain Technology", "CS-411", "Computer Science", "Distributed Technologies", "Semester 8"),
                ("Human-Computer Interaction (HCI)", "CS-412", "Computer Science", "Design & UX", "Semester 7"),
                ("Mathematics for Computing / Discrete Mathematics", "MTH-101", "Mathematics", "Mathematical Foundations", "Semester 1"),
                ("Statistics for Data Science", "MTH-201", "Mathematics", "Mathematical Foundations", "Semester 3"),
                ("Digital Electronics", "ECE-101", "Electronics", "Electronics & Hardware", "Semester 2"),
                ("Microprocessors & Microcontrollers", "ECE-201", "Electronics", "Electronics & Hardware", "Semester 4"),
                ("Control Systems", "EEE-301", "Electrical", "Electrical Engineering", "Semester 5"),
                ("Thermodynamics & Fluid Mechanics", "MEC-201", "Mechanical", "Mechanical Engineering", "Semester 3"),
                ("Structural Analysis & Mechanics", "CIV-201", "Civil", "Civil Engineering", "Semester 4")
            ]
            cursor.executemany("""
                INSERT INTO subjects (name, code, department, category, semester)
                VALUES (?, ?, ?, ?, ?)
            """, subjects_data)
            conn.commit()
            print(f"[DB] Seeded {len(subjects_data)} academic curriculum subjects.")

        # Seed 20 Teaching Methodologies
        cursor.execute("SELECT COUNT(*) FROM teaching_methodologies;")
        if cursor.fetchone()[0] == 0:
            methodologies_data = [
                # 1. Chalk & Talk (Empirical N=7,000)
                (
                    "Chalk & Talk",
                    "Traditional teacher-led chalkboard or whiteboard instruction featuring step-by-step mathematical proofs, syntactic dry-running, and diagrammatic derivations.",
                    "Deductive, instructor-directed delivery with structured real-time derivation on blackboard/whiteboard.",
                    "Provides pacing control, facilitates real-time step-by-step cognitive assimilation, ideal for rigorous analytical proofs.",
                    "Data Structures & Algorithms, Mathematics for Computing, Theory of Computation, Digital Electronics",
                    "Low, Medium",
                    4.01,
                    1,
                    "Use multi-color chalk/markers for algorithmic dry-runs; break complex algorithms into trace tables on the board.",
                    "#2b5c8f"
                ),
                # 2. PowerPoint Lectures (Empirical N=7,000)
                (
                    "PowerPoint Lectures",
                    "Structured slide presentations utilizing architectural diagrams, schematics, multimedia animations, and high-level conceptual frameworks.",
                    "Visual-structural instruction combining structured bullet outlines with high-fidelity system architecture graphics.",
                    "Organizes large curricula systematically, excellent for visual architecture diagrams and protocol topographies.",
                    "Database Management Systems (DBMS), Computer Networks, Software Engineering, Cloud Computing",
                    "Medium, High",
                    3.95,
                    1,
                    "Keep slides uncluttered; combine diagrams with verbal analogies and short question-and-answer checkpoints.",
                    "#ff7f0e"
                ),
                # 3. Flipped Classroom (Empirical N=7,000)
                (
                    "Flipped Classroom",
                    "Inverts traditional learning by delivering instructional content online outside the classroom and moving homework/hands-on problem-solving into the classroom.",
                    "Active asynchronous pre-class concept absorption paired with synchronous in-class debate and problem sets.",
                    "Boosts active student engagement, accommodates varied learning paces, maximizes in-class interaction with faculty.",
                    "Database Management Systems, Software Engineering, Web Development, Object-Oriented Programming",
                    "High",
                    4.00,
                    1,
                    "Share 10-15 minute pre-recorded micro-lectures before class; dedicate in-class sessions entirely to query writing and case studies.",
                    "#17becf"
                ),
                # 4. Project-Based Learning (Empirical N=7,000)
                (
                    "Project-Based Learning",
                    "A dynamic classroom approach where students actively explore real-world challenges and build functioning software applications or systems.",
                    "Constructivist, learner-centered project sprints creating verifiable production artifacts.",
                    "Develops software engineering skills, collaborative coding practices, debugging resilience, and deep cognitive retention.",
                    "Operating Systems, Full Stack Development, Machine Learning, Mobile App Development, IoT",
                    "High",
                    4.00,
                    1,
                    "Structure milestone-based sprints with GitHub version control, weekly scrums, and incremental grading rubrics.",
                    "#2ca02c"
                ),
                # 5. Interactive Quizzes (Empirical N=7,000)
                (
                    "Interactive Quizzes",
                    "Formative digital checkpoint quizzes, live polling, and gamified MCQs integrated throughout lecture sessions to test real-time understanding.",
                    "Formative diagnostic assessment using rapid retrieval practice and instant automated explanatory feedback.",
                    "Detects misconceptions immediately, maintains student alertness, gamifies the learning feedback loop.",
                    "Object-Oriented Programming, Software Engineering, Python Programming, Cyber Security",
                    "Low, Medium, High",
                    3.97,
                    1,
                    "Deploy 3-question diagnostic Kahoot or Quizizz polls at 20-minute intervals during theoretical lectures.",
                    "#9467bd"
                ),
                # 6. Group Discussion
                (
                    "Group Discussion",
                    "Structured peer discourse and dialectic debate on controversial design decisions, architectural trade-offs, and ethical technology implications.",
                    "Social-constructivist discourse emphasizing critical thinking, argumentation, and perspective-taking.",
                    "Enhances verbal communication, critical thinking, multiple perspectives evaluation, and peer consensus building.",
                    "Software Engineering, Cyber Security and Ethical Hacking, Artificial Intelligence, HCI",
                    "Medium, High",
                    4.06,
                    0,
                    "Divide classes into 4-5 student cohorts; assign opposing architectural viewpoints (e.g., Monolithic vs. Microservices).",
                    "#0284c7"
                ),
                # 7. Collaborative Learning
                (
                    "Collaborative Learning",
                    "Team-based pedagogical approach where students work in pairs or small groups to solve complex computational problems together.",
                    "Cooperative peer learning, peer-pair programming, and distributed problem solving.",
                    "Fosters teamwork, improves code review capabilities, reduces anxiety in challenging topics through peer support.",
                    "Data Structures and Algorithms, Web Development, Full Stack Development, Big Data Analytics",
                    "Low, Medium, High",
                    4.12,
                    0,
                    "Implement driver-navigator pair programming in computer labs; rotate roles every 30 minutes.",
                    "#0d9488"
                ),
                # 8. Problem-Based Learning
                (
                    "Problem-Based Learning",
                    "Learner-centered pedagogy where students learn about a subject through the experience of solving an open-ended, authentic problem.",
                    "Inductive, inquiry-driven problem resolution requiring self-directed research and hypothesis testing.",
                    "Builds diagnostic reasoning, independent research methodology, and adaptive troubleshooting abilities.",
                    "Operating Systems, Design and Analysis of Algorithms, Artificial Intelligence, Cryptography",
                    "High",
                    4.15,
                    0,
                    "Present an unhandled production concurrency deadlock or memory leak and guide students to locate and resolve it.",
                    "#16a34a"
                ),
                # 9. Case Study-Based Teaching
                (
                    "Case Study-Based Teaching",
                    "In-depth examination of real-world enterprise deployments, catastrophic software failures, and production architecture trade-offs.",
                    "Analytical inductive examination of authentic industrial scenarios, post-mortems, and engineering decisions.",
                    "Connects academic theory to industry realities; teaches system failure recovery and risk assessment.",
                    "Database Management Systems, Software Engineering, Cloud Computing, Cyber Security",
                    "Medium, High",
                    4.08,
                    0,
                    "Analyze major real-world outages (e.g., AWS S3 outage, Cloudflare BGP route leak, Knight Capital Trading bug).",
                    "#ca8a04"
                ),
                # 10. Demonstration-Based Teaching
                (
                    "Demonstration-Based Teaching",
                    "Instructor conducts live, step-by-step demonstrations of command-line tools, kernel interactions, hardware oscilloscopes, or code execution.",
                    "Visual-observational modeling of expert procedural behavior and real-time troubleshooting.",
                    "Clarifies abstract syntax, illustrates exact command flows, reduces beginner intimidation with terminal environments.",
                    "Programming in C, Operating Systems, Linux Internals, Digital Electronics, Microprocessors",
                    "Low, Medium",
                    4.02,
                    0,
                    "Share terminal screen with large readable font; deliberately trigger and explain common compiler error messages.",
                    "#ea580c"
                ),
                # 11. Peer Learning / Peer Tutoring
                (
                    "Peer Learning / Peer Tutoring",
                    "Reciprocal educational arrangement where advanced students mentor peers or students review each other's code and problem solutions.",
                    "Reciprocal peer tutoring and bidirectional knowledge reinforcement through explanation.",
                    "Solidifies tutor's mastery through teaching; creates a non-intimidating help-seeking environment for tutees.",
                    "Programming in C++, Java Programming, DSA, Mathematics for Computing",
                    "Low, Medium",
                    4.10,
                    0,
                    "Pair higher-performing students with struggling students for weekly 45-minute lab review sessions.",
                    "#9333ea"
                ),
                # 12. Experiential Learning
                (
                    "Experiential Learning",
                    "Structured Kolb Cycle methodology involving Concrete Experience, Reflective Observation, Abstract Conceptualization, and Active Experimentation.",
                    "Cycle of direct immersive experience followed by guided cognitive reflection and theoretical synthesis.",
                    "Transforms abstract academic principles into deep emotional and cognitive understanding through direct contact.",
                    "Human-Computer Interaction (HCI), Mobile App Development, Internet of Things, Robotics",
                    "Medium, High",
                    4.14,
                    0,
                    "Have students conduct usability tests of classmate-built mobile interfaces with real end users, then reflect on flaws.",
                    "#c026d3"
                ),
                # 13. Gamification-Based Learning
                (
                    "Gamification-Based Learning",
                    "Applies game elements—such as points, badges, coding streak leaderboards, challenge quests, and boss battles—to academic learning.",
                    "Behavioral reinforcement and intrinsic motivation maximization using game mechanics.",
                    "Significantly elevates interest among at-risk and low-engagement students; turns tedious drill-and-practice into fun.",
                    "Python Programming, Java Programming, Cyber Security (CTFs), Data Structures",
                    "Low, Medium, High",
                    4.18,
                    0,
                    "Set up classroom Capture The Flag (CTF) security challenges or LeetCode classroom leaderboard tournaments.",
                    "#e11d48"
                ),
                # 14. Simulation-Based Teaching
                (
                    "Simulation-Based Teaching",
                    "Utilizes virtual laboratories, software simulators, packet analyzers (Wireshark, Cisco Packet Tracer), and algorithmic visualizers.",
                    "Safe, exploratory sandbox experimentation using virtual models of physical and digital systems.",
                    "Allows risk-free experimentation with costly or hazardous hardware; makes invisible network packet flows tangible.",
                    "Computer Networks, Digital Electronics, Microprocessors, Cloud Computing, Control Systems",
                    "Medium, High",
                    4.16,
                    0,
                    "Use Cisco Packet Tracer to build virtual enterprise subnets or Wireshark to inspect live 3-way TCP handshakes.",
                    "#0891b2"
                ),
                # 15. Hands-on Laboratory Practice
                (
                    "Hands-on Laboratory Practice",
                    "Dedicated, scheduled programming workstation laboratory sessions with structured coding assignments and instructor supervision.",
                    "Kinesthetic, experiential syntax reinforcement through guided programming exercises and compilation.",
                    "Essential for coding muscle memory, mastering IDE tooling, compiler diagnostics, and version control.",
                    "Programming in C/C++/Java/Python, DBMS SQL labs, Web Development, Full Stack",
                    "Low, Medium, High",
                    4.20,
                    0,
                    "Provide weekly graded lab assignment sheets with automated unit tests for immediate student feedback.",
                    "#059669"
                ),
                # 16. Blended Learning
                (
                    "Blended Learning",
                    "Strategically combines physical face-to-face instruction with online LMS coursework, asynchronous discussion boards, and interactive digital content.",
                    "Hybridized multi-modal delivery optimizing classroom time for synthesis and online time for assimilation.",
                    "Accommodates flexible study schedules, provides persistent digital learning resources, balances structure with autonomy.",
                    "Data Mining, Big Data Analytics, Software Engineering, Machine Learning",
                    "Medium, High",
                    4.05,
                    0,
                    "Deliver theoretical frameworks via LMS modules with embedded quizzes, and utilize face-to-face sessions for live workshops.",
                    "#4f46e5"
                ),
                # 17. Inquiry-Based Learning
                (
                    "Inquiry-Based Learning",
                    "Instruction begins by posing questions, problems, or scenarios rather than simply presenting established facts or smooth path logic.",
                    "Heuristic exploratory learning where students formulate hypotheses, collect data, and synthesize conclusions.",
                    "Cultivates scientific curiosity, research aptitude, and the ability to ask high-value engineering questions.",
                    "Artificial Intelligence, Data Science, Deep Learning, Statistics for Data Science",
                    "High",
                    4.07,
                    0,
                    "Challenge students to investigate why a convolutional neural network fails on adversarial images, guiding them to discoveries.",
                    "#7c3aed"
                ),
                # 18. Lecture-Based Teaching with Live Coding
                (
                    "Lecture-Based Teaching with Live Coding",
                    "The instructor writes and runs software in real-time in front of the class, narrating thoughts, debugging errors as they happen, and demonstrating best practices.",
                    "Cognitive apprenticeship where the expert models professional code construction and debugging heuristics in real-time.",
                    "Demystifies programming mistakes, models real-world troubleshooting, and keeps students riveted to the execution console.",
                    "Python Programming, Java, Web Development, Full Stack Development, DSA",
                    "Low, Medium, High",
                    4.19,
                    0,
                    "Build an application from an empty file; when a syntax error occurs, demonstrate how to read the stack trace to fix it.",
                    "#2563eb"
                ),
                # 19. Technology-Assisted / AI-Assisted Learning
                (
                    "Technology-Assisted / AI-Assisted Learning",
                    "Incorporates modern generative AI coding tools (GitHub Copilot), intelligent tutoring systems, and automated code-grading bots.",
                    "Augmented intelligence pedagogy where AI tools act as personal 24/7 coding tutors and conceptual scaffolding.",
                    "Provides personalized immediate hints, accelerates boilerplate generation, trains students in modern AI-assisted engineering.",
                    "Full Stack Development, Cloud Computing, Data Science, Machine Learning",
                    "Medium, High",
                    4.17,
                    0,
                    "Train students to write robust prompts for AI assistants, and mandate writing unit tests to verify AI-generated functions.",
                    "#4338ca"
                ),
                # 20. Adaptive & Personalized Learning
                (
                    "Adaptive & Personalized Learning",
                    "Pedagogical strategy where instruction, problem difficulty, and learning resources dynamically adjust based on individual learner interest tiers and mastery.",
                    "Dynamic, data-driven differentiation calibrating cognitive load to each student's individual learning state.",
                    "Prevents boredom among high-achievers and prevents cognitive overload and dropout among at-risk learners.",
                    "All Curriculum Subjects, Mathematics for Computing, DSA, Database Systems",
                    "Low, Medium, High",
                    4.22,
                    0,
                    "Use EduPredict's ML interest predictions to branch students into foundational scaffolding or advanced project tracks.",
                    "#b91c1c"
                )
            ]

            cursor.executemany("""
                INSERT INTO teaching_methodologies (
                    name, description, approach, advantages, suitable_subjects,
                    target_interest_level, empirical_rating, is_empirical_evaluated,
                    implementation_suggestions, color
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, methodologies_data)
            conn.commit()
            print(f"[DB] Seeded {len(methodologies_data)} comprehensive teaching methodologies.")

        # Seed System Settings
        cursor.execute("SELECT COUNT(*) FROM system_settings;")
        if cursor.fetchone()[0] == 0:
            settings_data = [
                ("system_name", "EduPredict – Understand Learning. Improve Teaching.", "Official application title"),
                ("allow_faculty_registration", "true", "Whether new faculty members can self-register"),
                ("require_faculty_approval", "true", "Whether faculty registrations require administrator approval"),
                ("default_language", "English", "Default interface and curriculum language"),
                ("ml_model_version", "Random Forest Balanced v2.0 (89.5% Test Accuracy)", "Active recommendation engine model"),
                ("academic_year_active", "2025-2026", "Current academic semester cycle"),
                ("session_timeout_hours", "4", "User session authentication validity period")
            ]
            cursor.executemany("""
                INSERT INTO system_settings (setting_key, setting_value, description)
                VALUES (?, ?, ?)
            """, settings_data)
            conn.commit()
            print(f"[DB] Seeded {len(settings_data)} system settings.")


# ---------------------------------------------------------------------------
# User & Authentication Functions
# ---------------------------------------------------------------------------

def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Lookup user record by normalized lowercase email."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE LOWER(email) = LOWER(?)", (email.strip(),))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_user_by_identifier(identifier: str) -> Optional[Dict[str, Any]]:
    """Lookup user by email, institutional ID, student registration number, or faculty ID."""
    clean_id = identifier.strip()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        # 1. Try email lookup
        cursor.execute("SELECT * FROM users WHERE LOWER(email) = LOWER(?)", (clean_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)

        # 2. Try institutional_id lookup on users table
        cursor.execute("SELECT * FROM users WHERE UPPER(institutional_id) = UPPER(?)", (clean_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)

        # 3. Try student registration number lookup
        cursor.execute("""
            SELECT u.* FROM users u
            JOIN student_profiles sp ON u.id = sp.user_id
            WHERE UPPER(sp.student_reg_no) = UPPER(?)
        """, (clean_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)

        # 4. Try faculty ID lookup
        cursor.execute("""
            SELECT u.* FROM users u
            JOIN faculty_profiles fp ON u.id = fp.user_id
            WHERE UPPER(fp.faculty_id) = UPPER(?)
        """, (clean_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)

        return None


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Lookup user by primary key ID."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def verify_user_credentials(identifier: str, password: str) -> Optional[Dict[str, Any]]:
    """Verify credentials via email or identifier; returns user dict without password_hash if valid."""
    user = get_user_by_identifier(identifier)
    if not user:
        return None
    if check_password_hash(user["password_hash"], password):
        user_info = dict(user)
        user_info.pop("password_hash", None)
        return user_info
    return None


def update_user_password(user_id: int, old_password: str, new_password: str) -> Tuple[bool, str]:
    """Verify current password and update to new securely hashed password."""
    if len(new_password) < 6:
        return False, "New password must be at least 6 characters long."
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        if not row:
            return False, "User account not found."
        if not check_password_hash(row["password_hash"], old_password):
            return False, "Current password does not match our records."
        new_hash = generate_password_hash(new_password, method="pbkdf2:sha256")
        cursor.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user_id))
        conn.commit()
        return True, "Password updated successfully."


def register_student(
    full_name: str,
    reg_no: str,
    email: str,
    password: str,
    course: str,
    year_of_study: str,
    age_group: str = "22-25",
    gender: str = "Male",
    education_level: str = "Postgraduate",
    department: str = "Computer Science & Applications",
    specialization: str = "Computer Applications",
    preferred_language: str = "English"
) -> Tuple[bool, str, Optional[int]]:
    """Register a new student account with rich student profile."""
    clean_email = email.strip().lower()
    clean_reg_no = reg_no.strip().upper()
    clean_name = full_name.strip()

    if not clean_email or not clean_name or not clean_reg_no or not password:
        return False, "All registration fields are required.", None

    if len(password) < 6:
        return False, "Password must be at least 6 characters long.", None

    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Check existing email
        cursor.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(?)", (clean_email,))
        if cursor.fetchone():
            return False, "An account with this email address already exists.", None

        # Check existing registration number
        cursor.execute("SELECT id FROM student_profiles WHERE UPPER(student_reg_no) = UPPER(?)", (clean_reg_no,))
        if cursor.fetchone():
            return False, "A student with this Register Number already exists.", None

        pw_hash = generate_password_hash(password, method="pbkdf2:sha256")

        try:
            cursor.execute("""
                INSERT INTO users (email, password_hash, role, full_name, institutional_id, status)
                VALUES (?, ?, 'STUDENT', ?, ?, 'ACTIVE')
            """, (clean_email, pw_hash, clean_name, clean_reg_no))
            user_id = cursor.lastrowid

            cursor.execute("""
                INSERT INTO student_profiles (
                    user_id, student_reg_no, course, year_of_study, age_group, gender,
                    education_level, department, specialization, preferred_language
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id, clean_reg_no, course.strip(), year_of_study.strip(),
                age_group.strip(), gender.strip(), education_level.strip(),
                department.strip(), specialization.strip(), preferred_language.strip()
            ))

            conn.commit()
            return True, "Student registration successful.", user_id
        except Exception as e:
            conn.rollback()
            return False, f"Registration failed: {str(e)}", None


def create_admin_account(full_name: str, email: str, password: str) -> Tuple[bool, str]:
    """Create a new Administrator account."""
    clean_email = email.strip().lower()
    clean_name = full_name.strip()

    if not clean_email or not clean_name or not password:
        return False, "All admin fields are required."

    if len(password) < 8:
        return False, "Admin password must be at least 8 characters long."

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(?)", (clean_email,))
        if cursor.fetchone():
            return False, "An account with this email address already exists."

        pw_hash = generate_password_hash(password, method="pbkdf2:sha256")
        cursor.execute("""
            INSERT INTO users (email, password_hash, role, full_name, status)
            VALUES (?, ?, 'ADMIN', ?, 'ACTIVE')
        """, (clean_email, pw_hash, clean_name))
        conn.commit()
        return True, "Administrator account created successfully."


# ---------------------------------------------------------------------------
# Student Profile & History Functions
# ---------------------------------------------------------------------------

def get_student_profile(user_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve full student profile combining user credentials and academic details."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.id, u.full_name, u.email, u.institutional_id, u.status, u.created_at,
                   p.student_reg_no, p.course, p.year_of_study, p.age_group, p.gender,
                   p.education_level, p.department, p.specialization, p.preferred_language
            FROM users u
            JOIN student_profiles p ON u.id = p.user_id
            WHERE u.id = ?
        """, (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def update_student_profile(
    user_id: int,
    course: str,
    year_of_study: str,
    education_level: str,
    department: str,
    specialization: str,
    preferred_language: str,
    age_group: str = "22-25",
    gender: str = "Male"
) -> bool:
    """Update student academic profile details."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE student_profiles
            SET course = ?, year_of_study = ?, education_level = ?,
                department = ?, specialization = ?, preferred_language = ?,
                age_group = ?, gender = ?
            WHERE user_id = ?
        """, (
            course.strip(), year_of_study.strip(), education_level.strip(),
            department.strip(), specialization.strip(), preferred_language.strip(),
            age_group.strip(), gender.strip(), user_id
        ))
        conn.commit()
        return cursor.rowcount > 0


def save_prediction(
    user_id: Optional[int],
    student_name: str,
    subject: str,
    prior_marks: float,
    study_hours: float,
    attendance: float,
    predicted_interest: str,
    confidence: float,
    primary_methodology: str,
    secondary_methodology: str,
    effectiveness_score: float,
    education_level: Optional[str] = None,
    course: Optional[str] = None,
    department: Optional[str] = None,
    preferred_language: str = "English",
    quiz_participation: float = 80.0,
    assignment_completion: float = 85.0,
    lms_hours: float = 6.0,
    feedback_score: float = 4.0,
    current_methodology: str = "Chalk and Talk"
) -> int:
    """Save an interest prediction and pedagogical recommendation to database."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO prediction_history (
                user_id, student_name, subject, prior_marks, study_hours,
                attendance, predicted_interest, confidence,
                primary_methodology, secondary_methodology, effectiveness_score,
                education_level, course, department, preferred_language,
                quiz_participation, assignment_completion, lms_hours, feedback_score,
                current_methodology
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id, student_name, subject, prior_marks, study_hours,
            attendance, predicted_interest, confidence,
            primary_methodology, secondary_methodology, effectiveness_score,
            education_level, course, department, preferred_language,
            quiz_participation, assignment_completion, lms_hours, feedback_score,
            current_methodology
        ))
        conn.commit()
        return cursor.lastrowid


def get_user_prediction_history(user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
    """Fetch personal prediction history for a specific logged-in student."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM prediction_history
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        """, (user_id, limit))
        return [dict(row) for row in cursor.fetchall()]


# ---------------------------------------------------------------------------
# Faculty Management & Profile Functions
# ---------------------------------------------------------------------------

def get_all_faculty() -> List[Dict[str, Any]]:
    """Fetch list of all faculty members with profile details and status."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.id, u.full_name, u.email, u.institutional_id, u.status, u.created_at,
                   fp.faculty_id, fp.department, fp.designation, fp.assigned_subjects,
                   fp.specialization, fp.assigned_courses, fp.teaching_methodologies_used
            FROM users u
            JOIN faculty_profiles fp ON u.id = fp.user_id
            WHERE u.role = 'FACULTY'
            ORDER BY u.created_at DESC
        """)
        return [dict(row) for row in cursor.fetchall()]


def get_pending_faculty() -> List[Dict[str, Any]]:
    """Fetch list of faculty members awaiting admin approval."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.id, u.full_name, u.email, u.institutional_id, u.status, u.created_at,
                   fp.faculty_id, fp.department, fp.designation, fp.assigned_subjects,
                   fp.specialization
            FROM users u
            JOIN faculty_profiles fp ON u.id = fp.user_id
            WHERE u.role = 'FACULTY' AND u.status = 'PENDING_APPROVAL'
            ORDER BY u.created_at DESC
        """)
        return [dict(row) for row in cursor.fetchall()]


def get_faculty_profile(user_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve full faculty profile combining user credentials and academic details."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.id, u.full_name, u.email, u.institutional_id, u.status, u.created_at,
                   fp.faculty_id, fp.department, fp.designation, fp.assigned_subjects,
                   fp.specialization, fp.assigned_courses, fp.teaching_methodologies_used
            FROM users u
            JOIN faculty_profiles fp ON u.id = fp.user_id
            WHERE u.id = ? AND u.role = 'FACULTY'
        """, (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def register_faculty(
    full_name: str,
    email: str,
    password: str,
    faculty_id: str,
    department: str = "Computer Science & Applications",
    designation: str = "Assistant Professor",
    assigned_subjects: str = "Database Management Systems (DBMS), Data Structures & Algorithms",
    specialization: str = "Data Engineering & Machine Learning",
    assigned_courses: str = "MCA, BCA, B.Tech CSE",
    teaching_methodologies_used: str = "Chalk and Talk, Project-Based Learning, Interactive Quizzes",
    status: str = "PENDING_APPROVAL"
) -> Tuple[bool, str, Optional[int]]:
    """Register or create a new Faculty account with profile details.
    
    Status can be 'ACTIVE' (when created by admin) or 'PENDING_APPROVAL' (if self-registered).
    """
    clean_email = email.strip().lower()
    clean_name = full_name.strip()
    clean_fac_id = faculty_id.strip().upper()

    if not clean_email or not clean_name or not clean_fac_id or not password:
        return False, "All faculty fields are required.", None

    if len(password) < 6:
        return False, "Password must be at least 6 characters long.", None

    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Check existing email
        cursor.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(?)", (clean_email,))
        if cursor.fetchone():
            return False, "An account with this email address already exists.", None

        # Check existing faculty ID
        cursor.execute("SELECT id FROM faculty_profiles WHERE UPPER(faculty_id) = UPPER(?)", (clean_fac_id,))
        if cursor.fetchone():
            return False, "A faculty member with this ID already exists.", None

        pw_hash = generate_password_hash(password, method="pbkdf2:sha256")
        try:
            cursor.execute("""
                INSERT INTO users (email, password_hash, role, full_name, institutional_id, status)
                VALUES (?, ?, 'FACULTY', ?, ?, ?)
            """, (clean_email, pw_hash, clean_name, clean_fac_id, status))
            user_id = cursor.lastrowid

            cursor.execute("""
                INSERT INTO faculty_profiles (
                    user_id, faculty_id, department, designation, assigned_subjects,
                    specialization, assigned_courses, teaching_methodologies_used
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id, clean_fac_id, department.strip(), designation.strip(),
                assigned_subjects.strip(), specialization.strip(), assigned_courses.strip(),
                teaching_methodologies_used.strip()
            ))

            conn.commit()
            return True, "Faculty account created successfully.", user_id
        except Exception as e:
            conn.rollback()
            return False, f"Faculty creation failed: {str(e)}", None


def update_faculty_status(user_id: int, status: str) -> bool:
    """Update status of a faculty member ('ACTIVE', 'PENDING_APPROVAL', 'DEACTIVATED')."""
    if status not in ("ACTIVE", "PENDING_APPROVAL", "DEACTIVATED"):
        return False
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET status = ? WHERE id = ? AND role = 'FACULTY'", (status, user_id))
        conn.commit()
        return cursor.rowcount > 0


def approve_faculty(user_id: int) -> bool:
    """Approve a pending faculty account by setting status to 'ACTIVE'."""
    return update_faculty_status(user_id, "ACTIVE")


def reject_faculty(user_id: int) -> bool:
    """Reject and deactivate a pending faculty account."""
    return update_faculty_status(user_id, "DEACTIVATED")


def update_faculty_profile(
    user_id: int,
    department: str,
    designation: str,
    assigned_subjects: str,
    specialization: str,
    assigned_courses: str,
    teaching_methodologies_used: str
) -> bool:
    """Update all profile parameters of a faculty member."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE faculty_profiles
            SET department = ?, designation = ?, assigned_subjects = ?,
                specialization = ?, assigned_courses = ?, teaching_methodologies_used = ?
            WHERE user_id = ?
        """, (
            department.strip(), designation.strip(), assigned_subjects.strip(),
            specialization.strip(), assigned_courses.strip(), teaching_methodologies_used.strip(),
            user_id
        ))
        conn.commit()
        return cursor.rowcount > 0


def update_faculty_details(user_id: int, department: str, designation: str, assigned_subjects: str) -> bool:
    """Compatibility alias for updating faculty academic details."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE faculty_profiles
            SET department = ?, designation = ?, assigned_subjects = ?
            WHERE user_id = ?
        """, (department.strip(), designation.strip(), assigned_subjects.strip(), user_id))
        conn.commit()
        return cursor.rowcount > 0


def delete_faculty_user(user_id: int) -> bool:
    """Delete a faculty account and its associated profile."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM users WHERE id = ? AND role = 'FACULTY'", (user_id,))
        conn.commit()
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Admin Management & Metrics Functions
# ---------------------------------------------------------------------------

def get_all_registered_students() -> List[Dict[str, Any]]:
    """Fetch complete list of all registered students with profile, status, and prediction counts."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.id, u.full_name, u.email, u.status, u.created_at,
                   p.student_reg_no, p.course, p.year_of_study, p.age_group, p.gender,
                   p.education_level, p.department, p.specialization, p.preferred_language,
                   COUNT(h.id) AS total_predictions
            FROM users u
            JOIN student_profiles p ON u.id = p.user_id
            LEFT JOIN prediction_history h ON u.id = h.user_id
            WHERE u.role = 'STUDENT'
            GROUP BY u.id
            ORDER BY u.created_at DESC
        """)
        return [dict(row) for row in cursor.fetchall()]


def get_all_admins() -> List[Dict[str, Any]]:
    """Fetch list of all system administrators."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, full_name, email, role, status, created_at
            FROM users
            WHERE role = 'ADMIN'
            ORDER BY created_at ASC
        """)
        return [dict(row) for row in cursor.fetchall()]


def update_user_status(user_id: int, status: str) -> bool:
    """Update status of any user ('ACTIVE', 'PENDING_APPROVAL', 'DEACTIVATED')."""
    if status not in ("ACTIVE", "PENDING_APPROVAL", "DEACTIVATED"):
        return False
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET status = ? WHERE id = ?", (status, user_id))
        conn.commit()
        return cursor.rowcount > 0


def delete_student_user(user_id: int) -> bool:
    """Delete a student account and its associated profile."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM users WHERE id = ? AND role = 'STUDENT'", (user_id,))
        conn.commit()
        return cursor.rowcount > 0


def get_all_prediction_records() -> List[Dict[str, Any]]:
    """Fetch complete prediction audit trail across all students for CSV export."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT h.id, h.student_name, u.email as student_email, h.subject,
                   h.prior_marks, h.study_hours, h.attendance,
                   h.predicted_interest, h.confidence,
                   h.primary_methodology, h.secondary_methodology,
                   h.effectiveness_score, h.education_level, h.course, h.department,
                   h.preferred_language, h.quiz_participation, h.assignment_completion,
                   h.lms_hours, h.feedback_score, h.current_methodology, h.created_at
            FROM prediction_history h
            LEFT JOIN users u ON h.user_id = u.id
            ORDER BY h.created_at DESC
        """)
        return [dict(row) for row in cursor.fetchall()]


def get_admin_dashboard_metrics() -> Dict[str, Any]:
    """Compute aggregate project statistics for the Admin Dashboard."""
    with get_db_connection() as conn:
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'STUDENT'")
        total_students = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'FACULTY'")
        total_faculty = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'FACULTY' AND status = 'PENDING_APPROVAL'")
        pending_faculty = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'ADMIN'")
        total_admins = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM courses")
        total_courses = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM subjects")
        total_subjects = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM teaching_methodologies")
        total_methodologies = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM prediction_history")
        total_predictions = cursor.fetchone()[0]

        # Recent 10 predictions across the entire system
        cursor.execute("""
            SELECT h.*, u.email as student_email
            FROM prediction_history h
            LEFT JOIN users u ON h.user_id = u.id
            ORDER BY h.created_at DESC
            LIMIT 10
        """)
        recent_predictions = [dict(row) for row in cursor.fetchall()]

        # Interest tier distribution across predictions
        cursor.execute("""
            SELECT predicted_interest, COUNT(*) as count
            FROM prediction_history
            GROUP BY predicted_interest
        """)
        tier_counts = {"High": 0, "Medium": 0, "Low": 0}
        for row in cursor.fetchall():
            tier_counts[row["predicted_interest"]] = row["count"]

        return {
            "total_students": total_students,
            "total_faculty": total_faculty,
            "pending_faculty": pending_faculty,
            "total_admins": total_admins,
            "total_courses": total_courses,
            "total_subjects": total_subjects,
            "total_methodologies": total_methodologies,
            "total_predictions": total_predictions,
            "recent_predictions": recent_predictions,
            "tier_counts": tier_counts
        }


# ---------------------------------------------------------------------------
# Master Courses Management Functions
# ---------------------------------------------------------------------------

def get_all_courses() -> List[Dict[str, Any]]:
    """Fetch all courses organized by category and degree level."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM courses ORDER BY category ASC, name ASC")
        return [dict(row) for row in cursor.fetchall()]


def get_courses_by_category(category: str) -> List[Dict[str, Any]]:
    """Fetch courses filtered by category (Engineering, Computer Applications, Other)."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM courses WHERE category = ? ORDER BY name ASC", (category,))
        return [dict(row) for row in cursor.fetchall()]


def get_course_by_id(course_id: int) -> Optional[Dict[str, Any]]:
    """Fetch course details by primary key ID."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM courses WHERE id = ?", (course_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def add_course(name: str, code: str, category: str, degree_level: str, department: str, duration_years: int = 4) -> Tuple[bool, str, Optional[int]]:
    """Add a new educational course."""
    clean_code = code.strip().upper()
    clean_name = name.strip()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM courses WHERE UPPER(code) = UPPER(?)", (clean_code,))
        if cursor.fetchone():
            return False, f"Course code '{clean_code}' already exists.", None
        try:
            cursor.execute("""
                INSERT INTO courses (name, code, category, degree_level, department, duration_years)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (clean_name, clean_code, category, degree_level, department, duration_years))
            conn.commit()
            return True, "Course added successfully.", cursor.lastrowid
        except Exception as e:
            conn.rollback()
            return False, str(e), None


def update_course(course_id: int, name: str, code: str, category: str, degree_level: str, department: str, duration_years: int = 4) -> Tuple[bool, str]:
    """Update details of an existing course."""
    clean_code = code.strip().upper()
    clean_name = name.strip()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM courses WHERE UPPER(code) = UPPER(?) AND id != ?", (clean_code, course_id))
        if cursor.fetchone():
            return False, f"Course code '{clean_code}' is already used by another course."
        try:
            cursor.execute("""
                UPDATE courses
                SET name = ?, code = ?, category = ?, degree_level = ?, department = ?, duration_years = ?
                WHERE id = ?
            """, (clean_name, clean_code, category, degree_level, department, duration_years, course_id))
            conn.commit()
            return True, "Course updated successfully."
        except Exception as e:
            conn.rollback()
            return False, str(e)


def delete_course(course_id: int) -> bool:
    """Delete a course record."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM courses WHERE id = ?", (course_id,))
        conn.commit()
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Master Subjects Management Functions (31+ Subjects)
# ---------------------------------------------------------------------------

def get_all_subjects() -> List[Dict[str, Any]]:
    """Fetch all curriculum subjects."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM subjects ORDER BY department ASC, name ASC")
        return [dict(row) for row in cursor.fetchall()]


def get_subject_names() -> List[str]:
    """Return a flat list of all subject names."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM subjects ORDER BY name ASC")
        return [row[0] for row in cursor.fetchall()]


def get_subject_by_id(subject_id: int) -> Optional[Dict[str, Any]]:
    """Fetch subject details by ID."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM subjects WHERE id = ?", (subject_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def add_subject(name: str, code: str, department: str, category: str = "Computer Science", semester: str = "Semester 1") -> Tuple[bool, str, Optional[int]]:
    """Add a new curriculum subject."""
    clean_code = code.strip().upper()
    clean_name = name.strip()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM subjects WHERE UPPER(code) = UPPER(?)", (clean_code,))
        if cursor.fetchone():
            return False, f"Subject code '{clean_code}' already exists.", None
        try:
            cursor.execute("""
                INSERT INTO subjects (name, code, department, category, semester)
                VALUES (?, ?, ?, ?, ?)
            """, (clean_name, clean_code, department.strip(), category.strip(), semester.strip()))
            conn.commit()
            return True, "Subject added successfully.", cursor.lastrowid
        except Exception as e:
            conn.rollback()
            return False, str(e), None


def update_subject(subject_id: int, name: str, code: str, department: str, category: str, semester: str) -> Tuple[bool, str]:
    """Update details of an existing subject."""
    clean_code = code.strip().upper()
    clean_name = name.strip()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM subjects WHERE UPPER(code) = UPPER(?) AND id != ?", (clean_code, subject_id))
        if cursor.fetchone():
            return False, f"Subject code '{clean_code}' is already used by another subject."
        try:
            cursor.execute("""
                UPDATE subjects
                SET name = ?, code = ?, department = ?, category = ?, semester = ?
                WHERE id = ?
            """, (clean_name, clean_code, department.strip(), category.strip(), semester.strip(), subject_id))
            conn.commit()
            return True, "Subject updated successfully."
        except Exception as e:
            conn.rollback()
            return False, str(e)


def delete_subject(subject_id: int) -> bool:
    """Delete a subject record."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM subjects WHERE id = ?", (subject_id,))
        conn.commit()
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Master Teaching Methodologies Management (20 Methodologies)
# ---------------------------------------------------------------------------

def get_all_methodologies() -> List[Dict[str, Any]]:
    """Fetch all 20 teaching methodologies with full metadata."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM teaching_methodologies
            ORDER BY is_empirical_evaluated DESC, empirical_rating DESC, name ASC
        """)
        return [dict(row) for row in cursor.fetchall()]


def get_methodology_by_id(methodology_id: int) -> Optional[Dict[str, Any]]:
    """Fetch single methodology details by ID."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM teaching_methodologies WHERE id = ?", (methodology_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def add_methodology(
    name: str,
    description: str,
    approach: str,
    advantages: str,
    suitable_subjects: str,
    target_interest_level: str,
    empirical_rating: float = 4.00,
    is_empirical_evaluated: int = 0,
    implementation_suggestions: str = "",
    color: str = "#1e40af"
) -> Tuple[bool, str, Optional[int]]:
    """Add a new teaching methodology."""
    clean_name = name.strip()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM teaching_methodologies WHERE LOWER(name) = LOWER(?)", (clean_name,))
        if cursor.fetchone():
            return False, f"Methodology '{clean_name}' already exists.", None
        try:
            cursor.execute("""
                INSERT INTO teaching_methodologies (
                    name, description, approach, advantages, suitable_subjects,
                    target_interest_level, empirical_rating, is_empirical_evaluated,
                    implementation_suggestions, color
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                clean_name, description.strip(), approach.strip(), advantages.strip(),
                suitable_subjects.strip(), target_interest_level.strip(),
                empirical_rating, is_empirical_evaluated, implementation_suggestions.strip(),
                color.strip()
            ))
            conn.commit()
            return True, "Methodology added successfully.", cursor.lastrowid
        except Exception as e:
            conn.rollback()
            return False, str(e), None


def update_methodology(
    methodology_id: int,
    name: str,
    description: str,
    approach: str,
    advantages: str,
    suitable_subjects: str,
    target_interest_level: str,
    empirical_rating: float,
    is_empirical_evaluated: int,
    implementation_suggestions: str,
    color: str
) -> Tuple[bool, str]:
    """Update details of a teaching methodology."""
    clean_name = name.strip()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM teaching_methodologies WHERE LOWER(name) = LOWER(?) AND id != ?", (clean_name, methodology_id))
        if cursor.fetchone():
            return False, f"Methodology name '{clean_name}' already exists."
        try:
            cursor.execute("""
                UPDATE teaching_methodologies
                SET name = ?, description = ?, approach = ?, advantages = ?,
                    suitable_subjects = ?, target_interest_level = ?, empirical_rating = ?,
                    is_empirical_evaluated = ?, implementation_suggestions = ?, color = ?
                WHERE id = ?
            """, (
                clean_name, description.strip(), approach.strip(), advantages.strip(),
                suitable_subjects.strip(), target_interest_level.strip(),
                empirical_rating, is_empirical_evaluated, implementation_suggestions.strip(),
                color.strip(), methodology_id
            ))
            conn.commit()
            return True, "Methodology updated successfully."
        except Exception as e:
            conn.rollback()
            return False, str(e)


def delete_methodology(methodology_id: int) -> bool:
    """Delete a teaching methodology record."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM teaching_methodologies WHERE id = ?", (methodology_id,))
        conn.commit()
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Master System Settings Functions
# ---------------------------------------------------------------------------

def get_system_settings() -> Dict[str, str]:
    """Fetch all key-value system settings as a dictionary."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT setting_key, setting_value FROM system_settings")
        return {row["setting_key"]: row["setting_value"] for row in cursor.fetchall()}


def update_system_setting(setting_key: str, setting_value: str) -> bool:
    """Insert or update a system setting value."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO system_settings (setting_key, setting_value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(setting_key) DO UPDATE SET
                setting_value = excluded.setting_value,
                updated_at = CURRENT_TIMESTAMP
        """, (setting_key, setting_value))
        conn.commit()
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Faculty Pedagogical Analytics Function
# ---------------------------------------------------------------------------

def get_faculty_cohort_analytics(subject: Optional[str] = None) -> Dict[str, Any]:
    """Generate authorized, aggregated subject analytics for the Faculty Dashboard.
    
    Synthesizes the 1,000-student processed dataset and active prediction audit trail.
    Strictly aggregates data: zero individual student passwords or private details exposed.
    """
    import pandas as pd
    from src.recommendation import EMPIRICAL_RATINGS_MATRIX, METHODOLOGIES, METHODOLOGY_COLORS, SUBJECTS

    default_subject = SUBJECTS[0]
    active_subject = subject if subject in SUBJECTS else default_subject

    dataset_path = BASE_DIR / "data" / "processed" / "cleaned_student_learning_dataset.csv"

    # Default fallback data structure
    analytics = {
        "subject": active_subject,
        "all_subjects": SUBJECTS,
        "cohort_size": 1000,
        "interest_distribution": {"High": 380, "Medium": 440, "Low": 180},
        "interest_percentages": {"High": 38.0, "Medium": 44.0, "Low": 18.0},
        "methodology_ratings": {},
        "top_methodology": "Chalk and Talk",
        "top_rating": 4.01,
        "avg_attendance": 84.7,
        "avg_study_hours": 8.6,
        "avg_prior_score": 78.4,
        "study_preferences": [],
        "pedagogical_guidance": ""
    }

    if dataset_path.exists():
        try:
            df = pd.read_csv(dataset_path)
            target_col = f"{active_subject} - Interest_Target_3Class"
            pref_col = f"{active_subject} - Preferred Study Way"

            if target_col in df.columns:
                counts = df[target_col].value_counts().to_dict()
                total = len(df)
                high_cnt = int(counts.get("High", 0))
                med_cnt = int(counts.get("Medium", 0))
                low_cnt = int(counts.get("Low", 0))

                analytics["cohort_size"] = total
                analytics["interest_distribution"] = {"High": high_cnt, "Medium": med_cnt, "Low": low_cnt}
                analytics["interest_percentages"] = {
                    "High": round((high_cnt / total) * 100, 1),
                    "Medium": round((med_cnt / total) * 100, 1),
                    "Low": round((low_cnt / total) * 100, 1)
                }

            if "Attendance_Percentage" in df.columns:
                analytics["avg_attendance"] = round(float(df["Attendance_Percentage"].mean()), 1)
            if "Weekly_Study_Hours" in df.columns:
                analytics["avg_study_hours"] = round(float(df["Weekly_Study_Hours"].mean()), 1)
            if "Prior_Academic_Score" in df.columns:
                analytics["avg_prior_score"] = round(float(df["Prior_Academic_Score"].mean()), 1)

            if pref_col in df.columns:
                prefs = df[pref_col].value_counts().head(5).to_dict()
                analytics["study_preferences"] = [{"method": k, "count": int(v), "pct": round(v / len(df) * 100, 1)} for k, v in prefs.items()]
        except Exception as e:
            print(f"Warning: Failed to compute dataset analytics: {e}")

    # Empirical ratings for active subject
    subj_ratings = EMPIRICAL_RATINGS_MATRIX.get(active_subject, {})
    formatted_ratings = []
    top_m = None
    top_r = -1.0

    for m in METHODOLOGIES:
        rating = subj_ratings.get(m, 3.95)
        if rating > top_r:
            top_r = rating
            top_m = m
        formatted_ratings.append({
            "name": m,
            "rating": rating,
            "color": METHODOLOGY_COLORS.get(m, "#4361ee"),
            "share": f"{round((rating / 5.0) * 100, 1)}%"
        })

    # Sort descending by rating
    formatted_ratings.sort(key=lambda x: x["rating"], reverse=True)
    analytics["methodology_ratings"] = formatted_ratings
    analytics["top_methodology"] = top_m or "Chalk and Talk"
    analytics["top_rating"] = top_r

    # Faculty Actionable Pedagogical Guidance based on empirically highest methodology
    if top_m == "Flipped Classroom":
        analytics["pedagogical_guidance"] = (
            f"For {active_subject}, empirical student evaluations rank Flipped Classroom highest ({top_r}/5.0). "
            "Recommendation: Assign 15-minute concept walkthroughs pre-class, and dedicate lecture hours to active schema derivations, "
            "collaborative query optimization, and hands-on lab exercises."
        )
    elif top_m == "Project-Based Learning":
        analytics["pedagogical_guidance"] = (
            f"For {active_subject}, empirical analysis highlights Project-Based Learning as most effective ({top_r}/5.0). "
            "Recommendation: Pair theoretical algorithmic lectures with weekly terminal scripting, GitHub code reviews, "
            "and mini-implementation checkpoints to maximize cognitive retention."
        )
    elif top_m == "Interactive Quiz":
        analytics["pedagogical_guidance"] = (
            f"For {active_subject}, Interactive Quizzes achieve top engagement ({top_r}/5.0). "
            "Recommendation: Introduce 5-minute formative checkpoint diagnostic quizzes at mid-lecture to catch syntax misconceptions "
            "and reinforce object-oriented paradigms."
        )
    else:
        analytics["pedagogical_guidance"] = (
            f"For {active_subject}, {top_m} proves most effective ({top_r}/5.0). "
            "Recommendation: Maintain structured whiteboard dry-running and step-by-step problem proofs. "
            "Supplement with visual diagrams to elevate at-risk students into the Medium and High interest brackets."
        )

    return analytics


# ---------------------------------------------------------------------------
# Faculty Class & Subject Management CRUD Helpers
# ---------------------------------------------------------------------------

def create_faculty_class(
    faculty_user_id: int,
    academic_year: str,
    department: str,
    course: str,
    semester: str,
    subject_name: str,
    section: str,
    total_students: int = 0
) -> int:
    """Create a new class offering assigned to a specific faculty member."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO classes (faculty_user_id, academic_year, department, course, semester, subject_name, section, total_students)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (faculty_user_id, academic_year, department, course, semester, subject_name, section, total_students))
        conn.commit()
        return cursor.lastrowid


def get_faculty_classes(faculty_user_id: int) -> List[Dict[str, Any]]:
    """Retrieve all classes managed by a faculty member, including student counts."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT c.*, 
                   COUNT(s.id) as actual_students,
                   SUM(CASE WHEN s.predicted_interest = 'High' THEN 1 ELSE 0 END) as high_interest_count,
                   SUM(CASE WHEN s.predicted_interest = 'Medium' THEN 1 ELSE 0 END) as medium_interest_count,
                   SUM(CASE WHEN s.predicted_interest = 'Low' THEN 1 ELSE 0 END) as low_interest_count
            FROM classes c
            LEFT JOIN classroom_students s ON c.id = s.class_id
            WHERE c.faculty_user_id = ?
            GROUP BY c.id
            ORDER BY c.created_at DESC
        """, (faculty_user_id,))
        return [dict(row) for row in cursor.fetchall()]


def get_class_by_id(class_id: int, faculty_user_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Retrieve class details by ID with optional faculty ownership check."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        if faculty_user_id:
            cursor.execute("SELECT * FROM classes WHERE id = ? AND faculty_user_id = ?", (class_id, faculty_user_id))
        else:
            cursor.execute("SELECT * FROM classes WHERE id = ?", (class_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def delete_faculty_class(class_id: int, faculty_user_id: int) -> bool:
    """Delete a class and cascade its enrolled classroom students."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM classes WHERE id = ? AND faculty_user_id = ?", (class_id, faculty_user_id))
        conn.commit()
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Classroom Student Data Entry & Management CRUD Helpers
# ---------------------------------------------------------------------------

def add_or_update_classroom_student(
    class_id: int,
    faculty_user_id: int,
    student_id: str,
    student_name: str,
    current_methodology: str,
    attendance: float,
    quiz_participation: float,
    assignment_completion: float,
    lms_hours: float,
    feedback_score: float,
    predicted_interest: Optional[str] = None,
    confidence: Optional[float] = None,
    recommended_methodology: Optional[str] = None,
    recommendation_reason: Optional[str] = None
) -> Tuple[bool, str]:
    """Insert or update a student record in a class offering with validation."""
    if not (0 <= attendance <= 100):
        return False, "Attendance must be between 0 and 100%."
    if not (0 <= quiz_participation <= 100):
        return False, "Quiz participation must be between 0 and 100%."
    if not (0 <= assignment_completion <= 100):
        return False, "Assignment completion must be between 0 and 100%."
    if not (1.0 <= feedback_score <= 5.0):
        return False, "Feedback score must be between 1.0 and 5.0."
    if lms_hours < 0:
        return False, "LMS study hours must be non-negative."

    with get_db_connection() as conn:
        cursor = conn.cursor()
        # Verify class ownership
        cursor.execute("SELECT id FROM classes WHERE id = ? AND faculty_user_id = ?", (class_id, faculty_user_id))
        if not cursor.fetchone():
            return False, "Class offering not found or unauthorized access."

        # Insert or Replace
        cursor.execute("""
            INSERT INTO classroom_students (
                class_id, faculty_user_id, student_id, student_name, current_methodology,
                attendance, quiz_participation, assignment_completion, lms_hours, feedback_score,
                predicted_interest, confidence, recommended_methodology, recommendation_reason,
                prediction_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(class_id, student_id) DO UPDATE SET
                student_name = excluded.student_name,
                current_methodology = excluded.current_methodology,
                attendance = excluded.attendance,
                quiz_participation = excluded.quiz_participation,
                assignment_completion = excluded.assignment_completion,
                lms_hours = excluded.lms_hours,
                feedback_score = excluded.feedback_score,
                predicted_interest = COALESCE(excluded.predicted_interest, classroom_students.predicted_interest),
                confidence = COALESCE(excluded.confidence, classroom_students.confidence),
                recommended_methodology = COALESCE(excluded.recommended_methodology, classroom_students.recommended_methodology),
                recommendation_reason = COALESCE(excluded.recommendation_reason, classroom_students.recommendation_reason),
                prediction_date = CASE WHEN excluded.predicted_interest IS NOT NULL THEN CURRENT_TIMESTAMP ELSE classroom_students.prediction_date END
        """, (
            class_id, faculty_user_id, student_id.strip(), student_name.strip(), current_methodology,
            attendance, quiz_participation, assignment_completion, lms_hours, feedback_score,
            predicted_interest, confidence, recommended_methodology, recommendation_reason
        ))

        # Update total count in classes table
        cursor.execute("UPDATE classes SET total_students = (SELECT COUNT(*) FROM classroom_students WHERE class_id = ?) WHERE id = ?", (class_id, class_id))
        conn.commit()
        return True, "Student record successfully saved."


def get_students_by_class(class_id: int, faculty_user_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Retrieve all students enrolled in a specific class."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        if faculty_user_id:
            cursor.execute("SELECT * FROM classroom_students WHERE class_id = ? AND faculty_user_id = ? ORDER BY student_id ASC", (class_id, faculty_user_id))
        else:
            cursor.execute("SELECT * FROM classroom_students WHERE class_id = ? ORDER BY student_id ASC", (class_id,))
        return [dict(row) for row in cursor.fetchall()]


def get_student_by_db_id(student_db_id: int, faculty_user_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Retrieve a single classroom student record by row id."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        if faculty_user_id:
            cursor.execute("SELECT s.*, c.subject_name, c.course, c.semester, c.section FROM classroom_students s JOIN classes c ON s.class_id = c.id WHERE s.id = ? AND s.faculty_user_id = ?", (student_db_id, faculty_user_id))
        else:
            cursor.execute("SELECT s.*, c.subject_name, c.course, c.semester, c.section FROM classroom_students s JOIN classes c ON s.class_id = c.id WHERE s.id = ?", (student_db_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def delete_classroom_student(student_db_id: int, faculty_user_id: int) -> bool:
    """Delete a student record from classroom data."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT class_id FROM classroom_students WHERE id = ? AND faculty_user_id = ?", (student_db_id, faculty_user_id))
        row = cursor.fetchone()
        if not row:
            return False
        class_id = row["class_id"]
        cursor.execute("DELETE FROM classroom_students WHERE id = ? AND faculty_user_id = ?", (student_db_id, faculty_user_id))
        cursor.execute("UPDATE classes SET total_students = (SELECT COUNT(*) FROM classroom_students WHERE class_id = ?) WHERE id = ?", (class_id, class_id))
        conn.commit()
        return True


def filter_faculty_students(
    faculty_user_id: int,
    course: Optional[str] = None,
    semester: Optional[str] = None,
    subject: Optional[str] = None,
    section: Optional[str] = None,
    search: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Filter faculty's student records across all classes with search and criteria."""
    query = """
        SELECT s.*, c.academic_year, c.department, c.course, c.semester, c.subject_name, c.section
        FROM classroom_students s
        JOIN classes c ON s.class_id = c.id
        WHERE s.faculty_user_id = ?
    """
    params: List[Any] = [faculty_user_id]

    if course and course.strip():
        query += " AND c.course = ?"
        params.append(course.strip())
    if semester and semester.strip():
        query += " AND c.semester = ?"
        params.append(semester.strip())
    if subject and subject.strip():
        query += " AND c.subject_name = ?"
        params.append(subject.strip())
    if section and section.strip():
        query += " AND c.section = ?"
        params.append(section.strip())
    if search and search.strip():
        s_term = f"%{search.strip()}%"
        query += " AND (s.student_id LIKE ? OR s.student_name LIKE ?)"
        params.extend([s_term, s_term])

    query += " ORDER BY c.subject_name ASC, s.student_id ASC"

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]


def save_student_prediction_result(
    student_db_id: int,
    predicted_interest: str,
    confidence: float,
    recommended_methodology: str,
    recommendation_reason: str
) -> bool:
    """Save Random Forest prediction and recommended methodology to a student record."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE classroom_students
            SET predicted_interest = ?,
                confidence = ?,
                recommended_methodology = ?,
                recommendation_reason = ?,
                prediction_date = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (predicted_interest, confidence, recommended_methodology, recommendation_reason, student_db_id))
        conn.commit()
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Faculty Bulk Dataset Uploads History CRUD Helpers
# ---------------------------------------------------------------------------

def record_dataset_upload(
    faculty_user_id: int,
    class_id: Optional[int],
    filename: str,
    file_format: str,
    total_records: int,
    valid_records: int,
    invalid_records: int,
    missing_values: int,
    duplicate_records: int,
    status: str,
    upload_summary: str
) -> int:
    """Audit bulk dataset upload results."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO dataset_uploads (
                faculty_user_id, class_id, filename, file_format, total_records,
                valid_records, invalid_records, missing_values, duplicate_records,
                status, upload_summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            faculty_user_id, class_id, filename, file_format, total_records,
            valid_records, invalid_records, missing_values, duplicate_records,
            status, upload_summary
        ))
        conn.commit()
        return cursor.lastrowid


def get_faculty_upload_history(faculty_user_id: int) -> List[Dict[str, Any]]:
    """Retrieve audit history of dataset uploads by faculty."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.*, c.subject_name, c.course, c.section
            FROM dataset_uploads u
            LEFT JOIN classes c ON u.class_id = c.id
            WHERE u.faculty_user_id = ?
            ORDER BY u.created_at DESC
        """, (faculty_user_id,))
        return [dict(row) for row in cursor.fetchall()]


# ---------------------------------------------------------------------------
# Faculty Overall Dashboard Metrics
# ---------------------------------------------------------------------------

def get_faculty_overall_metrics(faculty_user_id: int) -> Dict[str, Any]:
    """Retrieve real aggregated stats for Faculty Dashboard Module 1."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        # Classes & distinct subjects
        cursor.execute("""
            SELECT COUNT(*) as total_classes,
                   COUNT(DISTINCT subject_name) as total_subjects
            FROM classes
            WHERE faculty_user_id = ?
        """, (faculty_user_id,))
        cls_row = cursor.fetchone()

        # Student records & predicted interest distribution
        cursor.execute("""
            SELECT COUNT(*) as total_students,
                   SUM(CASE WHEN predicted_interest = 'High' THEN 1 ELSE 0 END) as high_interest,
                   SUM(CASE WHEN predicted_interest = 'Medium' THEN 1 ELSE 0 END) as medium_interest,
                   SUM(CASE WHEN predicted_interest = 'Low' THEN 1 ELSE 0 END) as low_interest,
                   AVG(attendance) as avg_attendance,
                   AVG(quiz_participation) as avg_quiz,
                   AVG(assignment_completion) as avg_assignment,
                   AVG(lms_hours) as avg_lms,
                   AVG(feedback_score) as avg_feedback
            FROM classroom_students
            WHERE faculty_user_id = ?
        """, (faculty_user_id,))
        stu_row = cursor.fetchone()

        # Recent activities (recent predictions or student enrollments)
        cursor.execute("""
            SELECT s.student_id, s.student_name, c.subject_name, s.predicted_interest, s.confidence, s.prediction_date
            FROM classroom_students s
            JOIN classes c ON s.class_id = c.id
            WHERE s.faculty_user_id = ? AND s.predicted_interest IS NOT NULL
            ORDER BY s.prediction_date DESC
            LIMIT 6
        """, (faculty_user_id,))
        recent_preds = [dict(r) for r in cursor.fetchall()]

        # Subject-wise learning interest
        cursor.execute("""
            SELECT c.subject_name,
                   COUNT(s.id) as student_count,
                   SUM(CASE WHEN s.predicted_interest = 'High' THEN 1 ELSE 0 END) as high_count,
                   SUM(CASE WHEN s.predicted_interest = 'Medium' THEN 1 ELSE 0 END) as medium_count,
                   SUM(CASE WHEN s.predicted_interest = 'Low' THEN 1 ELSE 0 END) as low_count
            FROM classes c
            JOIN classroom_students s ON c.id = s.class_id
            WHERE c.faculty_user_id = ?
            GROUP BY c.subject_name
        """, (faculty_user_id,))
        subj_interest = [dict(r) for r in cursor.fetchall()]

        # Teaching methodology distribution in faculty's classrooms (comparing the 5 core methodologies)
        core_methods = [
            "Chalk & Talk",
            "PowerPoint Lectures",
            "Flipped Classroom",
            "Project-Based Learning",
            "Interactive Quizzes"
        ]
        cursor.execute("""
            SELECT 
                CASE 
                    WHEN current_methodology LIKE '%Chalk%Talk%' THEN 'Chalk & Talk'
                    WHEN current_methodology LIKE '%PowerPoint%' THEN 'PowerPoint Lectures'
                    WHEN current_methodology LIKE '%Flipped%' THEN 'Flipped Classroom'
                    WHEN current_methodology LIKE '%Project%' THEN 'Project-Based Learning'
                    WHEN current_methodology LIKE '%Quiz%' THEN 'Interactive Quizzes'
                    ELSE current_methodology
                END as norm_methodology,
                COUNT(*) as count
            FROM classroom_students
            WHERE faculty_user_id = ?
            GROUP BY norm_methodology
        """, (faculty_user_id,))
        raw_dist = {r["norm_methodology"]: r["count"] for r in cursor.fetchall()}
        method_dist = [{"current_methodology": m, "count": raw_dist.get(m, 0)} for m in core_methods]

        # Real LMS study hours distribution
        cursor.execute("""
            SELECT
                SUM(CASE WHEN lms_hours >= 8 THEN 1 ELSE 0 END) as lms_high,
                SUM(CASE WHEN lms_hours >= 4 AND lms_hours < 8 THEN 1 ELSE 0 END) as lms_mod,
                SUM(CASE WHEN lms_hours < 4 THEN 1 ELSE 0 END) as lms_low
            FROM classroom_students
            WHERE faculty_user_id = ?
        """, (faculty_user_id,))
        lms_row = cursor.fetchone()

        total_stus = stu_row["total_students"] or 0
        high_i = stu_row["high_interest"] or 0
        med_i = stu_row["medium_interest"] or 0
        low_i = stu_row["low_interest"] or 0

        return {
            "total_classes": cls_row["total_classes"] or 0,
            "total_subjects": cls_row["total_subjects"] or 0,
            "total_students": total_stus,
            "high_interest": high_i,
            "medium_interest": med_i,
            "low_interest": low_i,
            "high_pct": round((high_i / total_stus * 100), 1) if total_stus > 0 else 0,
            "medium_pct": round((med_i / total_stus * 100), 1) if total_stus > 0 else 0,
            "low_pct": round((low_i / total_stus * 100), 1) if total_stus > 0 else 0,
            "avg_attendance": round(stu_row["avg_attendance"] or 0, 1),
            "avg_quiz": round(stu_row["avg_quiz"] or 0, 1),
            "avg_assignment": round(stu_row["avg_assignment"] or 0, 1),
            "avg_lms": round(stu_row["avg_lms"] or 0, 1),
            "avg_feedback": round(stu_row["avg_feedback"] or 0, 2),
            "lms_high": (lms_row["lms_high"] or 0) if lms_row else 0,
            "lms_mod": (lms_row["lms_mod"] or 0) if lms_row else 0,
            "lms_low": (lms_row["lms_low"] or 0) if lms_row else 0,
            "recent_activities": recent_preds,
            "subject_interest": subj_interest,
            "methodology_distribution": method_dist
        }


if __name__ == "__main__":
    init_db()
    print("Database initialization and verification completed.")
