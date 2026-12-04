# MCA Major Project: Complete Technical & UML Diagrams

**Project Title:**  
Data-Driven Evaluation of Teaching Methodology Effectiveness: Predicting Student Learning Interest and Recommending Optimal Pedagogical Strategies Using Machine Learning

---

## 1. System Architecture Diagram
Illustrates the three-tier system architecture: Data Ingestion & Preprocessing Layer, Machine Learning & Analytics Layer, and Application & Presentation Layer.

```mermaid
flowchart TD
    subgraph Presentation_Layer["1. Presentation & Application Layer"]
        UI1["Web Browser Client"]
        UI2["Home Dashboard (index.html)"]
        UI3["Student Input Form (predict.html)"]
        UI4["Recommendation Results (result.html)"]
        UI5["Analytics Dashboard (dashboard.html)"]
        UI1 --> UI2
        UI1 --> UI3
        UI1 --> UI4
        UI1 --> UI5
    end

    subgraph Service_Layer["2. Backend Server & API Layer"]
        FL["Flask Web Server (app.py)"]
        API["REST API Endpoint (/api/recommend)"]
        ROUT["Route Controllers & View Handlers"]
        FL --> API
        FL --> ROUT
    end

    subgraph Intelligence_Layer["3. Machine Learning & Recommendation Core"]
        M4["Balanced Random Forest Classifier (random_forest_balanced.pkl)"]
        M6["Empirical Methodology Knowledge Base (methodology_analysis.py)"]
        M7["Bloom's Taxonomy Decision Engine (recommendation.py)"]
        M4 --> M7
        M6 --> M7
    end

    subgraph Data_Layer["4. Data Storage & Preprocessing Layer"]
        D1[("Raw Survey CSV (original_dataset.csv)")]
        D2[("Cleaned Dataset (cleaned_student_learning_dataset.csv)")]
        D3[("Feature Encoders & Preprocessor")]
        D4[("Visualizations & Reports")]
        D1 --> D3
        D3 --> D2
    end

    UI3 -->|HTTP POST| FL
    FL --> ROUT
    ROUT --> M7
    M7 --> D4
    D2 --> M4
    D2 --> M6
```

---

## 2. Data Flow Diagrams (DFD)

### Level 0 DFD (Context Diagram)
Depicts the boundary of the system, external entities (Student/Faculty), inputs, and outputs.

```mermaid
flowchart LR
    User[("Faculty / Student / Administrator")]
    System[["Pedagogical Effectiveness & Recommendation System"]]
    
    User -->|1. Demographic Profile & Subject Selection| System
    System -->|2. Predicted Interest Tier & Confidence| User
    System -->|3. Primary & Blended Teaching Recommendations| User
    System -->|4. Visual Analytics & Comparative Heatmaps| User
```

### Level 1 DFD (Detailed Data Flow)
Traces data movement across internal functional processes.

```mermaid
flowchart TD
    User[("User / Instructor")]
    
    P1["1.0 Ingest & Validate Student Input"]
    P2["2.0 Encode Features (Age, Gender, Degree, Year)"]
    P3["3.0 Predict Interest Tier (Random Forest)"]
    P4["4.0 Query Subject Methodology Knowledge Base"]
    P5["5.0 Synthesize Recommendation (Bloom's Taxonomy)"]
    P6["6.0 Render Result View & Visual Analytics"]
    
    D1[("Model Store: random_forest_balanced.pkl")]
    D2[("Dataset Store: cleaned_dataset.csv")]
    
    User -->|Demographics & Subject| P1
    P1 --> P2
    P2 -->|Encoded Vector| P3
    D1 -.->|Trained Estimators| P3
    P3 -->|Predicted Class: High/Medium/Low| P5
    D2 -.->|Empirical Scores 1-5| P4
    P4 -->|Subject Top Methods| P5
    P5 --> P6
    P6 -->|Decision Card & Charts| User
```

---

## 3. Use Case Diagram
Models interactions between primary users (Student, Educator, Academic Administrator) and system features.

```mermaid
flowchart LR
    subgraph Actors
        Instructor["Instructor / Professor"]
        Student["Student / Researcher"]
        Admin["HOD / Academic Administrator"]
    end

    subgraph UseCases["System Use Cases"]
        UC1["Input Student Demographics"]
        UC2["Select Curriculum Subject"]
        UC3["Predict Learning Interest Tier"]
        UC4["View Primary & Blended Recommendations"]
        UC5["Review Actionable Faculty Teaching Strategies"]
        UC6["Inspect 7-Subject Recommendation Matrix"]
        UC7["View Cohort Analytics Dashboard"]
        UC8["Inspect Empirical Methodology Ratings Heatmap"]
        UC9["Export Academic Text Report"]
    end

    Instructor --> UC1
    Instructor --> UC2
    Instructor --> UC3
    Instructor --> UC4
    Instructor --> UC5
    Instructor --> UC6
    Instructor --> UC7

    Student --> UC1
    Student --> UC2
    Student --> UC3
    Student --> UC4

    Admin --> UC7
    Admin --> UC8
    Admin --> UC9
```

---

## 4. Activity Diagram
Visualizes the execution path of a single recommendation request from start to finish.

```mermaid
flowchart TD
    Start([Start]) --> OpenApp[Open Web Application in Browser]
    OpenApp --> Navigate[Navigate to Recommendation Form]
    Navigate --> FillForm[Fill Student Demographics & Subject]
    FillForm --> Submit{Click Submit?}
    
    Submit -->|No| FillForm
    Submit -->|Yes| Validate[Validate Input Parameters]
    
    Validate --> CheckValid{Inputs Valid?}
    CheckValid -->|No| ApplyDefaults[Apply Safe Fallback Encodings]
    CheckValid -->|Yes| Encode[Map to Model Features]
    ApplyDefaults --> Encode
    
    Encode --> MLPredict[Execute Random Forest Classifier]
    MLPredict --> GetProb[Calculate Class Probabilities]
    GetProb --> Lookup[Lookup Subject Empirical Ratings Matrix]
    Lookup --> DecisionEngine[Apply Cognitive Bloom's Taxonomy Rules]
    
    DecisionEngine --> GenReport[Construct Primary, Secondary & Actionable Strategies]
    GenReport --> RenderResults[Render Results View & 7-Subject Matrix]
    RenderResults --> End([End])
```

---

## 5. Machine Learning Workflow Diagram
Details the training, imbalance resolution, holdout validation, and inference cycle.

```mermaid
flowchart TD
    A[Raw Survey Data: 1,000 Students] --> B[Data Cleaning & Null Check]
    B --> C[Derive Standard 3-Class Target: High, Medium, Low]
    C --> D[Stratified 80/20 Train-Test Split]
    
    subgraph Imbalance_Resolution["Imbalance Diagnosis & Correction"]
        D --> E1[Baseline Model: 76.0% Acc, 0.0 Recall for Medium & Low]
        E1 --> E2[Apply Cost-Sensitive Class Weighting: class_weight='balanced']
        E2 --> F1[Balanced Random Forest]
        E2 --> F2[Balanced Decision Tree]
        E2 --> F3[Balanced Logistic Regression]
    end
    
    F1 --> G[Holdout Test Evaluation N = 200]
    G --> H[Diagnostics: Accuracy 34.5%, Med Recall 37.9%, Low Recall 15.8%]
    H --> I[Serialize Best Model: random_forest_balanced.pkl]
    I --> J[Production Web Application Inference]
```

---

## 6. Pedagogical Recommendation System Workflow
Illustrates how student state and cognitive demands dictate pedagogical strategies.

```mermaid
flowchart TD
    Input[Student State: Profile & Subject] --> Predict[ML Predictor]
    Predict --> Tier{Predicted Tier}
    
    Tier -->|High Interest| T1[Advanced Mastery Tier]
    T1 --> S1{Subject Type}
    S1 -->|DSA / OS| M1[Project-Based Learning: LeetCode / Shell Scripting]
    S1 -->|OOP / SE| M2[Interactive Quiz: Failure Cases & Refactoring]
    S1 -->|DBMS / CN / Math| M3[PowerPoint: Advanced Schema & Protocol Models]
    
    Tier -->|Medium Interest| T2[Foundational Scaffolding Tier]
    T2 --> S2{Subject Type}
    S2 -->|DBMS / CN / Math| M4[PowerPoint: Visual ER / OSI / Graph Diagrams]
    S2 -->|DSA / OS / OOP / SE| M5[Chalk & Talk: Whiteboard Derivations]
    
    Tier -->|Low Interest - At Risk| T3[Remedial Engagement Tier]
    T3 --> S3{Subject Type}
    S3 -->|SE / OS / OOP| M6[Interactive Quiz: Low-Stakes Gamified Checkpoints]
    S3 -->|DSA / DBMS / Math| M7[Flipped Classroom: Bite-Sized Video Walkthroughs]
```

---

## 7. Entity-Relationship & Data Schema Diagram
Shows the data entities and relationships within the system.

```mermaid
erDiagram
    STUDENT_PROFILE {
        int student_id PK
        string age_group
        string gender
        string course_type
        string year_of_study
        int age_encoded
        int gender_encoded
        int course_encoded
        int year_encoded
    }

    CURRICULUM_SUBJECT {
        string subject_id PK
        string subject_name
        string subject_nature
    }

    TEACHING_METHODOLOGY {
        string methodology_id PK
        string methodology_name
        string core_pedagogical_role
        float cohort_share_pct
        float mean_overall_rating
    }

    STUDENT_INTERACTION {
        int interaction_id PK
        int student_id FK
        string subject_id FK
        string reported_study_way
        int interest_level_score
        string interest_tier
    }

    RECOMMENDATION_DECISION {
        int decision_id PK
        int student_id FK
        string subject_id FK
        string predicted_interest
        float confidence
        string primary_methodology_id FK
        string secondary_methodology_id FK
        float empirical_score
        string actionable_strategy
    }

    STUDENT_PROFILE ||--o{ STUDENT_INTERACTION : "evaluates"
    CURRICULUM_SUBJECT ||--o{ STUDENT_INTERACTION : "context_for"
    STUDENT_PROFILE ||--o{ RECOMMENDATION_DECISION : "receives"
    CURRICULUM_SUBJECT ||--o{ RECOMMENDATION_DECISION : "applied_to"
    TEACHING_METHODOLOGY ||--o{ RECOMMENDATION_DECISION : "prescribed_as"
```
