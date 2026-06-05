# 📋 Employee Absenteeism Analytics

> A full end-to-end data science project using the CRISP-DM framework — from raw HR data to a live interactive dashboard — built to help organizations understand, predict, and reduce employee absenteeism.

---

## 📌 Table of Contents

- [Project Overview](#project-overview)
- [Business Understanding](#business-understanding)
- [Key Stakeholders](#key-stakeholders)
- [Dataset & Data Dictionary](#dataset--data-dictionary)
- [Analytical Approach](#analytical-approach)
- [Implementation & Dashboard](#implementation--dashboard)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Requirements](#requirements)

---

## Project Overview

Employee absenteeism is a critical operational and human resource challenge for organizations. Frequent or prolonged absence can reduce productivity, disrupt team workflows, increase overtime costs, and affect service quality.

This project uses historical employee absenteeism records — where each row represents an absence event — alongside employee characteristics, work-related factors, and the reason for absence, to build predictive models and an analytics dashboard that turns raw HR data into actionable business intelligence.

**Target Variable:** `Absenteeism Time in Hours` — the total number of hours an employee was absent from work.

---

## Business Understanding

### Business Objective

The goal of this project is to use data analytics and machine learning to understand the causes of absenteeism and build predictive solutions that support better organizational decision-making.

### Key Business Problems

| # | Business Question | Analytical Approach |
|---|---|---|
| 1 | Can we predict how many hours an employee may be absent? | Regression Modeling |
| 2 | What factors contribute most to absenteeism? | Feature Importance / Explainable ML |
| 3 | Can employees be grouped by absenteeism behavior? | Clustering |
| 4 | Which employees are at risk of chronic absenteeism? | Classification Modeling |

### Business Value

Solving these questions enables the organization to:

- Plan workforce and manpower needs proactively
- Schedule shifts and allocate backup resources
- Design targeted wellness initiatives
- Offer flexible work or commute support where needed
- Intervene early for high-risk employees before absenteeism becomes chronic
- Quantify and reduce the financial cost of absenteeism

### Strategic Goals

- Reduce absenteeism-related costs
- Improve operational productivity and workforce reliability
- Improve employee wellness and morale
- Prevent burnout and disengagement
- Optimize staffing and scheduling decisions

### Business Questions Explored

**Employee Behavior**
- Do smokers have higher absenteeism?
- Do social drinkers miss more work?
- Does BMI influence absenteeism?

**Work Environment**
- Does commute distance impact absence hours?
- Does workload pressure increase absenteeism?
- Does longer service time reduce or increase absence?

**Seasonal Patterns**
- Which months show the highest absenteeism?
- Is absenteeism higher in winter than summer?

**Demographics**
- Does age affect absenteeism patterns?
- Does education level influence attendance behavior?

---

## Key Stakeholders

| Stakeholder | How This Project Helps |
|---|---|
| **HR Department** | Employee engagement strategies, attendance policies, wellness initiatives |
| **Operations Managers** | Daily staffing decisions, productivity management, resource planning |
| **Finance Team** | Cost impact of absenteeism, overtime and replacement labor cost estimation |
| **Team Supervisors / Line Managers** | Team scheduling, performance management, early employee support |
| **Employees** | Improved workplace support systems, better health and work-life balance initiatives |

---

## Dataset & Data Dictionary

- **Source:** UCI Machine Learning Repository — Absenteeism at Work
- **Size:** 740 records × 21 features
- **Format:** CSV (semicolon-separated)
- **No missing values**

### Data Dictionary

| # | Attribute | Description | Type |
|---|---|---|---|
| 1 | ID | Unique employee identifier | Categorical |
| 2 | Reason for Absence | ICD-coded medical or non-medical reason | Categorical |
| 3 | Month of Absence | Month in which absence occurred | Numeric |
| 4 | Day of the Week | Day of absence (Mon–Fri) | Categorical |
| 5 | Seasons | Season during absence (1=Summer … 4=Spring) | Categorical |
| 6 | Transportation Expense | Monthly commute cost incurred | Numeric |
| 7 | Distance from Residence to Work | Distance in km | Numeric |
| 8 | Service Time | Years employed in the organization | Numeric |
| 9 | Age | Employee age in years | Numeric |
| 10 | Work Load Average/Day | Average daily workload metric | Numeric |
| 11 | Hit Target | Performance target achievement score | Numeric |
| 12 | Disciplinary Failure | Has disciplinary issues (1=Yes, 0=No) | Binary |
| 13 | Education | Highest education level attained | Ordinal |
| 14 | Son | Number of children | Numeric |
| 15 | Social Drinker | Consumes alcohol socially (1=Yes, 0=No) | Binary |
| 16 | Social Smoker | Smokes socially (1=Yes, 0=No) | Binary |
| 17 | Pet | Number of pets owned | Numeric |
| 18 | Weight | Employee weight (kg) | Numeric |
| 19 | Height | Employee height (cm) | Numeric |
| 20 | Body Mass Index | BMI derived from weight and height | Numeric |
| 21 | **Absenteeism Time in Hours** | ⭐ **Target Variable** — total absence hours | Numeric |

### Encoded Categorical Values

**Reason for Absence (ICD Categories)**

| Code | Category |
|---|---|
| 1–21 | ICD disease categories (infectious, neoplasms, circulatory, respiratory, etc.) |
| 22 | Patient follow-up |
| 23 | Medical consultation |
| 24 | Blood donation |
| 25 | Laboratory examination |
| 26 | Unjustified absence |
| 27 | Physiotherapy |
| 28 | Dental consultation |

**Day of the Week:** 2=Monday, 3=Tuesday, 4=Wednesday, 5=Thursday, 6=Friday

**Education:** 1=High School, 2=Graduate, 3=Postgraduate, 4=Master's/Doctorate

**Seasons:** 1=Summer, 2=Autumn, 3=Winter, 4=Spring

---

## Analytical Approach

This project follows the **CRISP-DM** (Cross Industry Standard Process for Data Mining) framework across six phases:

### 1. Business Understanding
Defined the business problem, key stakeholders, success criteria, and the analytical questions to answer. See full details in `practice.ipynb` — Section 1.

### 2. Data Understanding
- Loaded and inspected the dataset (740 rows, 21 columns, zero missing values)
- Explored distributions, outliers, and correlations
- Identified key patterns across seasons, months, days, and demographic groups

### 3. Data Preparation
- Renamed and standardized column names
- Stripped trailing whitespace from column headers
- Feature engineered `is_medical_absence` flag (ICD reason codes 1–21)
- One-hot encoded `Day of the Week` into dummy variables (`day_3` through `day_6`)
- Applied `log1p` transformation on the target to reduce skew
- Scaled features using `StandardScaler`

### 4. Modeling
Multiple model types were trained and evaluated:

**Regression (predicting hours):**
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 0.189 | 0.237 | 0.270 |
| Random Forest | 0.187 | 0.243 | 0.236 |
| Gradient Boosting | 0.183 | 0.231 | 0.305 |

**Classification (risk categories):** KNN, Logistic Regression, SVC, Decision Tree, Random Forest, XGBoost

**Time Series:** AutoReg, ARIMA for forecasting absence trends

### 5. Evaluation
- Random Forest selected as the final model for the dashboard (best balance of performance and interpretability)
- Model and scaler serialized using `joblib` as `.pkl` files

### 6. Deployment
- Built an interactive **Streamlit dashboard** (`streamlit_app.py`) for stakeholder use
- Dashboard covers four areas: Overview, Prediction, Analytics, and Cost Impact

---

## Implementation & Dashboard

The final deliverable is a **4-page Streamlit dashboard** designed for non-technical stakeholders:

| Page | Audience | What It Shows |
|---|---|---|
| 🏠 **Overview** | HR, Leadership | KPI cards, absence by month/day/season, top reasons |
| 🔮 **Predict Absence** | Line Managers, HR | Input employee details → predicted hours + risk badge (🟢🟡🔴) + gauge chart |
| 📊 **Analytics** | HR, Operations | Tabbed charts across Demographics, Health & Lifestyle, Work Factors |
| 💰 **Cost Impact** | Finance, Leadership | Translate absence hours into annual cost + savings scenario calculator |

---

## Project Structure

```
absenteeism-analytics/
│
├── practice.ipynb                  # Full CRISP-DM analysis notebook
├── streamlit_app.py                # Interactive Streamlit dashboard
├── Absenteeism_at_work.csv         # Raw dataset (semicolon-separated)
├── absenteeism_model.pkl           # Trained Random Forest model
├── scaler.pkl                      # Fitted StandardScaler
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/your-username/absenteeism-analytics.git
cd absenteeism-analytics
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard
```bash
streamlit run streamlit_app.py
```

The app will open automatically at `http://localhost:8501`

> **Note:** `absenteeism_model.pkl` and `scaler.pkl` must be present in the same folder. These are generated by running the notebook (`practice.ipynb`) end-to-end before launching the app.

---

## Requirements

See `requirements.txt` for the full list. Key libraries:

- `streamlit` — dashboard framework
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — machine learning models and preprocessing
- `xgboost` — gradient boosting classifier
- `plotly` — interactive charts
- `joblib` — model serialization
- `statsmodels` — time series modeling

---

## Author

Built as a practice project applying the full CRISP-DM data science workflow — from business problem definition through EDA, feature engineering, multi-model comparison, and interactive dashboard deployment.
