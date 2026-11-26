# EduPro – Predictive Modeling for Course Demand and Revenue Forecasting

**Live Dashboard:** https://edupro-gyczqihhjgefxva4t9mfwx.streamlit.app/

## Deliverables

- **Live Streamlit Web App:** [https://edupro-gyczqihhjgefxva4t9mfwx.streamlit.app/](https://edupro-gyczqihhjgefxva4t9mfwx.streamlit.app/)
- **Research Paper (EDA, Insights, Recommendations):** `Research_Paper_EduPro.md`
- **Executive Summary for Government Stakeholders (City of Toronto PFR):** `Executive_Summary_Toronto_PFR.md`

## Project structure

- `data/EduPro_Dataset.xlsx` – input Excel workbook.
- `components/` – data loading, preparation, feature engineering, preprocessing,
  model training, evaluation and feature importance.
- `main.py` – trains enrollment and revenue regression models.
- `app.py` – Streamlit dashboard (Overview, Future Course Attractiveness, Course Demand Prediction, Revenue Forecast, Feature Importance, Category Comparison, User Demographics, Model Evaluation).
- `models/` – generated model and evaluation files.

## Expected Excel workbook

The workbook must contain these sheets:

### Courses
`CourseID, CourseCategory, CourseType, CourseLevel, CoursePrice, CourseDuration, CourseRating`

The code also supports an optional `TeacherID` column in Courses. If present,
it is used to join Teachers. Without it, instructor information cannot be
linked to individual courses.

### Teachers
`TeacherID, Expertise, YearsOfExperience, TeacherRating`

### Transactions
`TransactionID, CourseID, TransactionDate, Amount`

The implementation treats each distinct TransactionID as one enrollment.
If a transaction can represent multiple enrollments, a quantity field is needed.

### Users
`UserID, Username, Age, Gender, Email`

Users are analyzed separately. The specified Transactions sheet has no UserID,
so user demographics are not linked to individual course purchases.

## Setup

Use Python 3.10 or later.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place `EduPro_Dataset.xlsx` in the `data` directory.

## Train models

```bash
python main.py
```

The pipeline trains five regressors independently for:
- `Enrollment_Count`
- `Course_Revenue`

It saves model files and evaluation CSVs under `models/`.

## Run dashboard

```bash
streamlit run app.py
```

## Important methodological limitations

1. Monthly course transaction aggregation is used for historical observations.
2. Lagged enrollment and revenue features require at least two months of
   transaction history per course.
3. The chronological 80/20 split is a simple time-ordered holdout, not a
   comprehensive time-series validation procedure.
4. Exact thresholds for price, duration, rating and experience buckets were
   not specified; the code uses three equal-width bins as an implementation
   choice.
5. Teacher-to-course mapping requires `TeacherID` in Courses.
6. User-to-transaction mapping is unavailable without `UserID` in Transactions.
7. The dashboard displays trained models and analysis. A fully interactive
   future prediction form and forecast horizon have not been specified or
   implemented.
8. No dataset, model results, accuracy values or predictions are fabricated.

## Output files

- `models/Enrollment_Count_models.joblib`
- `models/Course_Revenue_models.joblib`
- `models/Enrollment_Count_evaluation.csv`
- `models/Course_Revenue_evaluation.csv`
- `models/user_data.csv`
- Correlation-removal logs for each target
