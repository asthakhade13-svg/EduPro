# Predictive Analytics for Online Course Demand and Revenue Forecasting: An Empirical Study on the EduPro Platform

**Date:** November 26, 2026  
**Dataset:** `EduPro_Dataset.xlsx` (2025 Operating Year)  
**Deliverable:** Research Paper — Exploratory Data Analysis, Modeling Insights, and Strategic Recommendations  

---

## Abstract

Digital learning platforms must balance broad learner accessibility with sustainable revenue generation, instructor allocation, and seasonal capacity planning. Using one full year of operational data from the **EduPro** platform (`2025-01-01` to `2025-12-30`), comprising **10,000 enrollment transactions**, **3,000 learners**, **60 courses across 12 categories**, and **60 instructors** totaling **\$911,323.47** in gross revenue, this study conducts a comprehensive Exploratory Data Analysis (EDA) and evaluates five regression models (**Linear Regression**, **Ridge Regression**, **Lasso Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor**) on monthly course-level aggregates (`720` course-month records; `660` post-lag modeling observations).

Empirical results show that **Lasso Regression** achieves strong out-of-sample predictive accuracy for **Course Revenue** (`R² = 0.9227`, `RMSE = 601.73`, `MAE = 270.74`), driven predominantly by `CoursePrice` (`r = 0.9495`, Random Forest importance `86.74%`). Conversely, monthly course-level **Enrollment Count** exhibits low variance around a uniform baseline (`MAE = 2.80`, `RMSE = 3.66`, `R² = -0.0119` for Lasso), with positive correlations tied to instructor and course quality (`TeacherRating` `r = 0.1199`, `YearsOfExperience` `r = 0.1008`, `CourseRating` `r = 0.0835`). We conclude with actionable pricing, curriculum, instructor-development, and data-enrichment recommendations supported by a live Streamlit analytics dashboard.

---

## 1. Introduction & Objectives

Online education marketplaces and public-sector training portals face two coupled forecasting challenges:
1. **Demand Prediction (`Enrollment_Count`):** Estimating how many learners will enroll in a course in a given month based on curriculum attributes, pricing, and instructor profile.
2. **Revenue Forecasting (`Course_Revenue`):** Projecting gross monthly revenue per course to support financial planning, fee-structure design, and cross-subsidization of free courses.

The **EduPro** analytics pipeline addresses both problems through automated data preparation, temporal lag feature engineering, collinearity filtering, and multi-model benchmarking, surfaced in an interactive Streamlit web application.

---

## 2. Dataset & Methodology

### 2.1 Data Architecture
The source workbook (`data/EduPro_Dataset.xlsx`) contains four relational sheets:
- **Users (`3,000 × 5`):** `UserID`, `UserName`, `Age`, `Gender`, `Email`.
- **Teachers (`60 × 7`):** `TeacherID`, `TeacherName`, `Age`, `Gender`, `Expertise`, `YearsOfExperience`, `TeacherRating`.
- **Courses (`60 × 8`):** `CourseID`, `CourseName`, `CourseCategory`, `CourseType`, `CourseLevel`, `CoursePrice`, `CourseDuration`, `CourseRating`.
- **Transactions (`10,000 × 7`):** `TransactionID`, `UserID`, `CourseID`, `TransactionDate`, `Amount`, `PaymentMethod`, `TeacherID`.

### 2.2 Data Preparation & Feature Engineering
1. **Relational Integration:** Because `TeacherID` resides on `Transactions` rather than `Courses`, monthly course aggregates map the dominant `TeacherID` per `(CourseID, YearMonth)` before joining instructor attributes (`YearsOfExperience`, `TeacherRating`, `Expertise`).
2. **Temporal Aggregation:** Transactions are aggregated to `720` `(CourseID, YearMonth)` observations (60 courses × 12 months).
3. **Feature Engineering (`26` columns):**
   - Lagged historical features: `Past_Enrollment_Count` and `Past_Average_Revenue` (dropping the initial month per course leaves `660` complete modeling rows).
   - Calendar features: `Month`, `Year`.
   - Price-tier and duration bands: `Price_Band` (`Low`, `Medium`, `High`), `Duration_Category`.
4. **Preprocessing & Modeling:** Numeric features are imputed and standardized; categorical features are one-hot encoded via `ColumnTransformer`; highly correlated numeric features are filtered; and five regressors (Linear, Ridge, Lasso, Random Forest, Gradient Boosting) are benchmarked on a chronological/holdout evaluation split using `MAE`, `RMSE`, and `R²`.

---

## 3. Exploratory Data Analysis (EDA)

### 3.1 Learner Demographics & Payment Behavior
- **Age Distribution (`N = 3,000`):** Learners span ages **15 to 35** (mean `24.97`, SD `6.05`, median `25.0`). The largest cohort is **15–20** (`869` learners, `29.0%`), followed by **26–30** (`737`, `24.6%`), **31–35** (`709`, `23.6%`), and **21–25** (`685`, `22.8%`).
- **Gender Balance:** Nearly balanced split with **1,520 Female (50.7%)** and **1,480 Male (49.3%)** learners.
- **Payment Channels (`N = 10,000`):** Evenly distributed across **PayPal** (`3,389`, `33.9%`), **Credit Card** (`3,333`, `33.3%`), and **Bank Transfer** (`3,278`, `32.8%`).

### 3.2 Course Catalog & Free vs. Paid Dynamics
- **Catalog Composition (`N = 60`):** 5 courses in each of 12 categories. Levels are distributed across **Beginner** (`21`), **Advanced** (`21`), and **Intermediate** (`18`).
- **Free vs. Paid Split:**
  - **Free (`38` courses, `63.3%`):** Captured **6,403 enrollments (`64.0%`)**, averaging a **3.21** course rating.
  - **Paid (`22` courses, `36.7%`):** Captured **3,597 enrollments (`36.0%`)**, generating **\$911,323.47** (`100%` of revenue) at an average paid price of **\$253.36** and average rating of **2.96**.
- **Course Attributes:** Overall `CoursePrice` ranges from `\$0.00` to `\$490.90` (mean `\$92.99`); `CourseDuration` ranges from `1.20` to `49.73` hours (mean `27.63`); `CourseRating` ranges from `1.13` to `4.94` (mean `3.10`).

### 3.3 Category-Level Demand and Revenue

| Course Category | Enrollments | Unique Learners | Total Revenue (\$) | Avg. Price (\$) | Avg. Rating | Avg. Duration (hrs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Artificial Intelligence** | 829 | 639 | 202,750.67 | 244.57 | 3.12 | 18.63 |
| **Business** | 833 | 648 | 181,527.58 | 217.92 | 2.69 | 24.35 |
| **Project Management** | 829 | 636 | 169,103.21 | 203.98 | 3.12 | 16.13 |
| **Programming** | 806 | 605 | 77,453.92 | 96.10 | 3.05 | 27.93 |
| **Data Science** | 916 | 685 | 77,052.32 | 84.12 | 3.34 | 27.37 |
| **Cybersecurity** | 819 | 652 | 59,139.00 | 72.21 | 2.98 | 36.35 |
| **Digital Marketing** | 808 | 646 | 56,261.32 | 69.63 | 3.68 | 16.17 |
| **Design** | 827 | 657 | 43,113.72 | 52.13 | 3.18 | 32.60 |
| **Finance** | 864 | 650 | 28,106.20 | 32.53 | 3.04 | 28.74 |
| **Web Development** | 844 | 652 | 16,682.15 | 19.77 | 2.88 | 39.57 |
| **Machine Learning** | 819 | 639 | 133.38 | 0.16 | 2.71 | 32.16 |
| **Marketing** | 806 | 623 | 0.00 | 0.00 | 3.69 | 29.83 |

**Key Category Insights:**
- **Revenue Concentration:** The top 3 categories — **Artificial Intelligence** (\$202,750.67), **Business** (\$181,527.58), and **Project Management** (\$169,103.21) — generate **\$553,381.46 (`60.7%`)** of total platform revenue despite representing only `24.9%` of enrollments.
- **Volume Leadership:** **Data Science** leads all categories with **916 enrollments** (`685` unique learners), followed by **Finance** (`864`) and **Web Development** (`844`).
- **Top Individual Courses:**
  - *By Enrollments:* **Data Analysis with Python** (`196`, Free), **Social Media Strategy** (`194`, Free, rating `4.44`), **Statistical Analysis** (`192`, Paid `\$299.57`, revenue `\$57,517.44`), **AI Ethics** (`186`, Free), and **Machine Learning Fundamentals** (`185`, Free).
  - *By Revenue:* **Computer Vision** (`\$85,416.60`, `174` enrollments at `\$490.90`), **Business Strategy** (`\$84,410.16`, `173` at `\$487.92`), **Python Basics** (`\$77,453.92`, `164` at `\$472.28`), **Deep Learning** (`\$67,728.13`), and **Data Encryption** (`\$59,139.00`).

### 3.4 Course Level & Monthly Seasonality
- **Course Level:** **Beginner** courses lead both enrollments (`3,573`, `35.7%`) and revenue (`\$369,021.38`, avg. price `\$103.28`), ahead of **Advanced** (`3,475` enrollments, `\$278,036.18`) and **Intermediate** (`2,952` enrollments, `\$264,265.91`).
- **Monthly Seasonality (2025):**
  - **Enrollment Peaks:** **June** (`899` enrollments, `\$80,465.73`), **September** (`870`, `\$81,051.05`), and **November** (`869`, peak monthly revenue `\$83,352.94`).
  - **Troughs:** **October** (`762` enrollments, `\$71,287.01`) and **February** (`766`, `\$66,983.84`).

### 3.5 Correlation Structure
On the `720` course-month aggregates:
- `CoursePrice` strongly drives `Course_Revenue` (`r = 0.9495`), while showing only a negligible negative association with `Enrollment_Count` (`r = -0.0464`), indicating relatively low price elasticity among paid learners in this catalog.
- `Enrollment_Count` correlates positively with `TeacherRating` (`r = 0.1199`), `YearsOfExperience` (`r = 0.1008`), and `CourseRating` (`r = 0.0835`).

---

## 4. Model Evaluation & Feature Importance

### 4.1 Benchmark Results

| Target | Model | MAE | RMSE | R² Score |
| :--- | :--- | ---: | ---: | ---: |
| **Course_Revenue** | **Lasso Regression** | **270.74** | **601.73** | **0.9227** |
| Course_Revenue | Ridge Regression | 267.49 | 605.95 | 0.9216 |
| Course_Revenue | Linear Regression | 274.98 | 623.37 | 0.9170 |
| Course_Revenue | Random Forest Regressor | 302.72 | 735.10 | 0.8846 |
| Course_Revenue | Gradient Boosting Regressor | 320.17 | 774.96 | 0.8718 |
| **Enrollment_Count** | **Lasso Regression** | **2.80** | **3.66** | **-0.0119** |
| Enrollment_Count | Ridge Regression | 2.93 | 3.76 | -0.0674 |
| Enrollment_Count | Linear Regression | 2.98 | 3.82 | -0.1036 |
| Enrollment_Count | Random Forest Regressor | 3.06 | 3.94 | -0.1754 |
| Enrollment_Count | Gradient Boosting Regressor | 3.13 | 4.08 | -0.2592 |

### 4.2 Interpretation & Feature Drivers
1. **Course Revenue (`R² = 0.9227`):** Regularized linear models (**Lasso** and **Ridge**) outperform tree ensembles because revenue scales linearly with `CoursePrice` (`86.74%` Random Forest importance; `1,884.43` Lasso standardized coefficient), complemented by `Month` (`3.29%`), `Price_Band_Low` (`3.17%`), and `Past_Enrollment_Count` (`2.59%`).
2. **Enrollment Count (`R² = -0.0119`):** Monthly per-course enrollments are tightly clustered across all 60 courses (roughly `13–15` enrollments per course per month), leaving little cross-sectional variance explained by static course metadata alone. Within that narrow band, **Random Forest** prioritizes `Month` (`18.67%`), `Past_Enrollment_Count` (`17.21%`), `CourseRating` (`7.79%`), and `CourseDuration` (`7.78%`), while **Lasso** highlights `TeacherRating` (`0.4212`), `CourseCategory_Data Science` (`0.1970`), `CoursePrice` (`0.1451`), and `CourseRating` (`0.1361`).

---

## 5. Strategic Recommendations

1. **Monetize High-Demand Free/Low-Fee Niches Selectively:**
   - Categories such as **Data Science** (`916` enrollments, `3.34` avg. rating) and **Digital Marketing** (`808` enrollments, `3.68` avg. rating) show strong organic demand and satisfaction. Introducing paid certificate tracks or intermediate/advanced follow-ups (modeled on *Statistical Analysis* at `\$299.57`, which earned `\$57,517.44`) can expand revenue without sacrificing the free **Beginner** top-of-funnel.
2. **Protect & Scale Top Revenue Pillars:**
   - **Artificial Intelligence**, **Business**, and **Project Management** account for `60.7%` of revenue. Prioritize instructor quality and curriculum updates here — notably, **Data Encryption** (Cybersecurity) generated `\$59,139.00` despite a `1.35` rating, representing an urgent retention/reputation risk that warrants instructional review.
3. **Align Marketing & Capacity with Seasonal Peaks:**
   - Concentrate promotional campaigns and instructor/support capacity ahead of **June**, **September**, and **November** peaks, and run targeted re-engagement discounts or cohort launches during **February** and **October** troughs.
4. **Invest in Instructor Quality & Mentoring:**
   - Because `TeacherRating` and `YearsOfExperience` are the strongest positive correlates of `Enrollment_Count`, pair instructors below the `3.12` mean rating with senior mentors (top instructors reach `24` years of experience and `4.97` ratings).
5. **Enrich Telemetry to Improve Enrollment Forecasting:**
   - To raise `Enrollment_Count` `R²` above baseline, capture external demand signals currently absent from the workbook: landing-page views, waitlist sizes, promotional/discount flags, learner geographic region, and completion rates.
