# Executive Summary for Government Stakeholders
**Prepared for:** City of Toronto — Parks, Forestry and Recreation (Parks and Recreation Division)  
**Target Branches:** Community Recreation Branch, Client & Business Services Branch, Business & Technology Transformation, and Management Services  
**Project:** EduPro Predictive Course Demand & Revenue Forecasting Platform  
**Date:** November 26, 2026  

---

## 1. Purpose & Strategic Alignment with City of Toronto PFR

The City of Toronto's **Parks and Recreation** division (formerly *Parks, Forestry and Recreation*) delivers thousands of community recreation programs, fitness classes, camps, and skill-building activities across municipal facilities and community centres, while managing front-line registration, facility bookings, and non-program revenue streams.

This executive summary translates findings from the **EduPro Predictive Analytics & Demand Forecasting Platform** into an operational decision-support framework for municipal program planning. By analyzing **10,000 enrollment transactions**, **3,000 registered participants**, **60 programs across 12 categories**, and **60 instructors** over the 2025 operating year (**\$911,323.47 total revenue**), the platform demonstrates how machine learning and live interactive dashboards can help Toronto PFR:

- **Optimize program capacity and staffing** ahead of seasonal registration peaks.
- **Balance equitable free/subsidized access with cost-recovery revenue** across Beginner, Intermediate, and Advanced tiers.
- **Support digital transformation and client service** across the Recreation Client Services Call Centre (`416-396-7378`), `311`, and Adapted & Inclusive Recreation Services (`aiscw@toronto.ca`).

---

## 2. Key Baseline Metrics (2025 Dataset)

| Metric | Observed Value | Municipal Planning Relevance |
| :--- | :--- | :--- |
| **Total Enrollments** | **10,000** (Jan 1 – Dec 30, 2025) | High-volume registration baseline for capacity planning |
| **Registered Participants** | **3,000** (Ages 15–35, mean 24.97; 50.7% Female, 49.3% Male) | Youth and young-adult participation profile |
| **Program Catalog** | **60 courses** across **12 categories** (38 Free, 22 Paid) | 63.3% free-access programming paired with targeted paid tiers |
| **Total Gross Revenue** | **\$911,323.47** (avg. \$91.13 per transaction) | Revenue benchmark for fee-based cost recovery |
| **Instructional Workforce** | **60 instructors** (mean 6.28 yrs experience; mean rating 3.12 / 5.0) | Instructor quality and experience tracking |
| **Payment Channels** | PayPal (33.9%), Credit Card (33.3%), Bank Transfer (32.8%) | Multi-channel digital payment readiness |

---

## 3. Core Analytical Insights

### A. Demand vs. Revenue Concentration (Community Recreation & Client Services)
- **Top 3 Revenue Categories Generate 60.7% of Revenue:**  
  **Artificial Intelligence** (\$202,750.67; 829 enrollments), **Business** (\$181,527.58; 833 enrollments), and **Project Management** (\$169,103.21; 829 enrollments) together account for **\$553,381.46** of total revenue due to higher average program fees (\$203.98–\$244.57).
- **High-Demand, Zero/Low-Fee Access Programs:**  
  **Data Science** recorded the highest overall enrollment volume (**916 enrollments**, 685 unique participants, \$77,052.32 revenue), while **Marketing** (**806 enrollments**, \$0.00 revenue, avg. rating 3.69) and **Machine Learning** (**819 enrollments**, \$133.38 revenue) demonstrate strong public uptake when financial barriers are removed.
- **Entry-Level Programs Lead Both Volume and Revenue:**  
  **Beginner** programs generated the highest participation (**3,573 enrollments**, 35.7%) and revenue (**\$369,021.38**), outperforming **Advanced** (3,475 enrollments; \$278,036.18) and **Intermediate** (2,952 enrollments; \$264,265.91).

### B. Seasonal Registration Patterns (Staffing & Facility Allocation)
- **Peak Registration Months:** **June 2025** (899 enrollments; \$80,465.73), **September 2025** (870 enrollments; \$81,051.05), and **November 2025** (869 enrollments; peak monthly revenue of **\$83,352.94**).
- **Off-Peak Months:** **October 2025** (762 enrollments; \$71,287.01) and **February 2025** (766 enrollments; \$66,983.84).
- *Implication:* Call-centre staffing (`416-396-7378`), community centre room scheduling, and instructor onboarding should scale up ahead of **June**, **September**, and **November** cycles.

### C. Predictive Model Performance & Key Drivers
Five regression models (Linear, Ridge, Lasso, Random Forest, Gradient Boosting) were trained and evaluated on historical monthly course aggregates:

| Prediction Target | Best Performing Model | Accuracy Metrics | Primary Drivers |
| :--- | :--- | :--- | :--- |
| **Course Revenue** | **Lasso Regression** | **R² = 0.9227**, RMSE = 601.73, MAE = 270.74 | `CoursePrice` (86.7% RF importance), `Month` (3.3%), `Price_Band_Low` (3.2%), `Past_Enrollment_Count` (2.6%) |
| **Enrollment Count** | **Lasso Regression** | **MAE = 2.80**, RMSE = 3.66, R² = -0.0119 | `Month` (18.7% RF), `Past_Enrollment_Count` (17.2% RF), `CourseRating` (7.8% RF), `CourseDuration` (7.8% RF), `TeacherRating` (top Lasso coef 0.421) |

- **Revenue forecasting is highly reliable (`R² = 0.9227`)**, enabling Management Services and Client & Business Services to simulate revenue impacts of fee adjustments before launch.
- **Granular monthly enrollment forecasting (`R² = -0.0119`)** reflects relatively uniform baseline demand (~13–15 enrollments per course/month) and indicates that incorporating external municipal signals (ward demographics, facility capacity, waitlists, weather/holiday calendars, and marketing outreach) will substantially improve attendance prediction.

---

## 4. Actionable Recommendations by Toronto PFR Branch

1. **Community Recreation Branch — Tiered Access & Waitlist Optimization**
   - Preserve free/low-fee **Beginner** offerings as the primary entry funnel for youth and first-time participants, while using higher-margin specialized programs to cross-subsidize inclusive and adapted programming (`aiscw@toronto.ca`).
   - Use the live Streamlit **Course Demand Prediction** & **Category Comparison** modules when designing seasonal program guides to align duration (mean 27.6 hours) and level mix with community demand.

2. **Client & Business Services Branch — Dynamic Revenue & Fee Simulation**
   - Adopt the **Revenue Forecast** module (`R² = 0.9227`) during annual budget and fee-schedule reviews to model non-program and fee-based revenue scenarios across price bands before publishing registration catalogues.
   - Align Recreation Client Services Call Centre (`416-396-7378`) and `311` support capacity with the **June, September, and November** demand peaks.

3. **Business & Technology Transformation — Data Enrichment & Live Analytics**
   - Integrate municipal registration data (waitlist counts, facility/ward location, cancellation rates, and accessibility/adapted service flags) into the ML pipeline to lift **Enrollment Count** predictive accuracy.
   - Maintain the deployed **Streamlit Analytics Dashboard** as an internal self-service tool for divisional planners to test course price, duration, level, and instructor experience/rating combinations in real time.

4. **Management Services — Instructor Quality & Workforce Planning**
   - Because **Teacher Rating** and **Course Rating** rank among the top positive drivers of enrollment demand, implement targeted instructor mentoring and feedback loops for courses below the 3.10 average rating threshold, and schedule experienced instructors (mean 6.28 years) for peak-demand Beginner and high-enrollment categories.
