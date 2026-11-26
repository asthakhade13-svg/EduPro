import os
import json
import joblib
import pandas as pd

from components.data_loader import load_data
from components.data_preparation import prepare_data
from components.feature_engineering import engineer_features
from components.preprocessing import remove_correlated_features, create_preprocessor
from components.model_development import train_models
from components.model_evaluation import compare_models


def run_pipeline():
    file_path = "data/EduPro_Dataset.xlsx"
    datasets = load_data(file_path)
    cleaned, course_data = prepare_data(datasets)

    if course_data.empty:
        raise ValueError(
            "No course-month transaction rows were produced. "
            "Check CourseID values, transaction dates and amounts."
        )

    data = engineer_features(course_data)
    data["Month"] = data["YearMonth"].dt.month
    data["Year"] = data["YearMonth"].dt.year

    # First observation per course has no prior-month history.
    data = data.dropna(
        subset=["Past_Enrollment_Count", "Past_Average_Revenue"]
    ).copy()

    if data.empty:
        raise ValueError(
            "Insufficient course history: each course needs at least "
            "two months of transaction data to create lagged features."
        )

    excluded = {
        "CourseID", "YearMonth", "Enrollment_Count", "Course_Revenue",
        "Revenue_Per_Enrollment", "TransactionID", "TeacherID"
    }
    feature_columns = [c for c in data.columns if c not in excluded]

    os.makedirs("models", exist_ok=True)
    all_results = {}

    for target in ["Enrollment_Count", "Course_Revenue"]:
        valid = data[target].notna()
        target_data = data.loc[valid].sort_values("YearMonth").copy()

        X = target_data[feature_columns].copy()
        y = target_data[target].copy()

        X, dropped = remove_correlated_features(X)
        split = int(len(X) * 0.8)

        if split < 2 or split >= len(X):
            raise ValueError(
                f"Not enough rows to split {target} chronologically. "
                "More monthly course observations are required."
            )

        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        preprocessor = create_preprocessor(X_train)
        models = train_models(X_train, y_train, preprocessor)
        evaluation = compare_models(models, X_test, y_test)

        all_results[target] = evaluation
        joblib.dump(models, f"models/{target}_models.joblib")
        evaluation.to_csv(
            f"models/{target}_evaluation.csv", index=False
        )

        with open(f"models/{target}_dropped_features.txt", "w") as f:
            f.write("\n".join(dropped))

        # Save feature column list for the live prediction form
        with open(f"models/{target}_feature_columns.json", "w") as f:
            json.dump(list(X.columns), f)

        print(f"\nEvaluation for {target}")
        print(evaluation.to_string(index=False))

    # Keep user data separate: no UserID-to-TransactionID relationship
    # is present in the specified schema.
    cleaned["Users"].to_csv("models/user_data.csv", index=False)

    # Save dropdown options for the live prediction form
    options = {
        "CourseCategory": sorted(data["CourseCategory"].dropna().unique().tolist()),
        "CourseType":     sorted(data["CourseType"].dropna().unique().tolist()),
        "CourseLevel":    sorted(data["CourseLevel"].dropna().unique().tolist()),
    }
    if "Expertise" in data.columns:
        options["Expertise"] = sorted(data["Expertise"].dropna().unique().tolist())
    with open("models/dropdown_options.json", "w") as f:
        json.dump(options, f)

    print("\nTraining completed. Models and evaluation files saved in models/.")
    return all_results


if __name__ == "__main__":
    run_pipeline()
