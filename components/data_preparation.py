import pandas as pd


def clean_datasets(datasets):
    cleaned = {}

    for name, frame in datasets.items():
        df = frame.copy()
        df = df.drop_duplicates()

        if name == "Courses":
            for col in ["CoursePrice", "CourseDuration", "CourseRating"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        elif name == "Teachers":
            for col in ["YearsOfExperience", "TeacherRating"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        elif name == "Transactions":
            df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
            df["TransactionDate"] = pd.to_datetime(
                df["TransactionDate"], errors="coerce"
            )

        elif name == "Users":
            df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
            df["Gender"] = df["Gender"].fillna("Unknown")

        cleaned[name] = df

    return cleaned


def aggregate_transactions(transactions):
    tx = transactions.dropna(
        subset=["CourseID", "TransactionDate", "Amount", "TransactionID"]
    ).copy()

    tx["YearMonth"] = (
        tx["TransactionDate"].dt.to_period("M").dt.to_timestamp()
    )

    return (
        tx.groupby(["CourseID", "YearMonth"])
        .agg(
            Enrollment_Count=("TransactionID", "nunique"),
            Course_Revenue=("Amount", "sum")
        )
        .reset_index()
    )


def merge_course_data(datasets):
    courses = datasets["Courses"].copy()
    teachers = datasets["Teachers"].copy()
    transactions = datasets["Transactions"].copy()

    # Carry TeacherID through aggregation if present in transactions
    tx_agg = aggregate_transactions(transactions)

    # Get the dominant TeacherID per (CourseID, YearMonth) from raw transactions
    if "TeacherID" in transactions.columns:
        tx_teacher = (
            transactions.dropna(subset=["CourseID", "TransactionDate", "TeacherID"])
            .copy()
        )
        tx_teacher["YearMonth"] = (
            tx_teacher["TransactionDate"].dt.to_period("M").dt.to_timestamp()
        )
        teacher_map = (
            tx_teacher.groupby(["CourseID", "YearMonth"])["TeacherID"]
            .agg(lambda x: x.mode()[0] if not x.empty else None)
            .reset_index()
        )
        tx_agg = pd.merge(tx_agg, teacher_map, on=["CourseID", "YearMonth"], how="left")

    data = pd.merge(courses, tx_agg, on="CourseID", how="inner")

    if "TeacherID" in data.columns:
        data = pd.merge(data, teachers, on="TeacherID", how="left")

    return data


def prepare_data(datasets):
    cleaned = clean_datasets(datasets)
    course_data = merge_course_data(cleaned)
    return cleaned, course_data
