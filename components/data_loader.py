import pandas as pd

REQUIRED_SHEETS = {
    "Courses": [
        "CourseID", "CourseCategory", "CourseType", "CourseLevel",
        "CoursePrice", "CourseDuration", "CourseRating"
    ],
    "Teachers": [
        "TeacherID", "Expertise", "YearsOfExperience", "TeacherRating"
    ],
    "Transactions": [
        "TransactionID", "CourseID", "TransactionDate", "Amount", "TeacherID"
    ],
    "Users": ["UserID", "UserName", "Age", "Gender", "Email"]
}


def load_data(file_path):
    excel = pd.ExcelFile(file_path)
    datasets = {}

    for sheet, required_columns in REQUIRED_SHEETS.items():
        if sheet not in excel.sheet_names:
            raise ValueError(f"Missing Excel sheet: {sheet}")

        df = pd.read_excel(file_path, sheet_name=sheet)
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"{sheet} is missing columns: {missing}")

        datasets[sheet] = df

    return datasets
