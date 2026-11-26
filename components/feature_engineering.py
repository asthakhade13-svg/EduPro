import pandas as pd


def _three_bands(series, labels):
    """Create three equal-width bands; thresholds are an implementation choice."""
    valid = series.dropna()
    if valid.empty or valid.nunique() < 2:
        return pd.Series(["Unknown"] * len(series), index=series.index)
    try:
        result = pd.cut(series, bins=3, labels=labels, duplicates="drop")
        return result.astype("object").where(result.notna(), "Unknown")
    except ValueError:
        return pd.Series(["Unknown"] * len(series), index=series.index)


def create_course_features(data):
    data = data.copy()
    data["Price_Band"] = _three_bands(
        data["CoursePrice"], ["Low", "Medium", "High"]
    )
    data["Duration_Bucket"] = _three_bands(
        data["CourseDuration"], ["Low", "Medium", "High"]
    )
    data["Rating_Tier"] = _three_bands(
        data["CourseRating"], ["Low", "Medium", "High"]
    )
    return data


def create_instructor_features(data):
    data = data.copy()

    if "YearsOfExperience" in data.columns:
        data["Experience_Bucket"] = _three_bands(
            data["YearsOfExperience"], ["Low", "Medium", "High"]
        )

    if "TeacherRating" in data.columns:
        data["Teacher_Rating_Score"] = data["TeacherRating"]

    return data


def create_historical_features(data):
    data = data.sort_values(["CourseID", "YearMonth"]).copy()
    grouped = data.groupby("CourseID", sort=False)

    data["Past_Enrollment_Count"] = grouped["Enrollment_Count"].transform(
        lambda x: x.shift(1)
    )
    data["Past_Average_Revenue"] = grouped["Course_Revenue"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    data["Revenue_Per_Enrollment"] = (
        data["Course_Revenue"] /
        data["Enrollment_Count"].replace(0, float("nan"))
    )
    return data


def engineer_features(data):
    data = create_course_features(data)
    data = create_instructor_features(data)
    data = create_historical_features(data)
    return data
