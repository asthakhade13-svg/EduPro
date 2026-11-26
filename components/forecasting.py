import pandas as pd


def predict_course_demand(model, course_features):
    return model.predict(course_features)


def predict_course_revenue(model, course_features):
    return model.predict(course_features)


def create_category_revenue(predictions):
    return (
        predictions.groupby("CourseCategory")["Predicted_Revenue"]
        .sum()
        .reset_index()
    )
