import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def remove_correlated_features(X, threshold=0.90):
    numerical = X.select_dtypes(include=np.number)
    if numerical.shape[1] < 2:
        return X.copy(), []

    correlation = numerical.corr().abs()
    upper = correlation.where(
        np.triu(np.ones(correlation.shape), k=1).astype(bool)
    )
    to_drop = [
        column for column in upper.columns
        if (upper[column] > threshold).any()
    ]
    return X.drop(columns=to_drop), to_drop


def create_preprocessor(X):
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numerical_columns = X.select_dtypes(include=np.number).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])
