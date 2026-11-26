import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(y_test, predictions):
    return {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2 Score": r2_score(y_test, predictions)
    }


def compare_models(models, X_test, y_test):
    results = []
    for name, model in models.items():
        scores = evaluate_model(y_test, model.predict(X_test))
        scores["Model"] = name
        results.append(scores)

    return pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
