import numpy as np
import pandas as pd


def get_feature_importance(model):
    preprocessing = model.named_steps["preprocessing"]
    algorithm = model.named_steps["model"]
    feature_names = preprocessing.get_feature_names_out()

    if hasattr(algorithm, "feature_importances_"):
        values = algorithm.feature_importances_
    elif hasattr(algorithm, "coef_"):
        values = np.abs(np.asarray(algorithm.coef_)).ravel()
    else:
        raise ValueError("Feature importance is unavailable for this model.")

    return (
        pd.DataFrame({"Feature": feature_names, "Importance": values})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
