from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1, max_iter=10000),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, random_state=42
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100, random_state=42
        )
    }


def train_models(X_train, y_train, preprocessor):
    trained_models = {}
    for name, algorithm in get_models().items():
        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", algorithm)
        ])
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline
    return trained_models
