"""Nested cross-validation on the three predictors used in the later exercises."""
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

PROJECT = Path(__file__).resolve().parents[1]
FEATURES = ["studytime", "absences", "failures"]
SEED = 42


def load_data(path):
    data = pd.read_csv(path, sep=";")
    selected = data[FEATURES + ["G3"]]
    if selected.isna().any().any() or data.duplicated().any():
        raise ValueError("Check missing data and duplicate records before comparing models.")
    return selected[FEATURES], selected["G3"]


def candidates():
    return {
        "Mean": (DummyRegressor(), {}),
        "OLS": (LinearRegression(), {}),
        "Ridge": (make_pipeline(StandardScaler(), Ridge()),
                  {"ridge__alpha": [0.01, 0.1, 1, 10, 100, 1000]}),
        "Lasso": (make_pipeline(StandardScaler(), Lasso()),
                  {"lasso__alpha": [0.001, 0.01, 0.1, 1, 10, 100]}),
        "ElasticNet": (make_pipeline(StandardScaler(), ElasticNet()),
                       {"elasticnet__alpha": [0.01, 0.1, 1, 10],
                        "elasticnet__l1_ratio": [0.2, 0.5, 0.8]}),
        "Tree": (DecisionTreeRegressor(random_state=SEED),
                 {"max_depth": [1, 2, 3, 5, 8, 11]}),
        "Forest": (RandomForestRegressor(n_estimators=100, random_state=SEED),
                   {"max_depth": [2, 5, None]}),
        "GBDT": (GradientBoostingRegressor(random_state=SEED, max_depth=1),
                 {"n_estimators": [20, 50, 100], "learning_rate": [0.05, 0.1]}),
    }


def metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": root_mean_squared_error(y, pred), "R2": r2_score(y, pred)}


def evaluate(X, y):
    folds, predictions = [], []
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):
        inner = KFold(3, shuffle=True, random_state=SEED)
        for name, (model, grid) in candidates().items():
            search = GridSearchCV(model, grid, scoring="neg_root_mean_squared_error",
                                  cv=inner, error_score="raise")
            search.fit(X.iloc[train], y.iloc[train])
            pred = search.predict(X.iloc[test])
            folds.append({"model": name, "fold": fold, "parameters": str(search.best_params_),
                          **metrics(y.iloc[test], pred)})
            predictions.append(pd.DataFrame({"model": name, "fold": fold, "row": test,
                                             "actual": y.iloc[test].to_numpy(), "prediction": pred}))
    rows = pd.concat(predictions, ignore_index=True)
    summary = [{"model": name, **metrics(group.actual, group.prediction)}
               for name, group in rows.groupby("model", sort=False)]
    return pd.DataFrame(folds), rows, pd.DataFrame(summary)


def main():
    X, y = load_data(PROJECT / "data" / "student-por.csv")
    folds, rows, summary = evaluate(X, y)
    target = PROJECT / "results" / "cv"
    target.mkdir(parents=True, exist_ok=True)
    for name, table in [("folds", folds), ("predictions", rows), ("summary", summary)]:
        table.to_csv(target / f"{name}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

