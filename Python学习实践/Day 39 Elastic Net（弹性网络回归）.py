import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("student-por.csv", sep=";")
X = df[["studytime", "absences", "failures"]]
y = df["G3"]
pipeline = make_pipeline(StandardScaler(),ElasticNet())
param_grid = {
    "elasticnet__alpha": [0.01, 0.1, 1, 10],
    "elasticnet__l1_ratio": [0.2, 0.5, 0.8]
}
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

grid_search = GridSearchCV(estimator=pipeline,param_grid=param_grid,cv=5, scoring="r2")
grid_search.fit(X_train,y_train)
print(grid_search.best_params_)
print(grid_search.best_score_)
y_predict=grid_search.predict(X_test)

MAE = mean_absolute_error(y_test,y_predict)
test_r2 = r2_score(y_test,y_predict)
print(f"MAE：{MAE}")
print(f"R²：{test_r2}")

elastic_net_param = grid_search.best_estimator_.named_steps["elasticnet"]
elastic_net_coef = pd.DataFrame({
    "特征名称": X.columns,
    "回归系数": elastic_net_param.coef_
})
print(elastic_net_coef)
print("截距：", elastic_net_param.intercept_)