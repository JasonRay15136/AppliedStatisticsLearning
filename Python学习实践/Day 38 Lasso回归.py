import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV

df = pd.read_csv("student-por.csv", sep=";")
X = df[["studytime", "absences", "failures"]]
y = df["G3"]
param_grid = {
    "lasso__alpha": [0.001, 0.01, 0.1, 1, 10, 100]
}
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = make_pipeline(StandardScaler(), Lasso())
grid_search = GridSearchCV(estimator=pipeline,param_grid=param_grid,cv=5, scoring="r2")
grid_search.fit(X_train,y_train)
y_predict=grid_search.predict(X_test)

print("最佳参数alpha：", grid_search.best_params_)
print("最佳交叉验证R²：", grid_search.best_score_)
print(f"测试集MAE：{mean_absolute_error(y_test,y_predict)}")
print(f"测试集R²：{r2_score(y_test,y_predict)}")
best_lasso = grid_search.best_estimator_.named_steps["lasso"]
best_lasso_coef = pd.DataFrame({
    "特征名称": X.columns,
    "回归系数": best_lasso.coef_
})
print(best_lasso_coef)
print("截距：", best_lasso.intercept_)
print("===================================================================")
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10]
results = []
for alpha in alphas:
    # 1. 创建 StandardScaler + Lasso(alpha=alpha) 的 Pipeline
    pipeline = make_pipeline(StandardScaler(), Lasso(alpha))
    # 2. 使用 X_train、y_train 拟合模型
    pipeline.fit(X_train, y_train)
    # 3. 从 Pipeline 中取得 Lasso 模型
    current_lasso = pipeline.named_steps["lasso"]
    # 4. 提取系数并将 alpha 和三个系数保存到 results
    results.append({
        "alpha": alpha,
        "studytime": current_lasso.coef_[0],
        "absences": current_lasso.coef_[1],
        "failures": current_lasso.coef_[2]
    })
results = pd.DataFrame(results)
print(results)

