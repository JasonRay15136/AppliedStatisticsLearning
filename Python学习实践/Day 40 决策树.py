import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

df = pd.read_csv("student-por.csv", sep=";")
X = df[["studytime", "absences", "failures"]]
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

tree_model = DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train,y_train)
y_pred=tree_model.predict(X_test)
y_train_pred=tree_model.predict(X_train)

test_MAE=mean_absolute_error(y_test,y_pred)
train_MAE=mean_absolute_error(y_train,y_train_pred)
test_r2=r2_score(y_test,y_pred)
train_r2=r2_score(y_train,y_train_pred)

print(f"训练集MAE：{train_MAE}")
print(f"测试集MAE：{test_MAE}")
print(f"训练集 R²：{train_r2}")
print(f"测试集 R²:{test_r2}")

print("决策树深度：", tree_model.get_depth())
print("叶节点数量：", tree_model.get_n_leaves())

#决策树深度实验
print("=========================================================")
depth_list = [1, 2, 3, 5, 8, 11]
results = []

for depth in depth_list:
    tree_model_experiment = DecisionTreeRegressor(
        max_depth=depth,
        random_state=42
    )

    # TODO 1：训练模型
    tree_model_experiment.fit(X_train, y_train)
    # TODO 2：分别预测训练集、测试集
    y_train_predict_experiment=tree_model_experiment.predict(X_train)
    y_test_predict_experiment=tree_model_experiment.predict(X_test)
    # TODO 3：计算两个 R²
    test_r2_experiment = r2_score(y_test, y_test_predict_experiment)
    train_r2_experiment = r2_score(y_train,y_train_predict_experiment)
    # TODO 4：把结果作为字典添加到 results
    results.append({"max depth": depth,"Train R²":train_r2_experiment,"Test R²":test_r2_experiment })
result_df = pd.DataFrame(results)
print(result_df)

#最优参数搜索
param_grid = {"max_depth": [1, 2, 3, 5, 8, 11]}
grid_search = GridSearchCV(estimator=DecisionTreeRegressor(random_state=42),param_grid=param_grid,cv=5, scoring="r2",refit=True)
grid_search.fit(X_train,y_train)
print(grid_search.best_params_)
print(grid_search.best_score_)
best_model = grid_search.best_estimator_
y_grid_search_predict = best_model.predict(X_test)
grid_search_mae = mean_absolute_error(y_test,y_grid_search_predict)
grid_search_r2 = r2_score(y_test,y_grid_search_predict)
print(f"MAE：{grid_search_mae}")
print(f"R²：{grid_search_r2}")

#特征重要性分析
importance = best_model.feature_importances_
importance_df = pd.DataFrame({
    "特征名称":X.columns,
    "特征重要性":importance
})
importance_df = importance_df.sort_values(
    by="特征重要性",
    ascending=False
)
print(importance_df)

plt.figure(figsize=(8, 4))
plt.barh(
    importance_df["特征名称"],
    importance_df["特征重要性"]
)
plt.xlabel("Feature Importance")
plt.title("Decision Tree Feature Importance")
plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 7))
plot_tree(
    best_model,
    feature_names=X.columns,
    filled=True,
    rounded=True,
    precision=2
)
plt.show()

#实验设计
train_df = X_train.copy()
train_df["G3"] = y_train
failure_group = train_df[train_df["failures"] >= 1]
failure_group = failure_group.copy()
failure_group["has_absence"] = (
    failure_group["absences"] > 0
)
result1 = failure_group.groupby("has_absence")["G3"].agg(
    ["count", "mean", "std"]
)
print(result1)

result2 = failure_group.groupby(
    ["failures", "has_absence"]
)["G3"].agg( ["count", "mean", "std"])
print(result2)

#检查0分比例
absences_1 = failure_group[failure_group["failures"]==1].copy()
absences_1["is_zero"] = (absences_1["G3"] == 0)
result3 = absences_1.groupby("has_absence")["is_zero"].agg(
    ["count", "sum", "mean"]
)

print(result3)
print(absences_1[["failures", "G3", "is_zero"]].head(10))