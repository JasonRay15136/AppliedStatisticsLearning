import pandas as pd
import numpy as np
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

tree_pruning = DecisionTreeRegressor(random_state=42)
path = tree_pruning.cost_complexity_pruning_path(
    X_train,
    y_train
)
ccp_alphas = path.ccp_alphas
impurities = path.impurities

print("候选 alpha 数量：", len(ccp_alphas))
print("前10个 alpha：", ccp_alphas[:10])
print("前10个 impurites：", impurities[:10])
print("最小 alpha：", ccp_alphas.min())
print("最大 alpha：", ccp_alphas.max())
print(
    "alpha 是否非递减：",
    (ccp_alphas[1:] >= ccp_alphas[:-1]).all()
)
print(np.all(np.diff(ccp_alphas) >= -1e-12))

valid_alphas = ccp_alphas[ccp_alphas >= 0]

alpha_list = np.quantile(
    valid_alphas,
    [0, 0.2, 0.4, 0.6, 0.8, 1.0]
)
print(alpha_list)

results = []

for alpha in alpha_list:

    model = DecisionTreeRegressor(
        ccp_alpha=alpha,
        random_state=42
    )

    # TODO 1：训练模型
    model.fit(X_train, y_train)
    # TODO 2：预测训练集
    y_train_pred = model.predict(X_train)
    # TODO 3：计算训练集 R²
    train_r2 = r2_score(y_train,y_train_pred)
    # TODO 4：记录实验结果
    results.append({
        "alpha": alpha,
        "depth": model.get_depth(),
        "leaves": model.get_n_leaves(),
        "train_r2": train_r2
    })

result_df = pd.DataFrame(results)
print(result_df)

param_grid = {
    "ccp_alpha": valid_alphas
}
grid_pruning = GridSearchCV(
    estimator=DecisionTreeRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    refit=True
)

grid_pruning.fit(X_train, y_train)
print("最佳参数：", grid_pruning.best_params_)
print("最佳交叉验证 R²：", grid_pruning.best_score_)
best_pruning_model = grid_pruning.best_estimator_
print("最优树深度：", best_pruning_model.get_depth())
print("最优叶节点数：", best_pruning_model.get_n_leaves())

y_pruning_pred = best_pruning_model.predict(X_test)
pruning_mae = mean_absolute_error(y_test,y_pruning_pred)
pruning_r2 = r2_score(y_test,y_pruning_pred)
print("后剪枝测试集 MAE：", pruning_mae)
print("后剪枝测试集 R²：", pruning_r2)