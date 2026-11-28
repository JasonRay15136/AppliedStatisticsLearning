import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.inspection import permutation_importance

df = pd.read_csv("student-por.csv", sep=";")
X = df[["studytime", "absences", "failures"]]
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)
y_test_rf_pred = rf_model.predict(X_test)
rf_mae = mean_absolute_error(y_test,y_test_rf_pred)
rf_r2 = r2_score(y_test,y_test_rf_pred)

print("随机森林测试集 MAE：", rf_mae)
print("随机森林测试集 R²：", rf_r2)

print("实际树数量：", len(rf_model.estimators_))
print("第一棵树深度：",
      rf_model.estimators_[0].get_depth())
print("第一棵树叶节点数：",
      rf_model.estimators_[0].get_n_leaves())

tree_depths = []
tree_leaves = []
for tree in rf_model.estimators_:
    # TODO 1：记录每棵树的深度
    each_tree_depth=tree.get_depth()
    tree_depths.append(each_tree_depth)
    # TODO 2：记录每棵树的叶节点数量
    each_tree_leave=tree.get_n_leaves()
    tree_leaves.append(each_tree_leave)

print("平均树深度：", np.mean(tree_depths))
print("平均叶节点数：", np.mean(tree_leaves))

#循环试验初始化条件
depth_list = [2, 3, 5, 8, None]
leaf_list = [1, 2, 5, 10, 20]
n_list = [10, 30, 50, 100, 200, 500]
features_list = [1, 2, 3]
depth_results = []
leaf_results = []
n_results = []
features_results = []

#树深度循环
for depth in depth_list:
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=depth,
        random_state=42
    )
    # TODO 1：训练模型
    model.fit(X_train, y_train)
    # TODO 2：计算训练集 R²
    y_train_pred=model.predict(X_train)
    train_r2_score=r2_score(y_train,y_train_pred)
    # TODO 3：使用 cross_val_score 进行5折交叉验证
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )
    mean_score=scores.mean()
    # TODO 4：记录 max_depth、训练集 R²、CV R²
    depth_results.append({
        "Max depth": depth,
        "Train R²": train_r2_score,
        "CV R²": mean_score
    })
depth_df_1 = pd.DataFrame(depth_results)
print(depth_df_1)

#叶节点循环
for leaf in leaf_list:
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=3,
        random_state=42,
        min_samples_leaf=leaf
    )
    # TODO 1：训练模型
    model.fit(X_train, y_train)
    # TODO 2：计算训练集 R²
    y_train_pred=model.predict(X_train)
    train_r2_score=r2_score(y_train,y_train_pred)
    # TODO 3：使用 cross_val_score 进行5折交叉验证
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )
    mean_score=scores.mean()
    # TODO 4：记录 max_depth、训练集 R²、CV R²
    leaf_results.append({
         "Min samples leaf": leaf,
        "Train R²": train_r2_score,
        "CV R²": mean_score
    })
depth_df_2 = pd.DataFrame(leaf_results)
print(depth_df_2)

#树个数循环
for n in n_list:
    model = RandomForestRegressor(
        n_estimators=n,
        max_depth=3,
        min_samples_leaf=1,
        random_state=42
    )
    # TODO 1：训练模型
    model.fit(X_train, y_train)
    # TODO 2：计算训练集 R²
    y_train_pred=model.predict(X_train)
    train_r2_score=r2_score(y_train,y_train_pred)
    # TODO 3：使用 cross_val_score 进行5折交叉验证
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )
    mean_score=scores.mean()
    # TODO 4：记录 max_depth、训练集 R²、CV R²
    n_results.append({
        "Number of trees": n,
        "Train R²": train_r2_score,
        "CV R²": mean_score
    })
depth_df_3 = pd.DataFrame(n_results)
print(depth_df_3)

#随机特征循环
for feature in features_list:
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=1,
        random_state=42,
        max_features = feature
    )
    # TODO 1：训练模型
    model.fit(X_train, y_train)
    # TODO 2：计算训练集 R²
    y_train_pred=model.predict(X_train)
    train_r2_score=r2_score(y_train,y_train_pred)
    # TODO 3：使用 cross_val_score 进行5折交叉验证
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )
    mean_score=scores.mean()
    # TODO 4：记录 max_depth、训练集 R²、CV R²
    features_results.append({
        "Number of features": feature,
        "Train R²": train_r2_score,
        "CV R²": mean_score
    })
depth_df_4 = pd.DataFrame(features_results)
print(depth_df_4)

#最终模型及其评估
final_rf = RandomForestRegressor(
    n_estimators=30,
    max_depth=3,
    min_samples_leaf=1,
    max_features=3,
    random_state=42
)
final_rf.fit(X_train, y_train)
final_pred = final_rf.predict(X_test)
print(f"测试集MAE：{mean_absolute_error(y_test,final_pred)}")
print(f"测试集R²：{r2_score(y_test,final_pred)}")

importance = final_rf.feature_importances_
print(f"特征重要性之和：{np.sum(importance)}")
importance_df = pd.DataFrame({
   "特征名称":X_train.columns,"特征重要性":importance
})
importance_df = importance_df.sort_values(
    by="特征重要性",
    ascending=False
)
print(importance_df)

#特征重要性横向条形图
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.barh(y=importance_df["特征名称"],width=importance_df["特征重要性"])
plt.ylabel("特征名称")
plt.xlabel("特征重要性")
plt.title("特征重要性条形图")
plt.gca().invert_yaxis()
plt.show()

result = permutation_importance(
    estimator=final_rf,
    X=X_test,
    y=y_test,
    n_repeats=30,
    random_state=42,
    scoring="r2"
)
print(result.importances_mean)
print(result.importances_std)
permutation_df = pd.DataFrame({
    "特征名称":X_train.columns,
    "平均重要性":result.importances_mean,
    "标准差":result.importances_std
})
print(permutation_df)
plt.barh(
    y=permutation_df["特征名称"],
    width=permutation_df["平均重要性"],
    xerr=permutation_df["标准差"]
)
plt.show()