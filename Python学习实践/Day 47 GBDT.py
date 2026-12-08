import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.ensemble import GradientBoostingRegressor


df = pd.read_csv("student-por.csv", sep=";")
X = df[["studytime", "absences", "failures"]]
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

F0 = np.mean(y_train)
print(F0)
print(np.mean(y_test))
residual = y_train - F0
print(residual.head(10))
print(residual.mean())
print(residual.std())

# 设置超参数
n_estimators = 100
learning_rate = 0.1
max_depth = 1

# 初始化模型
F_train = np.full(len(y_train), F0)
F_test = np.full(len(y_test), F0)
train_mse_list = []
test_mse_list = []
# 保存每一轮的决策树
trees = []
for i in range(n_estimators):
    # 1. 计算当前残差
    residual = y_train - F_train
    # 2. 训练一棵新树
    tree = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
    tree.fit(X_train, residual)
    # 3. 预测残差
    h_train = tree.predict(X_train)
    h_test = tree.predict(X_test)
    # 4. 更新模型
    F_train = F_train + learning_rate * h_train
    F_test = F_test + learning_rate * h_test
    # 5. 保存决策树
    trees.append(tree)
    # 6. 记录评价指标
    train_mse = mean_squared_error(y_train, F_train)
    test_mse = mean_squared_error(y_test, F_test)

    print(f"第{i + 1}轮")
    print("训练集 MSE:", train_mse)
    print("测试集 MSE:", test_mse)
    train_mse_list.append(train_mse)
    test_mse_list.append(test_mse)

#GBDT原生
gbdt = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=1,
    loss="squared_error",
    random_state=42
)
gbdt.fit(X_train, y_train)
F_train_2 = gbdt.predict(X_train)
F_test_2 = gbdt.predict(X_test)
train_mse_2 = mean_squared_error(y_train,F_train_2)
test_mse_2 = mean_squared_error(y_test,F_test_2)
train_r2_2 = r2_score(y_train,F_train_2)
test_r2_2 = r2_score(y_test,F_test_2)
print(f"原生GBDT训练集MSE：{train_mse_2}")
print(f"原生GBDT测试集MSE：{test_mse_2}")
print(f"原生GBDT训练集R²：{train_r2_2}")
print(f"原生GBDT测试集R²：{test_r2_2}")


staged_mse = []
for i, (prediction_train, prediction_test) in enumerate(
    zip(
        gbdt.staged_predict(X_train),
        gbdt.staged_predict(X_test)
    ),
    start=1
):
    mse_train = mean_squared_error(y_train, prediction_train)
    mse_test = mean_squared_error(y_test, prediction_test)

    staged_mse.append({
        "迭代轮数": i,
        "训练集MSE": mse_train,
        "测试集MSE": mse_test
    })
result = pd.DataFrame(staged_mse)
print(result.to_string(index=False))

# 绘制训练集与测试集学习曲线
plt.figure(figsize=(10, 6))
plt.plot(
    result["迭代轮数"],
    result["训练集MSE"],
    label="训练集MSE",
    color="blue"
)
plt.plot(
    result["迭代轮数"],
    result["测试集MSE"],
    label="测试集MSE",
    color="green"
)
# 标记测试集MSE最低的位置
best_index = result["测试集MSE"].idxmin()
best_round = result.loc[best_index, "迭代轮数"]
best_mse = result.loc[best_index, "测试集MSE"]
plt.scatter(best_round, best_mse, color="red",
            marker="*", s=150, label="最佳迭代轮数")
plt.xlabel("迭代轮数")
plt.ylabel("Mean Squared Error")
plt.title("GBDT Learning Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.show()