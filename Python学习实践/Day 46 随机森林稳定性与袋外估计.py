import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("student-por.csv", sep=";")
X = df[["studytime", "absences", "failures"]]
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1. 创建随机森林模型
rf_oob = RandomForestRegressor(
    n_estimators=100,
    oob_score=True,
    random_state=42
)

# 2. 训练模型
rf_oob.fit(X_train,y_train)

# 3. 输出 OOB R²
print("OOB R²：", rf_oob.oob_score_)

# 4. 计算测试集预测
y_pred = rf_oob.predict(X_test)

# 5. 输出测试集 R²
print("测试集 R²：", r2_score(y_test,y_pred))

print("训练集 G3：")
print(y_train.describe())
print("测试集 G3：")
print(y_test.describe())
print("训练集 failures 分布：")
print(X_train["failures"].value_counts(normalize=True))
print("测试集 failures 分布：")
print(X_test["failures"].value_counts(normalize=True))

seeds = [21, 42, 66, 88, 100]
results = []
for seed in seeds:

    # 1. 重新划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=seed
    )

    # 2. 创建模型
    model = RandomForestRegressor(
        n_estimators=100,
        oob_score=True,
        random_state=42
    )

    # 3. 训练模型
    model.fit(X_train,y_train)

    # 4. 计算测试集 R²
    y_test_predict = model.predict(X_test)
    print(f"测试集R²：{r2_score(y_test,y_test_predict)}")

    # 5. 保存结果
    results.append({
        "seed": seed,
        "OOB R²": model.oob_score_,
        "Test R²": r2_score(y_test,y_test_predict)
    })
print(pd.DataFrame(results))