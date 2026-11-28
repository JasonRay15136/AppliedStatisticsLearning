import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

df = pd.read_csv("student-por.csv", sep=";")
X = df[["studytime", "absences", "failures"]]
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
tree_model = DecisionTreeRegressor(
    max_depth=2,
    random_state=42
)

tree_model.fit(X_train, y_train)
y_train_pred = tree_model.predict(X_train)
y_test_pred = tree_model.predict(X_test)

residuals_train = y_train - y_train_pred
residuals_test = y_test - y_test_pred
train_residual_df = pd.DataFrame({
    "Actual": y_train,
    "Predicted": y_train_pred,
    "Residual": residuals_train
})
test_residual_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_test_pred,
    "Residual": residuals_test
})

print(train_residual_df.head(10))
print(train_residual_df["Residual"].describe())

#训练集残差
plt.figure(figsize=(8, 5))
plt.scatter(
    y_train_pred,
    residuals_train
)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Values")
plt.ylabel("Train Residuals")
plt.title("Residual Plot")
plt.show()
#测试集残差
plt.figure(figsize=(8, 5))
plt.scatter(
    y_test_pred,
    residuals_test
)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Values")
plt.ylabel("Test Residuals")
plt.title("Residual Plot")
plt.show()

print(test_residual_df["Residual"].describe())
print(
    "测试集残差均值：",
    test_residual_df["Residual"].mean()
)

#不同学生群体误差分析：failures
test_residual_df = test_residual_df.join(X_test)
test_residual_df["Abs_Residual"] = (
    test_residual_df["Residual"].abs()
)
error_by_failure = test_residual_df.groupby("failures").agg(
    sample_size=("Residual", "count"),
    mean_residual=("Residual", "mean"),
    MAE=("Abs_Residual", "mean"),
    error_std=("Residual", "std")
)
print(error_by_failure)
#不同学生群体误差分析：studytime
test_residual_df_2 = test_residual_df.copy()
test_residual_df_2["Abs_Residual"] = (
    test_residual_df_2["Residual"].abs()
)
error_by_studytime = test_residual_df_2.groupby("studytime").agg(
    sample_size=("Residual", "count"),
    mean_residual=("Residual", "mean"),
    MAE=("Abs_Residual", "mean"),
    error_std=("Residual", "std")
)
print(error_by_studytime)
#双变量交叉分组
error_cross = test_residual_df.groupby(
    ["studytime", "failures"]
).agg(
    sample_size=("Residual", "count"),
    MAE=("Abs_Residual", "mean"),
    mean_residual=("Residual", "mean")
)
print(error_cross)