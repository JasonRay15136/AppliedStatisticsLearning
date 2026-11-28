from sklearn.linear_model import Ridge,LinearRegression
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,r2_score

df = pd.read_csv("student-por.csv", sep=";")

X = df[["studytime", "absences", "failures"]]
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#岭回归模型构建及模型评估
alpha = 100
ridge_model = Ridge(alpha)
ridge_model.fit(X_train_scaled,y_train)
y_test_predict_by_ridge = ridge_model.predict(X_test_scaled)
print(f"选用岭回归估计且alpha={alpha}时，测试集MAE：{mean_absolute_error(y_test,y_test_predict_by_ridge)}")
print(f"选用岭回归估计且alpha={alpha}时，测试集R²：{r2_score(y_test,y_test_predict_by_ridge)}")
print(f"选用岭回归估计且alpha={alpha}时，回归系数:{ridge_model.coef_}")
print(f"选用岭回归估计且alpha={alpha}时，截距：{ridge_model.intercept_}")

#最小二乘模型构建及模型评估
ols_model = LinearRegression()
ols_model.fit(X_train_scaled,y_train)
y_test_predict_by_ols = ols_model.predict(X_test_scaled)
print(f"选用ols估计时，测试集MAE：{mean_absolute_error(y_test,y_test_predict_by_ols)}")
print(f"选用ols估计时，测试集R²：{r2_score(y_test,y_test_predict_by_ols)}")
print(f"选用ols估计时，回归系数:{ols_model.coef_}")
print(f"选用ols估计时，截距：{ols_model.intercept_}")