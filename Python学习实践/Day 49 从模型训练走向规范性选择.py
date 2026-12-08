import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,mean_absolute_error,root_mean_squared_error,r2_score
from sklearn.ensemble import GradientBoostingRegressor

df = pd.read_csv("student-por.csv", sep=";")
X = df[["studytime", "absences", "failures"]]
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#内部划分,重新实验
X_train_new, X_val, y_train_new, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42
)
print("训练集：", X_train_new.shape)
print("验证集：", X_val.shape)
print("测试集：", X_test.shape)

#重新训练模型
gbdt = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=1,
    loss="squared_error",
    random_state=42
)
gbdt.fit(X_train_new, y_train_new)
staged_mse = []

for i, (prediction_train, prediction_val) in enumerate(
    zip(
        gbdt.staged_predict(X_train_new),
        gbdt.staged_predict(X_val)
    ),
    start=1
):
    mse_train = mean_squared_error(y_train_new, prediction_train)
    mse_val = mean_squared_error(y_val, prediction_val)

    staged_mse.append({
        "迭代轮数": i,
        "训练集MSE": mse_train,
        "验证集MSE": mse_val
    })

result = pd.DataFrame(staged_mse)
print(result.to_string(index=False))

#最终模型训练
X_final=pd.concat([X_train_new,X_val])
y_final=pd.concat([y_train_new,y_val])
final_model = GradientBoostingRegressor(
    n_estimators=32,
    learning_rate=0.1,
    max_depth=1,
    loss="squared_error",
    random_state=42
)
final_model.fit(X_final, y_final)
final_y_predict = final_model.predict(X_test)
final_mse = mean_squared_error(y_test,final_y_predict)
final_rmse = root_mean_squared_error(y_test,final_y_predict)
final_mae = mean_absolute_error(y_test,final_y_predict)
final_r2 = r2_score(y_test,final_y_predict)
print("最终MSE：",final_mse)
print("最终RMSE：",final_rmse)
print("最终MAE：",final_mae)
print("最终R²：",final_r2)