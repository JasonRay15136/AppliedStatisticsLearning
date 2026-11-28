import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
df = pd.read_csv("student-por.csv", sep=";")
print(df.shape)
X=df[["studytime","absences"]]
y=df["G3"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,shuffle=True)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
#创建模型
model=LinearRegression()
model.fit(X_train,y_train)
y_predict=model.predict(X_test)
print(y_predict[:5])
print(model.coef_)
print(model.intercept_)
#计算MAE、MSE、RMSE
mae=mean_absolute_error(y_test,y_predict)
print(f"sklearn内置函数计算MAE结果：{mae:.4f}")
mse=mean_squared_error(y_test,y_predict)
print(f"sklearn内置函数计算MSE结果：{mse:.4f}")
rmse=mse**0.5
print(f"sklearn内置函数计算RMSE结果：{rmse:.4f}")
#计算R²及泛化差距
r2_train = model.score(X_train,y_train)
r2_test = model.score(X_test, y_test)
print(f"model.score计算训练集R²：{r2_train:.4f}")
print(f"model.score计算测试集R²：{r2_test:.4f}")
Gap = r2_train-r2_test
print(f"泛化差距：{Gap:.4f}")
#与基准模型比较
train_mean=y_train.mean()
base_array=np.full(len(y_test), train_mean)
base_mae=mean_absolute_error(y_test,base_array)
print(f"基准模型MAE:{base_mae:.4f} vs 线性模型MAE:{mae:.4f}")
