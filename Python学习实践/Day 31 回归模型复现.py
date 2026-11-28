import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score

df=pd.read_csv("student-por.csv", sep=";")
print(df.shape)

X=df[["studytime","absences"]]
y=df["G3"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,shuffle=True)
model = LinearRegression()
model.fit(X_train,y_train)
y_train_predict = model.predict(X_train)
y_test_predict = model.predict(X_test)

def evaluate_model(y_true,y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mae, r2

MAE_train,r2_train = evaluate_model(y_train,y_train_predict)
MAE_test,r2_test = evaluate_model(y_test,y_test_predict)
print(f"训练集MAE：{MAE_train}")
print(f"测试集MAE：{MAE_test}")
print(f"训练集R²：{r2_train}")
print(f"测试集R²：{r2_test}")
