import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import KFold, cross_val_score
#数据集读取
df = pd.read_csv("student-por.csv", sep=";")
print(f"数据集行列数（行，列）：{df.shape}")
#导入自变量和因变量
X=df[["studytime","absences"]]
y=df["G3"]
#输出训练集和测试集形状
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,shuffle=True)
print(f"自变量训练集行列数（行，列）：{X_train.shape}")
print(f"因变量训练集行列数（行，列）：{y_train.shape}")
print(f"自变量测试集行列数（行，列）：{X_test.shape}")
print(f"因变量测试集行列数（行，列）：{y_test.shape}")
#建立线性模型
model = LinearRegression()
model.fit(X_train,y_train)
model_y_test_predict = model.predict(X_test)
model_y_train_predict = model.predict(X_train)
print(f"预测成绩结果：{model_y_test_predict}")

#函数封装调用
def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true,y_pred)
    r2 = r2_score(y_true, y_pred)
    return mae,r2

def cross_validate_model(model, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv = cross_val_score(model,X,y,cv=kf,scoring="r2")
    cv_mean = cv.mean()
    cv_std = cv.std()
    return cv,cv_mean,cv_std

mae_test, r2_test = evaluate_model(y_test, model_y_test_predict)
print(f"测试集MAE：{mae_test}")
print(f"测试集R²：{r2_test}")

mae_train, r2_train = evaluate_model(y_train,model_y_train_predict)
print(f"训练集MAE：{mae_train}")
print(f"训练集R²：{r2_train}")

Gap = r2_train - r2_test
print(f"泛化差距：{Gap}")

cv_scores,cv_scores_mean,cv_scores_std = cross_validate_model(model, X_train, y_train)
print(f"五折交叉验证分数：{cv_scores}")
print(f"五折交叉验证分数均值：{cv_scores_mean}")
print(f"五折交叉验证分数标准差：{cv_scores_std}")