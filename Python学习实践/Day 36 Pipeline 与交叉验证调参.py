import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

df = pd.read_csv("student-por.csv", sep=";")

X = df[["studytime", "absences", "failures"]]
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

alphas = [0.1, 1, 10, 100]
best_alpha = None
best_score = float("-inf")
for alpha in alphas:
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha))
    scores = cross_val_score(estimator=pipeline, X=X_train, y=y_train, cv=5, scoring="r2")
    if scores.mean() > best_score:
        best_score = scores.mean()
        best_alpha = alpha
    print(f"\n当前alpha={alpha}")
    print(f"五折R²：{scores}")
    print(f"平均R²：{scores.mean()}")
    print(f"R²标准差：{scores.std()}")
print(f"最佳alpha：{best_alpha}")
print(f"最佳平均R²：{best_score}")

final_pipeline = make_pipeline(StandardScaler(), Ridge(best_alpha))
final_pipeline.fit(X_train, y_train)
y_pred = final_pipeline.predict(X_test)
MAE = mean_absolute_error(y_test, y_pred)
R2 = r2_score(y_test, y_pred)
print(f"final MAE:{MAE}")
print(f"final R²:{R2}")