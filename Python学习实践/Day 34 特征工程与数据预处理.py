import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df=pd.read_csv("student-por.csv", sep=";")
print(df[["studytime","absences","failures"]].describe())
X=df[["studytime","absences","failures"]]
y=df["G3"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,shuffle=True)
scaler = StandardScaler()

X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)
print(np.mean(X_train_scaled,axis=0))
print(np.std(X_train_scaled,axis=0))
print(np.mean(X_test_scaled,axis=0))