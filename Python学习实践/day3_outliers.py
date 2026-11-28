import pandas as pd
data={
    "name":["Alice", "Bob", "Charlie", "David", "Eva", "Frank"],
    "score":[94, 86, 76, 68, 55, 1000]
}
df=pd.DataFrame(data)
print(df["score"].mean())
print(df["score"].median())

Q1=df["score"].quantile(0.25)
Q3=df["score"].quantile(0.75)
IQR=Q3-Q1
lower_bound=Q1-1.5*IQR
upper_bound=Q3+1.5*IQR
outliers=df[(df["score"]>upper_bound)|(df["score"]<lower_bound)]
print(outliers)