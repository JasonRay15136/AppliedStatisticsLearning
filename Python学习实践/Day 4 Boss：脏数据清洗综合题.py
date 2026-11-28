import pandas as pd

data = {
    "name": [" Alice ", "Bob", "Charlie", "David", "Eva", "Bob"],
    "score": ["94", "86", "unknown", "68", None, "86"],
    "age": ["23", "25", "24", "22", "26", "25"]
}

df = pd.DataFrame(data)
print("===================================================")
print(df)
print("===================================================")
print(df.dtypes)
print("===================================================")
print(df.isna().sum())
print("===================================================")
print(df.duplicated().sum())
print("===================================================")
df_dropped_duplicate=df.drop_duplicates().copy()
df_dropped_duplicate["score"] =pd.to_numeric(df_dropped_duplicate["score"],errors="coerce")
df_dropped_duplicate["age"] =pd.to_numeric(df_dropped_duplicate["age"],errors="coerce")
mean_score=df_dropped_duplicate["score"].mean()
df_clean=df_dropped_duplicate.fillna({"score":mean_score})
print(df_clean)
print(df_clean.dtypes)
print(df_clean.isna().sum())
print(df_clean.duplicated().sum())
df_clean["name"] = df_clean["name"].str.strip()
print(df_clean)
