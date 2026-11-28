import pandas as pd
messy_data = {
    "name": ["Alice", "Bob", "Charlie", "David"],
    "score": ["94", "86", "unknown", "68"]
}

messy_df = pd.DataFrame(messy_data)
messy_df["score"] = pd.to_numeric(messy_df["score"],errors="coerce")
mean_score=messy_df["score"].mean()
messy_df_filled=messy_df.fillna({"score":mean_score})
print(messy_df_filled)
print(messy_df_filled.dtypes)
print(messy_df_filled.isna().sum())

sorted_df = messy_df_filled.sort_values(by="score",ascending=False)
sorted_df = sorted_df.reset_index(drop=True)
print(sorted_df)