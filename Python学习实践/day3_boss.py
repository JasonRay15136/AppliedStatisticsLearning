import pandas as pd
data = {
    "name": ["Alice", "Bob", "Charlie", "David", "Eva",
             "Frank", "Grace", "Henry", "Ivy", "Jack"],
    "score": [94, 86, None, 68, 55, 91, 100, None, 47, 500]
}

df = pd.DataFrame(data)
print(df)
print(df.shape)
print(df.columns)
print(df.describe())
print(df["score"].isna().sum())

df_no_outlier=df[((df["score"]<=100) & (df["score"]>=0))| (df["score"].isna())]
clean_mean=df_no_outlier["score"].mean()
print(clean_mean)

df_final=df_no_outlier.fillna({"score":clean_mean})
print(df_final)
final_students_number=len(df_final["name"])
print(f"Final students number:{final_students_number}")
total_score=df_final["score"].sum()
print(f"Total score:{total_score}")
average_score=total_score/final_students_number
print(f"Average score:{average_score}")
stand_error=df_final["score"].std()
print(f"Stand error:{stand_error}")
highest_score=max(df_final["score"])
lowest_score=min(df_final["score"])
print(f"Highest score:{highest_score}")
print(f"Lowest score:{lowest_score}")
passed_students_number=len(df_final[df_final["score"]>=60])
print(f"Passed students number:{passed_students_number}")
failed_students_number=len(df_final[df_final["score"]<60])
print(f"Failed students number:{failed_students_number}")
pass_rate=(passed_students_number/len(df_final["name"]))*100
print(f"Pass rate:{pass_rate:.2f}%")
