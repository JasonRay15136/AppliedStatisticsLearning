import pandas as pd

df = pd.DataFrame({
    "student_id": [101, 102, 103, 104, 105, 106, 106, 107],
    "name": [" 张三", "李四 ", "王五", "赵六", "孙七", "周八", "周八", "小明"],
    "class": ["A", "A", "A", "B", "B", "B", "B", "C"],
    "score": ["85", "92", "unknown", "88", "76", "95", "95", "81"],
    "study_hours": [5, 7, 4, 6, None, 8, 8, 50]
})
df=df.drop_duplicates()
df["name"]=df["name"].str.strip()
df["score"]=pd.to_numeric(df["score"],errors="coerce")
print(df)
analysis_df=df[(~df["score"].isna())&(~df["study_hours"].isna())]
print(analysis_df)

corr_with_50 = analysis_df["score"].corr(analysis_df["study_hours"])
print(f"Test A:{corr_with_50}")

analysis_without_50=df[(~df["score"].isna())&(~df["study_hours"].isna())&(df["study_hours"]!=50)]
corr_without_50=analysis_without_50["score"].corr(analysis_without_50["study_hours"])
print(f"Test B:{corr_without_50}")
