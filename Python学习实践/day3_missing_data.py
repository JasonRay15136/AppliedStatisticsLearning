import pandas as pd
data={
    "name":["Alice", "Bob", "Charlie", "David", "Eva"],
    "score": [94, None, 76, None, 55]
}
df=pd.DataFrame(data)
print(df)
#原始非缺失成绩均值和标准差
df_mean=df["score"].mean()
df_std=df["score"].std()
print(f"原始数据均值：{df_mean}")
print(f"原始数据标准差：{df_std}")
#删除缺失值之后的均值和标准差
df_dropped = df.dropna()
df_droppedna_mean=df_dropped["score"].mean()
df_droppedna_std=df_dropped["score"].std()
print(f"删除缺失值后均值：{df_droppedna_mean}")
print(f"删除缺失值后标准差：{df_droppedna_std}")
#均值填补后的均值和标准差
mean_score=df["score"].mean()
df_filled=df.fillna({"score":mean_score})
df_filled_mean=df_filled["score"].mean()
df_filled_std=df_filled["score"].std()
print(f"缺失值填补后的均值：{df_filled_mean}")
print(f"缺失值填补后的标准差：{df_filled_std}")