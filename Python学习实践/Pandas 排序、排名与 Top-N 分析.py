import pandas as pd

df = pd.DataFrame({
    "student_id": [101, 102, 103, 104, 105, 106, 107, 108],
    "name": ["张三", "李四", "王五", "赵六", "孙七", "周八", "小明", "小红"],
    "class": ["A", "A", "A", "B", "B", "B", "C", "C"],
    "score": [85, 92, 78, 88, 76, 95, 92, 90],
    "study_hours": [5, 7, 4, 6, 3, 8, 5, 7]
})

df["rank_min"]=df["score"].rank(ascending=False,method="min")
df["rank_dense"]=df["score"].rank(ascending=False,method="dense")
df["class_rank"]=df.groupby("class")["score"].rank(ascending=False,method="min")
result=df[["class","name","score","class_rank"]].sort_values(by="score",ascending=False)
result_final=df[df["class_rank"]==1].sort_values(by="score",ascending=False)
print(result_final)

import matplotlib.pyplot as plt
class_mean = df.groupby("class")["score"].mean().reset_index()
# 在这里调用 plot() 绘制柱状图
plt.show()
