import pandas as pd

df = pd.DataFrame({
    "name": ["张三", "李四", "王五", "赵六", "孙七", "周八", "小明", "小红"],
    "class": ["A", "A", "A", "B", "B", "B", "C", "C"],
    "score": [85, 92, 78, 88, 76, 95, 81, 90],
    "study_hours": [5, 7, 4, 6, 3, 8, 5, 7]
})

result=df[(~df["class"].isin(["B"]))&(df["score"].between(80,92))&(~(df["study_hours"]<5))].sort_values(by="score",ascending=False)
print(result)