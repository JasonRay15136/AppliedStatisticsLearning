import pandas as pd

df = pd.DataFrame({
    "class": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
    "name": ["张三", "李四", "王五",
             "赵六", "孙七", "周八",
             "小明", "小红", "小刚"],
    "score": [85, 92, 78, 88, 76, 95, 81, 90, 87],
    "study_hours": [5, 7, 4, 6, 3, 8, 4, 7, 6]
})
result=df.groupby("class")[["score","study_hours"]].agg({"score":["mean", "std", "max", "min"],"study_hours":["mean","max"]}).reset_index().sort_values(by=("score","mean"),ascending=False)
print(result)