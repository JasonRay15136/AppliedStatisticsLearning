import pandas as pd
df = pd.DataFrame({
    "student_id": [101, 102, 103, 104, 105, 106, 107, 108],
    "name": ["张三", "李四", "王五", "赵六", "孙七", "周八", "小明", "小红"],
    "class": ["A", "A", "A", "B", "B", "B", "C", "C"],
    "score": [85, 92, 78, 88, 76, 95, 92, 90],
    "study_hours": [5, 7, 4, 6, 3, 8, 5, 7]
})
#part1
class_summary=df.groupby("class")["score"].agg(mean_score="mean",max_score="max",min_score="min",student_count="count")
class_summary = (class_summary.reset_index().sort_values(by="mean_score", ascending=False))
print(class_summary)
#part2
excellent_students=df[df["score"]>=90].sort_values(by="score",ascending=False)
print(excellent_students)
#part3
class_top_students=df[df.groupby("class")["score"].rank(ascending=False,method="min")==1].sort_values(by=["class","score"],ascending=[True,False])
print(class_top_students)
