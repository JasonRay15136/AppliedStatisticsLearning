import pandas as pd

students = pd.DataFrame({
    "student_id": [101, 102, 103, 104, 105, 106],
    "name": ["张三", "李四", "王五", "赵六", "孙七", "周八"],
    "class": ["A", "A", "A", "B", "B", "B"]
})

scores = pd.DataFrame({
    "student_id": [101, 102, 103, 104, 105],
    "score": [85, 92, 78, 88, 76]
})

study = pd.DataFrame({
    "id": [101, 102, 103, 104, 105, 106],
    "study_hours": [5, 7, 4, 6, 3, 8]
})

result1=pd.merge(students,scores,on="student_id",how="left")
print(result1)
result2=pd.merge(result1,study,left_on="student_id",right_on="id",how="left")
print(result2)
result3=result2.groupby("class")[["score","study_hours"]].agg({"score":["mean","std"],"study_hours":"mean"}).reset_index()
print(result3)