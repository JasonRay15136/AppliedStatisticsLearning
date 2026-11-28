import pandas as pd

df = pd.DataFrame({
    "name": ["张三", "李四", "王五", "赵六", "孙七", "周八", "小明", "小红"],
    "class": ["A", "A", "A", "B", "B", "B", "C", "C"],
    "gender": ["M", "F", "M", "F", "M", "F", "M", "F"],
    "score": [85, 92, 78, 88, 76, 95, 92, 90],
    "study_hours": [5, 7, 4, 6, 3, 8, 5, 7]
})
#part1
score_summary=pd.pivot_table(df,values="score",index="class",columns="gender",aggfunc=["mean","max"])
class_mean=df.groupby("class")["score"].mean().sort_values(ascending=False)
print(score_summary)
print(class_mean)
#part2
gender_count=pd.crosstab(df["class"],df["gender"])
print(gender_count)
gender_ratio=pd.crosstab(df["class"],df["gender"],normalize="index")
print(gender_ratio)
#part3
  #A.C班平均成绩最高，为91；
  #B.不能，因为每个班人数极少，而且影响成绩的因素不止学习时长一个变量；
  #C.不能，NaN表示成绩缺失。0表示成绩存在但为0，是两种不同的状态，该班级与性别组合没有观测值