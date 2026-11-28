import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({
    "student_id": [101, 102, 103, 104, 105, 106, 107, 108],
    "name": ["张三", "李四", "王五", "赵六", "孙七", "周八", "小明", "小红"],
    "class": ["A", "A", "A", "B", "B", "B", "C", "C"],
    "score": [85, 92, 78, 88, 76, 95, 92, 90],
    "study_hours": [5, 7, 4, 6, 3, 8, 5, 7]
})
#part1 描述性统计
print(df["score"].mean())
print(df["score"].std())
print(df[df["score"]==df["score"].max()])
class_summary=df.groupby("class")["score"].mean().reset_index().sort_values(by="score", ascending=False)
print(class_summary)
#part2 三图升级
  #图一：班级平均成绩柱状图
class_summary.plot(x="class",y="score",kind="bar")
plt.title("Average Score by Class")
plt.show()
  #图二：班级分数学习时长散点图
df.plot(x="study_hours",y="score",kind="scatter")
plt.title("Study Hours vs Score")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.grid(alpha=0.3)
plt.show()
  #图三：成绩分布直方图
df["score"].plot(kind="hist", bins=6)
plt.title("Distribution of Student Scores")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

# 统计分析结论：
# A：C班平均成绩最高，不能认为C班教学质量最好，因为C班仅有2人，少于A、B两班各自三人，且每班样本数量太少，偶然性太大
# B：大致呈正相关关系，因为散点图只能说明两指标之间可能存在共同变化的表面的相关关系，并不代表一个变量导致另一个变量变化
# C：不应该，该生成绩不一定为异常值，应检查数据录入并进行相关统计检验以及进行深入调查
