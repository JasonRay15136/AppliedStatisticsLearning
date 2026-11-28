import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({
    "student_id": [101, 102, 103, 104, 105, 106, 107, 108, 108, 109, 110, 111],
    "name": ["张三", "李四", "王五", "赵六", "孙七", "周八",
             "小明", "小红", "小红", "小刚", "小丽", "小强"],
    "class": [" A", "A", "A ", "B", "B", "B",
              "C", "C", "C", "C", "B", "A"],
    "gender": ["M", "F", "M", "F", "M", "F",
               "M", "F", "F", "M", "F", "M"],
    "score": ["85", "92", "78", "88", "76", "95",
              "92", "90", "90", "150", None, "70"],
    "study_hours": [5, 7, 4, 6, 3, 8, 5, 7, 7, 50, 6, None]
})
# Day 14 - Part 1: 数据质量检查与清洗

# 1. 数据初步探索
# TODO: head、shape、dtypes、缺失值、重复值
print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isna().sum())
print(df.duplicated().sum())
# 2. 基础清洗
# TODO: class 字符串清洗
# TODO: score 转数值
# TODO: 删除完全重复记录
df["class"]=df["class"].str.strip()
df["score"]=pd.to_numeric(df["score"],errors="coerce")
df=df.drop_duplicates()
# 3. 数据质量复查
# TODO: 检查 student_id 重复情况
print(df["student_id"].duplicated())
# 4. 清洗策略说明
# TODO: 在注释中解释 150 分、50 小时、缺失值
#score=150超出了成绩合法范围，必为异常值；study_hours=50不一定是录入错误，该数据是否真实需要与原数据核对；成绩缺失与学习时间缺失不应采用相同策略处理，因为极端值对各自的影响程度不同，极端值影响较小的可以均值填补，极端值影响大的应考虑剔除或者核实数据来源

# Part 2：异常值与缺失值

# 1. 标记不合法成绩
# TODO: 找出不在 0～100 范围内的成绩
# TODO: 将不合法成绩设为 NaN
df.loc[~((df["score"] >= 0) & (df["score"] <= 100)),"score"] = float("nan")
print(df)
# 2. 学习时长异常值检查
# TODO: describe()
print(df["study_hours"].describe())
# TODO: Q1、Q3、IQR
highest_study_hours=max(df["study_hours"])
lowest_study_hours=min(df["study_hours"])
Q1=df["study_hours"].quantile(0.25)
Q3=df["study_hours"].quantile(0.75)
IQR=Q3-Q1
lower_bound=Q1-1.5*IQR
upper_bound=Q3+1.5*IQR
outliers=df[(df["study_hours"]>upper_bound)|(df["study_hours"]<lower_bound)]
# TODO: 输出疑似异常记录
print(outliers)
# 3. 创建分析样本
# TODO: df_clean
df_clean=df.copy()
print(df_clean)
# TODO: df_complete
df_complete=df_clean[(~(df_clean["score"].isna()))&(~(df_clean["study_hours"].isna()))]
# TODO: 比较两个 DataFrame 的行数
print(df_clean.shape)
print(df_complete.shape)

#Part 3
df_grouped=df_clean.groupby("class")["score"].mean().sort_values(ascending=False)
print(df_grouped)
table1=pd.pivot_table(df_clean,values="score",index="class",columns="gender",aggfunc=["mean","max"])
print(table1)
table2=pd.crosstab(df_clean["class"],df_clean["gender"])
print(table2)
pearson=df_complete["score"].corr(df_complete["study_hours"],method='pearson', min_periods=1)
print(pearson)

#Part4
df_grouped.plot(x="class",y="score",kind="bar")
plt.title("Average Score by Class")
plt.show()
df_complete.plot(x="study_hours",y="score",kind="scatter")
plt.title("Study Hours vs Score")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.grid(alpha=0.3)
plt.show()
df_complete["score"].plot(kind="hist", bins=6)
plt.title("Distribution of Student Scores")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()
#结论：1.C班的平均成绩最高，其次是B班，最后A班；2.学习时长与成绩呈现正相关关系；3.学生成绩大多集中在92.5至95分，80分到82.5分之间出现断层现象