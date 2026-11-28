import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("student-por.csv", sep=";")
#箱线图
sns.boxplot(data=df,x=df["studytime"],y="G3")
plt.title("Box plot of studytime and G3")
plt.show()
#频数分布直方图
sns.histplot(data=df,x=df["G3"],bins=20)
plt.title("Distribution of Final Grades(G3)")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Frequency")
plt.show()

print(df["G3"].describe())
print(df["G3"].skew())

# 第一步：统计 G3 为0的学生人数
n_zero = (df["G3"]==0).sum()
# 第二步：计算原始偏度
skew_before = df["G3"].skew()
# 第三步：筛选出 G3 不等于0的学生
df_nonzero = df[df["G3"]!=0]
# 第四步：重新计算偏度
skew_after = df_nonzero["G3"].skew()

print("Number of zero grades:", n_zero)
print("Skewness before:", skew_before)
print("Skewness after:", skew_after)

#95%置信区间图
sns.pointplot(data=df,x=df["studytime"],y=df["G3"],errorbar=("ci", 95))
plt.title("各组学习时长G3 95%置信区间图")
plt.xlabel("studytime")
plt.ylabel("G3")
plt.show()