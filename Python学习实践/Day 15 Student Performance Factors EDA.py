import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#数据读取
df = pd.read_csv("StudentPerformanceFactors.csv")
#数据表特征输出
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print("====================================================")
#数据预处理
print(df.isna().sum())
print(df.duplicated().sum())
print(df.dtypes)
print(df["Gender"].value_counts())
print(df["Exam_Score"].max())
print(df["Exam_Score"].min())
print("====================================================")
print(df["Exam_Score"].describe())
print(df.groupby("Motivation_Level")["Exam_Score"].mean())
print(df[["Hours_Studied","Exam_Score"]].corr())
print("====================================================")
#直方图
df["Exam_Score"].plot(kind="hist", bins=20)
plt.title("Distribution of Student Scores")
plt.xlabel("Exam Score")
plt.ylabel("Frequency")
plt.figure(figsize=(8,5))
plt.show()
#箱线图
df.boxplot(
    column="Exam_Score",
    by="Motivation_Level"
)
plt.show()
#资源因素分析
print(df.groupby("Access_to_Resources")["Exam_Score"].mean())
#相关系数矩阵及热力图
numeric_df = df.select_dtypes(include=["number"])
corr_matrix = numeric_df.corr()
print(corr_matrix)
plt.figure(figsize=(10,8))
sns.heatmap(corr_matrix,annot=True,cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
#研究父母参与度与考试成绩
print("*****************************************************************************")
df.boxplot(
    column="Exam_Score",
    by="Parental_Involvement"
)
plt.show()
print(df.groupby("Parental_Involvement")["Exam_Score"].describe())
#假设检验
from scipy.stats import f_oneway
high = df[df["Parental_Involvement"]=="High"]["Exam_Score"]
medium = df[df["Parental_Involvement"]=="Medium"]["Exam_Score"]
low = df[df["Parental_Involvement"]=="Low"]["Exam_Score"]
result = f_oneway(high,medium,low)
print(result)