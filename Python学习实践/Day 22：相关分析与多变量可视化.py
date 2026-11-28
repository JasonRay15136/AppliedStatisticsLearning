import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("student-por.csv", sep=";")

# 1. Pearson 相关系数
pearson_r = df["absences"].corr(df["G3"],method="pearson")

# 2. Spearman 相关系数
spearman_r = df["absences"].corr(df["G3"],method="spearman")

# 3. 输出结果
print("Pearson:", pearson_r)
print("Spearman:", spearman_r)

# 4.散点图绘制
sns.scatterplot(data=df,x=df["absences"],y=df["G3"],alpha=0.3)
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade (G3)")
plt.title("Absences vs Final Grade")
plt.show()

# 暂时排除缺勤次数超过30次学生
df_temporary=df[df["absences"]<=30]
temporary_pearson_r = df_temporary["absences"].corr(df_temporary["G3"],method="pearson")
temporary_spearman_r = df_temporary["absences"].corr(df_temporary["G3"],method="spearman")
print("Temporary Pearson:", temporary_pearson_r)
print("Temporary Spearman:", temporary_spearman_r)

# 相关系数热力图
corr_matrix = df[["studytime","absences","G3"]].corr(method="spearman")
print(corr_matrix)
sns.heatmap(data=corr_matrix,annot=True)
plt.title("Spearman Correlation Matrix")
plt.show()
