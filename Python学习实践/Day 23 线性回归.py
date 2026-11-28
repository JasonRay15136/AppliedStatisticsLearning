import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import levene
df = pd.read_csv("student-por.csv", sep=";")

# 1. 建立 G3 关于 studytime 的 OLS 模型
model = smf.ols(formula="G3 ~ studytime", data=df)

# 2. 拟合模型
results = model.fit()

# 3. 输出统计摘要
print(results.summary())

# 1. 保存模型预测成绩
df["predicted_G3"] = results.fittedvalues

# 2. 保存残差
df["residual"] = df["G3"]-df["predicted_G3"]

# 3. 显示前10名学生的数据
print(df[[
    "studytime",
    "G3",
    "predicted_G3",
    "residual"
]].head(10))

# 绘制残差图
sns.scatterplot(data=df,x="predicted_G3",y="residual",alpha=0.3)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Fitted Values")
plt.ylabel("Residuals")
plt.title("Residuals vs Fitted Values")
plt.show()

#模型诊断
total_residual = df["residual"].sum()
residual_std = df.groupby("studytime")["residual"].std()
print(f"Total residual:{total_residual}")
print(f"The Standard Deviation of Residuals by studytimes:{residual_std}")

#Levene方差齐性检验
group1 = df.loc[df["studytime"] == 1, "residual"]
group2 = df.loc[df["studytime"] == 2, "residual"]
group3 = df.loc[df["studytime"] == 3, "residual"]
group4 = df.loc[df["studytime"] == 4, "residual"]
levene_result=levene(group1,group2,group3,group4,center="median")
print(levene_result)
