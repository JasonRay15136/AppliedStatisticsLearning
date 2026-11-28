import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import levene
df = pd.read_csv("student-por.csv", sep=";")

# 1. 建立 G3 关于 studytime 的 OLS 模型
model1 = smf.ols(formula="G3 ~ studytime", data=df)
model2 = smf.ols(formula="G3 ~ studytime+absences", data=df)

# 2. 拟合模型
results1 = model1.fit()
print(results1)
results2 = model2.fit()

# 3. 输出统计摘要
print(results1.summary())
print(results2.summary())
print("************************************************************************")

#模型比较（F检验）
F_test_compare=results2.compare_f_test(results1)
print(F_test_compare)

#Pearson相关系数比较
pearson_corr=df["studytime"].corr(df["absences"],method="pearson")
print(f"Pearson correlation:{pearson_corr}")

#VIF计算
vif=(1-pearson_corr**2)**(-1)
print(f"VIF:{vif}")
