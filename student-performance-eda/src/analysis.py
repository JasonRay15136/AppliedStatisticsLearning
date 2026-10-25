from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "student-por.csv"

df = pd.read_csv(DATA_PATH, sep=";")
print("*****************************数据表参数*****************************")
#查看前5行
print(df.head())
#查看数据形状
print(df.shape)
#查看各列的数据类型
print(df.dtypes)
#检查每列缺失值数量
print("每列缺失值数量：",df.isna().sum())
print("完全重复的行数：", df.duplicated().sum())
#分组统计
print("*****************************分组统计*****************************")
group_stats = df.groupby("studytime")["G3"].agg(["count","mean","median","std","min","max"])
print(group_stats)

#学习时间分布检查
print("*****************************学习时间分布检查*****************************")
print(df["studytime"].value_counts().sort_index(ascending=False))

#正态性检查
print("*****************************正态性检查*****************************")
from scipy.stats import shapiro
for group, scores in df.groupby("studytime")["G3"]:
    # 对 scores 执行 Shapiro-Wilk 检验
    result1=shapiro(scores)
    # 输出 group、W statistic、p-value
    print(f"学习时间组 {group}: W={result1.statistic:.4f}, p={result1.pvalue:.4g}")

#方差齐性检查
print("*****************************方差齐性检查*****************************")
from scipy.stats import levene
samples = []
for group, scores in df.groupby("studytime")["G3"]:
    samples.append(scores)
print(levene(*samples,center="median"))

#各组方差输出
print("*****************************G3各组方差*****************************")
print(df.groupby("studytime")["G3"].var())

#经典单因素ANOVA
print("*****************************经典单因素ANOVA*****************************")
from scipy.stats import f_oneway
print(f_oneway(*samples))

#Kruskal–Wallis 检验
print("*****************************Kruskal–Wallis 检验*****************************")
from scipy.stats import kruskal
print(kruskal(*samples))

#Tukey HSD检验
print("*****************************Tukey HSD检验*****************************")
from statsmodels.stats.multicomp import pairwise_tukeyhsd
print(pairwise_tukeyhsd(endog=df["G3"],groups=df["studytime"],alpha=0.05))

#计算效应量 η²
grand_mean = df["G3"].mean()
SS_total=((df["G3"]-grand_mean)**2).sum()
print(f"SS total:{SS_total}")
SS_between=((df.groupby("studytime")["G3"].count()*(df.groupby("studytime")["G3"].mean()-grand_mean)**2)).sum()
print(f"SS between:{SS_between}")
Effect_Size=SS_between/SS_total
print(f"Effect Size:{Effect_Size}")

#绘制箱线图
sns.boxplot(data=df,x="studytime",y="G3",order=[1,2,3,4])
plt.title("Final Grade by Study Time")
plt.xlabel("Study Time Category")
plt.ylabel("Final Grade (G3)")
plt.tight_layout()
plt.savefig(PROJECT_ROOT / "figures" / "grade_by_studytime.png", dpi=300)
plt.show()
#绘制条形图
plt.figure()
sns.countplot(data=df,x="studytime",order=[1, 2, 3, 4])
plt.title("Number of Students by Study Time")
plt.xlabel("Study Time Category")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(PROJECT_ROOT / "figures" / "studytime_counts.png", dpi=300)
plt.show()
