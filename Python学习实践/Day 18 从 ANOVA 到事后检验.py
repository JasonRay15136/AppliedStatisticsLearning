import pandas as pd
import statsmodels.stats.multicomp as ssm
data = {
    "study_group": (
        ["Low"] * 5
        + ["Medium"] * 5
        + ["High"] * 5
    ),
    "score": [
        60, 65, 68, 62, 70,
        72, 75, 78, 74, 80,
        82, 85, 88, 90, 86
    ]
}
#Tukey HSD检验
df = pd.DataFrame(data)
result_Tukey_HSD=ssm.pairwise_tukeyhsd(df["score"],df["study_group"], alpha=0.05)
print(result_Tukey_HSD)

grand_mean = df["score"].mean()
group_stats = df.groupby("study_group")["score"].agg(
    ["mean", "count"]
)
SS_total =((df["score"]-grand_mean)**2).sum()
SS_between =(df.groupby("study_group")["score"].count()*(df.groupby("study_group")["score"].mean()-grand_mean)**2).sum()
eta_squared = SS_between/SS_total
print("Eta squared:", eta_squared)
#Kruskal–Wallis 检验
from scipy.stats import kruskal
low_score = df.loc[df["study_group"] == "Low", "score"]
medium_score = df.loc[df["study_group"] == "Medium", "score"]
high_score = df.loc[df["study_group"] == "High", "score"]
result_Kruskal_Wallis=kruskal(low_score,medium_score,high_score)
print(result_Kruskal_Wallis)
#Shapiro-Wilk正态性检验
from scipy.stats import shapiro

result_low = shapiro(low_score)
result_medium = shapiro(medium_score)
result_high = shapiro(high_score)

print("Low:", result_low)
print("Medium:", result_medium)
print("High:", result_high)

#Levene 方差齐性检验
from scipy.stats import levene
result_levene = levene(low_score,medium_score,high_score,center="median")
print(result_levene)
print(df.groupby("study_group")["score"].var())