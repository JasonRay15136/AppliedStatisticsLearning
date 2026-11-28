import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split


def section(title):
    """为控制台输出增加易读的章节标题。"""
    print(f"\n{'=' * 16} {title} {'=' * 16}")


# 一、读取数据与检查变量
section("1. 数据读取与预处理")
df = pd.read_csv("student-por.csv", sep=";")
print(f"数据集形状（行, 列）：{df.shape}")
print(f"failures 的数据类型：{df['failures'].dtype}")
print(f"higher 的数据类型：{df['higher'].dtype}")
print(f"higher 的原始类别：{df['higher'].unique().tolist()}")

# 二元编码：yes -> 1，no -> 0（不是创建两列的独热编码）
df["higher_encoded"] = df["higher"].map({"yes": 1, "no": 0})
print("higher 编码前后对照（前5行）：")
print(df[["higher", "higher_encoded"]].head().to_string(index=False))
print("higher_encoded 类别计数：")
print(df["higher_encoded"].value_counts(dropna=False).to_string())
print(f"higher_encoded 缺失值数量：{df['higher_encoded'].isna().sum()}")

# 二、定义两个候选模型：算法相同，特征数量不同
section("2. 特征方案与训练测试划分")
X_two = df[["studytime", "absences"]]
X_four = df[["studytime", "absences", "failures", "higher_encoded"]]
y = df["G3"]

# 两次使用相同的随机种子和划分参数，保证对应相同的学生记录
X_two_train, X_two_test, y_two_train, y_two_test = train_test_split(
    X_two, y, test_size=0.2, random_state=42, shuffle=True
)
X_four_train, X_four_test, y_four_train, y_four_test = train_test_split(
    X_four, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"两特征模型：训练集 {X_two_train.shape}，测试集 {X_two_test.shape}")
print(f"四特征模型：训练集 {X_four_train.shape}，测试集 {X_four_test.shape}")
print(f"训练目标样本量：{len(y_four_train)}；测试目标样本量：{len(y_four_test)}")

# 三、训练四特征模型并计算各项指标
section("3. 四特征模型：拟合与测试集评价")
model_four = LinearRegression()
model_four.fit(X_four_train, y_four_train)
y_four_pred = model_four.predict(X_four_test)

print(f"测试集前5个预测值：{np.round(y_four_pred[:5], 3).tolist()}")
for feature, coef in zip(X_four.columns, model_four.coef_):
    print(f"回归系数 [{feature}]：{coef:.4f}")
print(f"截距：{model_four.intercept_:.4f}")

mae_four = mean_absolute_error(y_four_test, y_four_pred)
mse_four = mean_squared_error(y_four_test, y_four_pred)
rmse_four = np.sqrt(mse_four)
r2_four_train = model_four.score(X_four_train, y_four_train)
r2_four_test = model_four.score(X_four_test, y_four_test)
generalization_gap = r2_four_train - r2_four_test

# 基准预测必须使用训练集均值，不能用测试集均值构造预测
baseline_prediction = np.full(len(y_four_test), y_four_train.mean())
baseline_mae = mean_absolute_error(y_four_test, baseline_prediction)

print(f"测试集 MAE：{mae_four:.4f}")
print(f"测试集 MSE：{mse_four:.4f}")
print(f"测试集 RMSE：{rmse_four:.4f}")
print(f"训练集 R²：{r2_four_train:.4f}")
print(f"测试集 R²：{r2_four_test:.4f}")
print(f"泛化差距（训练 R² - 测试 R²）：{generalization_gap:.4f}")
print(f"训练均值基准模型 MAE：{baseline_mae:.4f}")
print(f"四特征线性回归模型 MAE：{mae_four:.4f}")

# 四、在训练集内部做五折交叉验证；两种方案使用同一组折
section("4. 训练集内五折交叉验证")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores_two = cross_val_score(
    LinearRegression(), X_two_train, y_two_train, cv=kf, scoring="r2"
)
scores_four = cross_val_score(
    LinearRegression(), X_four_train, y_four_train, cv=kf, scoring="r2"
)

for label, scores in (("两特征模型", scores_two), ("四特征模型", scores_four)):
    print(f"\n{label}各折验证 R²：{np.round(scores, 6).tolist()}")
    print(f"{label}平均验证 R²：{scores.mean():.4f}")
    print(f"{label}验证 R² 标准差（ddof=0）：{scores.std():.4f}")

section("5. 交叉验证结果对比")
print(f"平均 R² 提升（四特征 - 两特征）：{scores_four.mean() - scores_two.mean():.4f}")
print(f"四特征模型表现更好的折数：{int((scores_four > scores_two).sum())}/5")
print("解释：这体现本次划分下的预测性能差异，不证明新增变量具有因果效应。")
print("注意：交叉验证仅用于训练数据上的模型比较；不要反复用保留测试集选模型。")
