# 学生学习时间与葡萄牙语课程成绩的探索性数据分析——基于 UCI Student Performance 数据集

## 项目目的
基于UCI Student Performance 数据集进行探索性数据分析，旨在探究学生学习时间（studytime）与最终成绩（G3）的相关关系。

## 数据来源

数据集：UCI Machine Learning Repository — Student Performance
本项目使用文件：student-por.csv（葡萄牙语课程数据）

官方页面：https://archive.ics.uci.edu/dataset/320/student-performance

studytime 为每周学习时间的有序类别，类别编号不代表精确小时数。
G3 为期末课程成绩。
## 数据概况
本研究选取的UCI Student Performance 数据集涵盖了学校（school）、性别（sex）、学习时间（studytime）与最终成绩（G3）等33项数值型、分类型指标，共649条。使用 Pandas 检查后，未发现其识别的缺失值及完全重复行。

## 主要发现

1. 单因素 ANOVA 与 Kruskal–Wallis 检验均检出四个学习时间类别之间
   的成绩差异。两种检验分别关注均值差异与秩分布差异，含义并不完全相同。

2. Tukey HSD 检验显示，类别1与其余三个类别、类别2与类别3的平均成绩
   差异显著；类别2与类别4、类别3与类别4的平均成绩差异未达到显著水平。

3. 单因素 ANOVA 的效应量 η² 约为0.0688，即学习时间类别对应的组间
   变异约占成绩总变异的6.88%。

4. 各组样本量不均衡，且部分组的正态性检验显著。
   ANOVA 和 Tukey HSD 的结果应结合这些条件谨慎解释。

5. 本项目属于观察性数据的探索分析，未控制其他潜在混杂因素，
   不能据此推断学习时间对成绩的因果影响。

## 运行方法
在 student-performance-eda 文件夹中打开终端，执行：

```bash
python -m pip install -r requirements.txt
python src/analysis.py
```

运行前，请确认 data/student-por.csv 已就位。
脚本会输出数据检查和统计分析结果，并将两张图片保存至 figures 文件夹。
关闭第一张图的窗口后，程序会继续绘制第二张图。

## 图表展示

### 不同学习时间类别的成绩分布

![成绩箱线图](figures/grade_by_studytime.png)

### 不同学习时间类别的样本量

![样本量柱状图](figures/studytime_counts.png)

## 机器学习基础阶段

在原有葡萄牙语课程 EDA 基础上，使用每周学习时间类别（studytime）、缺勤次数（absences）与既往不及格次数（failures）预测期末成绩 G3。新比较使用 649 行，排除 G1、G2。缺勤的统计截止时间影响实际使用场景，本实验仅作回顾性预测。

### 运行与复现

在本目录使用 Python 3.11.17。常规安装使用原有 requirements.txt，复现本次运行可用下列命令。历史入口按相邻的仓库目录寻找原脚本。Windows Conda 用户请在已激活的环境中运行。

```sh
python -m pip install -r requirements-tested.txt
python run.py eda
python run.py history
python run.py cv
python -m unittest discover -s tests -v
```

原 EDA 入口仍可直接运行。EDA 会重绘两张图。history 以无窗口模式执行原脚本，重新生成 15 份文本日志；cv 重新生成三张 CSV。原始数据路径相对于项目定位。主要数值依赖及并行库的实测版本见 requirements-tested.txt。

### 历史实验与复跑

原有预处理位于 src/analysis.py 和仓库的 Python学习实践 目录。前者读取分号文件并核对缺失和重复，后者的 Day 34 在训练集上拟合标准化器。Day 51 的数学课程模块化练习使用另一个数据文件，未参与以下实验。

| 学习记录 | 核对内容 | 本次复跑记录 |
|---|---|---|
| Day 23–31 | 简单、多元线性回归、模型诊断与评价；Day 31 仅用 studytime 和 absences | [Day 31](results/history/day31.txt) |
| Day 34–39 | 标准化、岭回归、交叉验证与网格搜索、Lasso、Elastic Net | [岭回归](results/history/day37.txt)、[Lasso](results/history/day38.txt)、[Elastic Net](results/history/day39.txt) |
| Day 40、42、43 | 树深、成本复杂度剪枝、残差诊断 | [剪枝](results/history/day42.txt)、[诊断](results/history/day43.txt) |
| Day 44–46 | 随机森林参数、特征解释、袋外估计与多种划分种子 | [参数](results/history/day44.txt)、[解释](results/history/day45.txt)、[稳定性](results/history/day46.txt) |
| Day 47–48 | 手写梯度提升、与 sklearn 对照、逐轮学习曲线；在 Day 47 脚本中复现 | [逐轮输出](results/history/day47.txt) |
| Day 49 | 先从训练集再划验证集，检查验证 MSE 曲线，再合并训练与验证样本拟合 | [验证曲线与最终评价](results/history/day49.txt) |

这些日志由原脚本在本次环境重新生成。Day 37 以训练集五折 R² 选出 Ridge 的 alpha=10，原划分测试 MAE 为 2.203；Day 42 剪枝树测试 R² 为 −0.0155。两个结果均保留。Day 47–48 曾用测试曲线观察最佳轮数；Day 49 的脚本固定使用 32 轮。复跑 Day 49 的 100 轮曲线，验证 MSE 最低出现在 32 轮，验证 MSE 为 6.916744。历史测试数据曾参与探索，不能用这些分数证明独立泛化性能。

### 新实验：统一嵌套交叉验证

外层随机五折，每行恰好作为验证样本一次；内层随机三折按最低 RMSE 选择参数，选定后在整个外层训练折重拟合。各模型共用外层划分，随机种子为 42。正则化模型在管道内拟合标准化器。候选参数见 [benchmark.py](src/benchmark.py)。均值基线只使用对应训练折的 G3 均值。

下表汇总各模型全部 649 个折外预测。MAE 和 RMSE 单位均为成绩分数。合并计算的 R² 与各折 R² 的简单平均可能不同。

| 模型 | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean | 2.411 | 3.236 | -0.005 |
| OLS | 2.154 | 2.920 | 0.182 |
| Ridge | 2.153 | 2.920 | 0.182 |
| Lasso | 2.154 | 2.922 | 0.180 |
| ElasticNet | 2.153 | 2.923 | 0.180 |
| Tree | 2.194 | 2.923 | 0.180 |
| Forest | 2.162 | 2.866 | 0.212 |
| GBDT | 2.128 | 2.871 | 0.209 |

随机森林的 RMSE 最低，GBDT 的 MAE 最低。两者的 RMSE 相差约 0.005 分，一次五折划分不足以确定稳定的优胜模型。结果描述当前课程样本内的预测表现；跨学校或不同学年的预测仍需额外数据验证。

[结果汇总](results/cv/summary.csv) · [每折得分和选定参数](results/cv/folds.csv) · [逐行折外预测](results/cv/predictions.csv)。row 为 CSV 去除表头后的零基行号。测试会核对每种模型的折外覆盖、共同划分、实际成绩和汇总指标。
