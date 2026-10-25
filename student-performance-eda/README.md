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