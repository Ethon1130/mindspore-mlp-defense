# 在线购物会话购买意向预测（MindSpore / 西瓜书课程项目）

## 答辩版速览

这次实验回答两个问题。一是 MindSpore MLP 和逻辑回归、决策树、随机森林在同一测试集上的表现怎样。二是去掉与交易有关的 `PageValues` 后，MLP 还能保留多少预测能力。

- [答辩 PPT](答辩材料/在线购物购买意向预测_展示优化版.pptx)
- [逐页答辩稿与备答](答辩材料/在线购物购买意向预测_答辩稿优化版.docx)
- [原有模型对比](results/metrics.csv) · [新增消融结果](results/pagevalues_ablation.csv)

在仓库根目录依次运行以下命令。

    python -m pip install -r requirements.txt
    python run_all.py
    python run_ablation.py

答辩版新增实验已在 Windows、Python 3.12、MindSpore 2.11.0 的 CPU 环境运行。`run_all.py --skip-cv` 可快速演示原模型对比，五折汇总可直接查看仓库里的结果表。

### 去掉 PageValues 的消融实验

`PageValues` 与交易有关，单看全特征成绩很难判断模型有多依赖它。实验保留相同的 7,811 / 1,953 / 2,441 条分层划分和训练配置，两组都从头训练，各自在验证集上按 F1 选阈值，再对同一测试集评分。

| 配置 | 编码维数 | 验证集所选阈值 | 测试 F1 | 测试 ROC-AUC | 测试 PR-AUC（AP） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 保留 PageValues | 74 | 0.705 | 0.6752 | 0.9242 | 0.7191 |
| 去掉 PageValues | 73 | 0.570 | 0.4125 | 0.7683 | 0.3480 |

去掉该特征后，F1 下降约 0.26，ROC-AUC 下降约 0.16。这说明在这次划分下模型对该特征有明显依赖。下文的 0.6595 是原项目保存的全特征基线。消融表用这次同一环境下从头训练的两组结果计算差值。

PPT 中的 PR-AUC 使用平均精确率 AP。以上结果来自单次固定划分，说明该特征在本次实验中的影响。删除 `PageValues` 后也仍然用了会话全程汇总信息。验证进站早期预测需要指定预测时点，并按当时能拿到的数据重建特征。

原项目与已有基线结果来自 [Aurora-agent/Mindspore_MLP](https://github.com/Aurora-agent/Mindspore_MLP)。数据来自 C. Sakar 和 Y. Kastro 发布的 [UCI Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

---

用 MindSpore 从零实现一个 MLP，对电商会话是否最终产生购买（`Revenue`）做二分类，并与 scikit-learn 的逻辑回归、决策树、随机森林做同一套协议下的对比。项目覆盖西瓜书第 2、3、4、5、8 章，规模适中，适合 10 分钟答辩（其中 PPT 6 分钟）。

**一句话总结**：在不平衡的会话数据上，MindSpore MLP 的 F1（0.660）与决策树/随机森林接近，召回率高于两个树模型、仅次于逻辑回归；ROC-AUC/PR-AUC 仅次于随机森林。5 折交叉验证 F1 = 0.658 ± 0.032、AUC = 0.915 ± 0.012，结果稳定。

---

## 1. 数据集与任务

| 项目 | 内容 |
|---|---|
| 数据集 | UCI Machine Learning Repository, id=468, *Online Shoppers Purchasing Intention* |
| 来源 | <https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention> |
| 规模 | 原始 12,330 条；去掉 125 条完全重复后 **12,205 条** |
| 特征 | 17 个（10 个数值 + 7 个类别），one-hot 后 74 维 |
| 标签 | `Revenue`：本次会话是否购买；正类 1,908 条，占 **15.6%** |
| 任务 | 二分类，重点考察不平衡数据下的评估与阈值选择 |

数据集由 Sakar 等人整理，原始论文使用 MLP 与 LSTM 做购买意向预测：

> Sakar, C.O., Polat, S.O., Katircioglu, M., Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908.

**任务边界（答辩时主动说明）**：这是一份“会话级汇总”数据，`PageValues`、`ExitRates` 等特征描述的是整个会话的行为，因此模型更接近“会话结束/近实时的购买意向识别”，不是严格的“会话开始前预测”。如果要做事前预警，需要只使用会话前段特征，这是后续改进方向。

### 与西瓜书章节的对应

| 西瓜书 | 项目中的体现 |
|---|---|
| 第 2 章 模型评估 | 分层训练/验证/测试、P/R/F1、ROC-AUC、PR-AUC、5 折交叉验证 |
| 第 3 章 线性模型 | 逻辑回归基线（`class_weight="balanced"`） |
| 第 4 章 决策树 | 决策树基线（`max_depth=6`） |
| 第 5 章 神经网络 | **MindSpore MLP 主线模型** |
| 第 8 章 集成学习 | 随机森林基线（300 棵树） |
| 第 6/7 章 | 未使用，主动控制答辩内容，避免“什么都讲一点” |

---

## 2. 目录结构

```
project/
├─ config.py              # 路径、特征列表、超参数、随机种子
├─ data.py                # 下载、去重、分层划分、预处理（fit 只在训练集）
├─ models.py              # MindSpore MLP + sklearn 基线
├─ train_ms.py            # MindSpore 训练循环、早停、嵌套 5 折 CV
├─ evaluate.py            # 指标、阈值扫描、全部图表
├─ run_all.py             # 一键复现入口
├─ requirements.txt
├─ README.md
├─ data/raw/
│  └─ online_shoppers_intention.csv
└─ results/
   ├─ metrics.csv         # 测试集指标（阈值在验证集上选）
   ├─ cv_metrics.csv      # 5 折逐折指标
   ├─ cv_summary.csv      # 5 折均值 ± 标准差
   ├─ run_info.json       # 数据规模、超参数、运行时间
   ├─ run_log.txt         # 完整运行日志
   ├─ figures/            # 9 张实验图
   └─ models/
      ├─ mlp_final.ckpt
      ├─ preprocessor.joblib
      └─ feature_names.txt
```

---

## 3. 环境与运行

本项目已在以下环境跑通：

- Windows 11，CPU（无 GPU）
- Python 3.11.15
- MindSpore 2.11.0
- numpy 1.26.4 / pandas 3.1.1 / scikit-learn 1.9.1 / matplotlib 3.11.2 / seaborn 0.13.2

在仓库根目录创建虚拟环境，或使用已有 Python 环境安装依赖。运行命令见上方速览。

常用参数：

```bat
python run_all.py --skip-cv       :: 跳过 5 折 CV，约 13 秒，适合快速检查
python run_all.py --force-download
```

完整运行约 **57 秒**（CPU），结束后查看：

- `results/metrics.csv`：各模型测试集指标
- `results/cv_summary.csv`：MLP 的 5 折均值 ± 标准差
- `results/figures/`：全部图表
- `results/run_info.json`：本次运行的配置与数据规模

> 可复现性说明：代码固定了 NumPy / MindSpore 随机种子，并开启 `ms.set_deterministic(True)`。但 CPU 上并行浮点归约仍会带来小幅波动，重跑时 F1/AUC 通常在 ±0.01 左右变化，阈值可能因验证集 F1 平台区而移动。5 折 CV 的均值 ± 标准差更能代表稳定性。

---

## 4. 方法

### 4.1 预处理

- 删除 125 条完全重复样本，避免训练/测试之间出现重复泄漏。
- 10 个数值特征：`StandardScaler` 标准化。
- 7 个类别特征：`Month`、`OperatingSystems`、`Browser`、`Region`、`TrafficType`、`VisitorType`、`Weekend`，做 one-hot；编码后共 74 维。
- **预处理器只在训练集上 `fit`**，再 `transform` 验证集和测试集，避免预处理泄漏。

### 4.2 数据划分

- 分层划分：**64% 训练 / 16% 验证 / 20% 测试**。
- 训练集 7,811 条，验证集 1,953 条，测试集 2,441 条（正类 382 条）。
- 主模型稳定性：在 80% 的训练池（9,764 条）上做 **嵌套 5 折 CV**——内层验证集用于早停和阈值选择，外层折验证集只用于报告指标。

### 4.3 MindSpore MLP（主线）

```
74 → Dense(64) → ReLU → Dropout(0.2)
   → Dense(32) → ReLU → Dropout(0.2)
   → Dense(1) → sigmoid
```

- 损失：`nn.BCEWithLogitsLoss(pos_weight=5.40)`；`pos_weight = N_neg / N_pos`，只由训练折计算。
- 优化器：Adam，学习率 `1e-3`，weight decay `1e-4`，batch size 64。
- 训练：`ms.value_and_grad` 手写训练循环，最多 100 epoch；以验证集 ROC-AUC 早停（patience=12），恢复最佳 epoch 的参数。
- 运行模式：PyNative + CPU；手写循环便于逐 epoch 早停、恢复最佳参数和自定义 `pos_weight`。若要上昇腾/Graph 模式，可改用 `nn.TrainOneStepCell` 或 `ms.Model`。
- 本次运行最佳 epoch = 25，验证集 AUC = 0.910。
- sklearn 只用于预处理、基线模型和指标计算；**MLP 的前向、损失、反向和参数更新全部由 MindSpore 完成**。

### 4.4 基线模型

| 模型 | 关键设置 | 对应章节 |
|---|---|---|
| LogisticRegression | `class_weight="balanced"`，max_iter=3000 | 第 3 章 |
| DecisionTree | `max_depth=6`，`min_samples_leaf=20`，`class_weight="balanced"` | 第 4 章 |
| RandomForest | 300 棵树，`min_samples_leaf=2`，`class_weight="balanced_subsample"` | 第 8 章 |
| DummyMajority | 永远预测多数类 | 用来展示 accuracy 陷阱 |

### 4.5 不平衡与阈值

- 正类只占 15.6%，因此不把 accuracy 作为主指标。
- 训练时用 `pos_weight` 提高正类损失权重。
- 在**验证集**上把阈值从 0.05 扫到 0.95（步长 0.005），取 F1 最大的阈值；**测试集只在最后评估一次**。
- 报告阈值无关的 ROC-AUC / PR-AUC，以及选定阈值下的 P/R/F1 和混淆矩阵。

---

## 5. 实验结果

### 5.1 测试集指标（阈值在验证集上选择）

| 模型 | 阈值 | 准确率 | 精确率 | 召回率 | F1 | F1@0.5 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyMajority | 0.500 | 0.8435 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1565 |
| LogisticRegression | 0.545 | 0.8652 | 0.5515 | **0.7435** | 0.6332 | 0.6301 | 0.9103 | 0.6645 |
| DecisionTree | 0.785 | 0.8910 | 0.6408 | 0.6911 | 0.6650 | 0.6265 | 0.9100 | 0.6745 |
| RandomForest | 0.530 | **0.9000** | **0.6896** | 0.6571 | **0.6729** | **0.6736** | **0.9264** | **0.7285** |
| **MindSporeMLP** | 0.755 | 0.8828 | 0.6048 | 0.7251 | 0.6595 | 0.6336 | 0.9196 | 0.7078 |

> 加粗为该列最优值。RF 在多数指标上最优；LR 召回最高，但精确率最低（0.5515），F1 只有 0.6332。

### 5.2 主模型 5 折交叉验证（嵌套协议）

| 指标 | 5 折均值 ± 标准差 |
|---|---:|
| Accuracy | 0.8888 ± 0.0077 |
| Precision | 0.6343 ± 0.0264 |
| Recall | 0.6868 ± 0.0691 |
| F1 | 0.6576 ± 0.0323 |
| ROC-AUC | 0.9149 ± 0.0122 |
| PR-AUC | 0.7093 ± 0.0227 |

### 5.3 怎么读这些结果

1. **Accuracy 会骗人**：Dummy 永远预测“不购买”，准确率 84.35%，但 F1 = 0。MLP 的准确率只比它高约 4 个百分点，F1 却从 0 提升到 0.66。
2. **RF 的综合排序能力最好**：ROC-AUC 0.9264、PR-AUC 0.7285 均为最高；树模型在表格数据上依然是很强的基线。
3. **MLP 更偏向召回**：召回 0.7251，高于 DT（0.6911）和 RF（0.6571），但低于 LR（0.7435）。LR 是用大量误报换召回（精确率 0.5515，F1 0.6332）；MLP 的精确率 0.6048、F1 0.6595，平衡得更好。如果业务上“漏掉一个潜在买家”的代价高于“多发一张优惠券”，可以在 MLP 基础上继续降低阈值；如果更怕误报，RF 的精确率最高（0.6896）。
4. **MLP 与树模型在同一水平**：F1 与 DT/RF 相差约 0.005–0.013，AUC/PR-AUC 均高于 LR/DT，仅次于 RF，说明 MindSpore 实现是有效的。
5. **阈值确实有影响**：MLP 的 F1 从 0.5 阈值下的 0.6336 提升到 0.755 阈值下的 0.6595；DT 从 0.6265 提升到 0.6650。
6. **CV 结果稳定**：F1 0.658 ± 0.032、AUC 0.915 ± 0.012；召回率折间波动较大（±0.069），说明阈值和折间分布对召回更敏感。

---

## 6. 图表清单与用途

| 文件 | 内容 | 建议用途 |
|---|---|---|
| `01_class_distribution.png` | 正负类分布（84.4% / 15.6%） | 讲“为什么不用 accuracy” |
| `02_numeric_correlation.png` | 数值特征相关性热图 | 讲特征与 EDA，不必细讲 |
| `03_model_comparison.png` | Accuracy / F1 / ROC-AUC / PR-AUC 对比 | 结果页主图 |
| `04_roc_curves.png` | 四个模型的 ROC 曲线 | 讲排序能力，RF/MLP 接近 |
| `05_pr_curves.png` | Precision-Recall 曲线 | 不平衡数据更该看 PR |
| `06_confusion_matrices.png` | 四个模型在选定阈值下的混淆矩阵 | 讲误报/漏报的业务含义 |
| `07_threshold_curve.png` | MLP 的阈值-F1/P/R 曲线 | 讲阈值怎么选、为什么不是 0.5 |
| `08_training_curve.png` | MLP 训练/验证损失与验证 AUC | 讲早停、过拟合控制 |
| `09_rf_importance.png` | 随机森林特征重要性 Top 15 | 讲 `PageValues`、`ExitRates` 等强特征 |

6 分钟 PPT 不建议放 9 张图；推荐只用 **01、03、07**（必要时加 05 或 06）。

---

## 7. 原版 PPT 结构参考

| 时间 | 幻灯片 | 内容 | 建议图/表 |
|---|---|---|---|
| 0:00–0:40 | 1. 封面与问题 | 题目、任务：预测会话是否购买；价值：精准营销/优惠券投放 | 标题 + 一句话问题 |
| 0:40–1:30 | 2. 数据与难点 | 12,205 条、17 特征、正类 15.6%；accuracy 陷阱 | `01_class_distribution.png` |
| 1:30–2:40 | 3. 方法总览 | 预处理（标准化 + one-hot，只在训练集 fit）、64/16/20 划分、MLP 结构 | 流程图 + 网络结构 |
| 2:40–3:40 | 4. MindSpore 实现 | `nn.Cell`、`BCEWithLogitsLoss(pos_weight)`、Adam、早停、阈值扫描 | 10 行关键代码 |
| 3:40–5:10 | 5. 实验结果 | RF 排序最好；MLP 召回高于树模型、F1 接近树模型；CV 稳定；阈值影响 | 结果表 + `03_model_comparison.png` + `07_threshold_curve.png` |
| 5:10–6:00 | 6. 结论与局限 | MLP 达到强基线水平；会话级特征的边界；未来工作 | 3 条结论 + 2 条局限 |

10 分钟答辩 = 6 分钟展示 + 4 分钟提问。PPT 上每页只留一个结论，细节放讲稿。

### 讲稿要点（可直接背）

- **开场**：“我们做的是电商会话购买意向预测。数据里只有 15.6% 的会话最终购买，所以准确率会骗人——全猜‘不买’就有 84.4%。”
- **方法**：“我们把 10 个数值特征标准化、7 个类别特征 one-hot，预处理器只在训练集上拟合。主模型是 MindSpore 手写的两层 MLP，用 `pos_weight` 处理不平衡，验证集早停，再在验证集上扫阈值。”
- **结果**：“随机森林的 AUC 和 PR-AUC 最高，说明树模型在表格数据上很强；我们的 MLP 召回率高于两个树模型，F1 与树模型只差 0.005–0.013，而且比逻辑回归更均衡。5 折 CV 的 F1 是 0.658±0.032，结果是稳的。”
- **收尾**：“这个项目的重点不是刷 SOTA，而是把西瓜书第 2/3/4/5/8 章串成一条完整、可复现的流水线，并在 MindSpore 上把经典 MLP 跑通、跑稳。”

---

## 8. 答辩问答准备

**Q1：为什么不用 accuracy 作为主指标？**
A：正类只占 15.6%。Dummy 全猜“不购买”就有 84.35% 准确率，但 F1=0、召回=0。所以我们看 F1、ROC-AUC、PR-AUC 和混淆矩阵。

**Q2：AUC 0.92 是不是有泄漏？**
A：我们做了三件事：删除 125 条完全重复样本；预处理器只在训练集 fit；阈值只在验证集选、测试集只评估一次。AUC 高主要来自 `PageValues`、`ExitRates`、`ProductRelated_Duration` 等强特征（RF 重要性图可佐证）。

**Q3：`PageValues` 算不算“未来信息”？**
A：它是会话级汇总特征，严格说更接近“会话结束/近实时”的意向识别，不是会话开始前的预测。我们在 README 和 PPT 里主动说明了这个边界；如果要做严格的事前预警，需要只用会话前段特征，这是后续工作。

**Q4：为什么 MLP 没有明显超过随机森林？**
A：表格数据上树模型本来就很强；我们的 MLP 与 RF 的 F1 只差 0.013，AUC 只差 0.007，召回比 RF 高（0.725 vs 0.657）。项目目标是平台实现和完整流程，不是刷 SOTA；这个对比本身就是实验结论。

**Q5：阈值 0.755 怎么来的？会不会过拟合验证集？**
A：在验证集上从 0.05 到 0.95 扫描，取 F1 最大；测试集没有参与选阈值。验证集 F1 在 0.6–0.8 区间比较平，阈值在平台区内移动对 F1 影响很小；如果业务成本变化，可以按代价矩阵重新选。

**Q6：`pos_weight=5.40` 怎么算的？**
A：训练折里负样本数 / 正样本数 ≈ 5.40；它让正类样本的损失权重更高，缓解“全猜负类”的倾向。

**Q7：5 折 CV 具体怎么做？**
A：在 80% 训练池上分 5 折；每折再切出内层验证集做早停和阈值选择，外层折验证集只用于报告。这样阈值和早停都没有碰外层评估数据。

**Q8：为什么用 one-hot，不用 embedding？**
A：类别特征基数不大，one-hot 后只有 74 维，CPU 训练很快；embedding 会增加参数量和讲解成本，收益不明显。

**Q9：MindSpore 具体做了什么？**
A：`nn.Cell` 定义 MLP，`nn.Dense/ReLU/Dropout` 搭网络，`nn.BCEWithLogitsLoss(pos_weight=...)` 做损失，`nn.Adam` 更新，`ms.value_and_grad` 手写训练循环，验证集 AUC 早停并恢复最佳参数。sklearn 只做预处理、基线和指标。

**Q10：有没有过拟合？**
A：MLP 只有两层、加了 Dropout 0.2 和 weight decay，并按验证集 AUC 早停；训练/验证曲线在 `08_training_curve.png`，测试集与 5 折 CV 的差距也在 0.01–0.02 内。

**Q11：业务上怎么用？**
A：输出的是购买概率，可按概率排序做 top-k 投放；阈值按“漏报成本 vs 误报成本”定。上线前需要时间外验证和 A/B 测试，不能直接拿这份 2018 年公开数据当生产模型。

**Q12：数据是 2018 年的，会不会太老？**
A：这是公开基准数据集，适合课程项目复现和对比；我们强调的是可迁移的流程（预处理、不平衡、阈值、CV、MindSpore 实现）。真实业务应换用近期数据并做时间切分。

---

## 9. 局限与改进

1. **任务边界**：会话级汇总特征包含整段会话信息，不是严格的事前预测；可改用会话前段特征，或序列模型（LSTM/Transformer）。
2. **单数据集**：只在一个电商站点的 2018 年数据上验证，没有时间外测试；分布漂移未知。
3. **模型深度**：MLP 没有做系统调参，也没有做概率校准；RF 仍是综合排序最强的模型。
4. **代价敏感**：目前只用了 `pos_weight` 和 F1 阈值；真实业务应按误报/漏报成本构造代价矩阵。
5. **可解释性**：MLP 本身没有特征重要性；目前用 RF 的 Gini 重要性作为代理，后续可用 SHAP/permutation importance。
6. **重复样本**：已删除 125 条完全重复，但可能仍有近似重复；更严格的做法是按会话/用户分组划分。

---

## 10. 两人分工建议

| 角色 | 负责内容 | 答辩时讲什么 |
|---|---|---|
| A（数据/基线） | `data.py`、`evaluate.py` 的 EDA 与基线、图表 01/02/03/09 | 数据与不平衡、基线设置、结果对比 |
| B（MindSpore/实验） | `models.py` 的 MLP、`train_ms.py`、5 折 CV、阈值、图表 04–08 | MLP 结构、MindSpore 训练循环、早停与阈值 |
| 共同 | `run_all.py` 联调、README、PPT、互相提问演练 | 一人主讲，一人负责 Q&A 补位 |

建议答辩前至少完整重跑一次 `python run_all.py`，确认本机结果与 README 中的数字方向一致（允许 ±0.01 波动）。

---

## 11. 复现与产物

```bat
python run_all.py
```

产物：

- `results/metrics.csv`：测试集指标（含阈值、混淆矩阵计数）
- `results/cv_metrics.csv` / `cv_summary.csv`：5 折逐折与汇总
- `results/run_info.json`：数据规模、超参数、最佳 epoch、运行时间
- `results/run_log.txt`：完整终端日志
- `results/figures/01–09*.png`：9 张图
- `results/models/mlp_final.ckpt`：MindSpore 模型参数
- `results/models/preprocessor.joblib`：预处理管线
- `results/models/feature_names.txt`：74 维特征名

如果数据下载失败，可手动从 UCI 下载 zip，把其中的 `online_shoppers_intention.csv` 放到 `data/raw/` 后重跑。
