# FER2013 人脸表情识别

默认实验用 DenseNet121 区分 **开心（happy）、中性（neutral）、惊讶（surprise）**。前期七分类实验用于探索哪些表情值得进一步研究。这里保留三类的原始含义，跳过 angry、disgust、fear、sad 的目录。原始图片、七分类标签和历史代码均保留。

这个任务假设输入属于上述三种表情之一。面对其他表情，三分类模型仍会给出三个候选中的一个，不能据此认定它能够识别所有情绪。

## 快速开始

推荐 Python 3.11 或 3.12。以下命令从项目根目录运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_densenet.py
```

程序优先读取 `data/fer2013`，找不到该目录时通过 KaggleHub 获取 `msambare/fer2013`，并由 torchvision 获取 ImageNet 权重。也可用 `--data-dir /path/to/fer2013` 指定目录，下面应包含 `train/<英文标签>/` 和 `test/<英文标签>/`。只提供三类文件夹也能运行默认实验。自动选择 CUDA、MPS 或 CPU，可用 `--device cpu` 等手动指定。

## 1.0.2 对照实验

查看[本次实验结果和逐图配对分析](experiments/1.0.2/README.md)。

要看单独训练三类是否有收益，先固定测试图片和可选标签。下面的命令依次训练三个模型，给七分类模型附加三种决策规则，共生成六组结果。

```bash
python compare_fer2013.py --epochs 4 --output runs/experiment
# 已有三组结果时，仅校验并重新汇总
python compare_fer2013.py --summarize runs/experiment
```

对照入口默认 4 轮，单独训练入口仍默认最多 30 轮。支持 `--seed`、`--per-class`、`--batch-size`、`--device` 和 `--data-dir`。快速实验使用 4 轮余弦退火，和从 30 轮计划中截取前 4 轮的学习率不同。

| 报告名 | 模型与决策 | 可直接配对的结果 |
| --- | --- | --- |
| `seven` | 识别七种具体表情 | 七分类基准，单独报告 |
| `paper` | 单独训练开心、中性、惊讶 | `seven_restricted` |
| `seven_restricted` | 七分类模型在论文三类图片上，只允许上述三个答案 | `paper` |
| `valence` | 从七类标签派生负向、中性、正向，直接训练三个输出 | `seven_valence_neutral` |
| `seven_valence_neutral` | 七分类概率分组求和，惊讶归中性 | `valence` |
| `seven_valence_positive` | 将惊讶改归正向，同步改变真实标签和概率分组 | 仅检查映射假设的影响 |

倾向实验的负向组包含愤怒、厌恶、恐惧、悲伤，正向组包含开心，中性组包含中性和惊讶。七类模型先计算每个具体表情的概率，再将同组概率相加，取概率总和最高的组。这些倾向标签来自人为映射，不能验证人物的真实感受。惊讶归正向时任务定义已经改变，不应据此挑选分数较高的分组。

对照入口统一用全部七类做去重和划分。七分类与倾向分类训练样本逐条相同，论文组取其中三类。每种原始表情默认取 1,000 个样本，因此倾向训练集的负向、中性、正向分别为 4,000、2,000、1,000 个。七分类比论文模型看到了更多图片，每轮更新次数也更多。比较反映这两套实际训练方案的差异，不能单独归因于输出层维度。

汇总前会核对各组配置、最低验证损失轮次、划分清单和预测文件。实验目录的 `comparison.csv` 给出测试分数，`comparison.png` 展示两组配对结果，`comparison.json` 另含最佳轮次验证结果和逐图配对计数。`direct_only` 表示只有直接训练的模型预测正确，`derived_only` 表示只有七分类模型派生的决策正确。正的 `accuracy_delta_pp` 表示直接训练的准确率较高，单位为百分点。

如需分别运行，可用下面的等效命令，再运行上方的 `--summarize`。

```bash
python build_densenet.py --classes 7 --epochs 4 --output runs/experiment/seven
python build_densenet.py --shared-split --epochs 4 --output runs/experiment/paper
python build_densenet.py --valence --epochs 4 --output runs/experiment/valence
```

## 1.0.1 独立训练与复评

| 实验 | 训练标签 | 测试图片 | 候选标签 |
| --- | --- | --- | --- |
| 默认论文实验 | 三类 | 开心、中性、惊讶 | 三类 |
| 七分类对照 | 七类 | 七类全部 | 七类 |
| 七分类附加对照 `restricted_3/` | 七类 | 开心、中性、惊讶 | 仅取对应三列 logits 后计算 softmax |

```bash
python build_densenet.py --prepare-only  # 仅检查数据划分，不启动训练
python build_densenet.py --classes 3 --output runs/paper
python build_densenet.py --classes 7 --output runs/seven
python build_densenet.py --evaluate runs/paper/best.pth --output runs/recheck
```

单独执行 `--classes 3` 只读取三个类别的文件夹。需要严格对齐七分类清单时请改用 `--shared-split`。复评时根据权重内保存的类别顺序识别任务，无须指定类别数。

## 实验设置

- 只使用 FER2013。原始三类 train 共 15,351 张（开心 7,215、中性 4,965、惊讶 3,171），test 共 3,838 张（1,774、1,233、831）。程序根据实际目录统计数量。
- 在本次核对的版本中，三类 test 中有 330 张能在三类 train 中找到字节完全一致的副本。程序只对所选类别做内容比对，保留完整的 test，在训练侧排除这些副本。训练目录内完全相同的图片只保留一份，标签冲突则整组排除。原文件均不改动。这种检查无法排除近似图或同一人的不同照片。
- 对清理后的 train 逐类预留约 20% 作验证集，固定随机种子 42。三类和七类用相同的排序与抽样规则，扩展类别时额外发现的跨类重复可能使训练样本略有不同。
- 划分后在训练集内每类取 1,000 张。数量充足时无放回抽样，不足时重复补足。用 `--per-class 0` 保留全部训练样本。验证集与测试集不做增强或重采样。
- 灰度图转 RGB，缩放至 224 × 224，按通道以 0.5 为均值和标准差归一化。仅训练时随机水平翻转、调整亮度和对比度、轻微平移与旋转。
- 使用 ImageNet 预训练的 DenseNet121，新分类头为 Dropout(0.5) 和线性层。第 1 轮只训练新分类头，从第 2 轮起同时微调 denseblock4 和 norm5。可用 `--freeze-epochs` 调整。
- 采用论文表 3.5 和第 3.5 节的配置。Adam，学习率 0.0001，批次大小 32，最多 30 轮，交叉熵含 0.1 标签平滑，余弦退火。按验证损失保存最佳权重，连续 3 轮未改善则早停。可用 `--trials 10` 开启 Optuna，仅在训练集和验证集上搜索学习率、批次大小和早停耐心值，之后用所选参数重新训练。
- 选定模型后才在原始 test 上评估，实际样本数以 `counts.json` 为准。测试集曾参与历史七分类实验的模型与类别选择，报告新结果时应披露这一点。若要独立验证泛化能力，需另备从未用于决策的样本。

## 结果与复查

每次运行新建结果目录，默认在 `runs/` 下按类别数和时间命名。指定 `--output` 时请使用尚不存在的目录，以免覆盖历史记录。

| 文件 | 内容 |
| --- | --- |
| `config.json`、`best.pth` | 类别顺序、训练配置、最佳轮次和权重。复评自动读取类别顺序 |
| `excluded.csv` | 训练目录内因与测试集重复、训练集内部重复或标注冲突而排除的文件及原因 |
| `splits.csv`、`counts.json`、`distribution.png` | 实际参与各阶段的图片、标签、数量与类别分布。过采样会产生重复的训练行 |
| `history.csv`、`curves.png` | 每轮训练与验证的 Loss、Accuracy、Macro-F1、Macro-AUC |
| `trials.csv` | 启用 Optuna 后每次试验的参数与最佳验证损失 |
| `test.json`、`predictions.csv` | 测试集汇总、分类报告、逐类 AUC、混淆矩阵、逐图标签及预测概率 |
| `confusion_matrix.png`、`roc.png` | 行为真实类别、列为预测类别的混淆矩阵，以及逐类 ROC 曲线 |

Accuracy 为正确样本占比。Macro-F1 为逐类 F1 的算术平均。Macro-AUC 使用每张图片的 softmax 概率，按 One-vs-Rest 逐类计算 ROC-AUC 后等权平均。历史七分类结果与论文中的数值不作为程序输出。

## 原实验与测试

- `legacy/build_densenet.py` 完整保留原版 MMAFEDB 与 FER2013 混合训练脚本。原 ResNet18 脚本 `build_Model.py`、三个 Notebook 和 Keras 模型也保留。旧的 `evaluate.ipynb` 评估七分类 ResNet18，新权重请用上文的 `--evaluate` 命令。
- 运行 `python -m unittest discover -s tests -v` 可用临时生成的图片离线检查两种模式。使用本地数据并指定 `--no-pretrained` 可跳过权重下载，此时从随机初始化开始训练整个网络，仅适合流程验证或独立对照。
