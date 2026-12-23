# 基于深度学习的文本分类系统设计

综合课程设计 II —— 自然语言处理方向（必做部分）  
数据集：IMDB Movie Reviews（二分类情感分析）  
模型：TF-IDF + Logistic Regression、TextCNN、BiLSTM  
代码仓库：https://github.com/slxn1101/text-classification

## 项目简介

本项目完成课程设计必做内容的完整流程：

- IMDB 数据获取、文本清洗、分词、停用词过滤、词干提取、分层划分与数据概览。
- TF-IDF + 逻辑回归基线模型，在验证集上手动调参。
- TextCNN 与 BiLSTM 两种深度模型，在验证集上手动调参。
- 测试集统一评估：Accuracy、Macro-F1、混淆矩阵、ROC/AUC。
- 典型误分类样本分析与改进建议。
- 可运行代码仓库、实验报告、答辩 PPT 和 AI 使用声明。

本次只完成必做内容，不包含 BERT 微调、Word2Vec/GloVe 消融、模型融合、交叉验证等选做扩展。

## 实验结果摘要

测试集为官方 25,000 条评论，正负类别各 12,500 条；测试集仅在最终评估时使用一次。

| 模型 | 验证 Macro-F1 | 测试 Accuracy | 测试 Macro-F1 | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 0.8968 | 0.8954 | 0.8954 | 0.8954 | 0.8954 | 0.9605 |
| TextCNN | 0.8704 | 0.8692 | 0.8692 | 0.8692 | 0.8692 | 0.9433 |
| BiLSTM | 0.8584 | 0.8551 | 0.8549 | 0.8577 | 0.8551 | 0.9337 |

结论：TF-IDF + LR 基线取得最佳测试 Macro-F1 和 AUC。TextCNN 与 BiLSTM 从零训练，在 22,500 条训练数据上出现过拟合，未能超过强基线；该结果和误差分析在报告中有详细讨论。

## 项目结构

```text
text-classification/
├─ README.md
├─ requirements.txt
├─ AI_USE.md
├─ .gitignore
├─ configs/
│  └─ config.yaml                  # 数据、模型、训练与调参配置
├─ data/
│  ├─ 下载说明.md
│  ├─ raw/                         # IMDB 原始文件（不入库）
│  └─ processed/                   # 预处理后的 CSV（不入库）
├─ src/
│  ├─ preprocess.py                # 下载、清洗、分词、划分、数据概览
│  ├─ data.py                      # 数据读取、词表与 Dataset
│  ├─ models.py                    # TextCNN、BiLSTM
│  ├─ train_baseline.py            # TF-IDF + LR 基线训练与调参
│  ├─ tune_deep.py                 # TextCNN/BiLSTM 手动调参实验
│  ├─ train_deep.py                # 深度模型训练、早停、日志
│  ├─ evaluate.py                  # 测试集统一评估与误差分析
│  ├─ make_figures.py              # 从已保存预测结果重绘图表
│  ├─ predict.py                   # 单条文本预测示例
│  ├─ run_all.py                   # 一键复现脚本
│  ├─ generate_report.py           # 生成 report.docx
│  ├─ generate_slides.py           # 生成 slides.pptx
│  └─ utils.py                     # 路径、随机种子、JSON 工具
├─ results/
│  ├─ logs/                        # 训练日志、调参记录
│  ├─ figures/                     # 结果图表
│  ├─ metrics/                     # 验证/测试指标、预测结果、误差分析
│  └─ checkpoints/                 # 模型权重与词表（不入库）
└─ report/
   ├─ report.docx
   ├─ report.pdf
   ├─ slides.pptx
   └─ slides.pdf
```

## 实验环境

- 操作系统：Windows 11
- CPU / 内存：AMD Ryzen 7 8845H / 约 24 GB
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）
- Python：3.10.21（Conda 环境 `nlp`）
- PyTorch：2.6.0+cu124，CUDA 12.4
- 主要依赖：scikit-learn 1.7.2、NLTK 3.10.3、NumPy 2.2.6、Matplotlib 3.10.9、python-docx 1.2.0、python-pptx 1.0.2

完整依赖见 `requirements.txt`。

## 数据说明

IMDB 数据集会在首次运行 `src/preprocess.py` 时自动下载到 `data/raw/aclImdb/`。详细来源、目录结构与许可说明见 `data/下载说明.md`。

- 官方训练集 25,000 条：分层划分为 22,500 条训练集、2,500 条验证集，`seed=42`。
- 官方测试集 25,000 条：仅用于最终评估。
- 预处理后的 `train.csv`、`val.csv`、`test.csv` 位于 `data/processed/`，由脚本自动生成，不提交到 Git。

## 快速开始

创建并激活环境（示例）：

```bash
conda create -n nlp-classification python=3.10 -y
conda activate nlp-classification
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

运行完整流程：

```bash
python src/preprocess.py
python src/train_baseline.py
python src/tune_deep.py
python src/train_deep.py --model textcnn --exp-name textcnn
python src/train_deep.py --model bilstm --exp-name bilstm
python src/evaluate.py
python src/make_figures.py
```

也可以使用一键脚本：

```bash
python src/run_all.py --skip-preprocess
python src/run_all.py --skip-preprocess --with-tuning
```

生成报告和 PPT：

```bash
python src/generate_report.py
python src/generate_slides.py
```

`report/report.docx` 可通过 Microsoft Word 导出为 `report/report.pdf`；`report/slides.pptx` 可通过 PowerPoint 导出为 `report/slides.pdf`。仓库中已保留生成的 PDF 预览版本。

## 单条文本预测示例

```bash
python src/predict.py --text "This movie is not perfect, but it is very enjoyable and moving." --model baseline_lr
```

支持 `baseline_lr`、`textcnn`、`bilstm` 三种模型，需要先完成训练生成对应检查点。

## 关键实验设置

- 文本预处理：去 HTML/URL/特殊字符、小写化、正则英文分词、NLTK 停用词（保留否定词）、Porter 词干提取。
- 词表：仅从训练集构建，`min_freq=2`，最大 50,000，实际词表大小 32,459；`max_len=256`。
- 基线：TF-IDF 1-2 gram，`max_features=100000`，`min_df=2`，`sublinear_tf=True`，`C` 搜索 `[0.1, 0.5, 1, 2, 4, 8]`，最优 `C=8`。
- TextCNN：embedding 128，filters 100，kernels `[2,3,4]`，dropout 0.3，AdamW lr=1e-3。
- BiLSTM：embedding 128，hidden 128，1 层双向 LSTM，dropout 0.5，AdamW lr=1e-3。
- 训练控制：batch=64，最大 10 轮，早停耐心 2，ReduceLROnPlateau（factor=0.5，patience=1），梯度裁剪 1.0，权重衰减 1e-4；按验证 Macro-F1 保存最佳检查点。
- 随机种子固定为 42；所有拟合仅使用训练集，测试集不参与任何调参。

## 主要图表与结果文件

- `results/figures/data_overview.png`：数据集类别分布与 token 长度分布
- `results/figures/baseline_tuning.png`：基线验证集调参曲线
- `results/figures/model_comparison.png`：三种模型测试集指标对比
- `results/figures/confusion_matrices.png`：三种模型混淆矩阵
- `results/figures/roc_curves.png`：三种模型 ROC 曲线
- `results/figures/training_curves.png`：TextCNN 与 BiLSTM 训练曲线
- `results/metrics/model_comparison.json`：测试集指标汇总
- `results/metrics/error_analysis.json`：误差统计与典型误分类样本
- `results/logs/baseline_tuning.json`、`results/metrics/deep_tuning.json`：调参记录
- `results/logs/textcnn_train.log`、`results/logs/bilstm_train.log`：训练日志

## 误差分析摘要

基线模型在测试集共有 2,615 个错误样本（假正例 1,284，假负例 1,331），其中置信度 ≥ 0.9 的高置信度错误 229 个。典型错误集中在：

- 否定与转折表达，例如 “It's not Citizen Kane, but it does deliver.”；
- 混合情感与反讽；
- 主观性较强、标签存在歧义的评论；
- 长评论截断（`max_len=256`，而 token 长度 95% 分位数为 317）；
- 深度模型从零训练导致的过拟合与泛化不足。

详细分析见 `report/report.pdf`。

## AI 使用说明

本项目使用 AI 编程助手辅助需求分析、代码脚手架、实验脚本整理、报告和 PPT 排版。所有实验均在本地实际运行，指标和图表来自真实输出。提交前请填写报告封面和 PPT 中的姓名、学号、班级等信息。详细声明见 `AI_USE.md`。
