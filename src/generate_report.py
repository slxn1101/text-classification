import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from utils import ROOT, load_json, resolve_path


def set_run_font(run, east_asia="宋体", size=10.5, bold=False, color=None, latin="Times New Roman"):
    run.font.name = latin
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), east_asia)


def set_style_font(style, east_asia, size, bold=False):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    r_pr = style.element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), east_asia)


def shade_paragraph(paragraph, fill):
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_page_number(paragraph):
    run = paragraph.add_run()
    set_run_font(run, size=9)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def add_centered(text, size=12, bold=False, east_asia="宋体", space_after=6):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(space_after)
    run = paragraph.add_run(text)
    set_run_font(run, east_asia=east_asia, size=size, bold=bold)
    return paragraph


def add_body(text, indent=True, bold_prefix=None):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.space_after = Pt(3)
    if indent:
        paragraph.paragraph_format.first_line_indent = Pt(21)
    if bold_prefix:
        run = paragraph.add_run(bold_prefix)
        set_run_font(run, size=10.5, bold=True)
    run = paragraph.add_run(text)
    set_run_font(run, size=10.5)
    return paragraph


def add_bullet(text, bold_prefix=None):
    paragraph = doc.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.line_spacing = 1.4
    paragraph.paragraph_format.space_after = Pt(2)
    if bold_prefix:
        run = paragraph.add_run(bold_prefix)
        set_run_font(run, size=10.5, bold=True)
    run = paragraph.add_run(text)
    set_run_font(run, size=10.5)
    return paragraph


def add_caption(text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    set_run_font(run, size=9)


def add_figure(path, caption, width_cm=15.5):
    doc.add_picture(str(resolve_path(path)), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(caption)


def add_table(headers, rows, widths=None, font_size=9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    header_cells = table.rows[0].cells
    for index, header in enumerate(headers):
        cell = header_cells[index]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run(str(header))
        set_run_font(run, size=font_size, bold=True)
        shade_cell(cell, "D9E2F3")
    for row_data in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row_data):
            cell = cells[index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if index > 0 and len(str(value)) < 16 else WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(str(value))
            set_run_font(run, size=font_size)
    if widths:
        for row in table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_code_block(title, code):
    caption = doc.add_paragraph()
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(2)
    caption.paragraph_format.keep_with_next = True
    run = caption.add_run(title)
    set_run_font(run, size=9.5, bold=True)
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.left_indent = Cm(0.3)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.keep_together = True
    shade_paragraph(paragraph, "F2F2F2")
    run = paragraph.add_run()
    for index, line in enumerate(code.strip("\n").splitlines()):
        if index:
            run.add_break()
        run.add_text(line)
    set_run_font(run, east_asia="宋体", size=8.2, latin="Consolas")


def pct(value):
    return f"{value * 100:.2f}%"


def f4(value):
    return f"{value:.4f}"


def setup_document():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.6)
    section.right_margin = Cm(2.4)
    set_style_font(doc.styles["Normal"], "宋体", 10.5)
    for name, size in (("Heading 1", 15), ("Heading 2", 12), ("Heading 3", 11)):
        style = doc.styles[name]
        set_style_font(style, "黑体", size, bold=True)
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(4)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("综合课程设计 II · 自然语言处理方向        第 ")
    set_run_font(run, size=9)
    add_page_number(footer)
    run = footer.add_run(" 页")
    set_run_font(run, size=9)
    return doc


config = load_json("results/metrics/model_comparison.json")
metrics = {name: load_json(f"results/metrics/{name}_test.json") for name in ("baseline_lr", "textcnn", "bilstm")}
baseline_val = load_json("results/metrics/baseline_lr_val.json")
textcnn_val = load_json("results/metrics/textcnn_val.json")
bilstm_val = load_json("results/metrics/bilstm_val.json")
data_overview = load_json("results/metrics/data_overview.json")
baseline_tuning = load_json("results/logs/baseline_tuning.json")
deep_tuning = load_json("results/metrics/deep_tuning.json")
error_analysis = load_json("results/metrics/error_analysis.json")
textcnn_history = textcnn_val["history"]
bilstm_history = bilstm_val["history"]

comparison_rows = {row["model"]: row for row in config["models"]}
baseline_test = metrics["baseline_lr"]
textcnn_test = metrics["textcnn"]
bilstm_test = metrics["bilstm"]

doc = setup_document()

add_centered("综合课程设计 II", size=18, bold=True, east_asia="黑体", space_after=12)
add_centered("基于深度学习的文本分类系统设计", size=22, bold=True, east_asia="黑体", space_after=8)
add_centered("——基于 IMDB 电影评论的情感分析", size=13, east_asia="宋体", space_after=60)
for label in ("学    院：____________________", "专业班级：____________________", "姓    名：____________________", "学    号：____________________", "指导教师：____________________"):
    add_centered(label, size=12, space_after=10)
add_centered("2026 年 12 月", size=12, space_after=0)
doc.add_page_break()

doc.add_heading("摘  要", level=1)
add_body(
    "本文围绕综合课程设计 II——自然语言处理方向的必做要求，设计并实现了一个基于深度学习的文本分类系统。"
    "实验使用 IMDB 电影评论数据集，完成 HTML 去噪、小写化、正则分词、保留否定词的停用词过滤和 Porter 词干提取，"
    "并按类别分层划分训练集 22,500 条、验证集 2,500 条和官方测试集 25,000 条；词表与 TF-IDF 特征仅在训练集上拟合，"
    "测试集只在最终评估阶段使用一次。系统实现了 TF-IDF + 逻辑回归基线、TextCNN 和 BiLSTM 三种模型，"
    "在验证集上完成超参数调优，并采用 AdamW、Dropout、权重衰减、学习率调度和早停策略。"
    f"测试集结果显示，TF-IDF + LR 的 Accuracy、Macro-F1 和 ROC-AUC 分别为 {f4(baseline_test['accuracy'])}、"
    f"{f4(baseline_test['macro_f1'])} 和 {f4(baseline_test['roc_auc'])}，优于 TextCNN 的 "
    f"{f4(textcnn_test['accuracy'])}、{f4(textcnn_test['macro_f1'])}、{f4(textcnn_test['roc_auc'])} 以及 BiLSTM 的 "
    f"{f4(bilstm_test['accuracy'])}、{f4(bilstm_test['macro_f1'])}、{f4(bilstm_test['roc_auc'])}。"
    "误差分析表明，错误样本主要集中在否定表达、混合情感、反讽和标签歧义等情况。"
    "本文进一步讨论了词袋基线在中等规模情感分类任务中的强竞争力以及从零训练深度模型的过拟合问题，并给出改进建议。"
)
add_body("文本分类；情感分析；TF-IDF；TextCNN；BiLSTM；IMDB", indent=False, bold_prefix="关键词：")

doc.add_heading("1 项目介绍", level=1)
doc.add_heading("1.1 背景与意义", level=2)
add_body(
    "文本分类是自然语言处理的基础任务之一，广泛应用于情感分析、新闻主题分类、垃圾邮件识别和内容审核等场景。"
    "随着深度学习的发展，卷积神经网络和循环神经网络能够自动学习文本表示，但传统词袋特征与线性模型在中小规模数据集上仍然具有很强的竞争力。"
    "本课程设计选择 IMDB 电影评论二分类数据集，围绕“数据预处理—基线模型—深度模型—调优评估—误差分析”的完整流程开展实验，"
    "旨在掌握文本分类任务的基本方法、实验设计规范和可复现的研究流程。"
)
doc.add_heading("1.2 课程设计目标与本文工作", level=2)
add_body("本文只完成课程设计的必做内容，不包含 BERT 微调、词向量消融、模型融合等选做扩展。主要工作如下：")
add_bullet("完成 IMDB 数据集的获取、清洗、分词、停用词过滤、词干提取和分层划分，并记录数据概览与预处理说明。")
add_bullet("实现 TF-IDF + 逻辑回归基线模型，在验证集上对正则化参数 C 进行手动调参。")
add_bullet("实现 TextCNN 与 BiLSTM 两种深度模型，在验证集上手动调参并记录训练日志。")
add_bullet("使用 Accuracy、Macro-F1、混淆矩阵、ROC/AUC 对三种模型进行统一测试评估和对比分析。")
add_bullet("分析典型误分类样本，讨论模型局限与改进方向，并整理可运行代码仓库、实验报告和答辩 PPT。")

doc.add_heading("2 数据集与预处理", level=1)
doc.add_heading("2.1 数据集概览", level=2)
add_body(
    "实验使用 IMDB Movie Reviews 数据集，共 50,000 条带标签的英文电影评论，正负类别各 25,000 条。"
    "官方提供 25,000 条训练集和 25,000 条测试集。本文将官方训练集按类别分层划分为 90% 训练集和 10% 验证集，"
    "官方测试集保持不变并仅用于最终测试。具体划分如表 1 所示。"
)
splits = data_overview["splits"]
add_table(
    ["划分", "样本数", "正向", "负向", "正向比例"],
    [
        ["训练集", splits["train"]["samples"], splits["train"]["positive"], splits["train"]["negative"], pct(splits["train"]["positive_ratio"])],
        ["验证集", splits["validation"]["samples"], splits["validation"]["positive"], splits["validation"]["negative"], pct(splits["validation"]["positive_ratio"])],
        ["测试集", splits["test"]["samples"], splits["test"]["positive"], splits["test"]["negative"], pct(splits["test"]["positive_ratio"])],
    ],
    widths=[3.0, 3.0, 3.0, 3.0, 3.0],
)
add_caption("表 1  IMDB 数据集分层划分结果")
add_body(
    "预处理后的 token 长度统计如表 2 所示。训练集平均长度为 122.78，95% 分位数为 317，最大长度为 939。"
    "深度模型输入最大长度设为 256，因此会截断少量长评论的尾部内容。"
)
token_stats = data_overview["token_statistics"]
add_table(
    ["划分", "均值", "中位数", "95% 分位数", "最大值", "最小值"],
    [
        ["训练集", token_stats["train"]["mean"], token_stats["train"]["median"], token_stats["train"]["p95"], token_stats["train"]["max"], token_stats["train"]["min"]],
        ["验证集", token_stats["val"]["mean"], token_stats["val"]["median"], token_stats["val"]["p95"], token_stats["val"]["max"], token_stats["val"]["min"]],
        ["测试集", token_stats["test"]["mean"], token_stats["test"]["median"], token_stats["test"]["p95"], token_stats["test"]["max"], token_stats["test"]["min"]],
    ],
)
add_caption("表 2  预处理后 token 长度统计")
add_figure("results/figures/data_overview.png", "图 1  数据集类别分布与训练集 token 长度分布")

doc.add_heading("2.2 数据预处理", level=2)
add_body("预处理流程全部由 `src/preprocess.py` 完成，具体步骤如下：")
add_bullet("去除 HTML 标签（如 `<br />`）、URL 与特殊字符，统一转换为小写，并使用正则表达式完成英文分词。")
add_bullet("使用 NLTK 英文停用词表过滤高频功能词，同时保留 no、not、never、neither 等否定词，避免破坏情感极性。")
add_bullet("使用 NLTK PorterStemmer 进行词干提取，并缓存词干结果以加快处理速度。")
add_bullet("固定随机种子为 42，按类别分层划分训练集和验证集；官方测试集不参与任何训练或调参。")
add_body(
    "为防止数据泄漏，TF-IDF 向量化器和深度模型词表都只在训练集上拟合，再应用到验证集和测试集。"
    "训练集构建的词表大小为 32,459（最小词频 2，最大词表 50,000，包含 `<pad>` 与 `<unk>`）。"
    "测试集仅在最终 `evaluate.py` 中评估一次。"
)

doc.add_heading("3 模型方法", level=1)
doc.add_heading("3.1 TF-IDF + 逻辑回归基线", level=2)
add_body(
    "基线模型首先将每条评论的 token 序列拼接为字符串，使用 TF-IDF 提取 1-gram 和 2-gram 特征，"
    "最大特征数为 100,000，最小文档频率为 2，并启用 sublinear_tf。随后使用逻辑回归进行二分类。"
    "对于特征向量 x，模型通过线性变换和 Sigmoid 函数输出正向情感概率：P(y=1|x)=sigmoid(wᵀx+b)。"
    "在验证集上对正则化参数 C 进行手动搜索，候选值为 0.1、0.5、1、2、4、8，最终选择 C=8。"
)
doc.add_heading("3.2 TextCNN", level=2)
add_body(
    "TextCNN 使用可训练的词嵌入层将输入 token 映射为 128 维向量，然后通过卷积核大小为 2、3、4 的一维卷积提取局部 n-gram 特征。"
    "每个卷积核输出 100 个特征图，经 ReLU 激活后进行掩码最大池化，屏蔽 padding 位置的影响，最后将三组池化特征拼接为 300 维向量，"
    "经过 Dropout=0.3 和全连接层输出情感 logit。TextCNN 结构简单、训练速度快，适合捕捉局部情感短语。"
)
doc.add_heading("3.3 BiLSTM", level=2)
add_body(
    "BiLSTM 使用 128 维词嵌入和单层双向 LSTM，每个方向隐藏维度为 128。前向与后向序列输出拼接后维度为 256。"
    "为处理变长序列，模型使用 `pack_padded_sequence` 和 `pad_packed_sequence`，并在时间维度上同时采用掩码平均池化和掩码最大池化，"
    "将两种池化结果拼接为 512 维向量，再经过 Dropout=0.5 和全连接层输出 logit。BiLSTM 能够建模上下文顺序信息，但训练时间明显长于 TextCNN。"
)
doc.add_heading("3.4 训练策略", level=2)
add_body(
    "深度模型统一使用二元交叉熵损失（BCEWithLogitsLoss）和 AdamW 优化器，权重衰减为 1e-4，梯度裁剪阈值为 1.0，"
    "批大小为 64，最大训练轮数为 10。采用 ReduceLROnPlateau 学习率调度器（监控验证集 Macro-F1，衰减因子 0.5，耐心值 1）"
    "和早停策略（耐心值 2）。每轮记录训练损失、训练准确率、验证损失、验证准确率、验证 Macro-F1、验证 AUC 和学习率，"
    "并按照验证集 Macro-F1 保存最佳模型检查点。"
)

doc.add_heading("4 实验设置与调参", level=1)
doc.add_heading("4.1 实验环境", level=2)
add_table(
    ["项目", "配置"],
    [
        ["操作系统", "Windows 11 家庭版 中文版"],
        ["CPU / 内存", "AMD Ryzen 7 8845H（8 核 16 线程）/ 约 24 GB"],
        ["GPU", "NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）"],
        ["Python", "3.10.21（Conda 环境 nlp）"],
        ["深度学习框架", "PyTorch 2.6.0+cu124，CUDA 12.4"],
        ["主要依赖", "scikit-learn 1.7.2、NLTK 3.10.3、NumPy 2.2.6、Matplotlib 3.10.9"],
        ["随机种子", "42（Python、NumPy、PyTorch、DataLoader 均固定）"],
    ],
    widths=[3.5, 11.5],
)
add_caption("表 3  实验环境配置")

doc.add_heading("4.2 基线模型调参", level=2)
add_body("TF-IDF + LR 在验证集上的调参结果如表 4 和图 2 所示。随着 C 从 0.1 增大到 8，验证集 Macro-F1 和 AUC 持续提升但增速放缓，最终选择 C=8。")
baseline_rows = []
for trial in baseline_tuning["trials"]:
    baseline_rows.append([trial["C"], pct(trial["train_accuracy"]), f4(trial["accuracy"]), f4(trial["macro_f1"]), f4(trial["roc_auc"])])
add_table(["C", "训练准确率", "验证准确率", "验证 Macro-F1", "验证 AUC"], baseline_rows, widths=[2.0, 3.2, 3.2, 3.2, 3.2])
add_caption("表 4  TF-IDF + LR 在验证集上的调参结果")
add_figure("results/figures/baseline_tuning.png", "图 2  TF-IDF + LR 验证集调参曲线", width_cm=12.5)
add_body(
    f"最终基线模型在验证集上的 Accuracy 为 {f4(baseline_val['accuracy'])}，Macro-F1 为 {f4(baseline_val['macro_f1'])}，"
    f"ROC-AUC 为 {f4(baseline_val['roc_auc'])}。"
)

doc.add_heading("4.3 深度模型调参", level=2)
add_body("对 TextCNN 和 BiLSTM 各进行了 3 组手动调参实验，验证集结果如表 5 所示。TextCNN 选择 dropout=0.3、100 个卷积核、卷积核大小 [2,3,4] 的配置；BiLSTM 选择 dropout=0.5、隐藏维度 128 的配置。")
deep_rows = []
label_map = {"textcnn": "TextCNN", "bilstm": "BiLSTM"}
for model_name in ("textcnn", "bilstm"):
    for trial in deep_tuning[model_name]["trials"]:
        deep_rows.append(
            [
                label_map[model_name],
                trial["name"],
                trial["best_epoch"],
                f4(trial["best_val_metrics"]["macro_f1"]),
                f4(trial["best_val_metrics"]["roc_auc"]),
                f"{trial['total_seconds']:.1f}s",
            ]
        )
add_table(["模型", "调参配置", "最佳轮次", "验证 Macro-F1", "验证 AUC", "耗时"], deep_rows, widths=[1.8, 6.6, 1.7, 2.4, 2.1, 1.6], font_size=8)
add_caption("表 5  TextCNN 与 BiLSTM 验证集调参结果")
add_body(
    f"TextCNN 最终训练 10 轮，最佳轮次为第 {textcnn_val['best_epoch']} 轮，验证集 Macro-F1 为 {f4(textcnn_val['best_val_metrics']['macro_f1'])}，"
    f"总耗时 {textcnn_val['total_seconds']:.1f} 秒。BiLSTM 在第 {bilstm_val['best_epoch']} 轮取得最佳验证 Macro-F1 "
    f"{f4(bilstm_val['best_val_metrics']['macro_f1'])}，之后验证集指标停滞，学习率衰减后仍未提升，于第 {bilstm_val['epochs_ran']} 轮触发早停，"
    f"总耗时 {bilstm_val['total_seconds']:.1f} 秒。"
)

doc.add_heading("4.4 最终超参数配置", level=2)
add_table(
    ["模型", "关键超参数", "训练控制"],
    [
        ["TF-IDF + LR", "1-2 gram，max_features=100000，min_df=2，sublinear_tf=True，C=8，solver=liblinear", "最大迭代 1000"],
        ["TextCNN", "embedding=128，filters=100，kernels=[2,3,4]，dropout=0.3，lr=1e-3", "batch=64，max_len=256，epochs=10，早停耐心 2"],
        ["BiLSTM", "embedding=128，hidden=128，1 层双向，dropout=0.5，lr=1e-3", "batch=64，max_len=256，epochs≤10，早停耐心 2"],
    ],
    widths=[2.4, 8.2, 5.4],
    font_size=8.5,
)
add_caption("表 6  三种模型的最终超参数配置")

doc.add_heading("5 实验结果与分析", level=1)
doc.add_heading("5.1 模型性能对比", level=2)
add_body("三种模型在测试集上的统一评估结果如表 7 所示。测试集共 25,000 条，正负类别各占 50%。")
comparison_table_rows = []
for model_name in ("baseline_lr", "textcnn", "bilstm"):
    row = comparison_rows[model_name]
    comparison_table_rows.append(
        [
            label_map.get(model_name, "TF-IDF + LR"),
            f4(row["val_macro_f1"]),
            f4(row["accuracy"]),
            f4(row["macro_f1"]),
            f4(row["precision_macro"]),
            f4(row["recall_macro"]),
            f4(row["roc_auc"]),
        ]
    )
add_table(
    ["模型", "验证 Macro-F1", "测试 Accuracy", "测试 Macro-F1", "Precision", "Recall", "ROC-AUC"],
    comparison_table_rows,
    widths=[2.6, 2.3, 2.2, 2.2, 2.0, 2.0, 2.0],
)
add_caption("表 7  三种模型在验证集与测试集上的总体性能")
add_figure("results/figures/model_comparison.png", "图 3  三种模型测试集性能对比")
add_figure("results/figures/confusion_matrices.png", "图 4  三种模型在测试集上的混淆矩阵")
add_figure("results/figures/roc_curves.png", "图 5  三种模型在测试集上的 ROC 曲线", width_cm=12.5)

doc.add_heading("5.2 分类别结果", level=2)
report_rows = []
name_map = {"baseline_lr": "TF-IDF + LR", "textcnn": "TextCNN", "bilstm": "BiLSTM"}
for model_name in ("baseline_lr", "textcnn", "bilstm"):
    report = metrics[model_name]["classification_report"]
    for label, label_name in (("0", "负向"), ("1", "正向")):
        item = report[label]
        report_rows.append(
            [
                name_map[model_name],
                label_name,
                f4(item["precision"]),
                f4(item["recall"]),
                f4(item["f1-score"]),
                int(item["support"]),
            ]
        )
add_table(
    ["模型", "类别", "Precision", "Recall", "F1", "Support"],
    report_rows,
    widths=[3.0, 2.2, 2.7, 2.7, 2.7, 2.3],
)
add_caption("表 8  三种模型在测试集上的分类别指标")
add_body(
    f"从表 7 和表 8 可以看出，TF-IDF + LR 在测试集上取得最佳 Macro-F1（{f4(baseline_test['macro_f1'])}）和 AUC（{f4(baseline_test['roc_auc'])}），"
    f"正负类 F1 分别为 {f4(metrics['baseline_lr']['classification_report']['1']['f1-score'])} 和 {f4(metrics['baseline_lr']['classification_report']['0']['f1-score'])}，"
    "类别间表现均衡。TextCNN 的测试 Macro-F1 为 0.8692，较基线低约 2.6 个百分点；BiLSTM 的测试 Macro-F1 为 0.8549，"
    "其主要问题是正向类召回率偏低（0.8129），即将较多正向评论误判为负向，对应 2,339 个假负例。"
)

doc.add_heading("5.3 训练过程分析", level=2)
add_figure("results/figures/training_curves.png", "图 6  TextCNN 与 BiLSTM 的训练损失和验证 Macro-F1 曲线")
add_body(
    f"从图 6 可见，TextCNN 的训练损失从第 1 轮的 {textcnn_history[0]['train_loss']:.4f} 持续下降到第 10 轮的 {textcnn_history[-1]['train_loss']:.4f}，"
    f"训练准确率由 {pct(textcnn_history[0]['train_accuracy'])} 上升到 {pct(textcnn_history[-1]['train_accuracy'])}；"
    f"但验证准确率在第 9 轮达到最高 {pct(textcnn_history[8]['val_accuracy'])} 后回落，验证损失由第 5 轮的 {textcnn_history[4]['val_loss']:.4f} "
    f"上升至第 10 轮的 {textcnn_history[-1]['val_loss']:.4f}，说明模型已出现明显过拟合。"
    f"BiLSTM 在第 2 轮达到最佳验证 Macro-F1 {f4(bilstm_val['best_val_metrics']['macro_f1'])} 后，训练损失继续下降而验证损失上升，"
    "第 4 轮触发早停。由于未使用预训练词向量，且训练数据规模只有 22,500 条，深度模型需要从零学习词表示，泛化能力不如高维稀疏 TF-IDF 特征稳定。"
)
add_body(
    "此外，基线模型训练准确率接近 99.7%，验证准确率 89.68%，存在一定过拟合，但 TF-IDF 的稀疏高维表示和逻辑回归的正则化仍使其保持了较强的泛化能力。"
    "在 IMDB 这类评论较长、情感词和二元短语信号明显的数据集上，词袋模型配合线性分类器是很有竞争力的强基线。"
)

doc.add_heading("6 误差分析", level=1)
add_body("为分析模型的典型错误，对测试集中预测错误的样本进行统计，并抽取置信度最高的错误案例。三种模型的错误统计如表 9 所示。")
error_rows = []
for model_name in ("baseline_lr", "textcnn", "bilstm"):
    item = error_analysis["models"][model_name]
    error_rows.append(
        [
            name_map[model_name],
            item["total_errors"],
            item["false_positives"],
            item["false_negatives"],
            item["high_confidence_errors"],
            pct(item["error_rate_with_negation"]),
            pct(item["error_rate_without_negation"]),
            item["mean_token_length_correct"],
            item["mean_token_length_wrong"],
        ]
    )
add_table(
    ["模型", "错误数", "FP", "FN", "高置信错误", "含否定词错误率", "无否定词错误率", "正确平均长度", "错误平均长度"],
    error_rows,
    widths=[1.9, 1.4, 1.2, 1.2, 1.8, 2.2, 2.2, 1.9, 1.9],
    font_size=7.5,
)
add_caption("表 9  三种模型测试集错误统计")
add_body(
    f"基线模型共有 {error_analysis['models']['baseline_lr']['total_errors']} 个错误样本，其中假正例 {error_analysis['models']['baseline_lr']['false_positives']} 个、"
    f"假负例 {error_analysis['models']['baseline_lr']['false_negatives']} 个，高置信度错误（置信度≥0.9）{error_analysis['models']['baseline_lr']['high_confidence_errors']} 个。"
    "含否定词评论的错误率略高于无否定词评论，但差异较小；错误样本平均长度略长于正确样本，说明长评论中的混合观点更容易造成误判。"
)

add_body("基线模型置信度最高的典型错误案例如表 10 所示（评论片段已截断，原始数据中的 HTML 标签在预处理阶段已被清除）。")
top_cases = error_analysis["top_error_cases"][:5]
case_rows = []
for index, case in enumerate(top_cases, start=1):
    snippet = re.sub(r"<[^>]+>", " ", case["text"])
    snippet = " ".join(snippet.split())
    if len(snippet) > 110:
        snippet = snippet[:110] + "..."
    case_rows.append(
        [
            index,
            ("正向" if case["label"] == 1 else "负向") + "→" + ("正向" if case["pred"] == 1 else "负向"),
            f4(case["confidence"]),
            "是" if case["has_negation"] else "否",
            case["token_length"],
            snippet,
        ]
    )
add_table(
    ["序号", "真实→预测", "置信度", "含否定", "长度", "评论片段"],
    case_rows,
    widths=[1.0, 2.2, 1.4, 1.2, 1.2, 10.0],
    font_size=7.5,
)
add_caption("表 10  测试集中置信度最高的典型误分类样本")
add_body("结合统计结果与典型样本，可以将主要错误原因归纳为以下几类：")
add_bullet("否定与转折结构：例如 “It's not Citizen Kane, but it does deliver.” 含有否定词 not 和转折 but，模型容易将否定词附近的负面表达放大，忽略整体肯定倾向。", bold_prefix="（1）")
add_bullet("混合情感与反讽：评论中同时出现优点和缺点，或使用反讽、调侃语气时，词袋模型和卷积模型难以准确判断整体极性。", bold_prefix="（2）")
add_bullet("标签歧义与主观性：部分用户评论本身态度模糊、评分标准主观，即使人工阅读也难以确定唯一标签；高置信度错误中可能存在标签噪声或表达歧义。", bold_prefix="（3）")
add_bullet("长评论截断：BiLSTM 和 TextCNN 的最大输入长度为 256，而训练集 95% 分位数为 317，部分长评论的关键结论位于截断位置之后。", bold_prefix="（4）")
add_bullet("模型过拟合与表示能力：深度模型从零训练，缺少预训练语义知识，且训练集规模有限，导致模型对训练集特定表达过拟合，泛化到测试集时错误增加。", bold_prefix="（5）")

doc.add_heading("7 讨论与改进建议", level=1)
add_body(
    "本实验最值得注意的结论是：在 IMDB 这种中等规模、长文本、情感词明显的任务上，TF-IDF + 逻辑回归基线并没有被深度模型超越，"
    "反而取得了最佳测试 Macro-F1 和 AUC。这说明在课程设计阶段，构建强基线、严格控制数据泄漏和公平比较非常重要；"
    "深度模型并不必然优于传统方法，模型选择需要结合数据规模、表示方式和算力条件。"
)
add_body("结合本实验的局限性，可以从以下方向改进：")
add_bullet("引入预训练词向量或 BERT 等预训练语言模型，改善从零训练导致的表示能力不足和过拟合问题（属于选做扩展）。")
add_bullet("提高最大序列长度或采用分段/层次化建模，减少长评论截断造成的信息损失。")
add_bullet("在输入特征中加入否定词作用域、转折词和情感词典特征，或使用注意力机制突出关键情感片段。")
add_bullet("对高置信度错误样本进行人工复核，识别潜在标签噪声，并尝试标签平滑或置信度校准。")
add_bullet("尝试模型融合或投票机制，将 TF-IDF 线性模型与深度模型结合，以兼顾全局词特征和局部语义特征。")

doc.add_heading("8 可复现说明", level=1)
add_body(
    "本项目所有实验均可通过命令行复现。核心配置位于 `configs/config.yaml`，随机种子固定为 42；"
    "数据下载与预处理由 `src/preprocess.py` 完成，基线训练由 `src/train_baseline.py` 完成，"
    "深度模型训练由 `src/train_deep.py` 完成，调参脚本为 `src/tune_deep.py`，"
    "统一测试评估和误差分析由 `src/evaluate.py`、`src/make_figures.py` 完成。"
)
add_code_block(
    "复现命令",
    """python src/preprocess.py
python src/train_baseline.py
python src/tune_deep.py
python src/train_deep.py --model textcnn --exp-name textcnn
python src/train_deep.py --model bilstm --exp-name bilstm
python src/evaluate.py
python src/make_figures.py
python src/generate_report.py
python src/generate_slides.py""",
)
add_body(
    "数据文件、训练日志、评估指标和图表均保存在 `data/` 与 `results/` 目录中；"
    "仓库结构、环境依赖和详细运行说明见 `README.md` 与 `requirements.txt`。"
    "测试集只在最终 `evaluate.py` 阶段评估一次，调参和模型选择均基于验证集完成。"
)

doc.add_heading("9 核心代码片段", level=1)
add_code_block(
    "（1）TF-IDF + 逻辑回归基线",
    """vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=100000,
    min_df=2,
    sublinear_tf=True,
    dtype=np.float32,
)
x_train_tfidf = vectorizer.fit_transform(x_train)
x_val_tfidf = vectorizer.transform(x_val)
model = LogisticRegression(
    C=best_C, max_iter=1000, solver="liblinear", random_state=seed
)
model.fit(x_train_tfidf, y_train)""",
)
add_code_block(
    "（2）TextCNN 前向传播核心",
    """mask = (input_ids != 0).float()
embedded = self.embedding(input_ids).transpose(1, 2)
pooled = []
for conv in self.convs:
    output = F.relu(conv(embedded))
    valid = mask[:, : output.size(2)]
    output = output.masked_fill(~valid.bool().unsqueeze(1), -1e9)
    pooled.append(output.max(dim=2).values)
features = self.dropout(torch.cat(pooled, dim=1))
return self.fc(features).squeeze(1)""",
)
add_code_block(
    "（3）BiLSTM 掩码池化核心",
    """mask = (input_ids != 0).float()
lengths = mask.sum(dim=1).clamp(min=1).cpu()
packed = pack_padded_sequence(self.embedding(input_ids), lengths,
                              batch_first=True, enforce_sorted=False)
output_packed, _ = self.lstm(packed)
output, _ = pad_packed_sequence(output_packed, batch_first=True)
mask_expanded = mask.unsqueeze(-1)
avg_pool = (output * mask_expanded).sum(dim=1) / mask.sum(dim=1, keepdim=True)
max_pool = output.masked_fill(~mask_expanded.bool(), -1e9).max(dim=1).values
features = self.dropout(torch.cat([avg_pool, max_pool], dim=1))
return self.fc(features).squeeze(1)""",
)
add_body(
    "完整代码见 `src/preprocess.py`、`src/models.py`、`src/train_baseline.py`、`src/train_deep.py`、`src/evaluate.py` 等文件。"
)

doc.add_heading("10 AI 使用声明", level=1)
add_body(
    "本项目在需求梳理、代码脚手架编写、实验脚本整理、报告与 PPT 排版以及文字润色过程中使用了 AI 编程助手辅助。"
    "所有实验均在本地实际运行，报告中的指标、图表和日志均来自真实实验输出。"
    "AI 工具仅作为辅助手段，代码、实验设置、结论和学术诚信责任由作者本人承担。详细说明见仓库根目录 `AI_USE.md`。"
)

doc.add_heading("参考文献", level=1)
references = [
    "[1] Maas A L, Daly R E, Pham P T, et al. Learning Word Vectors for Sentiment Analysis[C]//Proceedings of ACL. 2011: 142-150.",
    "[2] Kim Y. Convolutional Neural Networks for Sentence Classification[C]//Proceedings of EMNLP. 2014: 1746-1751.",
    "[3] Hochreiter S, Schmidhuber J. Long Short-Term Memory[J]. Neural Computation, 1997, 9(8): 1735-1780.",
    "[4] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python[J]. JMLR, 2011, 12: 2825-2830.",
    "[5] Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library[C]//NeurIPS. 2019: 8024-8035.",
    "[6] Loper E, Bird S. NLTK: The Natural Language Toolkit[C]//Proceedings of ACL Workshop. 2002: 63-70.",
    "[7] 车万翔, 郭江, 崔一鸣. 自然语言处理：基于预训练模型的方法[M]. 北京: 电子工业出版社, 2021.",
]
for reference in references:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.line_spacing = 1.25
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(reference)
    set_run_font(run, size=9.5)

output_path = resolve_path("report/report.docx")
output_path.parent.mkdir(parents=True, exist_ok=True)
doc.save(output_path)
print(f"Report saved to {output_path}")
