import re

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from utils import load_json, resolve_path

NAVY = RGBColor(18, 52, 86)
BLUE = RGBColor(76, 120, 168)
ORANGE = RGBColor(245, 133, 24)
GREEN = RGBColor(84, 162, 75)
LIGHT_BLUE = RGBColor(232, 240, 248)
LIGHT_ORANGE = RGBColor(253, 239, 225)
LIGHT_GREEN = RGBColor(231, 243, 230)
LIGHT_GRAY = RGBColor(245, 247, 250)
MID_GRAY = RGBColor(110, 118, 130)
DARK_TEXT = RGBColor(35, 42, 52)
WHITE = RGBColor(255, 255, 255)
FONT = "Microsoft YaHei"

comparison = load_json("results/metrics/model_comparison.json")
comparison_rows = {row["model"]: row for row in comparison["models"]}
baseline_test = load_json("results/metrics/baseline_lr_test.json")
textcnn_test = load_json("results/metrics/textcnn_test.json")
bilstm_test = load_json("results/metrics/bilstm_test.json")
baseline_val = load_json("results/metrics/baseline_lr_val.json")
textcnn_val = load_json("results/metrics/textcnn_val.json")
bilstm_val = load_json("results/metrics/bilstm_val.json")
data_overview = load_json("results/metrics/data_overview.json")
baseline_tuning = load_json("results/logs/baseline_tuning.json")
deep_tuning = load_json("results/metrics/deep_tuning.json")
error_analysis = load_json("results/metrics/error_analysis.json")


def set_font(run, size=18, bold=False, color=DARK_TEXT, name=FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    r_pr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        element = r_pr.find(qn(tag))
        if element is None:
            element = r_pr.makeelement(qn(tag), {})
            r_pr.append(element)
        element.set("typeface", name)


def add_textbox(slide, text, left, top, width, height, size=18, bold=False, color=DARK_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.15):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    frame.vertical_anchor = anchor
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.line_spacing = line_spacing
    run = paragraph.add_run()
    run.text = text
    set_font(run, size=size, bold=bold, color=color)
    return box


def add_bullets(slide, items, left, top, width, height, size=17, color=DARK_TEXT, line_spacing=1.18, space_after=8):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.line_spacing = line_spacing
        paragraph.space_after = Pt(space_after)
        if isinstance(item, tuple):
            prefix, text = item
            run = paragraph.add_run()
            run.text = prefix
            set_font(run, size=size, bold=True, color=color)
            run = paragraph.add_run()
            run.text = text
            set_font(run, size=size, color=color)
        else:
            run = paragraph.add_run()
            run.text = "• " + item
            set_font(run, size=size, color=color)
    return box


def add_card(slide, left, top, width, height, fill, border=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = border if border is not None else fill
    shape.line.width = Pt(0.75)
    shape.adjustments[0] = 0.08
    return shape


def add_title(slide, title, subtitle=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.42), Inches(0.12), Inches(0.55))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    add_textbox(slide, title, 0.82, 0.36, 11.8, 0.6, size=26, bold=True, color=NAVY)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.08), Inches(12.2), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(210, 218, 228)
    line.line.fill.background()
    if subtitle:
        add_textbox(slide, subtitle, 0.82, 1.16, 11.8, 0.35, size=12, color=MID_GRAY)


def add_footer(slide, number):
    add_textbox(slide, "综合课程设计 II · 自然语言处理方向", 0.55, 7.12, 6.5, 0.25, size=9, color=MID_GRAY)
    add_textbox(slide, f"{number:02d}", 12.15, 7.12, 0.6, 0.25, size=9, color=MID_GRAY, align=PP_ALIGN.RIGHT)


def add_image_fit(slide, path, left, top, max_width, max_height, border_color=None):
    image_path = resolve_path(path)
    with Image.open(image_path) as image:
        ratio = image.width / image.height
    width = max_width
    height = width / ratio
    if height > max_height:
        height = max_height
        width = height * ratio
    left = left + (max_width - width) / 2
    top = top + (max_height - height) / 2
    picture = slide.shapes.add_picture(str(image_path), Inches(left), Inches(top), Inches(width), Inches(height))
    if border_color is not None:
        picture.line.color.rgb = border_color
        picture.line.width = Pt(0.75)
    return picture


def add_table(slide, headers, rows, left, top, width, height, col_widths=None, font_size=12, highlight_rows=()):
    shape = slide.shapes.add_table(rows=len(rows) + 1, cols=len(headers), left=Inches(left), top=Inches(top), width=Inches(width), height=Inches(height))
    table = shape.table
    if col_widths:
        for index, col_width in enumerate(col_widths):
            table.columns[index].width = Inches(col_width)
    for col_index, header in enumerate(headers):
        cell = table.cell(0, col_index)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        frame = cell.text_frame
        frame.word_wrap = True
        paragraph = frame.paragraphs[0]
        paragraph.alignment = PP_ALIGN.CENTER
        run = paragraph.add_run()
        run.text = str(header)
        set_font(run, size=font_size, bold=True, color=WHITE)
    for row_index, row_data in enumerate(rows, start=1):
        for col_index, value in enumerate(row_data):
            cell = table.cell(row_index, col_index)
            cell.fill.solid()
            if row_index - 1 in highlight_rows:
                cell.fill.fore_color.rgb = LIGHT_GREEN
            else:
                cell.fill.fore_color.rgb = WHITE if row_index % 2 == 0 else LIGHT_GRAY
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            frame = cell.text_frame
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if col_index == 0 else PP_ALIGN.CENTER
            run = paragraph.add_run()
            run.text = str(value)
            set_font(run, size=font_size, color=DARK_TEXT, bold=(row_index - 1 in highlight_rows))
    return table


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def pct(value):
    return f"{value * 100:.2f}%"


def f4(value):
    return f"{value:.4f}"


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

slide = prs.slides.add_slide(blank_layout)
background = slide.background.fill
background.solid()
background.fore_color.rgb = NAVY
accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(2.65), Inches(1.35), Inches(0.08))
accent.fill.solid()
accent.fill.fore_color.rgb = ORANGE
accent.line.fill.background()
add_textbox(slide, "综合课程设计 II · 自然语言处理方向", 0.85, 0.85, 10.0, 0.4, size=15, color=RGBColor(201, 214, 230))
add_textbox(slide, "基于深度学习的文本分类系统设计", 0.85, 1.35, 11.6, 1.1, size=38, bold=True, color=WHITE)
add_textbox(slide, "——基于 IMDB 电影评论的情感分析", 0.85, 2.9, 10.8, 0.55, size=20, color=RGBColor(213, 225, 240))
add_textbox(slide, "TF-IDF + LR   |   TextCNN   |   BiLSTM", 0.85, 4.05, 10.0, 0.45, size=17, color=RGBColor(160, 191, 225))
add_textbox(slide, "汇报人：________        2026 年 12 月", 0.85, 6.25, 8.0, 0.4, size=14, color=RGBColor(201, 214, 230))
set_notes(slide, "各位老师好，我汇报的题目是基于深度学习的文本分类系统设计，数据集使用 IMDB 电影评论，完成了必做部分的三类模型、调参、评估和误差分析。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "项目背景与任务", "文本分类是 NLP 基础任务；本次聚焦课程设计必做内容")
add_card(slide, 0.55, 1.65, 3.75, 2.5, LIGHT_BLUE)
add_textbox(slide, "任务背景", 0.85, 1.88, 3.1, 0.4, size=18, bold=True, color=BLUE)
add_bullets(
    slide,
    ["情感分析：判断电影评论为正向或负向", "流程：预处理 → 基线 → 深度模型 → 调优 → 评估", "强调可复现与无数据泄漏"],
    0.85,
    2.38,
    3.2,
    1.55,
    size=14,
)
add_card(slide, 4.75, 1.65, 3.75, 2.5, LIGHT_ORANGE)
add_textbox(slide, "必做模型", 5.05, 1.88, 3.1, 0.4, size=18, bold=True, color=ORANGE)
add_bullets(
    slide,
    ["TF-IDF + 逻辑回归基线", "TextCNN（局部 n-gram 特征）", "BiLSTM（双向上下文建模）"],
    5.05,
    2.38,
    3.15,
    1.55,
    size=15,
)
add_card(slide, 8.95, 1.65, 3.75, 2.5, LIGHT_GREEN)
add_textbox(slide, "评估指标", 9.25, 1.88, 3.1, 0.4, size=18, bold=True, color=GREEN)
add_bullets(
    slide,
    ["Accuracy", "Macro-F1", "混淆矩阵", "ROC / AUC"],
    9.25,
    2.38,
    3.15,
    1.55,
    size=15,
)
add_card(slide, 0.55, 4.65, 12.15, 1.65, LIGHT_GRAY)
add_textbox(slide, "本次范围与实验约束", 0.88, 4.88, 4.0, 0.4, size=17, bold=True, color=NAVY)
add_bullets(
    slide,
    [
        "只完成必做内容：不包含 BERT 微调、词向量消融、模型融合、交叉验证等选做。",
        "固定随机种子 42；训练集 / 验证集 / 官方测试集严格分离。",
        "词表与 TF-IDF 只在训练集拟合；测试集仅在最终 evaluate.py 中使用一次。",
    ],
    0.88,
    5.32,
    11.5,
    1.0,
    size=13,
    space_after=2,
)
add_footer(slide, 2)
set_notes(slide, "本次任务严格按必做要求执行，只做了 TF-IDF+LR 基线和 TextCNN、BiLSTM 两个深度模型；所有调参基于验证集，测试集只在最后评估一次，避免数据泄漏。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "数据集与预处理", "IMDB 电影评论：50,000 条带标签评论，正负均衡")
add_table(
    slide,
    ["划分", "样本数", "正向", "负向"],
    [
        ["训练集", "22,500", "11,250", "11,250"],
        ["验证集", "2,500", "1,250", "1,250"],
        ["测试集", "25,000", "12,500", "12,500"],
    ],
    0.55,
    1.62,
    5.1,
    1.75,
    col_widths=[1.35, 1.25, 1.25, 1.25],
    font_size=13,
)
add_bullets(
    slide,
    [
        ("预处理：", "去 HTML / URL / 特殊字符，小写化，正则英文分词"),
        ("停用词：", "NLTK 英文停用词，保留 no / not / never 等否定词"),
        ("词干提取：", "NLTK PorterStemmer"),
        ("数据划分：", "官方训练集 90% / 10% 分层划分，seed=42"),
        ("防泄漏：", "词表与 TF-IDF 仅训练集拟合；测试集只用一次"),
    ],
    0.55,
    3.62,
    5.55,
    2.8,
    size=13.5,
    space_after=6,
)
add_image_fit(slide, "results/figures/data_overview.png", 6.35, 1.62, 6.3, 4.75)
add_card(slide, 6.55, 6.25, 5.9, 0.55, LIGHT_ORANGE)
add_textbox(slide, "训练集 token 均值 122.78，95% 分位数 317；词表大小 32,459", 6.7, 6.38, 5.6, 0.3, size=11.5, color=DARK_TEXT, align=PP_ALIGN.CENTER)
add_footer(slide, 3)
set_notes(slide, "数据方面使用 IMDB，官方训练集 25,000 条分层划分成 22,500 训练和 2,500 验证，官方测试集 25,000 条只在最后评估使用。预处理保留否定词，避免把 not good 这类表达的情感信号删掉。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "模型方法", "一条强基线 + 两种结构互补的深度模型")
models = [
    ("TF-IDF + 逻辑回归", LIGHT_ORANGE, ORANGE, [
        "1-gram + 2-gram 稀疏特征",
        "max_features=100,000，min_df=2",
        "sublinear_tf=True",
        "验证集选择正则化参数 C=8",
        "优点：训练快、可解释、强基线",
    ]),
    ("TextCNN", LIGHT_BLUE, BLUE, [
        "词嵌入维度 128",
        "卷积核大小 [2, 3, 4]，各 100 个",
        "ReLU + 掩码最大池化",
        "Dropout=0.3，全连接输出 logit",
        "优点：捕捉局部情感短语",
    ]),
    ("BiLSTM", LIGHT_GREEN, GREEN, [
        "词嵌入维度 128",
        "单层双向 LSTM，隐藏维度 128",
        "pack / pad 处理变长序列",
        "掩码平均池化 + 最大池化",
        "Dropout=0.5，全连接输出 logit",
    ]),
]
for index, (name, fill, accent_color, items) in enumerate(models):
    left = 0.55 + index * 4.12
    add_card(slide, left, 1.55, 3.82, 3.95, fill)
    add_textbox(slide, name, left + 0.25, 1.78, 3.25, 0.45, size=18, bold=True, color=accent_color)
    add_bullets(slide, items, left + 0.25, 2.35, 3.25, 2.85, size=13.5, space_after=6)
add_card(slide, 0.55, 5.78, 12.15, 0.85, LIGHT_GRAY)
add_textbox(slide, "统一训练策略：BCEWithLogitsLoss  ·  AdamW  ·  权重衰减 1e-4  ·  梯度裁剪 1.0  ·  ReduceLROnPlateau  ·  Early Stopping  ·  batch=64  ·  max_len=256", 0.82, 6.03, 11.65, 0.35, size=11.3, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
add_footer(slide, 4)
set_notes(slide, "模型部分，基线用 TF-IDF 1-2 gram 加逻辑回归；TextCNN 用 2、3、4 三种卷积核提取局部短语，并做掩码最大池化；BiLSTM 用双向 LSTM 和平均加最大池化。三者共享相同数据划分和评估流程。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "调参与训练", "所有调参均在验证集完成，按验证 Macro-F1 选择最佳检查点")
add_table(
    slide,
    ["模型", "所选配置", "最佳轮次", "验证 Macro-F1", "验证 AUC"],
    [
        ["TF-IDF + LR", "C=8（搜索 6 组 C）", "-", pct(baseline_val["macro_f1"]), pct(baseline_val["roc_auc"])],
        ["TextCNN", "dropout=0.3，kernels=[2,3,4]", f"第 {textcnn_val['best_epoch']} 轮", pct(textcnn_val["best_val_metrics"]["macro_f1"]), pct(textcnn_val["best_val_metrics"]["roc_auc"])],
        ["BiLSTM", "dropout=0.5，hidden=128", f"第 {bilstm_val['best_epoch']} 轮（第 {bilstm_val['epochs_ran']} 轮早停）", pct(bilstm_val["best_val_metrics"]["macro_f1"]), pct(bilstm_val["best_val_metrics"]["roc_auc"])],
    ],
    0.55,
    1.55,
    12.15,
    2.0,
    col_widths=[2.1, 3.8, 2.2, 2.2, 1.85],
    font_size=12,
)
add_bullets(
    slide,
    [
        ("基线：", "C 从 0.1 到 8 手动搜索，验证 Macro-F1 持续提升并趋于平缓"),
        ("深度模型：", "TextCNN 与 BiLSTM 各 3 组手动调参，选择验证 Macro-F1 最优配置"),
        ("训练控制：", "TextCNN 训练 10 轮，第 9 轮最佳；BiLSTM 第 2 轮最佳，第 4 轮早停"),
        ("过拟合控制：", "Dropout、权重衰减、ReduceLROnPlateau、早停、按验证集保存最佳模型"),
    ],
    0.55,
    3.85,
    6.7,
    2.85,
    size=12.0,
    space_after=5,
)
add_image_fit(slide, "results/figures/baseline_tuning.png", 7.55, 3.75, 5.0, 3.1)
add_footer(slide, 5)
set_notes(slide, "调参方面，基线搜索了 6 组 C，最终 C 等于 8 最好；深度模型各做 3 组手动调参，TextCNN 最佳是 dropout 0.3、卷积核 2/3/4，BiLSTM 最佳是 dropout 0.5。两者都加入了学习率调度和早停。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "测试集结果", "统一在 25,000 条官方测试集上评估，测试集仅使用一次")
rows = [
    ["TF-IDF + LR", pct(baseline_test["accuracy"]), pct(baseline_test["macro_f1"]), pct(baseline_test["roc_auc"])],
    ["TextCNN", pct(textcnn_test["accuracy"]), pct(textcnn_test["macro_f1"]), pct(textcnn_test["roc_auc"])],
    ["BiLSTM", pct(bilstm_test["accuracy"]), pct(bilstm_test["macro_f1"]), pct(bilstm_test["roc_auc"])],
]
add_table(
    slide,
    ["模型", "Accuracy", "Macro-F1", "ROC-AUC"],
    rows,
    0.55,
    1.55,
    5.85,
    2.2,
    col_widths=[1.85, 1.35, 1.35, 1.3],
    font_size=12.5,
    highlight_rows=(0,),
)
add_image_fit(slide, "results/figures/model_comparison.png", 6.65, 1.45, 6.1, 3.65)
add_card(slide, 0.55, 4.25, 5.85, 2.2, LIGHT_ORANGE)
add_textbox(slide, "关键结论", 0.82, 4.46, 3.0, 0.35, size=16, bold=True, color=ORANGE)
add_bullets(
    slide,
    [
        "强基线胜出：TF-IDF + LR 三项指标均最好",
        "TextCNN 比基线 Macro-F1 低约 2.62 个百分点",
        "BiLSTM 比基线 Macro-F1 低约 4.05 个百分点",
        "深度模型从零训练，出现过拟合",
    ],
    0.82,
    4.88,
    5.25,
    1.35,
    size=11.8,
    space_after=2,
)
add_card(slide, 6.65, 5.35, 6.05, 1.1, LIGHT_GRAY)
add_textbox(slide, "最优点：Macro-F1 与 AUC 同时最高", 6.9, 5.5, 5.6, 0.3, size=12.5, bold=True, color=NAVY)
add_textbox(slide, f"TF-IDF + LR：Macro-F1 = {f4(baseline_test['macro_f1'])}，AUC = {f4(baseline_test['roc_auc'])}", 6.9, 5.86, 5.6, 0.35, size=13, color=DARK_TEXT)
add_footer(slide, 6)
set_notes(slide, "这是最终测试结果。可以看到 TF-IDF+LR 基线表现最好，Macro-F1 是 89.54%，AUC 是 0.9605；TextCNN 和 BiLSTM 分别是 86.92% 和 85.49%。这个结果说明在 IMDB 这种长评论数据集上，稀疏词袋基线非常强。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "混淆矩阵与 ROC 曲线", "类别均衡，基线正负类表现最稳定")
add_image_fit(slide, "results/figures/confusion_matrices.png", 0.4, 1.45, 8.75, 3.2)
add_image_fit(slide, "results/figures/roc_curves.png", 9.15, 1.4, 3.75, 3.35)
cards = [
    ("TF-IDF + LR", f"FP = {error_analysis['models']['baseline_lr']['false_positives']}  |  FN = {error_analysis['models']['baseline_lr']['false_negatives']}", LIGHT_ORANGE, ORANGE),
    ("TextCNN", f"FP = {error_analysis['models']['textcnn']['false_positives']}  |  FN = {error_analysis['models']['textcnn']['false_negatives']}", LIGHT_BLUE, BLUE),
    ("BiLSTM", f"FP = {error_analysis['models']['bilstm']['false_positives']}  |  FN = {error_analysis['models']['bilstm']['false_negatives']}", LIGHT_GREEN, GREEN),
]
for index, (name, text, fill, accent_color) in enumerate(cards):
    left = 0.55 + index * 4.12
    add_card(slide, left, 5.05, 3.82, 1.1, fill)
    add_textbox(slide, name, left + 0.22, 5.2, 3.35, 0.3, size=13, bold=True, color=accent_color)
    add_textbox(slide, text, left + 0.22, 5.57, 3.35, 0.3, size=13, color=DARK_TEXT)
add_textbox(slide, "BiLSTM 将较多正向评论误判为负向（FN=2,339），正向类召回率仅 0.8129。", 0.55, 6.42, 12.1, 0.35, size=13, color=NAVY, bold=True)
add_footer(slide, 7)
set_notes(slide, "从混淆矩阵看，基线正负类误判比较均衡；BiLSTM 的假负例明显更多，有 2,339 条正向评论被判成负向，所以正向召回率只有 0.8129。ROC 曲线也显示基线的 AUC 最高。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "训练过程与过拟合分析", "训练损失持续下降，验证指标较早饱和")
add_image_fit(slide, "results/figures/training_curves.png", 0.5, 1.5, 6.9, 3.0)
add_bullets(
    slide,
    [
        ("TextCNN：", "训练准确率从 73.18% 升至 96.79%，验证准确率第 9 轮最高 87.04%；验证损失第 5 轮后回升。"),
        ("BiLSTM：", "第 2 轮验证 Macro-F1 最佳 85.84%，之后验证损失上升，第 4 轮触发早停。"),
        ("基线：", "训练准确率 99.68%，验证准确率 89.68%，有一定过拟合但泛化最好。"),
        ("原因：", "深度模型从零学习词表示，训练数据仅 22,500 条，缺少预训练语义知识。"),
    ],
    7.55,
    1.55,
    5.15,
    3.7,
    size=13,
    space_after=8,
)
add_card(slide, 0.55, 4.95, 12.15, 1.25, LIGHT_BLUE)
add_textbox(slide, "Baseline 为什么更强？", 0.82, 5.15, 3.2, 0.35, size=15, bold=True, color=BLUE)
add_textbox(slide, "IMDB 评论较长、情感词与二元短语信号明显；TF-IDF 1-2 gram 直接刻画全局词汇与短语统计，逻辑回归正则化后泛化稳定。深度模型需要从零学习表示，更容易记住训练集。", 0.82, 5.55, 11.45, 0.5, size=12.2, color=DARK_TEXT)
add_footer(slide, 8)
set_notes(slide, "训练曲线说明两个深度模型都出现了过拟合：TextCNN 训练准确率到 96.79%，但验证只有 87% 左右；BiLSTM 在第 2 轮后验证损失就上升，触发早停。而基线 TF-IDF 配合逻辑回归泛化更稳定。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "误差分析", "错误主要来自否定转折、混合情感和标签歧义")
error_baseline = error_analysis["models"]["baseline_lr"]
cards = [
    (str(error_baseline["total_errors"]), "基线错误样本", LIGHT_ORANGE, ORANGE),
    (str(error_baseline["high_confidence_errors"]), "高置信度错误（≥0.9）", LIGHT_BLUE, BLUE),
    (pct(error_baseline["error_rate_with_negation"]), "含否定词评论错误率", LIGHT_GREEN, GREEN),
]
for index, (value, label, fill, accent_color) in enumerate(cards):
    left = 0.55 + index * 4.12
    add_card(slide, left, 1.55, 3.82, 1.25, fill)
    add_textbox(slide, value, left + 0.22, 1.68, 3.3, 0.5, size=25, bold=True, color=accent_color)
    add_textbox(slide, label, left + 0.22, 2.25, 3.3, 0.3, size=12.5, color=DARK_TEXT)
add_bullets(
    slide,
    [
        ("否定与转折：", "如 “It's not Citizen Kane, but it does deliver.” 被误判为负向，模型放大 not 附近的负面信号。"),
        ("混合情感 / 反讽：", "评论同时包含优点和缺点，整体态度依赖转折与语境，词袋和 CNN 难以稳定判断。"),
        ("标签歧义：", "部分评论主观性强、评分标准不明确，高置信度错误可能包含标签噪声。"),
        ("长评论截断：", "max_len=256 低于 token 长度 95% 分位数 317，长评论尾部信息可能丢失。"),
    ],
    0.55,
    3.15,
    6.6,
    3.2,
    size=12.5,
    space_after=7,
)
add_card(slide, 7.35, 3.05, 5.35, 3.05, LIGHT_GRAY)
top_case = error_analysis["top_error_cases"][3]
snippet = re.sub(r"<[^>]+>", " ", top_case["text"])
snippet = " ".join(snippet.split())
if len(snippet) > 150:
    snippet = snippet[:150] + "..."
add_textbox(slide, "典型高置信度错误", 7.62, 3.25, 4.7, 0.35, size=15, bold=True, color=NAVY)
add_textbox(slide, f"真实：正向  →  预测：负向  |  置信度 {f4(top_case['confidence'])}", 7.62, 3.68, 4.8, 0.3, size=11.5, color=ORANGE, bold=True)
add_textbox(slide, f"“{snippet}”", 7.62, 4.08, 4.8, 1.35, size=11.5, color=DARK_TEXT, line_spacing=1.15)
add_textbox(slide, "否定词 + 混合评价叠加，使模型过度自信地预测为负向。", 7.62, 5.48, 4.8, 0.45, size=11.5, color=MID_GRAY)
add_footer(slide, 9)
set_notes(slide, "误差分析发现，基线一共有 2,615 个错误，其中 229 个是置信度超过 0.9 的高置信错误。典型问题是带否定和转折的混合评价，比如这句 It's not Citizen Kane, but it does deliver，真实是正向但模型非常自信地判成负向。")

slide = prs.slides.add_slide(blank_layout)
add_title(slide, "结论与展望", "必做任务完整实现，结果真实可复现")
conclusions = [
    ("主要结论", LIGHT_ORANGE, ORANGE, [
        "完成 IMDB 预处理、分层划分、TF-IDF+LR、TextCNN、BiLSTM 全流程",
        "测试集最佳：TF-IDF + LR，Macro-F1 0.8954，AUC 0.9605",
        "强基线在中等规模长文本情感分类中仍非常有竞争力",
        "深度模型从零训练出现过拟合，BiLSTM 尤其表现为正向召回偏低",
    ]),
    ("当前局限", LIGHT_BLUE, BLUE, [
        "只完成必做内容，未引入预训练词向量或 BERT",
        "max_len=256 会截断少量长评论",
        "未做多随机种子稳定性分析与交叉验证",
        "错误分析以定性归纳为主，未做人工标注复核",
    ]),
    ("改进方向", LIGHT_GREEN, GREEN, [
        "引入预训练词向量或 BERT 微调，提升语义表示",
        "增加序列长度或使用分段 / 层次化建模",
        "加入否定作用域、转折词和注意力机制",
        "尝试模型融合、置信度校准与标签噪声处理",
    ]),
]
for index, (title_text, fill, accent_color, items) in enumerate(conclusions):
    left = 0.55 + index * 4.12
    add_card(slide, left, 1.55, 3.82, 3.85, fill)
    add_textbox(slide, title_text, left + 0.25, 1.78, 3.25, 0.4, size=18, bold=True, color=accent_color)
    add_bullets(slide, items, left + 0.25, 2.35, 3.3, 2.8, size=12.2, space_after=6)
add_card(slide, 0.55, 5.75, 12.15, 0.85, NAVY)
add_textbox(slide, "谢谢各位老师，请批评指正！", 0.8, 5.98, 11.65, 0.4, size=22, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_footer(slide, 10)
set_notes(slide, "最后总结一下：本次必做任务全部完成并可复现，最重要的发现是 TF-IDF+LR 强基线在 IMDB 上表现最好。后续如果继续扩展，可以考虑预训练词向量或 BERT 微调、增加序列长度、引入注意力和模型融合。我的汇报到这里，谢谢各位老师。")

output_path = resolve_path("report/slides.pptx")
output_path.parent.mkdir(parents=True, exist_ok=True)
prs.save(output_path)
print(f"Slides saved to {output_path}")
