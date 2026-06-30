from pathlib import Path
from html import escape

import gradio as gr
from PIL import Image, ImageOps

from check_dataset_pairs import DatasetCheckSummary, get_sanity_visual_paths, run_dataset_checks
from evaluate_exam import MODEL_CONFIGS, ExamEvaluationSummary, load_evaluation_summary, run_exam_evaluation
from inference import available_models, default_model_name, make_preview_image, predict_mri


APP_TITLE = "脑肿瘤 MRI 智能分割分析系统"
PREFERRED_MODEL = "ResNet34 U-Net（本次训练）"
AVAILABLE_MODELS = available_models()
DEFAULT_MODEL = PREFERRED_MODEL if PREFERRED_MODEL in AVAILABLE_MODELS else default_model_name()
BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "brain_tumor_dataset" / "data"
DEMO_SAMPLE_DIR = BASE_DIR / "demo_samples"
DEMO_EXAM_IMAGE_DIR = BASE_DIR / "demo_datasets" / "exam_samples" / "images"
EVAL_DISPLAY_TO_KEY = {config["display_name"]: key for key, config in MODEL_CONFIGS.items()}
EVAL_MODEL_CHOICES = list(EVAL_DISPLAY_TO_KEY)
EVAL_EXISTING_MODELS = [
    config["display_name"] for config in MODEL_CONFIGS.values() if config["checkpoint"].exists()
]
DEFAULT_EVAL_MODEL = (
    PREFERRED_MODEL
    if PREFERRED_MODEL in EVAL_EXISTING_MODELS
    else (EVAL_EXISTING_MODELS[0] if EVAL_EXISTING_MODELS else EVAL_MODEL_CHOICES[0])
)


def format_display_path(path: str | Path) -> str:
    """Format a filesystem path for display without exposing the project location."""
    raw_path = str(path)
    try:
        candidate = Path(path)
        resolved_path = candidate.resolve() if candidate.is_absolute() else (BASE_DIR / candidate).resolve()
        return resolved_path.relative_to(BASE_DIR.resolve()).as_posix()
    except (OSError, RuntimeError, TypeError, ValueError):
        try:
            return Path(path).name or raw_path
        except (OSError, TypeError, ValueError):
            return raw_path


CSS = """
.app-shell {
    max-width: 1280px;
    margin: 0 auto;
    overflow-x: hidden;
}
.hero {
    padding: 28px 30px;
    border: 1px solid #d7dee8;
    border-radius: 8px;
    background: linear-gradient(135deg, #f8fbff 0%, #eef5ff 100%);
}
.hero h1 {
    margin: 0 0 8px 0;
    font-size: 32px;
    line-height: 1.2;
    color: #102033;
}
.hero p {
    margin: 0;
    max-width: 860px;
    color: #45566d;
    font-size: 15px;
}
.section-title {
    margin: 4px 0 10px 0;
    color: #102033;
    font-weight: 700;
}
.metric-panel {
    border: 1px solid #d7dee8;
    border-radius: 8px;
    padding: 14px 16px;
    background: #fbfcfe;
}
.metric-panel h3 {
    margin-top: 0;
}
.note {
    color: #526173;
    font-size: 14px;
}
.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin: 10px 0;
}
.metric-card {
    border: 1px solid #d7dee8;
    border-radius: 6px;
    padding: 12px;
    background: #fbfcfe;
    min-width: 0;
}
.metric-card.emphasis {
    border-color: #2f7d58;
    background: #f2fbf6;
}
.metric-label {
    color: #526173;
    font-size: 13px;
}
.metric-value {
    color: #102033;
    font-size: 22px;
    font-weight: 700;
    margin-top: 4px;
}
.metadata-panel {
    border-left: 4px solid #4b6b88;
    padding: 10px 14px;
    background: #f7f9fc;
    word-break: break-word;
}
.status-pass { color: #1f6f4a; }
.status-warning { color: #9a6400; }
.status-fail { color: #a32929; }
"""


def prepare_demo_samples(max_items: int = 6) -> list[Path]:
    if not DATASET_ROOT.exists():
        return []

    DEMO_SAMPLE_DIR.mkdir(exist_ok=True)
    sample_paths = []
    for path in sorted(DATASET_ROOT.glob("**/*.tif")):
        if "_mask" in path.name:
            continue

        output_path = DEMO_SAMPLE_DIR / f"sample_{len(sample_paths) + 1:02d}.png"
        with Image.open(path) as image:
            display_image = ImageOps.autocontrast(image.convert("L"))
            display_image.save(output_path)

        sample_paths.append(output_path)
        if len(sample_paths) >= max_items:
            break

    return sample_paths


def get_demo_sample_paths(max_items: int = 6) -> list[Path]:
    if DEMO_EXAM_IMAGE_DIR.exists():
        paths = sorted(DEMO_EXAM_IMAGE_DIR.glob("*.png"))[:max_items]
        if paths:
            return paths
    return prepare_demo_samples(max_items=max_items)


def preview_uploaded_image(input_image):
    if input_image is None:
        return None, "请上传一张 png、jpg、jpeg、tif 或 tiff 格式的 MRI 图像。"

    try:
        return make_preview_image(input_image), "图像已读取，可点击“开始分析”。"
    except Exception as exc:
        return None, str(exc)


def select_demo_sample(evt: gr.SelectData):
    sample_paths = get_demo_sample_paths()
    index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if index is None or index >= len(sample_paths):
        raise gr.Error("示例图片选择失败，请重新选择。")
    sample_path = str(sample_paths[index])
    preview, status = preview_uploaded_image(sample_path)
    return sample_path, preview, status


def format_metrics(result: dict) -> str:
    area_percent = result["area_ratio"] * 100
    max_prob = result["max_probability"] * 100
    avg_prob = result["average_probability"] * 100
    mean_prob = result["mean_probability"] * 100
    if result["ground_truth_found"]:
        ground_truth_summary = f"""
  <p><strong>真实标注 Mask：</strong> 已找到</p>
  <p><strong>与真实 Mask 的 Dice：</strong> {result["ground_truth_dice"]:.4f}</p>
  <p><strong>与真实 Mask 的 IoU：</strong> {result["ground_truth_iou"]:.4f}</p>
"""
    else:
        ground_truth_summary = """
  <p><strong>真实标注：</strong> 未找到，无法计算 Dice / IoU</p>
"""

    return f"""
<div class="metric-panel">
  <h3>预测结果摘要</h3>
  <p><strong>检测状态：</strong> {result["status"]}</p>
  <p><strong>模型选择：</strong> {result["model"]}</p>
  <p><strong>运行设备：</strong> {result["device"]}</p>
  <p><strong>分割阈值：</strong> {result["threshold"]:.2f}</p>
  <p><strong>预测肿瘤面积占比：</strong> {area_percent:.2f}%</p>
  <p><strong>最大预测概率：</strong> {max_prob:.2f}%</p>
  <p><strong>平均预测概率：</strong> {avg_prob:.2f}%</p>
  <p><strong>掩膜区域平均概率：</strong> {mean_prob:.2f}%</p>
  {ground_truth_summary}
  <p class="note">{result["model_description"]}</p>
</div>
"""


def run_analysis(input_image, model_name: str, threshold: float):
    try:
        result = predict_mri(input_image, model_name, threshold)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    return (
        result["original"],
        result["mask"],
        result["heatmap"],
        result["overlay"],
        result["ground_truth_mask"],
        format_metrics(result),
    )


def _metric_card(label: str, value: str, emphasis: bool = False) -> str:
    emphasis_class = " emphasis" if emphasis else ""
    return f"""
    <div class="metric-card{emphasis_class}">
      <div class="metric-label">{escape(label)}</div>
      <div class="metric-value">{escape(value)}</div>
    </div>
    """


def format_dataset_check_summary(summary: DatasetCheckSummary) -> str:
    status_class = {"通过": "status-pass", "警告": "status-warning", "失败": "status-fail"}[summary.conclusion]
    cards = [
        _metric_card("总配对数量", str(summary.total_pairs)),
        _metric_card("Positive 样本", str(summary.positive_samples), emphasis=True),
        _metric_card("Negative / Empty Mask", str(summary.negative_samples)),
        _metric_card("缺失路径", str(summary.missing_paths)),
        _metric_card("文件名不匹配", str(summary.name_mismatch)),
        _metric_card("尺寸不匹配", str(summary.size_mismatch)),
        _metric_card("可疑对齐", str(summary.suspicious_alignment)),
    ]
    return f"""
    <div class="metadata-panel">
      <strong>检查结论：</strong>
      <span class="{status_class}"><strong>{summary.conclusion}</strong></span>
      <div class="note">{escape(summary.conclusion_detail)}</div>
      <div class="note">详细报告：{escape(format_display_path(summary.report_path))}</div>
    </div>
    <div class="metric-grid">{''.join(cards)}</div>
    """


def dataset_split_rows(summary: DatasetCheckSummary) -> list[list]:
    labels = {"train": "train_samples", "val": "val_samples", "exam": "exam_samples"}
    return [[labels[split], summary.split_counts[split]] for split in ("train", "val", "exam")]


def run_dataset_check_web():
    try:
        summary = run_dataset_checks(generate_visuals=True)
        visual_paths = [str(path) for path in summary.visual_paths]
        visual_message = f"已生成并加载 {len(visual_paths)} 张抽样叠加图。" if visual_paths else "检查已完成，但 sanity_checks 中没有可展示的抽样图。"
        status = f"**运行状态：数据检查完成。** {visual_message}"
        return status, format_dataset_check_summary(summary), dataset_split_rows(summary), visual_paths
    except Exception as exc:
        return f"**运行状态：数据检查失败。** {exc}", "", [], []


def evaluation_table_rows(summary: ExamEvaluationSummary) -> list[list]:
    return [
        [group.label, group.sample_count, round(group.mean_dice, 6), round(group.mean_iou, 6)]
        for group in summary.groups
    ]


def format_evaluation_summary(summary: ExamEvaluationSummary) -> str:
    positive = summary.groups[1]
    cards = [
        _metric_card("Exam 样本总数", str(summary.total_samples)),
        _metric_card("Positive 样本", str(summary.positive_samples), emphasis=True),
        _metric_card("Negative 样本", str(summary.negative_samples)),
        _metric_card("Positive Dice", f"{positive.mean_dice:.4f}", emphasis=True),
        _metric_card("Positive IoU", f"{positive.mean_iou:.4f}", emphasis=True),
    ]
    return f"""
    <div class="metadata-panel">
      <div><strong>当前模型：</strong>{escape(summary.model_name)}</div>
      <div><strong>Checkpoint：</strong>{escape(format_display_path(summary.checkpoint_path))}</div>
      <div><strong>分割阈值：</strong>{summary.threshold:.2f}</div>
      <div><strong>评估时间：</strong>{escape(summary.evaluated_at)}</div>
      <div><strong>指标文件：</strong>{escape(format_display_path(summary.metrics_path))}</div>
    </div>
    <div class="metric-grid">{''.join(cards)}</div>
    """


def _evaluation_output_values(summary: ExamEvaluationSummary, status: str):
    return (
        status,
        format_evaluation_summary(summary),
        evaluation_table_rows(summary),
        [str(path) for path in summary.best_visuals],
        [str(path) for path in summary.worst_visuals],
        summary.threshold,
    )


def _evaluation_error_values(prefix: str, exc: Exception):
    return f"**运行状态：{prefix}。** {exc}", "", [], [], [], gr.skip()


def _evaluation_model_key(model_name: str) -> str:
    if model_name not in EVAL_DISPLAY_TO_KEY:
        raise ValueError(f"未知评估模型：{model_name}")
    return EVAL_DISPLAY_TO_KEY[model_name]


def read_latest_evaluation_web(model_name: str):
    try:
        summary = load_evaluation_summary(_evaluation_model_key(model_name))
        return _evaluation_output_values(summary, "**运行状态：已读取最近评估结果，未重新运行模型。**")
    except Exception as exc:
        return _evaluation_error_values("读取最近评估结果失败", exc)


def rerun_evaluation_web(model_name: str, threshold: float, progress=gr.Progress()):
    try:
        model_key = _evaluation_model_key(model_name)

        def report(value: float, description: str) -> None:
            progress(value, desc=description)

        summary = run_exam_evaluation(model_key, threshold=float(threshold), progress_callback=report)
        return _evaluation_output_values(summary, "**运行状态：完整 Exam 评估完成，结果和图库已刷新。**")
    except Exception as exc:
        return _evaluation_error_values("完整 Exam 评估失败", exc)


INITIAL_SANITY_PATHS = get_sanity_visual_paths()
INITIAL_SANITY_STATUS = (
    f"检测到 sanity_checks 中已有 {len(INITIAL_SANITY_PATHS)} 张抽样图；点击“运行数据检查”可刷新统计和图片。"
    if INITIAL_SANITY_PATHS
    else "尚未找到 sanity_checks 抽样图，请点击“运行数据检查”生成。"
)

try:
    INITIAL_EVAL_SUMMARY = load_evaluation_summary(_evaluation_model_key(DEFAULT_EVAL_MODEL))
    INITIAL_EVAL_VALUES = _evaluation_output_values(
        INITIAL_EVAL_SUMMARY,
        "**运行状态：已自动读取最近评估结果，未重新运行模型。**",
    )
except Exception as exc:
    INITIAL_EVAL_SUMMARY = None
    INITIAL_EVAL_VALUES = (
        f"**运行状态：未找到可用的最近评估结果。** {exc}",
        "",
        [],
        [],
        [],
        0.5,
    )


with gr.Blocks(title=APP_TITLE) as demo:
    with gr.Column(elem_classes=["app-shell"]):
        gr.HTML(
            f"""
            <section class="hero">
              <h1>{APP_TITLE}</h1>
              <p>
                这是一个基于深度学习的本地演示系统，用于对 2D 脑部 MRI 切片进行肿瘤区域分割，
                并展示预测掩膜、概率热力图和叠加可视化结果。
              </p>
            </section>
            """
        )

        with gr.Tabs():
            with gr.Tab("单图分割分析"):
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.Markdown("### 输入")
                        input_image = gr.File(
                            label="上传 MRI 图像",
                            file_types=[".png", ".jpg", ".jpeg", ".tif", ".tiff"],
                            type="filepath",
                        )
                        input_preview = gr.Image(
                            type="pil",
                            label="上传图像预览",
                            interactive=False,
                        )
                        preview_status = gr.Markdown("请上传一张 png、jpg、jpeg、tif 或 tiff 格式的 MRI 图像。")
                        model_choice = gr.Dropdown(
                            choices=AVAILABLE_MODELS,
                            value=DEFAULT_MODEL,
                            label="模型选择",
                        )
                        threshold = gr.Slider(
                            minimum=0.05,
                            maximum=0.95,
                            value=0.5,
                            step=0.05,
                            label="分割阈值",
                        )
                        analyze_btn = gr.Button("开始分析", variant="primary")

                        gr.Markdown(
                            """
本系统用于脑部 MRI 图像分割演示，可输出二值分割掩膜和基于预测结果的置信度指标。
本系统仅用于学习、科研和简历项目演示，不作为临床诊断依据。
"""
                        )

                    with gr.Column(scale=8):
                        gr.Markdown("### 分析结果")
                        with gr.Row():
                            original_view = gr.Image(type="pil", label="原始 MRI 图像")
                            overlay_view = gr.Image(type="pil", label="分割叠加图")
                        with gr.Row():
                            mask_view = gr.Image(type="pil", label="预测分割掩膜")
                            ground_truth_view = gr.Image(type="pil", label="真实标注 Mask")
                        heatmap_view = gr.Image(type="pil", label="概率热力图")
                        metrics_view = gr.HTML(label="预测结果摘要")

                sample_paths = get_demo_sample_paths()
                if sample_paths:
                    sample_gallery = gr.Gallery(
                        value=[str(path) for path in sample_paths],
                        label="演示样例 MRI 切片",
                        columns=6,
                        rows=1,
                        height=180,
                        object_fit="contain",
                        allow_preview=False,
                    )
                    sample_gallery.select(
                        fn=select_demo_sample,
                        outputs=[input_image, input_preview, preview_status],
                    )

            with gr.Tab("数据集质量检查"):
                gr.Markdown(
                    """
### 数据集质量检查
该功能用于验证 MRI 图像与真实 Mask 的路径、文件名、尺寸和空间对齐关系，避免错误数据配对影响训练与评估结果。
"""
                )
                quality_run_btn = gr.Button("运行数据检查", variant="primary")
                quality_status = gr.Markdown(INITIAL_SANITY_STATUS)
                quality_summary = gr.HTML(
                    value='<div class="metadata-panel">点击“运行数据检查”后显示完整统计。</div>'
                )
                quality_split_table = gr.Dataframe(
                    value=[],
                    headers=["数据划分", "样本数量"],
                    datatype=["str", "number"],
                    type="array",
                    interactive=False,
                    row_count=3,
                    column_count=2,
                    max_height=220,
                    label="Train / Val / Exam 样本统计",
                )
                quality_gallery = gr.Gallery(
                    value=[str(path) for path in INITIAL_SANITY_PATHS],
                    label="Image + Ground Truth Mask 抽样叠加图",
                    columns=3,
                    rows=3,
                    height=620,
                    object_fit="contain",
                    allow_preview=True,
                )
                gr.Markdown(
                    """
**说明：** Empty Mask 表示该 MRI 切片没有标注肿瘤区域，属于 Negative 样本，不等于数据错误。
可疑对齐采用基础启发式规则筛查，出现警告时仍需要人工查看叠加图确认。
"""
                )

            with gr.Tab("Exam 整体评估"):
                gr.Markdown(
                    """
### Exam 整体评估
该功能在未参与训练的 exam 数据集上统一计算 Dice 和 IoU，并分别统计 Positive 与 Negative 样本表现。

**重点：** 总体指标会受到大量空 Mask 样本影响，Positive 指标更能反映模型对肿瘤区域的分割能力。
"""
                )
                with gr.Row():
                    eval_model_choice = gr.Dropdown(
                        choices=EVAL_MODEL_CHOICES,
                        value=DEFAULT_EVAL_MODEL,
                        label="评估模型",
                        scale=2,
                    )
                    eval_threshold = gr.Slider(
                        minimum=0.05,
                        maximum=0.95,
                        value=INITIAL_EVAL_VALUES[5],
                        step=0.05,
                        label="分割阈值",
                        scale=2,
                    )
                with gr.Row():
                    eval_read_btn = gr.Button("读取最近评估结果")
                    eval_run_btn = gr.Button("重新运行完整评估", variant="primary")

                eval_status = gr.Markdown(INITIAL_EVAL_VALUES[0])
                eval_summary = gr.HTML(value=INITIAL_EVAL_VALUES[1])
                eval_metrics_table = gr.Dataframe(
                    value=INITIAL_EVAL_VALUES[2],
                    headers=["数据分组", "样本数", "平均 Dice", "平均 IoU"],
                    datatype=["str", "number", "number", "number"],
                    type="array",
                    interactive=False,
                    row_count=3,
                    column_count=4,
                    max_height=240,
                    label="Exam 指标汇总",
                )
                eval_best_gallery = gr.Gallery(
                    value=INITIAL_EVAL_VALUES[3],
                    label="Positive Best 10",
                    columns=2,
                    rows=5,
                    height=760,
                    object_fit="contain",
                    allow_preview=True,
                )
                eval_worst_gallery = gr.Gallery(
                    value=INITIAL_EVAL_VALUES[4],
                    label="Positive Worst 10",
                    columns=2,
                    rows=5,
                    height=760,
                    object_fit="contain",
                    allow_preview=True,
                )

        gr.Markdown(
            """
### 项目说明
- 使用现有 `.pth` 权重进行深度学习推理和评估，不会重新训练模型。
- 数据检查与评估结果分别保存到 `sanity_checks/` 和 `evaluation_outputs/`。
- 本地 Gradio 网页演示，适合中文简历项目展示和录屏讲解。
- 本系统仅用于学习、科研和简历项目演示，不作为临床诊断依据。
"""
        )

    analyze_btn.click(
        fn=run_analysis,
        inputs=[input_image, model_choice, threshold],
        outputs=[original_view, mask_view, heatmap_view, overlay_view, ground_truth_view, metrics_view],
    )
    input_image.change(
        fn=preview_uploaded_image,
        inputs=[input_image],
        outputs=[input_preview, preview_status],
    )
    quality_run_btn.click(
        fn=run_dataset_check_web,
        outputs=[quality_status, quality_summary, quality_split_table, quality_gallery],
    )
    evaluation_outputs = [
        eval_status,
        eval_summary,
        eval_metrics_table,
        eval_best_gallery,
        eval_worst_gallery,
        eval_threshold,
    ]
    eval_read_btn.click(
        fn=read_latest_evaluation_web,
        inputs=[eval_model_choice],
        outputs=evaluation_outputs,
    )
    eval_run_btn.click(
        fn=rerun_evaluation_web,
        inputs=[eval_model_choice, eval_threshold],
        outputs=evaluation_outputs,
    )

demo.queue()


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
        css=CSS,
    )
