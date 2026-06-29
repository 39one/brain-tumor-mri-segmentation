from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

from inference import available_models, default_model_name, make_preview_image, predict_mri


APP_TITLE = "脑肿瘤 MRI 智能分割分析系统"
PREFERRED_MODEL = "ResNet34 U-Net（本次训练）"
AVAILABLE_MODELS = available_models()
DEFAULT_MODEL = PREFERRED_MODEL if PREFERRED_MODEL in AVAILABLE_MODELS else default_model_name()
BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "brain_tumor_dataset" / "data"
DEMO_SAMPLE_DIR = BASE_DIR / "demo_samples"
DEMO_EXAM_IMAGE_DIR = BASE_DIR / "demo_datasets" / "exam_samples" / "images"


CSS = """
.app-shell {
    max-width: 1280px;
    margin: 0 auto;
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
                with gr.Row():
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

        gr.Markdown(
            """
### 项目说明
- 使用现有 `.pth` 权重进行深度学习推理，无需重新训练模型。
- 包含医学图像预处理流程：格式标准化、尺寸调整、张量转换和模型匹配归一化。
- 输出预测分割掩膜、概率热力图和分割叠加图，便于观察模型预测结果。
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


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
        css=CSS,
    )
