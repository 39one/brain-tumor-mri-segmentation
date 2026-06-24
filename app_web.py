from pathlib import Path

import gradio as gr

from inference import available_models, default_model_name, predict_mri


APP_TITLE = "Brain Tumor MRI Analysis System"
DEFAULT_MODEL = default_model_name()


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


def find_example_images(max_items: int = 3) -> list[list[object]]:
    dataset_root = Path(__file__).resolve().parent / "brain_tumor_dataset" / "data"
    if not dataset_root.exists():
        return []

    examples = []
    for path in sorted(dataset_root.glob("**/*.tif")):
        if "_mask" in path.name:
            continue
        examples.append([str(path), DEFAULT_MODEL, 0.5])
        if len(examples) >= max_items:
            break
    return examples


def format_metrics(result: dict) -> str:
    area_percent = result["area_ratio"] * 100
    max_prob = result["max_probability"] * 100
    mean_prob = result["mean_probability"] * 100

    return f"""
<div class="metric-panel">
  <h3>Prediction Summary</h3>
  <p><strong>Status:</strong> {result["status"]}</p>
  <p><strong>Model:</strong> {result["model"]}</p>
  <p><strong>Device:</strong> {result["device"]}</p>
  <p><strong>Threshold:</strong> {result["threshold"]:.2f}</p>
  <p><strong>Predicted tumor area:</strong> {area_percent:.2f}% of the slice</p>
  <p><strong>Maximum probability:</strong> {max_prob:.2f}%</p>
  <p><strong>Mean probability inside mask:</strong> {mean_prob:.2f}%</p>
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
        format_metrics(result),
    )


with gr.Blocks(title=APP_TITLE) as demo:
    with gr.Column(elem_classes=["app-shell"]):
        gr.HTML(
            f"""
            <section class="hero">
              <h1>{APP_TITLE}</h1>
              <p>
                A local deep learning demo for assisted brain tumor MRI analysis.
                Upload a 2D MRI slice to run segmentation inference and review the
                predicted mask, probability heatmap, and overlay visualization.
              </p>
            </section>
            """
        )

        with gr.Row():
            with gr.Column(scale=4):
                gr.Markdown("### Input")
                input_image = gr.Image(type="pil", label="Upload MRI image")
                model_choice = gr.Dropdown(
                    choices=available_models(),
                    value=DEFAULT_MODEL,
                    label="Model",
                )
                threshold = gr.Slider(
                    minimum=0.05,
                    maximum=0.95,
                    value=0.5,
                    step=0.05,
                    label="Segmentation threshold",
                )
                analyze_btn = gr.Button("Run Analysis", variant="primary")

                gr.Markdown(
                    """
This system is designed for assisted MRI image analysis demos. It performs
binary tumor segmentation and reports segmentation-derived confidence metrics;
it is not a clinical diagnostic tool.
"""
                )

            with gr.Column(scale=8):
                gr.Markdown("### Results")
                with gr.Row():
                    original_view = gr.Image(type="pil", label="Original MRI")
                    overlay_view = gr.Image(type="pil", label="Overlay")
                with gr.Row():
                    mask_view = gr.Image(type="pil", label="Predicted Mask")
                    heatmap_view = gr.Image(type="pil", label="Probability Heatmap")
                metrics_view = gr.HTML(label="Prediction Summary")

        examples = find_example_images()
        if examples:
            gr.Examples(
                examples=examples,
                inputs=[input_image, model_choice, threshold],
                label="Sample MRI slices",
            )

        gr.Markdown(
            """
### Project Highlights
- Deep learning inference with existing `.pth` weights, no retraining required.
- Medical image preprocessing: format normalization, resizing, tensor conversion, and model-specific normalization.
- Visual outputs for segmentation review: binary mask, probability heatmap, and overlay image.
- Local web demo suitable for resume walkthroughs and screen recordings.
"""
        )

    analyze_btn.click(
        fn=run_analysis,
        inputs=[input_image, model_choice, threshold],
        outputs=[original_view, mask_view, heatmap_view, overlay_view, metrics_view],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
        css=CSS,
    )
