# Cleanup Report

本报告只给出清理建议，不删除任何文件或目录。

## 1. 建议保留的文件/目录

- `brain_tumor_dataset/`
  - 原始 MRI 图像和 mask 来源，训练数据整理脚本依赖它读取原始图像和 `_mask` 标注。
- `data/`
  - 现有实验脚本仍可能依赖其中的 NIfTI 示例数据。
- `demo_datasets/train_samples/`
  - 当前训练脚本 `train_demo_unet.py` 的训练集来源。
- `demo_datasets/val_samples/`
  - 当前训练脚本 `train_demo_unet.py` 的验证集来源。
- `demo_datasets/exam_samples/`
  - 当前网页 Demo 的样例来源，也是训练完成后的盲测/演示数据。
- `demo_datasets/README.md`
  - 说明当前 `train/val/exam` 数据集用途和注意事项，建议提交。
- `demo_datasets/manifest.csv`
  - 记录整理后 image/mask 与原始 image/mask 的对应关系，网页真实 Mask 匹配优先使用它，建议提交。
- `checkpoints/best_demo_unet.pth`
  - 新训练脚本的最佳模型输出路径；如果已经训练生成，应保留但不要提交 Git。
- `*.pth`
  - 现有模型权重，网页推理依赖这些文件。
- `app_web.py`、`inference.py`、`prepare_demo_datasets.py`、`train_demo_unet.py`、`unet_model.py`
  - 当前网页推理、数据整理和训练流程使用的核心源码。

## 2. 建议忽略但不删除的文件/目录

- `checkpoints/`
  - 训练输出目录，可能包含大体积权重文件；已加入 `.gitignore`。
- `demo_datasets/**/*.png`
  - 由 `prepare_demo_datasets.py` 从原始数据复制/转换生成，数量多，不建议提交；已加入 `.gitignore`。
- `demo_samples/`
  - 旧版网页样例回退目录，当前有 `demo_datasets/exam_samples/images` 时不会优先使用；已加入 `.gitignore`。
- `.idea/`
  - PyCharm 项目配置，通常是本机环境文件；已被 `.gitignore` 忽略。
- `__pycache__/`
  - Python 字节码缓存，可自动生成；已被 `.gitignore` 忽略。
- `*.log`、`*.err`
  - 运行日志或错误日志；已被 `.gitignore` 忽略。
- `.gradio/`、`outputs/`、`results/`
  - 运行时或实验输出目录；已被 `.gitignore` 忽略。

## 3. 可以删除的临时文件/目录

删除前建议确认当前没有正在运行的程序占用这些文件。

- `app_web.err`
  - 当前大小为 0，属于运行错误日志，可删除。
- `app_web.log`
  - 当前大小为 0，属于运行日志，可删除。
- `gradio_app_web.err.log`
  - 当前大小为 0，属于 Gradio 启动验证日志，可删除。
- `gradio_app_web.out.log`
  - 当前大小为 0，属于 Gradio 启动验证日志，可删除。
- `__pycache__/`
  - 可由 Python 自动重新生成，可删除。

## 4. 不确定是否能删除，需要确认的文件/目录

- `demo_samples/`
  - 当前页面优先使用 `demo_datasets/exam_samples/images`，但 `demo_samples/` 仍是 `app_web.py` 的回退样例来源。如果确认永远先运行 `prepare_demo_datasets.py`，可以考虑删除；否则建议保留但不提交。
- `demo_datasets/realworld_samples/`
  - 旧版演示样例目录。当前代码不再引用它，可以在确认不需要旧录屏样例后删除。
- `demo_datasets/test_samples/`
  - 旧版测试样例目录。当前代码不再引用它，可以在确认不需要旧划分后删除。
- `convert_to_png.py`
  - 看起来是早期图像转换脚本；当前 `prepare_demo_datasets.py` 已覆盖训练/演示数据整理需求。是否删除取决于是否还需要保留早期实验流程。
- `data_viewer.py`
  - 数据查看脚本，可能用于人工检查数据；建议确认用途后再决定。
- `download.py`
  - 数据下载脚本，可能用于复现原始数据获取；建议确认用途后再决定。
- `make_tags.py`
  - 标签或元数据处理脚本，当前网页和训练主流程未引用；建议确认用途后再决定。
- `test_heatmap.py`、`test_threshold_radar.py`、`test_visualize.py`
  - 实验和可视化脚本，可能用于项目展示或历史实验；建议确认是否仍需要。
- `train.py`、`train_real_data.py`、`train_real_data_extreme.py`
  - 旧训练脚本。当前新增 `train_demo_unet.py`，但这些脚本可能记录历史实验流程，不建议直接删除。

## 5. Git 提交建议

建议提交源码、说明文档和 manifest，不提交图片数据、缓存、日志或权重。

推荐暂存：

```powershell
git add app_web.py inference.py prepare_demo_datasets.py train_demo_unet.py README.md run_web.md .gitignore CLEANUP_REPORT.md demo_datasets/README.md demo_datasets/manifest.csv
```

不要使用 `git add .`，避免误加本地生成文件。
