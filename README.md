# Brain Tumor MRI Segmentation

## 项目简介

一个面向学习、科研和简历展示的 2D 脑部 MRI 肿瘤区域二值分割项目。项目使用 PyTorch 与 `segmentation_models_pytorch` 构建 ResNet34 U-Net，并通过 Gradio 提供单图推理、真实 Mask 对比、数据集质量检查和 Exam 整体评估。

> [!IMPORTANT]
> 本项目不是临床诊断工具。模型输出仅用于算法学习、工程实践和项目演示，不得作为临床诊断依据。

## 功能亮点

- 上传 `.png`、`.jpg`、`.jpeg`、`.tif` 或 `.tiff` MRI 切片。
- 优先使用 `ResNet34 U-Net（本次训练）` 进行像素级二值分割。
- 展示原始 MRI、预测 Mask、真实标注 Mask、概率热力图和分割叠加图。
- 计算单图预测与真实 Mask 的 Dice 和 IoU。
- 检查 image/mask 路径、文件名、尺寸和基础空间对齐关系。
- 在未参与训练和验证的 exam split 上统计 all、positive 和 negative Dice/IoU。
- 输出 Positive Best/Worst 可视化，便于分析模型能力与局限。
- 支持 PNG/JPEG/TIF/TIFF 后端读取和统一预览。

## 技术栈

- Python 3.10
- PyTorch / TorchVision
- segmentation-models-pytorch
- ResNet34 U-Net / Simple U-Net
- Gradio
- Pillow / NumPy
- Matplotlib / OpenCV / SimpleITK

## 参考结果

当前本地 `ResNet34 U-Net（本次训练）` 在 exam split、阈值 `0.50` 下的最近一次结果：

| 数据分组 | 样本数 | 平均 Dice | 平均 IoU |
| --- | ---: | ---: | ---: |
| 全部样本 | 590 | 0.884248 | 0.853405 |
| Positive | 206 | 0.798127 | 0.709792 |
| Negative | 384 | 0.930448 | 0.930448 |

总体指标会受到大量空 Mask 样本影响，因此项目主要参考 Positive Dice 和 Positive IoU。该结果来自项目内部 exam split，不代表严格医学外部验证。

## 项目结构

```text
.
├── app_web.py                         # Gradio Web Demo 与三个功能 Tab
├── inference.py                       # 单图模型加载、预处理、推理和可视化
├── prepare_demo_datasets.py           # 原始 MRI/Mask 配对、转换和 70/15/15 划分
├── train_demo_resnet34_unet.py        # 当前 ResNet34 U-Net 训练入口
├── train_demo_unet.py                 # Simple U-Net 基线训练入口
├── evaluate_exam.py                   # Exam 整体 Dice/IoU 与 Best/Worst 输出
├── check_dataset_pairs.py             # 数据配对、尺寸和基础对齐检查
├── unet_model.py                      # Simple U-Net 模型定义
├── legacy/                            # 早期实验、调试和可视化脚本
│   └── README.md                      # Legacy 脚本使用边界与注意事项
├── LEGACY_FILES.md                    # 旧脚本逐文件用途和替代入口
├── demo_datasets/
│   ├── README.md                      # 数据划分说明（可提交）
│   ├── manifest.csv                   # 数据清单与配对元数据（可提交）
│   ├── train_samples/                 # 生成数据，不提交
│   ├── val_samples/                   # 生成数据，不提交
│   └── exam_samples/                  # 生成数据，不提交
├── brain_tumor_dataset/               # 原始数据集，不提交
├── checkpoints/                       # 训练权重，不提交
├── evaluation_outputs/                # 评估 CSV 和图片，不提交
├── sanity_checks/                     # 数据检查报告和图片，不提交
├── requirements.txt
├── run_web.md
└── LICENSE
```

早期训练、测试和可视化脚本统一保存在 `legacy/`，用于追踪实验过程，不属于当前主流程。具体用途和替代入口见 [LEGACY_FILES.md](LEGACY_FILES.md)。

## 环境安装

推荐使用 Conda 创建独立环境：

```bash
conda create -n med_cv python=3.10
conda activate med_cv
pip install -r requirements.txt
```

也可以在已有 Python 3.10 环境中执行：

```bash
pip install -r requirements.txt
```

安装完成后可检查核心依赖：

```bash
python -c "import torch, gradio, segmentation_models_pytorch; print('dependencies ok')"
```

## 数据集准备

原始数据不包含在 GitHub 仓库中。请将 MRI 图像和对应 `_mask` 文件放入：

```text
brain_tumor_dataset/
```

支持 `.png`、`.jpg`、`.jpeg`、`.tif` 和 `.tiff`。图像 `sample.tif` 对应的 Mask 应命名为 `sample_mask.tif`，扩展名也可以是其他受支持格式。

运行整理脚本：

```bash
python prepare_demo_datasets.py
```

脚本只读取原始数据，不移动或删除文件。输出结构：

```text
demo_datasets/
├── train_samples/
│   ├── images/
│   └── masks/
├── val_samples/
│   ├── images/
│   └── masks/
├── exam_samples/
│   ├── images/
│   └── masks/
├── manifest.csv
└── README.md
```

默认划分比例为 train 70%、val 15%、exam 15%。训练仅使用 train，训练过程验证仅使用 val，exam 只用于训练完成后的评估和网页演示。

运行数据质量检查：

```bash
python check_dataset_pairs.py
```

报告和抽样叠加图会写入 `sanity_checks/`，该目录不提交 GitHub。

## 模型训练

训练 ResNet34 U-Net：

```bash
python train_demo_resnet34_unet.py
```

默认配置为 40 epochs、batch size 8、输入尺寸 128。可显式指定参数：

```bash
python train_demo_resnet34_unet.py --epochs 40 --batch-size 8 --lr 0.0001
```

最佳模型按验证集 Positive Dice 保存到：

```text
checkpoints/best_demo_resnet34_unet.pth
```

训练 Simple U-Net 基线：

```bash
python train_demo_unet.py
```

模型权重不会提交 GitHub。首次运行 Demo 前，需要自行训练，或在本地将兼容权重放到对应 `checkpoints/` 路径。

## Web Demo 运行

```bash
python app_web.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

页面包含三个 Tab：

1. **单图分割分析**：上传或选择 exam 样例，展示预测 Mask、真实 Mask、热力图、叠加图和单图指标。
2. **数据集质量检查**：运行配对检查并查看 image/mask overlay。
3. **Exam 整体评估**：读取最近评估结果，或由用户主动触发完整评估。

网页会优先选择 `ResNet34 U-Net（本次训练）`；如果对应权重不存在，则回退到当前实际可用模型。

## Exam 评估

使用 ResNet34 U-Net 在 exam split 上执行完整评估：

```bash
python evaluate_exam.py --model resnet34
```

可指定统一分割阈值：

```bash
python evaluate_exam.py --model resnet34 --threshold 0.50
```

结果保存到：

```text
evaluation_outputs/resnet34_unet/
├── exam_metrics.csv
├── evaluation_metadata.json
├── positive_best_10/
└── positive_worst_10/
```

评估脚本只读取 `demo_datasets/exam_samples/`，不会使用 train 或 val。

## GitHub 上传说明

### 建议包含在仓库中

- 核心源码：`app_web.py`、`inference.py`、数据整理、训练、检查和评估脚本。
- 模型定义：`unet_model.py`。
- 环境说明：`requirements.txt`。
- 项目文档：`README.md`、`run_web.md`、学习和录屏说明文档。
- 历史说明：`legacy/README.md` 和 `LEGACY_FILES.md`；`legacy/` 中脚本仅用于保留早期实验记录。
- 数据说明：`demo_datasets/README.md`。
- 数据元信息：`demo_datasets/manifest.csv`。该文件约 1.3 MB，仅包含路径和统计信息，不包含 MRI 像素数据。
- 开源协议：`LICENSE`。

### 不包含在仓库中

- 原始数据：`brain_tumor_dataset/`、`data/`。
- 生成的数据图片：`demo_datasets/train_samples/`、`val_samples/`、`exam_samples/`、`demo_samples/`。
- 模型权重：`checkpoints/`、`*.pth`、`*.pt`、`*.ckpt`。
- 运行输出：`evaluation_outputs/`、`sanity_checks/`、`outputs/`、`results/`。
- 日志和缓存：`*.log`、`*.err`、`__pycache__/`、`.pytest_cache/`、`.gradio/`。
- 本地环境和配置：`.env`、`.idea/`、`.venv/`、`venv/`、`env/`。
- 演示视频和录屏文件。

克隆仓库后，用户需要自行准备符合许可要求的数据集和模型权重。请勿将来源不明或无再分发许可的医学数据、患者信息或第三方权重上传到公开仓库。

## 注意事项

- 本项目仅用于学习、科研和简历展示，不用于临床诊断。
- 当前任务是肿瘤区域二值分割，不是肿瘤类型分类。
- `exam_samples` 是项目内部保留划分，不等同于跨机构、跨设备的临床外部测试集。
- Dice/IoU 结果会受到数据划分、模型权重、预处理和阈值影响。
- Empty Mask 表示该切片没有标注肿瘤区域，不等于数据错误。
- 数据集和第三方模型可能有独立许可；仓库中的 MIT License 只覆盖本项目自行编写的代码和文档。

## License

本项目使用 [MIT License](LICENSE)。
