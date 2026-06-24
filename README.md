# Brain Tumor MRI Analysis System

一个用于简历展示和本地演示的脑肿瘤 MRI 图像分割项目。项目基于 PyTorch 和 U-Net 系列模型，对 2D MRI 切片进行肿瘤区域预测，并在网页 Demo 中展示原图、预测 mask、概率热力图和叠加图。

> 说明：当前工程的主要能力是二值分割，不是独立的多类别分类系统。网页中的置信度指标来自分割概率图、预测区域面积和 mask 内平均概率。

## 技术栈

- Python
- PyTorch / TorchVision
- segmentation-models-pytorch
- ResNet34 U-Net
- Pillow / NumPy
- Gradio
- SimpleITK / OpenCV / Matplotlib 用于数据查看、实验和可视化脚本

## 功能亮点

- 使用现有 `.pth` 权重完成本地推理，不需要重新训练。
- 支持上传 `.tif`、`.png`、`.jpg` 等常见图像格式。
- 自动完成 MRI 图像预处理：RGB/灰度转换、缩放、Tensor 转换、归一化。
- 输出预测 mask、概率热力图、肿瘤区域叠加图。
- 展示分割相关指标：预测区域占比、最大概率、mask 内平均概率。
- 提供专业化网页 Demo，适合简历讲解和录屏展示。

## 当前项目能力

- 输入：单张 2D 脑部 MRI 切片图像。
- 输出：二值肿瘤分割 mask、概率热力图、叠加可视化图、分割置信指标。
- 主要模型：`segmentation_models_pytorch.Unet`，encoder 为 `resnet34`，输入 3 通道，输出 1 通道二值分割图。
- 辅助模型：`SimpleUNet`，输入 1 通道，输出 1 通道二值分割图。

## 现有模型文件说明

| 文件 | 推断用途 |
| --- | --- |
| `extreme_brain_ResNet34unet.pth` | ResNet34-UNet 分割模型，网页 Demo 默认使用 |
| `real_brain_unet.pth` | 手写轻量 SimpleUNet，在真实 MRI-mask 成对数据上训练 |
| `extreme_brain_unet.pth` | 手写轻量 SimpleUNet 的扩展训练版本 |

## 项目结构

```text
.
├── app_web.py                         # Gradio 网页 Demo 入口
├── inference.py                       # 模型加载、预处理、推理和可视化封装
├── prepare_demo_datasets.py           # 将原始 MRI 数据整理为演示用 PNG 数据集
├── unet_model.py                      # 手写轻量 U-Net 模型定义
├── train_real_data_extreme.py         # ResNet34-UNet 训练脚本
├── train_real_data.py                 # SimpleUNet 真实数据训练脚本
├── test_evaluate.py                   # Dice / IoU 评估脚本
├── test_visualize.py                  # 分割结果可视化脚本
├── test_heatmap.py                    # 特征热力图实验脚本
├── brain_tumor_dataset/               # MRI 图像与 mask 数据集
├── demo_datasets/                     # 由脚本生成的演示/自测/盲测 PNG 数据
├── data/                              # NIfTI 示例数据
├── pdf/                               # 训练或实验报告
├── *.pth                              # 已训练模型权重
├── requirements.txt
└── run_web.md
```

## 本地运行方式

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 启动网页 Demo：

如需先整理演示数据集，运行：

```bash
python prepare_demo_datasets.py
```

脚本会读取 `brain_tumor_dataset`，复制并转换 PNG 到 `demo_datasets/`，不会移动或删除原始数据。

```bash
python app_web.py
```

3. 浏览器打开：

```text
http://127.0.0.1:7860
```

## 演示流程

1. 打开网页后确认标题为 `脑肿瘤 MRI 智能分割分析系统`。
2. 上传一张脑部 MRI 切片，或点击页面中的“演示样例 MRI 切片”缩略图。
3. 左侧“上传图像预览”会显示后端转换后的 MRI 预览图，支持 `.png/.jpg/.jpeg/.tif/.tiff`。
4. 选择默认模型 `ResNet34 U-Net（推荐）`。
5. 点击 `开始分析`。
6. 查看原图、预测 mask、概率热力图、叠加图和分割指标。
7. 调整阈值观察 mask 区域变化。

## Demo 数据集划分

运行 `python prepare_demo_datasets.py` 后会生成：

- `demo_datasets/train_samples/images` 和 `demo_datasets/train_samples/masks`：训练集，用于模型参数学习。
- `demo_datasets/val_samples/images` 和 `demo_datasets/val_samples/masks`：验证集，用于训练过程中调参、早停和保存最佳模型。
- `demo_datasets/exam_samples/images` 和 `demo_datasets/exam_samples/masks`：考试/盲测集，用于训练完成后的最终测试、面试现场演示和网页样例入口，不参与训练和验证。

网页 Demo 默认优先使用 `demo_datasets/exam_samples/images/` 中前 3-6 张 PNG 作为样例缩略图；如果该目录不存在，会回退到 `demo_samples/` 的少量 PNG 样例。

该划分主要用于项目演示、功能测试和面试盲测流程，不代表严格医学模型评估。如果当前模型已经使用 `brain_tumor_dataset` 训练过，`exam_samples` 不能被宣称为严格意义上的独立测试集。

整理完成后可以运行以下命令训练新的 Simple U-Net 基线模型：

```bash
python train_demo_unet.py
```

最佳模型会保存到 `checkpoints/best_demo_unet.pth`。

## 简历描述示例

- 基于 PyTorch 构建脑肿瘤 MRI 图像分割系统，使用 ResNet34-UNet 对 2D MRI 切片进行肿瘤区域预测。
- 封装本地推理流程，包括医学图像预处理、模型权重加载、概率图后处理和分割结果可视化。
- 使用 Gradio 搭建可交互 Web Demo，支持上传 MRI 图像并展示原图、mask、热力图和叠加结果，便于项目演示和录屏展示。
- 通过 Dice、IoU 等指标脚本支持模型效果评估，并保留训练、测试和可视化流程。

## 注意事项

- 本项目用于学习、作品集和技术演示，不用于临床诊断。
- 默认不重新训练模型，优先使用仓库内已有 `.pth` 权重。
- 数据集、模型权重和报告文件已保留，不应在整理项目时删除或覆盖。
