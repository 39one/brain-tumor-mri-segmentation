# Web Demo 运行说明

## 1. 安装依赖

在项目根目录运行：

```bash
pip install -r requirements.txt
```

如果已经安装过 PyTorch，可以先直接运行 Demo；缺少哪个包再按提示安装。

## 2. 启动网页

如果需要先整理网页演示样例和三类演示数据集，运行：

```bash
python prepare_demo_datasets.py
```

```bash
python app_web.py
```

启动成功后访问：

```text
http://127.0.0.1:7860
```

## 3. 推荐演示方式

1. 优先使用页面中的“演示样例 MRI 切片”缩略图，或上传一张 `.png/.jpg/.jpeg/.tif/.tiff` MRI 切片。
2. 上传后左侧“上传图像预览”会显示后端读取并转换后的预览图，不依赖浏览器直接预览 tif。
3. 选择默认模型 `ResNet34 U-Net（推荐）`。
4. 点击 `开始分析`。
5. 展示四个结果区域：
   - 原始 MRI 图像
   - 预测分割掩膜
   - 概率热力图
   - 分割叠加图
6. 调整 `分割阈值`，观察预测 mask 的变化。

## 4. Demo 数据集

运行 `python prepare_demo_datasets.py` 后会生成：

- `demo_datasets/train_samples/images` 和 `demo_datasets/train_samples/masks`：训练集，用于模型参数学习。
- `demo_datasets/val_samples/images` 和 `demo_datasets/val_samples/masks`：验证集，用于训练过程中调参、早停和保存最佳模型。
- `demo_datasets/exam_samples/images` 和 `demo_datasets/exam_samples/masks`：考试/盲测集，用于训练完成后的最终测试、面试现场演示和网页样例入口，不参与训练和验证。

网页 Demo 默认优先使用 `demo_datasets/exam_samples/images/` 中前 3-6 张 PNG。

训练新的 Simple U-Net 基线模型：

```bash
python train_demo_unet.py
```

最佳模型会保存到 `checkpoints/best_demo_unet.pth`。

该划分主要用于项目演示、功能测试和面试盲测流程，不代表严格医学模型评估。

## 5. 常见问题

### 找不到模型文件

确认以下文件位于项目根目录：

```text
extreme_brain_ResNet34unet.pth
real_brain_unet.pth
extreme_brain_unet.pth
```

### 缺少 segmentation_models_pytorch

运行：

```bash
pip install segmentation-models-pytorch
```

或者完整安装：

```bash
pip install -r requirements.txt
```

### 端口被占用

如果 `7860` 端口被占用，可以在 `app_web.py` 最后一行修改 `server_port`，例如：

```python
demo.launch(server_name="127.0.0.1", server_port=7861, share=False)
```

## 6. 说明

该 Demo 使用已有 `.pth` 权重进行推理，不会重新训练模型，也不会修改数据集、PDF 报告或模型文件。
