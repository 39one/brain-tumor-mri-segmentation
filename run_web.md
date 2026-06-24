# Web Demo 运行说明

## 1. 安装依赖

在项目根目录运行：

```bash
pip install -r requirements.txt
```

如果已经安装过 PyTorch，可以先直接运行 Demo；缺少哪个包再按提示安装。

## 2. 启动网页

```bash
python app_web.py
```

启动成功后访问：

```text
http://127.0.0.1:7860
```

## 3. 推荐演示方式

1. 选择默认模型 `ResNet34 U-Net (recommended)`。
2. 上传一张 MRI 切片，或使用页面下方的示例图片。
3. 点击 `Run Analysis`。
4. 展示四个结果区域：
   - Original MRI
   - Predicted Mask
   - Probability Heatmap
   - Overlay
5. 调整 `Segmentation threshold`，观察预测 mask 的变化。

## 4. 常见问题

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

## 5. 说明

该 Demo 使用已有 `.pth` 权重进行推理，不会重新训练模型，也不会修改数据集、PDF 报告或模型文件。
