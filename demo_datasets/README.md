# Demo Datasets

该目录由 `python prepare_demo_datasets.py` 生成。脚本只读取 `brain_tumor_dataset` 原始数据，并将可用 MRI 切片复制/转换为 PNG，不会移动或删除原始数据。

## 目录说明

- `test_samples/`：测试数据集，用于开发时自测网页、推理流程、上传预览、模型输出是否正常。
- `exam_samples/`：考试数据集，也可以理解为面试盲测数据集。用于模拟面试官临时抽图测试，平时不要拿来调页面效果。
- `realworld_samples/`：实战演示数据集，用于录屏、简历展示和正式演示。脚本会优先选择 mask 区域更明显、图像对比度更适合展示的样例。

## 当前数量

- test_samples：2357
- exam_samples：786
- realworld_samples：786

## 重要说明

该划分主要用于项目演示、功能测试和面试盲测流程，不代表严格医学模型评估。如果当前模型已经使用 `brain_tumor_dataset` 训练过，`exam_samples` 也不能被宣称为严格意义上的独立测试集。

网页 Demo 默认优先使用 `realworld_samples/` 中前 3-6 张 PNG 作为“演示样例 MRI 切片”。
