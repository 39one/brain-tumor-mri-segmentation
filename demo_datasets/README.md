# Demo Datasets

该目录由 `python prepare_demo_datasets.py` 生成。脚本只读取 `brain_tumor_dataset` 原始数据，并将 MRI 图像和对应 mask 复制/转换为 PNG，不会移动或删除原始数据。

## 目录结构

```text
demo_datasets/
  train_samples/
    images/
    masks/
  val_samples/
    images/
    masks/
  exam_samples/
    images/
    masks/
  manifest.csv
  README.md
```

## 用途说明

- `train_samples/`：训练集，用于模型参数学习。
- `val_samples/`：验证集，用于训练过程中调参、早停和保存最佳模型。
- `exam_samples/`：考试/盲测集，用于训练完成后的最终测试、面试现场演示和网页样例入口，不参与训练和验证。

## 当前数量

- train_samples：2750 张，其中有肿瘤 mask 961 张
- val_samples：589 张，其中有肿瘤 mask 206 张
- exam_samples：590 张，其中有肿瘤 mask 206 张

## 重要说明

该划分主要用于项目训练流程、功能测试和面试盲测流程，不代表严格医学模型评估。如果当前模型已经使用 `brain_tumor_dataset` 训练过，`exam_samples` 也不能被宣称为严格意义上的独立测试集。

网页 Demo 默认优先使用 `exam_samples/images/` 中前 3-6 张 PNG 作为“演示样例 MRI 切片”。
