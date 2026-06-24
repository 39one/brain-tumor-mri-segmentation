import torch
import torch.nn as nn
import torch.optim as optim
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt

# 从你刚才写的文件里，把天才学生请出来
from unet_model import SimpleUNet

print("=== 1. 加载数据 (只抽第 16 层切片用来训练) ===")
# 读取 CT 原图和标准答案
img_arr = sitk.GetArrayFromImage(sitk.ReadImage("data/sample_image.nii.gz"))[16]
mask_arr = sitk.GetArrayFromImage(sitk.ReadImage("data/sample_mask.nii.gz"))[16]

# 把 Numpy 矩阵变成 PyTorch 能看懂的 Tensor，并加上批次和通道维度 [1, 1, 128, 128]
# 同时把原图的像素值除以 255，压缩到 0~1 之间，方便模型消化
x_data = torch.tensor(img_arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
y_true = torch.tensor(mask_arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

print("=== 2. 准备老师 (损失函数) 和 腿 (优化器) ===")
model = SimpleUNet()
# BCELoss (二元交叉熵损失)：专门用来给黑白(0和1)的分类结果打分
criterion = nn.BCELoss()
# Adam 优化器：目前最聪明的下山算法，我们给它设定的学习率是 0.01
optimizer = optim.Adam(model.parameters(), lr=0.01)

print("=== 3. 开始魔鬼训练！(闭关 50 次) ===")
loss_history = []

for epoch in range(50):  # 让 AI 把这张图反复看 50 遍
    # 【经典训练五步曲】
    # 第 1 步：清空上一次的梯度（忘掉上一次的挨骂记录）
    optimizer.zero_grad()

    # 第 2 步：前向传播（蒙眼做题）
    y_pred = model(x_data)

    # 第 3 步：计算误差（老师批卷子）
    loss = criterion(y_pred, y_true)

    # 第 4 步：反向传播（链式求导，找背锅侠）
    loss.backward()

    # 第 5 步：更新参数（根据学习率，迈出下山的一步）
    optimizer.step()

    # 记录这次的误差分数
    loss_history.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"第 {epoch + 1} 遍复习, 当前误差分数 (Loss): {loss.item():.4f}")

print("\n=== 4. 训练结束，检验成果！ ===")
# 拔掉电源，不计算梯度了，纯测试
with torch.no_grad():
    final_pred = model(x_data).numpy()[0, 0]  # 把 [1,1,128,128] 剥壳变回 [128, 128]

# 画图对比展示
plt.figure(figsize=(15, 5))

# 1. 画原图
plt.subplot(1, 3, 1)
plt.title("Input CT")
plt.imshow(img_arr, cmap='gray')

# 2. 画标准答案
plt.subplot(1, 3, 2)
plt.title("Ground Truth Mask")
plt.imshow(mask_arr, cmap='gray')

# 3. 画 AI 的预测图
plt.subplot(1, 3, 3)
plt.title("AI Prediction (After 50 Epochs)")
plt.imshow(final_pred, cmap='gray')

plt.show()

# 画一张误差下降的曲线图
plt.figure(figsize=(6, 4))
plt.plot(loss_history, color='red')
plt.title("Loss (Error) Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()