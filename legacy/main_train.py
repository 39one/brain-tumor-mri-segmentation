import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np

# 1. 把你之前写的大脑请出来
from unet_model import SimpleUNet


# ----------------- 步骤 1：伪造海量数据 -----------------
# 真实场景下，你应该在这里读取本地的 1000 张真实 CT
class MockMedicalDataset(Dataset):
    def __init__(self, num_samples=100):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        img = torch.randn(1, 128, 128)  # 假装是带噪点的图
        mask = torch.zeros(1, 128, 128)  # 假装是标签
        return img, mask


# 我们准备 800 张训练图，200 张验证图
train_dataset = MockMedicalDataset(num_samples=800)
val_dataset = MockMedicalDataset(num_samples=200)

# 启动两条全自动传送带！
# 训练带：必须洗牌 (shuffle=True)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
# 验证带：只是考试，不用洗牌
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# ----------------- 步骤 2：工厂与人员配置 -----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"正在使用 {device} 进行加速训练！")

model = SimpleUNet().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ----------------- 步骤 3：工业级大循环开始 -----------------
best_val_loss = float('inf')  # 记录历史最好成绩，一开始设为无穷大

for epoch in range(1, 21):  # 训练 20 轮

    # === [阶段 A：残酷训练阶段] ===
    model.train()  # ⭐️ 告诉网络：现在是学习时间！(启用 BatchNorm 等机制)
    train_loss_sum = 0

    for batch_imgs, batch_masks in train_loader:
        # 把数据搬到显卡上
        batch_imgs, batch_masks = batch_imgs.to(device), batch_masks.to(device)

        # 经典的五步曲
        optimizer.zero_grad()
        preds = model(batch_imgs)
        loss = criterion(preds, batch_masks)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item()

    avg_train_loss = train_loss_sum / len(train_loader)

    # === [阶段 B：期末考试阶段 (验证集测试)] ===
    model.eval()  # ⭐️ 告诉网络：现在是考试！不要乱动脑子里的参数！
    val_loss_sum = 0

    with torch.no_grad():  # ⭐️ 拔掉监控探头，禁止求导！
        for batch_imgs, batch_masks in val_loader:
            batch_imgs, batch_masks = batch_imgs.to(device), batch_masks.to(device)
            preds = model(batch_imgs)
            loss = criterion(preds, batch_masks)  # 只打分，绝对没有 backward!
            val_loss_sum += loss.item()

    avg_val_loss = val_loss_sum / len(val_loader)

    print(f"第 {epoch:02d} 轮 | 训练得分: {avg_train_loss:.4f} | 考试得分(Val Loss): {avg_val_loss:.4f}")

    # === [阶段 C：存档时刻] ===
    if avg_val_loss < best_val_loss:
        print(f"   🎉 发现新纪录！验证集误差从 {best_val_loss:.4f} 降到了 {avg_val_loss:.4f}。赶紧存盘！")
        best_val_loss = avg_val_loss
        # ⭐️ 把最聪明的这一刻，永久刻录在硬盘上！
        torch.save(model.state_dict(), 'ultimate_unet_best.pth')

print("\n🚀 训练全部结束！最强模型已保存在 ultimate_unet_best.pth！")