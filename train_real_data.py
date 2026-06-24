import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from PIL import Image
import random
from torchvision.transforms import functional as TF


class DiceBCELoss(nn.Module):
    def __init__(self):
        super(DiceBCELoss, self).__init__()
        self.bce = nn.BCELoss()

    def forward(self, inputs, targets, smooth=1):
        # 1. 先算 BCE Loss（管局部像素）
        bce_loss = self.bce(inputs, targets)

        # 2. 再算 Dice Loss（管全局形状）
        # 把 4D 的张量全部压扁成一维，方便算面积
        inputs_flat = inputs.view(-1)
        targets_flat = targets.view(-1)

        # 算交集 (A ∩ B)
        intersection = (inputs_flat * targets_flat).sum()

        # 算 Dice 系数 (加 smooth 是为了防止分母为 0 报错)
        dice = (2. * intersection + smooth) / (inputs_flat.sum() + targets_flat.sum() + smooth)

        # Loss 是越小越好，所以用 1 减去 Dice
        dice_loss = 1 - dice

        # 3. 两个分数加起来作为最终惩罚！
        return bce_loss + dice_loss

# 1. 召回你亲手写的大脑模型
from unet_model import SimpleUNet

print("=== 步骤 1：启动数据雷达，扫描硬盘里的真实图片 ===")

# 这是一个非常实用的程序员小技巧：用 glob 暴力搜索所有带 _mask.tif 后缀的文件
# 假设你下载的数据放在了同目录的 brain_tumor_dataset 文件夹里
dataset_dir = "./brain_tumor_dataset"
mask_paths = glob.glob(f"{dataset_dir}/**/*_mask.tif", recursive=True)

# 原图的路径，其实就是把 '_mask.tif' 替换成 '.tif'
image_paths = [p.replace('_mask.tif', '.tif') for p in mask_paths]

total_images = len(image_paths)
print(f"雷达扫描完毕！共找到 {total_images} 对真实脑部切片数据！")

if total_images == 0:
    print("❌ 警告：没有找到图片，请检查 brain_tumor_dataset 文件夹是否在当前目录下！")
    exit()

# 【划分考卷】：前 80% 用来训练，后 20% 留作期末考试（验证集）
split_idx = int(total_images * 0.8)
train_img_paths, val_img_paths = image_paths[:split_idx], image_paths[split_idx:]
train_mask_paths, val_mask_paths = mask_paths[:split_idx], mask_paths[split_idx:]

print(f"分配完毕：训练集 {len(train_img_paths)} 张，验证集 {len(val_img_paths)} 张。")

print("\n=== 步骤 2：组装真实的 Dataset 传送带管理员 ===")


class RealBrainDataset(Dataset):
    def __init__(self, img_paths, mask_paths, is_train=False):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.is_train = is_train  # ⭐️ 新增一个开关，只有训练时才开启魔鬼折磨，考试时不折磨

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # 1. 读取原图和标签
        img = Image.open(self.img_paths[idx]).convert("L")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        # 2. 统一缩放尺寸
        img = img.resize((128, 128))
        mask = mask.resize((128, 128))

        # 3. ⭐️ 核心魔法：数据增强 (仅限训练集)
        if self.is_train:
            # 魔法 A：50% 的概率水平翻转 (原图和答案必须同时翻转！)
            if random.random() > 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)

            # 魔法 B：50% 的概率垂直翻转
            if random.random() > 0.5:
                img = TF.vflip(img)
                mask = TF.vflip(mask)

            # 魔法 C：随机改变原图的亮度和对比度 (标签绝对不能变)
            # 模拟不同医院 CT 机的曝光差异
            img = TF.adjust_brightness(img, brightness_factor=random.uniform(0.8, 1.2))
            img = TF.adjust_contrast(img, contrast_factor=random.uniform(0.8, 1.2))

        # 4. 转化为张量格式
        img_tensor = TF.to_tensor(img)
        mask_tensor = TF.to_tensor(mask)

        # 5. 强制二值化，确保标签只有 0 和 1
        mask_tensor = (mask_tensor > 0.5).float()

        return img_tensor, mask_tensor


# 训练带开启增强 (is_train=True)
train_loader = DataLoader(RealBrainDataset(train_img_paths, train_mask_paths, is_train=True), batch_size=16, shuffle=True)
# 验证考试带绝对不能增强 (is_train=False)
val_loader = DataLoader(RealBrainDataset(val_img_paths, val_mask_paths, is_train=False), batch_size=16, shuffle=False)

print("\n=== 步骤 3：工厂通电，开始真刀真枪的训练！ ===")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前加速设备: {device} 🚀")

model = SimpleUNet().to(device)
print("更换最强批卷老师：BCE + Dice 联合打分！")
criterion = DiceBCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

best_val_loss = float('inf')

# 为了不让你等太久，我们先小试牛刀训练 5 轮 (Epoch)
for epoch in range(1, 31):
    # [训练阶段]
    model.train()
    train_loss = 0

    for batch_imgs, batch_masks in train_loader:
        batch_imgs, batch_masks = batch_imgs.to(device), batch_masks.to(device)

        optimizer.zero_grad()  # 1. 擦黑板
        preds = model(batch_imgs)  # 2. 蒙眼做题
        loss = criterion(preds, batch_masks)  # 3. 老师打分
        loss.backward()  # 4. 算背锅侠 (求导)
        optimizer.step()  # 5. 更新脑子

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    # [考试阶段]
    model.eval()
    val_loss = 0
    with torch.no_grad():  # 关掉监控，禁止学习
        for batch_imgs, batch_masks in val_loader:
            batch_imgs, batch_masks = batch_imgs.to(device), batch_masks.to(device)
            preds = model(batch_imgs)
            loss = criterion(preds, batch_masks)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    print(f"第 {epoch} 轮 | 训练误差: {avg_train_loss:.4f} | 考试误差(Val): {avg_val_loss:.4f}")

    # 存盘机制
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), 'real_brain_unet.pth')
        print("   💾 AI 变得更聪明了，最强大脑已存盘！")

print("\n🎉 恭喜！你刚刚成功在真实的医学影像上训练了一个深度学习大模型！")