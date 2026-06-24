import torch
import glob
import numpy as np
from torchvision import transforms as T
from PIL import Image
import segmentation_models_pytorch as smp

print("=== 1. 考场布置与大脑加载 ===")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1,
).to(device)

model.load_state_dict(torch.load('extreme_brain_ResNet34unet.pth', map_location=device, weights_only=True))
model.eval()  # 开启严格考试模式

print("=== 2. 调取封存的 20% 验证集试卷 ===")
dataset_dir = "./brain_tumor_dataset"
mask_paths = glob.glob(f"{dataset_dir}/**/*_mask.tif", recursive=True)
image_paths = [p.replace('_mask.tif', '.tif') for p in mask_paths]

split_idx = int(len(image_paths) * 0.8)
val_img_paths = image_paths[split_idx:]
val_mask_paths = mask_paths[split_idx:]
total_test_samples = len(val_img_paths)
print(f"📄 试卷总数：{total_test_samples} 张未见过的脑部 CT")

transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 准备计分板
total_dice = 0.0
total_iou = 0.0
smooth = 1e-6  # 极小值，防止数学上的“除以0”崩溃

print("\n=== 3. 闭卷考试开始！(纯数学张量计算) ===")
# 这里我们一张一张算，你也可以写成 DataLoader 批量算
for i in range(total_test_samples):
    # 进度条打印
    if (i + 1) % 50 == 0 or i == 0:
        print(f"⏳ 正在批改第 {i + 1}/{total_test_samples} 份考卷...")

    # 读取并处理图像
    img = Image.open(val_img_paths[i]).convert("RGB")
    mask = Image.open(val_mask_paths[i]).convert("L")

    img_tensor = transform(img).unsqueeze(0).to(device)
    # 医生手绘的真实标签 (Ground Truth)
    gt_tensor = (T.ToTensor()(T.Resize((128, 128))(mask)) > 0.5).float().to(device)

    # 1. AI 作答
    with torch.no_grad():
        raw_pred = model(img_tensor)
        # 经过 Sigmoid 后，按照 0.5 的及格线强行二值化，变成纯粹的黑白预测张量
        pred_tensor = (torch.sigmoid(raw_pred) > 0.5).float()

    # 2. ⭐️ 核心魔法：利用张量乘法瞬间算出“交集”和“并集”
    # 点乘：只有预测是 1 且答案也是 1 的像素，乘起来才是 1 (完美重叠的部分)
    intersection = (pred_tensor * gt_tensor).sum()

    gt_area = gt_tensor.sum()
    pred_area = pred_tensor.sum()

    # 并集 = 答案面积 + 预测面积 - 交集面积
    union = gt_area + pred_area - intersection

    # 3. 严格套用刚才模拟器里的公式计算单张试卷分数
    dice = (2. * intersection + smooth) / (gt_area + pred_area + smooth)
    iou = (intersection + smooth) / (union + smooth)

    total_dice += dice.item()
    total_iou += iou.item()

# 4. 汇总全班平均成绩
avg_dice = total_dice / total_test_samples
avg_iou = total_iou / total_test_samples

print("\n========================================")
print("🏆 【ResNet34-Unet 最终学术能力财报】")
print("========================================")
print(f"📊 平均 Dice 系数 (F1-Score)  : {avg_dice:.4f}")
print(f"📊 平均 IoU  (Jaccard Index) : {avg_iou:.4f}")
if avg_dice > 0.85:
    print("🔥 评价：极品大脑！完全达到工业落地与顶会论文的数据要求！")
else:
    print("💡 评价：模型学得不错，但还需要更多数据或调整学习率继续淬火。")
print("========================================")