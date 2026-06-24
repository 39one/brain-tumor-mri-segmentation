import torch
import glob
import random
import matplotlib.pyplot as plt
from torchvision import transforms as T
from PIL import Image
import segmentation_models_pytorch as smp

print("=== 1. 加载 AI 的最强大脑 ===")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1,
    # ⭐️ 这里也必须删掉 activation="sigmoid"
).to(device)

model.load_state_dict(torch.load('extreme_brain_ResNet34unet.pth', map_location=device, weights_only=True))
model.eval()

# ⭐️ 新增：在这里设定你想看多少张图！比如改成了 6 张
num_samples = 6
print(f"=== 2. 在验证集里随机盲抽 {num_samples} 张考卷 ===")

# 找到所有数据并切分出验证集 (与训练时保持一致)
mask_paths = glob.glob("./brain_tumor_dataset/**/*_mask.tif", recursive=True)
image_paths = [p.replace('_mask.tif', '.tif') for p in mask_paths]

split_idx = int(len(image_paths) * 0.8)
val_img_paths = image_paths[split_idx:]
val_mask_paths = mask_paths[split_idx:]

# ⭐️ 修改 1：随机抽 num_samples 个不重复的幸运儿
random_indices = random.sample(range(len(val_img_paths)), num_samples)

# 画图这里的流水线必须加上相同的归一化汽油！
transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("=== 3. 开始画图！ ===")
# ⭐️ 修改 2：动态调整画布高度。每多抽一张图，高度就增加 4，防止图片被挤扁
plt.figure(figsize=(15, 4 * num_samples))

for i, idx in enumerate(random_indices):
    img = Image.open(val_img_paths[idx]).convert("RGB")
    mask = Image.open(val_mask_paths[idx]).convert("L")

    img_tensor = transform(img).unsqueeze(0).to(device)

    mask_tensor = T.ToTensor()(T.Resize((128, 128))(mask))
    mask_numpy = (mask_tensor > 0.15).float().numpy()[0]

    with torch.no_grad():
        raw_pred = model(img_tensor)
        prob_pred = torch.sigmoid(raw_pred)

        # ⚠️ 注意这里：既然之前发现 AI 有点保守，我们可以把画图的及格线稍微降低一点，比如 0.15
        pred_numpy = (prob_pred > 0.15).float().cpu().numpy()[0, 0]

    img_numpy = img_tensor.cpu().numpy()[0, 0]

    # ⭐️ 修改 3：把 subplot 里面的死数字 3 (代表3行)，换成 num_samples
    plt.subplot(num_samples, 3, i * 3 + 1)
    plt.title(f"Sample {i + 1}: Original CT")
    plt.imshow(img_numpy, cmap='gray')
    plt.axis('off')

    plt.subplot(num_samples, 3, i * 3 + 2)
    plt.title("Ground Truth (Doctor)")
    plt.imshow(mask_numpy, cmap='gray')
    plt.axis('off')

    plt.subplot(num_samples, 3, i * 3 + 3)
    plt.title("AI Prediction")
    plt.imshow(pred_numpy, cmap='gray')
    plt.axis('off')

plt.tight_layout()
plt.show()