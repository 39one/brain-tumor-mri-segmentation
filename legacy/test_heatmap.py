import torch
import random
import glob
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms as T
from PIL import Image
import segmentation_models_pytorch as smp
import matplotlib.cm as cm # ⭐️ 引入 Matplotlib 的调色板引擎

print("=== 1. 启动 X-Ray 窃听模式 ===")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(device)
model.load_state_dict(torch.load('extreme_brain_ResNet34unet.pth', map_location=device, weights_only=True))
model.eval()

# ---------------------------------------------------------
# 🧠 模块一：核心黑客技术 —— 插桩 (Hooks)
# ---------------------------------------------------------
captured_features = {} # 准备一个空字典（U盘），用来装截获的“脑电波”

def get_activation(name):
    # 这个函数就像一个窃听器，当模型运行到特定层时，它会自动触发，把数据复制一份偷出来
    def hook(model, input, output):
        captured_features[name] = output.detach()
    return hook

# ResNet34 编码器最深、最抽象的特征提取层叫 'layer4'。
# 我们强行把窃听器绑在这一层上！
model.encoder.layer4.register_forward_hook(get_activation('layer4'))
print(" 🔌 窃听器已成功植入 ResNet34 最深处的神经中枢 (layer4)！")

# ---------------------------------------------------------
# 📁 模块二：随便抽一张试卷进行测试
# ---------------------------------------------------------
dataset_dir = "./brain_tumor_dataset"
image_paths = glob.glob(f"{dataset_dir}/**/*.tif", recursive=True)
image_paths = [p for p in image_paths if '_mask' not in p]
test_img_path = random.choice(image_paths)

transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

img = Image.open(test_img_path).convert("RGB")
img_tensor = transform(img).unsqueeze(0).to(device)

print("=== 2. AI 正在思考，正在截获脑电波... ===")
with torch.no_grad():
    # 正常进行推理。在它算的过程中，窃听器已经偷偷把数据存进 U 盘里了！
    pred = model(img_tensor)

# ---------------------------------------------------------
# 🎨 模块三：解码脑电波，生成热力图
# ---------------------------------------------------------
# 取出被偷出来的数据。它的形状是 [1, 512, 4, 4]
# 意思是：512 个不同的手电筒，画出了一张 4x4 的极度浓缩特征图。
features = captured_features['layer4']

# 把这 512 个手电筒的光求平均值，浓缩成一张 [4, 4] 的 2D 矩阵
heatmap = features.mean(dim=1).squeeze().cpu().numpy()

# 归一化：把热力图的数据强行拉伸到 0.0 ~ 1.0 之间，方便上色
heatmap = np.maximum(heatmap, 0) # 去掉负数
heatmap /= np.max(heatmap)       # 除以最大值，全变成 0~1 的小数

# 把 4x4 的微型热力图，放大回原图的 128x128 大小 (这里用 BILINEAR 平滑放大，让热力图看起来更柔和)
heatmap_resized = np.array(Image.fromarray(heatmap).resize((128, 128), Image.BILINEAR))

# 上色魔法：利用 cm.jet (一种经典的彩虹色带)，把 0~1 的小数变成 RGB 彩色！
# 越接近 1，颜色越红；越接近 0，颜色越蓝。
heatmap_colored = cm.jet(heatmap_resized)[:, :, :3] # 只取 RGB，不要透明度通道

# ---------------------------------------------------------
# 🖼️ 模块四：绘图：原图 vs 热力图
# ---------------------------------------------------------
orig_img_np = img_tensor.cpu().numpy()[0, 0] # 取出原图的灰度矩阵用于展示

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Original CT", fontsize=14)
plt.imshow(orig_img_np, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("AI Brainwave Heatmap", fontsize=14)
# 把原图画在底层
plt.imshow(orig_img_np, cmap='gray')
# 把彩色热力图盖在上面，设置透明度 alpha=0.5
plt.imshow(heatmap_colored, alpha=0.5)
plt.axis('off')

plt.tight_layout()
plt.show()
print("🎉 截获成功！看！越红的地方，就是 AI 眼中认定是肿瘤的核心死穴！")