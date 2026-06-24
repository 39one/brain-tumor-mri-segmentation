import os            # 操作系统接口，用于路径操作、环境变量等。
import glob          # 文件路径查找神器，支持通配符 (*)。
import torch         # PyTorch 深度学习框架的核心库。
import torch.nn as nn # 神经网络模块 (Neural Networks)，包含各种层和 Loss 函数。
import torch.optim as optim # 优化器模块，包含 Adam, SGD 等，负责更新模型权重。
from torch.utils.data import DataLoader, Dataset # 数据流管家，负责把图片打包成批次送给显卡。
from torchvision.transforms import functional as TF # 图像变换工具，比如翻转、转张量、归一化。
from PIL import Image # Python 最经典的图像处理库 (Pillow)，用于读取图片。
import random        # 随机数生成器，用于数据增强时的随机概率控制。
import segmentation_models_pytorch as smp # 我们引入的那个包含了 ResNet34 V8 引擎的工业级大杀器。

# ----------------- 步骤 1：雷达扫描 -----------------
dataset_dir = "./brain_tumor_dataset"
# glob.glob: 查找所有符合规则的文件路径。
# f"{dataset_dir}/**/*_mask.tif": 寻找文件夹下所有以 _mask.tif 结尾的图片。
# recursive=True: 允许深入查找子文件夹（不管藏得多深都能找出来）。
mask_paths = glob.glob(f"{dataset_dir}/**/*_mask.tif", recursive=True)

# 列表推导式：遍历所有的 mask_paths，把字符串里的 '_mask.tif' 替换成 '.tif'，从而精准找到对应的原图路径。
image_paths = [p.replace('_mask.tif', '.tif') for p in mask_paths]

# 切分训练集和验证集。len(image_paths) 拿到总数，乘以 0.8 算出 80% 处的索引位置。
split_idx = int(len(image_paths) * 0.8)

# 列表切片：[:split_idx] 取前 80% 作为训练集，[split_idx:] 取后 20% 作为考试用的验证集。
train_img_paths, val_img_paths = image_paths[:split_idx], image_paths[split_idx:]
train_mask_paths, val_mask_paths = mask_paths[:split_idx], mask_paths[split_idx:]


# ----------------- 步骤 2：数据增强 Dataset -----------------
class AdvancedBrainDataset(Dataset):
    # 初始化方法：当你创建这个类的时候，把图片路径列表、标签路径列表、以及是否是训练模式传进来存好。
    def __init__(self, img_paths, mask_paths, is_train=False):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.is_train = is_train

    # 告诉 DataLoader，这个数据集里一共有多少张图片。
    def __len__(self):
        return len(self.img_paths)

    # 核心方法：当 DataLoader 找你要第 idx 张图片时，该怎么处理并返回。
    def __getitem__(self, idx):
        # 1. 打开原图 -> 强行转为 RGB (3通道) -> 强行缩放到 128x128 大小
        img = Image.open(self.img_paths[idx]).convert("RGB").resize((128, 128))
        # 2. 打开答案(Mask) -> 转为灰度 L (1通道) -> 缩放到 128x128
        mask = Image.open(self.mask_paths[idx]).convert("L").resize((128, 128))

        # 3. 数据增强 (仅在训练时开启，考试时不能乱动图片)
        if self.is_train:
            if random.random() > 0.5:  # 50% 的概率水平翻转 (左脑变右脑，增加数据多样性)
                img, mask = TF.hflip(img), TF.hflip(mask)
            if random.random() > 0.5:  # 50% 的概率垂直翻转
                img, mask = TF.vflip(img), TF.vflip(mask)

        # 4. 把 PIL 格式的图片变成 PyTorch 认识的 Tensor 张量（数值自动被除以 255，变成 0.0~1.0）
        img_tensor = TF.to_tensor(img)

        # 5. ImageNet 祖传归一化魔法！
        # mean (均值) 和 std (标准差) 是用 ImageNet 1400万张图算出来的统计学常数。
        # 作用是把 0.0~1.0 的数值，拉伸/平移到大致 -1.0 到 1.0 的范围，让 ResNet34 的第一层神经网络运转最舒服。
        img_tensor = TF.normalize(img_tensor,
                                  mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])

        # 返回处理好的原图，以及处理好的标签。
        # (TF.to_tensor(mask) > 0.5).float()：把连续的灰度值强行二值化，大于 0.5 的就是纯白(1.0)，否则就是纯黑(0.0)
        return img_tensor, (TF.to_tensor(mask) > 0.5).float()


# 实例化 DataLoader (打包派送员)
# batch_size=16: 每次从 Dataset 里抓 16 张图打包成一盒送给显卡。
# shuffle=True: 训练时把顺序彻底打乱，防止 AI 死记硬背顺序。
train_loader = DataLoader(AdvancedBrainDataset(train_img_paths, train_mask_paths, is_train=True), batch_size=16,
                          shuffle=True)
val_loader = DataLoader(AdvancedBrainDataset(val_img_paths, val_mask_paths, is_train=False), batch_size=16,
                        shuffle=False)

# ----------------- 步骤 3：核心配置与终极外挂 -----------------
# 自动检测电脑里有没有 N 卡，有就用 'cuda'，没有就用 'cpu' 慢吞吞地跑。
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建模型大杀器
model = smp.Unet(
    encoder_name="resnet34",      # 编码器：使用 34 层的残差网络（就是那 34 个特种部队）。
    encoder_weights="imagenet",   # 初始权重：下载并使用在大厂机房里跑了几十天的百万图先验知识（懂边缘、懂纹理）。
    in_channels=3,                # 输入通道：告诉模型，进来的图是伪装好的 3 通道 RGB 图。
    classes=1,                    # 输出类别：只找一种东西（肿瘤），所以输出 1 张单通道特征图。
    # 删掉 activation="sigmoid"：意思是模型最后输出的数字是狂野的 (-无穷 到 +无穷)，底层数学处理会更稳定。
).to(device) # 把这个庞大的模型整个搬进显卡内存里！

# BCE 老师 (像素级严格纠错)
bce_loss_fn = nn.BCEWithLogitsLoss()
# Dice 老师 (形状和交集面积纠错)。
# from_logits=True 极其关键：告诉 Dice 老师，模型输出的是狂野信号，请你在内部自己用高效算法转换成概率，别让我手动算。
dice_loss_fn = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)

# 优化器：Adam (Adaptive Moment Estimation)。你可以把它理解为“自动导航的下山小车”。
# lr=0.0001 (Learning Rate): 学习率。小车下山时的步子大小，太大容易越过最低谷，太小走得太慢。
optimizer = optim.Adam(model.parameters(), lr=0.0001)

TOTAL_EPOCHS = 100
# 学习率调度器（外挂 1）：让步子(lr)随着时间推移，按照余弦曲线(Cosine)慢慢变小，最后精准停在谷底(eta_min=1e-6)。
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=1e-6)

# 自动混合精度缩放器（外挂 2）：工业界必备。为了省显存，我们会用半精度(FP16)算力。但 FP16 数值太小容易变成 0 (下溢)。
# Scaler 会在反向传播时自动把极小的数值放大，算完再缩小，完美保护梯度不丢失。
scaler = torch.amp.GradScaler('cuda')

# 记录历史最好成绩，初始设为无穷大 (infinity)
best_val_loss = float('inf')

print("\n🚀 轰炸开始！高能外挂全开，冲击 100 轮性能极限！")
for epoch in range(1, TOTAL_EPOCHS + 1):
    # 1. ===== 训练模式 =====
    model.train()  # 极其重要：告诉模型现在是在训练。模型里的 Dropout（随机失活神经元）和 BatchNorm 会开启正常工作。
    train_loss = 0
    current_lr = optimizer.param_groups[0]['lr']  # 只是为了拿出来打印给你看当前学习率降到多少了

    for batch_imgs, batch_masks in train_loader:
        # 把一盒 16 张的图片和答案，从系统内存搬到显卡显存里。
        batch_imgs, batch_masks = batch_imgs.to(device), batch_masks.to(device)

        optimizer.zero_grad()  # 清空上一轮残留在显卡里的微积分(梯度)数据，重新开始。

        # autocast('cuda'): 开启“半精度魔法结界”。在这里面的计算，显卡会自动用 16位浮点数代替 32位，提速近 1 倍且省一半显存！
        with torch.amp.autocast('cuda'):
            preds = model(batch_imgs)  # AI 做题，得出预测结果
            # 两位老师联合打分。因为使用了官方 Loss，这里可以直接吃下半精度数据，安全不溢出。
            loss = bce_loss_fn(preds, batch_masks) + dice_loss_fn(preds, batch_masks)

        # 反向传播三部曲（配合了之前的 Scaler 外挂）
        scaler.scale(loss).backward()  # 1. 算出误差的微积分（梯度），并放大保护。
        scaler.step(optimizer)  # 2. 优化器(小车)根据微积分的方向，去调整那几百万个“手电筒”的参数。
        scaler.update()  # 3. 缩放器自我更新。

        train_loss += loss.item()  # 把这 16 张图的误差累加起来

    # 算出训练集这一轮的平均误差
    avg_train_loss = train_loss / len(train_loader)

    # 2. ===== 考试模式 (验证阶段) =====
    model.eval()  # 告诉模型：现在是考试！关掉随机失活，固定参数！
    val_loss = 0
    with torch.no_grad():  # 告诉显卡：考试不准反向传播，不准算微积分，节约显存！
        for batch_imgs, batch_masks in val_loader:
            batch_imgs, batch_masks = batch_imgs.to(device), batch_masks.to(device)
            with torch.amp.autocast('cuda'):
                preds = model(batch_imgs)
                loss = bce_loss_fn(preds, batch_masks) + dice_loss_fn(preds, batch_masks)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    # 让学习率按照余弦曲线往前走一步
    scheduler.step()

    # 打印本轮财报
    print(
        f"Epoch [{epoch:03d}/{TOTAL_EPOCHS}] | 当前LR: {current_lr:.6f} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # 3. ===== 极品存档机制 =====
    # 如果这次考试成绩（平均验证集误差）比历史最好成绩还要低
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss  # 更新历史记录
        # 把模型大脑里的几百万个参数（state_dict），序列化保存成硬盘里的文件！
        torch.save(model.state_dict(), 'extreme_brain_ResNet34unet.pth')
        print(f"   🔥 历史最低纪录打破！({best_val_loss:.4f}) 极限大脑已存盘！")