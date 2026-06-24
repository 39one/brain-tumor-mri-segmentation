import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

print("=== 步骤 1: 编写数据仓库管理员 (Dataset) ===")


class CTImageDataset(Dataset):
    def __init__(self, num_patients=100):
        # 1. 初始化：在这里接收文件夹路径、数据列表等
        # 为了演示，我们假设文件夹里有 100 个病人的数据
        self.num_patients = num_patients
        print(f"数据管理员：我已就位，管理着 {self.num_patients} 个病人的数据。")

    def __len__(self):
        # 2. 报数：告诉 PyTorch 你的仓库里总共有多少条数据
        return self.num_patients

    def __getitem__(self, idx):
        # 3. 拿东西：当 DataLoader 喊道“给我第 idx 个病人的数据”时，你在这里读取并返回
        # 真实项目中，你会在这里写: sitk.ReadImage(f"data/patient_{idx}.nii.gz")

        # 这里我们用代码“模拟”读取了一张 CT 和它的标签
        # 假设读取出来的图像是 128x128 的大小
        img_tensor = torch.randn(1, 128, 128)  # 模拟带噪点的 CT
        mask_tensor = torch.zeros(1, 128, 128)  # 模拟标签

        # 把找好的数据打包扔回去
        return img_tensor, mask_tensor


print("\n=== 步骤 2: 启动全自动传送带 (DataLoader) ===")

# 实例化我们刚写的管理员
my_dataset = CTImageDataset(num_patients=10)  # 假设只有 10 个病人测试一下

# 把管理员交给 DataLoader，并设定 Batch Size 为 4，且打乱顺序
my_dataloader = DataLoader(dataset=my_dataset, batch_size=4, shuffle=True)

print("传送带已启动！我们来看看它是怎么把 10 个病人的数据按批次送出来的：\n")

# 模拟开始训练大循环
for batch_idx, (batch_imgs, batch_masks) in enumerate(my_dataloader):
    print(f"正在处理 第 {batch_idx + 1} 批 (Batch) 数据...")
    print(f" -> 这一批拿到了 {batch_imgs.shape[0]} 张图片！")
    print(f" -> 这批图片的张量形状是: {batch_imgs.shape}\n")

print("遍历完毕！一轮 Epoch 结束。")