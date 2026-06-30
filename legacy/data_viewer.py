import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os

print("=== 步骤 1: 生成模拟的 3D 脑部 CT 及其肿瘤标注数据 ===")
# 创建一个 3D 矩阵 (代表 32 层切片，每张图 128x128 大小)，背景为全黑
image_3d = np.zeros((32, 128, 128), dtype=np.float32)
mask_3d = np.zeros((32, 128, 128), dtype=np.uint8)

# 用代码画一个模拟的“脑组织”和白色的“肿瘤病灶”
for z in range(8, 24):
    for y in range(30, 100):
        for x in range(30, 100):
            # 画脑组织 (灰色)
            if (y-64)**2 / 40**2 + (x-64)**2 / 30**2 <= 1:
                image_3d[z, y, x] = 100
            # 画肿瘤 (高亮白色)，只在特定的切片层中出现
            if (y-70)**2 + (x-50)**2 <= 10**2 and 12 < z < 20:
                image_3d[z, y, x] = 250
                mask_3d[z, y, x] = 1     # 掩码标注为1（代表有病灶）

# 加入一些医学图像常见的噪点，让它看起来更真实
noise = np.random.normal(0, 10, image_3d.shape)
image_3d = np.clip(image_3d + noise, 0, 255)

print("=== 步骤 2: 将数据保存为真实的医疗格式 (.nii.gz) ===")
os.makedirs("data", exist_ok=True) # 创建一个名为 data 的文件夹
sitk.WriteImage(sitk.GetImageFromArray(image_3d), "data/sample_image.nii.gz")
sitk.WriteImage(sitk.GetImageFromArray(mask_3d), "data/sample_mask.nii.gz")
print("数据保存成功！请查看左侧项目目录，是不是多了一个 data 文件夹？")

print("=== 步骤 3: 读取医疗文件并把 3D 切成 2D 显示出来 ===")
# 使用 SimpleITK 重新读取刚才保存的医疗文件
img_itk = sitk.ReadImage("data/sample_image.nii.gz")
mask_itk = sitk.ReadImage("data/sample_mask.nii.gz")

# 转换为 Numpy 矩阵方便处理
img_arr = sitk.GetArrayFromImage(img_itk)
mask_arr = sitk.GetArrayFromImage(mask_itk)

# 抽取第 16 层切片进行展示
slice_idx = 16
plt.figure(figsize=(10, 5))

# 画原图
plt.subplot(1, 2, 1)
plt.title(f"CT Slice (Layer={slice_idx})")
plt.imshow(img_arr[slice_idx], cmap='gray')

# 画医生标注的病灶图 (Mask)
plt.subplot(1, 2, 2)
plt.title(f"Tumor Mask (Layer={slice_idx})")
plt.imshow(mask_arr[slice_idx], cmap='gray')

print("正在弹出图像窗口，请查看！")
plt.show() # 这行代码会弹出一个画板窗口