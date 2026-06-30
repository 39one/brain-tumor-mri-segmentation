import torch
import cv2
import SimpleITK as sitk
import numpy as np

print("=== 医疗图像分割环境测试 ===")
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA (显卡加速) 是否可用: {torch.cuda.is_available()}")
print(f"OpenCV 版本: {cv2.__version__}")
print(f"SimpleITK 版本: {sitk.__version__}")
print("===========================")
print("恭喜！环境配置完美成功，随时可以开始处理医疗数据！")