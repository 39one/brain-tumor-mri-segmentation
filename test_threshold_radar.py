import os
# ⭐️ 环境变量修改：在程序刚启动时，强行发一张“免死金牌”。
# 告诉底层的 C++ 引擎（OpenMP）：“我知道有好几个库想同时启动多线程，别打架，允许你们同时运行！”杜绝闪退。
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch, glob, random, numpy as np
import datetime  # ⭐️ 时间管家：用来获取当前的年月日时分秒，给文件起名字。
import io        # ⭐️ 内存流管家：(Input/Output) 极其高级！用来在电脑内存里开辟一块“虚拟硬盘”。
import matplotlib

# ⭐️ 核心解药：更改 Matplotlib 的后端渲染引擎。
# 默认引擎会试图调用 Windows 的画图窗口（GUI）。改为 'Agg' (Anti-Grain Geometry) 后，
# 它变成了“无头骑士”——只在 CPU 和内存里默默作画，绝不弹窗，彻底斩断了界面冲突和内存崩溃！
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision import transforms as T
from PIL import Image
import segmentation_models_pytorch as smp

# ⭐️ PDF 打印机三剑客：
from reportlab.pdfgen import canvas          # canvas: 给你一张纯白的虚拟纸张和一支笔。
from reportlab.lib.pagesizes import A4, landscape # A4: 标准A4纸尺寸；landscape: 把纸横过来放。
from reportlab.lib.utils import ImageReader  # 把我们画好的图，读取并“贴”到 PDF 纸上去的胶水。

print("=== 1. 加载工业级 ResNet34 大脑 ===")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1,
).to(device)

model.load_state_dict(torch.load('extreme_brain_ResNet34unet.pth', map_location=device, weights_only=True))
model.eval()

thresholds = [0.15, 0.35, 0.50, 0.65, 0.85]
num_samples_to_scan = 20  # 一口气盲扫 20 张切片

print(f"=== 2. 雷达启动！正在盲扫 {num_samples_to_scan} 张切片... ===")
mask_paths = glob.glob("./brain_tumor_dataset/**/*_mask.tif", recursive=True)
image_paths = [p.replace('_mask.tif', '.tif') for p in mask_paths]
split_idx = int(len(image_paths) * 0.8)
val_img_paths = image_paths[split_idx:]
val_mask_paths = mask_paths[split_idx:]

random_indices = random.sample(range(len(val_img_paths)), num_samples_to_scan)

transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ⭐️ 准备两个筐：一个装全量数据，一个仅装有争议数据
all_samples = []
controversial_samples = []

for idx in random_indices:
    img = Image.open(val_img_paths[idx]).convert("RGB")
    mask = Image.open(val_mask_paths[idx]).convert("L")

    img_tensor = transform(img).unsqueeze(0).to(device)
    mask_numpy = T.ToTensor()(T.Resize((128, 128))(mask)).numpy()[0]
    img_numpy = img_tensor.cpu().numpy()[0, 0]

    with torch.no_grad():
        raw_pred = model(img_tensor)
        prob_pred = torch.sigmoid(raw_pred)[0, 0].cpu().numpy()

    preds_at_ths = []
    for th in thresholds:
        preds_at_ths.append((prob_pred > th).astype(np.float32))

    is_different = False
    base_pred = preds_at_ths[0]
    for p in preds_at_ths[1:]:
        if not np.array_equal(base_pred, p):
            is_different = True
            break

    # 打包单条病例数据
    payload = {
        'img': img_numpy,
        'gt': (mask_numpy > 0.5).astype(np.float32),
        'preds': preds_at_ths
    }

    # 无论有没有争议，全量筐都要装
    all_samples.append(payload)
    # 只有争议的才进争议筐
    if is_different:
        controversial_samples.append(payload)

# ================= ⭐️ 3. 自动化目录与命名系统 =================
pdf_dir = "pdf"
# os.makedirs: 创建文件夹。exist_ok=True 意思是“如果文件夹已经存在，就当无事发生，别报错崩溃”。
os.makedirs(pdf_dir, exist_ok=True)

# ⭐️ 动态时间戳命名法！
# datetime.now(): 获取当前电脑时间。
# .strftime("%Y%m%d_%H%M%S"): 把时间格式化成字符串，比如 2026年5月28日14点30分05秒 -> "20260528_143005"
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# os.path.join: 智能拼接路径。它会自动在中间加上斜杠。比如变成 "pdf/Medical_ALL_Report_20260528_143005.pdf"
pdf_all_path = os.path.join(pdf_dir, f"Medical_ALL_Report_{timestamp}.pdf")
pdf_contra_path = os.path.join(pdf_dir, f"Medical_CONTRADICT_Report_{timestamp}.pdf")


# ================= ⭐️ 4. 工业级核心 PDF 构建函数 (横向霸气满屏版) =================
def build_multi_page_pdf(samples_list, target_path, report_type_title):
    num_cols = 2 + len(thresholds) # 列数 = 7 (原图 + 答案 + 5张预测)
    samples_per_page = 3 # 每页纸排 3 个病人

    # canvas.Canvas: 掏出一张目标尺寸的虚拟 PDF 纸。
    c = canvas.Canvas(target_path, pagesize=landscape(A4))
    a4_w, a4_h = landscape(A4) # 获取这张纸横过来之后的绝对宽度和高度（点数 point）。

    # ⭐️ 列表切片魔法：把总名单切割成小块。
    # 比如一共 20 个人，按 3 个人一段切割，变成: [ [1,2,3], [4,5,6], [7,8,9] ... ]
    chunks = [samples_list[i:i + samples_per_page] for i in range(0, len(samples_list), samples_per_page)]
    total_pages = len(chunks)

    # 遍历每一页的内容
    for page_idx, chunk in enumerate(chunks):
        num_rows = len(chunk) # 这一页有几行 (通常是 3，最后一页可能只有 1 或 2)

        # 设定 Matplotlib 画板的完美比例。宽度=7*2.5，高度=3*2.5
        fig_width = num_cols * 2.5
        fig_height = num_rows * 2.5
        fig = plt.figure(figsize=(fig_width, fig_height))

        for i, sample in enumerate(chunk):
            plt.subplot(num_rows, num_cols, i * num_cols + 1)
            # 加大标题字体，并且增加与图片的距离 (pad)
            if i == 0: plt.title("Original CT", fontsize=14, pad=12)
            plt.imshow(sample['img'], cmap='gray')
            plt.axis('off')

            plt.subplot(num_rows, num_cols, i * num_cols + 2)
            if i == 0: plt.title("Doctor (GT)", fontsize=14, pad=12)
            plt.imshow(sample['gt'], cmap='gray')
            plt.axis('off')

            for j, th in enumerate(thresholds):
                plt.subplot(num_rows, num_cols, i * num_cols + 3 + j)
                if i == 0: plt.title(f"AI (Th={th})", fontsize=14, pad=12)
                plt.imshow(sample['preds'][j], cmap='gray')
                plt.axis('off')

        # ⭐️ 绝杀 2：极限压缩子图之间的白色缝隙 (w_pad=0.1)，把空间全留给真正的 CT 图像！
        plt.tight_layout(pad=1.0, w_pad=0.1, h_pad=1.0)

        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
        img_buffer.seek(0)
        plt.close(fig)

        c.setFont("Helvetica-Bold", 16)
        c.drawString(40, a4_h - 45, f"AI Medical Diagnosis: {report_type_title}")
        c.setFont("Helvetica", 10)
        c.drawString(40, a4_h - 65,
                     f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Model: ResNet34-Unet")

        c.setStrokeColorRGB(0.8, 0.8, 0.8)
        c.setLineWidth(1)
        c.line(40, a4_h - 75, a4_w - 40, a4_h - 75)

        # ⭐️ 完美居中自适应算法
        draw_w = a4_w - 80  # 左右各留 40 像素页边距
        draw_h = draw_w * (fig_height / fig_width)

        # 如果高度还是超出页面，就以高度为准进行反向缩放
        max_h = a4_h - 130
        if draw_h > max_h:
            draw_h = max_h
            draw_w = draw_h * (fig_width / fig_height)

        draw_y = a4_h - 90 - draw_h
        draw_x = (a4_w - draw_w) / 2  # 水平居中

        c.drawImage(ImageReader(img_buffer), draw_x, draw_y, width=draw_w, height=draw_h)
        img_buffer.close()

        c.setFont("Helvetica", 10)
        c.drawRightString(a4_w - 40, 30, f"Page {page_idx + 1} of {total_pages}")

        if page_idx < total_pages - 1:
            c.showPage()

    c.save()
    print(f"   💾 成功归档 -> {target_path}")


# ================= ⭐️ 5. 执行双轨报告输出 =================
print("\n📦 正在生成第一份报告：【全量归档 PDF 报告】...")
build_multi_page_pdf(all_samples, pdf_all_path, "Full Diagnostic Archive (ALL SAMPLES)")

print("\n📦 正在生成第二份报告：【争议拦截 PDF 报告】...")
if len(controversial_samples) == 0:
    print("   💡 本次抽查未拦截到争议切片，静默跳过争议报告的制作。")
else:
    build_multi_page_pdf(controversial_samples, pdf_contra_path, "Uncertainty Radar Report (CONTROVERSIAL SAMPLES)")

print(f"\n🏆 魔鬼集训与雷达扫描彻底结束！请打开项目根目录下的【{pdf_dir}】文件夹查看结晶！")