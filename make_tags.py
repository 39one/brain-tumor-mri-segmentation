import os

# ==========================================
# 1. 在这里填入你存放50张图片的文件夹绝对路径
# ==========================================
folder_path = r"C:\SD\Lora_Train\image\50_zbs_tumor"

# ==========================================
# 2. 在这里设定你的专属咒语和通用医学标签
# ==========================================
# zbs_tumor 是你的专属触发词
# 后面的词用来描述这些图片的共同特征，帮助底模理解上下文
caption_text = "zbs_tumor, mri scan, axial view, human brain, pseudo-color, hyperintense lesion, clear tumor boundaries"


def generate_tags():
    if not os.path.exists(folder_path):
        print(f"找不到文件夹: {folder_path}，请检查路径是否正确！")
        return

    # 获取文件夹里所有的图片文件
    files = os.listdir(folder_path)
    img_extensions = ['.tif', '.png', '.jpg', '.jpeg']

    count = 0
    for file in files:
        # 提取文件名和后缀
        file_name, file_ext = os.path.splitext(file)

        # 只处理图片文件
        if file_ext.lower() in img_extensions:
            txt_file_name = file_name + ".txt"
            txt_file_path = os.path.join(folder_path, txt_file_name)

            # 创建同名 txt 文件，并写入标签
            with open(txt_file_path, "w", encoding="utf-8") as f:
                f.write(caption_text)

            count += 1
            print(f"已生成标签: {txt_file_name}")

    print(f"\n✅ 搞定！共为 {count} 张图片生成了专属标签。")


if __name__ == "__main__":
    generate_tags()