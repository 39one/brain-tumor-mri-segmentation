import os
from PIL import Image

# 你的图片文件夹路径
folder_path = r"C:\SD\Lora_Train\image\50_zbs_tumor"


def convert_tif_to_png():
    if not os.path.exists(folder_path):
        print(f"找不到文件夹: {folder_path}")
        return

    count = 0
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".tif") or filename.lower().endswith(".tiff"):
            tif_path = os.path.join(folder_path, filename)
            # 生成新的 png 文件名
            png_filename = os.path.splitext(filename)[0] + ".png"
            png_path = os.path.join(folder_path, png_filename)

            try:
                # 打开 TIF 并保存为 PNG
                img = Image.open(tif_path)
                img.save(png_path, "PNG")

                # 转换成功后，删除原来的 tif 文件，防止干扰
                os.remove(tif_path)
                print(f"✅ 转换成功: {png_filename}")
                count += 1
            except Exception as e:
                print(f"❌ 转换失败 {filename}: {e}")

    print(f"\n🎉 搞定！共成功将 {count} 张 TIF 图片转换为了 PNG 格式。")


if __name__ == "__main__":
    convert_tif_to_png()

