from huggingface_hub import snapshot_download

print("🚀 开始全自动下载脑肿瘤数据集 (约 1.06 GB)，请保持网络通畅...")

# 这行代码会把网页上那个仓库里的所有东西，原封不动地扒到你的电脑上
snapshot_download(
    repo_id="Ehsan-rmz/lgg-mri-segmentation-research",
    repo_type="dataset",
    local_dir="./brain_tumor_dataset",  # 下载完毕后，你的左侧会多出一个叫这个名字的文件夹
)

print("✅ 下载完成！快去看看左侧是不是多了一个 brain_tumor_dataset 文件夹！")