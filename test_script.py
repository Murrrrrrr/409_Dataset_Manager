from pathlib import Path

from zftail.services.dataset_exporter import DatasetExporter


# 类别配置
labels_path = Path("configs/labels.json")

# 原始图片和 LabelMe JSON 所在文件夹
image_folder = Path("workspace_data/images")

# COCO 导出位置
output_dir = Path("workspace_data/exports/coco")

# 创建导出器
exporter = DatasetExporter(labels_path)

# 执行导出
result = exporter.export_dataset(
    image_folder=image_folder,
    output_dir=output_dir,
    include_unannotated=False,
    copy_images=True
)

print("COCO 导出完成！")
print(result)