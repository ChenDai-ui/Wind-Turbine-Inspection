import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
yaml_path = os.path.join(ROOT_DIR, "data", "processed", "train", "images")
print(f"训练集路径是否存在: {os.path.exists(yaml_path)}")
print(f"图片数量: {len(os.listdir(yaml_path))}")

