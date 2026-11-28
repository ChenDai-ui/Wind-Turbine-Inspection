import os

# ================= 配置区 =================

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW_LABELS_DIR = os.path.join(ROOT_DIR, 'data', 'external', 'labels')
OUTPUT_DIR = os.path.join(ROOT_DIR, 'data', 'external', 'labels_fixed')

mapping = {
    0: 0,  # crack -> crack
    1: 1,  # damage -> damage
    3: 2   # erosion -> erosion
}
# ==========================================

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

processed_count = 0
deleted_annotations = 0

for label_file in os.listdir(NEW_LABELS_DIR):
    if not label_file.endswith('.txt'):
        continue
    
    new_content = []
    with open(os.path.join(NEW_LABELS_DIR, label_file), 'r') as f:
        lines = f.readlines()
        for line in lines:
            parts = line.split()
            if not parts: continue
            
            old_id = int(parts[0])
            if old_id in mapping:
                parts[0] = str(mapping[old_id]) 
                new_content.append(" ".join(parts) + "\n")
            else:
                deleted_annotations += 1 # 记录剔除的无效类
    
    
    with open(os.path.join(OUTPUT_DIR, label_file), 'w') as f:
        f.writelines(new_content)
    processed_count += 1

print(f"处理完成！")
print(f"已处理文件数: {processed_count}")
print(f"已剔除(dirt/pollution)标注数: {deleted_annotations}")
print(f"现在请将 data.yaml 中的 labels 路径指向: {OUTPUT_DIR}")
