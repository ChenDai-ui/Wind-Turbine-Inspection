import torch
import os
import time
import datetime
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ==========================================
# 1. 配置与路径
# ==========================================
START_EPOCH = 50      # 已完成的轮数
TOTAL_EPOCHS = 150    # 最终目标轮数
SAVE_INTERVAL = 10    # 每10轮保存一次

# 路径指向你之前保存的第50轮权重
CHECKPOINT_PATH = os.path.join(SAVE_ROOT, "model_epoch_50.pth")
LOG_PATH = os.path.join(SAVE_ROOT, "training_log_p2.txt")

def train_continued_v2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[系统] 准备从第 {START_EPOCH+1} 轮恢复训练...")

    # 2. 初始化模型架构
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 4)
    
    # 加载权重
    if os.path.exists(CHECKPOINT_PATH):
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        print(f"[加载成功] 已读取权重文件: {CHECKPOINT_PATH}")
    else:
        print(f"[错误] 未找到权重文件，请检查路径: {CHECKPOINT_PATH}")
        return

    # 依然执行 Feature Extraction：锁定 Backbone
    for param in model.backbone.parameters():
        param.requires_grad = False
    model.to(device)

    # 3. 数据加载与优化器
    train_loader = DataLoader(WindTurbineDataset(DATA_ROOT, 'train'), 
                              batch_size=8, shuffle=True, collate_fn=collate_fn, 
                              num_workers=4, pin_memory=True)
    
    # 继续使用 SGD 优化器
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], 
                                lr=0.002, momentum=0.9, weight_decay=0.0005)

    print(f"[开始] 目标: 第 {START_EPOCH+1} 轮 -> 第 {TOTAL_EPOCHS} 轮\n" + "-"*50)
    
    total_start_time = time.time()

    for epoch in range(START_EPOCH, TOTAL_EPOCHS):
        model.train()
        epoch_start_time = time.time()
        running_loss = 0.0
        
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            running_loss += losses.item()

        # 计算并输出指标
        duration = time.time() - epoch_start_time
        avg_loss = running_loss / len(train_loader)
        duration_str = str(datetime.timedelta(seconds=int(duration)))
        
        output_str = f"Epoch [{epoch+1}/{TOTAL_EPOCHS}] | 耗时: {duration_str} | 平均 Loss: {avg_loss:.4f}"
        print(output_str)

        # 实时记录日志到 MyDrive
        with open(LOG_PATH, "a") as f:
            f.write(output_str + "\n")

        # 每 10 轮保存一次 (例如 60, 70, 80...)
        if (epoch + 1) % SAVE_INTERVAL == 0:
            save_path = os.path.join(SAVE_ROOT, f"frcnn_epoch_{epoch+1}.pth")
            torch.save(model.state_dict(), save_path)
            print(f" >> [自动保存] 权重已同步至 MyDrive: {save_path}")

    total_duration = str(datetime.timedelta(seconds=int(time.time() - total_start_time)))
    print("-" * 50 + f"\n[任务完成] 追加训练总耗时: {total_duration}")

if __name__ == "__main__":
    train_continued_v2()
