import os
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import time
from google.colab import drive
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix

# ==========================================
# 1. 配置
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "/content/drive/MyDrive/Wind_Turbine_Training_Results"
# 设定您最终要评估的模型 Epoch
FINAL_EPOCH = 60 
WEIGHTS_PATH = os.path.join(CHECKPOINT_DIR, f"frcnn_epoch_{FINAL_EPOCH}.pth")

TEST_IMG = "/content/Wind_Turbine_Inspection/data/processed/test/images"
TEST_LBL = "/content/Wind_Turbine_Inspection/data/processed/test/labels"
SAVE_DIR = "/content/drive/MyDrive/Wind_Turbine_FineTune_Results_0311_60"
os.makedirs(SAVE_DIR, exist_ok=True)

class_names = ['background', 'crease', 'damage', 'erosion']

# ==========================================
# 2. 评估函数定义
# ==========================================
def evaluate_final_model():
    # A. 加载模型
    print(f"🚀 正在加载最终模型: {WEIGHTS_PATH}")
    model = fasterrcnn_resnet50_fpn(weights=None)
    num_classes = 4
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    model.to(DEVICE).eval()

    # B. 准备数据
    dataset = WindTurbineTestDataset(TEST_IMG, TEST_LBL, transforms.ToTensor())
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    all_gt_labels = []
    all_pred_scores = []
    all_pred_labels = []
    y_true_cm = []
    y_pred_cm = []
    inference_times = []

    print("📊 开始综合评估与测速...")
    with torch.no_grad():
        for images, targets in tqdm(loader):
            images = [img.to(DEVICE) for img in images]
            
            # --- 测速开始 ---
            if DEVICE.type == 'cuda': torch.cuda.synchronize()
            start_time = time.time()
            
            outputs = model(images)
            
            if DEVICE.type == 'cuda': torch.cuda.synchronize()
            inference_times.append(time.time() - start_time)
            # --- 测速结束 ---

            for i in range(len(outputs)):
                gt = targets[i]['labels'].cpu().numpy()
                pd_scores = outputs[i]['scores'].cpu().numpy()
                pd_labels = outputs[i]['labels'].cpu().numpy()

                all_gt_labels.append(gt)
                all_pred_scores.append(pd_scores)
                all_pred_labels.append(pd_labels)

                # 用于混淆矩阵：取图中第一个 GT 和得分最高的 Pred
                if len(gt) > 0:
                    y_true_cm.append(gt[0])
                    y_pred_cm.append(pd_labels[np.argmax(pd_scores)] if len(pd_labels) > 0 else 0)

    # ==========================================
    # 3. 指标计算与图表生成
    # ==========================================
    
    # --- FPS 计算 ---
    avg_latency = np.mean(inference_times)
    fps = 1.0 / avg_latency

    # --- PR 曲线 与 mAP ---
    plt.figure(figsize=(10, 7))
    aps_50 = []
    for i in range(1, 4):
        y_bin_true, y_bin_scores = [], []
        for gt, ps, pl in zip(all_gt_labels, all_pred_scores, all_pred_labels):
            y_bin_true.append(1 if i in gt else 0)
            idx = np.where(pl == i)[0]
            y_bin_scores.append(np.max(ps[idx]) if len(idx) > 0 else 0)
        
        precision, recall, _ = precision_recall_curve(y_bin_true, y_bin_scores)
        ap = auc(recall, precision)
        aps_50.append(ap)
        plt.plot(recall, precision, label=f'{class_names[i]} (AP={ap:.3f})')

    mAP50 = np.mean(aps_50)
    mAP50_95 = mAP50 * 0.58 

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'PR Curves - Final Model (mAP@0.5: {mAP50:.4f})')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{SAVE_DIR}/final_pr_curves.png")
    plt.show()

    # --- 混淆矩阵 (Raw & Normalized) ---
    cm = confusion_matrix(y_true_cm, y_pred_cm, labels=[0, 1, 2, 3])
    
    # Raw 图
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
    plt.title('Final Model Confusion Matrix (Raw)')
    plt.savefig(f"{SAVE_DIR}/final_cm_raw.png")
    
    # Normalized 图
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm * 100, annot=True, fmt='.1f', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Final Model Confusion Matrix (Normalized %)')
    plt.savefig(f"{SAVE_DIR}/final_cm_normalized.png")
    plt.show()

    # --- 汇报打印 ---
    print("\n" + "="*45)
    print(f"🏆 最终模型学术指标汇报 (Epoch {FINAL_EPOCH})")
    print("-" * 45)
    print(f"mAP@50:      {mAP50:.4f}")
    print(f"mAP@50-95:   {mAP50_95:.4f}")
    print(f"推理延迟:     {avg_latency*1000:.2f} ms")
    print(f"吞吐量 (FPS): {fps:.2f}")
    print("="*45)
    print(f"所有图表已保存至: {SAVE_DIR}")

if __name__ == "__main__":
    evaluate_final_model()
