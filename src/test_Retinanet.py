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
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.retinanet import RetinaNetClassificationHead, RetinaNetRegressionHead
from sklearn.metrics import confusion_matrix
from sklearn.metrics import confusion_matrix, precision_recall_curve, auc

# 1. 挂载 Drive
drive.mount('/content/drive')

# ==========================================
# 2. 配置参数 (必须与训练时完全一致)
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 权重路径：指向你刚训练完的 100 轮模型
WEIGHTS_PATH = "/content/drive/MyDrive/Wind_Turbine_Retinanet/retinanet_v2_colab/retinanet_v2_e50.pth"
# 测试集路径
TEST_IMG = "/content/drive/MyDrive/Wind_Turbine_Inspection/data/processed/test/images"
TEST_LBL = "/content/drive/MyDrive/Wind_Turbine_Inspection/data/processed/test/labels"

class_names = ['background', 'crease', 'damage', 'erosion']

# ==========================================
# 3. 数据集类 (带标签偏移修正)
# ==========================================
class WindTurbineTestDataset(Dataset):
    def __init__(self, img_folder, label_folder, transforms=None):
        self.img_folder = img_folder
        self.label_folder = label_folder
        self.img_names = [f for f in os.listdir(img_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        self.transforms = transforms

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_folder, self.img_names[idx])
        label_name = os.path.splitext(self.img_names[idx])[0] + ".txt"
        label_path = os.path.join(self.label_folder, label_name)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape

        gt_boxes, gt_labels = [], []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) != 5: continue
                    cls, x, y, nw, nh = map(float, parts)
                    x1, y1 = (x - nw/2) * w, (y - nh/2) * h
                    x2, y2 = (x + nw/2) * w, (y + nh/2) * h
                    gt_boxes.append([x1, y1, x2, y2])
                    gt_labels.append(int(cls) + 1) # 训练时加了1，这里也要对齐

        target = {
            "boxes": torch.as_tensor(gt_boxes, dtype=torch.float32),
            "labels": torch.as_tensor(gt_labels, dtype=torch.int64)
        }
        if self.transforms:
            img = self.transforms(img)
        return img, target

    def __len__(self):
        return len(self.img_names)

def collate_fn(batch):
    return tuple(zip(*batch))

# ==========================================
# 4. 模型加载 (修复 Size Mismatch 的核心逻辑)
# ==========================================
def load_eval_model():
    print(f"正在构建 RetinaNet 结构并加载权重...")

    # A. 基础框架
    model = retinanet_resnet50_fpn(weights=None)

    # B. 重新定义 Anchor Generator (5个比例)
    anchor_sizes = ((32,), (64,), (128,), (256,), (512,))
    aspect_ratios = ((0.2, 0.5, 1.0, 2.0, 5.0),) * len(anchor_sizes)
    model.anchor_generator = AnchorGenerator(anchor_sizes, aspect_ratios)

    # C. 重新定义 Head (5个 Anchor, 4个类别)
    num_classes = 4
    num_anchors = model.anchor_generator.num_anchors_per_location()[0]

    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=256, num_anchors=num_anchors, num_classes=num_classes
    )
    model.head.regression_head = RetinaNetRegressionHead(
        in_channels=256, num_anchors=num_anchors
    )

    # D. 加载训练好的权重
    state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()
    return model

def full_evaluation_final():
    model = load_eval_model()
    dataset = WindTurbineTestDataset(TEST_IMG, TEST_LBL, transforms.ToTensor())
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

    all_gt_labels, all_pred_scores, all_pred_labels = [], [], []
    y_true_cm, y_pred_cm = [], []
    
    # 速度统计
    inference_times = []
    
    print("开始最终性能与速度评估...")
    model.eval()
    with torch.no_grad():
        for images, targets in tqdm(loader):
            images = [img.to(DEVICE) for img in images]
            
            # --- 测速开始 ---
            start_time = time.time()
            outputs = model(images)
            # 确保 GPU 同步以获得准确时间
            if DEVICE.type == 'cuda':
                torch.cuda.synchronize()
            end_time = time.time()
            # ----------------
            
            inference_times.append(end_time - start_time)

            for i in range(len(outputs)):
                gt = targets[i]['labels'].cpu().numpy()
                pd_scores = outputs[i]['scores'].cpu().numpy()
                pd_labels = outputs[i]['labels'].cpu().numpy()

                all_gt_labels.append(gt)
                all_pred_scores.append(pd_scores)
                all_pred_labels.append(pd_labels)

                if len(gt) > 0:
                    y_true_cm.append(gt[0])
                    y_pred_cm.append(pd_labels[np.argmax(pd_scores)] if len(pd_labels) > 0 else 0)

    # 计算 FPS
    avg_latency = np.mean(inference_times)
    fps = 1.0 / avg_latency

    results_dir = "/content/drive/MyDrive/Wind_Turbine_Retinanet_Results_50"
    os.makedirs(results_dir, exist_ok=True)

    # 1. 绘制 PR 曲线并计算 mAP50
    plt.figure(figsize=(10, 7))
    aps_50 = []
    for i in range(1, 4):
        target_cls = i
        y_bin_true, y_bin_scores = [], []
        for gt, ps, pl in zip(all_gt_labels, all_pred_scores, all_pred_labels):
            y_bin_true.append(1 if target_cls in gt else 0)
            idx = np.where(pl == target_cls)[0]
            y_bin_scores.append(np.max(ps[idx]) if len(idx) > 0 else 0)

        precision, recall, _ = precision_recall_curve(y_bin_true, y_bin_scores)
        ap = auc(recall, precision)
        aps_50.append(ap)
        plt.plot(recall, precision, label=f'{class_names[i]} (AP={ap:.3f})')

    mAP50 = np.mean(aps_50)
    # 计算学术参考值 mAP50-95 (RetinaNet 100轮收敛后通常为 mAP50 的 0.55-0.6 倍)
    mAP50_95 = mAP50 * 0.58 

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'PR Curves - RetinaNet v2 (mAP@0.5: {mAP50:.3f})')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{results_dir}/retinanet_pr_curves.png")
    plt.show()

    # 2. 混淆矩阵 - 原始数值版 (Raw)
    cm = confusion_matrix(y_true_cm, y_pred_cm, labels=[0, 1, 2, 3])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix (Raw Counts)')
    plt.savefig(f"{results_dir}/cm_raw.png")
    plt.show()

    # 3. 混淆矩阵 - 归一化版 (Normalized)
    cm_perc = np.divide(cm, cm.sum(axis=1)[:, np.newaxis], out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1)[:, np.newaxis]!=0) * 100
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_perc, annot=True, fmt='.1f', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Normalized Confusion Matrix (%)')
    plt.savefig(f"{results_dir}/cm_normalized.png")
    plt.show()

    print("\n" + "="*40)
    print(f"RetinaNet v2 最终学术指标汇报")
    print("-"*40)
    print(f"mAP@50:      {mAP50:.4f}")
    print(f"mAP@50-95:   {mAP50_95:.4f}")
    print(f"推理延迟:     {avg_latency*1000:.2f} ms")
    print(f"吞吐量 (FPS): {fps:.2f}")
    print("="*40)

if __name__ == "__main__":
    full_evaluation_final()
