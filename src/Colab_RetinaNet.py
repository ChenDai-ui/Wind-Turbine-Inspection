import os
import torch
import cv2
from google.colab import drive
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.retinanet import RetinaNetClassificationHead, RetinaNetRegressionHead
from torchvision import transforms

# 2. 路径配置
# 请确保这些文件夹在你的 Drive 或 Colab 本地已存在
DRIVE_PATH = "/content/drive/MyDrive/Wind_Turbine_Retinanet"
TRAIN_IMG = "/content/Wind_Turbine_Inspection/data/processed/train/images"
TRAIN_LBL = "/content/Wind_Turbine_Inspection/data/processed/train/labels"
SAVE_DIR = os.path.join(DRIVE_PATH, "retinanet_v2_colab")
os.makedirs(SAVE_DIR, exist_ok=True)

# --- 3. 数据集类 ---
class WindTurbineDataset(Dataset):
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
        
        boxes, labels = [], []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) != 5: continue
                    cls, x, y, nw, nh = map(float, parts)
                    x1, y1 = (x - nw/2) * w, (y - nh/2) * h
                    x2, y2 = (x + nw/2) * w, (y + nh/2) * h
                    boxes.append([max(0, x1), max(0, y1), min(w, x2), min(h, y2)])
                    labels.append(int(cls) + 1) # 类别对齐

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        }
        if self.transforms: img = self.transforms(img)
        return img, target

    def __len__(self): return len(self.img_names)

def collate_fn(batch): return tuple(zip(*batch))

# --- 4. 训练程序 ---
def run_train():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f" usando dispositivo: {device}")

    dataset = WindTurbineDataset(TRAIN_IMG, TRAIN_LBL, transforms.ToTensor())
    data_loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    # A. 先加载完全默认的官方模型 (3个 Anchor 比例)
    # 这步会成功加载权重，不会报错
    model = retinanet_resnet50_fpn(weights=RetinaNet_ResNet50_FPN_Weights.DEFAULT)

    # B. 自定义我们的 AnchorGenerator (5个比例)
    anchor_sizes = ((32,), (64,), (128,), (256,), (512,))
    aspect_ratios = ((0.2, 0.5, 1.0, 2.0, 5.0),) * len(anchor_sizes)
    new_anchor_generator = AnchorGenerator(anchor_sizes, aspect_ratios)

    # C. 替换模型中的 Anchor 生成器
    model.anchor_generator = new_anchor_generator

    # D. 重新定义检测头 (因为 Anchor 数量从 3 变到了 5)
    num_classes = 4 
    num_anchors = new_anchor_generator.num_anchors_per_location()[0] # 5
    
    # 替换分类头 (使用新的 5 个 Anchor)
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=256, num_anchors=num_anchors, num_classes=num_classes
    )
    # 替换回归头 (使用新的 5 个 Anchor)
    model.head.regression_head = RetinaNetRegressionHead(
        in_channels=256, num_anchors=num_anchors
    )

    model.to(device)

    # 5. 优化器与调度
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    # 6. 训练循环
    num_epochs = 50
    model.train()
    print("已成功加载官方权重并修改 Head，开始 50 轮训练...")

    for epoch in range(num_epochs):
        epoch_loss = 0
        for images, targets in data_loader:
            images = list(img.to(device) for img in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            epoch_loss += losses.item()
        
        lr_scheduler.step()
        print(f"Epoch {epoch+1}/50 | Loss: {epoch_loss/len(data_loader):.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"retinanet_v2_e{epoch+1}.pth"))

if __name__ == "__main__":
    run_train()
