import os
from ultralytics import YOLO

# 1. 自动获取当前项目的绝对路径
ROOT_DIR = os.path.dirname(os.path.abspath(os.path.join(__file__, "..")))

def main():
    # 2. 加载 YOLOv8s 预训练模型 (比 Nano 版本参数量更大，精度更高)
    # 第一次运行会自动下载到 models/pretrained/yolov8s.pt
    model_path = os.path.join(ROOT_DIR, 'models', 'pretrained', 'yolov8s.pt')
    model = YOLO(model_path)

    # 3. 开始 Full Tuning 训练
    model.train(
        data=os.path.join(ROOT_DIR, 'configs', 'data.yaml'),
        epochs=150,              # 增加到 150 轮以探索更高的精度上限
        imgsz=640,               # 保持 640x640 的中位数尺寸
        batch=4,                 # YOLOv8s 显存占用更高，MacBook 上建议先设为 4
        freeze=0,                # 关键：设置为0进行全参数微调 (Full Tuning)
        project='results',       
        name='yolov8s_wind_full_150e', # 区分实验名称
        device='mps',            # 继续使用 MacBook Pro 的 MPS 加速
        plots=True,              # 生成用于汇报的指标图表
        patience=30              # 如果连续 30 轮指标不上升则自动停止，防止无效浪费算力
    )

if __name__ == '__main__':
    main()

