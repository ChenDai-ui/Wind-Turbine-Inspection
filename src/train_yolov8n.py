import os
from ultralytics import YOLO

# 1. 自动获取当前项目的绝对路径，确保 path 不会出错
# 这符合你报告中提到要“验证训练流水线”的要求
ROOT_DIR = os.path.dirname(os.path.abspath(os.path.join(__file__, "..")))

def main():
    # 2. 加载你刚才下载的预训练模型
    model_path = os.path.join(ROOT_DIR, 'models', 'pretrained', 'yolov8n.pt')
    model = YOLO(model_path)

    # 3. 开始 Full Tuning 训练
    # 这里的参数直接对应你报告中提到的评估指标（Precision, Recall, mAP）
    model.train(
        data=os.path.join(ROOT_DIR, 'configs', 'data.yaml'),
        epochs=150,              # 运行150轮以确保收敛 [cite: 121]
        imgsz=640,               # 使用数据集的中位数尺寸 [cite: 66]
        batch=8,                # 显存够的话可以用16
        freeze=0,                # 关键：设置为0进行全参数微调 (Full Tuning)
        project='results',       # 结果存入你创建好的 results 文件夹
        name='yolov8n_wind_full',# 实验名称
        device='mps',            # 你的 MacBook Pro 建议使用 'mps' (苹果芯片加速)
        plots=True               # 生成 Precision-Recall 曲线等图表 [cite: 85]
    )

if __name__ == '__main__':
    main()



