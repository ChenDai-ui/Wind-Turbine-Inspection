'''
roboflow download
'''
import os
from roboflow import Roboflow

api_key = os.environ.get("ROBOFLOW_API_KEY")
if not api_key:
    raise RuntimeError("Set the ROBOFLOW_API_KEY environment variable before downloading.")

rf = Roboflow(api_key=api_key)

project = rf.workspace("chester-v9fpr").project("wind-turbine-defect-detection-rtbkh")


dataset = project.version(1).download("yolov8")

print(f"数据集已成功下载至: {dataset.location}")



