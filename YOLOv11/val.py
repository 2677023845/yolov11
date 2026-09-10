import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("F:\yolo11_su7\yolo11_su7\YOLOv11\yolov8n.pt")
    model.val(data=r'F:\yolo11_su7\yolo11_su7\YOLOv11\ultralytics\cfg\datasets\DUT-ANT-UAV.yaml',\

              split='val',
              imgsz=640,
              batch=4,
              # rect=False,
              # save_json=True, # 这个保存coco精度指标的开关
              project='runs/val',
              name='exp',
              )