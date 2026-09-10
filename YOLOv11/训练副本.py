from ultralytics import YOLO

if __name__ =="__main__":
    model = YOLO(r"yolo11n.pt")
    model.train(
        data=r"coco8.yaml",#训练coco8数据集
        epochs=30,#训练次数
        imgsz=640,#图片尺寸
        batch=2,
        cache=False,
        workers=0,
    )