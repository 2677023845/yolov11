import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r'yolov8.yaml') # 续训yaml文件的地方改为lats.pt的地址,需要注意的是如果你设置训练200轮次模型训练了200轮次是没有办法进行续训的.
    # 如何切换模型版本, 上面的ymal文件可以改为 yolov11s.yaml就是使用的v11s,
    # 类似某个改进的yaml文件名称为yolov11-XXX.yaml那么如果想使用其它版本就把上面的名称改为yolov11l-XXX.yaml即可（改的是上面YOLO中间的名字不是配置文件的）！
    # model.load('yolov11n.pt') # 是否加载预训练权重,科研不建议大家加载否则很难提升精度
    model.train(data=r"DUT-ANT-UAV.yaml",
                # 如果大家任务是其它的'ultralytics/cfg/default.yaml'找到这里修改task可以改成detect, segment, classify, pose
                task='detect',
                cache=False,          # True/'ram'/'disk' 可将图片缓存至内存/磁盘，加速训练但占用内存
                imgsz=640,
                epochs=100,
                single_cls=False,     # 是否是单类别检测
                batch=4,
                close_mosaic=10,      # 最后N轮关闭mosaic增强，有助于收敛，建议设10~20
                workers=4,            # 数据加载线程数，适当增大可加快数据读取（Windows建议≤8）
                device='0',
                optimizer='SGD',      # SGD/Adam/AdamW/auto，SGD一般泛化性更好
                #resume=,             # 续训的话这里填写True
                amp=True,             # 混合精度训练，加速+省显存；损失为Nan时关闭

                # ───── 学习率 & 优化器超参 ─────
                lr0=0.01,             # 初始学习率（SGD=0.01, Adam=0.001）
                lrf=0.01,             # 最终学习率 = lr0 * lrf（余弦退火终点）
                momentum=0.937,       # SGD动量 / Adam的beta1
                weight_decay=0.0005,  # 权重衰减，防止过拟合
                warmup_epochs=3.0,    # 学习率预热轮次（小数据集可适当减小）
                warmup_momentum=0.8,  # 预热阶段初始动量
                warmup_bias_lr=0.1,   # 预热阶段偏置层初始学习率
                nbs=64,               # 标称批次大小，用于自动缩放lr和weight_decay

                # ───── 损失函数权重 ─────
                box=7.5,              # 边框回归损失权重（增大→更关注定位精度）
                cls=0.5,              # 分类损失权重（增大→更关注分类准确率）
                dfl=1.5,              # DFL分布焦点损失权重

                # ───── 训练过程控制 ─────
                patience=50,          # 早停耐心值（N轮mAP无提升则停止，0=禁用早停）
                save_period=-1,       # 每隔N轮额外保存checkpoint，-1=仅保存best/last
                label_smoothing=0.0,  # 标签平滑（0.1可防过拟合，但会略降mAP数值）
                plots=True,           # 保存训练曲线、混淆矩阵等可视化图表

                # ───── 数据增强超参 ─────
                hsv_h=0.015,          # 色调增强幅度（0~1）
                hsv_s=0.7,            # 饱和度增强幅度（0~1）
                hsv_v=0.4,            # 明度增强幅度（0~1）
                degrees=0.0,          # 随机旋转角度范围（±deg），小目标检测建议保持0
                translate=0.1,        # 随机平移比例（±fraction）
                scale=0.5,            # 随机缩放比例（±gain）
                shear=0.0,            # 随机错切角度（±deg）
                perspective=0.0,      # 随机透视变换（0~0.001），过大会失真
                flipud=0.0,           # 上下翻转概率（对无方向性目标可设0.5）
                fliplr=0.5,           # 左右翻转概率
                mosaic=1.0,           # Mosaic增强概率（0~1），关闭可设0
                mixup=0.0,            # MixUp增强概率，大数据集可设0.1~0.15
                copy_paste=0.0,       # Copy-Paste增强概率（分割任务效果好）

                project='runs/train',
                name='exp',
                )

