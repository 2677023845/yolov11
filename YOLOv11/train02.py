import warnings  # 导入warnings模块，用于控制警告信息的显示

warnings.filterwarnings("ignore")  # 过滤并忽略所有警告信息，避免训练过程中出现大量无关警告干扰输出
from ultralytics import YOLO  # 从ultralytics库中导入YOLO类，用于加载和训练YOLO模型

if __name__ == "__main__":  # 程序入口判断，确保脚本被直接运行时才执行以下代码（而非被import时）
    # 只改下面两行：新训练填 yolo11n.pt 且 resume=False；续训填 last.pt 且 resume=True
    weights = r"D:\dataset\YOLOv11change\YOLOv11\yolo11n.pt"
    resume = False

    # Det-Fly数据集说明：4K分辨率图像，通常只包含一个小型无人机目标。使用预训练的nano权重作为起点
    model = YOLO(weights)

    model.train(  # 调用模型的train方法开始训练流程
        data=r"ultralytics/cfg/datasets/det-fly.yaml",  # 指定数据集配置文件路径，包含类别、路径等信息
        task="detect",  # 指定任务类型为对象检测（detect）
        device="0",  # 指定使用GPU设备编号0进行训练
        project="runs/train",  # 指定训练结果保存的项目根目录
        name="detfly_yolov11n_detfly_yolov11n_srq_mpd",  # 指定本次训练实验的子文件夹名称
        exist_ok=True,  # 允许写入同一实验目录，续训时必须为True
        plots=True,  # 训练过程中自动生成可视化图表（损失曲线、mAP曲线等）
        # 1280 keeps more UAV pixels than 640 on 3840x2160 frames.
        # Quadro RTX 5000 16GB: YOLOv5n @ 1280, batch 16 is a safe starting point.
        # 在3840x2160的4K帧上，1280比640保留更多无人机像素；Quadro RTX 5000 16GB显存下，batch=16是安全起点
        imgsz=640,  # 设置训练输入图像尺寸为1280×1280，适配小目标检测需求
        batch=16,  # 每个GPU的批次大小设为16，平衡显存占用与训练效率
        epochs=150,  # 总训练轮数设为150个epoch
        patience=40,  # 早停耐心值：验证指标连续40个epoch无改善则提前终止训练
        save_period=20,  # 每20个epoch保存一次模型检查点
        workers=8,  # 数据加载使用4个子进程，加速数据预处理与读取
        cache=True,  # 将数据集缓存到内存/RAM中，适用于大数据集或显存紧张场景
        amp=True,  # 启用自动混合精度训练（AMP），加速训练并降低显存消耗
        single_cls=True,  # 单类别模式：将所有标注视为同一类别训练，适合仅检测无人机的场景
        optimizer="SGD",  # 使用随机梯度下降（SGD）优化器，对小目标检测收敛更稳定
        cos_lr=True,  # 启用余弦退火学习率调度策略，使学习率平滑衰减
        close_mosaic=15,  # 最后15个epoch关闭Mosaic数据增强，让模型适应真实尺度分布
        # SGD + pretrained detect defaults
        # 以下为SGD优化器配合预训练检测权重的默认超参数



        lr0=0.01,  # 初始学习率设为0.01
        lrf=0.01,  # 最终学习率系数：训练结束时学习率 = lr0 × lrf = 0.0001
        momentum=0.937,  # SGD动量因子设为0.937，加速收敛并抑制震荡
        weight_decay=0.0005,  # L2正则化权重衰减系数，防止过拟合
        warmup_epochs=3.0,  # 预热阶段持续3个epoch，逐步提升学习率避免训练初期不稳定
        warmup_momentum=0.8,  # 预热阶段的初始动量值，低于正式训练动量以实现平滑过渡
        warmup_bias_lr=0.1,  # 预热阶段偏置参数的学习率，单独设置以稳定偏置更新
        nbs=64,  # 名义批次大小（Nominal Batch Size）=64，用于归一化损失计算
        box=7.5,  # 边界框回归损失权重设为7.5，强调定位精度（小目标对框偏移敏感）
        cls=0.5,  # 分类损失权重设为0.5，因single_cls模式下分类任务较简单故降低权重
        dfl=1.5,  # Distribution Focal Loss权重设为1.5，辅助边界框精细回归
        # Small-object friendly augment: keep mosaic, avoid shrinking UAV to noise.
        # 小目标友好型数据增强：保留Mosaic，避免将无人机缩小至噪声级别
        hsv_h=0.015,  # HSV色调增强幅度0.015，轻微颜色扰动增加鲁棒性
        hsv_s=0.7,  # HSV饱和度增强幅度0.7，模拟不同光照条件下的色彩变化
        hsv_v=0.4,  # HSV明度增强幅度0.4，模拟曝光差异
        degrees=0.0,  # 旋转增强角度为0°，避免旋转导致小目标超出画面或变形
        translate=0.1,  # 平移增强幅度0.1（相对图像尺寸），模拟目标位置偏移
        scale=0.3,  # 缩放增强幅度±30%，限制缩小比例防止无人机变成不可识别的噪点
        shear=0.0,  # 剪切变换为0，避免几何畸变影响小目标特征
        perspective=0.0,  # 透视变换为0，保持原始视角不变
        flipud=0.0,  # 上下翻转概率为0，无人机航拍场景上下翻转不符合实际语义
        fliplr=0.5,  # 左右翻转概率0.5，水平对称增强不影响无人机检测语义
        mosaic=1.0,  # Mosaic数据增强概率1.0，拼接4张图增加小目标样本密度与背景多样性
        mixup=0.0,  # MixUp增强关闭，避免两张图混合导致本就微小的无人机信号被稀释
        copy_paste=0.0,  # Copy-Paste增强关闭，避免粘贴操作破坏小目标的自然上下文关系
        multi_scale=True,  # 启用多尺度训练，每个batch内随机缩放输入尺寸以提升尺度泛化能力
    )  # train方法调用结束