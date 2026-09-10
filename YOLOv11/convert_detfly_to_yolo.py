"""Convert Det-Fly Pascal VOC XML annotations to YOLO detect format.

Source layout:
    det-fly/Annotations/{010,020}/*.xml
    det-fly/JPEGImages/{010,020}/*.jpg

YOLO output layout:
    out/images/{train,val,test}/*.jpg
    out/labels/{train,val,test}/*.txt
    out/data.yaml
"""
# 模块文档字符串：说明脚本功能是将Det-Fly数据集的Pascal VOC格式转换为YOLO检测格式
# 同时描述了源数据目录结构和输出数据的目录结构

from __future__ import annotations
# 启用PEP 604新式类型注解语法（如使用 X | Y 代替 Union[X, Y]），兼容旧版Python

import argparse
# 导入命令行参数解析库，用于接收用户输入的源路径、输出路径等配置
import os
# 导入操作系统接口库，用于创建硬链接/符号链接等底层文件操作
import random
# 导入随机数库，用于数据集划分时的随机打乱
import shutil
# 导入高级文件操作库，用于复制文件和递归删除/创建目录
import xml.etree.ElementTree as ET
# 导入XML解析库，用于读取和解析Pascal VOC格式的XML标注文件
from collections import defaultdict
# 导入默认字典，用于按子文件夹分组数据时自动初始化列表
from pathlib import Path
# 导入路径处理库，提供跨平台的路径拼接、后缀名处理等面向对象API

from tqdm import tqdm
# 导入进度条库，在遍历大量文件时显示处理进度

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
# 定义支持的图像文件扩展名元组，查找图片时按此顺序尝试匹配


def parse_args() -> argparse.Namespace:
    """解析并返回命令行参数配置"""
    parser = argparse.ArgumentParser(description="Convert Det-Fly VOC dataset to YOLO format.")
    # 创建参数解析器实例，设置帮助描述信息
    parser.add_argument(
        "--src",
        type=Path,
        default=Path(r"d:\dataset\det-fly"),
        help="Det-Fly root that contains Annotations/ and JPEGImages/",
    )
    # 添加源数据集根目录参数，默认为D盘指定路径，需包含Annotations和JPEGImages子目录
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"d:\dataset\det-fly-yolo"),
        help="Output YOLO dataset root",
    )
    # 添加输出YOLO数据集根目录参数，转换后的图片和标签将存放于此
    parser.add_argument("--train-ratio", type=float, default=0.7)
    # 添加训练集比例参数，默认80%的数据用于训练
    parser.add_argument("--val-ratio", type=float, default=0.2)
    # 添加验证集比例参数，默认10%的数据用于验证，剩余10%自动作为测试集
    parser.add_argument("--seed", type=int, default=42)
    # 添加随机种子参数，确保每次运行划分结果可复现
    parser.add_argument(
        "--mode",
        choices=("hardlink", "copy", "symlink"),
        default="hardlink",
        help="How to place images. hardlink saves disk if src/out are on the same drive.",
    )
    # 添加图片放置模式参数：hardlink(硬链接省空间)、copy(复制)、symlink(符号链接)
    parser.add_argument(
        "--skip-difficult",
        action="store_true",
        help="Drop objects marked as difficult=1 in VOC XML.",
    )
    # 添加布尔开关参数，启用后跳过VOC中标记为difficult=1的困难样本目标
    parser.add_argument(
        "--yaml",
        type=Path,
        default=Path(__file__).resolve().parent / "ultralytics" / "cfg" / "datasets" / "det-fly.yaml",
        help="Also write a YOLO data yaml here. Pass empty string to skip.",
    )
    # 添加额外YAML配置文件输出路径，方便直接配合Ultralytics框架使用
    return parser.parse_args()
    # 解析命令行参数并返回命名空间对象


def find_image(jpeg_root: Path, rel_stem: Path) -> Path | None:
    """根据XML文件的相对路径茎（无后缀）查找对应的图像文件"""
    for ext in IMG_EXTS:
        # 遍历所有支持的图像扩展名
        cand = jpeg_root / rel_stem.with_suffix(ext)
        # 拼接候选图片路径（小写扩展名）
        if cand.is_file():
            # 如果该路径存在且是文件
            return cand
            # 立即返回找到的图片路径
        cand = jpeg_root / rel_stem.with_suffix(ext.upper())
        # 拼接候选图片路径（大写扩展名，兼容Windows等不区分大小写系统）
        if cand.is_file():
            # 如果大写扩展名的文件也存在
            return cand
            # 返回大写扩展名的图片路径
    return None
    # 所有扩展名都未匹配到，返回None表示找不到对应图片


def voc_box_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float, width: int, height: int
) -> tuple[float, float, float, float] | None:
    """将VOC绝对坐标(xmin,ymin,xmax,ymax)转换为YOLO归一化中心坐标(xc,yc,w,h)"""
    xmin = min(max(xmin, 0.0), width)
    # 将xmin裁剪到[0, width]范围内，防止标注越界
    ymin = min(max(ymin, 0.0), height)
    # 将ymin裁剪到[0, height]范围内
    xmax = min(max(xmax, 0.0), width)
    # 将xmax裁剪到[0, width]范围内
    ymax = min(max(ymax, 0.0), height)
    # 将ymax裁剪到[0, height]范围内
    bw = xmax - xmin
    # 计算边界框宽度
    bh = ymax - ymin
    # 计算边界框高度
    if bw <= 1 or bh <= 1 or width <= 0 or height <= 0:
        # 如果宽高过小（<=1像素）或图像尺寸无效，视为非法框
        return None
        # 返回None表示丢弃该标注框
    xc = (xmin + xmax) / 2.0 / width
    # 计算归一化中心点x坐标：(左+右)/2 / 图像宽度
    yc = (ymin + ymax) / 2.0 / height
    # 计算归一化中心点y坐标：(上+下)/2 / 图像高度
    return (
        min(max(xc, 0.0), 1.0),
        # 将xc裁剪到[0,1]范围并作为第一个返回值
        min(max(yc, 0.0), 1.0),
        # 将yc裁剪到[0,1]范围并作为第二个返回值
        min(max(bw / width, 0.0), 1.0),
        # 计算归一化宽度并裁剪到[0,1]作为第三个返回值
        min(max(bh / height, 0.0), 1.0),
        # 计算归一化高度并裁剪到[0,1]作为第四个返回值
    )
    # 返回YOLO格式的四元组 (xc, yc, w, h)，均为0~1之间的浮点数


def parse_voc(
    xml_path: Path, skip_difficult: bool
) -> tuple[list[tuple[str, tuple[float, float, float, float]]], int]:
    """解析单个VOC XML文件，返回类别-坐标列表和被跳过的目标数量"""
    root = ET.parse(xml_path).getroot()
    # 解析XML文件并获取根节点<annotation>
    size = root.find("size")
    # 查找<size>节点，包含图像宽高信息
    width = int(float(size.find("width").text)) if size is not None and size.find("width") is not None else 0
    # 安全提取图像宽度，先转float再转int以处理"300.0"这类文本，缺失则为0
    height = int(float(size.find("height").text)) if size is not None and size.find("height") is not None else 0
    # 安全提取图像高度，同上处理逻辑

    boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    # 初始化有效标注框列表，元素为(类别名, (xc,yc,w,h))
    n_raw = 0
    # 记录原始object节点总数，用于统计被过滤掉的数量
    for obj in root.iter("object"):
        # 遍历XML中所有<object>节点（每个节点代表一个标注目标）
        n_raw += 1
        # 原始目标计数加1
        name_node = obj.find("name")
        # 查找类别名称节点<name>
        if name_node is None or not (name_node.text or "").strip():
            # 如果name节点不存在或文本为空/纯空白
            continue
            # 跳过该无效目标
        cls_name = name_node.text.strip()
        # 提取并去除首尾空白得到类别名称字符串
        if skip_difficult:
            # 如果启用了跳过困难样本选项
            diff = obj.find("difficult")
            # 查找<difficult>节点
            if diff is not None and (diff.text or "0").strip() == "1":
                # 如果difficult节点存在且值为"1"
                continue
                # 跳过该困难样本，不计入有效标注
        bbox = obj.find("bndbox")
        # 查找边界框节点<bndbox>
        if bbox is None:
            # 如果没有bndbox节点
            continue
            # 跳过该无坐标的目标
        try:
            xmin = float(bbox.find("xmin").text)
            # 提取左上角x坐标并转为浮点数
            ymin = float(bbox.find("ymin").text)
            # 提取左上角y坐标并转为浮点数
            xmax = float(bbox.find("xmax").text)
            # 提取右下角x坐标并转为浮点数
            ymax = float(bbox.find("ymax").text)
            # 提取右下角y坐标并转为浮点数
        except (AttributeError, TypeError, ValueError):
            # 如果任何坐标节点缺失(None.text报错)或无法转为float
            continue
            # 跳过该坐标异常的目标
        yolo = voc_box_to_yolo(xmin, ymin, xmax, ymax, width, height)
        # 调用转换函数将VOC坐标转为YOLO归一化坐标
        if yolo is None:
            # 如果转换返回None（框太小或图像尺寸无效）
            continue
            # 跳过该非法框
        boxes.append((cls_name, yolo))
        # 将有效的(类别名, YOLO坐标)加入结果列表
    return boxes, n_raw - len(boxes)
    # 返回有效标注列表和被跳过/过滤的目标数量


def place_image(src: Path, dst: Path, mode: str) -> None:
    """按照指定模式将图片放置到目标路径（复制/硬链接/符号链接）"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    # 递归创建目标文件所在的父目录，已存在则不报错
    if dst.exists():
        # 如果目标文件已存在
        dst.unlink()
        # 先删除旧文件，避免链接/复制冲突
    if mode == "copy":
        # 如果模式为复制
        shutil.copy2(src, dst)
        # 使用copy2保留元数据（修改时间等）进行完整复制
        return
        # 复制完成直接返回
    try:
        # 尝试使用链接方式（节省磁盘空间）
        if mode == "symlink":
            # 如果模式为符号链接
            os.symlink(src, dst)
            # 创建指向源文件的符号链接（跨分区可用）
        else:
            # 否则默认为硬链接模式
            os.link(src, dst)
            # 创建硬链接（要求源和目标在同一文件系统/分区）
    except OSError:
        # 如果链接失败（如跨分区硬链接、权限不足等）
        shutil.copy2(src, dst)
        # 降级为复制操作作为兜底方案


def split_items(items: list[tuple[Path, Path]], train_ratio: float, val_ratio: float, seed: int) -> dict[str, list[tuple[Path, Path]]]:
    """按子文件夹分组后按比例划分训练/验证/测试集，保证同组数据不跨集泄漏"""
    grouped: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    # 创建默认字典，键为子文件夹名，值为该文件夹下的(xml, img)对列表
    for item in items:
        # 遍历所有数据对
        grouped[item[0].parent.name].append(item)
        # 按XML所在父文件夹名称分组（如"010"、"020"），防止同一序列被拆分到不同集合

    rng = random.Random(seed)
    # 用指定种子创建独立的随机数生成器，保证可复现性
    splits: dict[str, list[tuple[Path, Path]]] = {"train": [], "val": [], "test": []}
    # 初始化三个分割集的容器字典
    for group in grouped.values():
        # 遍历每个子文件夹分组
        rng.shuffle(group)
        # 在当前分组内随机打乱顺序
        n = len(group)
        # 获取当前分组的样本总数
        n_train = int(n * train_ratio)
        # 计算当前分组中训练集的样本数（向下取整）
        n_val = int(n * val_ratio)
        # 计算当前分组中验证集的样本数（向下取整）
        splits["train"].extend(group[:n_train])
        # 将前n_train个样本加入训练集
        splits["val"].extend(group[n_train : n_train + n_val])
        # 将接下来n_val个样本加入验证集
        splits["test"].extend(group[n_train + n_val :])
        # 将剩余样本加入测试集
    return splits
    # 返回包含train/val/test三个键的划分结果字典


def write_yaml(path: Path, dataset_root: Path, names: list[str]) -> None:
    """生成YOLO格式的data.yaml配置文件"""
    path.parent.mkdir(parents=True, exist_ok=True)
    # 确保YAML文件所在目录存在
    root = dataset_root.resolve().as_posix()
    # 将数据集根路径转为绝对路径并使用POSIX风格斜杠（YOLO要求）
    lines = [
        "# Det-Fly converted to YOLO detect format",
        # YAML文件头部注释
        f"path: {root}",
        # 写入数据集根路径字段
        "train: images/train",
        # 写入训练集图片相对路径
        "val: images/val",
        # 写入验证集图片相对路径
        "test: images/test",
        # 写入测试集图片相对路径
        "names:",
        # 写入类别名称映射字段的起始标记
    ]
    for i, name in enumerate(names):
        # 遍历类别名称列表及其索引
        lines.append(f"  {i}: {name}")
        # 追加格式化的类别ID到名称的映射行
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 将所有行用换行符拼接并写入文件，末尾补一个换行符，使用UTF-8编码


def main() -> None:
    """主函数：执行完整的VOC到YOLO转换流程"""
    args = parse_args()
    # 解析命令行参数
    src = args.src.resolve()
    # 获取源数据集的绝对路径
    out = args.out.resolve()
    # 获取输出目录的绝对路径
    ann_root = src / "Annotations"
    # 拼接VOC标注文件根目录路径
    jpeg_root = src / "JPEGImages"
    # 拼接VOC图片文件根目录路径
    if not ann_root.is_dir() or not jpeg_root.is_dir():
        # 检查两个必要子目录是否都存在
        raise FileNotFoundError(f"Need {ann_root} and {jpeg_root}")
        # 任一目录缺失则抛出文件未找到异常

    xml_files = sorted(ann_root.rglob("*.xml"))
    # 递归搜索所有XML标注文件并排序，保证处理顺序一致
    if not xml_files:
        # 如果没有找到任何XML文件
        raise FileNotFoundError(f"No XML files under {ann_root}")
        # 抛出异常提示用户检查路径

    pairs: list[tuple[Path, Path]] = []
    # 初始化有效的(XML路径, 图片路径)配对列表
    missing_img = 0
    # 记录缺少对应图片的XML文件数量
    for xml_path in xml_files:
        # 遍历每个XML标注文件
        rel_stem = xml_path.relative_to(ann_root).with_suffix("")
        # 计算XML相对于标注根目录的路径并去掉后缀，作为查找图片的键
        img_path = find_image(jpeg_root, rel_stem)
        # 在图片目录中查找匹配的图像文件
        if img_path is None:
            # 如果找不到对应图片
            missing_img += 1
            # 缺失计数器加1
            continue
            # 跳过该XML文件
        pairs.append((xml_path, img_path))
        # 将有效配对加入列表

    if missing_img:
        # 如果有缺失图片的XML
        print(f"Skip {missing_img} XML files without matching images.")
        # 打印警告信息告知用户跳过了多少文件
    if not pairs:
        # 如果没有任何有效配对
        raise FileNotFoundError("No XML/image pairs found.")
        # 抛出异常终止程序

    class_to_id: dict[str, int] = {}
    # 初始化类别名到整数ID的映射字典（动态分配ID）
    parsed: dict[Path, list[str]] = {}
    # 缓存每个XML解析后的YOLO标签行列表，避免重复解析
    skipped_boxes = 0
    # 累计被跳过的标注框数量（difficult或非法框）
    empty = 0
    # 记录没有有效标注的空标签文件数量

    for xml_path, _img_path in tqdm(pairs, desc="Parse VOC XML"):
        # 带进度条地遍历所有有效配对，_img_path此处未使用仅占位
        boxes, n_skip = parse_voc(xml_path, args.skip_difficult)
        # 解析XML获取有效框列表和跳过数量
        skipped_boxes += n_skip
        # 累加跳过的框数量
        lines: list[str] = []
        # 初始化当前文件的YOLO标签行列表
        for cls_name, (xc, yc, bw, bh) in boxes:
            # 遍历每个有效标注框
            if cls_name not in class_to_id:
                # 如果该类别尚未分配ID
                class_to_id[cls_name] = len(class_to_id)
                # 按发现顺序分配递增的整数ID
            lines.append(f"{class_to_id[cls_name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            # 格式化为一行YOLO标签：类别ID + 四位六位小数坐标
        if not lines:
            # 如果当前文件没有任何有效标注
            empty += 1
            # 空标签计数器加1
        parsed[xml_path] = lines
        # 将解析结果缓存到字典中

    if not class_to_id:
        # 如果整个数据集没有发现任何类别（极端情况）
        class_to_id = {"UAV": 0}
        # 设置默认类别"UAV"作为兜底
    names = [name for name, _ in sorted(class_to_id.items(), key=lambda kv: kv[1])]
    # 按ID升序排列类别名，生成与ID索引对应的有序名称列表

    if args.train_ratio + args.val_ratio >= 1.0:
        # 校验训练集+验证集比例之和必须小于1
        raise ValueError("train-ratio + val-ratio must be < 1 so a test split remains.")
        # 否则无法留出测试集，抛出值错误
    splits = split_items(pairs, args.train_ratio, args.val_ratio, args.seed)
    # 调用划分函数将数据按比例分为train/val/test三集

    for split, items in splits.items():
        # 遍历每个分割集（train/val/test）
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        # 创建该分割集的图片输出目录
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        # 创建该分割集的标签输出目录
        for xml_path, img_path in tqdm(items, desc=f"Write {split}"):
            # 带进度条遍历该分割集中的每个样本
            stem = img_path.stem
            # 获取图片文件名（不含后缀）
            place_image(img_path, out / "images" / split / f"{stem}{img_path.suffix.lower()}", args.mode)
            # 按指定模式将图片放置到输出目录，后缀统一转小写
            (out / "labels" / split / f"{stem}.txt").write_text(
                ("\n".join(parsed[xml_path]) + ("\n" if parsed[xml_path] else "")),
                encoding="utf-8",
            )
            # 写入对应的YOLO标签txt文件，有内容时末尾加换行，空文件写入空字符串

    write_yaml(out / "data.yaml", out, names)
    # 在输出根目录下生成data.yaml配置文件
    if str(args.yaml):
        # 如果用户指定了额外的YAML输出路径（非空字符串）
        write_yaml(args.yaml, out, names)
        # 在该路径也生成一份data.yaml

    print("Det-Fly -> YOLO conversion done.")
    # 打印转换完成提示
    print(f"  source : {src}")
    # 打印源数据集路径
    print(f"  output : {out}")
    # 打印输出数据集路径
    print(f"  classes: {names}")
    # 打印识别到的类别名称列表
    print(
        "  splits : "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
        + f"  (empty labels={empty}, skipped boxes={skipped_boxes})"
    )
    # 打印各分割集样本数及空标签/跳过框的统计信息
    print(f"  yaml   : {out / 'data.yaml'}")
    # 打印主YAML配置文件路径
    if str(args.yaml):
        # 如果生成了额外的YAML文件
        print(f"           {args.yaml}")
        # 打印额外YAML文件路径


if __name__ == "__main__":
    # Python标准入口守卫：仅在直接运行此脚本时执行main()
    main()
    # 调用主函数开始转换流程