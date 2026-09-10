# -*- coding: utf-8 -*-
"""Model inspector.

功能：
- 查看训练好的权重文件大小（.pt/.pth 等）
- 统计参数量（优先按真实 nn.Module；否则按 state_dict 张量 numel 求和）
- 统计图片文件夹的图片数量，或视频文件的帧数

用法示例：
  python model_inspect.py --weights runs/train/exp/weights/best.pt
  python model_inspect.py --weights best_epoch_weights.pth
  python model_inspect.py --weights best.pt --source path/to/images
  python model_inspect.py --weights best.pt --source path/to/video.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".m4v"}


def parse_imgsz(imgsz: str) -> Tuple[int, int]:
    """Parse imgsz like '640' or '640x640' or '640,640' into (h, w)."""
    s = str(imgsz).strip().lower().replace(" ", "")
    if "x" in s:
        a, b = s.split("x", 1)
        return int(a), int(b)
    if "," in s:
        a, b = s.split(",", 1)
        return int(a), int(b)
    v = int(s)
    return v, v


def try_compute_gflops(module: Any, imgsz_hw: Tuple[int, int]) -> Tuple[Optional[float], str]:
    """Compute GFLOPs for a model with input shape (1,3,H,W).

    依赖 thop：`pip install thop`
    """
    try:
        import torch
        from torch import nn

        if not isinstance(module, nn.Module):
            return None, "module is not nn.Module"

        try:
            from thop import profile  # type: ignore
        except Exception as e:
            return None, f"thop not available: {e}"

        h, w = imgsz_hw
        x = torch.zeros(1, 3, h, w)

        module.eval()
        with torch.no_grad():
            macs, _params = profile(module, inputs=(x,), verbose=False)

        # thop 返回 MACs (multiply-accumulate). 常用近似：FLOPs ≈ 2 * MACs
        gflops = float(2.0 * macs / 1e9)
        return gflops, "thop (2*MACs)"
    except Exception as e:
        return None, f"flops compute failed: {e}"


def human_bytes(num_bytes: int) -> str:
    if num_bytes < 0:
        return str(num_bytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    unit_index = 0
    while size >= 1024.0 and unit_index < len(units) - 1:
        size /= 1024.0
        unit_index += 1
    if unit_index == 0:
        return f"{int(size)} {units[unit_index]}"
    return f"{size:.2f} {units[unit_index]}"


def count_params_from_state_dict(state_dict: Dict[str, Any]) -> int:
    """统计 state_dict 中所有张量的元素总数（numel）。"""
    try:
        import torch
    except Exception:
        return 0

    total = 0
    for value in state_dict.values():
        if isinstance(value, torch.Tensor):
            total += int(value.numel())
    return total


def count_params_from_module(module: Any) -> int:
    """统计 nn.Module 的参数量（包含可训练+不可训练）。"""
    try:
        import torch
        from torch import nn

        if not isinstance(module, nn.Module):
            return 0
        return int(sum(p.numel() for p in module.parameters()))
    except Exception:
        return 0


def try_load_ultralytics_module(weights: Path) -> Tuple[Optional[Any], Optional[str]]:
    """优先用 ultralytics.YOLO 加载 .pt，以获取真实 nn.Module 统计参数量。"""
    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO(str(weights))
        # ultralytics 的 YOLO 对象通常有 .model (nn.Module)
        module = getattr(model, "model", None)
        if module is not None:
            return module, "ultralytics.YOLO().model"
        return None, None
    except Exception as e:
        return None, f"ultralytics load failed: {e}"


def extract_state_dict_from_checkpoint(ckpt: Any) -> Optional[Dict[str, Any]]:
    """从 torch.load 结果中尽量提取 state_dict。"""
    try:
        import torch
        from torch import nn

        if isinstance(ckpt, nn.Module):
            return ckpt.state_dict()

        if isinstance(ckpt, dict):
            # 常见键名尝试
            for key in ("state_dict", "model_state_dict", "model", "ema", "net", "weights"):
                if key in ckpt:
                    value = ckpt[key]
                    if isinstance(value, nn.Module):
                        return value.state_dict()
                    if isinstance(value, dict):
                        # 可能已经是 state_dict
                        if any(isinstance(v, torch.Tensor) for v in value.values()):
                            return value

            # 兜底：有些 .pth 直接就是 state_dict
            if any(isinstance(v, torch.Tensor) for v in ckpt.values()):
                return ckpt  # type: ignore[return-value]

        return None
    except Exception:
        return None


def try_load_torch_checkpoint(weights: Path) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    """用 torch.load 读取 checkpoint，并尽量返回 (module, state_dict)。"""
    try:
        import torch
        from torch import nn

        ckpt = torch.load(str(weights), map_location="cpu")

        if isinstance(ckpt, nn.Module):
            return ckpt, ckpt.state_dict(), "torch.load -> nn.Module"

        state_dict = extract_state_dict_from_checkpoint(ckpt)

        # 如果能拿到 dict 里的 nn.Module，也返回它
        module = None
        if isinstance(ckpt, dict):
            for key in ("model", "ema", "net"):
                value = ckpt.get(key)
                if isinstance(value, nn.Module):
                    module = value
                    break

        if state_dict is not None:
            return module, state_dict, "torch.load -> checkpoint dict"

        return None, None, "torch.load ok but could not extract state_dict"
    except Exception as e:
        return None, None, f"torch load failed: {e}"


def count_images_in_dir(folder: Path) -> int:
    if not folder.exists() or not folder.is_dir():
        return 0
    count = 0
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            count += 1
    return count


def count_frames_in_video(video_path: Path) -> Tuple[int, str]:
    """优先用 OpenCV 获取视频帧数；失败则返回 0 并给出原因。"""
    try:

        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return 0, "opencv: VideoCapture open failed"
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if frame_count > 0:
            return frame_count, "opencv"
        return 0, "opencv: CAP_PROP_FRAME_COUNT unavailable"
    except Exception as e:
        return 0, f"opencv not available or failed: {e}"


def count_source_frames_or_images(source: Path) -> Tuple[int, str]:
    """统计 source：
    - 目录：图片数量
    - 单图：1
    - 视频：帧数（尽量读取）
    """
    if source.is_dir():
        return count_images_in_dir(source), "image_dir"

    if source.is_file():
        suffix = source.suffix.lower()
        if suffix in IMAGE_EXTS:
            return 1, "single_image"
        if suffix in VIDEO_EXTS:
            frames, how = count_frames_in_video(source)
            return frames, how

    return 0, "unsupported_or_missing"


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect model size, parameter count, and frame/image count.")
    parser.add_argument("--weights", required=True, help="权重文件路径，例如 best.pt / best.pth")
    parser.add_argument(
        "--source",
        default=None,
        help="可选：图片文件夹、单张图片或视频文件，用于统计图片数/帧数",
    )
    parser.add_argument(
        "--imgsz",
        default="640",
        help="用于 FLOPs 统计的输入分辨率，支持 640 / 640x640 / 640,640（默认 640）",
    )
    parser.add_argument(
        "--flops",
        action="store_true",
        help="可选：统计 GFLOPs（需要安装 thop：pip install thop）",
    )
    args = parser.parse_args()

    weights = Path(args.weights).expanduser().resolve()
    if not weights.exists():
        print(f"[ERROR] weights not found: {weights}")
        return 2

    file_size = weights.stat().st_size

    module = None
    state_dict = None
    load_notes = []

    # 1) ultralytics 优先（通常适用于 .pt）
    module_u, note_u = try_load_ultralytics_module(weights)
    if note_u:
        load_notes.append(note_u)
    if module_u is not None:
        module = module_u

    # 2) torch.load 兜底
    if module is None:
        module_t, state_dict_t, note_t = try_load_torch_checkpoint(weights)
        if note_t:
            load_notes.append(note_t)
        if module_t is not None:
            module = module_t
        if state_dict_t is not None:
            state_dict = state_dict_t

    param_count = 0
    param_how = "unknown"
    if module is not None:
        param_count = count_params_from_module(module)
        param_how = "nn.Module.parameters()"
    elif state_dict is not None:
        param_count = count_params_from_state_dict(state_dict)
        param_how = "state_dict tensors numel()"

    # source 统计
    source_count = None
    source_how = None
    if args.source:
        source = Path(args.source).expanduser().resolve()
        cnt, how = count_source_frames_or_images(source)
        source_count = cnt
        source_how = how

    # 输出
    print("=== Model Inspect ===")
    print(f"weights: {weights}")
    print(f"file_size: {human_bytes(file_size)} ({file_size} bytes)")
    if param_count > 0:
        print(f"params: {param_count} ({param_count / 1e6:.3f} M) via {param_how}")
    else:
        print(f"params: (unable to determine) via {param_how}")

    if args.flops:
        imgsz_hw = parse_imgsz(args.imgsz)
        if module is not None:
            gflops, how = try_compute_gflops(module, imgsz_hw)
            if gflops is not None:
                print(f"gflops@{imgsz_hw[0]}x{imgsz_hw[1]}: {gflops:.3f} via {how}")
            else:
                print(f"gflops@{imgsz_hw[0]}x{imgsz_hw[1]}: (unable to determine) via {how}")
        else:
            print(f"gflops@{imgsz_hw[0]}x{imgsz_hw[1]}: (unable to determine) via no nn.Module")

    if source_count is not None:
        print(f"source: {Path(args.source).expanduser().resolve()}")
        print(f"frames_or_images: {source_count} via {source_how}")

    if load_notes:
        print("notes:")
        for n in load_notes:
            print(f"- {n}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
