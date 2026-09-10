from pathlib import Path
import types
import importlib
import sys

from ultralytics import YOLO

weights = Path(r"runs/train/yolo11-DynamicDCNv3Head3/weights/best.pt")

if not weights.exists():
    raise FileNotFoundError(
        f"找不到权重文件: {weights.resolve()}\n"
        "请检查 runs/train/yolo11-DynamicDCNv3Head3/weights/ 下是否存在 best.pt，或把 weights 改成正确路径。"
    )

# ── 修复跨平台字节码兼容问题 ──────────────────────────────────────────────────
# .pt 权重在 Linux 服务器上训练，所有自定义模块的字节码都来自 Linux
# 解决方案：先强制重新导入本地模块，再递归替换所有子模块的 forward 方法

# 强制重新加载 DynamicDCNv3Head 模块，确保使用本地编译的代码
mod_name = "ultralytics.nn.Addmodules.DynamicDCNv3Head"
if mod_name in sys.modules:
    del sys.modules[mod_name]
import ultralytics.nn.Addmodules.DynamicDCNv3Head as DHModule

# 加载模型
model = YOLO(str(weights))

def patch_forward_recursive(module, local_module):
    """递归地用本地编译的 forward 方法替换所有子模块的 forward"""
    for name, child in module.named_children():
        child_cls_name = type(child).__name__
        # 检查本地模块是否有同名的类
        if hasattr(local_module, child_cls_name):
            local_cls = getattr(local_module, child_cls_name)
            # 替换所有可调用方法（forward, _inference 等）
            for attr_name in dir(local_cls):
                if not attr_name.startswith("_") or attr_name in ("_inference", "_predict_once"):
                    local_attr = getattr(local_cls, attr_name, None)
                    if callable(local_attr) and hasattr(local_attr, "__code__"):
                        try:
                            child.__dict__[attr_name] = types.MethodType(local_attr, child)
                        except:
                            pass
        # 递归处理子模块
        patch_forward_recursive(child, local_module)

# 递归修补所有 DynamicDCNv3Head 相关的模块
for m in model.model.model:
    if type(m).__name__ == "DynamicDCNv3Head":
        # 修补 head 本身的所有方法
        local_cls = DHModule.DynamicDCNv3Head
        for attr_name in dir(local_cls):
            local_attr = getattr(local_cls, attr_name, None)
            if callable(local_attr) and hasattr(local_attr, "__code__"):
                if "/root/" in local_attr.__code__.co_filename or "autodl" in local_attr.__code__.co_filename:
                    continue  # 跳过来自 Linux 的方法
                try:
                    setattr(m, attr_name, types.MethodType(local_attr, m))
                except:
                    pass
        # 再递归修补所有子模块
        patch_forward_recursive(m, DHModule)
# ─────────────────────────────────────────────────────────────────────────────


out_project = Path(r"runs/detect2")
out_name = "val_pred"  # 最终保存到 runs/detect/val_pred/ 下

model.predict(
    source=r"ultralytics/assets/检测1",
    save=True,
    show=False,
    line_width=3,
    visualize=False,
    project=str(out_project),
    name=out_name,
    exist_ok=False,  # 自动递增目录名，不覆盖旧结果
)