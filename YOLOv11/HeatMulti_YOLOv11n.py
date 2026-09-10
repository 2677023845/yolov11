"""
热力图可视化 —— 基线对比：YOLOv11n 标准模型
==============================================
用于论文对比实验。与改进版（MSDA+DyHead）使用同一张图、相同热力图算法，
从而直观展示改进前后各层特征的差异。

模型配置:
  weight : runs/train/YOLOv11n/weights/best.pt
  cfg    : ultralytics/cfg/models/11/yolo11.yaml

层号对应关系 (共 24 层，0-23):
  ┌────────────────────────────────────────────────────────────────┐
  │ Backbone (0-10)                                                │
  │   0-8  : Conv × N + C3k2 × N                                  │
  │   9    : SPPF   ← 空间金字塔池化                              │
  │   10   : C2PSA  ← 全局注意力增强                              │
  ├────────────────────────────────────────────────────────────────┤
  │ Neck FPN 上采样分支 (11-16)                                    │
  │   11-13: Upsample → Concat → C3k2  (P4/16)                    │
  │   14-16: Upsample → Concat → C3k2  (P3/8-small)               │
  ├────────────────────────────────────────────────────────────────┤
  │ Neck PAN 下采样分支 (17-22)                                    │
  │   17-19: Conv    → Concat → C3k2  (P4/16-medium)              │
  │   20-22: Conv    → Concat → C3k2  (P5/32-large)               │
  ├────────────────────────────────────────────────────────────────┤
  │ 标准检测头 Detect (23)  — P3/P4/P5 三尺度输出                 │
  │   .cv3.{0,1,2} : 分类分支 P3/P4/P5                            │
  │   .cv2.{0,1,2} : 回归分支 P3/P4/P5                            │
  └────────────────────────────────────────────────────────────────┘

与改进版的层对应关系（用于论文对比）:
  ┌───────────────────────────┬───────────────────────────────────┐
  │       YOLOv11n (基线)     │  MSDA+DyHead (改进)               │
  ├───────────────────────────┼───────────────────────────────────┤
  │ Backbone-SPPF-9           │ Backbone-SPPF-9 (相同)             │
  │ Neck-FPN-P3-16            │ Neck-FPN-C3k2-P2-19 / MSDA-P2-20  │
  │ Neck-PAN-P4-19            │ MSDA-P3-24                        │
  │ Neck-PAN-P5-22            │ MSDA-P4-28                        │
  │ Head-cls-P3/P4/P5         │ DyHead-cls-P2/P3/P4               │
  │ Head-reg-P3/P4/P5         │ DyHead-reg-P2/P3/P4               │
  └───────────────────────────┴───────────────────────────────────┘

使用方法:
  1. 修改 get_params() 中的 weight/device/conf_threshold 等参数
  2. 修改 if __name__ == '__main__' 中的 img_path（与改进版使用同一张图）
  3. 运行: python HeatMulti_YOLOv11n.py
"""

import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

import os
import shutil
import cv2
import numpy as np
import torch
from PIL import Image

from ultralytics.nn.tasks import DetectionModel as Model
from ultralytics.utils.torch_utils import intersect_dicts
from ultralytics.utils.ops import xywh2xyxy
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, XGradCAM, HiResCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients

np.random.seed(0)


# ──────────────────────────────────────────────────────────────────────────────
# 兼容层输出为 dict / list 的 ActivationsAndGradients
# ──────────────────────────────────────────────────────────────────────────────
class SafeActivationsAndGradients(ActivationsAndGradients):
    """兼容标准 Detect 头和自定义层的梯度钩子"""

    @staticmethod
    def _to_tensor(x):
        if isinstance(x, torch.Tensor):
            return x
        if isinstance(x, dict):
            for v in x.values():
                if isinstance(v, torch.Tensor):
                    return v
        if isinstance(x, (list, tuple)):
            for v in x:
                if isinstance(v, torch.Tensor):
                    return v
        return x

    def save_activation(self, module, input, output):
        activation = self._to_tensor(output)
        self.activations.append(activation.cpu().detach())

    def save_gradient(self, module, input, output):
        out = self._to_tensor(output)
        if not hasattr(out, 'requires_grad') or not out.requires_grad:
            return
        def _store_grad(grad):
            self.gradients = [grad.cpu().detach()] + self.gradients
        out.register_hook(_store_grad)


# ──────────────────────────────────────────────────────────────────────────────
# 图像预处理
# ──────────────────────────────────────────────────────────────────────────────
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114),
              auto=True, scaleFill=False, scaleup=True, stride=32):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right,
                            cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)


# ──────────────────────────────────────────────────────────────────────────────
# 多层热力图生成器
# ──────────────────────────────────────────────────────────────────────────────
class MultiLayerHeatmap:
    def __init__(self, weight, cfg, device, method, backward_type,
                 conf_threshold, ratio):
        device = torch.device(device)
        ckpt = torch.load(weight, map_location='cpu')
        ckpt_model = ckpt.get('model') or ckpt.get('ema')
        model_names = ckpt_model.names
        csd = ckpt_model.float().state_dict()

        model = Model(cfg, ch=3, nc=len(model_names)).to(device)
        csd = intersect_dicts(csd, model.state_dict(), exclude=['anchor'])
        model.load_state_dict(csd, strict=False)
        model.eval()
        print(f'[模型加载] 成功迁移 {len(csd)}/{len(model.state_dict())} 个参数')

        method_fn = eval(method)
        colors = np.random.uniform(0, 255, size=(len(model_names), 3)).astype(np.int32)
        self.__dict__.update(locals())

    def post_process(self, result):
        logits_ = result[:, 4:]
        boxes_  = result[:, :4]
        _, indices = torch.sort(logits_.max(1)[0], descending=True)
        return (
            torch.transpose(logits_[0], 0, 1)[indices[0]],
            torch.transpose(boxes_[0],  0, 1)[indices[0]],
            xywh2xyxy(torch.transpose(boxes_[0], 0, 1)[indices[0]]).cpu().detach().numpy()
        )

    def _resolve_layer(self, layer_str: str):
        path = layer_str
        if path.startswith('model.'):
            path = path[len('model.'):]
        obj = self.model
        for part in path.replace('[', '.').replace(']', '').split('.'):
            if part == '':
                continue
            if part.isdigit():
                obj = obj[int(part)]
            else:
                obj = getattr(obj, part)
        return obj

    def generate_single_layer(self, img, tensor, layer_str, save_dir,
                               draw_box=False):
        target_layers = [self._resolve_layer(layer_str)]
        grads = SafeActivationsAndGradients(self.model, target_layers,
                                            reshape_transform=None)
        result = grads(tensor)
        # 取第一次激活（DyConv子层被多次调用时对应最大尺度/最细粒度，如 P2=160×160）
        activations = grads.activations[0].cpu().detach().numpy()
        act_shape = (activations.shape[-2], activations.shape[-1])

        post_result, pre_post_boxes, post_boxes = self.post_process(result[0])
        generated = 0
        for i in range(int(post_result.size(0) * self.ratio)):
            if float(post_result[i].max()) < self.conf_threshold:
                break

            self.model.zero_grad()
            if self.backward_type in ('class', 'all'):
                post_result[i].max().backward(retain_graph=True)
            if self.backward_type in ('box', 'all'):
                for j in range(4):
                    pre_post_boxes[i, j].backward(retain_graph=True)

            # ── 修复：多次调用层的梯度尺寸可能不一致，只保留匹配激活尺寸的梯度 ──
            shape_matched = [g for g in grads.gradients
                             if (g.shape[-2], g.shape[-1]) == act_shape]
            if not shape_matched:
                print(f'\n  ⚠ 层 "{layer_str}" 被多次调用（多尺度）：'
                      f'激活尺寸 {act_shape} 在梯度列表 '
                      f'{list({(g.shape[-2],g.shape[-1]) for g in grads.gradients})} '
                      f'中无匹配项，跳过。建议改用上级整体层。\n')
                grads.release()
                return 0

            if self.backward_type == 'class':
                gradients = shape_matched[0]
            elif self.backward_type == 'box':
                gradients = sum(shape_matched[:4])
            else:
                gradients = sum(shape_matched[:5])

            b, k, u, v = gradients.size()
            weights = self.method_fn.get_cam_weights(
                self.method_fn, None, None, None,
                activations, gradients.detach().numpy())
            weights = weights.reshape((b, k, 1, 1))
            saliency_map = np.sum(weights * activations, axis=1)
            saliency_map = np.squeeze(np.maximum(saliency_map, 0))
            saliency_map = cv2.resize(saliency_map,
                                      (tensor.size(3), tensor.size(2)))
            s_min, s_max = saliency_map.min(), saliency_map.max()
            if (s_max - s_min) == 0:
                continue
            saliency_map = (saliency_map - s_min) / (s_max - s_min)

            cam_image = show_cam_on_image(img.copy(), saliency_map,
                                          use_rgb=True)
            if draw_box:
                xmin, ymin, xmax, ymax = list(map(int, post_boxes[i]))
                cls_id = int(post_result[i, :].argmax())
                conf   = float(post_result[i].max())
                color  = tuple(int(c) for c in self.colors[cls_id])
                cv2.rectangle(cam_image, (xmin, ymin), (xmax, ymax), color, 2)
                cv2.putText(cam_image,
                            f'{self.model_names[cls_id]} {conf:.2f}',
                            (xmin, ymin - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
                            lineType=cv2.LINE_AA)

            Image.fromarray(cam_image).save(f'{save_dir}/{i}.png')
            generated += 1

        grads.release()
        return generated

    def __call__(self, img_path: str, save_root: str,
                 layers: dict, draw_box: bool = False):
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f'图片不存在: {img_path}')
        img = letterbox(img)[0]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.float32(img) / 255.0
        tensor = torch.from_numpy(
            np.transpose(img, axes=[2, 0, 1])).unsqueeze(0).to(self.device)

        img_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"\n{'═'*65}")
        print(f"  模型 : YOLOv11n  (基线对比)")
        print(f"  图片 : {img_path}")
        print(f"  层数 : {len(layers)}")
        print(f"  保存 : {save_root}")
        print(f"{'═'*65}\n")

        for idx, (layer_name, layer_str) in enumerate(layers.items(), 1):
            save_dir = os.path.join(save_root, f'{img_name}_{layer_name}')
            if os.path.exists(save_dir):
                shutil.rmtree(save_dir)
            os.makedirs(save_dir, exist_ok=True)

            print(f'[{idx:02d}/{len(layers)}]  {layer_name:<35s}  ({layer_str})')
            try:
                count = self.generate_single_layer(
                    img, tensor, layer_str, save_dir, draw_box)
                print(f'           ✅ 生成 {count} 张 → {save_dir}')
            except Exception as e:
                print(f'           ❌ 失败: {e}')

        print(f"\n{'═'*65}")
        print(f"  全部完成！结果目录: {save_root}")
        print(f"{'═'*65}\n")


# ──────────────────────────────────────────────────────────────────────────────
# 参数配置
# ──────────────────────────────────────────────────────────────────────────────
def get_params():
    """
    YOLOv11n 基线模型参数。
    注意：weight 建议使用自己数据集上训练的权重（而非 COCO 预训练）以保证对比公平。
    如使用 COCO 预训练权重 yolo11n.pt，conf_threshold 可调高到 0.5。
    """
    return {
        'weight'         : r'runs/train/YOLOv11n/weights/best.pt',
        'cfg'            : r'ultralytics/cfg/models/11/yolo11.yaml',
        'device'         : 'cuda:0',
        'method'         : 'GradCAM',   # 与改进版保持一致，便于对比
        'backward_type'  : 'all',
        'conf_threshold' : 0.3,         # 与改进版保持一致
        'ratio'          : 0.02,
    }


def get_layers():
    """
    YOLOv11n 标准架构各层定义。
    与 HeatMulti_MSDA_DCNv3.py 的层名保持对应，方便并排对比。
    """
    return {
        # ══════════════════════════════════════════════
        # Backbone — 与改进版完全相同，用于验证骨干网络
        # ══════════════════════════════════════════════
        'Backbone-SPPF-9'           : 'model.model[9]',
        'Backbone-C2PSA-10'         : 'model.model[10]',

        # ══════════════════════════════════════════════
        # Neck FPN 上采样分支（对应改进版 FPN 输出特征）
        # ══════════════════════════════════════════════
        'Neck-FPN-C3k2-P4-13'       : 'model.model[13]',   # P4/16 FPN 融合
        'Neck-FPN-C3k2-P3-16'       : 'model.model[16]',   # P3/8  FPN 末端
                                                            # ↑ 对应改进版 MSDA-P3-24 同尺度

        # ══════════════════════════════════════════════
        # Neck PAN 下采样分支（对应改进版 MSDA 输入/输出位置）
        # ══════════════════════════════════════════════
        'Neck-PAN-C3k2-P4-19'       : 'model.model[19]',   # P4/16 PAN 输出
                                                            # ↑ 对应改进版 MSDA-P4-28 同尺度
        'Neck-PAN-C3k2-P5-22'       : 'model.model[22]',   # P5/32 PAN 输出（改进版无 P5）

        # ══════════════════════════════════════════════
        # 标准 Detect 检测头 — P3/P4/P5 三尺度
        # （对应改进版 DyHead-cls/reg-P2/P3/P4）
        # ══════════════════════════════════════════════
        # 分类分支（类别置信度热力图）
        'Head-cls-P3'               : 'model.model[23].cv3.0',
        'Head-cls-P4'               : 'model.model[23].cv3.1',
        'Head-cls-P5'               : 'model.model[23].cv3.2',

        # 回归分支（边界框定位热力图）
        'Head-reg-P3'               : 'model.model[23].cv2.0',
        'Head-reg-P4'               : 'model.model[23].cv2.1',
        'Head-reg-P5'               : 'model.model[23].cv2.2',
    }


# ──────────────────────────────────────────────────────────────────────────────
# 主程序
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # ── 配置区域（img_path 必须与改进版脚本保持一致！）────────────────────
    img_path  = r'ultralytics/assets/heatsmap/00235.jpg'   # ⚠ 与改进版使用同一张图
    save_root = 'result_multi_YOLOv11n'                    # 结果保存根目录
    draw_box  = False

    layers = get_layers()

    # ── 运行 ───────────────────────────────────────────────────────────────
    model = MultiLayerHeatmap(**get_params())
    model(img_path, save_root, layers, draw_box)
