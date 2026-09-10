"""
热力图可视化 —— 消融对比：仅 DynamicDCNv3Head（无 MSDA）
============================================================
用于消融实验，单独验证 DynamicDCNv3Head 检测头改进的效果。
去掉 MSDA 后，Neck 特征直接送入 DyHead，可以对比：
  ① MSDA 对 Neck 特征的增强程度（与 HeatMulti_MSDA_DCNv3.py 同层对比）
  ② DyHead 三重注意力机制（空间/尺度/任务）在无 MSDA 时的激活图

模型配置:
  weight : runs/train/yolo11-DynamicDCNv3Head2/weights/best.pt
  cfg    : ultralytics/cfg/models/11/yolo11-P2-DynamicHead-v3.yaml

层号对应关系 (共 30 层，0-29):
  ┌────────────────────────────────────────────────────────────────┐
  │ Backbone (0-10)                                                │
  │   9    : SPPF   ← 空间金字塔池化                              │
  │   10   : C2PSA  ← 全局注意力增强                              │
  ├────────────────────────────────────────────────────────────────┤
  │ Neck FPN 上采样分支 (11-19)                                    │
  │   11-13: Upsample → Concat → C3k2  (P4/16)                    │
  │   14-16: Upsample → Concat → C3k2  (P3/8-small)               │
  │   17-19: Upsample → Concat → C3k2  (P2/4-xsmall)              │
  ├────────────────────────────────────────────────────────────────┤
  │ Neck PAN 下采样分支 (20-28) — 无 MSDA                         │
  │   20-22: Conv    → Concat → C3k2  (P3/8)                      │
  │   23-25: Conv    → Concat → C3k2  (P4/16)                     │
  │   26-28: Conv    → Concat → C3k2  (P5/32)                     │
  ├────────────────────────────────────────────────────────────────┤
  │ ★ DynamicDCNv3Head 检测头 (29) — P2/P3/P4/P5 四尺度          │
  │   [in: P2(19), P3(22), P4(25), P5(28)]                        │
  │   .dyhead_tower.{0,1,2}   : 三层跨尺度融合塔                  │
  │     .DyConv.1             : DCNv3 空间感知注意力               │
  │     .relu                 : DYReLU 任务感知注意力              │
  │   .cv3.{0,1,2,3}          : 分类分支 P2/P3/P4/P5              │
  │   .cv2.{0,1,2,3}          : 回归分支 P2/P3/P4/P5              │
  └────────────────────────────────────────────────────────────────┘

消融对比建议（同一张图）:
  本脚本 (DyHead only)  vs  HeatMulti_MSDA_DCNv3.py (MSDA + DyHead)
    ● Neck-P2-C3k2-19  vs  MSDA-P2-20   → 直观看出 MSDA 的注意力增强效果
    ● Neck-P3-C3k2-22  vs  MSDA-P3-24
    ● Neck-P4-C3k2-25  vs  MSDA-P4-28
    ● DyHead-tower / DCNv3 / DYReLU      → 检测头改进在两种 Neck 特征下的差异

使用方法:
  1. 修改 get_params() 中的参数
  2. 修改 img_path 与另外两个脚本保持一致
  3. 运行: python HeatMulti_DyHeadV3.py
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
    """支持 dict/list/tuple 输出层的梯度钩子（DyHead 中部分子模块输出非 Tensor）"""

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
        # best.pt 中 model 字段可能为 None，实际权重在 ema 中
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
                      f'中无匹配项，跳过。建议改用上级 dyhead_tower.X 整体层。\n')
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
        print(f"  模型 : DynamicDCNv3Head only  (消融-无MSDA)")
        print(f"  图片 : {img_path}")
        print(f"  层数 : {len(layers)}")
        print(f"  保存 : {save_root}")
        print(f"{'═'*65}\n")

        for idx, (layer_name, layer_str) in enumerate(layers.items(), 1):
            save_dir = os.path.join(save_root, f'{img_name}_{layer_name}')
            if os.path.exists(save_dir):
                shutil.rmtree(save_dir)
            os.makedirs(save_dir, exist_ok=True)

            tag = '★' if any(k in layer_name for k in
                              ('DyHead', 'tower', 'DCNv3', 'DYReLU',
                               'Spatial', 'Task')) else ' '
            print(f'[{idx:02d}/{len(layers)}] {tag} {layer_name:<35s}  ({layer_str})')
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
    DyHeadV3-only 消融版参数。
    与 MSDA+DyHead 版相比，仅替换 weight 和 cfg，其余参数保持一致。
    """
    return {
        'weight'         : r'runs/train/yolo11-DynamicDCNv3Head2/weights/best.pt',
        'cfg'            : r'ultralytics/cfg/models/11/yolo11-P2-DynamicHead-v3.yaml',
        'device'         : 'cuda:0',
        'method'         : 'GradCAM',
        'backward_type'  : 'all',
        'conf_threshold' : 0.3,
        'ratio'          : 0.02,
    }


def get_layers():
    """
    DyHeadV3-only 模型各层定义（P2/P3/P4/P5 四尺度，无 MSDA）。
    重点：Neck C3k2 输出（无 MSDA 处理）+ DyHead 各注意力子层。
    """
    return {
        # ══════════════════════════════════════════════
        # Backbone — 参照基准
        # ══════════════════════════════════════════════
        'Backbone-SPPF-9'           : 'model.model[9]',
        'Backbone-C2PSA-10'         : 'model.model[10]',

        # ══════════════════════════════════════════════
        # Neck 特征 — 直接送入 DyHead（无 MSDA 加持）
        # 与 HeatMulti_MSDA_DCNv3.py 的 MSDA 前对照层 + MSDA 输出层对比
        # ══════════════════════════════════════════════
        'Neck-P2-C3k2-19'           : 'model.model[19]',   # → DyHead P2 输入
                                                            # 对比: MSDA-P2-20
        'Neck-P3-C3k2-22'           : 'model.model[22]',   # → DyHead P3 输入
                                                            # 对比: MSDA-P3-24
        'Neck-P4-C3k2-25'           : 'model.model[25]',   # → DyHead P4 输入
                                                            # 对比: MSDA-P4-28
        'Neck-P5-C3k2-28'           : 'model.model[28]',   # → DyHead P5 输入（改进版无此尺度）

        # ══════════════════════════════════════════════
        # ★ DynamicDCNv3Head — 三层跨尺度融合塔整体输出
        # ══════════════════════════════════════════════
        'DyHead-tower-0'            : 'model.model[29].dyhead_tower.0',
        'DyHead-tower-1'            : 'model.model[29].dyhead_tower.1',
        'DyHead-tower-2'            : 'model.model[29].dyhead_tower.2',

        # ★ 空间感知注意力 —— DCNv3 可变形卷积
        #   观察目的：可变形采样核能否在无 MSDA 加持下仍聚焦目标区域
        'Spatial-DCNv3-tower0'      : 'model.model[29].dyhead_tower.0.DyConv.1',
        'Spatial-DCNv3-tower1'      : 'model.model[29].dyhead_tower.1.DyConv.1',
        'Spatial-DCNv3-tower2'      : 'model.model[29].dyhead_tower.2.DyConv.1',

        # ★ 任务感知注意力 —— DYReLU 动态激活
        #   观察目的：动态激活函数在不同特征输入下的通道激活差异
        'Task-DYReLU-tower0'        : 'model.model[29].dyhead_tower.0.relu',
        'Task-DYReLU-tower1'        : 'model.model[29].dyhead_tower.1.relu',
        'Task-DYReLU-tower2'        : 'model.model[29].dyhead_tower.2.relu',

        # ══════════════════════════════════════════════
        # 分类 / 回归 分支 — P2/P3/P4/P5 四尺度
        # ══════════════════════════════════════════════
        # 分类分支
        'DyHead-cls-P2'             : 'model.model[29].cv3.0',
        'DyHead-cls-P3'             : 'model.model[29].cv3.1',
        'DyHead-cls-P4'             : 'model.model[29].cv3.2',
        'DyHead-cls-P5'             : 'model.model[29].cv3.3',

        # 回归分支
        'DyHead-reg-P2'             : 'model.model[29].cv2.0',
        'DyHead-reg-P3'             : 'model.model[29].cv2.1',
        'DyHead-reg-P4'             : 'model.model[29].cv2.2',
        'DyHead-reg-P5'             : 'model.model[29].cv2.3',
    }


# ──────────────────────────────────────────────────────────────────────────────
# 主程序
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # ── 配置区域 ───────────────────────────────────────────────────────────
    img_path  = r'ultralytics/assets/heatsmap/00235.jpg'   # ⚠ 与其他两个脚本使用同一张图
    save_root = 'result_multi_DyHeadV3'                    # 结果保存根目录
    draw_box  = False

    layers = get_layers()

    # ── 运行 ───────────────────────────────────────────────────────────────
    model = MultiLayerHeatmap(**get_params())
    model(img_path, save_root, layers, draw_box)
