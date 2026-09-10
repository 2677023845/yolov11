"""
多层热力图批量生成脚本
一次性对多个网络层生成 Grad-CAM 热力图，方便对比实验。
用法：直接修改底部 get_params() 中的 layers 列表和图片路径，然后运行即可。
"""
import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')
import torch, yaml, cv2, os, shutil
import numpy as np
np.random.seed(0)
import matplotlib.pyplot as plt
from tqdm import trange
from PIL import Image
from ultralytics.nn.tasks import DetectionModel as Model
from ultralytics.utils.torch_utils import intersect_dicts
from ultralytics.utils.ops import xywh2xyxy
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, XGradCAM, HiResCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients


class SafeActivationsAndGradients(ActivationsAndGradients):
    """兼容某些层输出为 dict/list 的 ActivationsAndGradients"""

    @staticmethod
    def _to_tensor(x):
        """将 dict/list/tuple 类型的输出转换为单个 tensor"""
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
        if not hasattr(output, "requires_grad") or not output.requires_grad:
            output = self._to_tensor(output)
            if not hasattr(output, "requires_grad") or not output.requires_grad:
                return

        def _store_grad(grad):
            self.gradients = [grad.cpu().detach()] + self.gradients
        output.register_hook(_store_grad)


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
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
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)


class MultiLayerHeatmap:
    def __init__(self, weight, cfg, device, method, backward_type, conf_threshold, ratio):
        device = torch.device(device)
        ckpt = torch.load(weight)
        # 兼容 model 字段为 None 的情况（部分训练结果只保存了 ema）
        ckpt_model = ckpt.get('model') or ckpt.get('ema')
        model_names = ckpt_model.names
        csd = ckpt_model.float().state_dict()
        model = Model(cfg, ch=3, nc=len(model_names)).to(device)
        csd = intersect_dicts(csd, model.state_dict(), exclude=['anchor'])
        model.load_state_dict(csd, strict=False)
        model.eval()
        print(f'Transferred {len(csd)}/{len(model.state_dict())} items')

        method = eval(method)
        colors = np.random.uniform(0, 255, size=(len(model_names), 3)).astype(np.int32)
        self.__dict__.update(locals())

    def post_process(self, result):
        logits_ = result[:, 4:]
        boxes_ = result[:, :4]
        sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
        return (torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]],
                torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]],
                xywh2xyxy(torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]]).cpu().detach().numpy())

    def draw_detections(self, box, color, name, img):
        xmin, ymin, xmax, ymax = list(map(int, list(box)))
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), tuple(int(x) for x in color), 2)
        cv2.putText(img, str(name), (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    tuple(int(x) for x in color), 2, lineType=cv2.LINE_AA)
        return img

    def _resolve_layer(self, layer_str):
        """通过字符串路径获取模型子模块，例如 'model.model[29].cv3.0' """
        # 去掉开头的 'model.'，因为 self.model 就是 model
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

    def generate_single_layer(self, img, tensor, layer_str, save_dir, draw_box=False):
        """对单个层生成热力图"""
        target_layers = [self._resolve_layer(layer_str)]
        grads = SafeActivationsAndGradients(self.model, target_layers, reshape_transform=None)

        result = grads(tensor)
        # 取第一次激活（多次调用时对应最大尺度/最细粒度，如 P2=160×160）
        activations = grads.activations[0].cpu().detach().numpy()
        act_shape = (activations.shape[-2], activations.shape[-1])

        post_result, pre_post_boxes, post_boxes = self.post_process(result[0])
        generated = 0
        for i in range(int(post_result.size(0) * self.ratio)):
            if float(post_result[i].max()) < self.conf_threshold:
                break

            self.model.zero_grad()
            if self.backward_type == 'class' or self.backward_type == 'all':
                score = post_result[i].max()
                score.backward(retain_graph=True)

            if self.backward_type == 'box' or self.backward_type == 'all':
                for j in range(4):
                    score = pre_post_boxes[i, j]
                    score.backward(retain_graph=True)

            # ── 修复：过滤与激活图尺寸不匹配的梯度，避免多次调用层的形状冲突 ──
            shape_matched = [g for g in grads.gradients
                             if (g.shape[-2], g.shape[-1]) == act_shape]
            if not shape_matched:
                print(f'\n  ⚠ 层 "{layer_str}" 被多次调用（多尺度），无匹配梯度，跳过。\n')
                grads.release()
                return 0

            if self.backward_type == 'class':
                gradients = shape_matched[0]
            elif self.backward_type == 'box':
                gradients = sum(shape_matched[:4])
            else:
                gradients = sum(shape_matched[:5])

            b, k, u, v = gradients.size()
            weights = self.method.get_cam_weights(self.method, None, None, None, activations,
                                                  gradients.detach().numpy())
            weights = weights.reshape((b, k, 1, 1))
            saliency_map = np.sum(weights * activations, axis=1)
            saliency_map = np.squeeze(np.maximum(saliency_map, 0))
            saliency_map = cv2.resize(saliency_map, (tensor.size(3), tensor.size(2)))
            saliency_map_min, saliency_map_max = saliency_map.min(), saliency_map.max()
            if (saliency_map_max - saliency_map_min) == 0:
                continue
            saliency_map = (saliency_map - saliency_map_min) / (saliency_map_max - saliency_map_min)

            cam_image = show_cam_on_image(img.copy(), saliency_map, use_rgb=True)
            if draw_box:
                cam_image = self.draw_detections(
                    post_boxes[i], self.colors[int(post_result[i, :].argmax())],
                    f'{self.model_names[int(post_result[i, :].argmax())]} {float(post_result[i].max()):.2f}',
                    cam_image)
            cam_image = Image.fromarray(cam_image)
            cam_image.save(f'{save_dir}/{i}.png')
            generated += 1

        # 释放钩子
        grads.release()
        return generated

    def __call__(self, img_path, save_root, layers, draw_box=False):
        """
        对多个层批量生成热力图
        Args:
            img_path: 输入图片路径
            save_root: 保存根目录
            layers: 层列表，例如 {'MSDA-P2': 'model.model[20]', ...}
            draw_box: 是否绘制检测框
        """
        # 预处理图片（只做一次）
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"图片不存在: {img_path}")
        img = letterbox(img)[0]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.float32(img) / 255.0
        tensor = torch.from_numpy(np.transpose(img, axes=[2, 0, 1])).unsqueeze(0).to(self.device)

        img_name = os.path.splitext(os.path.basename(img_path))[0]
        total_layers = len(layers)

        print(f"\n{'='*60}")
        print(f"输入图片: {img_path}")
        print(f"待检测层数: {total_layers}")
        print(f"保存目录: {save_root}")
        print(f"{'='*60}\n")

        for idx, (layer_name, layer_str) in enumerate(layers.items(), 1):
            save_dir = os.path.join(save_root, f"{img_name}_{layer_name}")
            if os.path.exists(save_dir):
                shutil.rmtree(save_dir)
            os.makedirs(save_dir, exist_ok=True)

            print(f"[{idx}/{total_layers}] 正在生成: {layer_name} ({layer_str})")
            try:
                count = self.generate_single_layer(img, tensor, layer_str, save_dir, draw_box)
                print(f"         ✅ 完成，生成了 {count} 张热力图 → {save_dir}")
            except Exception as e:
                print(f"         ❌ 失败: {e}")

        print(f"\n{'='*60}")
        print(f"全部完成！结果保存在: {save_root}")
        print(f"{'='*60}\n")

def get_params():
    params = {
        'weight': r'runs/train/yolo11-DynamicDCNv3Head2/weights/best.pt',
        'cfg': r'ultralytics/cfg/models/11/yolo11-P2-DynamicHead-v'
        ''
        '3.yaml',
        'device': 'cuda:0',
        'method': 'GradCAM',       # GradCAMPlusPlus, GradCAM, XGradCAM, HiResCAM
        'backward_type': 'all',    # class, box, all
        'conf_threshold': 0.5,
        'ratio': 0.02,
    }
    return params


def get_layers():
    """
    定义要检测的层，格式: { '自定义名称': 'layer表达式' }
    名称会作为输出文件夹名，方便区分
    """
    layers = {
        # ===== Backbone =====
        'Backbone-SPPF-9':       'model.model[9]',

        # ===== Neck 特征融合 =====
        'Neck-C3k2-P3-16':       'model.model[16]',
        'Neck-C3k2-P2-19':       'model.model[19]',

        # ===== DynamicHead 整体输出 (三种注意力融合结果) =====
        'DyHead-tower-0':        'model.model[29].dyhead_tower.0',
        'DyHead-tower-1':        'model.model[29].dyhead_tower.1',
        'DyHead-tower-2':        'model.model[29].dyhead_tower.2',

        # ===== ① 空间感知注意力 (DCNv3 可变形卷积) =====
        # Conv3x3Norm 包裹 DCNv3，输出保持空间维度，体现可变形采样关注区域
        'Spatial-DCNv3-tower0':  'model.model[29].dyhead_tower.0.DyConv.1',
        'Spatial-DCNv3-tower1':  'model.model[29].dyhead_tower.1.DyConv.1',
        'Spatial-DCNv3-tower2':  'model.model[29].dyhead_tower.2.DyConv.1',

        # ② 尺度感知注意力 (AttnConv) 因 GAP 输出 1×1 无法生成 Grad-CAM
        # 其效果已融合在 DyHead-tower 整体输出中

        # ===== ③ 任务感知注意力 (DYReLU 动态激活) =====
        # 通过全局信息动态调节每个通道的激活参数
        'Task-DYReLU-tower0':    'model.model[29].dyhead_tower.0.relu',
        'Task-DYReLU-tower1':    'model.model[29].dyhead_tower.1.relu',
        'Task-DYReLU-tower2':    'model.model[29].dyhead_tower.2.relu',

        # ===== 分类分支 =====
        'DyHead-cls-P2':         'model.model[29].cv3.0',
        'DyHead-cls-P3':         'model.model[29].cv3.1',
        'DyHead-cls-P4':         'model.model[29].cv3.2',

        # ===== 回归分支 =====
        'DyHead-reg-P2':         'model.model[29].cv2.0',
        'DyHead-reg-P3':         'model.model[29].cv2.1',
        'DyHead-reg-P4':         'model.model[29].cv2.2',
    }
    return layers


if __name__ == '__main__':
    # ===== 配置区域 =====
    img_path = r'ultralytics/assets/headsmap/00235.jpg'  # 输入图片
    save_root = 'result_multi'                                # 输出根目录
    draw_box = False                                          # 是否画检测框

    # 如果只想测部分层，注释掉不需要的即可
    # 也可以自定义: layers = {'我的层': 'model.model[16]'}
    layers = get_layers()

    # ===== 运行 =====
    model = MultiLayerHeatmap(**get_params())
    model(img_path, save_root, layers, draw_box)
