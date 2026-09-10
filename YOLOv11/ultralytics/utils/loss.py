# Ultralytics YOLO 🚀, AGPL-3.0 license

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.metrics import OKS_SIGMA
from ultralytics.utils.ops import crop_mask, xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import RotatedTaskAlignedAssigner, TaskAlignedAssigner, dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import autocast

from .metrics import bbox_iou, probiou
from .tal import bbox2dist


class VarifocalLoss(nn.Module):
    """
    Varifocal Loss（可变焦点损失）
    论文: https://arxiv.org/abs/2008.13367
    特点：使用自适应权重，兼顾正负样本，提升检测精度
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(pred_score, gt_score, label, alpha=0.75, gamma=2.0):
        """
        前向传播计算 Varifocal Loss
        Args:
            pred_score: 预测得分 (sigmoid 前)
            gt_score: 真实得分（通常为 IoU 或 1/0）
            label: 真实标签（0/1）
            alpha: 正样本权重因子
            gamma: 调节难易样本的指数
        """
        # 计算自适应权重：正样本用 gt_score，负样本用预测值调节
        weight = alpha * pred_score.sigmoid().pow(gamma) * (1 - label) + gt_score * label

        # 关闭自动混合精度，保证数值稳定性
        with autocast(enabled=False):
            loss = (
                (F.binary_cross_entropy_with_logits(pred_score.float(), gt_score.float(), reduction="none") * weight)
                .mean(1)          # 对每个样本取平均
                .sum()            # 累加所有样本损失
            )
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss（焦点损失）
    用于解决正负样本极度不平衡问题，聚焦于难分类样本
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(pred, label, gamma=1.5, alpha=0.25):
        """
        前向传播计算 Focal Loss
        Args:
            pred: 预测 logits
            label: 真实标签（0/1）
            gamma: 调节聚焦程度
            alpha: 正负样本平衡因子
        """
        # 二分类交叉熵损失（不降维）
        loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")

        # 计算预测概率
        pred_prob = pred.sigmoid()
        # p_t: 正确类别的预测概率
        p_t = label * pred_prob + (1 - label) * (1 - pred_prob)

        # 调制因子 (1 - p_t)^gamma，降低易分样本的损失贡献
        modulating_factor = (1.0 - p_t) ** gamma
        loss *= modulating_factor

        # 加入 alpha 平衡因子
        if alpha > 0:
            alpha_factor = label * alpha + (1 - label) * (1 - alpha)
            loss *= alpha_factor

        # 对每个样本取平均并求和
        return loss.mean(1).sum()


class DFLoss(nn.Module):
    """
    Distribution Focal Loss（分布焦点损失）
    论文: https://ieeexplore.ieee.org/document/9792391
    用于边界框回归中的分布预测，提升定位精度
    """

    def __init__(self, reg_max=16) -> None:
        """
        Args:
            reg_max: 回归分布的最大索引（通常为 16）
        """
        super().__init__()
        self.reg_max = reg_max

    def __call__(self, pred_dist, target):
        """
        计算 DFL 损失
        Args:
            pred_dist: 预测分布 (shape: [N, reg_max])
            target: 目标值（连续值，范围 [0, reg_max-1]）
        """
        # 将目标限制在有效范围内
        target = target.clamp_(0, self.reg_max - 1 - 0.01)

        tl = target.long()        # 左侧整数索引
        tr = tl + 1               # 右侧整数索引
        wl = tr - target          # 左侧权重
        wr = 1 - wl               # 右侧权重

        # 分别计算左右两侧的交叉熵损失，并加权求和
        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


class BboxLoss(nn.Module):
    """
    边界框损失类
    包含 IoU 损失（支持 CIoU、FocalIoU 等）和 DFL 损失
    """

    def __init__(self, reg_max=16, total_epochs=150):
        super().__init__()
        # 如果 reg_max > 1，则使用 DFL 损失
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        # 尺寸相对质量 + 退火调度（md 第二、三步）
        self.srq_c = 3.0                         # 定位误差常数 c（图像像素），建议 2–4
        self.srq_eps = 1e-3                      # q_rel 下界，避免 0^负数 爆炸
        self.srq_gamma = 1.5                     # 聚焦强度 γ∈[1,2]
        self.srq_total_epochs = max(int(total_epochs), 1)  # T，与 train 的 epochs 对齐

    def _size_relative_quality(self, pred_xyxy, target_xyxy, stride_fg, eps=1e-7):
        """
        尺寸相对质量 q_rel（horizon-2026-06-30-zh.md 第二步）。

        几何含义：边长 L=√A 的框，若存在不可消除的 c 像素定位误差（特征网格量化 + 标注抖动），
        IoU 的可达上限约为 exp(-c/L)。用「实际 IoU / 该上限」衡量相对完成度，
        使 8×8 小框 IoU=0.6 与 100×100 大框 IoU=0.9 处于同一完成度尺度。

        Args:
            pred_xyxy: 前景预测框，特征图尺度 xyxy，(N, 4)
            target_xyxy: 前景 GT 框，特征图尺度 xyxy，(N, 4)
            stride_fg: 每个前景锚点对应的步长，(N, 1)，用于还原图像像素面积
        Returns:
            q_rel: 已 detach、已 clamp 到 [srq_eps, 1]，形状 (N, 1)，不回传梯度
        """
        # 相对质量只用标准 IoU，不用 C-MPDIoU 相似度（后者含角点惩罚，会扭曲「完成度」）
        iou_raw = bbox_iou(pred_xyxy, target_xyxy, xywh=False).detach()

        # 面积必须回到图像像素：BboxLoss 里的框已经除过 stride，直接用会把 c=3px 算错
        # A_img = (w_feat * stride) * (h_feat * stride)
        w_img = (target_xyxy[:, 2:3] - target_xyxy[:, 0:1]).clamp(min=eps) * stride_fg
        h_img = (target_xyxy[:, 3:4] - target_xyxy[:, 1:2]).clamp(min=eps) * stride_fg
        area_gt = w_img * h_img

        # 该尺寸的 IoU 可达上限 q̄(A) = exp(-c / √A)
        q_bar = torch.exp(-self.srq_c / (area_gt.sqrt() + eps))
        # q_rel = min(1, IoU / q̄)，卡到 [eps, 1]；整项 detach：只作权重，梯度只走 L_base
        q_rel = (iou_raw / (q_bar + eps)).clamp(self.srq_eps, 1.0).detach()
        return q_rel

    def _annealed_quality_weight(self, q_rel, epoch):
        """
        退火质量权重 w = (q_rel)^{γ s(t)}（horizon-2026-06-30-zh.md 第三步）。

        s(t) = -cos(π t / T)，t 为 1-based epoch（trainer 传入 0-based，这里 +1），T 为总轮数。
          epoch=0   → t=1   → s≈-1 → w=(q_rel)^{-γ}：差框（低 q_rel）权重大
          训练中点 → s≈ 0 → w=1：不偏置
          最后一轮 → t=T   → s= +1 → w=(q_rel)^{+γ}：相对完成度高的框权重大

        Returns:
            w: 形状与 q_rel 相同，已 detach
        """
        t = float(epoch) + 1.0
        t = min(max(t, 1.0), float(self.srq_total_epochs))  # 夹到 [1, T]
        s_t = -math.cos(math.pi * t / float(self.srq_total_epochs))  # -1 → +1
        # q_rel∈[eps,1]，γs∈[-γ,+γ]，幂次有限，不会 inf
        return q_rel.pow(self.srq_gamma * s_t)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, epoch, stride_tensor=None):
        """
        Args:
            pred_dist: 预测分布
            pred_bboxes: 解码后的预测框（特征图尺度 xyxy）
            anchor_points: 锚点
            target_bboxes: 目标框（特征图尺度 xyxy）
            target_scores: 目标得分
            target_scores_sum: 目标得分总和（DFL / 分类损失用）
            fg_mask: 前景掩码
            epoch: 当前训练轮次（trainer 为 0-based：0 … T-1）
            stride_tensor: 每个锚点的 stride，(A, 1)；传入后启用 SRQ-MPD 加权
        """
        # TAL 分配器给出的逐样本权重（正样本对齐得分）
        tal_weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        pb = pred_bboxes[fg_mask]
        tb = target_bboxes[fg_mask]

        # ------------------------------------------------------------------------------------------------
        # 【几何项】UIoU 接口 → C-MPDIoU（metrics.py）：L_base = 1 - 返回值
        # ------------------------------------------------------------------------------------------------
        iou = bbox_iou(pb, tb, epoch=epoch, xywh=False, UIoU=True)

        # ------------------------------------------------------------------------------------------------
        # 【第二步 + 第三步】q_rel 尺寸相对质量，再经 s(t) 退火：
        #   w = (q_rel)^{γ s(t)}
        #   L = Σ TAL·w·L_base / (Σ TAL·w + ε)
        # TAL 是 YOLO 分配器原有权重，md 公式本身只有 w；二者相乘做 YOLO 接入。
        # DFL 仍只用 TAL，不参与退火。
        # ------------------------------------------------------------------------------------------------
        box_weight = tal_weight
        box_denom = target_scores_sum
        if stride_tensor is not None:
            stride_fg = stride_tensor.squeeze(-1).unsqueeze(0).expand(fg_mask.shape)[fg_mask].unsqueeze(-1)
            q_rel = self._size_relative_quality(pb, tb, stride_fg)
            w_srq = self._annealed_quality_weight(q_rel, epoch)
            box_weight = tal_weight * w_srq
            box_denom = box_weight.sum().clamp(min=self.srq_eps)

        # 根据返回值类型分流：Focal 模式返回元组 (相似度, 聚焦权重)，普通模式返回单个张量
        if type(iou) is tuple:
            if len(iou) == 2:
                # Focal 模式: (1-聚焦权重.detach) × (1-相似度) × 权重
                loss_iou = ((1 - iou[1].detach().squeeze()) * (1 - iou[0].squeeze()) * box_weight).sum() / box_denom
            else:
                # 其他自定义 IoU 变体（三元组形式）
                loss_iou = (iou[0] * iou[1] * box_weight).sum() / box_denom
        else:
            # 【当前走这里】L = Σ L_base × TAL × (q_rel)^{γs} / Σ(TAL × (q_rel)^{γs})
            loss_iou = ((1.0 - iou) * box_weight).sum() / box_denom

        # DFL 损失仍用原始 TAL 权重，不受尺寸相对质量 / 退火影响
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * tal_weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class RotatedBboxLoss(BboxLoss):
    """
    旋转边界框损失（用于 OBB 任务）
    继承自 BboxLoss，但使用 probiou 计算旋转 IoU
    """

    def __init__(self, reg_max):
        super().__init__(reg_max)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        # 使用旋转 IoU（probiou）
        iou = probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL 损失（将旋转框转换为水平框用于分布预测）
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, xywh2xyxy(target_bboxes[..., :4]), self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class KeypointLoss(nn.Module):
    """
    关键点损失（用于姿态估计）
    使用 OKS（Object Keypoint Similarity）风格的距离损失
    """

    def __init__(self, sigmas) -> None:
        super().__init__()
        self.sigmas = sigmas  # 每个关键点的标准差

    def forward(self, pred_kpts, gt_kpts, kpt_mask, area):
        """
        Args:
            pred_kpts: 预测关键点 [x, y]
            gt_kpts: 真实关键点
            kpt_mask: 关键点可见性掩码
            area: 目标面积
        """
        # 计算欧氏距离平方
        d = (pred_kpts[..., 0] - gt_kpts[..., 0]).pow(2) + (pred_kpts[..., 1] - gt_kpts[..., 1]).pow(2)

        # 每个关键点的损失因子（平衡可见关键点数量差异）
        kpt_loss_factor = kpt_mask.shape[1] / (torch.sum(kpt_mask != 0, dim=1) + 1e-9)

        # OKS 风格的距离计算
        e = d / ((2 * self.sigmas).pow(2) * (area + 1e-9) * 2)

        # 最终损失 = 平均 (1 - exp(-e)) * mask * 因子
        return (kpt_loss_factor.view(-1, 1) * ((1 - torch.exp(-e)) * kpt_mask)).mean()


class v8DetectionLoss:
    """
    YOLOv8 检测损失主类
    整合分类损失、边界框损失、DFL 损失
    """

    def __init__(self, model, tal_topk=10):
        """
        Args:
            model: YOLO 模型
            tal_topk: Task-Aligned Assigner 的 top-k 值
        """
        device = next(model.parameters()).device
        h = model.args
        if isinstance(h, dict):
            total_epochs = h.get("epochs", 150)
        else:
            total_epochs = getattr(h, "epochs", 150)

        m = model.model[-1]  # Detect 模块
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.hyp = h
        self.stride = m.stride
        self.nc = m.nc
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.device = device

        self.use_dfl = m.reg_max > 1

        # Task-Aligned 分配器
        self.assigner = TaskAlignedAssigner(topk=tal_topk, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = BboxLoss(m.reg_max, total_epochs=total_epochs).to(device)

        # 用于解码分布的投影矩阵
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """
        预处理目标标签，对齐到 batch 维度
        """
        nl, ne = targets.shape
        if nl == 0:
            out = torch.zeros(batch_size, 0, ne - 1, device=self.device)
        else:
            i = targets[:, 0]  # 图像索引
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), ne - 1, device=self.device)
            for j in range(batch_size):
                matches = i == j
                n = matches.sum()
                if n:
                    out[j, :n] = targets[matches, 1:]
            # 将 xywh 转换为 xyxy，并缩放
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points, pred_dist):
        """
        将预测分布解码为边界框坐标
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape
            # softmax + 加权求和得到连续坐标
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        # 将分布转换为边界框
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def __call__(self, preds, batch, epoch=1):
        """
        计算总损失
        Args:
            preds: 模型预测输出
            batch: 批次数据（包含图像、标签等）
            epoch: 当前训练轮次
        Returns:
            loss: [box_loss, cls_loss, dfl_loss]
        """
        loss = torch.zeros(3, device=self.device)

        # 提取特征
        feats = preds[1] if isinstance(preds, tuple) else preds

        # 将多尺度特征拼接，并分离为分布和分类得分
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        # 生成锚点
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # 解码预测框
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        # 预处理目标
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])

        # 获取标签（分类 + 边界框）
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        # 使用 Task-Aligned Assigner 分配正负样本
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # 分类损失（使用 BCE）
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        # 边界框损失 + DFL 损失
        if fg_mask.sum():
            target_bboxes /= stride_tensor  # 从图像尺度转回特征图尺度，与 pred_bboxes 对齐（不可删除！）
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                target_scores,
                target_scores_sum,
                fg_mask,
                epoch,
                stride_tensor=stride_tensor,
            )

        # 各项损失乘以对应权重（对应训练超参 box / cls / dfl）
        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # (总损失标量, 各项明细 box/cls/dfl)


# 实例分割任务的损失（detect 任务不会用到，但 tasks.py 启动时会 import 它，不能删）
class v8SegmentationLoss(v8DetectionLoss):
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes the v8SegmentationLoss class, taking a de-paralleled model as argument."""
        super().__init__(model)
        self.overlap = model.args.overlap_mask

    def __call__(self, preds, batch, epoch=1):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl
        feats, pred_masks, proto = preds if len(preds) == 3 else preds[1]
        batch_size, _, mask_h, mask_w = proto.shape  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_masks = pred_masks.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ segment dataset incorrectly formatted or not a segment dataset.\n"
                "This error can occur when incorrectly training a 'segment' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolov8n-seg.pt data=coco8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'segment' dataset using 'data=coco8-seg.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/segment/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[2] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        if fg_mask.sum():
            # Bbox loss
            loss[0], loss[3] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                epoch,
                stride_tensor=stride_tensor,
            )
            # Masks loss
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):  # downsample
                masks = F.interpolate(masks[None], (mask_h, mask_w), mode="nearest")[0]

            loss[1] = self.calculate_segmentation_loss(
                fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz, self.overlap
            )

        # WARNING: lines below prevent Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.box  # seg gain
        loss[2] *= self.hyp.cls  # cls gain
        loss[3] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    @staticmethod
    def single_mask_loss(
        gt_mask: torch.Tensor, pred: torch.Tensor, proto: torch.Tensor, xyxy: torch.Tensor, area: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the instance segmentation loss for a single image.

        Args:
            gt_mask (torch.Tensor): Ground truth mask of shape (n, H, W), where n is the number of objects.
            pred (torch.Tensor): Predicted mask coefficients of shape (n, 32).
            proto (torch.Tensor): Prototype masks of shape (32, H, W).
            xyxy (torch.Tensor): Ground truth bounding boxes in xyxy format, normalized to [0, 1], of shape (n, 4).
            area (torch.Tensor): Area of each ground truth bounding box of shape (n,).

        Returns:
            (torch.Tensor): The calculated mask loss for a single image.

        Notes:
            The function uses the equation pred_mask = torch.einsum('in,nhw->ihw', pred, proto) to produce the
            predicted masks from the prototype masks and predicted mask coefficients.
        """
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)  # (n, 32) @ (32, 80, 80) -> (n, 80, 80)
        loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        return (crop_mask(loss, xyxy).mean(dim=(1, 2)) / area).sum()

    def calculate_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
        overlap: bool,
    ) -> torch.Tensor:
        """
        Calculate the loss for instance segmentation.

        Args:
            fg_mask (torch.Tensor): A binary tensor of shape (BS, N_anchors) indicating which anchors are positive.
            masks (torch.Tensor): Ground truth masks of shape (BS, H, W) if `overlap` is False, otherwise (BS, ?, H, W).
            target_gt_idx (torch.Tensor): Indexes of ground truth objects for each anchor of shape (BS, N_anchors).
            target_bboxes (torch.Tensor): Ground truth bounding boxes for each anchor of shape (BS, N_anchors, 4).
            batch_idx (torch.Tensor): Batch indices of shape (N_labels_in_batch, 1).
            proto (torch.Tensor): Prototype masks of shape (BS, 32, H, W).
            pred_masks (torch.Tensor): Predicted masks for each anchor of shape (BS, N_anchors, 32).
            imgsz (torch.Tensor): Size of the input image as a tensor of shape (2), i.e., (H, W).
            overlap (bool): Whether the masks in `masks` tensor overlap.

        Returns:
            (torch.Tensor): The calculated loss for instance segmentation.

        Notes:
            The batch loss can be computed for improved speed at higher memory usage.
            For example, pred_mask can be computed as follows:
                pred_mask = torch.einsum('in,nhw->ihw', pred, proto)  # (i, 32) @ (32, 160, 160) -> (i, 160, 160)
        """
        _, _, mask_h, mask_w = proto.shape
        loss = 0

        # Normalize to 0-1
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]

        # Areas of target bboxes
        marea = xyxy2xywh(target_bboxes_normalized)[..., 2:].prod(2)

        # Normalize to mask size
        mxyxy = target_bboxes_normalized * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=proto.device)

        for i, single_i in enumerate(zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy, marea, masks)):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, marea_i, masks_i = single_i
            if fg_mask_i.any():
                mask_idx = target_gt_idx_i[fg_mask_i]
                if overlap:
                    gt_mask = masks_i == (mask_idx + 1).view(-1, 1, 1)
                    gt_mask = gt_mask.float()
                else:
                    gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

                loss += self.single_mask_loss(
                    gt_mask, pred_masks_i[fg_mask_i], proto_i, mxyxy_i[fg_mask_i], marea_i[fg_mask_i]
                )

            # WARNING: lines below prevents Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
            else:
                loss += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        return loss / fg_mask.sum()


# 姿态估计（关键点）任务的损失（同上：detect 不用，但必须存在）
class v8PoseLoss(v8DetectionLoss):
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes v8PoseLoss with model, sets keypoint variables and declares a keypoint loss instance."""
        super().__init__(model)
        self.kpt_shape = model.model[-1].kpt_shape
        self.bce_pose = nn.BCEWithLogitsLoss()
        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]  # number of keypoints
        sigmas = torch.from_numpy(OKS_SIGMA).to(self.device) if is_pose else torch.ones(nkpt, device=self.device) / nkpt
        self.keypoint_loss = KeypointLoss(sigmas=sigmas)

    def __call__(self, preds, batch, epoch=1):
        """Calculate the total loss and detach it."""
        loss = torch.zeros(5, device=self.device)  # box, cls, dfl, kpt_location, kpt_visibility
        feats, pred_kpts = preds if isinstance(preds[0], list) else preds[1]
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_kpts = pred_kpts.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        batch_size = pred_scores.shape[0]
        batch_idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))  # (b, h*w, 17, 3)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[3] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[4] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, epoch,
                stride_tensor=stride_tensor,
            )
            keypoints = batch["keypoints"].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.pose  # pose gain
        loss[2] *= self.hyp.kobj  # kobj gain
        loss[3] *= self.hyp.cls  # cls gain
        loss[4] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    @staticmethod
    def kpts_decode(anchor_points, pred_kpts):
        """Decodes predicted keypoints to image coordinates."""
        y = pred_kpts.clone()
        y[..., :2] *= 2.0
        y[..., 0] += anchor_points[:, [0]] - 0.5
        y[..., 1] += anchor_points[:, [1]] - 0.5
        return y

    def calculate_keypoints_loss(
        self, masks, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
    ):
        """
        Calculate the keypoints loss for the model.

        This function calculates the keypoints loss and keypoints object loss for a given batch. The keypoints loss is
        based on the difference between the predicted keypoints and ground truth keypoints. The keypoints object loss
        is a binary classification loss that classifies whether a keypoint is present or not.

        Args:
            masks (torch.Tensor): Binary mask tensor indicating object presence, shape (BS, N_anchors).
            target_gt_idx (torch.Tensor): Index tensor mapping anchors to ground truth objects, shape (BS, N_anchors).
            keypoints (torch.Tensor): Ground truth keypoints, shape (N_kpts_in_batch, N_kpts_per_object, kpts_dim).
            batch_idx (torch.Tensor): Batch index tensor for keypoints, shape (N_kpts_in_batch, 1).
            stride_tensor (torch.Tensor): Stride tensor for anchors, shape (N_anchors, 1).
            target_bboxes (torch.Tensor): Ground truth boxes in (x1, y1, x2, y2) format, shape (BS, N_anchors, 4).
            pred_kpts (torch.Tensor): Predicted keypoints, shape (BS, N_anchors, N_kpts_per_object, kpts_dim).

        Returns:
            (tuple): Returns a tuple containing:
                - kpts_loss (torch.Tensor): The keypoints loss.
                - kpts_obj_loss (torch.Tensor): The keypoints object loss.
        """
        batch_idx = batch_idx.flatten()
        batch_size = len(masks)

        # Find the maximum number of keypoints in a single image
        max_kpts = torch.unique(batch_idx, return_counts=True)[1].max()

        # Create a tensor to hold batched keypoints
        batched_keypoints = torch.zeros(
            (batch_size, max_kpts, keypoints.shape[1], keypoints.shape[2]), device=keypoints.device
        )

        # TODO: any idea how to vectorize this?
        # Fill batched_keypoints with keypoints based on batch_idx
        for i in range(batch_size):
            keypoints_i = keypoints[batch_idx == i]
            batched_keypoints[i, : keypoints_i.shape[0]] = keypoints_i

        # Expand dimensions of target_gt_idx to match the shape of batched_keypoints
        target_gt_idx_expanded = target_gt_idx.unsqueeze(-1).unsqueeze(-1)

        # Use target_gt_idx_expanded to select keypoints from batched_keypoints
        selected_keypoints = batched_keypoints.gather(
            1, target_gt_idx_expanded.expand(-1, -1, keypoints.shape[1], keypoints.shape[2])
        )

        # Divide coordinates by stride
        selected_keypoints /= stride_tensor.view(1, -1, 1, 1)

        kpts_loss = 0
        kpts_obj_loss = 0

        if masks.any():
            gt_kpt = selected_keypoints[masks]
            area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]
            kpt_mask = gt_kpt[..., 2] != 0 if gt_kpt.shape[-1] == 3 else torch.full_like(gt_kpt[..., 0], True)
            kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)  # pose loss

            if pred_kpt.shape[-1] == 3:
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())  # keypoint obj loss

        return kpts_loss, kpts_obj_loss


# 图像分类任务的损失（同上：detect 不用，但必须存在）
class v8ClassificationLoss:
    """Criterion class for computing training losses."""

    def __call__(self, preds, batch, epoch=1):
        """Compute the classification loss between predictions and true labels."""
        loss = F.cross_entropy(preds, batch["cls"], reduction="mean")
        loss_items = loss.detach()
        return loss, loss_items


# 旋转框（OBB）任务的损失（同上：detect 不用，但必须存在）
class v8OBBLoss(v8DetectionLoss):
    """Calculates losses for object detection, classification, and box distribution in rotated YOLO models."""

    def __init__(self, model):
        """Initializes v8OBBLoss with model, assigner, and rotated bbox loss; note model must be de-paralleled."""
        super().__init__(model)
        self.assigner = RotatedTaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = RotatedBboxLoss(self.reg_max).to(self.device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """Preprocesses the target counts and matches with the input batch size to output a tensor."""
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 6, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), 6, device=self.device)
            for j in range(batch_size):
                matches = i == j
                n = matches.sum()
                if n:
                    bboxes = targets[matches, 2:]
                    bboxes[..., :4].mul_(scale_tensor)
                    out[j, :n] = torch.cat([targets[matches, 1:2], bboxes], dim=-1)
        return out

    def __call__(self, preds, batch, epoch=1):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats, pred_angle = preds if isinstance(preds[0], list) else preds[1]
        batch_size = pred_angle.shape[0]  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # b, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_angle = pred_angle.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
            rw, rh = targets[:, 4] * imgsz[0].item(), targets[:, 5] * imgsz[1].item()
            targets = targets[(rw >= 2) & (rh >= 2)]  # filter rboxes of tiny size to stabilize training
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # cls, xywhr
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ OBB dataset incorrectly formatted or not a OBB dataset.\n"
                "This error can occur when incorrectly training a 'OBB' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolov8n-obb.pt data=dota8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'OBB' dataset using 'data=dota8.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/obb/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)  # xyxy, (b, h*w, 4)

        bboxes_for_assigner = pred_bboxes.clone().detach()
        # Only the first four elements need to be scaled
        bboxes_for_assigner[..., :4] *= stride_tensor
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            bboxes_for_assigner.type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes[..., :4] /= stride_tensor
            # 注意：RotatedBboxLoss.forward 没有 epoch 参数，这里不传 epoch
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        else:
            loss[0] += (pred_angle * 0).sum()

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    def bbox_decode(self, anchor_points, pred_dist, pred_angle):
        """
        Decode predicted object bounding box coordinates from anchor points and distribution.

        Args:
            anchor_points (torch.Tensor): Anchor points, (h*w, 2).
            pred_dist (torch.Tensor): Predicted rotated distance, (bs, h*w, 4).
            pred_angle (torch.Tensor): Predicted angle, (bs, h*w, 1).

        Returns:
            (torch.Tensor): Predicted rotated bounding boxes with angles, (bs, h*w, 5).
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return torch.cat((dist2rbox(pred_dist, pred_angle, anchor_points), pred_angle), dim=-1)


# 端到端检测损失（one-to-many + one-to-one 双分支，YOLOv10 风格；普通 detect 训练不走这里）
class E2EDetectLoss:
    """Criterion class for computing training losses."""

    def __init__(self, model):
        """Initialize E2EDetectLoss with one-to-many and one-to-one detection losses using the provided model."""
        self.one2many = v8DetectionLoss(model, tal_topk=10)
        self.one2one = v8DetectionLoss(model, tal_topk=1)

    def __call__(self, preds, batch, epoch=1):
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        preds = preds[1] if isinstance(preds, tuple) else preds
        one2many = preds["one2many"]
        loss_one2many = self.one2many(one2many, batch, epoch=epoch)
        one2one = preds["one2one"]
        loss_one2one = self.one2one(one2one, batch, epoch=epoch)
        return loss_one2many[0] + loss_one2one[0], loss_one2many[1] + loss_one2one[1]