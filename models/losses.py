import torch
import torch.nn.functional as F


def cross_entropy(input, target, weight=None, reduction='mean',ignore_index=255):
    """
    logSoftmax_with_loss
    :param input: torch.Tensor, N*C*H*W
    :param target: torch.Tensor, N*1*H*W,/ N*H*W
    :param weight: torch.Tensor, C
    :return: torch.Tensor [0]
    """
    target = target.long()
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)
    if input.shape[-1] != target.shape[-1]:
        input = F.interpolate(input, size=target.shape[1:], mode='bilinear',align_corners=True)

    return F.cross_entropy(input=input, target=target, weight=weight,
                           ignore_index=ignore_index, reduction=reduction)

def weighted_cross_entropy(pred, target, weight=None):
    """加权交叉熵"""
    target = target.long()
    # 处理4D目标张量
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)  # 转为N*H*W
    # 对齐空间尺寸
    if pred.shape[-1] != target.shape[-1]:
        pred = F.interpolate(pred, size=target.shape[1:], mode='bilinear', align_corners=True)
    # 权重默认值与设备对齐
    if weight is None:
        weight = torch.tensor([0.5, 0.5], device=pred.device)  # 确保权重在同一设备
    else:
        weight = weight.to(pred.device)
    # 计算加权NLL损失
    logits = F.log_softmax(pred, dim=1)
    return F.nll_loss(logits, target, weight=weight, ignore_index=255, reduction='mean')





def ce_dice_loss(pred, target, weight=None, smooth=1e-5):
    """交叉熵+Dice组合损失（适配维度调整）"""
    # 复用调整后的交叉熵和Dice损失
    ce_loss = weighted_cross_entropy(pred, target, weight)
    dice = dice_loss(pred, target, smooth)
    return ce_loss + dice  # 可调整权重如0.5*ce_loss + 0.5*dice


import torch
import torch.nn as nn
import torch.nn.functional as F


def focal_loss(pred, target, alpha=0.25, gamma=2.0, reduction='mean'):
    """基础Focal Loss实现，支持多通道输出"""
    # pred: [B, C, H, W] 未激活的logits
    # target: [B, H, W] 或 [B, 1, H, W] 整数标签（0或1）

    # 将target转换为one-hot编码，与pred通道数匹配
    if target.dim() == 3:
        target = target.unsqueeze(1)  # [B, 1, H, W]
    num_classes = pred.shape[1]
    target_onehot = F.one_hot(target.squeeze(1), num_classes=num_classes).permute(0, 3, 1, 2).float()  # [B, C, H, W]

    # Sigmoid激活（二分类）或Softmax（多分类）
    if num_classes == 2:
        pred_sigmoid = torch.sigmoid(pred)
        p_t = (target_onehot * pred_sigmoid) + ((1 - target_onehot) * (1 - pred_sigmoid))
        ce_loss = -torch.log(p_t + 1e-8)
    else:
        pred_softmax = F.softmax(pred, dim=1)
        p_t = target_onehot * pred_softmax
        ce_loss = -torch.log(torch.sum(p_t, dim=1, keepdim=True) + 1e-8)

    # 应用Focal权重
    alpha_t = target_onehot * alpha + (1 - target_onehot) * (1 - alpha)
    weight = alpha_t * torch.pow(1 - p_t, gamma)
    focal = weight * ce_loss

    if reduction == 'mean':
        return focal.mean()
    elif reduction == 'sum':
        return focal.sum()
    return focal


def dice_loss(pred, target, smooth=1e-5, reduction='mean'):
    """修复版Dice Loss，解决通道不匹配问题"""
    if target.dim() == 3:
        target = target.unsqueeze(1)  # [B, 1, H, W]
    num_classes = pred.shape[1]
    target_onehot = F.one_hot(target.squeeze(1), num_classes=num_classes).permute(0, 3, 1, 2).float()  # [B, C, H, W]

    # 激活处理
    if num_classes == 2:
        pred = torch.sigmoid(pred)
    else:
        pred = F.softmax(pred, dim=1)

    # 计算交并比
    intersection = torch.sum(pred * target_onehot, dim=(2, 3))
    union = torch.sum(pred, dim=(2, 3)) + torch.sum(target_onehot, dim=(2, 3))

    # 修复：让边缘检测卷积核适配多通道输入
    # 1. 定义单通道边缘检测器
    edge_detector = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=pred.device).float()
    # 2. 扩展为多通道输入的卷积核 (C_in, C_out, H, W)
    edge_detector = edge_detector.unsqueeze(0).unsqueeze(0)  # [1, 1, 3, 3]
    edge_detector = edge_detector.repeat(num_classes, 1, 1, 1)  # [C, 1, 3, 3]

    # 对每个通道单独进行边缘检测
    target_edge = F.conv2d(
        target_onehot,
        edge_detector,
        padding=1,
        groups=num_classes  # 分组卷积：每个通道独立计算
    )
    edge_weight = 1.0 + 2.0 * torch.clamp(torch.abs(target_edge), 0, 1)

    # 加权交并比计算
    weighted_intersection = torch.sum(pred * target_onehot * edge_weight, dim=(2, 3))
    weighted_union = torch.sum(pred * edge_weight, dim=(2, 3)) + torch.sum(target_onehot * edge_weight, dim=(2, 3))

    # 平衡普通区域与边缘区域的贡献
    dice = 0.7 * (2. * intersection + smooth) / (union + smooth) + 0.3 * (2. * weighted_intersection + smooth) / (
                weighted_union + smooth)
    dice_loss = 1 - dice.mean(dim=1)

    if reduction == 'mean':
        return dice_loss.mean()
    elif reduction == 'sum':
        return dice_loss.sum()
    return dice_loss



def focal_dice_loss(pred, target, alpha=0.25, gamma=2.0, smooth=1e-5, focal_weight=0.5, dice_weight=0.5):
    """
    增强版Focal+Dice组合损失
    1. 支持动态权重分配（focal_weight/dice_weight）
    2. 对边缘区域增加惩罚，提升变化边界精度
    3. 适配二分类/多分类变化检测任务
    """
    # 计算基础损失
    focal = focal_loss(pred, target, alpha, gamma)
    dice = dice_loss(pred, target, smooth)

    # 动态平衡权重（可根据训练阶段调整）
    return focal_weight * focal + dice_weight * dice


