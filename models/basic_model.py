import os
import torch
import numpy as np
from misc.imutils import save_image
from models.networks import *


class CDEvaluator():

    def __init__(self, args):
        self.n_class = args.n_class
        self.net_G = define_G(args=args, gpu_ids=args.gpu_ids)  # 定义生成器网络

        # 设置设备
        self.device = torch.device(
            f"cuda:{args.gpu_ids[0]}"
            if torch.cuda.is_available() and len(args.gpu_ids) > 0
            else "cpu"
        )
        print(f"使用设备: {self.device}")

        # 路径初始化
        self.checkpoint_dir = args.checkpoint_dir
        self.pred_dir = args.output_folder
        os.makedirs(self.pred_dir, exist_ok=True)

        # 颜色配置（TP=白, TN=黑, FP=红, FN=绿）
        self.colors = {
            'TP': torch.tensor([255, 255, 255], device=self.device, dtype=torch.uint8),  # 白色
            'TN': torch.tensor([0, 0, 0], device=self.device, dtype=torch.uint8),  # 黑色
            'FP': torch.tensor([255, 0, 0], device=self.device, dtype=torch.uint8),  # 红色
            'FN': torch.tensor([0, 255, 0], device=self.device, dtype=torch.uint8)  # 绿色
        }

    def load_checkpoint(self, checkpoint_name='best_ckpt.pt'):
        if os.path.exists(os.path.join(self.checkpoint_dir, checkpoint_name)):
            checkpoint = torch.load(
                os.path.join(self.checkpoint_dir, checkpoint_name),
                map_location=self.device
            )
            self.net_G.load_state_dict(checkpoint['model_G_state_dict'])
            self.net_G.to(self.device)
            self.best_val_acc = checkpoint['best_val_acc']
            self.best_epoch_id = checkpoint['best_epoch_id']
        else:
            raise FileNotFoundError(f'未找到 checkpoint: {checkpoint_name}')
        return self.net_G

    def _visualize_pred(self):
        """生成混淆矩阵彩色图"""
        # 1. 基础预测（类别索引）
        pred = torch.argmax(self.G_pred, dim=1, keepdim=True)  # [B,1,H,W]

        # 2. 若有标签，生成彩色混淆图；否则生成普通二值图
        if 'L' in self.batch and self.batch['L'] is not None:
            return self._generate_confusion_map(pred)
        else:
            # 无标签时返回普通二值图（255表示变化）
            pred_vis = pred * 255
            return pred_vis

    def _generate_confusion_map(self, pred):
        # 获取标签并处理格式
        gt = self.batch['L'].to(self.device)  # [B,1,H,W]
        if gt.shape[1] != 1:
            gt = gt[:, 0:1, :, :].contiguous()  # 确保单通道

        # 确保预测和标签尺寸一致
        if pred.shape[2:] != gt.shape[2:]:
            pred = torch.nn.functional.interpolate(
                pred.float(),
                size=gt.shape[2:],
                mode='nearest'
            ).long()

        # 计算四类区域掩码
        TP = (pred == 1) & (gt == 1)  # 变化区域预测正确
        TN = (pred == 0) & (gt == 0)  # 未变化区域预测正确
        FP = (pred == 1) & (gt == 0)  # 假阳性（误判变化）
        FN = (pred == 0) & (gt == 1)  # 假阴性（漏判变化）

        # 输出统计信息
        self._print_confusion_stats(TP, TN, FP, FN)

        # 初始化RGB图像 [B,3,H,W]
        b, _, h, w = pred.shape
        confusion_map = torch.zeros((b, 3, h, w), dtype=torch.uint8, device=self.device)

        # 分别为每个通道赋值
        # TP（白色）
        confusion_map[:, 0, :, :][TP.squeeze(1)] = self.colors['TP'][0]  # R通道
        confusion_map[:, 1, :, :][TP.squeeze(1)] = self.colors['TP'][1]  # G通道
        confusion_map[:, 2, :, :][TP.squeeze(1)] = self.colors['TP'][2]  # B通道

        # TN（黑色）
        confusion_map[:, 0, :, :][TN.squeeze(1)] = self.colors['TN'][0]
        confusion_map[:, 1, :, :][TN.squeeze(1)] = self.colors['TN'][1]
        confusion_map[:, 2, :, :][TN.squeeze(1)] = self.colors['TN'][2]

        # FP（红色）
        confusion_map[:, 0, :, :][FP.squeeze(1)] = self.colors['FP'][0]
        confusion_map[:, 1, :, :][FP.squeeze(1)] = self.colors['FP'][1]
        confusion_map[:, 2, :, :][FP.squeeze(1)] = self.colors['FP'][2]

        # FN（绿色）
        confusion_map[:, 0, :, :][FN.squeeze(1)] = self.colors['FN'][0]
        confusion_map[:, 1, :, :][FN.squeeze(1)] = self.colors['FN'][1]
        confusion_map[:, 2, :, :][FN.squeeze(1)] = self.colors['FN'][2]

        return confusion_map

    def _print_confusion_stats(self, TP, TN, FP, FN):
        """打印四类区域的像素占比统计"""
        total = TP.numel()  # 总像素数
        tp = TP.sum().item()
        tn = TN.sum().item()
        fp = FP.sum().item()
        fn = FN.sum().item()

        print("\n混淆矩阵统计:")
        print(f"  TP(白色，变化正确): {tp / total * 100:.2f}% ({tp}像素)")
        print(f"  TN(黑色，未变正确): {tn / total * 100:.2f}% ({tn}像素)")
        print(f"  FP(红色，假阳性):   {fp / total * 100:.2f}% ({fp}像素)")
        print(f"  FN(绿色，假阴性):   {fn / total * 100:.2f}% ({fn}像素)")

    def _forward_pass(self, batch):
        self.batch = batch
        img_in1 = batch['A'].to(self.device)
        img_in2 = batch['B'].to(self.device)
        self.shape_h = img_in1.shape[-2]
        self.shape_w = img_in1.shape[-1]

        # 推理（关闭梯度）
        with torch.no_grad():
            self.G_pred = self.net_G(img_in1, img_in2)

        return self._visualize_pred()

    def eval(self):
        self.net_G.eval()

    def _save_predictions(self):
        preds = self._visualize_pred()
        names = self.batch['name']

        for i, pred in enumerate(preds):
            # 处理彩色图（3通道）和普通图（1通道）
            if pred.dim() == 3:  # 彩色混淆图 [3,H,W]
                pred_np = pred.cpu().numpy().transpose(1, 2, 0)  # [H,W,3]
            else:  # 普通二值图 [1,H,W]
                pred_np = pred[0].cpu().numpy()  # [H,W]

            file_name = os.path.join(self.pred_dir, names[i].replace('.jpg', '.png'))
            save_image(pred_np, file_name)
            print(f"已保存预测结果: {file_name}")
