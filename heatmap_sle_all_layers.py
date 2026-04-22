"""
heatmap_sle_all_layers.py
=========================
对 SLEUNet 模型的所有关键层进行 Grad-CAM 热力图可视化。

输出目录结构:
  results/heatmap_sle_layers/
  ├── overview/              每张测试图的全层总览图 (编码器路径 + 解码器路径)
  │   └── {img_id}.png
  └── by_layer/              按层分目录，每层存所有测试图
      ├── encoder1/
      │   └── {img_id}.png
      ├── encoder2/
      │   └── {img_id}.png
      ├── ...
      └── edge_decoder/
          └── {img_id}.png

用法:
  cd D:/github/DSNet-main
  python heatmap_sle_all_layers.py
"""

import os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

from tqdm import tqdm
from torch.utils.data import DataLoader
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2

PROJECT_ROOT = r"D:\github\DSNet-main"
sys.path.insert(0, PROJECT_ROOT)

from models.UNeXt.SLE_UNet import SLEUNet
from utils.hanfeng_dataset import HanfengDataset

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


# =============================================================================
# 配置
# =============================================================================
class Config:
    data_root  = r"D:\github\DSNet-main\data\hanfeng"
    test_mode  = "testval"
    model_path = r"D:\github\DSNet-main\checkpoints\unext_yuanshi\best.pth"
    output_dir = r"D:\github\DSNet-main\results\heatmap_sle_layers"

    num_classes    = 1
    input_channels = 3
    embed_dims     = [32, 64, 128, 160, 256]
    img_size       = 224

    device      = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size  = 1
    num_workers = 0

    # -----------------------------------------------------------------------
    # 所有关键层：layer_name → 显示标签
    # 按编码器路径 → 解码器路径排列
    # -----------------------------------------------------------------------
    layers = {
        # 编码器浅层 (Stage 1-3, DSConv, 无移位)
        'encoder1':             'Enc1\nDSConv\n(32ch)',
        'encoder2':             'Enc2\nDSConv\n(64ch)',
        'encoder3':             'Enc3\nDSConv\n(128ch)',
        # 编码器深层 (Stage 4-5, SSCB + MDS移位)
        'encoder_block1.0':     'Enc4\nSSCB+MDS\n(160ch)',
        'encoder_block2_dim.0': 'Enc5-dim\nSSCB+MDS\n(256ch)',
        'encoder_block2_same.0':'Enc5-same\nSSCB+MDS\n(256ch)',
        # 解码器深层 (Stage 5-4, SSCB + MDS移位)
        'decoder_block2_same.0':'Dec5-same\nSSCB+MDS\n(256ch)',
        'decoder_block2_dim.0': 'Dec5-dim\nSSCB+MDS\n(160ch)',
        'decoder_block1.0':     'Dec4\nSSCB+MDS\n(128ch)',
        # 解码器浅层 (Stage 3-1, DSConv, 无移位)
        'decoder3':             'Dec3\nDSConv\n(64ch)',
        'decoder2':             'Dec2\nDSConv\n(32ch)',
        'decoder1':             'Dec1\nDSConv\n(32ch)',
        # 边缘解码器
        'edge_decoder':         'TBED\n三支路\n边缘解码',
    }

    # 总览图分两行: 编码器路径 | 解码器路径
    encoder_layers = [
        'encoder1', 'encoder2', 'encoder3',
        'encoder_block1.0', 'encoder_block2_dim.0', 'encoder_block2_same.0',
    ]
    decoder_layers = [
        'decoder_block2_same.0', 'decoder_block2_dim.0', 'decoder_block1.0',
        'decoder3', 'decoder2', 'decoder1', 'edge_decoder',
    ]


# =============================================================================
# Grad-CAM（同时挂所有目标层）
# =============================================================================
class GradCAM:
    def __init__(self, model: nn.Module, layer_names: list):
        self.model = model
        self.layer_names = layer_names
        self._feats: dict = {}
        self._grads: dict = {}
        self._hooks = []
        named = dict(model.named_modules())
        for name in layer_names:
            if name not in named:
                print(f"  [警告] 找不到层: {name}，跳过")
                continue
            layer = named[name]

            def _fwd(n):
                def hook(m, inp, out):
                    # edge_decoder 输出是 (B,16,H,W)，直接用
                    self._feats[n] = out.detach()
                return hook

            def _bwd(n):
                def hook(m, gi, go):
                    if go[0] is not None:
                        self._grads[n] = go[0].detach()
                return hook

            self._hooks.append(layer.register_forward_hook(_fwd(name)))
            self._hooks.append(layer.register_full_backward_hook(_bwd(name)))

    def compute(self, x: torch.Tensor, hw: tuple) -> tuple:
        """返回 (cams_dict, logit)"""
        self.model.zero_grad()
        self._feats.clear()
        self._grads.clear()

        with torch.enable_grad():
            x = x.detach().requires_grad_(True)   # 修复 backward hook 警告
            out = self.model(x)
            torch.sigmoid(out).mean().backward()

        H, W = hw
        cams = {}
        for name in self.layer_names:
            feat = self._feats.get(name)
            grad = self._grads.get(name)
            if feat is None or grad is None:
                cams[name] = np.zeros((H, W), dtype=np.float32)
                continue

            # feat/grad: (1, C, h, w)  —— 对 C 维加权求和
            if feat.dim() == 4:
                w = grad.mean(dim=(2, 3), keepdim=True)
                cam = (w * feat).sum(dim=1).squeeze(0).cpu().numpy()
            else:
                # 万一是展平的 tensor，直接取绝对值均值
                cam = feat.abs().mean(dim=-1).squeeze().cpu().numpy()

            cam = np.maximum(cam, 0)
            vmax = cam.max()
            if vmax > 1e-8:
                cam = cam / vmax
            cams[name] = cv2.resize(cam.astype(np.float32), (W, H),
                                    interpolation=cv2.INTER_LINEAR)
        return cams, out.detach()

    def remove(self):
        for h in self._hooks:
            h.remove()


# =============================================================================
# 工具函数
# =============================================================================

def load_model(cfg: Config) -> nn.Module:
    model = SLEUNet(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels,
        embed_dims=cfg.embed_dims,
        img_size=cfg.img_size,
    ).to(cfg.device)
    ckpt = torch.load(cfg.model_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    epoch = ckpt.get('epoch', '?')
    dice  = ckpt.get('best_dice', 0.0)
    print(f"  ✓ 加载权重  epoch={epoch}  best_dice={dice:.4f}")
    return model


def get_transforms(img_size: int):
    return Compose([
        Resize(img_size, img_size),
        Normalize(mean=[0.105]*3, std=[0.203]*3, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def to_rgb(tensor: torch.Tensor) -> np.ndarray:
    """(C,H,W) 归一化 tensor → uint8 RGB"""
    arr = tensor.cpu().numpy().transpose(1, 2, 0)
    arr = arr * 0.203 + 0.105
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def mask_to_rgb(mask_t: torch.Tensor) -> np.ndarray:
    """(1,1,H,W) mask → uint8 RGB"""
    m = (mask_t[0, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255
    return cv2.cvtColor(m, cv2.COLOR_GRAY2RGB)


def pred_to_rgb(logit: torch.Tensor) -> np.ndarray:
    """(1,1,H,W) logit → uint8 RGB 二值图"""
    p = (torch.sigmoid(logit[0, 0]) > 0.5).cpu().numpy().astype(np.uint8) * 255
    return cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)


def apply_cam(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """热力图叠加"""
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.clip(img_rgb.astype(np.float32) * (1 - alpha) + heat * alpha,
                   0, 255).astype(np.uint8)


# =============================================================================
# 保存函数
# =============================================================================

def save_by_layer(img_id: str, img_rgb: np.ndarray, cams: dict,
                  cfg: Config, out_root: str):
    """
    按层保存: by_layer/{layer_dir}/{img_id}.png
    每张图: [原图] [热力图叠加] 左右并排
    """
    for layer_name, label in cfg.layers.items():
        cam = cams.get(layer_name)
        if cam is None:
            continue

        overlaid = apply_cam(img_rgb, cam)
        # 层名转合法目录名（去掉点）
        layer_dir = layer_name.replace('.', '_')
        save_dir = os.path.join(out_root, 'by_layer', layer_dir)
        os.makedirs(save_dir, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        fig.suptitle(f'{img_id}  |  {label.replace(chr(10), " ")}', fontsize=9)
        axes[0].imshow(img_rgb);   axes[0].set_title('输入图像', fontsize=8); axes[0].axis('off')
        axes[1].imshow(overlaid);  axes[1].set_title('Grad-CAM 热力图', fontsize=8); axes[1].axis('off')

        # 颜色条
        sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(0, 1))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=axes[1], orientation='vertical', fraction=0.046, pad=0.04)
        cb.set_label('响应强度', fontsize=7)
        cb.set_ticks([0, 0.5, 1])
        cb.set_ticklabels(['低', '中', '高'])

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{img_id}.png'),
                    dpi=130, bbox_inches='tight')
        plt.close(fig)


def save_overview(img_id: str, img_rgb: np.ndarray, gt: np.ndarray,
                  pred: np.ndarray, cams: dict, cfg: Config, out_root: str):
    """
    总览图: 两行布局
      Row 0 - 编码器路径: [输入] [GT] [预测] [enc1] [enc2] [enc3] [enc4] [enc5-dim] [enc5-same]
      Row 1 - 解码器路径: [输入] [GT] [预测] [dec5-same] [dec5-dim] [dec4] [dec3] [dec2] [dec1] [TBED]
    """
    enc_layers = cfg.encoder_layers
    dec_layers = cfg.decoder_layers
    n_cols = 3 + max(len(enc_layers), len(dec_layers))

    fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 2.8, 6.5))
    fig.suptitle(f'{img_id}  —  SLEUNet 全层 Grad-CAM', fontsize=10, y=1.01)

    def fill_row(row_idx, layer_list, row_label):
        col = 0
        # 固定前3格: 输入 / GT / 预测
        for img, title in [(img_rgb, '输入图像'), (gt, 'Ground Truth'), (pred, '预测结果')]:
            axes[row_idx, col].imshow(img)
            if row_idx == 0:
                axes[row_idx, col].set_title(title, fontsize=7)
            axes[row_idx, col].axis('off')
            col += 1

        # 各层热力图
        for ln in layer_list:
            cam = cams.get(ln, np.zeros(img_rgb.shape[:2]))
            axes[row_idx, col].imshow(apply_cam(img_rgb, cam))
            if row_idx == 0:
                axes[row_idx, col].set_title(cfg.layers.get(ln, ln), fontsize=6)
            axes[row_idx, col].axis('off')
            col += 1

        # 空余格
        while col < n_cols:
            axes[row_idx, col].axis('off')
            col += 1

        axes[row_idx, 0].set_ylabel(row_label, fontsize=8, rotation=90, labelpad=4)

    fill_row(0, enc_layers, '编码器路径')
    fill_row(1, dec_layers, '解码器路径')

    # 右侧统一颜色条
    cbar_ax = fig.add_axes([0.92, 0.15, 0.012, 0.7])
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label('响应强度', fontsize=7)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(['低', '中', '高'])

    plt.subplots_adjust(right=0.90, top=0.93, hspace=0.15, wspace=0.05)  # 修复 tight_layout 警告
    overview_dir = os.path.join(out_root, 'overview')
    os.makedirs(overview_dir, exist_ok=True)
    plt.savefig(os.path.join(overview_dir, f'{img_id}.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)


# =============================================================================
# 主流程
# =============================================================================

def main():
    cfg = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("=" * 60)
    print("SLEUNet 全层 Grad-CAM 热力图可视化")
    print("=" * 60)
    print(f"设备:     {cfg.device}")
    print(f"权重:     {cfg.model_path}")
    print(f"目标层:   {len(cfg.layers)} 层")
    for k, v in cfg.layers.items():
        print(f"          {k:35s} → {v.replace(chr(10),' ')}")
    print(f"输出目录: {cfg.output_dir}")
    print("=" * 60)

    if not os.path.exists(cfg.model_path):
        print(f"[ERROR] 权重文件不存在: {cfg.model_path}"); return

    # 加载模型
    print("\n[1/4] 加载模型...")
    model = load_model(cfg)
    model.eval()

    # 注册 Grad-CAM
    print("\n[2/4] 注册 Grad-CAM hooks...")
    layer_names = list(cfg.layers.keys())
    gc = GradCAM(model, layer_names)
    print(f"  ✓ 共 {len(layer_names)} 个目标层")

    # 数据集
    print("\n[3/4] 加载测试数据...")
    dataset = HanfengDataset(cfg.data_root, cfg.test_mode,
                             get_transforms(cfg.img_size))
    loader  = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f"  ✓ {len(dataset)} 张测试图像")

    # 推理 + 保存
    print("\n[4/4] 生成热力图...")
    hw = (cfg.img_size, cfg.img_size)

    for images, masks, meta in tqdm(loader, desc='Processing'):
        images = images.to(cfg.device)
        masks  = masks.to(cfg.device).permute(0, 3, 1, 2)   # (1,1,H,W)

        img_id = meta['img_id']
        if isinstance(img_id, (list, tuple)):
            img_id = img_id[0]

        img_rgb = to_rgb(images[0])
        gt      = mask_to_rgb(masks)

        # Grad-CAM 前向 + 反向
        cams, logit = gc.compute(images, hw)
        pred = pred_to_rgb(logit)

        # 1) 总览图（编码器 + 解码器两行）
        save_overview(img_id, img_rgb, gt, pred, cams, cfg, cfg.output_dir)

        # 2) 按层单独保存
        save_by_layer(img_id, img_rgb, cams, cfg, cfg.output_dir)

    gc.remove()

    print("\n完成！输出目录:")
    print(f"  总览图  → {os.path.join(cfg.output_dir, 'overview')}/")
    print(f"  按层图  → {os.path.join(cfg.output_dir, 'by_layer')}/{{层名}}/")


if __name__ == '__main__':
    main()
