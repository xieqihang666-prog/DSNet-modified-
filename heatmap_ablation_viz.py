"""
heatmap_ablation_viz.py
=======================
消融实验热力图对比脚本

对比: SLEUNet (含MDS移位) vs AblationA_NoShift (无移位)
用 Grad-CAM 可视化两个模型在关键层的注意力差异，突出移位操作的作用。

输出目录:
  results/heatmap_ablation/
  ├── stage4_encoder/    Stage-4 SSCB 层热力图对比
  │   └── {img_id}.png      [输入] [原始热图] [消融热图] [原始预测] [消融预测]
  └── stage5_bottleneck/ Stage-5 瓶颈 SSCB 层热力图对比
      └── {img_id}.png      同上

用法:
  cd D:/github/DSNet-main
  python heatmap_ablation_viz.py
"""

import os
import sys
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
from models.UNeXt.ablation_exp.Ablation_A_NoShift import AblationA_NoShift
from utils.hanfeng_dataset import HanfengDataset

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


# =============================================================================
# 配置
# =============================================================================
class Config:
    data_root       = r"D:\github\DSNet-main\data\hanfeng"
    test_mode       = "testval"

    model_orig_path = r"D:\github\DSNet-main\checkpoints\unext_yuanshi\best.pth"
    model_abl_path  = r"D:\github\DSNet-main\checkpoints\unext_Ablation_A_NoShift\best.pth"

    output_dir      = r"D:\github\DSNet-main\results\heatmap_ablation"

    num_classes    = 1
    input_channels = 3
    embed_dims     = [32, 64, 128, 160, 256]
    img_size       = 224

    device         = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size     = 1
    num_workers    = 0

    # 目标层 → 输出子目录名
    target_layers = {
        'encoder_block1.0':     'stage4_encoder',
        'encoder_block2_same.0': 'stage5_bottleneck',
    }


# =============================================================================
# Grad-CAM
# =============================================================================
class GradCAM:
    def __init__(self, model: nn.Module, layer_names: list):
        self.model = model
        self.layer_names = layer_names
        self._feats: dict = {}
        self._grads: dict = {}
        self._hooks = []
        self._register()

    def _register(self):
        named = dict(self.model.named_modules())
        for name in self.layer_names:
            if name not in named:
                raise ValueError(f"找不到层: '{name}'，请检查 named_modules")
            layer = named[name]

            def make_fwd(n):
                def hook(m, inp, out):
                    self._feats[n] = out.detach()
                return hook

            def make_bwd(n):
                def hook(m, g_in, g_out):
                    if g_out[0] is not None:
                        self._grads[n] = g_out[0].detach()
                return hook

            self._hooks.append(layer.register_forward_hook(make_fwd(name)))
            self._hooks.append(layer.register_full_backward_hook(make_bwd(name)))

    def compute(self, x: torch.Tensor, hw: tuple):
        """返回 (cams_dict, output_logit)"""
        self.model.zero_grad()
        self._feats.clear()
        self._grads.clear()

        with torch.enable_grad():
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
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feat).sum(dim=1).squeeze().cpu().numpy()
            cam = np.maximum(cam, 0)
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cams[name] = cv2.resize(cam, (W, H), interpolation=cv2.INTER_LINEAR)

        return cams, out.detach()

    def remove(self):
        for h in self._hooks:
            h.remove()


# =============================================================================
# 工具
# =============================================================================

def load_model(cls, path, cfg):
    m = cls(num_classes=cfg.num_classes, input_channels=cfg.input_channels,
            embed_dims=cfg.embed_dims, img_size=cfg.img_size).to(cfg.device)
    ckpt = torch.load(path, map_location=cfg.device, weights_only=False)
    m.load_state_dict(ckpt['model_state_dict'])
    print(f"  ✓ {os.path.basename(os.path.dirname(path))}  "
          f"epoch={ckpt.get('epoch','?')}  dice={ckpt.get('best_dice',0):.4f}")
    return m


def get_transforms(img_size):
    return Compose([
        Resize(img_size, img_size),
        Normalize(mean=[0.105]*3, std=[0.203]*3, max_pixel_value=255.0),
        ToTensorV2()
    ])


def to_rgb(tensor):
    """(C,H,W) tensor → uint8 RGB"""
    arr = tensor.cpu().numpy().transpose(1, 2, 0)
    arr = arr * 0.203 + 0.105
    return np.clip(arr * 255, 0, 255).astype(np.uint8)[:, :, ::-1].copy()


def cam_overlay(img_rgb, cam, alpha=0.55):
    """热力图叠加到原图"""
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.clip(img_rgb * (1 - alpha) + heat * alpha, 0, 255).astype(np.uint8)


def pred_img(logit):
    """logit (1,1,H,W) → uint8 RGB 二值图"""
    p = (torch.sigmoid(logit[0, 0]) > 0.5).cpu().numpy().astype(np.uint8) * 255
    return cv2.cvtColor(p, cv2.COLOR_GRAY2RGB)


def mask_img(mask_t):
    """mask (1,1,H,W) → uint8 RGB"""
    m = (mask_t[0, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255
    return cv2.cvtColor(m, cv2.COLOR_GRAY2RGB)


# =============================================================================
# 保存对比图
# =============================================================================

def save_comparison(img_id, img_rgb, gt, cam_orig, cam_abl,
                    pred_orig, pred_abl, layer_label, out_dir):
    """
    一行 5 格:
    [输入图像] [原始模型热力图] [消融模型热力图] [原始预测] [消融预测]
    """
    panels = [
        (img_rgb,                    '输入图像'),
        (cam_overlay(img_rgb, cam_orig), f'原始模型热力图\n(with MDS Shift)\n{layer_label}'),
        (cam_overlay(img_rgb, cam_abl),  f'消融模型热力图\n(NoShift)\n{layer_label}'),
        (pred_orig,                  '原始模型预测'),
        (pred_abl,                   '消融模型预测'),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    fig.suptitle(img_id, fontsize=10, y=1.01)

    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=8, linespacing=1.4)
        ax.axis('off')

    # 在热力图下方加颜色条说明（蓝→绿→红 = 低→中→高响应）
    cbar_ax = fig.add_axes([0.22, -0.04, 0.35, 0.025])
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cb.set_label('响应强度（低 → 高）', fontsize=7)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(['低', '中', '高'])

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, f'{img_id}.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)


# =============================================================================
# 主流程
# =============================================================================

def main():
    cfg = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("=" * 60)
    print("SLEUNet vs NoShift  热力图消融对比")
    print("=" * 60)
    print(f"设备:     {cfg.device}")
    print(f"测试集:   {cfg.test_mode}")
    print(f"目标层:   {list(cfg.target_layers.keys())}")

    for p in [cfg.model_orig_path, cfg.model_abl_path]:
        if not os.path.exists(p):
            print(f"[ERROR] 文件不存在: {p}"); return

    print("\n[1/4] 加载模型...")
    model_orig = load_model(SLEUNet,           cfg.model_orig_path, cfg)
    model_abl  = load_model(AblationA_NoShift, cfg.model_abl_path,  cfg)
    model_orig.eval()
    model_abl.eval()

    print("\n[2/4] 注册 Grad-CAM hooks...")
    layer_names = list(cfg.target_layers.keys())
    gc_orig = GradCAM(model_orig, layer_names)
    gc_abl  = GradCAM(model_abl,  layer_names)
    print(f"  ✓ {layer_names}")

    print("\n[3/4] 加载测试数据...")
    dataset = HanfengDataset(cfg.data_root, cfg.test_mode, get_transforms(cfg.img_size))
    loader  = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f"  ✓ {len(dataset)} 张图像")

    print("\n[4/4] 生成热力图对比图...")
    hw = (cfg.img_size, cfg.img_size)

    for images, masks, meta in tqdm(loader, desc='Processing'):
        images = images.to(cfg.device)
        masks  = masks.to(cfg.device).permute(0, 3, 1, 2)

        img_id = meta['img_id']
        if isinstance(img_id, (list, tuple)):
            img_id = img_id[0]

        img_rgb  = to_rgb(images[0])
        gt       = mask_img(masks)

        cams_orig, out_orig = gc_orig.compute(images, hw)
        cams_abl,  out_abl  = gc_abl.compute(images, hw)

        pred_o = pred_img(out_orig)
        pred_a = pred_img(out_abl)

        # 每个目标层保存一张对比图
        for layer_name, subdir in cfg.target_layers.items():
            save_comparison(
                img_id       = img_id,
                img_rgb      = img_rgb,
                gt           = gt,
                cam_orig     = cams_orig[layer_name],
                cam_abl      = cams_abl[layer_name],
                pred_orig    = pred_o,
                pred_abl     = pred_a,
                layer_label  = subdir.replace('_', ' ').title(),
                out_dir      = os.path.join(cfg.output_dir, subdir),
            )

    gc_orig.remove()
    gc_abl.remove()

    print("\n完成！结果保存在:")
    for subdir in cfg.target_layers.values():
        print(f"  {os.path.join(cfg.output_dir, subdir)}/")


if __name__ == '__main__':
    main()
