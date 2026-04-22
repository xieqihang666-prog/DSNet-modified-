"""
DRIVE 视网膜血管分割测试脚本
数据集: DRIVE (Digital Retinal Images for Vessel Extraction)
模型:   SLEUNet

评估指标（均在 FOV mask 内计算，排除圆形以外无效像素）:
  - F1 Score     : 2*TP / (2*TP + FP + FN)
  - Sensitivity  : TP / (TP + FN)   — 也称 Recall / Se
  - Specificity  : TN / (TN + FP)   — 也称 Sp
  - Accuracy     : (TP + TN) / (TP + TN + FP + FN)
  - AUC          : ROC 曲线下面积（用 sigmoid 概率值计算，非二值化）
  - Conn.        : 连通性得分 — GT 中被正确检测到的连通血管段比例

注:
  - 所有指标均在 FOV mask（mask/）区域内计算，避免背景像素干扰
  - AUC 需要 sklearn，Conn. 需要 skimage
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import time
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from thop import profile

from sklearn.metrics import roc_auc_score
from skimage.measure import label as sk_label

from models.UNeXt.SLE_UNet import SLEUNet

from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2


# ======================================================================
# 配置
# ======================================================================
class TestConfig:
    data_root  = r"D:\Data\DRIVE"
    test_mode  = "test"           # test 或 training

    # 模型（与训练脚本一致）
    input_channels = 3
    num_classes    = 1
    img_size       = 224

    model_path = "./checkpoints/unext_stripe_continuity_drive/best.pth"
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    save_dir         = "./results/drive"
    save_predictions = True
    save_comparisons = True


# ======================================================================
# 预处理（与训练一致）
# ======================================================================
def get_test_transform(img_size=224):
    return Compose([
        Resize(img_size, img_size),
        Normalize(mean=[0.485, 0.456, 0.406],
                  std=[0.229, 0.224, 0.225],
                  max_pixel_value=255.0),
        ToTensorV2()
    ])


# ======================================================================
# DRIVE 数据加载（同时读 image / gt / fov_mask）
# ======================================================================
def load_drive_samples(data_root, mode='test'):
    """
    返回: list of dict
        img_path, gt_path, fov_path, img_id
    """
    img_dir = os.path.join(data_root, mode, 'images')
    gt_dir  = os.path.join(data_root, mode, '1st_manual')
    fov_dir = os.path.join(data_root, mode, 'mask')

    samples = []
    for fname in sorted(os.listdir(img_dir)):
        img_id = fname.split('_')[0]          # '01_test.tif' → '01'
        gt_name  = f'{img_id}_manual1.gif'
        fov_name = f'{img_id}_{mode}_mask.gif'

        img_path = os.path.join(img_dir, fname)
        gt_path  = os.path.join(gt_dir,  gt_name)
        fov_path = os.path.join(fov_dir, fov_name)

        if not os.path.exists(gt_path) or not os.path.exists(fov_path):
            print(f"  警告: 跳过 {img_id}（找不到 GT 或 FOV mask）")
            continue

        samples.append({
            'img_id':   img_id,
            'img_path': img_path,
            'gt_path':  gt_path,
            'fov_path': fov_path,
        })

    print(f"✓ 加载 {len(samples)} 个测试样本（mode={mode}）")
    return samples


# ======================================================================
# 逐像素指标计算（在 FOV mask 内）
# ======================================================================
def compute_metrics_within_fov(prob_map, gt_binary, fov_mask):
    """
    参数:
        prob_map   : np.float32, (H, W), sigmoid 概率值 [0, 1]
        gt_binary  : np.uint8,  (H, W), 0 or 1
        fov_mask   : np.uint8,  (H, W), 0 or 255
    返回: dict 包含所有指标
    """
    # ── 仅在 FOV 内计算 ────────────────────────────────────────────────
    fov = fov_mask > 0                     # bool mask
    prob_roi = prob_map[fov]               # 1D, float
    gt_roi   = gt_binary[fov].astype(bool) # 1D, bool

    pred_roi = prob_roi > 0.5              # 1D, bool (二值化)

    TP = np.sum( pred_roi &  gt_roi)
    TN = np.sum(~pred_roi & ~gt_roi)
    FP = np.sum( pred_roi & ~gt_roi)
    FN = np.sum(~pred_roi &  gt_roi)

    eps = 1e-8
    sensitivity  = TP / (TP + FN + eps)
    specificity  = TN / (TN + FP + eps)
    accuracy     = (TP + TN) / (TP + TN + FP + FN + eps)
    f1           = 2 * TP / (2 * TP + FP + FN + eps)
    iou          = TP / (TP + FP + FN + eps)

    # AUC（需要 sklearn）
    try:
        auc = roc_auc_score(gt_roi.astype(int), prob_roi)
    except Exception:
        auc = float('nan')

    # Conn. — 连通性得分
    # 定义: GT 中每个连通血管段，若预测中有至少 1 个像素与其重叠，则视为"检测到"
    # Conn. = 检测到的 GT 连通段数 / GT 总连通段数
    conn = compute_connectivity(pred_roi, gt_roi, fov)

    return {
        'F1':          f1,
        'Sensitivity': sensitivity,
        'Specificity': specificity,
        'Accuracy':    accuracy,
        'AUC':         auc,
        'Conn':        conn,
        'IoU':         iou,
        'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN,
    }


def compute_connectivity(pred_roi_1d, gt_roi_1d, fov_mask_2d):
    """
    在完整 2D 图上计算连通性，避免展平后丢失空间信息
    pred_roi_1d, gt_roi_1d : 1D bool（FOV 内像素）
    fov_mask_2d            : 2D bool（原始 FOV mask）
    """
    H, W = fov_mask_2d.shape

    # 还原为 2D（非 FOV 内置 False）
    pred_2d = np.zeros((H, W), dtype=bool)
    gt_2d   = np.zeros((H, W), dtype=bool)
    pred_2d[fov_mask_2d] = pred_roi_1d
    gt_2d[fov_mask_2d]   = gt_roi_1d

    # 对 GT 做连通区域标记
    gt_labeled = sk_label(gt_2d, connectivity=2)
    n_gt_cc = gt_labeled.max()           # GT 连通段总数

    if n_gt_cc == 0:
        return 1.0                        # GT 无血管，定义为满分

    detected = 0
    for cc_id in range(1, n_gt_cc + 1):
        cc_mask = gt_labeled == cc_id
        if np.any(pred_2d & cc_mask):     # 预测中有任意像素与该段重叠
            detected += 1

    return detected / n_gt_cc


# ======================================================================
# 保存可视化
# ======================================================================
def save_visualizations(img_bgr, gt_binary, pred_binary, prob_map,
                        fov_mask, img_id, cfg):
    """保存预测图、四联图、彩色差异图"""
    H_orig, W_orig = gt_binary.shape

    # ── 预测二值图 ────────────────────────────────────────────────────
    pred_path = os.path.join(cfg.save_dir, 'predictions', f'{img_id}_pred.png')
    os.makedirs(os.path.dirname(pred_path), exist_ok=True)
    cv2.imwrite(pred_path, (pred_binary * 255).astype(np.uint8))

    # ── 彩色差异图 (TP=绿, FP=红, FN=蓝, mask外=灰) ──────────────────
    diff_img = np.zeros((H_orig, W_orig, 3), dtype=np.uint8)
    diff_img[(pred_binary == 1) & (gt_binary == 1)] = [0,   255,   0]  # TP: 绿
    diff_img[(pred_binary == 1) & (gt_binary == 0)] = [0,     0, 255]  # FP: 红
    diff_img[(pred_binary == 0) & (gt_binary == 1)] = [255,   0,   0]  # FN: 蓝
    diff_img[fov_mask == 0] = [40, 40, 40]                              # FOV外: 深灰

    diff_path = os.path.join(cfg.save_dir, 'differences', f'{img_id}_diff.png')
    os.makedirs(os.path.dirname(diff_path), exist_ok=True)
    cv2.imwrite(diff_path, diff_img)

    # ── 四联对比图 ─────────────────────────────────────────────────────
    if cfg.save_comparisons:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        # FOV 外压暗
        img_show = img_rgb.copy()
        img_show[fov_mask == 0] = (img_show[fov_mask == 0] * 0.2).astype(np.uint8)

        fig, axes = plt.subplots(1, 5, figsize=(22, 4))

        axes[0].imshow(img_show)
        axes[0].set_title('Input (FOV)')
        axes[0].axis('off')

        axes[1].imshow(fov_mask, cmap='gray')
        axes[1].set_title('FOV Mask')
        axes[1].axis('off')

        axes[2].imshow(gt_binary, cmap='gray')
        axes[2].set_title('GT Vessels')
        axes[2].axis('off')

        axes[3].imshow(pred_binary, cmap='gray')
        axes[3].set_title('Prediction')
        axes[3].axis('off')

        axes[4].imshow(cv2.cvtColor(diff_img, cv2.COLOR_BGR2RGB))
        axes[4].set_title('Diff (G=TP R=FP B=FN)')
        axes[4].axis('off')

        plt.tight_layout()
        comp_path = os.path.join(cfg.save_dir, 'comparisons',
                                 f'{img_id}_compare.png')
        os.makedirs(os.path.dirname(comp_path), exist_ok=True)
        plt.savefig(comp_path, dpi=100, bbox_inches='tight')
        plt.close()


# ======================================================================
# 主测试函数
# ======================================================================
@torch.no_grad()
def test(cfg):
    os.makedirs(cfg.save_dir, exist_ok=True)

    print("=" * 80)
    print("DRIVE 视网膜血管分割测试 — SLEUNet")
    print("=" * 80)
    print(f"设备: {cfg.device}")
    print(f"模型路径: {cfg.model_path}")
    print(f"输入尺寸: {cfg.img_size}×{cfg.img_size}")
    print(f"评估集: {cfg.test_mode}")
    print("=" * 80)

    # ── 1. 加载模型 ──────────────────────────────────────────────────
    print("\n[1/4] 加载模型...")
    model = SLEUNet(
        num_classes=cfg.num_classes,
        input_channels=cfg.input_channels,
        img_size=cfg.img_size
    ).to(cfg.device)

    ckpt = torch.load(cfg.model_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    epoch     = ckpt.get('epoch', 'N/A')
    best_dice = ckpt.get('best_dice', 0.0)
    print(f"✓ Epoch: {epoch}  Best Dice: {best_dice:.4f}")

    # GFLOPs & 参数量
    dummy = torch.randn(1, cfg.input_channels, cfg.img_size, cfg.img_size).to(cfg.device)
    macs, _ = profile(model, inputs=(dummy,), verbose=False)
    gflops   = (macs * 2) / 1e9
    n_params = sum(p.numel() for p in model.parameters())
    print(f"✓ GFLOPs: {gflops:.3f}G  |  参数量: {n_params/1e6:.2f}M")

    # ── 2. 数据 ───────────────────────────────────────────────────────
    print("\n[2/4] 加载测试数据...")
    samples   = load_drive_samples(cfg.data_root, cfg.test_mode)
    transform = get_test_transform(cfg.img_size)
    warmup_n  = min(3, len(samples))

    # ── 3. 推理 ───────────────────────────────────────────────────────
    print("\n[3/4] 推理中...")
    infer_time   = 0.0
    infer_images = 0

    all_metrics  = []
    per_img_rows = []   # for CSV

    pbar = tqdm(samples, desc='Testing')
    for idx, sample in enumerate(pbar):
        img_id   = sample['img_id']
        img_bgr  = cv2.imread(sample['img_path'])
        gt_gray  = cv2.imread(sample['gt_path'],  cv2.IMREAD_GRAYSCALE)  # 0/255
        fov_gray = cv2.imread(sample['fov_path'], cv2.IMREAD_GRAYSCALE)  # 0/255
        H_orig, W_orig = gt_gray.shape

        # 预处理
        augmented = transform(image=img_bgr)
        img_tensor = augmented['image'].unsqueeze(0).to(cfg.device)  # (1,3,H,W)

        # GPU 预热
        if idx < warmup_n:
            _ = model(img_tensor)

        if cfg.device.startswith('cuda'):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        logits = model(img_tensor)          # (1, 1, img_size, img_size)

        if cfg.device.startswith('cuda'):
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        infer_time   += (t1 - t0)
        infer_images += 1

        # 将预测还原到原始分辨率
        prob_resized = torch.nn.functional.interpolate(
            torch.sigmoid(logits),
            size=(H_orig, W_orig),
            mode='bilinear',
            align_corners=False
        )[0, 0].cpu().numpy()              # (H_orig, W_orig), float

        pred_binary = (prob_resized > 0.5).astype(np.uint8)  # 0/1
        gt_binary   = (gt_gray > 0).astype(np.uint8)         # 0/1

        # 计算指标（全在 FOV 内）
        m = compute_metrics_within_fov(prob_resized, gt_binary, fov_gray)
        all_metrics.append(m)

        per_img_rows.append(
            f"{img_id},{m['F1']:.4f},{m['Sensitivity']:.4f},"
            f"{m['Specificity']:.4f},{m['Accuracy']:.4f},"
            f"{m['AUC']:.4f},{m['Conn']:.4f},{m['IoU']:.4f}\n"
        )

        pbar.set_postfix({
            'F1':  f"{m['F1']:.4f}",
            'AUC': f"{m['AUC']:.4f}",
            'Acc': f"{m['Accuracy']:.4f}",
        })

        # 保存可视化
        if cfg.save_predictions:
            save_visualizations(img_bgr, gt_binary, pred_binary,
                                prob_resized, fov_gray, img_id, cfg)

    # ── 4. 汇总 ───────────────────────────────────────────────────────
    fps    = infer_images / infer_time
    lat_ms = (infer_time / infer_images) * 1000

    def avg(key): return np.mean([m[key] for m in all_metrics])
    def std(key): return np.std ([m[key] for m in all_metrics])

    results = {
        'F1':          (avg('F1'),          std('F1')),
        'Sensitivity': (avg('Sensitivity'), std('Sensitivity')),
        'Specificity': (avg('Specificity'), std('Specificity')),
        'Accuracy':    (avg('Accuracy'),    std('Accuracy')),
        'AUC':         (avg('AUC'),         std('AUC')),
        'Conn':        (avg('Conn'),        std('Conn')),
        'IoU':         (avg('IoU'),         std('IoU')),
    }

    print(f"\n✓ FPS: {fps:.2f}  |  Latency: {lat_ms:.2f} ms")
    print("\n" + "=" * 80)
    print("DRIVE 测试结果（FOV mask 内评估）")
    print("=" * 80)
    print(f"{'指标':<14} {'均值':>8}  {'±std':>8}")
    print("-" * 35)
    for k, (mean_v, std_v) in results.items():
        print(f"{k:<14} {mean_v:>8.4f}  {std_v:>8.4f}")
    print("=" * 80)

    # ── 论文风格表格行 ────────────────────────────────────────────────
    print("\n论文表格格式（Method | Year | Conn. | F1 | Se | Sp | Acc | AUC）:")
    print("-" * 80)
    print(f"{'SLEUNet':<12} | {'2024':<4} | "
          f"{results['Conn'][0]:.4f} | "
          f"{results['F1'][0]:.4f} | "
          f"{results['Sensitivity'][0]:.4f} | "
          f"{results['Specificity'][0]:.4f} | "
          f"{results['Accuracy'][0]:.4f} | "
          f"{results['AUC'][0]:.4f}")
    print("-" * 80)

    # ── 保存 per-image CSV ────────────────────────────────────────────
    csv_path = os.path.join(cfg.save_dir, 'metrics_per_image.csv')
    with open(csv_path, 'w') as f:
        f.write("ImageID,F1,Sensitivity,Specificity,Accuracy,AUC,Conn,IoU\n")
        f.writelines(per_img_rows)
    print(f"\n✓ 每张图指标: {csv_path}")

    # ── 保存汇总 TXT ──────────────────────────────────────────────────
    txt_path = os.path.join(cfg.save_dir, 'test_results.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("DRIVE 视网膜血管分割测试结果\n")
        f.write("=" * 60 + "\n\n")
        f.write("模型: SLEUNet\n")
        f.write(f"输入尺寸: {cfg.img_size}×{cfg.img_size}\n")
        f.write(f"GFLOPs:   {gflops:.3f}G\n")
        f.write(f"参数量:   {n_params/1e6:.2f}M\n")
        f.write(f"FPS:      {fps:.2f}\n")
        f.write(f"Latency:  {lat_ms:.2f} ms\n")
        f.write(f"测试集:   {cfg.test_mode} ({len(samples)} 张)\n")
        f.write(f"评估方式: FOV mask 内逐像素计算\n\n")
        f.write("=" * 60 + "\n")
        f.write(f"{'指标':<14} {'均值':>8}  {'±std':>8}\n")
        f.write("-" * 35 + "\n")
        for k, (mean_v, std_v) in results.items():
            f.write(f"{k:<14} {mean_v:>8.4f}  {std_v:>8.4f}\n")
        f.write("=" * 60 + "\n\n")
        f.write("论文表格行:\n")
        f.write(f"SLEUNet | 2024 | "
                f"Conn={results['Conn'][0]:.4f} | "
                f"F1={results['F1'][0]:.4f} | "
                f"Se={results['Sensitivity'][0]:.4f} | "
                f"Sp={results['Specificity'][0]:.4f} | "
                f"Acc={results['Accuracy'][0]:.4f} | "
                f"AUC={results['AUC'][0]:.4f}\n")
    print(f"✓ 汇总结果:   {txt_path}")

    if cfg.save_predictions:
        print(f"✓ 预测图:     {os.path.join(cfg.save_dir, 'predictions')}")
    if cfg.save_comparisons:
        print(f"✓ 对比图:     {os.path.join(cfg.save_dir, 'comparisons')}")
    print(f"✓ 差异图:     {os.path.join(cfg.save_dir, 'differences')}")

    return results


# ======================================================================
# 入口
# ======================================================================
def main():
    cfg = TestConfig()

    if not os.path.exists(cfg.model_path):
        print(f"❌ 模型文件不存在: {cfg.model_path}")
        print("请先运行训练脚本: python train_unext_stripe_continuity.py")
        return

    test(cfg)


if __name__ == '__main__':
    main()
