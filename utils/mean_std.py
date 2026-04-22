import os
import glob
from PIL import Image
import numpy as np

root = r"D:\github\DSNet-main\data\CrackMap\train\train_img"

# 支持的图片后缀（DRIVE 里也常见 tif/tiff）
exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

files = []
for e in exts:
    files.extend(glob.glob(os.path.join(root, e)))

if not files:
    raise FileNotFoundError(f"在 {root} 下没有找到图片文件，检查路径或后缀是否匹配。")

# 统计量：按 [0,1] 归一化后的每通道 mean/var/std
sum_c = np.zeros(3, dtype=np.float64)
sumsq_c = np.zeros(3, dtype=np.float64)
count = 0  # 总像素数（每通道）

for fp in files:
    img = Image.open(fp).convert("RGB")  # 统一成 3 通道；灰度图会自动复制到 3 通道
    arr = np.asarray(img, dtype=np.float64) / 255.0  # -> [0,1], HWC

    h, w, c = arr.shape
    arr2 = arr.reshape(-1, 3)
    sum_c += arr2.sum(axis=0)
    sumsq_c += (arr2 ** 2).sum(axis=0)
    count += h * w

mean = sum_c / count
var = sumsq_c / count - mean**2
std = np.sqrt(var)

print(f"Images: {len(files)}")
print("Mean  (per-channel, [0,1]):", mean)
print("Var   (per-channel, [0,1]):", var)
print("Std   (per-channel, [0,1]):", std)

# 如果你也想要 0~255 尺度下的均值/方差（可选）
mean_255 = mean * 255.0
var_255 = var * (255.0**2)
std_255 = std * 255.0
print("\nMean  (per-channel, [0,255]):", mean_255)
print("Var   (per-channel, [0,255]):", var_255)
print("Std   (per-channel, [0,255]):", std_255)
