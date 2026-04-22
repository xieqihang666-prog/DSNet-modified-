import cv2
import os
import numpy as np
from tqdm import tqdm

class RobustWeldSeamExtractor:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def process_image(self, img_path):
        # 1. 读取图像
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None

        # 2. 预处理
        # 稍微强一点的高斯模糊，把断裂的纹理模糊到一起
        blurred = cv2.GaussianBlur(img, (5, 5), 0)

        # --- 核心改进 1: 使用 Sobel Y 算子提取横向特征 ---
        # Sobel X=0, Y=1 表示只计算垂直方向的梯度（即检测水平线）
        # 垂直的火花线条在这里几乎会被忽略
        sobel_y = cv2.Sobel(blurred, cv2.CV_16S, 0, 1, ksize=3)
        abs_sobel_y = cv2.convertScaleAbs(sobel_y)

        # 3. 增强对比度 (让暗处的焊缝显现出来)
        # 将梯度图进行线性拉伸，突显边缘
        norm_y = cv2.normalize(abs_sobel_y, None, 0, 255, cv2.NORM_MINMAX)
        
        # 4. 二值化
        # 使用 Otsu 阈值，自适应分割前景
        _, binary = cv2.threshold(norm_y, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # --- 核心改进 2: 强力连接断裂处 (闭运算) ---
        # 使用一个非常宽的核 (比如 30x2)，这会将水平方向距离较近的断点强行连在一起
        # 这一步能找回之前丢失的边界信息
        connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 2))
        connected = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, connect_kernel)

        # 5. 轮廓筛选
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        final_mask = np.zeros_like(binary)
        h_img, w_img = binary.shape

        # 收集所有潜在的焊缝候选者
        candidates = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            
            # 计算长宽比
            aspect_ratio = w / float(h)
            # 计算面积
            area = cv2.contourArea(cnt)

            # 宽松的初筛条件：
            # 1. 只要宽度大于高度 (水平物体)
            # 2. 宽度超过图像宽度的 5% (不至于太碎)
            if aspect_ratio > 2.0 and w > w_img * 0.05:
                candidates.append((cnt, y, w, h, area))

        # --- 核心改进 3: 智能筛选 (位置 + 长度) ---
        # 焊缝通常在火花中间，或者是画面中最显著的水平长条
        # 如果找不到候选，就稍微降低标准
        if not candidates: 
            return final_mask

        # 策略：保留最长的，以及位置接近中间的
        # 按照 (面积 * 长度) 权重排序，取 top k
        candidates.sort(key=lambda c: c[4] * c[2], reverse=True)

        for i, (cnt, y, w, h, area) in enumerate(candidates):
            # 总是保留最大的那个 (大概率是主焊缝)
            if i == 0:
                cv2.drawContours(final_mask, [cnt], -1, 255, -1) # 填充实心
            else:
                # 对于其他的，如果它在垂直方向上离最大的那个很近（属于断裂的部分），也保留
                # 获取最大焊缝的 y 坐标
                main_y = candidates[0][1]
                if abs(y - main_y) < h_img * 0.1: # 如果在主焊缝上下 10% 的范围内
                    cv2.drawContours(final_mask, [cnt], -1, 255, -1)

        # 6. 最后一步：提取细化的骨架/边缘
        # 因为前面用了膨胀连接，线条变粗了，这里提取边缘还原为细线
        # 如果你需要实心掩码，可以注释掉下面这行，直接返回 final_mask
        # 如果你需要像图3那样的轮廓线：
        final_edges = cv2.Canny(final_mask, 50, 150)
        
        # 稍微膨胀一点点，保证线条连续可见 (可选)
        dilate_edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        final_edges = cv2.dilate(final_edges, dilate_edge_kernel, iterations=1)

        return final_edges

    def run(self):
        files = [f for f in os.listdir(self.input_dir) if f.lower().endswith(('.png', '.jpg', '.bmp'))]
        print(f"Processing {len(files)} images...")
        for filename in tqdm(files):
            res = self.process_image(os.path.join(self.input_dir, filename))
            if res is not None:
                cv2.imwrite(os.path.join(self.output_dir, filename), res)
        print("Done.")

if __name__ == "__main__":
    # 请确认输入输出路径正确
    input_path = r"D:\github\DSNet-main\data\hanfeng\images"
    output_path = r"D:\github\DSNet-main\edge\edges"
    
    extractor = RobustWeldSeamExtractor(input_path, output_path)
    extractor.run()