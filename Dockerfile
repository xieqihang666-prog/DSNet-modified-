# FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

# ENV DEBIAN_FRONTEND=noninteractive
# ENV PYTHONUNBUFFERED=1

# # 安装 Python 3.10 和系统依赖
# RUN apt-get update && apt-get install -y \
#     python3.10 \
#     python3.10-dev \
#     python3-pip \
#     libgl1 \
#     libglib2.0-0 \
#     libsm6 \
#     libxext6 \
#     git \
#     wget \
#     && rm -rf /var/lib/apt/lists/*

# RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
#     ln -sf /usr/bin/pip3 /usr/bin/pip

# WORKDIR /app

# # 第一步：单独安装 PyTorch（指定 cu128 源）
# RUN pip install torch==2.9.1 torchvision==0.24.1 \
#     --index-url https://download.pytorch.org/whl/cu128

# # 第二步：安装 mmcv（需要在 mmdet/mmseg 之前装）
# RUN pip install mmcv-full==1.7.2 \
#     -f https://download.openmmlab.com/mmcv/dist/cu128/torch2.9/index.html

# # 第三步：安装其余依赖
# COPY requirements.txt .
# RUN pip install -r requirements.txt \
#     -i https://pypi.tuna.tsinghua.edu.cn/simple \
#     --no-deps mmcv-full || true && \
#     pip install -r requirements.txt \
#     -i https://pypi.tuna.tsinghua.edu.cn/simple

# # 复制项目代码（数据集、权重通过挂载传入）
# COPY . .

# CMD ["python", "train_dsnet.py"]

FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# 换成阿里云 apt 源，解决国内访问 ubuntu 官方源慢/失败的问题
RUN sed -i 's|http://archive.ubuntu.com|http://mirrors.aliyun.com|g' /etc/apt/sources.list && \
    sed -i 's|http://security.ubuntu.com|http://mirrors.aliyun.com|g' /etc/apt/sources.list

# 安装系统依赖（PyTorch、Python、CUDA 已经预装好了）
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# # 第一步：安装 mmcv（需要在 mmdet/mmseg 之前装）
# RUN pip install mmcv-full==1.7.2 \
#     -f https://download.openmmlab.com/mmcv/dist/cu128/torch2.9/index.html

# 第二步：安装其余依赖
COPY requirements.txt .

RUN pip install -r requirements.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple 

# 第三步：复制项目代码（数据集、权重通过挂载传入）

COPY . .

CMD ["python", "train_dsnet.py"]

