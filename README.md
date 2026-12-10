# CerviCFM 单图推理：特征提取 + PCA 热力图

本目录是一份可独立运行的推理项目，用于加载自训练的细胞 DINOv3 ViT-L/16 模型 CerviCFM（权重为 `teacher_checkpoint.pth`）。
给定任意图片路径，脚本会输出：

1. **图像特征**：CLS token 全局特征及 14×14 个 patch token 特征；
2. **特征维数**：1024（CLS 特征 `[1024]`，patch 特征 `[196, 1024]`）；
3. **PCA 热力图**：patch 特征的主成分分析（PCA）可视化图，与原图并排保存。

模型加载、预处理和热力图方法与主项目中的 `extract_features_benchmark2.py`、`visualize_heatmaps_7models_2.py` 保持一致。

## 目录结构

```
infer/
├── infer_CerviCFM.py                  # 推理入口脚本
├── configs/
│   └── vitl_im1k_lin834.yaml          # 训练时的模型结构配置
├── weights/
│   └── teacher_checkpoint.pth        # 模型权重（1.4 GB，需手动放置）
├── dinov3/                            # DINOv3 模型定义包（独立副本）
├── 2304179_C000082C_216.jpg           # 示例图片
├── output/                            # 推理输出（默认）
│   └── 2304179_C000082C_216_heatmap.png           # 示例结果
├── requirements.txt
├── LICENSE.md                         # DINOv3 License
└── README.md
```

## 环境安装

Python 3.10 及以上版本（DINOv3 依赖 PyTorch ≥ 2.1）。

```bash
pip install -r requirements.txt
```

有 NVIDIA GPU 时请安装 CUDA 版 PyTorch；没有 GPU 时 CPU 也可以运行。

## 权重放置

`weights/teacher_checkpoint.pth` 体积为 1.4 GB，超过 GitHub 单文件限制，因此未纳入版本管理。
使用前请把主项目 `model_weights/teacher_checkpoint.pth` 复制到 `weights/` 目录下，或通过 `--weights` 指定任意路径。

## 使用方法

在本目录下运行：

```bash
# 使用自带示例图片
python infer_CerviCFM.py

# 任意图片路径
python infer_CerviCFM.py D:\path\to\any\cell.png

# 指定输出目录
python infer_CerviCFM.py cell.jpg --output output2

# 指定设备（默认：有 CUDA 则用 GPU，否则用 CPU）
python infer_CerviCFM.py cell.jpg --device cpu

# 只提取特征，不生成热力图
python infer_CerviCFM.py cell.jpg --no-heatmap
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `image` | `2304179_C000082C_216.jpg` | 输入图片路径（jpg / png / bmp / tif 等） |
| `--config` | `configs/vitl_im1k_lin834.yaml` | 模型结构配置 |
| `--weights` | `weights/teacher_checkpoint.pth` | 模型权重 |
| `--output` | `output` | 输出目录 |
| `--device` | `auto` | `auto` / `cuda` / `cpu` |
| `--no-heatmap` | 关闭 | 只提取特征 |
| `--vis-size` | `448` | 热力图前向时图片的短边大小（patch size 的整数倍）。调大后网格更细，但小图会被放大过多，高亮区域会向外扩大（见方法说明） |
| `--max-patches` | `4096` | 热力图前向的 patch 数上限，特别狭长的图片会自动缩小 |

## 输出说明

对输入图片 `<name>.<ext>`，输出目录下生成 3 个文件：

| 文件 | 内容 |
| --- | --- |
| `<name>_features.pt` | 字典（`torch.save`）：`cls_feature` `[1024]`、`patch_features` `[196, 1024]`、`feature_dim`（=1024）、`patch_grid`（=(14, 14)）、`input_size`（=(224, 224)）、`image`、`model` |
| `<name>_cls_feature.npy` | CLS 特征的 NumPy 数组 `[1024]`，可直接 `np.load` 读取 |
| `<name>_heatmap.png` | 原图（左）与 PCA 热力图（右）的并排图，两个面板均保持原图尺寸 |

读取特征的示例：

```python
import numpy as np
import torch

data = torch.load("output/2304179_C000082C_216_features.pt", weights_only=True)
print(data["feature_dim"])        # 1024
print(data["cls_feature"].shape)  # torch.Size([1024])
print(data["patch_features"].shape)  # torch.Size([196, 1024])

cls = np.load("output/2304179_C000082C_216_cls_feature.npy")  # (1024,)
```

## 示例结果

以示例图片 `2304179_C000082C_216.jpg`（216×216）为例，控制台输出：

```
INFO Image: ...\2304179_C000082C_216.jpg (size 216x216, device: cpu)
INFO Feature dim: 1024
INFO CLS feature shape: (1024,), L2 norm 21.9238
INFO Patch features shape: (196, 1024) (grid 14x14, input (224, 224))
INFO Saved features to ...\output\2304179_C000082C_216_features.pt
INFO Saved CLS feature to ...\output\2304179_C000082C_216_cls_feature.npy
INFO PCA heatmap: 448 shorter-edge pass, 438x250 figure
INFO Saved PCA heatmap to ...\output\2304179_C000082C_216_heatmap.png
```

- 特征维数：**1024**
- CLS 特征：`[1024]`；patch 特征：`[196, 1024]`（14×14 网格）
- 热力图网格：示例图为 28×28 个 patch，与论文图表相同；示例图整张耗时约 4 秒（CPU）
- 正确性校验：本脚本在 CPU（fp32）上得到的 CLS 特征，与基准实验在服务器 GPU（bf16 autocast）上对同一张图提取并保存的特征相比，余弦相似度为 0.99994，差异仅来自精度不同。

PCA 热力图结果（左：原图，右：热力图）：

![PCA heatmap](output/2304179_C000082C_216_heatmap.png)

## 方法说明

- **模型加载**：由 `configs/vitl_im1k_lin834.yaml` 构建 ViT-L/16，读取 checkpoint 中的 `teacher` 条目并去掉 `module.` / `backbone.` 前缀后加载。加载链路与官方 `build_model_for_eval` 相同（meta 设备构建 → `to_empty` → 加载权重），区别仅在于目标设备可作为参数传入，因此在没有 GPU 的机器上也能运行。
- **特征提取**：预处理为 `Resize(256, bicubic)` + `CenterCrop(224)` + ImageNet 归一化，取 `forward_features()` 输出的 `x_norm_clstoken`（全局特征）和 `x_norm_patchtokens`（patch 特征），与基准实验的特征提取流程一致。
- **PCA 热力图**：与论文图表脚本 `visualize_heatmaps_7models_2.py` 的渲染流程相同（在示例图上逐像素比对结果一致）。模型采用 RoPE 位置编码，支持任意长宽的输入，因此保持原图长宽比把短边缩放到 448（两边均取 16 的整数倍，不裁剪）。对 patch 特征做主成分分析 `PCA(n_components=3, whiten=True)`，把前三个主成分用 `sigmoid(x * 2.0)` 映射为 RGB 颜色，再以最近邻插值放大回原图尺寸。颜色相近的区域表示模型提取到的特征相近。它不是 Transformer 的注意力权重，因此图中只有颜色差异，没有数值含义。
- 分辨率与高亮范围的关系：把 `--vis-size` 调大可以得到更细的网格，但小图会被放大很多，超出了模型训练时看到的尺度，细胞周围的背景也会被当成目标，高亮区域因此比真实细胞大。在示例图上测得的高亮面积与真实染色面积之比：448 时为 0.98，672 时为 1.20，896 时为 1.32。因此默认使用 448。
- **精度**：GPU 上按配置使用 bf16 autocast（与基准实验相同）；CPU 上使用 fp32。

## 许可证

`dinov3/` 目录下的代码遵循 DINOv3 License，详见 `LICENSE.md`。
