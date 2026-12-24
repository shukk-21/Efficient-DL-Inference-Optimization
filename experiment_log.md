# 深度学习模型压缩与推理加速 — 实验日志

## 0. 实验硬件与软件环境
* **GPU:** NVIDIA GeForce RTX 4060 (8GB)
* **OS:** Windows (Local)
* **Framework:** PyTorch (CUDA 12.1), Python 3.10
* **Profiling Tools:** torchprofile, PyTorch Profiler

---

## 1. 核心优化进度总览（持续更新）
> 注：此表用于汇总各阶段优化效果，后续复试 PPT 直接引用。

| 阶段 / 方法 | 模型 | 参数量 (#Params) | 计算量 (#MACs) | 模型体积 (MB) | Top-1 准确率 (%) | 单次推理延迟 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Lab 0)** | VGG-11 (FP32) | 9.23 M | 606.16 M | ~35.2 MB | [92.5999984741211] | 待 Lab 1 补测 |
| **Pruning (Lab 2)** | VGG-11 (Pruned) | - | - | - | - | - |
| **Quantization (Lab 4)** | VGG-11 (INT8/INT4) | - | - | - | - | - |

---

## 2. Lab 0: 基线模型搭建与效率评估 (Baseline)
* **日期:** 2026-12-24
* **数据集:** CIFAR-10 (3×32×32, 10 classes)
* **训练配置:** Batch Size = 512, Epochs = 20, SGD (lr=0.4, momentum=0.9, weight_decay=5e-4), Piecewise Linear LR (前 30% Warmup，后 70% 线性衰减)

### 实验结果
* **最佳测试集准确率:** `[填入你的最高准确率，例如 92.85%]`（出现在第 `[X]` 个 Epoch）
* **总训练耗时:** `[填入大概耗时，例如 3分20秒]`
* **理论资源核算:**
  * 参数量：`9,228,362` (~9.23M)，在 FP32 精度下（每参数 4 Bytes）仅权重即占用约 `35.2 MB` 显存。
  * 单张图片前向计算量：`606,164,480` (~606.16M MACs ≈ 1.21G FLOPs)。

### 核心技术与工程笔记
1. **全局平均池化（GAP）降参：** 在 `VGG.forward()` 中，经过 4 次下采样后的特征图尺寸为 `(N, 512, 2, 2)`。使用 `x.mean([2, 3])` 替代直接 `Flatten`，将全连接层输入维度从 2048 压缩至 512，显著减少了分类头的参数量与过拟合风险。
2. **数据加载与推理优化：** `DataLoader` 开启 `pin_memory=True` 加速 CPU 到 GPU 的数据搬运；验证与推理阶段配合 `model.eval()` 与 `@torch.inference_mode()` 关闭梯度图构建，降低显存峰值。
3. **本地环境迁移：** 完成了从 Colab 脚本到本地 Windows + Conda 独立环境的迁移，并配置 `.gitignore` 屏蔽数据集与权重文件。
