# Fully Convolutional Siamese Networks Baseline

这是一个面向学习和复现实验流程的 FC-Siamese 变化检测基线。项目保留论文中的
FC-EF、FC-Siam-conc 和 FC-Siam-diff 三种网络，把原始 notebook 风格代码整理成
接近 `Pytorch_Segformer` 的配置驱动工程结构。

目标是跑通 OSCD 双时相变化检测流程：读取 Sentinel-2 多波段影像、对齐不同空间
分辨率、裁剪 patch、训练像素级二分类模型、整景评估并保存二值变化图。它不是为了
一次性追求论文最佳指标，也没有加入复杂训练框架。

## 项目结构

- `configs/`: YAML 实验配置，三种模型配置都继承 `_base_.yaml`。
- `data_process/dataset.py`: 读取 OSCD 场景、选择波段、对齐影像尺寸、生成 patch。
- `data_process/transforms.py`: 对 `image1`、`image2` 和 `mask` 做同步空间增强。
- `data_process/builder.py`: 根据配置创建训练 DataLoader 和验证数据集。
- `models/`: 保存 FC-EF、FC-Siam-conc、FC-Siam-diff 三个网络实现。
- `utils/config.py`: 读取并合并 YAML 配置。
- `utils/model_utils.py`: 校验模型名和波段组合，并按配置创建模型。
- `utils/metrics.py`: 计算 TP、TN、FP、FN、Accuracy、Precision、Recall、Dice 和 Kappa。
- `utils/checkpoint.py`: 统一保存和加载模型权重。
- `train.py`: 配置驱动训练入口。
- `eval.py`: 独立整景评估入口。
- `infer.py`: 独立推理入口，输出 0/255 二值变化图。

## 数据目录

默认假设数据放在 `./OSCD/`。当前代码会自动识别官方 OSCD 解压结构：

```text
OSCD/
  Onera Satellite Change Detection dataset - Images/
    train.txt
    test.txt
    city_name/
      imgs_1_rect/
      imgs_2_rect/
  Onera Satellite Change Detection dataset - Train Labels/
    city_name/cm/cm.png
  Onera Satellite Change Detection dataset - Test Labels/
    city_name/cm/cm.png
```

详细的数据结构、波段含义和处理流程见 [docs/OSCD_DATASET_GUIDE.md](docs/OSCD_DATASET_GUIDE.md)。

## 环境

先安装与你 CUDA 版本匹配的 PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
```

图像读写使用 Pillow，避免在不同平台上额外依赖较重的图像处理库。

## 训练

```bash
python train.py --config configs/fc_siam_diff.yaml
```

如果只想在 CPU 上检查流程：

```bash
python train.py --config configs/fc_siam_diff.yaml --device cpu
```

## 评估

```bash
python eval.py ^
  --config configs/fc_siam_diff.yaml ^
  --checkpoint checkpoints/fc_siam_diff/best.pth
```

输出指标是 JSON，包含 Dice、Precision、Recall、Accuracy 和 Kappa 等像素级指标。

## 推理

```bash
python infer.py ^
  --config configs/fc_siam_diff.yaml ^
  --checkpoint checkpoints/fc_siam_diff/best.pth ^
  --output-dir predictions/fc_siam_diff
```

预测结果是普通 PNG：白色像素表示变化，黑色像素表示未变化。

## 配置选择

```bash
python train.py --config configs/fc_ef.yaml
python train.py --config configs/fc_siam_conc.yaml
python train.py --config configs/fc_siam_diff.yaml
```

`model.band_set` 支持 `rgb`、`rgbnir`、`leq20` 和 `all`。默认 `all` 使用 13 个
Sentinel-2 波段，其中 20 米和 60 米波段会被重采样到 10 米网格。

## 注释说明

项目代码使用中文解释关键流程，尤其是波段对齐、标签处理、双时相同步增强、
整景分块推理和指标累计。简单导入和显而易见的赋值不做机械逐行注释，以保证代码
仍然好读。
