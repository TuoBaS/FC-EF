# OSCD 数据集与数据处理说明

这份说明面向第一次跑变化检测实验的读者，解释 OSCD 数据从磁盘路径进入模型之前，
会经历哪些步骤。

## 1. 数据集是什么

OSCD 全称是 Onera Satellite Change Detection dataset。它用于城市变化检测：
给定同一个城市两个不同日期的 Sentinel-2 遥感影像，模型需要判断每个像素是否发生
变化。

一个样本不是普通 RGB 图片，而是：

- `image1`: 早期时相的遥感影像
- `image2`: 后期时相的遥感影像
- `mask`: 变化标签，0 表示未变化，1 表示变化

模型看到的是同一个地理位置的两张图。变化检测的核心要求是：`image1`、`image2`
和 `mask` 必须严格使用同一套像素坐标。

## 2. 当前本地目录结构

你的 `OSCD` 目录是官方解压结构：

```text
OSCD/
  Onera Satellite Change Detection dataset - Images/
    train.txt
    test.txt
    city_name/
      imgs_1/
      imgs_1_rect/
      imgs_2/
      imgs_2_rect/
      pair/
  Onera Satellite Change Detection dataset - Train Labels/
    city_name/
      cm/
        cm.png
        city_name-cm.tif
  Onera Satellite Change Detection dataset - Test Labels/
    city_name/
      cm/
        cm.png
        city_name-cm.tif
```

代码会自动识别这个结构，不需要你手动复制 `train.txt` 或移动标签。

## 3. train/test 划分

OSCD 官方把城市划分写在影像目录下：

- `train.txt`: 训练城市
- `test.txt`: 测试城市

训练集包含 14 个城市：

```text
aguasclaras, bercy, bordeaux, nantes, paris, rennes, saclay_e,
abudhabi, cupertino, pisa, beihai, hongkong, beirut, mumbai
```

测试集包含 10 个城市：

```text
brasilia, montpellier, norcia, rio, saclay_w, valencia,
dubai, lasvegas, milano, chongqing
```

`OSCDDataset(root="OSCD", split="train")` 会读取训练城市；`split="test"` 会读取测试城市。

## 4. Sentinel-2 波段是什么

普通图片通常是 3 个通道：R、G、B。Sentinel-2 遥感影像有更多波段，本项目支持：

- `rgb`: B04、B03、B02，也就是红、绿、蓝
- `rgbnir`: RGB 加 B08 近红外
- `leq20`: 10 米和 20 米分辨率波段
- `all`: OSCD 的 13 个波段

代码里的通道顺序不是随便排的。以 `rgb` 为例：

```text
B04 -> 红光
B03 -> 绿光
B02 -> 蓝光
```

读取后会堆叠成 NumPy 的 `[H, W, C]`，例如 RGB 是 `[高度, 宽度, 3]`，然后再转换成
PyTorch 卷积需要的 `[C, H, W]`。

## 5. 为什么优先读取 rect 目录

OSCD 每个城市有四个影像目录：

```text
imgs_1       早期原始多分辨率波段
imgs_2       后期原始多分辨率波段
imgs_1_rect  早期已配准、已重采样到 10 米网格的波段
imgs_2_rect  后期已配准、已重采样到 10 米网格的波段
```

第一次跑实验时，优先使用 `imgs_1_rect` 和 `imgs_2_rect`。原因是它们已经由官方处理为
相同空间网格，减少你在重采样和配准上踩坑。

配置项：

```yaml
data:
  use_rectified: true
```

如果某个数据目录没有 rect 文件夹，代码会回退到 `imgs_1` 和 `imgs_2`，并按实际尺寸
把波段重采样到 B04 的 10 米网格。

## 6. 一张遥感图进入模型前发生了什么

流程如下：

```mermaid
flowchart TD
  A["传入 root=OSCD"] --> B["自动识别官方三目录结构"]
  B --> C["读取 train.txt/test.txt 得到城市名"]
  C --> D["进入某个城市目录"]
  D --> E["读取 image1 的多个 Sentinel-2 波段"]
  D --> F["读取 image2 的多个 Sentinel-2 波段"]
  E --> G["统一波段空间尺寸并堆叠成 HWC"]
  F --> G
  G --> H["按整幅时相做标准化"]
  D --> I["读取 cm/cm.png 并转成 0/1 mask"]
  H --> J["HWC 转成 PyTorch CHW"]
  I --> K["生成 patch 坐标"]
  J --> L["按相同 rows/cols 裁剪 image1、image2、mask"]
  K --> L
  L --> M["同步随机翻转/旋转"]
  M --> N["送入模型"]
```

## 7. patch 是什么

OSCD 场景通常很大，不能每次都把完整城市图直接作为一个训练样本。因此训练时会把
大图切成小块，也就是 patch。

例如：

```yaml
patch_size: 96
stride: null
```

当 `stride` 为 `null` 时，代码使用 `patch_size // 2 - 1`，也就是相邻 patch 有重叠。
重叠可以让模型看到更多边界区域。最后一块 patch 会贴住右边界和下边界，避免漏掉
边缘像素。

## 8. 标签如何处理

标签文件是：

```text
cm/cm.png
```

读取后：

- 黑色像素 -> 0 -> 未变化
- 非黑色像素 -> 1 -> 变化

标签是离散类别，不能用双线性插值。双线性插值适合连续影像值，但会给标签制造
0.3、0.7 这种不存在的类别。代码只对影像波段使用双线性插值，标签只做裁剪/补边。

## 9. 训练输出张量长什么样

`OSCDDataset.__getitem__()` 返回一个字典：

```python
{
    "image1": Tensor[C, patch_size, patch_size],
    "image2": Tensor[C, patch_size, patch_size],
    "mask": Tensor[patch_size, patch_size],
}
```

如果 `band_set: rgb`，`C=3`；如果 `band_set: all`，`C=13`。

模型输出：

```text
[batch_size, 2, patch_size, patch_size]
```

第二维的 2 表示两个类别：

- class 0: 未变化
- class 1: 变化

## 10. 先跑通建议

第一次建议先把配置中的波段改成 `rgb`，确认数据和训练流程能跑通：

```yaml
model:
  band_set: rgb
```

流程跑通后再改回：

```yaml
model:
  band_set: all
```

`all` 会使用 13 个波段，信息更完整，但显存和内存占用更高。
