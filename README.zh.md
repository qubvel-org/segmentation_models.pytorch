<div align="center">

![logo](https://i.ibb.co/dc1XdhT/Segmentation-Models-V2-Side-1-1.png)
**基于 [PyTorch](https://pytorch.org/) 构建的图像语义分割神经网络 Python 工具库。**


[![GitHub Workflow Status (branch)](https://img.shields.io/github/actions/workflow/status/qubvel/segmentation_models.pytorch/tests.yml?branch=main&style=for-the-badge)](https://github.com/qubvel/segmentation_models.pytorch/actions/workflows/tests.yml)
![Codecov](https://img.shields.io/codecov/c/github/qubvel-org/segmentation_models.pytorch?style=for-the-badge)
[![Read the Docs](https://img.shields.io/readthedocs/smp?style=for-the-badge&logo=readthedocs&logoColor=white)](https://smp.readthedocs.io/en/latest/)
<br>
[![PyPI](https://img.shields.io/pypi/v/segmentation-models-pytorch?color=red&style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/segmentation-models-pytorch/)
[![PyTorch - Version](https://img.shields.io/badge/PYTORCH-1.9+-red?style=for-the-badge&logo=pytorch)](https://pepy.tech/project/segmentation-models-pytorch)
[![Python - Version](https://img.shields.io/badge/PYTHON-3.9+-red?style=for-the-badge&logo=python&logoColor=white)](https://pepy.tech/project/segmentation-models-pytorch)
<br>
[![Generic badge](https://img.shields.io/badge/License-MIT-<COLOR>.svg?style=for-the-badge&color=blue)](https://github.com/qubvel/segmentation_models.pytorch/blob/main/LICENSE)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/segmentation-models-pytorch?style=for-the-badge&color=blue)](https://pepy.tech/project/segmentation-models-pytorch)

</div>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

本库的核心特性包括：

 - 极简高层 API（仅需两行代码即可构建神经网络）
 - 内置 12 种编码器-解码器模型架构（Unet、Unet++、Segformer、DPT 等）
 - 提供 800+ 个**预训练**卷积与 Transformer 编码器，包含对 [timm](https://github.com/huggingface/pytorch-image-models) 的完整支持
 - 内置常用训练评估指标与损失函数（Dice、Jaccard、Tversky 等）
 - 友好支持 ONNX 导出以及 TorchScript / Trace / `torch.compile`

### 🤝 赞助商：withoutBG

<a href="https://github.com/withoutbg/withoutbg" target="_blank">
  <img src="https://withoutbg.com/images/img-and-matte.png" alt="Sponsored by withoutBG"/>
</a>

[withoutBG](https://github.com/withoutbg/withoutbg) 是一款高品质背景抠图工具。他们基于 `smp.Unet` 构建了开源图像抠图（matting）与细化（refiner）模型，并倾情赞助本项目。


### [📚 项目完整文档 📚](https://smp.readthedocs.io/)

欢迎访问 [Read The Docs 项目文档主页](https://smp.readthedocs.io/) 或阅读下方 README，全面了解 Segmentation Models PyTorch（简称 SMP）工具库。

### 📋 目录
 1. [快速开始](#start)
 2. [示例教程](#examples)
 3. [模型与编码器](#models-and-encoders)
 4. [模型 API](#api)
    1. [输入通道](#输入通道)
    2. [辅助分类输出](#辅助分类输出)
    3. [网络深度](#网络深度)
 5. [安装指南](#installation)
 6. [使用本库获奖的竞赛案例](#competitions)
 7. [参与贡献](#contributing)
 8. [学术引用](#citing)
 9. [开源协议](#license)

## ⏳ 快速开始 <a name="start"></a>

#### 1. 使用 SMP 创建您的第一个分割模型

分割模型本质上就是一个标准的 PyTorch `torch.nn.Module`，创建方式极其简单：

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",        # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
    encoder_weights="imagenet",     # use `imagenet` pre-trained weights for encoder initialization
    in_channels=1,                  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
    classes=3,                      # model output channels (number of classes in your dataset)
)
```
 - 查看可用的模型架构[一览表](#architectures)
 - 查看可用的编码器及其对应预训练权重[一览表](#encoders)

#### 2. 配置数据预处理

所有编码器均配有预训练权重。按照与权重预训练时一致的方式对输入数据进行预处理，通常能够获得更佳的效果（更高的评估分数与更快的收敛速度）。如果您训练的是整个网络而不仅仅是解码器，则**并非必须**执行此预处理。

```python
from segmentation_models_pytorch.encoders import get_preprocessing_fn

preprocess_input = get_preprocessing_fn('resnet18', pretrained='imagenet')
```

恭喜，准备工作已全部完成！现在您可以结合任意常用的训练框架开始训练模型了。

## 💡 示例教程 <a name="examples"></a>

| 名称 | 链接 | Colab |
|-------------------------------------------|-----------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| **训练** OxfordPets 宠物二分类分割 | [Notebook](https://github.com/qubvel/segmentation_models.pytorch/blob/main/examples/binary_segmentation_intro.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qubvel/segmentation_models.pytorch/blob/main/examples/binary_segmentation_intro.ipynb) |
| **训练** CamVid 车辆二分类分割 | [Notebook](https://github.com/qubvel/segmentation_models.pytorch/blob/main/examples/cars%20segmentation%20(camvid).ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qubvel/segmentation_models.pytorch/blob/main/examples/cars%20segmentation%20(camvid).ipynb) |
| **训练** CamVid 多类别分割 | [Notebook](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/examples/camvid_segmentation_multiclass.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qubvel-org/segmentation_models.pytorch/blob/main/examples/camvid_segmentation_multiclass.ipynb) |
| **训练** @ternaus 提供的衣物二分类分割 | [仓库链接](https://github.com/ternaus/cloths_segmentation) | |
| **加载与推理** 预训练 Segformer 模型 | [Notebook](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/examples/segformer_inference_pretrained.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qubvel/segmentation_models.pytorch/blob/main/examples/segformer_inference_pretrained.ipynb) |
| **加载与推理** 预训练 DPT 模型 | [Notebook](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/examples/dpt_inference_pretrained.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qubvel/segmentation_models.pytorch/blob/main/examples/dpt_inference_pretrained.ipynb) |
| **加载与推理** 预训练 UPerNet 模型 | [Notebook](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/examples/upernet_inference_pretrained.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qubvel/segmentation_models.pytorch/blob/main/examples/upernet_inference_pretrained.ipynb) |
| **保存与加载** 模型至本地或 HuggingFace Hub | [Notebook](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/examples/save_load_model_and_share_with_hf_hub.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qubvel/segmentation_models.pytorch/blob/main/examples/save_load_model_and_share_with_hf_hub.ipynb) |
| **导出** 已训练模型为 ONNX 格式 | [Notebook](https://github.com/qubvel/segmentation_models.pytorch/blob/main/examples/convert_to_onnx.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qubvel/segmentation_models.pytorch/blob/main/examples/convert_to_onnx.ipynb) |


## 📦 模型与编码器 <a name="models-and-encoders"></a>

### 模型架构 <a name="architectures"></a>
| 模型架构 | 论文 | 文档 | 预训练检查点 |
|--------------|-------|---------------|------------|
| Unet | [论文](https://arxiv.org/abs/1505.04597) | [文档](https://smp.readthedocs.io/en/latest/models.html#unet) | |
| Unet++ | [论文](https://arxiv.org/pdf/1807.10165.pdf) | [文档](https://smp.readthedocs.io/en/latest/models.html#unetplusplus) | |
| MAnet | [论文](https://ieeexplore.ieee.org/abstract/document/9201310) | [文档](https://smp.readthedocs.io/en/latest/models.html#manet) | |
| Linknet | [论文](https://arxiv.org/abs/1707.03718) | [文档](https://smp.readthedocs.io/en/latest/models.html#linknet) | |
| FPN | [论文](https://arxiv.org/abs/1612.03144) | [文档](https://smp.readthedocs.io/en/latest/models.html#fpn) | |
| PSPNet | [论文](https://arxiv.org/abs/1612.01105) | [文档](https://smp.readthedocs.io/en/latest/models.html#pspnet) | |
| PAN | [论文](https://arxiv.org/abs/1805.10180) | [文档](https://smp.readthedocs.io/en/latest/models.html#pan) | |
| DeepLabV3 | [论文](https://arxiv.org/abs/1706.05587) | [文档](https://smp.readthedocs.io/en/latest/models.html#deeplabv3) | |
| DeepLabV3+ | [论文](https://arxiv.org/abs/1802.02611) | [文档](https://smp.readthedocs.io/en/latest/models.html#deeplabv3plus) | |
| UPerNet | [论文](https://arxiv.org/abs/1807.10221) | [文档](https://smp.readthedocs.io/en/latest/models.html#upernet) | [检查点合集](https://huggingface.co/collections/smp-hub/upernet-67fadcdbe08418c6ea94f768) |
| Segformer | [论文](https://arxiv.org/abs/2105.15203) | [文档](https://smp.readthedocs.io/en/latest/models.html#segformer) | [检查点合集](https://huggingface.co/collections/smp-hub/segformer-6749eb4923dea2c355f29a1f) |
| DPT | [论文](https://arxiv.org/abs/2103.13413) | [文档](https://smp.readthedocs.io/en/latest/models.html#dpt) | [检查点合集](https://huggingface.co/collections/smp-hub/dpt-67f30487327c0599a0c62d68) |

### 编码器 <a name="encoders"></a>

本库为语义分割模型提供了丰富多样的**预训练**编码器（亦称骨干网络 / backbones）。我们并非只取分类模型最后一层的输出特征，而是提取**多尺度中间层特征**并将其输入解码器，从而高效完成像素级分割任务。

所有编码器均配有**预训练权重**，可在训练分割模型时帮助您实现**更快的收敛速度与更稳定的训练过程**。

借助广泛且丰富的编码器支持，您可以针对具体业务场景灵活挑选最合适的骨干网络，例如：
- **轻量级编码器**：适用于低延迟应用或边缘设备上的实时推理（如 MobileNet / MobileOne）。
- **高容量架构**：适用于包含海量分割类别的复杂任务，提供卓越的分割精度（如 ConvNeXt / Swin / MiT）。

通过合理选择编码器，您可以根据项目需求在**计算效率、模型性能与网络复杂度**之间取得最佳平衡。

全部编码器及对应的预训练权重详见官方文档：
 - 原生移植编码器[一览表](https://smp.readthedocs.io/en/latest/encoders.html)
 - 受支持的 [timm](https://github.com/huggingface/pytorch-image-models) 编码器[一览表](https://smp.readthedocs.io/en/latest/encoders_timm.html)

## 🔁 模型 API <a name="api"></a>

### 输入通道

通过 `in_channels` 参数，您可以创建能够处理任意通道数输入张量的模型。
若使用 ImageNet 预训练权重，第一层卷积的权重会按以下规则自动复用：
 - 对于单通道（1-channel）输入场景，将对第一层卷积权重各通道求和使用；
 - 对于其他多通道场景，将按 `new_weight[:, i] = pretrained_weight[:, i % 3]` 规则填充各通道权重，并执行缩放 `new_weight * 3 / new_in_channels`。

```python
model = smp.FPN('resnet34', in_channels=1)
mask = model(torch.ones([1, 1, 64, 64]))
```

### 辅助分类输出

所有模型均支持 `aux_params` 参数，其默认值为 `None`。
当 `aux_params = None` 时不会创建辅助分类头输出；否则模型除了输出分割掩码 `mask` 外，还会输出形状为 `NC` 的分类标签 `label`。
分类头依次由 GlobalPooling -> Dropout（可选）-> Linear -> Activation（可选）层组成，可通过 `aux_params` 按如下方式配置：
```python
aux_params=dict(
    pooling='avg',             # one of 'avg', 'max'
    dropout=0.5,               # dropout ratio, default is None
    activation='sigmoid',      # activation function, default is None
    classes=4,                 # define number of output labels
)
model = smp.Unet('resnet34', classes=4, aux_params=aux_params)
mask, label = model(x)
```

### 网络深度

`depth` 参数用于指定编码器中下采样操作的次数，因此调小 `depth`（即 `encoder_depth`）可以让模型更加轻量化。
```python
model = smp.Unet('resnet34', encoder_depth=4)
```

## 🛠 安装指南 <a name="installation"></a>
通过 PyPI 安装正式版：

```bash
$ pip install segmentation-models-pytorch
```

从 GitHub 安装最新开发版：

```bash
$ pip install git+https://github.com/qubvel/segmentation_models.pytorch
```

## 🏆 使用本库获奖的竞赛案例 <a name="competitions"></a>

`Segmentation Models` 工具包广泛应用于各类图像分割算法竞赛。
您可以前往 [HALLOFFAME.md](https://github.com/qubvel/segmentation_models.pytorch/blob/main/HALLOFFAME.md) 查看获奖赛事列表、优胜选手名单及优胜方案代码链接。

## 🛠 基于 SMP 构建的开源项目

- [withoutBG](https://github.com/withoutbg/withoutbg)：一款开源高质量背景抠图工具，采用 `smp.Unet` 构建其图像抠图与细化模型。欢迎查看 HuggingFace 上的 [withoutBG Focus 模型](https://huggingface.co/withoutbg/focus)。


## 🤝 参与贡献 <a name="contributing"></a>

1. 以开发模式安装 SMP

```bash
make install_dev  # Create .venv, install SMP in dev mode
```

2. 运行单元测试与代码规范检查

```bash
make test          # Run tests suite with pytest
make fixup         # Ruff for formatting and lint checks
```

3. 更新编码器列表（如果您新增了编码器）

```bash
make table        # Generates a table with encoders and print to stdout
```

## 📝 学术引用 <a name="citing"></a>
```
@misc{Iakubovskii:2019,
  Author = {Pavel Iakubovskii},
  Title = {Segmentation Models Pytorch},
  Year = {2019},
  Publisher = {GitHub},
  Journal = {GitHub repository},
  Howpublished = {\url{https://github.com/qubvel/segmentation_models.pytorch}}
}
```

## 🛡️ 开源协议 <a name="license"></a>
本项目主要基于 [MIT 协议](https://github.com/qubvel/segmentation_models.pytorch/blob/main/LICENSE) 发布，同时部分文件可能适用其他开源许可证。请在商业使用等场景前仔细查阅 [LICENSES](licenses/LICENSES.md) 及各源文件内的许可声明。

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月20日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
