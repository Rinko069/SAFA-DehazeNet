# **SAFA-DehazeNet** 自注意力去雾模型代码说明

本文档用于说明当前 `dehaze` 目录中的代码内容和模型结构。这里不记录具体训练结果、测试指标、运行日志或图像效果对比，只介绍代码与文件位置，以及引入自注意力机制后的模型组成。请注意，本代码仓库仅作为课设作业备份使用。

## 目录内容

```text
dehaze/
├── train_test_3.py          # 主代码文件：数据读取、模型定义、损失函数、训练与评估流程
├── dehazenet/               # 示例或待处理图像素材
├── dehazenet_result/        # 图像输出文件目录
├── atten/                   # 注意力相关图像素材或输出文件目录
└── result_sout/
    ├── SOTS_Indoor/         # SOTS Indoor 相关图像输出目录
    └── SOTS_Outdoor/        # SOTS Outdoor 相关图像输出目录
```

项目的核心实现集中在 `train_test_3.py` 中。该文件是一个单文件式训练脚本，包含数据集构建、模型结构、损失函数、指标接口、设备配置、训练循环、验证与测试入口。

## 主代码结构

`train_test_3.py` 可以按功能划分为以下部分：

| 模块位置 | 主要内容 |
| --- | --- |
| 数据集与加载 | `image_files`、`HazyDataset`、`TrainAugmentDataset`、`build_loaders` |
| 批大小配置 | `configure_batch_args` |
| 模型定义 | `ChannelAttention`、`ResidualBlock`、`BlockStack`、`_self_attn`、`CNN_SelfAttention`、`AtmosphericLightBranch`、`SelfAttentionDecoder`、`SAFA_DehazeNet` |
| 损失与指标接口 | `local_ssim`、`gradient_l1`、`dehaze_loss`、`batch_psnr`、`batch_ssim` 等 |
| 设备与数据预取 | `configure_device`、`to_gpu_float`、`DevicePrefetcher` |
| 训练辅助 | `train_photometric_jitter`、`make_lr_scheduler`、`EMA` |
| 主训练流程 | `train` |
| 参数入口 | `parse_args` 与 `if __name__ == "__main__"` |

## 模型整体结构

改版后的去雾网络定义为 `SAFA_DehazeNet`，名称含义为 Self-Attention and Atmospheric Fusion DehazeNet。它以 RGB 雾图作为输入，通过编码器提取特征，引入低分辨率自注意力建模全局依赖，再估计大气光分支，将原图、特征和大气光信息融合后送入解码器，最后以残差方式输出去雾图像。

整体数据流如下：

```text
Input RGB image
    │
    ▼
CNN_SelfAttention Encoder
    │
    ├── AtmosphericLightBranch
    │       │
    │       ▼
    │   A_map broadcast
    │
    ▼
Concat [encoder features, input image, A_map]
    │
    ▼
SelfAttentionDecoder
    │
    ▼
Residual output
    │
    ▼
Final output = input image + out_scale * residual output
```

## 编码器：CNN_SelfAttention

编码器由 `CNN_SelfAttention` 实现，主要负责从输入雾图中提取局部纹理、边缘和雾相关特征。

结构组成：

```text
RGB input
    │
    ├── 3x3 Conv
    ├── BatchNorm
    ├── ReLU
    ├── ResidualBlock × num_enc_blocks
    └── Low-resolution Self-Attention
```

其中 `base_channels` 控制编码器输出通道数，`num_enc_blocks` 控制编码器中残差块数量，`attention_size` 控制自注意力计算时的低分辨率空间尺寸。

## 残差块：ResidualBlock

`ResidualBlock` 是编码器和解码器共同使用的基础模块。它结合了多尺度深度卷积和通道注意力，用于增强局部纹理表达和雾相关特征选择。

结构组成：

```text
Input feature
    │
    ├── 3x3 Conv + BatchNorm + SiLU
    ├── Depthwise 3x3 Conv
    ├── Depthwise 5x5 Conv
    ├── Add multi-scale depthwise features
    ├── 1x1 Conv + BatchNorm + SiLU
    ├── 3x3 Conv + BatchNorm
    ├── ChannelAttention
    └── Residual connection with learnable res_scale
```

这里的 3x3 和 5x5 深度卷积并行使用，用较低计算量获取不同感受野的信息。`res_scale` 是可学习残差缩放参数，用于控制残差分支对主特征的影响。

## 通道注意力：ChannelAttention

`ChannelAttention` 类似 Squeeze-and-Excitation 结构，用于根据全局上下文重新加权不同通道。

处理流程：

```text
Feature map
    │
    ├── Mean over H and W
    ├── 1x1 Conv
    ├── SiLU
    ├── 1x1 Conv
    ├── Sigmoid
    └── Channel-wise multiply
```

该模块让网络可以更关注与雾浓度、颜色偏移、边缘恢复等更相关的特征通道。

## 自注意力模块：_self_attn

自注意力逻辑由 `_self_attn` 函数统一实现，并在编码器和解码器中复用。

它没有直接在原始分辨率上计算注意力，而是先将特征池化到固定的 `attention_size × attention_size`，再计算 Q、K、V 注意力，最后插值回原始空间尺寸。

处理流程：

```text
Feature map B,C,H,W
    │
    ├── Adaptive average pooling to attention_size x attention_size
    ├── 1x1 Conv produces Q,K,V
    ├── QK^T attention map
    ├── Attention weighted V
    ├── Bilinear upsample to H,W
    └── Output = input + gamma * attention_output
```

`gamma` 是可学习缩放参数，初始化为 0。这样模型初始时更接近普通 CNN 路径，训练过程中再逐步学习使用全局自注意力信息。

## 大气光分支：AtmosphericLightBranch

`AtmosphericLightBranch` 根据编码器特征估计每张图像的三通道大气光向量。

结构组成：

```text
Encoder feature
    │
    ├── Global average pooling
    ├── Linear
    ├── ReLU
    ├── Linear
    └── Sigmoid
```

输出的大气光向量会被 reshape 并 broadcast 成与特征图同高同宽的 `A_map`，随后参与解码器输入融合。

## 特征融合

`SAFA_DehazeNet.forward` 中将三类信息拼接后送入解码器：

```text
fused = concat[
    encoder features,
    original RGB input,
    broadcast atmospheric light map
]
```

这种设计保留了原图细节，同时给解码器提供高维语义特征和大气光先验。

## 解码器：SelfAttentionDecoder

解码器由 `SelfAttentionDecoder` 实现，用于根据融合后的特征生成残差输出。

结构组成：

```text
Fused feature
    │
    ├── 3x3 Conv + BatchNorm + ReLU
    ├── ResidualBlock × num_dec_blocks
    ├── Low-resolution Self-Attention
    └── 3x3 Conv output head
```

解码器最后一层 `conv_out` 被零初始化，使模型初始输出更接近输入图像的残差形式。最终输出由 `SAFA_DehazeNet` 统一计算：

```text
output = input + out_scale * decoder_output
```

其中 `out_scale` 是可学习缩放参数，用于控制解码器残差分支的强度。

## 可调模型参数

模型结构相关参数主要通过命令行参数传入：

| 参数 | 作用 |
| --- | --- |
| `--attention-size` | 自注意力计算使用的低分辨率空间大小 |
| `--base-channels` | 编码器和解码器的基础通道宽度 |
| `--num-enc-blocks` | 编码器残差块数量 |
| `--num-dec-blocks` | 解码器残差块数量 |
| `--grad-checkpoint-stride` | 残差块梯度检查点间隔，用于控制显存和计算开销 |

## 模型主要提升内容概括

该版本的 DehazeNet 不是单纯的卷积堆叠结构，而是在 CNN 局部建模基础上加入了两类注意力：

1. `ChannelAttention`：在残差块内部进行通道级特征重标定。
2. `_self_attn`：在编码器和解码器末端进行空间级全局依赖建模。

同时，模型额外引入 `AtmosphericLightBranch`，将大气光估计作为显式先验参与解码阶段的特征融合。最终采用残差学习方式生成输出，使网络主要学习从雾图到清晰图之间的修正量。
