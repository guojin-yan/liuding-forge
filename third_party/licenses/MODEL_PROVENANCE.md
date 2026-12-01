# 模型来源与许可

本说明记录模型组件已识别的上游参考和应保留的许可材料。本项目贡献者拥有并有权授权的贡献采用 Apache-2.0；该声明不将上游代码、模型权重或数据集重新许可为 Apache-2.0。提及上游项目或模型名称仅用于说明来源与兼容性，不表示关联或背书。

## 已识别的参考

下表记录独立参考脚本使用的上游输入，不是逐文件的源码衍生关系判定，也不是预训练权重分发清单。

| 模型或用途 | 已固定的参考 | 上游许可原文 |
| --- | --- | --- |
| ResNet34/101、ResNeXt50、DenseNet121 的随机参考 | torchvision 0.24.1 | [BSD-3-Clause](torchvision-0.24.1-LICENSE)，Copyright (c) Soumith Chintala 2016 |
| ResNet18/50、MobileNetV3 的随机参考，以及部分预处理和参考环境 | torchvision 0.29.1 | [BSD-3-Clause](torchvision-0.29.1-LICENSE)，Copyright (c) Soumith Chintala 2016 |
| MobileNetV2、EfficientNet/V2、ConvNeXt、ViT、Swin、DINOv2 及部分 ResNet 参考 | timm `af97f99efef62bd9bd7eaa908fffe5b7a2d98e2c` | [根 Apache-2.0 许可](timm-af97f99e-LICENSE)，Copyright 2019 Ross Wightman；各文件另保留原始署名 |
| DINOv3 ViT 和 DINOv3 ConvNeXt | Meta DINOv3 `6876159a11b4df116f30f667f8c9888617df0751` | [DINOv3 License](dinov3-6876159a-LICENSE.md)，Meta Platforms, Inc. and affiliates |

PyTorch 的 Tensor、autograd、Transformer 和其他运行接口另适用对应 LibTorch/PyTorch 许可。参考环境中的 Transformers、safetensors 等工具及实际加载的模型权重，也需要按各自版本和制品核对；上表不声称已经穷尽全部开发环境依赖。

## YOLO 训练套件

`models_yolo` 的现代模型拓扑来自 Ultralytics `v8.4.177`，固定提交为 `ab21e3b1b5d7af73155b351e2eb4f0db2653432b`。29 份采用的 YAML 与固定提交的官方归档逐字节相符，展开为 145 个模型/任务/变体组合；配置被转换为 `src/jyppx/liuding/vision/models/yolo/definitions.inc` 中的数值数据，该文件明确保留 [AGPL-3.0 原文](ultralytics-AGPL-3.0.txt)及上游归属。

原始 YOLOv5 的 P5/P6 拓扑和 anchor 常量来自 v7.0 提交 `915bbf294bb74c859f0b41f1c23bc395014ea679`，10 份采用的模型 YAML 与官方归档逐字节相符，保留 [GPL-3.0 原文](yolov5-GPL-3.0.txt)。它们不使用 Ultralytics v5u/v6 的适配结构。两个归档、全部配置和许可证的 SHA-256 见 [YOLO 来源清单](YOLO_SOURCE_INVENTORY.json)，下载源同时登记在依赖清单中。

C++ 模块、head、损失、匹配、增强和解码在对照上游模块顺序、状态键和数学公式后实现。该说明不将这些适配整体认定为纯 Apache-2.0，也不以语言转换或文件头消除上游条款；最终源码衍生范围和二进制分发审查仍为 pending。实际复制、翻译或实质改写的上游材料及其衍生作品须遵守对应 AGPL/GPL 条款，包括适用的源码和告知义务。开启 `models_yolo` 时单独安装上述原文、清单和本说明。

空间注意力的乘后分数缩放与 FP32 softmax 输出边界对照 `cb13d5f9cfbd6f299da3620c625f81d721dc2849` 的 `nn/modules/block.py::Attention.forward`（SHA-256 `eaa56f73fc3d499ee403ef50b9a100a84c79710c891cf6393bccebb0c2d3eeb0`）；原生保留 FP32 softmax。独立固定测试隔离卷积，核对官方注意力输出、QKV 梯度及 FP16 autocast 下有符号输出梯度的反向结果，继续适用上述 Ultralytics AGPL-3.0 归属及分发审查边界。

显式 `scale_attention_queries` 策略另对照 Ultralytics `8.4.177` 的同一 `Attention.forward`（`nn/modules/block.py` SHA-256 `3be57fed557f10f76701f66cf91788bc6ec9ce1683f1a34b407aba65847c744f`），在 QK 乘法之前缩放 Q。新旧官方顺序各自保留图及恢复身份，不将其中一个替换为另一份参考。开发脚本 `tests/unit/vision/reference/generate_yolo_query_attention.py` 直接运行未修改的较新官方 forward，生成 CPU FP32 与 gfx1100 ROCm FP32/FP16/BF16 固定输出及完整 QKV 梯度；该生产者范围不扩张产品版本或设备资格，继续适用上述 Ultralytics AGPL-3.0 归属与分发审查边界。

有符号梯度的高灵敏度参考分别由 PyTorch `2.14.0+rocm10.1.0` 的 gfx1100 与 `2.14.1+cu126` 的 sm75、sm86 执行未修改的官方 forward 生成，测试按实际后端与 CUDA 架构选择固定参考，保留相同数值容差。该参考生产者限制不表示产品仅支持这些 PyTorch 版本；尚无相应参考的 CUDA 架构只跳过此项专用合同。

`vision/tasks/data/opencv_preparation.cpp` 和 `yolo_original.cpp` 的检测增强顺序、伙伴缓存规则、Mosaic、透视、MixUp、HSV 及翻转对照 Ultralytics `cb13d5f9cfbd6f299da3620c625f81d721dc2849` 的 `ultralytics/data/base.py`、`data/augment.py` 和 `utils/instance.py` 作 C++ 适配；独立参考的文件摘要保存在 `tests/fixtures/vision/yolo_opencv.json`。有界增强计划、逻辑 worker 和原生检查点采用本项目接口，随机数引擎独立；这些实现差异不消除上游归属，适配继续适用已保留的 Ultralytics AGPL-3.0 条款及上述分发审查边界。

`vision/tasks/yolo_detection.cpp` 的 CIoU 运算顺序及稳定项对照 Ultralytics `v8.4.177` 的 `ultralytics/utils/metrics.py::bbox_iou` 作 C++ 适配，该参考文件 SHA-256 为 `e2f216964bb0d89ac26efecb4e0a76750b554d2e670a27e6ed4a8f42d998b2a0`；分布投影对照同版 `ultralytics/utils/loss.py::v8DetectionLoss.bbox_decode`（文件 SHA-256 `8eb4e089b7c36cef13bb872f9aa37e346da5c022bcfd979e11e7a57a0666b106`）。原生入口显式保留 FP32 并共享分支转换，独立数值参考由开发测试脚本生成。上述适配继续遵守已保留的 Ultralytics 归属及 AGPL-3.0 条款，不改变其余来源审查状态。

YOLO26 双分支权重与调度对照同一 `utils/loss.py::E2ELoss`，直接距离回归的归一化顺序对照 `BboxLoss`；小框候选与冲突后二次筛选对照 `utils/tal.py::TaskAlignedAssigner`（SHA-256 `c69ec67990777a4d13df219ef9b254085b2df283fbe5fd283245b76d6b461b3c`）作 C++ 适配。轴对齐候选框的每条边以次层 stride 为下限，包含介于首层与次层 stride 之间的边长；冲突 IoU 屏蔽不含 anchor 的目标。独立 FP32 多目标参考保留上述源码摘要，继续适用既有 Ultralytics AGPL-3.0 归属和未完成的分发审查边界。

显式 `first-stride-threshold` 候选边长策略另对照较早提交 `cb13d5f9cfbd6f299da3620c625f81d721dc2849` 的 `utils/tal.py::TaskAlignedAssigner`（SHA-256 `197e706441635a238f94801ee142055f70c6850d5914e3a804c3f616fa8ab0cb`），仅将小于首层 stride 的边扩展至次层 stride。该选择与损失系数及分支权重独立，不把两个版本的训练数值资格混用，继续适用已保留的 Ultralytics AGPL-3.0 归属与分发审查边界。

YOLO26 旋转框 criterion 另对照同版 `v8OBBLoss`、`RotatedBboxLoss`、`RotatedTaskAlignedAssigner`、`rbox2dist` 和 `utils/metrics.py::probiou`：保留含边界旋转候选、微小目标筛选、协方差下限、距离与周期角度项的原算术顺序。开发参考使用不改函数体的 `E2ELoss(v8OBBLoss)`，源码 SHA 与上述版本相同，继续适用既有 Ultralytics AGPL-3.0 归属及分发审查边界。

`vision/tasks/training/musgd.cpp` 的融合 BF16 批处理对照 Ultralytics `v8.4.177` 的 `ultralytics/optim/muon.py`（SHA-256 `b2781aaf53a5e1796ae0ec628c5c15b39b1658cc3deba67d4a8a5aae5ed05a4d`）；显式的分步 BF16 配置另对照 `cb13d5f9cfbd6f299da3620c625f81d721dc2849` 中同文件的 `muon_update`、`zeropower_via_newtonschulz5` 和 `MuSGD`（SHA-256 `619c5ece085876db294740bfdab384543e4fdaecc88f4b395aa91d6bfa7bc3a5`）。后者保留各运算的 BF16 舍入边界，采用本项目检查点、资源边界及缺失梯度跳过策略；独立固定参考记录实际文件 SHA。上述适配继续适用已保留的 Ultralytics AGPL-3.0 归属及未完成的分发审查边界。

套件不附带上游预训练权重。原生 `.pt` 到 safetensors 转换只处理格式，调用者须提供源摘要并保留具体权重的来源和许可；转换成功和自动提出的键映射报告均不代表预训练模型、数值等价或任务精度资格。

## 文件声明与原始署名

除根许可证外，保留了固定 timm 源码中的 [ConvNeXt 声明](models-timm-convnext-SOURCE-NOTICE.txt)、[Swin Transformer 声明](models-timm-swin_transformer-SOURCE-NOTICE.txt)、[ViT 声明](models-timm-vision_transformer-SOURCE-NOTICE.txt)和 [EfficientNet 声明](models-timm-efficientnet-SOURCE-NOTICE.txt)。这些原文包含 Ross Wightman 的对应修改署名，以及 Meta、Microsoft 等原始来源；不能只用 timm 的根许可证替代。

原始 ConvNeXt 的 [Meta MIT 许可](convnext-upstream-MIT-LICENSE)及 Swin Transformer 的 [Microsoft MIT 许可](swin-transformer-upstream-MIT-LICENSE)一并留存，作为 timm 文件中继承声明的上下文。许可文档的准确抓取提交记录在来源索引中，不据此宣称这些提交就是 timm 或本项目实际派生代码的历史版本。ConvNeXt 文件还单独说明部分 ConvNeXt-V2 权重的 CC BY-NC 4.0 条款；这不表示当前框架已经包含这些权重。

固定 Meta 源码的 [DINOv3 ViT 文件头](models-dinov3-vision_transformer-SOURCE-NOTICE.txt)及 [DINOv3 ConvNeXt 文件头](models-dinov3-convnext-SOURCE-NOTICE.txt)均原样保留，明确指向 DINOv3 License。摘录仅供核对来源和署名，完整协议仍是适用条款的依据。

## DINOv3 的独立条款

此处 `LicenseRef-DINOv3` 指向保留的完整 [DINOv3 License](dinov3-6876159a-LICENSE.md)，并非 Apache-2.0。协议定义的 DINO Materials 包含模型代码、训练和推理代码、权重及其他材料，不仅限于预训练权重。

协议授予有条件的使用、复制、修改和分发权；分发 DINO Materials 或其衍生作品须按该协议进行，并向接收者提供协议副本。协议另有研究发表署名、使用与贸易管制限制、反向工程限制、终止及其他条款；使用者应阅读完整原文，不能将其理解为无条件宽松许可或一概禁止商业使用。

已确认独立参考脚本加载并执行固定 Meta 官方源码。当前 C++ ViT 的后续实现按官方源码修正二维 patch RoPE、`periods`、storage/mask token、`qkv.bias_mask` 和前馈网络状态布局等；DINOv3 ConvNeXt 也按官方状态、归一化公式和下采样顺序作过适配。这些事实确认了官方源码的使用和后续兼容适配，当前实现的独立开发来源尚未证实。参考测试使用官方材料本身应遵守该协议，不以是否加载预训练权重为前提。

数学公式、功能、状态键名或数值结果相同，本身不足以证明复制了受保护的源码表达。ConvNeXt 的通用 block 和归一化结构在更早的 [MIT 原版](convnext-upstream-MIT-LICENSE)中已经存在，需与 DINOv3 特有适配分别判断；这也不自动证明当前 C++ 实现只适用 MIT。现有证据尚不能最终认定 C++ 实现是否属于衍生作品，也不能证明其完全独立。

在具体复用范围厘清前，包含这些实现的源码或二进制不能被表述为已确认只受 Apache-2.0 覆盖。实际复制、翻译或实质改写 DINO Materials 的部分及相应衍生作品应遵守 DINOv3 协议的分发条件；只附协议或关闭编译选项均不替代该义务。

## 来源状态与分发

依赖清单中的 `models-reference-timm`、`models-reference-dinov3`、`models-reference-torchvision-0.24.1` 和 `models-reference-torchvision-0.29.1` 继续为 `pending`。已保留原文并核对参考归档身份，不等于已完成 C++ 源码来源或最终制品的再分发审查；发布前需要记录实际复用的上游文件、版本、修改和适用条款，再作对应处理。`models` 默认关闭不消除已经随源码分发的材料所产生的义务。

源码中的 `dependency-manifest.json` 和本目录 `manifest.json` 记录参考源归档及保留原文的 URL、SHA-256、字节数和归档成员；文件头摘录另外记录原始字节区间。上游原文不修改换行或措辞。启用 `models` 时，本说明与所列模型许可和声明一起安装到 `share/doc/jyppx/licenses/models/`，本说明中的原文链接在安装后仍可使用。

框架代码、具体权重和数据集分别适用各自授权。随机初始化参考、形状或数值测试只证明相应测试行为，不授予权重、数据集或源码的使用和分发权；微调、量化或格式转换也不会自动消除原始条款。

## 扩展视觉参考

Mask R-CNN 的四层卷积/转置卷积预测头、自适应目标 ROIAlign、类别专属 BCE 和推理掩码回贴对照 torchvision `b7d540b22fab0df4673898fb0aec2fc6954cddac` 的 `mask_rcnn.py` 与 `roi_heads.py` 作 C++ 适配，文件摘要见下述扩展来源清单，保留 [torchvision BSD-3-Clause 原文](vision-extensions/ref-torchvision-LICENSE)。独立开发生成器运行未修改的官方 mask 分支，固定 CPU FP32 输出、梯度、SGD 更新及回贴结果；其 ROCm Torch 生产者身份不是完整模型或其他设备的资格。检测骨干/RPN/box 分支沿用本项目已有原生 profile，不声明 torchvision 完整 checkpoint 或训练配方兼容，未附带预训练权重。

固定 mask 分支参考中，原生 `mask_head.{0,2,4,6}` 对应官方 `roi_heads.mask_head.{0,1,2,3}.0`，`mask_deconv` 对应 `roi_heads.mask_predictor.conv5_mask`，`mask_predictor` 对应 `roi_heads.mask_predictor.mask_fcn_logits`；各有 weight/bias，共12参数，无分支缓冲。这是固定分支数学的名字对应，不是完整 checkpoint 转换表。

[扩展来源清单](EXTENSION_SOURCE_INVENTORY.json)登记 torchvision、SimMIM、RT-DETR、Fast R-CNN、TrackEval、ByteTrack、ViT-Adapter、EfficientDet、CLIP 和 BoT-SORT 的选定提交与文件摘要，原始许可证分别保留在 `vision-extensions/`。原生模型、公式与状态接口参考这些源码；官方权重、上游数值与完整训练质量没有由来源留存自动获得资格。

YOLO-World/YOLOE 还参考已固定 Ultralytics 的模块与配置，并复用本项目的 YOLO 基础块，适用范围须与上文 AGPL/GPL 材料一起审查。原生 affine GMC、token pyramid、监督 depth 和 UTF-8 tokenizer 的差异由清单单独声明，不冒用对应官方实现或权重兼容身份。
