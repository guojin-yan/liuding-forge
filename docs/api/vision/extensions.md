# 扩展模型与训练任务

扩展模型使用 `JYPPX_LIUDING_BUILD_MODELS_VISION=ON`，并依赖 `models`、`vision_ops`、`nn`。训练、数据、检查点和 CLI 继续复用 `vision_tasks` 与既有 Trainer。当前为原生开发预览；官方权重映射、完整训练精度和设备资格须分别核对，模型名称不表示已经通过上游数值对照。

## 模型选择

YOLO26 姿态模型可通过 `ModelOptions::capture_pose_flow` 或 schema2 配方的 `model.capture_pose_flow` 显式复用训练 flow 执行图，默认关闭。当前仅对兼容清单中的 ROCm 2.14 开发组合、FP32 `[17,2]` 残差和全部可训练的原生 flow 参数启用；CPU、NVIDIA、其他 LibTorch 版本、autocast、严格确定性、评估、no-grad、追踪、其他形状和默认流保留原计算。公共训练流程持有独占的非默认流，直接调用模型时由调用者管理该流。开启项参与配方与恢复身份，关闭时保持既有身份；不改变参数或缓冲布局，也不表示官方任务质量已经一致。

图准备保留一组前向/反向拓扑，检查驻留 reservation 增量至多 128 MiB；这不是总显存、主存或后端工作区硬上限。`pose_flow_graph_replays()` 只统计该模型实例的前向回放，不写检查点。输出和反向梯度由各调用独立持有；高阶反向重算原 flow。输入、参数和 mask 保留原 version 检查。调用、模型迁移、恢复、销毁及全局数学策略修改须串行；迁移前必须完成待反向图，模型迁移会清理缓存。改变 stream、参数存储或数学策略时重新准备；待反向图尚在使用旧缓存时拒绝更换。禁止嵌套外层图捕获，外层图销毁后可恢复。准备或捕获失败会在训练参数及其 `.grad` 修改前抛错。

含空间注意力的 YOLO11/YOLO26 可通过 `ModelOptions::scale_attention_queries`，或 schema2 配方中的 `model.scale_yolo_attention_queries`，显式选择 QK 乘法之前的 Q 缩放。默认 `false` 保留既有的乘后分数缩放及图 v4；`true` 使用图 v5，对应 Ultralytics 8.4.177 的 `Attention.forward`。两种顺序会产生不同的浮点舍入，应依据固定的官方源码选择；候选边长策略和损失系数不会隐式选择注意力策略。开启项参与图、配方及恢复身份，跨策略使用权重初始化开始新训练；省略或显式 `false` 保留原配方身份。没有空间注意力的图和 schema1 配方拒绝开启。参数与缓冲布局保持不变；局部数值对照不代表完整任务精度或训练速度已达标。

RT-DETR 可在 recipe 的 `model.rtdetr_max_encoder_elements` 显式设置编码器每次分配的元素上限，默认 `16777216`，范围 `1..1073741824`；直接构造模型时对应 `RtDetrOptions::max_encoder_elements`。增大额度允许更大的 batch，并增加可能的内存和显存需求；它不改变模型参数或训练数学行为。非默认额度纳入训练和恢复身份，其余模型拒绝非默认设置。

RT-DETR 的 `RtDetrOptions::encoder_recomputation` 默认关闭；视觉训练配方通过 `schema_version: 2` 下的 `extension.activation_recomputation` 选择。开启后，ROCm FP32 训练保留原始全空间排序，仅为选中的编码器位置重新建立可微计算图，以减少中间张量及无效反向计算。CPU、NVIDIA、autocast、评估、no-grad 和严格确定性模式保留原路径。参数及缓冲区布局保持，计算形状变化可能产生浮点舍入差异；不保证逐位一致、最终任务精度或所有容量的加速。该配方字段参与训练与恢复身份，续训时应保持一致；旧配方版本拒绝开启此项。

RT-DETR 的 `RtDetrOptions::batched_stem_gradient` 默认关闭，schema2 检测配方对应独立的 `extension.batched_stem_gradient`。它只将首层 3×3、stride2 卷积的权重梯度改为批量矩阵乘，保留前向、输入梯度和参数/缓冲布局。ROCm FP32 连续输入且权重可训练时适用，展开列及逐样本权重梯度的临时 FP32 存储合计至多 512 MiB；这是临时张量额度，不是总显存或后端工作区上限。超限、CPU/NVIDIA、其他精度、autocast、eval/no-grad、严格确定性、追踪和图捕获保留原路径；非连续上游梯度及高阶反向使用原卷积反向，已进入优化路径后不接受反向 autocast。该计算顺序可能改变舍入及随机训练轨迹，不保证最终 AP 或所有形状的加速。显式开启参与恢复身份，默认关闭保留已有配方身份；schema1 和其他任务拒绝开启。

| 任务 | architecture 起点 | 输入与输出 |
| --- | --- | --- |
| 多标签分类 | 既有分类骨干，如 `resnet50` | `classify_multilabel`；独立 logits，known mask 区分未知与负类 |
| FCOS | `fcos_resnet50_fpn` | 五级 FPN、中心采样、focal/GIoU/centerness |
| 有限特征组合 | `fcos_resnet50_bifpn`、`fcos_resnet50_bifpn_softmax`、`fcos_swin_tiny_fpn`、`fcos_swin_tiny_bifpn`、`fcos_convnext_tiny_bifpn`、`fcos_vit_tiny_token_pyramid` | 明确网格/stride；fast attention 和 softmax BiFPN 使用不同身份 |
| ViT-Adapter | `fcos_vit_adapter_tiny_fpn` | SPM、injector/extractor、四组中间层交互；区别于轻量 token pyramid |
| RetinaNet | `retinanet_resnet50_fpn` | 原生 anchor/focal/Smooth L1（beta=1/9）路线 |
| FP32 检测训练参考配置 | `fcos_resnet50_fpn_tv_train`、`retinanet_resnet50_fpn_tv_train` | 独立 anchor、FPN 初始化及训练损失身份；RetinaNet 采用 P5→P6、L1 |
| SSD | `ssd300_vgg16` | 固定 RGB 300×300、8732 个 default boxes |
| Fast R-CNN | `fast_rcnn_resnet50_fpn`、`fast_rcnn_vgg16` | 外部候选框，无 RPN；分别使用 ROIAlign、经典 ROIPool |
| Mask R-CNN | `mask_rcnn_resnet50_fpn` | 两阶段实例分割；原生 R50-FPN/RPN/box head、四层卷积 mask head 与类别专属 28×28 logits |
| 语义分割 | `fcn_resnet50`、`deeplabv3_resnet50` | `semantic_segment`；OS8 骨干、主/辅助 logits、ignore-aware CE |
| 深度 | `depth_resnet50_fpn` | `depth`；数值场和有效性，不以 RGB 热图代替深度 |
| 自监督预训练 | `simmim_swin_tiny`、`simmim_vit_tiny`、`simmim_vit_base` | `pretrain_simmim`；真实 mask token、像素重建与 masked L1 |
| RT-DETR v1 | `rtdetr_resnet18_vd`、`rtdetr_resnet50_vd` | vd 骨干、HybridEncoder、300 queries、6 层 decoder、DN/aux；至少 256×256 |
| RT-DETR R18 COCO 配置 | `rtdetr_resnet18_vd_coco72` | 可训练骨干 BN、半宽 CSP、3 层 decoder 与带 padding 负类的 DN/aux；独立模型与训练身份，至少 256×256 |
| YOLO-World | `yoloworld_v8s_text` | 原生文本条件 detect profile |
| YOLOE | `yoloe_v8s_text`、`yoloe_v8s_visual`、`yoloe_v8s_prompt_free` | detect；各名称追加 `_segment` 选择实例分割 |
| ReID | `reid_resnet50` | `reid`；CE/triplet、P×K 采样、跨 camera mAP/rank1、归一化检索输出 |

FCOS 与 RetinaNet 的既有绑定身份为 `torchvision-v0.24.0/native-unqualified-v1`。FCOS 使用半 stride 偏移的网格中心；两者的网格间距使用名义 stride。RetinaNet 的 P6 接收 C5，回归损失为 Smooth L1，anchor 尺度与坐标取整也采用原生定义。这些定义会影响目标分配和训练结果，不能将模型名称视为 torchvision 对应工厂的结构、损失或官方权重兼容承诺；官方速度与精度对照需要先核对完整训练数学行为。

`*_tv_train` 是独立的 FP32 训练预览配置，参考 torchvision 源码提交 `b7d540b22fab0df4673898fb0aec2fc6954cddac`。两者限定 ResNet50、256 通道 FPN、P5→P6，采用按实际图像/特征网格计算的整数间距及官方 base anchor 取整；FPN 的 lateral、smooth、P6/P7 使用 Kaiming uniform（a=1）与零 bias。参考配置使用 ResNet 主分支先于下采样分支的执行顺序，以对齐反向梯度累加；训练数值身份为 `torchvision-b7d540b/dense-fp32-train-v2`，旧 v1 检查点需通过权重初始化开始新训练。FCOS 采用全 batch 正样本归一化的 focal/GIoU/centerness；RetinaNet 采用低质量匹配和逐图归一化的 focal/L1。直接 C++ 调用分别选择 `DenseDetectorKind` 和 `DenseDetectionCriterion` 的 `fcos_tv_train` 或 `retinanet_tv_train`。当前拒绝混合精度和 ONNX 导出；默认初始化分布对齐不保证跨语言相同 seed 的逐值初态。架构名称参与配方及恢复身份，从旧配置切换时须开始新训练。共同归一化输入下的数学对照不代表完整官方图像处理、类别语义、预训练权重、完整训练配方或 AP 资格。

`catalog` 是实际已安装组合的完整入口；不接受任意骨干/neck/head 的笛卡尔积。VGG16 的 4096 维全连接层单模型参数超过 500 MiB，应预留相应内存。RT-DETR 的资源上限还约束输入 token 数与目标数量。

## 配方和统一数据

Mask R-CNN 使用 `models_rcnn` 组件、schema2 的 `segment` 任务（`TaskKind::instance_segment`）和 [COCO 配方起点](../../../recipes/vision/extensions/mask-rcnn.json)，当前工作流要求 FP32。默认 80 类时有 44,400,693 个可训练参数、159 个缓冲字段。输入沿用显式 ImageNet mean/std 及统一几何准备；COCO polygon/RLE、背景图和对象行顺序复用公共实例分割数据合同。模型默认随机初始化，预训练通过显式转换和加载启用。

训练目标包含 RPN objectness、RPN box、ROI classification、ROI box 和 class-specific mask BCE 五项。训练只对采样的正 ROI 计算掩码，匹配索引指向原始对象行，重复框不通过坐标反查身份；验证损失使用确定性 proposal 匹配。推理先完成回归框解码和 NMS，再使用同次前向的 FPN 特征计算最终框上的掩码，经一像素 padding、框扩展和双线性插值回贴画布，最后复用公共几何逆变换、RLE 输出和实例分割指标。

输入前景类标为 `0..C-1`，ROI 分类和 mask 通道内部使用 `1..C`，通道 0 为背景；COCO 类别按训练标注的 `categories` 顺序冻结，以名称和 source ID 校验/重映射验证集。原生权重键为 `detector.*`、`mask_head.{0,2,4,6}.{weight,bias}`、`mask_deconv.*` 和 `mask_predictor.*`；其中检测器保留已有原生 state，不能直接套用 torchvision 完整键表。

固定 torchvision `MaskRCNN_ResNet50_FPN_Weights.COCO_V1` 可离线转换。转换保留背景，按 COCO 原始类别 ID 升序选择 80 个前景通道，同时选择类别框回归的四行块和 mask 通道。官方缺失的 53 个 BatchNorm 计数器从零初始化。训练或验证配方的类别必须按相同顺序排列，使用报告的 `output_sha256` 绑定转换结果。训练使用配方 `initialization.weights` 和 `initialization.sha256`，预测或验证可传 `--weights` 和 `--sha256`。C++ API 在 `WeightConversionOptions` 中设置 `profile` 为 `torchvision-mask-rcnn-coco-v1`、`root` 为 `root`。torchvision 源码许可为 BSD-3-Clause，权重由用户从官方地址取得。 [官方权重](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth) · [torchvision 源码与许可](https://github.com/pytorch/vision/tree/b7d540b22fab0df4673898fb0aec2fc6954cddac)

```powershell
liuding-forge-vision convert-weights --profile torchvision-mask-rcnn-coco-v1 --source maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth --sha256 bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0 --output mask-rcnn-coco80.safetensors
liuding-forge-vision predict --recipe mask-rcnn.json --weights mask-rcnn-coco80.safetensors --sha256 OUTPUT_SHA256 --source image.jpg --output prediction
```

使用 COCO_V1 权重在小批量数据上微调时，可用 `initialization.freeze_prefixes` 保留 ResNet50 骨干的预训练 BatchNorm 仿射参数、运行均值、方差和计数器，其余层仍参与训练。下面从已配置预训练权重的配方生成包含全部 53 个 BatchNorm 模块的微调配方。暂停恢复时继续使用生成的同一份配方。

```powershell
$recipe = Get-Content -LiteralPath mask-rcnn.json -Raw | ConvertFrom-Json -AsHashtable
$blocksPerStage = @(3, 4, 6, 3)
$batchNormPrefixes = @(
    'detector.backbone.bn1'
    for ($stage = 1; $stage -le $blocksPerStage.Count; $stage++) {
        for ($block = 0; $block -lt $blocksPerStage[$stage - 1]; $block++) {
            $prefix = "detector.backbone.layer$stage.$block"
            foreach ($norm in 'bn1', 'bn2', 'bn3') { "$prefix.$norm" }
            if ($block -eq 0) { "$prefix.downsample.1" }
        }
    }
)
$recipe.initialization.freeze_prefixes = $batchNormPrefixes
$recipe | ConvertTo-Json -Depth 64 | Set-Content -LiteralPath mask-rcnn-finetune.json -Encoding utf8
```

直接 C++ API 为 `<jyppx/liuding/vision/models/rcnn/mask_rcnn.hpp>` 和 `<jyppx/liuding/vision/tasks/mask_rcnn.hpp>`。`MaskRcnnOptions` 分别限制 mask ROI 数、每个 head 中间张量的元素量；`MaskRcnnTaskOptions` 约束目标/输出及自适应采样工作量。默认各元素/采样额度为 67,108,864，ROI 上限为 4,096；这些额度不是整个 allocator 或进程峰值上限。目标投影是无梯度的 CPU FP32 自适应 ROIAlign，会回读设备上的目标；原始输出保留四级 FPN 图直到调用方释放，不作跨批缓存。

该模型独立绑定 `native-resnet50-fpn-mask-rcnn/v1` 身份，继续使用原生 Faster R-CNN 骨干、RPN、采样、损失和图像变换。比较模型数值时须固定输入几何和类别顺序。续训须保留相同模型/类别、完整优化器、RNG、数据和配方身份。ONNX/bundle 导出当前明确拒绝。

推理配方的 `image_size` 决定原生方形画布，示例值为 `640`。可以为同一份 COCO_V1 权重另建 `image_size: 800` 的推理配方，在自己的验证集上衡量小目标召回、掩码 AP 和显存。torchvision COCO_V1 默认按比例缩放，短边目标为 800、长边上限为 1333。比较这两种图像变换时，使用同一图像清单、原图坐标标注和 COCO 评估器，并在原生预测配置中设定 `confidence: 0.05`、`nms_iou: 0.5` 和 `max_detections: 100`。

在 Mask R-CNN 配方顶层设置 `"mask_rcnn_aspect_resize": true`，可让 `predict`、`val` 与训练中的完整预测指标使用比例缩放。输入按短边 800、长边上限 1333 缩放，右下以归一化零补齐到 64 的倍数，框按补齐前尺寸裁剪，掩码回贴原图。多图调用逐图处理。C++ 入口支持 CHW 或 HWC 的 RGB 输入，像素范围须声明为整数满量程或浮点单位区间。选项须与裁剪框同时启用，评估报告会记录选项。训练及计算验证损失时继续使用 `image_size` 指定的训练画布。

在 Windows/W7900 上，以同一份 COCO_V1 权重、80 类、COCO val2017 全部 5,000 张图和 pycocotools 2.0.11 评估。原生 640 方形得到框 AP 33.31%、掩码 AP 30.29%，800 方形得到 36.05%、32.61%。torchvision `0.29.0a0+rocm10.1.0` 默认缩放得到 37.89%、34.56%。三种配置的小目标掩码 AP 分别为 9.05%、11.37% 和 15.64%，Torch 保留显存峰值分别为 828、1,016 和 1,990 MiB。每种配置各运行一轮，使用独立的后端查找缓存。此结果覆盖固定权重的推理质量与单次资源测量，稳定吞吐和训练轨迹需要各自验证。

使用比例缩放和 `TORCH_BLAS_PREFER_HIPBLASLT=1` 复测相同的 5,000 图，独立 COCO 评估得到框 AP 37.86%、掩码 AP 34.79%、小目标掩码 AP 15.96%。固定的 512 图子集跨进程重复时，框、分数、类别和掩码逐值一致。该环境变量为本次 W7900 推理复现配置。比例缩放本身不设置 BLAS 后端。

`train` 与 `val` 读取 COCO 实例标注时接受有效多边形或 COCO RLE。默认多边形读取会折叠连续重复坐标，并拒绝自交、重叠和退化边界。可在实例分割配方的 `dataset` 或 `validation` 中设置 `"coco_polygon_rle": true`，按 COCO 栅格化规则将多边形转换为原图尺寸的列优先 RLE。已有 RLE 直接读取，坐标、框、面积、顶点和 RLE 预算仍受检查。采样点计入 `limits.max_geometry_checks`，生成的游程计入 `limits.max_rle_runs`。切换此选项会改变配方和数据身份，续训须保留原设置。`val` 报告 `native.mask_ap.r101/v1`，官方 COCO AP 使用独立评估器计算。

原生掩码 `val` 将原图二值掩码打包为 64 位字，精确计算同类掩码的交集及并集。普通目标使用交并比，crowd 目标使用交集除以预测面积。逐图检查预测数 × 标注数 × 每张掩码的字数，上限为 33,554,432，掩码元素和匹配对数也有各自上限。评估 COCO val2017 原始标注时，可在 `validation` 启用 `coco_polygon_rle`，设置 `max_geometry_checks: 90000000` 和 `max_rle_runs: 40000000`，并在 B1、`image_size: 640` 配方的 `evaluation` 中使用 `confidence: 0.05`、`nms_iou: 0.5`、`max_detections: 100`、`max_candidates: 65536` 和 `max_mask_elements: 134217728`。`dataset` 仍需要独立训练源。正式 COCO AP 继续按原图坐标用独立 COCO 评估器计算。

在上述配方与固定 COCO_V1 权重下，Windows/W7900 的公开 `val` 已对原始 val2017 全部 5,000 张图完成评估。`native.mask_ap.r101/v1` 的掩码 AP 为 30.2862%，AP50 为 49.4861%。

配方默认要求确定性算法。原生 GPU ROIAlign 反向会拒绝此模式。在使用该算子的 GPU 构建上训练 Mask R-CNN 时，可显式设置 `"deterministic": false`，并在暂停和恢复时使用同一配方。检查点可恢复训练状态，独立运行的逐位训练轨迹仍未通过验证。ROCm 实训对照应记录 MIOpen 查找库的起始状态，同一卷积几何选用不同 solver 时可产生浮点差异。

[扩展配方目录](../../../recipes/vision/extensions/)提供 schema2 起点，数据仍只进入 `VisionSample`、`ImageDataset` 和 `ImageBatch`。旧 schema1 及原五任务枚举保留；新增字段不能降级到 schema1。`template` 可生成指定模型与任务的起点。

```powershell
liuding-forge-vision template --model fcos_resnet50_fpn --classes 3 --output train.json
liuding-forge-vision check --recipe train.json
liuding-forge-vision inspect --recipe train.json --decode --output audit.json
liuding-forge-vision train --recipe train.json --output runs/extension-1
```

schema2 的 `extension.training_manifest`、`validation_manifest` 指向 `vision.dataset/v1` JSON，路径相对 manifest 解析。顶层至少包含 `image_root`、有序 `categories` 和 `images`；每个样本提供 `image`、`width`、`height`。目标文件必须留在 image_root 内。图片内容、标注和目标文件摘要绑定运行身份；训练/验证路径、内容和序列检查复用统一工作流。

| 任务数据 | 样本或顶层字段 | 语义 |
| --- | --- | --- |
| 多标签 | 样本 `labels` | 与类别数一致，`-1` 表示未知，`0/1` 表示负/正；训练损失还接受已知概率软标签，AP/F1 评估要求二值真值 |
| 语义 | 样本 `semantic_mask`；顶层 `semantic_ignore`、`semantic_encoding` | PNG class_index、palette_index 或 rgb_mapping；RGB 提供 `semantic_color_map: [{color:[r,g,b],id:n}]`；可用 `semantic_id_map: [[source,train],...]` 显式转训练 ID，未列出的源 ID 转 ignore |
| 深度 | 样本 `depth`；顶层 `depth_representation`、`depth_unit_scale` | safetensors：F32 `depth [1,H,W]` 和 BOOL `valid [1,H,W]`；当前 recipe 对应 `depth_meters` 或 `relative_inverse_depth`，两种指标口径严格区分 |
| 外部候选框 | 样本 `proposals: [[x1,y1,x2,y2],...]` | 顶层必须提供 `proposal_generator`、`proposal_inventory`；坐标来自当前输入图，训练采样不将验证 GT 当作候选框源 |
| 文本提示 | 顶层 `label_space_id`、`text_encoder_id`、`prompt_embeddings`、`prompt_dimension:512` | 完整有序词表、非零有限嵌入；或使用 literal `text_prompts` 和配方中的本地文本资产 |
| 视觉提示 | 样本 `visual_prompts: [[class,x1,y1,x2,y2],...]` | 与图像共同变换；每个类别都需要非空提示区域 |
| ReID/序列 | 样本 `identity`、`camera_id`、`sequence_id`、`frame_id` | identity 是本 split 的类别索引，类别对象的 `source_id` 是全局身份；训练/验证身份库存必须分离，检索验证需要跨 camera 正样本 |

实例分割在 `boxes` 的相同行序补充 `polygons: [object][ring][xy]` 或 `rles: [object][counts]`；RLE 采用 COCO 列主序，各行总数等于 width×height。

可选 `camera_intrinsics [3,3]`、对象对齐的 `track_ids` 和时间戳也保留在 typed payload 中。深度、候选框、提示、内参和 track IDs 随支持的几何变换同步；当前这些补充载荷拒绝透视、多源混合和未定义的投影组合。语义标签采用离散插值，深度采用 nearest 并独立传播 valid mask。manifest、张量、目标文件总量与中间画布均有显式预算。

## 训练策略

YOLOv8、YOLO11、YOLO12 的轴对齐检测、实例分割和姿态配方在匹配时将候选框的每条边扩展到第二级 stride 下限，绕原中心扩展，回归监督仍使用原框；该规则对应保留的 v8.4.177 TAL 定义。它不代表完整官方增强、训练配方或任务精度资格。直接调用 `YoloDetectionOptions` 的默认候选边长策略保持显式控制。

上述检测配方还启用 `YoloDetectionOptions::reference_score_order`，直接分配连续 `[B,A,C]` 目标分数，使 FP32 归约遵循官方顺序；不增加跨批缓存或额外完整复制。直接调用该选项默认 `false`，保留预测分数的内存排列。它会影响浮点训练轨迹，检测配方使用 v5 身份，不能从 v4 精确续训；分割、姿态和 YOLO26 的既有分数策略保持。该公开结构新增字段，消费者须以配套头文件和库重新编译。

YOLO26 检测配方可用 `yolo26_loss` 显式指定 `box_gain`、`class_gain`、`dfl_gain` 和 `one_to_one_topk`。`fixed_branch_gains:true` 使用独立的 `fixed_many_gain`、`fixed_one_gain`（均默认 1），不随 epoch 递变；不设置该策略时沿用原互补权重调度。该节参与训练和恢复身份，只适用于 YOLO26 检测，不能由权重文件名推断训练配方。

`yolo26_loss.candidate_side_policy` 独立选择候选边长规则。默认 `minimum-second-stride` 将所有小于第二级 stride 的候选边扩展至该值；`first-stride-threshold` 只扩展小于首级 stride 的边，扩展目标同为第二级 stride。前者对应保留的 v8.4.177 TAL 参考，后者对应较早的 `cb13d5f9cfbd6f299da3620c625f81d721dc2849` 完整训练参考。两者均绕中心扩展且不改变回归框。非默认选择绑定恢复身份，不能跨规则精确续训；训练对比须明确各自采用的参考与规则，损失系数、固定分支权重或权重文件名不会隐式选择它。

YOLO26 实例分割在 schema2 配方中可显式选择 `segmentation_loss:"positive-area-bce-dice"`：实例项按正样本数及连续归一化框面积求均值，必要时将 prototype 以 bilinear、`align_corners=false` 调整到实例掩码尺寸；semantic 项采用等权 BCE 与按图、按类求均值的 sigmoid Dice（平滑量 1），两项均使用检测的 `box_gain`。双分支按分项先乘 batch 数，再加权和归约；one-to-one 分支的 prototype 与 semantic 输出停止梯度。该目标对应固定 v8.4.177 分割损失数学，不代表完整官方数据处理、增强、AMP 或任务精度资格。

直接调用时，`TaskTargets::masks` 是 `[T,H,W]` 二值实例掩码，`semantic_labels` 是同网格的 int64 `[B,H,W]` 类别图，以 `-1` 表示背景。semantic 类别图显式决定重叠像素的单一监督类别。原生 canonical 投影按保留对象行依次覆盖，后行覆盖前行；其像素中心栅格化及原数据合同独立于上游 mask-ratio 和轮廓处理。每个展开的中间张量受 `max_mask_elements` 限制，该值不是整个进程或 allocator 的峰值上限。默认 `score-weighted` 保留原目标及配方身份；显式切换目标需以权重初始化开始新训练。

YOLO26 的 `positive-area-bce-dice` 分割配方还可选择 `segmentation_targets:{"profile":"opencv-overlap","mask_ratio":4}`，需要构建 OpenCV 后端。它仅接收每个保留对象的单环多边形：顶点向零截断为整数，原尺寸 uint8 填充后以 OpenCV 线性缩减到 `floor(H/ratio) × floor(W/ratio)`，ratio 范围为 1～64 且输出非空。按缩减掩码面积稳定降序排列对象，等面积保留原顺序；后行覆盖前行，输出二值实例掩码和单类别图，框随相同行排列。该选项及比例绑定恢复身份，切换后需开始新训练；未选择时保留 canonical 投影及原身份。此投影拒绝 RLE 和多环，不改变上游导入、几何增强或等面积排序的官方兼容范围。

`optimizer.weight_decay_overrides` 可显式覆盖指定参数或模块子树的权重衰减，例如 `[{"prefix":"model.enc_norm.weight","weight_decay":0.0001}]`。最长的点分隔前缀匹配生效，覆盖值为 batch 缩放后的绝对值，每条规则必须匹配至少一个可训练参数。规则参与配方和检查点身份；空规则列表沿用既有分组。

`selection_metric` 与调参 `objective` 使用同一份任务指标约束。下表指标名称带 `validation.` 前缀，需设置 `full_validation_metrics: true`。提供有效验证损失的任务也可使用 `validation.loss`。

| 任务 | 可用的任务指标 |
| --- | --- |
| 单标签分类 | top1、top5 |
| 多标签分类 | map、macro_f1、micro_f1 |
| 检测、实例分割、姿态、OBB | map、ap50 |
| 语义分割 | miou、pixel_accuracy |
| 深度 | mae、rmse；非相对逆深度还支持 absrel、delta1 |
| ReID | rank1、map |

ReID 的验证损失是零占位值。有验证集时保留 `selection_metric: "auto"` 可按 Rank-1 选优，也可显式选择 `validation.rank1` 或 `validation.map`，并将 `selection_maximize` 设为 `true`。调参时可用这两个检索指标或 `training.loss`，其中 `training.loss` 可用于无验证集的训练配方。

例如语义分割选用 `validation.miou`，深度选用 `validation.rmse`。显式指定指标时由 `selection_maximize` 或搜索 `maximize` 设置方向；深度误差与 loss 应取最小值。

可用 `calibrate --recipe multilabel.json --weights student.safetensors --sha256 HASH --output thresholds.json` 在显式验证 split 生成阈值与验证身份，再将输出 `extension_patch` 写入配方的 `extension`；阈值随推理及 bundle 配方保存。多标签默认 BCE，可设置 `extension.asymmetric_multilabel=true` 使用 ASL。未知类别不产生监督梯度。验证报告 mAP、micro/macro F1；阈值校准 API 要求显式验证集身份，训练集不能自动充当校准集。

分类蒸馏在配方中指定 `teacher_architecture`、`teacher_weights` 和 `teacher_sha256`。教师冻结、eval、无梯度，与学生共享同一增强视图；单标签采用温度缩放 KL，多标签采用 Bernoulli KL。特征蒸馏限定 ResNet 全局特征，学生的显式 projection 在优化器和 EMA 之前注册。教师状态参加完整检查点，导出只保留学生推理状态。

ViT/Swin 可显式设置 `activation_recomputation`。原生 autograd 包装保留 RNG/autocast，支持输入本身无需梯度的参数训练；拒绝有 running stats 的训练 BN/IN 与状态副作用，不支持高阶梯度。它是激活重计算，与训练文件检查点不同。

TF EfficientNetV2-S 的 schema2 配方使用同名字段选择模型专用的 BN+SiLU 重算，运行统计只在原前向更新，不使用上述通用包装；适用设备、精度、反向限制及时间/显存取舍见[模型组件](../models.md#创建模型)。

SimMIM 的 `model_patch_size` 对应 Swin 的 4 或 ViT 的 16，`mask_patch_size` 默认 32，`mask_ratio` 默认 0.6；mask 身份绑定 epoch、sample、occurrence 和 view。`extract-encoder` 输出单独的编码器初始化制品，完整续训仍使用原训练检查点；下游 head 替换和 key mapping 必须显式配置。

## 提示资产和导出

原生 CLIP 文本入口使用本地 plain UTF-8 merge 表与 native safetensors 权重，配方分别提供 `tokenizer_merges/tokenizer_sha256`、`text_encoder_weights/text_encoder_sha256`。Tokenizer profile 为 `clip.utf8-lower-bpe/v1`，使用 Unicode lowercase 和 byte BPE，要求有效且已规范化的 UTF-8，不包含 ftfy 文本修复。这里的原生模型、tokenizer 和资产身份不授予官方 checkpoint 数值资格。

```powershell
liuding-forge-vision prepare-prompts --recipe text.json --prompts literal-prompts.json --output context.json
liuding-forge-vision predict --recipe text.json --weights student.safetensors --sha256 HASH --source image.jpg --sample-data context.json --output predictions
liuding-forge-vision export --recipe text.json --weights student.safetensors --sha256 HASH --output bundle
liuding-forge-vision bundle-predict --bundle bundle --source image.jpg --sample-data context.json --output result.json
```

`literal-prompts.json` 是按类别顺序排列的字符串数组。`vision.input_context/v1` 还可携带外部 proposals 或视觉提示，坐标指向原图。编码后的 context 可重复使用；摘要绑定词表顺序、原文、编码器/词表版本与归一化规则。

扩展导出使用 `vision.onnx_bundle/v3`：固定 batch/H/W、float32/int32/int64 I/O、标准 ONNX 算子与逐输入签名。Fast R-CNN 增加固定行数 `[R,5]` proposals 输入，必须匹配导出时的 `--proposals × batch`；RT-DETR 只交付最后层 logits/归一化 boxes；SimMIM 增加 int64 patch_mask；文本和视觉模式分别增加 embeddings 或 visual_masks；prompt-free 只输入图像。ReID 交付 embedding，语义/深度交付数值场。旧 v1/v2 bundle reader 保留。

导出器遇到未支持的算子会报错，只有实际通过导出及 ORT 差分的具体 profile 才能作为部署依据；完整组合矩阵没有因开发预览而自动获得资格。YOLOE 各模式使用独立原生身份，未宣称与任意官方权重可互换。

## 序列跟踪

ByteTrack 复用有界 Hungarian、XYAH Kalman、高低分二次关联与生命周期；BoT-SORT 原生模式增加 XYWH、ReID 和 affine GMC。当前 GMC 使用有界 patch matching/稳健拟合，与官方光流实现不同。视频解码由调用方负责，训练套件接收帧样本或图片序列。

```powershell
liuding-forge-vision track --recipe detector.json --weights detector.safetensors --sha256 HASH --sequence frames.json --tracker byte_track --output tracks
liuding-forge-vision track-eval --ground-truth gt.txt --predictions tracks/tracks.txt --output metrics.json
```

`frames.json` 包含 `schema:"vision.sequence/v1"`、`sequence_id` 和 `frames:[{image,frame_id}]`，图片路径相对该文件，frame_id 严格递增。BoT-SORT 使用 `--tracker bot_sort --reid-recipe reid.json`，该配方须指定已验证摘要的 ReID 权重。工作流保留 detector 的低分框供二次关联，ReID 在原图框内裁剪后使用分类预处理。

公开 `Tracker` 支持 step/reset/snapshot/restore，失败的 step 和 restore 不提交半更新状态。快照包含 Kalman、外观、ID 分配与生命周期；跨序列先 reset。MOTA/IDF1/HOTA 接收已清除 ignored/crowd/distractor 的单序列标注，MOT CSV 只负责数值 I/O；完整官方评测协议仍需调用方匹配数据集过滤政策。
