# 视觉模型训练套件

视觉套件在同一个 C++ SDK 下提供模型选择、数据导入、训练与续训、验证、预测、参数搜索、权重转换及 ONNX 交付。产品尚未发布，源码版本为 `0.3.0`；架构实现、权重可用性、任务精度、恢复一致性与设备资格分别记录，`catalog` 中的资格字段不能用编译通过替代。仓库不附带预训练权重。

## 模型和组件

| 家族 | 已接入的模型选择 | 任务 |
| --- | --- | --- |
| 原始 YOLOv5 | n/s/m/l/x，P5/P6 | detect |
| Ultralytics YOLOv8、YOLO11、YOLO12、YOLO26 | n/s/m/l/x，参考实际存在的 P2/P6/Ghost 变体 | detect、classify、segment、pose、obb；以 catalog 列出的组合为准 |
| Faster R-CNN | ResNet50-FPN、RPN、ROIAlign | detect |
| 既有骨干 | 复用 models 注册表 | classify、classify_multilabel |
| 扩展视觉模型 | FCOS/BiFPN/ViT-Adapter、RetinaNet、SSD、Fast R-CNN、FCN/DeepLabv3、RT-DETR、YOLO-World/YOLOE、SimMIM、深度、ReID | 见[扩展任务](extensions.md) |

模型选择以 `catalog` 返回的 architecture/task/variant 为准。Fast R-CNN、开放词汇、跟踪与新增训练策略的具体原生 profile 见[扩展任务](extensions.md)；任意骨干/Neck/Head 自由组合不在支持范围。已有骨干各自的输入尺寸、预训练与资格约束继续适用，注册表可查询不代表任意尺寸都能训练。

旧版短 SPPF 配置的首个投影保留 SiLU 激活，与冻结上游解析器一致；带扩展参数的 YOLO26 SPPF 首个投影不激活。修复前旧版配置曾遗漏该激活，相关原生图现使用 `native-yolo-graph/v2/<配置SHA>`，其余图保持 v1；套件按架构 revision 绑定恢复与交付身份，旧 v1 训练检查点不能直接作为修复后图的精确续训检查点。

YOLO12 序列化 `.pt` 检查点可能在 A2C2f 的 7×7 depthwise positional encoding 卷积中携带 bias，而默认构造图没有这些参数。仅当 `map-weights` 报告这些 `attn.pe.conv.bias` 源键时，schema2 配方可设置 `model.yolo12_area_attention_positional_bias: true` 加入对应状态并使用 `native-yolo-graph/v6/<配置SHA>`。该项绑定模型、配方及恢复身份；其他 family 和没有 A2C2f area-attention 的图拒绝开启。默认 false 保留既有图与身份，切换后须以权重初始化开始新训练。

代码按 `vision/models`、`vision/ops`、`vision/tasks/data`、`vision/tasks/training`、`vision/tasks/workflow` 集中组织。默认关闭的组件包括 `jyppx::liuding::vision_ops`、`models_yolo`、`models_rcnn`、`models_vision`、`vision_tasks` 和 `models_ocr`。RCNN 还依赖既有 `models`。统一工具使用独立开关 `JYPPX_LIUDING_BUILD_VISION_CLI`。

独立 OCR 组件提供 [PP-OCRv6 tiny 检测、识别与整图 OCR](ocr.md)，文档包含原生训练、续训、评估和整图命令。

在已有依赖的兼容构建配置中启用所需组件：

```powershell
cmake -S . -B out/build/vision -DJYPPX_LIUDING_BUILD_DATA_IMAGE=ON -DJYPPX_LIUDING_BUILD_VISION_OPS=ON -DJYPPX_LIUDING_BUILD_MODELS_YOLO=ON -DJYPPX_LIUDING_BUILD_VISION_TASKS=ON -DJYPPX_LIUDING_BUILD_VISION_CLI=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build out/build/vision --config Release --target jyppx_vision_cli --parallel 2
```

扩展包增加 `JYPPX_LIUDING_BUILD_MODELS_VISION=ON` 和既有 `models`，其配方、数据及提示输入见[扩展任务](extensions.md)。RCNN 增加 `JYPPX_LIUDING_BUILD_MODELS=ON` 和 `JYPPX_LIUDING_BUILD_MODELS_RCNN=ON`。导出开启 `JYPPX_LIUDING_BUILD_ONNX_EXPORT`，离线推理开启 `JYPPX_LIUDING_BUILD_ONNX_RUNTIME`；按[部署文档](../onnx.md)准备对应依赖。图像叠绘需要 `JYPPX_LIUDING_BUILD_VISION_RENDER`。TensorBoard 需要 `JYPPX_LIUDING_BUILD_TELEMETRY_NATIVE` 及其明确选择的 nanopb 源码，并在配方设置 `tensorboard: true`。这些组件均不在配置时下载依赖。

## 配方与统一入口

`jpeg_backend: "libjpeg-turbo"` 显式选择已编译的 JPEG 加速后端；默认 `stb`。后端参与配方、数据及解码缓存身份，恢复时不能互换。构建依赖、像素和资源边界见[图像解码](../data_image.md)。

密集目标及 Mosaic/MixUp 可在 `yolo26_loss.max_assignment_pairs` 显式设置每图 GT 数与 anchor 数乘积的工作额度，默认 1,048,576，允许正整数至 2^30。640×640 的 P5 输入有 8,400 个 anchor，默认额度最多容纳每图 124 个目标；例如设置 16,777,216 可容纳 1,997 个目标。该选项仅适用于 YOLO26 detect，非默认值参与配方及恢复身份；它不改变标签、损失公式或分配算法，也不是进程内存或显存上限。此显式损失配方同时将已有 `preprocessing.max_targets` 用作整批数据及损失的目标行上限（默认 4,096）。应根据实际标注密度、增强及设备容量选择。

固定参数的检测数据处理可使用 `<jyppx/liuding/vision/tasks/data/opencv_preparation.hpp>`：`prepare_yolo_opencv_geometry` 执行最长边缩放、四图大画布拼接或 LetterBox，以及可选透视与框筛选；`prepare_yolo_opencv_color` 接收已完成几何处理的 MixUp 伙伴、显式混合系数、HSV LUT 和翻转参数。输入为 CPU uint8 RGB 与轴对齐框，输出保留对象来源；多源或透视结果不提供整图逆映射。函数不选择随机伙伴，不采样 Beta 系数，也不代表工作流已采用完整官方增强。

构建时设置 `JYPPX_LIUDING_VISION_OPENCV=ON`，并通过 `OpenCV_DIR` 提供 OpenCV 5.1.0 的静态 CMake SDK（core、imgproc 及其导出依赖）。不在配置阶段下载依赖；未启用时 `yolo_opencv_available()` 返回 false，显式调用抛出 `NotImplemented`。当前只验证 Windows x64/AMD Clang 24 下的 CPU 固定参数处理，GPU 内核、其他 OpenCV 版本及完整训练性能须独立验证。

YOLO 检测配方可添加 `yolo_original_data: {}`，在上述 OpenCV 后端执行按逻辑 worker 保留的 FIFO 伙伴抽样、Mosaic、透视、完整伙伴预处理与 Beta(32,32) MixUp，随后执行 HSV、翻转和 BGR 概率切换。参数复用 `augmentation`；`close_epochs` 只关闭多源组合，关闭时重置伙伴历史，颜色和翻转继续。检测框没有分割轮廓，因此 CopyPaste 不生效；不执行 Albumentations，CutMix 必须为 0。当前只接受方形画布、轴对齐检测框和完整可恢复的排列采样器，拒绝矩形或多尺度策略；评估为确定性最长边缩放及方形 LetterBox，不能据此宣称完整官方矩形验证或 COCO 训练质量已验证。

`YoloDataOptions::yolo_original` 可直接配置同一策略。协调端生成有界增强计划，像素处理并行；逻辑伙伴历史不受物理解码缓存命中或线程执行顺序影响。`max_plan_bytes` 默认 256 MiB，约束单轮计划及首尾伙伴历史的逻辑载荷，不包含前一轮尚在使用的计划或容器开销；`decoded_cache_bytes` 默认 256 MiB，按逻辑 worker 均分原始 RGB 缓存额度，不包括在途图像。该策略及资源选项参与恢复身份，检查点保留采样顺序和轮初历史，不保存整轮图像；除回到第 0 轮外，不允许跳过中间轮次。随机流独立于 Python/NumPy，原生预取不模拟 Python 跨轮提前执行，OpenCV 的可选加速后端也可能产生末位舍入差异；最终训练精度和性能应独立评测。

RT-DETR 的 `rtdetr_data` 拉伸配置可在 `evaluation`、`prediction` 中分别指定 `clip_boxes: false`，保留超出图像范围的预测框，以对应官方 TopK 后处理；默认仍裁剪。该设置参与恢复身份，只接受 RT-DETR 拉伸检测，原图还原拒绝裁切、补边和翻转轨迹。框的类别及置信度顺序不变；COCO 类别 ID 映射和统一评估器仍由评测入口明确提供。

`rtdetr_inference_validation: true` 在每批上只执行一次验证推理，不计算验证 loss，也不再逐图进行第二遍推理。它要求 `rtdetr_data`、完整指标、原始方向坐标和 `evaluation` 中未过滤的 `confidence: 0`、`multi_label: true`、`max_detections: 300`、`clip_boxes: false`；模型选择使用 `validation.map` 或 `validation.ap50`。指标使用导入时保留的原始标注及稳定正整数图像 ID，保留 crowd 和面积，每图每类最多 100 个预测框；最后不足一批的验证样本保留。`validation.json` 的 `execution` 为 `rtdetr.batched_inference/v1`，`coco_metrics` 汇总 COCO bbox 的 12 项 AP/AR（含面积区间和 maxDet 1/10/100，缺失类别结果为 -1）。该选择参与恢复身份，默认保留原验证路径；最终官方 COCO 全部指标仍需统一评估器核对。

`yolo_detection_validation: true` 使 YOLO26 轴对齐检测直接复用逐批验证 loss 的预测结果计算 COCO bbox 的 12 项 AP/AR，省去第二遍逐图推理，同时保留 loss、分项指标和 EMA 模型选择。它要求 COCO 验证源、完整指标、原始方向坐标、裁剪框且不筛选类别，与 RT-DETR 专用验证互斥；使用导入时保留的原始 crowd、面积及唯一正整数图像 ID，验证尾批保留。`validation.json` 的 `execution` 为 `yolo.batched_loss_and_inference/v1`；预测阈值及数量仍由 `evaluation` 指定，COCO 指标每图每类最多取 100 框。该选择参与恢复身份，默认保留原验证路径；最终官方 COCO 结果仍需统一评估器核对。

YOLO26 无 NMS 后处理仍遵循显式的 `multi_label` 选项：默认 `false` 时，每个位置仅保留最高分的类别；`true` 时，按位置和类别的组合排序，同一位置可以输出多个类别。对照官方端到端检测的类别组合 TopK 时，应在 `evaluation` 中明确设置 `multi_label: true` 和相同的阈值、`max_detections`；独立预测使用 `prediction` 中的设置。原生路径仍执行自身的候选额度、几何过滤及坐标还原，不能仅凭该选项宣称整个后处理逐位一致。评估配置变化影响指标及模型选择，已有检查点的精确恢复身份检查仍适用。

`save_best_checkpoint` 默认为 `true`。验证指标改善后，`best.safetensors` 保存当轮参与验证的原始权重或 EMA 权重。`best.json` 记录指标、权重 SHA256、从 0 开始的评估轮次、评估更新步和完整检查点恢复步。跨轮累积时，`best.checkpoint` 等到首个空累积窗口发布，保存的是该窗口的训练状态。恢复步可能晚于评估步。

`best.json` 的 `checkpoint` 为 `null` 时，当前最佳权重尚无对应的完整检查点。目录中可能仍有较早的 `best.checkpoint`，续训可使用已发布的 `last.checkpoint`。从完整检查点续训时，新目录继承最佳指标，新一轮指标改善后才生成该目录的最佳权重。设为 `false` 可关闭这三项输出，仍跟踪最佳指标、周期保存和最后检查点。该选项参与恢复身份。

`ema.update_rule: "multiply-add-floating-only"` 使用 `decay*(1-exp(-updates/ramp_updates))`，先分别计算 shadow 与 source 的浮点乘积，再相加，并保留初始化时的整数及布尔缓冲区；临时 source 乘积最多保留当前一个张量，对应原始 RT-DETR 的更新顺序。默认 `lerp-copy-integral` 保留既有 lerp 和整数复制语义。C++ 的对应入口是 `ModelEmaOptions::update_rule` 与 `RecipeSpec::ema_update_rule`；该选择绑定配方及 EMA 检查点身份，不同规则不能互相恢复。

`drop_last_training_batch: true` 丢弃每轮末不足 `batch_size` 的训练批次，验证仍保留所有样本；默认 false。该策略参与恢复身份，预热与调度按实际保留的训练批次数计算；若样本不足一整批会拒绝启动。

设置 `preprocessing.numeric_stage: "consumer"` 可让视觉流水线保留 CPU uint8 图像，在设备搬运后、批次游标提交前执行 float32 归一化。它复用相同的增强、标注与数值转换接口，减少传输图像的字节数；可配合 `pin_memory: true` 和 `non_blocking_transfer: true` 请求固定主存及当前调用流上的非阻塞传输。默认 `numeric_stage` 为 `worker`，默认传输为阻塞；自定义设置参与配方和数据流水线恢复身份。C++ 的 `YoloDataOptions::numeric_on_consumer` 仅改变 `make_yolo_data_pipeline` 内部执行位置，该流水线要求调用者未配置其他 consumer transform；直接调用 `prepare_yolo_batch` 仍返回已归一化的 float32 批次。此设置不保证吞吐提升，需在实际设备和配方下测量。

RT-DETR 检测配方可显式添加 `rtdetr_data: {}`，选择 uint8 RGB 的逐操作色彩扰动、随机扩展零边框、IoU 裁剪、框中心筛选、最小边长 1 的训练框清理、水平翻转及固定画布拉伸；验证仅使用拉伸。该配置只接受轴对齐检测框，拒绝与其他增强、矩形或 worker 多尺度混用。对象内可配置 `photometric_probability`、`zoom_out_probability`、`iou_crop_probability`、`horizontal_flip_probability`，默认分别为 0.5、0.5、0.8、0.5；`crop_trials` 默认 40，`max_crop_rounds` 默认 128，达到拒绝采样额度会报错，不静默改变增强。另可设置 `rtdetr_training_sizes: [480,512,544,576,608,640,640,640,672,704,736,768,800]`，在模型调用前对训练张量做最近邻方形缩放并保持目标框的归一化坐标；重复尺寸保留其采样权重，验证不缩放。随机流根据 seed、epoch、样本或批次身份确定，可恢复且不依赖 worker 执行次序；其随机数序列不等同于 Python/NumPy。上述数据与尺寸策略均进入恢复身份；固定参考检查不等于完整 COCO 训练精度资格。

[套件配方目录](../../../recipes/vision/suite/)为 YOLOv5 的 n、s、m、l、x 提供 P5/P6 检测起点，并为 YOLOv8、YOLO11、YOLO12、YOLO26 的五种容量提供分类、检测、OBB、姿态和实例分割起点。原有不带容量后缀的 YOLO 配方继续表示 n 型。它们是参数模板，需修改类别数、数据路径、设备和预算，不是已取得 COCO/ImageNet 精度的训练方案。旧的 [YOLOv8 检测示例](../../../examples/vision/README.md)使用单独的示例格式，继续用于小数据演示；原任务使用 `schema_version: 1`，新增任务使用 schema2；[扩展配方](../../../recipes/vision/extensions/)集中存放新增模型起点。

```powershell
liuding-forge-vision catalog --output catalog.json
liuding-forge-vision template --model yolo26n --task detect --classes 2 --output train.json
liuding-forge-vision check --recipe train.json --output resolved.json
liuding-forge-vision check --recipe train.json --explain-selection
liuding-forge-vision inspect --recipe train.json --decode --output data.json
liuding-forge-vision preview --recipe train.json --samples 8 --output preview
liuding-forge-vision train --recipe train.json --output runs/train-1
liuding-forge-vision resume --recipe runs/train-1/recipe.json --checkpoint runs/train-1/last.checkpoint --output runs/train-2
```

安装后的模板位于 `share/jyppx/recipes/vision/`。CMake 包版本、`version()`、构建记录和打包版本使用项目当前配置的 `0.3.0`；该配置值不表示已经发布。

配方路径相对配方所在目录解析；未知字段、错误任务组合和模型步长不匹配会报错。输出目录必须新建或为空，续训使用新的目录保存本次日志。`check` 检查配方和已安装模型选择，不读取全部数据或执行模型；`inspect`、`preview` 和 `preflight` 分别执行对应检查。`preflight` 没有任何成功候选时保留报告并返回退出码 2。

大规模标注可在 `dataset.limits` 和 `validation.limits` 分别显式设置 `AnnotationLimits` 的正整数资源上限，例如 `{"max_input_bytes":629145600,"max_nodes":100000000,"max_points":100000000}`；未填写的字段沿用默认值，未知字段、零、负数、小数和整数溢出会被拒绝。默认标注文档上限仍为 64 MiB，额度变更写入解析后的配方和恢复身份，不会自动关闭几何或内容检查。

COCO 检测数据可显式设置 `coco_detection_boxes: true`：读取有限 XYWH 框、裁剪到图像边界、过滤裁剪后面积非正的对象，并省略未使用的分割和旋转几何。空图片、crowd/ignore、非负源面积（包括超过图片面积的值）、类别及源 ID 保留；被过滤对象仍接受 ID 引用、唯一性和对象总量检查。该策略仅接受 COCO detect，写入数据和配方身份；低层 C++ `AnnotationReadOptions` 提供同名选择。默认严格解析继续拒绝无效几何，分割和姿态任务不使用此选择。

C++ `TrainRequest.phase_observer` 可观察数据导入、划分检查、内容哈希、模型、EMA、优化器、数据管线、Trainer 准备、恢复、fit 及最终制品阶段，阶段名以 `.started`/`.finished` 成对出现；失败阶段可能只有开始事件。`event_observer` 转发 Trainer 新产生的批次、优化器更新、验证和检查点事件，`batch_started` 位于数据批次取出之后。两类函数在调用线程同步执行，不进入配方或检查点身份，续训不重放历史；不得修改训练状态或随机数，观察函数异常会中止当前操作。默认没有 GPU 同步，测量者需明确选择主机提交时间或同步完成时间，并把观察开销计入结果。`load_vision_data` 的可选第三参数提供相同的数据阶段观察。

公开入口为 `<jyppx/liuding/vision/tasks/workflow/suite.hpp>` 的 `load_vision_data()`、`train_vision()`、`evaluate_vision()`、`predict_vision()`。`TaskBinding` 保留同一个模型状态，step 只执行任务 forward/loss，backward、优化器、AMP、调度和检查点由既有 Trainer 负责。

## 数据与预处理

底层始终使用现有 `AnnotationIndex`、`VisionAnnotationRecord`、`VisionSample`、`ImageDataset` 和 `ImageBatch`。外部数据格式只在导入边界区分，训练算法不直接读取 COCO/VOC/YOLO 文件。

| 外部布局 | 配方 dataset | 任务约定 |
| --- | --- | --- |
| COCO | JSON、image_root | 框、polygon/RLE 实例、COCO 关键点；OBB 可使用单个四点 polygon 或 oriented_bbox 八数扩展 |
| VOC | XML 目录、image_root、完整 categories | 检测；默认一基闭区间转连续边界 |
| YOLO | dataset YAML、train/validation/test split | 对应任务的 detect/segment/pose/obb TXT；姿态 shape 与 flip_idx 来自 YAML |
| LabelMe | JSON 目录、image_root、完整 categories | rectangle 检测、polygon 实例、四角 OBB；未提供 point 分组到 pose 的自动推断 |
| ImageFolder | classification_root、classification_validation_root | 文件夹类别的单标签分类 |

YOLO split 支持图片目录或 UTF-8 图片列表；最后一个 `images` 路径分量映射到 `labels`。空 TXT 为真负样本，缺文件默认报错，`allow_missing_labels` 显式允许其作为负样本。VOC/LabelMe 使用冻结类别表，各 split 按类别名称及源 ID 核对并统一顺序。转换输出复用同一份对象：`convert-data --recipe train.json --output annotations.json` 生成 COCO JSON，不复制图片；OBB 的 oriented_bbox 是本套件扩展。

YOLO 检测 split 读取归一化的中心和宽高。官方转换器按六位有效数字写 TXT，贴边框的角点可能因此略微超出画布。检测导入器要求每个字段在 [0,1] 内、宽高为正，并将偏差至多为对应轴长乘以 0.00000075 加 1e-9 像素的角点裁到边界。姿态、分割和 OBB 保留各自的几何检查。直接调用 `parse_annotations` 默认使用严格边界，可通过 `AnnotationReadOptions::yolo_bounds` 选择 `rounded_detection`。低层 `official` 选项采用参考加载器的字段范围，再将检测或姿态框裁至画布，仍要求裁后面积为正。更新公开选项后，消费者应使用配套的头文件和库重新编译。

像素输入为 CPU uint8 RGB，训练准备输出 float32 RGB NCHW、先映射到 `[0,1]` 再按配方 mean/std 标准化。确定性 LetterBox、resize/crop 和逆变换使用共享几何类型。预测输出以完成方向处理的原始显示图为坐标系。

`exif_policy` 默认 `reject`，遇到非标准 JPEG 方向要求明确选择。`encoded` 同步旋转编码坐标的图像和标注；`already_oriented` 只转图像并核对显示尺寸；`ignore` 保持编码方向。YOLO 归一化标签应选择 encoded，already_oriented 需用有明确尺寸的 COCO 等格式。默认不推断标签所属坐标系，不进行 ICC 色彩管理。

`verify_image_contents` 默认 true：启动时将图片实际内容加入训练/验证身份，并拒绝跨 split 的相同内容。数据集至少有 64 个样本且 `workers >= 2` 时，使用至多 `min(workers, 4)` 个线程并行读取和哈希；最多提前读取 64 个文件，摘要和错误仍按原始索引顺序处理，取消或异常后回收全部线程。worker 为 0/1 或更小的数据集使用串行路径；线程数不改变数据身份。恢复还要求文件在整个运行期间保持不变。关闭该选项时只绑定标注/路径等元数据，不能据此保证图片变化后仍有相同训练语义。

## 增强与加载

检测与相容任务提供 HSV、灰度、Gaussian/Median Blur、CLAHE、翻转、缩放/平移、旋转/剪切/透视、Mosaic、MixUp、CutMix 和实例 CopyPaste。几何同时更新框、polygon、RLE、关键点和 OBB，并保留来源身份与目标过滤。pose/OBB 拒绝未实现的 CutMix/CopyPaste 组合，OBB 拒绝会改变矩形语义的 shear/perspective；关键点翻转必须提供对称排列。

分类使用 RandomResizedCrop、ColorJitter、固定操作集合的 RandAugment、RandomErasing，以及带软标签的 MixUp/CutMix；验证使用确定性 resize/center crop。未实现 AutoAugment/AugMix。操作、插值和量化采用本套件版本化语义，尚未宣称与 PIL/OpenCV/Albumentations 逐像素等价。

随机抽样绑定 dataset、sample、seed、epoch、occurrence 和 view，不依赖物理 worker。`augmentation.close_epochs` 在末期关闭多源增强。rect 分桶采用稳定长宽比排序和批块 shuffle，拒绝与多源增强混用；有界 multiscale 只用于训练，按步长对齐。更换 batch/分组或配方会改变恢复身份。

`preprocessing` 可固定 LetterBox 的放大、居中、填充值与照片插值（默认 bilinear），以及 box/region 过滤、crowd/difficult 和目标容量政策；标注 mask 保持其离散插值合同。`augmentation` 可固定 Gaussian/median kernel、sigma、CopyPaste 遮挡上限及 projective 目标过滤，解析后的具体值进入配方身份。

`cache` 保存有界的确定性解码像素，RAM 返回独立 Tensor，磁盘条目验证内容摘要并原子替换；随机增强在缓存后执行。`workers`、`prefetch_batches`、`pin_memory` 复用已有数据管线。缓存/预取 Tensor 字节限额不等于操作系统 RSS/显存硬配额。关闭渲染时可通过 `preview --no-annotations` 保存像素与标签 JSON。

## 训练、迁移和恢复

优化器支持 SGD、AdamW 和原生 MuSGD；`auto` 在训练前解析为 RCNN 的 SGD、YOLO26 的 MuSGD、其余的 AdamW，并保存解析后配方。参数按 decay/no-decay/bias 分组，可按名冻结模块及 BN/buffer，或配置差分学习率。冻结和权重初始化先于优化器与 EMA 绑定。

固定梯度累积的学习率计划按训练采样器的批数计算，并纳入 `drop_last_training_batch` 和 `accumulation_tail`。计划为零或 `scheduler.warmup_updates` 大于等于计划更新数时，训练在初始化模型前报错。学习率按成功更新推进，AMP 溢出跳步不推进。YOLO26 动态预热仍按其批次规则运行。

旧版保存的完整检查点要求调度计划相同才可精确恢复。若 `drop`、`carry` 或采样补齐改变了计划，使用原版本续训以保留原曲线，也可以用已有权重初始化新训练。

`optimizer.name = "musgd"` 保留原 FP32 Newton-Schulz 运算；显式选择 `"musgd_bf16"` 使用融合 BF16 批处理正交化，可用 `muon_weight`、`sgd_weight` 设置两部分权重，默认均为 0.5。相同列数和缩放的矩阵分组计算，形状跨度过大时拆组，并在修改参数前检查批量 Gram 矩阵预算。`"musgd_bf16_separate"` 则使用 lerp 动量、逐矩阵 BF16 正交化，并保留各乘法、矩阵乘积、加法及最终缩放的独立舍入，适合对照采用该运算顺序的较早官方配方。其检查点数学身份为 `musgd/bf16-separate-ns/v1`；三种配置不能精确互相恢复，切换时须通过权重初始化开始新训练。三种配置均跳过缺失梯度，后端内核仍可能产生数值差异；配置名称本身不代表完整模型训练与官方实现等价或具有性能优势。

schema2 配方可为 `musgd_bf16_separate` 显式设置 `optimizer.capture_directions: true`，复用保持原运算及布局的方向图，默认关闭。当前优化针对兼容清单中的 ROCm 2.14 开发组合；流程在训练期间持有独占的非默认 GPU 流，数据搬运、模型及优化器共用该流，并在退出时同步并恢复调用者的流。CPU、NVIDIA、其他 LibTorch 版本以及不适用的 dtype、布局、别名、autocast 或 BLAS 策略使用原算法。关闭时不新增配方字段或改变已有身份；开启参与训练恢复身份，schema1 或其他优化器拒绝此选项。

图路径要求 FP32 参数、关闭矩阵乘法 TF32 并选择 rocBLAS。Windows ROCm 须在启动进程前设置 `TORCH_BLAS_PREFER_HIPBLASLT=0`；该后端不支持在运行时切换 BLAS，优化器不会修改全局策略。保留 hipBLASLt 时仍执行原逐矩阵算法。

直接使用 C++ 优化器时，设置 `MuSgdOptions::capture_directions` 并由调用者持有独占的非默认当前 GPU 流；默认流会走原路径。`direction_graph_replays()` 仅统计实例内方向图启动次数，不代表 SGD 完成次数，也不保存到检查点。一个优化器只保留一组拓扑；准备阶段采用 512 MiB 估算及驻留 reservation 增量检查，这不是总显存上限。图准备失败会在修改动量和参数前抛错；恢复、参数迁移、拓扑替换及析构会同步并清理图。开启选项后禁止在其他图捕获中更新，调用会在状态变化前拒绝；销毁外层图后方可恢复调用。优化器调用、迁移、恢复和销毁须串行，且不得让其他图与其共享捕获流的生命周期。

MuSGD 检查点 schema 2 单独保存未加权的组学习率，并核对其与内部 SGD 状态一致后原样恢复。schema 1 只保存加权值，无法保证反推后的原始浮点位完全一致，因此不能精确恢复；已有模型权重仍可用于初始化新训练。此状态格式版本与上述优化器数学身份独立。

支持梯度累积、裁剪、成功更新驱动的预热/余弦调度、显式 nominal/effective batch 的 decay 缩放、EMA、best/last/周期保存和早停。固定 `class_weights` 仅用于训练，验证损失清除类权重；数据统计只应来自训练集。调度器和 EMA 不随 AMP 跳步推进。

可选 `accumulation` 对象指定 `reduction`（`mean` 或 `sum`）及 `tail`（`flush`、`drop` 或 `carry`）；默认平均 loss 并在轮末校正更新尾窗。`sum` 直接累加任务 loss，`carry` 保留梯度到下一轮并在运行完成时丢弃剩余尾窗。自定义策略进入恢复身份；跨轮保存只在空梯度窗口完成，详见 [Trainer](../training.md#trainer-与-fitrequest)。这两项设置不启用动态累积或按批预热。

现代 YOLO 的分布解码、目标匹配和检测损失显式使用 FP32，即使模型处于 FP16 autocast；检测损失分支共享精度转换，在汇总梯度后才转换回输入精度。与上游对照时须同时核对损失精度策略；上游默认 autocast 的解码与相同输入下的 FP32 损失不保证逐位一致。完整梯度及更新等价资格须按模型和配方分别验收。

启用默认关闭的原生视觉 GPU 内核时，已校验目标的轴对齐检测损失可融合 FP32 分配计算，适用指数为 `assignment_alpha=0.5`、`assignment_beta=6`。它保留原 ATen top-k、归一化、损失精度及分配预算；直接调用 `assign_yolo_targets`、追踪及不适用输入仍使用原路径。构建要求见[原生视觉 GPU 内核](../../../CONTRIBUTING.md#构建与验证)；启用选项本身不代表相对官方实现的精度或性能资格。

YOLO26 检测、实例分割和姿态配方绑定 `yolo26-e2e-fp32/v5` 数值语义：双分支初始权重为 0.8/0.2，在 `max(epochs-1,1)` 处达到 0.1/0.9；one-to-one 在七个候选完成冲突处理后保留一个匹配。轴对齐目标的候选边长以第二级 stride 为下限，包含边长介于首层与第二级 stride 之间的目标，真实回归目标不扩张；冲突解算仅允许包含该 anchor 的有效候选参与。旧 v4 检查点须经权重初始化开始新训练，旋转框数值身份保持。`YoloDetectionOptions` 可显式选择候选边长下限、触发阈值与冲突后的二次 top-k；直接调用的默认配置保留原候选策略。

YOLO26 旋转框进一步绑定 `yolo26-obb-fp32/v4`：宽或高小于 2 像素的目标不参与损失，候选旋转框按第二级 stride 扩张并包含边界，回归使用原始目标。ProbIoU 回归在网格单位下使用 0.01 协方差下限，匹配不加此下限；直接距离回归分别归一化预测和目标，并加入按长宽比加权、以 π 为周期的角度损失。预测共用一次 FP32 转换，汇总各分支梯度后才转回模型输出精度。`YoloTaskOptions::angle_gain` 默认 1，仅作用于此角度项。旋转框旧身份检查点须按权重初始化方式开始新训练。

YOLOv8、YOLO11、YOLO12 的轴对齐检测配方在规范 JSON 后绑定 `yolo-detection-fp32/v5`，候选框边长按第二级 stride 扩展，并按官方连续目标分数顺序归约；实例分割与姿态配方保留同一候选边长规则及 `yolo-detection-fp32/v4`，这些模型的旋转框及 YOLO-World/YOLOE 配方保留 `yolo-detection-fp32/v3`。数值语义与模型架构 revision 分别进入运行身份。旧身份的检查点不能直接作为新路径的精确续训检查点，可按现有权重初始化接口开始新训练。分类、原始 YOLOv5 及其他模型的配方身份保持原规范 JSON 哈希。

`deterministic` 默认开启，在训练作用域要求确定性算法并关闭 cuDNN benchmark，结束后恢复调用方设置；缺少确定性实现的操作会明确失败，可显式关闭以运行此类模型。同一软硬件环境下的精确 CUDA 恢复还需设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。`initial_loss_scale` 控制 CUDA FP16 的初始动态损失缩放，默认 65536；较短训练可显式降低它，避免初始化阶段多次溢出而尚未完成有效更新。两项设置都进入配方与恢复身份。

`full_validation_metrics` 默认开启，验证损失之外再完整执行任务评估。自动选优使用分类 top1、检测或多标签 AP、语义 mIoU、深度 RMSE、ReID rank1 或重建 loss。提供有效验证损失的任务关闭完整指标时按验证损失自动选优。[ReID 有验证集时需保留完整指标](extensions.md)。各任务分别使用框 AP、实例 mask AP、OKS AP 和精确四边形 AP，报告逐类与 PR 数据。诊断混淆矩阵另用明确的框 IoU 和置信度口径。

`check --explain-selection` 输出选优和早停共用的有效指标、比较方向和来源。选择 `auto` 时由任务推导方向。显式指定指标时沿用 `selection_maximize`，省略该字段仍使用兼容默认值 `true`。报告会提示非惯用方向，例如最大化验证损失，并给出 `recommended_maximize`。它不改动配方、训练决策或调参的 `maximize`。普通 `check` 仍输出可回读的配方。要区分显式配置和省略字段，请检查原始配方。

检测及几何任务同时报告 AP50，可通过 `validation.ap50` 选优或调参；评估报告保存 score/candidate/max_det、空类排除和密集目标容量诊断。指标的逐图逐类容量取配方的 `evaluation.max_detections`。姿态的 `keypoint_sigmas` 同时进入训练损失和 OKS，17 点人体模板显式采用 COCO sigmas；留空采用均匀 `1/K`，自定义骨架应提供自己的数值。分类 top1/top5 使用全部类别，不受展示过滤影响。

`last.checkpoint` 包含模型、优化器、scheduler、RNG、数据游标、回调、GradScaler 和 EMA 等恢复状态；safetensors 只用于初始化/推理。每个输出段写 recipe/identity/initialization、metrics JSON/CSV、HTML 和训练结果，启用时写独立 TensorBoard 目录。完整设备、跨进程恢复和精度矩阵仍需分别验收。

`diagnostics` 默认关闭。设置 `enabled=true` 可复用已有 Trainer 诊断；`measure_data_wait` 记录成功取批的主机耗时，`gradient_norm_every` 按更新尝试采样裁剪前梯度 L2，并支持 max_tensors/max_elements/tile_elements/max_scratch_bytes 的扫描边界。诊断计数、抽样位置和已捕获耗时进入检查点，diagnostics.json 保存带输入/构建身份的结构化结果；performance.json 另外记录本次输出段的实际训练样本数、最大逻辑 batch Tensor 字节与 fit 吞吐。fit 墙钟包含验证和检查点操作，取批时间包含消费者变换/传输，二者都不是纯磁盘 I/O、进程 RSS 或 GPU 峰值测量。

## 权重导入与调参

```powershell
liuding-forge-vision convert-weights --source upstream.pt --sha256 INPUT_SHA256 --root model --output upstream.safetensors
liuding-forge-vision map-weights --recipe train.json --source upstream.safetensors --sha256 SAFE_SHA256 --output mapping.json
liuding-forge-vision preflight --recipe train.json --batches 2,4,8 --output preflight.json
liuding-forge-vision tune --recipe train.json --search recipes/vision/suite/search-detect.json --output runs/search-1
```

默认转换用 C++ 提取现代 PyTorch ZIP 中的 Tensor、Parameter、OrderedDict 和 inert Module 状态，支持明确列出的协议和重建形式。root 显式选择 model/ema/state_dict/root，转换保持源键名并输出摘要和来源元数据。旧式非 ZIP 的固定 Mask R-CNN COCO_V1 文件使用[专用转换配置](extensions.md#配方和统一数据)。模型兼容性由后续严格加载校验。

`map-weights` 只按确切名称、已声明的别名及 shape/dtype 生成报告，不按相同 shape 猜层。审核后把报告的 `key_mapping` 放入配方 `initialization`，同时指定 weights 和 sha256。默认严格加载；显式 replace_head_prefixes 允许保留新 head，ignored_source_keys 允许确认的额外源键，retain_buffer_keys 只允许保留确切的派生 buffer。报告列出加载、忽略和保留项目。官方预训练制品的来源、映射与质量尚未全部核验，catalog 保持 pretrained_weights=false。

预检对实际样本和一次性模型执行 loss/backward/update，比较 AMP 与 FP32 输出，恢复全局 RNG；不会修改正式训练对象或游标。AutoBatch 是受候选数、Tensor 字节和 CUDA 空闲显存比例约束的建议，报告当前活跃分配差值，不承诺未来训练峰值必定适配；正式 batch 由用户在配方固定。

训练目录内的 `experiment/` 复用已有 SQLite run store 和 CAS，登记配方、结果、模型和 best/last 检查点；搜索目录的同名存储按 trial 登记评分检查点及观测。CAS 会增加磁盘使用，摘要相同的内容在各自存储内去重；中断时已保存的本地检查点仍可恢复。

搜索支持 uniform/log_uniform/integer/discrete、条件参数、固定 seed 的 random/evolution、trial 预算与训练早停。默认串行，CLI 通过已有 LocalProcessRunner 为每个 trial 启动本机原生子进程，保存有界 stdout/stderr 和退出/超时收据；`--trial-timeout` 设置每次 attempt 的秒数。`--execution in-process` 显式选择进程内执行。C++ 默认执行器在进程内运行，也可通过 `execute_vision_trial` 注入相同的原生 launcher。保留待完成候选、每个 trial 的配方/attempt/checkpoint/观测和 best.recipe.json；再次使用同一搜索目录恢复。启用原本关闭的增强需 allow_enable。自定义 TrialExecutor 需要自行实现其中断恢复。TPE/ASHA/PBT 与并发 trial 尚未接入。

## 预测和 ONNX

```powershell
liuding-forge-vision val --recipe train.json --weights runs/train-1/best.safetensors --sha256 WEIGHTS_SHA256 --output validation.json
liuding-forge-vision predict --recipe train.json --weights runs/train-1/best.safetensors --sha256 WEIGHTS_SHA256 --source image.jpg --output prediction --text --render --crops --warmup 2
liuding-forge-vision export --recipe train.json --weights runs/train-1/best.safetensors --sha256 WEIGHTS_SHA256 --role ema --fuse --output bundle
liuding-forge-vision bundle-predict --bundle bundle --source image.jpg --output prediction.json
```

val/predict/export 需要明确权重与摘要；开发时 `--random-init` 显式选择未训练模型。标准结果包含 boxes、scores/classes，以及任务对应的 mask、keypoints 或 oriented_corners，支持 JSON/TXT、叠绘和裁剪。阶段计时区分预处理、模型执行、后处理与预热，CUDA 使用同步后的墙钟时间；不以单张耗时宣称吞吐资格。

ONNX 导出用独立 CPU eval 副本、固定 batch/H/W、FP32、opset 17。YOLO 输出原始任务 Tensor，C++ 复用对应解码器；YOLO26 保留其无 NMS 语义。RCNN 在图内执行 RPN 选择/NMS/ROIAlign，以固定上限 proposal 和 int64 有效行标记交付，再在图外完成检测解码。动态 H/W 和任意 opset 尚未接入。

`export --batch N` 固定导出的批大小，默认 1；C++ bundle API 需要提供相同数量的图片，单图 CLI 适用于 batch=1。RCNN 的 `--proposals N` 固定每图保留的 RPN proposal 数，默认 300，范围 1..2048；有效标记区分真实行与补齐行。该上限会截断候选，应随模型和数据单独验证其对最终检测的影响。

`--fuse` 在支持的 YOLO 副本中折叠 Conv/BN，记录融合块数与输入/输出权重角色；RCNN/既有骨干没有通用融合承诺。fused safetensors 供推理定义使用，不能直接装入未融合训练模型或当作 exact resume。bundle v2 记录模型摘要、完整确定性前后处理配方和类型配置；写齐后才发布目录。

离线 bundle 使用原生 TypedSession CPU 配置档执行。独立 `<jyppx/liuding/deployment/onnx_runtime/typed_session.hpp>` 提供 FP32/int32/int64、命名输入、固定维及有明确上限的前导动态输出；旧的 FP32 Session 维持原合同。动态结果由 ORT 内部分配后校验实际尺寸，逻辑 I/O 上限不等于 ORT 中间分配硬上限。各模型仍需独立 checker、raw 数值与完整任务结果验收，当前导出实现不代表全矩阵已取得部署资格。

模型架构配置和来源条款见[模型来源与许可](../../../third_party/licenses/MODEL_PROVENANCE.md)。
