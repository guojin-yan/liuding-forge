# PP-OCRv6

`JYPPX_LIUDING_BUILD_MODELS_OCR=ON` 启用 C++ 组件 `jyppx::liuding::models_ocr`，包含检测、识别、训练图和损失。使用已安装组件时，CMake 项目可请求 `find_package(jyppx REQUIRED COMPONENTS models_ocr)`。整图推理和数据预处理另需 `JYPPX_LIUDING_OCR_OPENCV=ON`，通过 `OpenCV_DIR` 提供静态 OpenCV 5.1.0 的 core、imgproc 和 geometry。统一命令行还需启用视觉任务及 `JYPPX_LIUDING_BUILD_VISION_CLI=ON`。Windows ROCm 配方用 LibTorch 的 `cuda:0` 设备名。

## 整图 OCR

```powershell
liuding-forge-vision ocr --source page.png --det-weights det/inference.pdiparams --rec-weights rec/inference.pdiparams --dictionary ppocrv6_tiny_dict.txt --output lines.json
```

结果按读序返回 `lines`。每行含原图像素坐标 `quad`、`detection_score`、UTF-8 `text` 和 `recognition_score`。检测采用 DB，按四边形透视裁切，窄高文本行旋转后送入 CTC 识别器。模型输入为单张原始方向图像。C++ 入口 `PpOcrV6TinyPipeline::recognize` 接收 CPU RGB `uint8[H,W,3]`，可设置 `OcrOptions`。tiny 检测器和识别器均可独立选择固定部署权重或相应本地 checkpoint，使用 `--det-checkpoint` 或 `--rec-checkpoint` 替换对应权重参数。`--rec-weights` 也可直接使用下述固定识别训练权重。

`ocr` 和 `ocr-eval` 可用 `--det-model ppocrv6_small_det --det-weights small_det/inference.pdiparams` 选择 small 部署检测器。small 使用官方 DB 框阈值 `0.45`，输出带有 `"det_model":"ppocrv6_small_det"`。加载 small 训练检查点时，用 `--det-checkpoint` 代替 `--det-weights` 并保留 `--det-model ppocrv6_small_det`。C++ 可将 `PpOcrV6SmallDet` 或 `PpOcrV6SmallDetTraining` 传入 `PpOcrV6TinyPipeline`，并在 `OcrOptions` 中指定 `box_threshold = 0.45`。

检测和识别型号可独立选择，默认均为 tiny。选用 `--rec-model ppocrv6_small_rec` 时，提供固定 Paddle 训练权重 `PP-OCRv6_small_rec_pretrained.pdparams` 或原生 `--rec-checkpoint`，并使用 `ppocrv6_dict.txt`。整页识别运行 small 训练图的 CTC 分支，使用 18,710 类的字典和 48 像素高的动态宽度裁片，JSON 记录 `"rec_model":"ppocrv6_small_rec"`。C++ 可向同一个 `PpOcrV6TinyPipeline` 传入 `PpOcrV6SmallRecTraining` 及对应字典。

用 `--det-model ppocrv6_medium_det --det-weights medium_det/inference.pdiparams` 选择 medium 部署检测器，用 `--rec-model ppocrv6_medium_rec` 选择 medium 识别器。medium 识别接受固定训练权重或本地识别检查点，与 small 共用 `ppocrv6_dict.txt`。C++ 可将 `PpOcrV6MediumDet` 与 `PpOcrV6MediumRecTraining` 传入 `PpOcrV6TinyPipeline`，并在 `OcrOptions` 中设置 `box_threshold = 0.45`。

```powershell
liuding-forge-vision ocr-eval --manifest test.txt --det-model ppocrv6_medium_det --det-weights medium_det/inference.pdiparams --rec-model ppocrv6_medium_rec --rec-weights PP-OCRv6_medium_rec_pretrained.pdparams --dictionary ppocrv6_dict.txt --device cuda:0 --output pages.json
```

```shell
liuding-forge-vision ocr-eval --manifest test.txt --dictionary ppocrv6_dict.txt --det-model ppocrv6_small_det --det-checkpoint det.checkpoint --rec-model ppocrv6_small_rec --rec-checkpoint rec.checkpoint --device cuda --output metrics.json
```

`ocr` 和 `ocr-eval` 支持 `--granularity word`，C++ 对应 `OcrOptions::granularity = OcrOutputGranularity::word`。默认 `line` 维持行级输出。词级模式使用同一次 CTC 前向中置信度至少 0.5 的内嵌 ASCII 空格切分横向裁片，并把估计的词框投回原图。单个区域最多拆为 16 个词。没有可靠边界、旋转过或几何无效的区域继续按整行返回。成功拆出的词继承原框的检测分数，识别分数按各词保留的 CTC 步计算。CLI 词级结果额外包含 `"granularity":"word"`，其 `lines` 数组仍使用原字段。

`ocr` 和 `ocr-eval` 可显式指定 `--det-resize paddle-short-side`，使用 PaddleOCR v3.7.0 检测预处理的短边规则。先将不足 736 像素的短边按比例放大，再将过长的长边限制到 4000 像素，最后将高宽取整到 32 的倍数。C++ 对应 `OcrOptions::detection_resize = OcrDetectionResize::paddle_short_side`，该模式使用固定的 736 和 4000。CLI 结果会记录 `"det_resize":"paddle-short-side"`。默认 `long-side` 使用长边上限 960，通常需要更少显存。

整图流水线对 DB 最小外接矩形做连续扩张，随后将顶点舍入到原图像素。与使用整数多边形偏移的 PaddleOCR DB 后处理对照时，应分别比较解码后的像素、检测概率图和裁切框。JPEG 解码差异可能改变临界框的取舍，裁切框的像素级差异也可能改变转写。

复现整图差异时可向 C++ 接口提供解码后的 RGB 像素，并用同一份像素转成 BGR 作为 PaddleOCR 预处理的输入。检测使用同一画布，识别对照再固定四边形和裁片宽度。独立检测命令 `ocr-val` 使用配方的固定高宽。`ocr-eval` 按原图比例将长边限制为默认的 960 像素，再将画布两边取整至 32 的倍数。报告检测或整图指标时应注明画布设置。

识别画布宽度按每个裁片计算，最小 320、最大 3200。`recognition_batch_size` 限制单个窗口的裁片数，窗口内仅把画布宽度相同的裁片分到同一批。与按宽高比分组并统一加宽画布的推理结果比较时，应固定画布宽度。右侧补零范围变化可影响 CTC 转写。

Windows/W7900 上的动态尺寸推理应分别报告首次使用后端缓存和复用缓存的耗时。用固定 PP-OCRv6 tiny 部署权重处理同一 128 张 COCO-Text 派生页面，预热 16 页后，首次 W7900 进程的 128 页区间为 27.39 秒，复用该任务缓存的两次进程为 2.67 和 2.68 秒。三次预测一致。该区间包括 JPEG 读取与解码、检测、裁片识别和结果整理。

在 Windows ROCm LibTorch 2.14.0 构建中，`ocr`、`ocr-eval` 和 `ocr-val` 使用 CPU 时，将进程已加载的 ROCm OpenBLAS 限制为单线程，以减少其工作区的私有内存提交量。启用 oneDNN 时，若 ATen 的算子内线程数原为 1，CLI 会将其提升至 2，使受影响的 1×1 卷积可走 oneDNN。此设置在命令进程内生效。

对内存受限的 OCR CPU 推理，可在启动独立进程前将 `ONEDNN_PRIMITIVE_CACHE_CAPACITY` 和兼容名 `DNNL_PRIMITIVE_CACHE_CAPACITY` 都设为 `16`。容量按 primitive 条目计，并由同一进程内的 oneDNN 算子共享。Windows 纯 CPU LibTorch 2.14.1 的原生 C++ 整页接口在固定 128 页、单线程、预热 16 页的独立对照中，峰值私有提交量从约 525 MiB 降至 222 MiB，峰值 RSS 从 285 MiB 降至 203 MiB，128 页热态从 10.34 秒增至 10.95 秒，完整预测一致。同一批图使用 Windows ROCm 构建的 `ocr-eval --device cpu`，私有提交量从 796 MiB 降至 504 MiB，RSS 从 502 MiB 降至 430 MiB，全程从 13.63 秒增至 14.63 秒，完整评估报告一致。各数字取两轮中位数。

在 ICDAR2015 Challenge 4 的同一 500 页测试集上，使用固定部署权重和短边 736 规则时，C++ 与 PaddleOCR v3.7.0 的定位 Hmean 为 40.80% 和 40.15%，使用同一输出顺序匹配及原样文字核对的整页严格转写 Hmean 为 18.73% 和 19.05%。Windows/W7900 复用后端缓存后，预热前 16 页的两次完整 500 页循环为 16.71 和 16.41 秒，含原图读取、校验、解码和预测整理。官方参考使用 Paddle CPU 3.3.1，缺少同设备的 GPU 计时。

## 整图评估

```powershell
liuding-forge-vision ocr-eval --manifest pages.json --det-weights det/inference.pdiparams --rec-weights rec/inference.pdiparams --dictionary ppocrv6_tiny_dict.txt --output metrics.json
```

命令支持与整图推理相同的设备和权重参数。JSON 清单每页包含一张图和原图坐标标注。例如 `[{"image":"page.png","boxes":[{"quad":[[12,8],[90,8],[90,28],[12,28]],"text":"OCR"}]}]`。图片路径相对清单解析。区域可加 `"ignore":true`，忽略区域可省略文字，其他区域必须提供非空文字。也支持 `.txt` 的 PaddleOCR 检测清单，其中 `transcription` 为 `###` 的区域视为忽略。

结果包含页面数、清单和图片内容的 `dataset_sha256`，以及 `localization` 和 `end_to_end` 的匹配数、预测数、标注数、precision、recall 和 Hmean。按流水线读序处理预测，先剔除与任一忽略区重叠超过预测面积一半的框，再与 IoU 大于 0.5 的未匹配标注作最大 IoU 匹配，平手按标注顺序。端到端命中还要求整行文字逐字相等，保留大小写与空格。报告另含成功定位的匹配对上的整行精确匹配率。分母为零时对应指标为零。该命令使用 Liuding Forge 的计分口径，各数据集的官方结果需用相应官方评估器单独报告。

独立识别的 `ocr-val` 从行清单读取预裁片，按配方设置固定画布并对清单中的全部样本统计字符错误率。整图评估的转写精确匹配率只统计检测成功定位的词，受框的位置、透视裁切和动态画布影响。排查裁切误差时，可在同一批成功定位的词上使用同一份解码像素、识别权重和画布，分别按标注框与预测框裁切并比较转写。

按词标注的整页数据可使用 `ocr-eval --granularity word`。该命令按输出顺序匹配未占用的标注，要求四边形 IoU 严格大于 0.5。端到端命中还要求转写原样相等。与 Paddle 的词框输出比较时，应固定图像与标注、父框识别置信度门槛和匹配规则，并记录词组规则与坐标回贴方式。Liuding Forge 对可靠的内部空格做透视回贴，并保留无法拆分的父框。PaddleX 的 `return_word_box` 按 CTC 字符组生成词框，词组和边界可能不同。 [PaddleX 词框实现](https://github.com/PaddlePaddle/PaddleX/blob/e0068ce0bfe75b2992e5b38d06a0393c70f887f7/paddlex/inference/pipelines/components/common/cal_ocr_word_box.py)

## 模型接口

`PpOcrV6TinyDet` 和 `create_ppocrv6_tiny_det` 接收检测 `inference.pdiparams` 的完整字节。模型输入为 BGR FP32 `[B,3,H,W]`，两边为 32 的倍数。调用 `prepare_ocr_detection` 可取得已按通道归一化的输入。输出为 `[B,1,H,W]` 的文本区域概率。

`PpOcrV6SmallDet` 和 `create_ppocrv6_small_det` 使用同一张量接口。small 的 PPLCNetV4 和 RepLKFPN 部署图有 162 个参数张量、2,453,353 个参数元素。固定 `inference.pdiparams` 的 SHA-256 为 `5043d4ccc8d63402ccea8feefcee4db57077431a873e78d2191836a178a492da`。官方模型卡声明 Apache-2.0。 [固定 small 检测模型](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det/tree/106c97591b235f607453300d9fc8c1cad1b25488)

在 `<jyppx/liuding/vision/models/ocr/ppocrv6_tiny_rec.hpp>` 中，`PpOcrV6TinyRec` 和 `create_ppocrv6_tiny_rec` 接收官方 `inference.pdiparams` 的完整字节。前者直接调用 `forward`，后者通过 `nn::ModelAdapter` 接收一个输入张量。模型以 CPU FP32 初始化，调用者负责选择和迁移推理设备。

输入为已裁切、归一化到 `[-1,1]` 的 BGR `float32[B,3,48,W]`，宽度为 5 到 3200。等比例缩放和右侧补零由调用者完成。同一批次共享画布宽度。输出为 `[B,floor(ceil(W/4)/2),6906]` 的 CTC 概率。`forward_features` 返回池化前的 stem 和四个骨干阶段特征。调用前保持模型处于评估模式。

`PpOcrV6TinyDictionary` 接收固定字典的原始字节。其 `decode` 按批次返回 UTF-8 文本和所保留字符的平均置信度。相邻重复分类被合并，blank 可分开两个相同字符。空识别结果的置信度为零。若使用右侧 padding，解码仍覆盖模型返回的全部时间步，与固定上游的贪心 CTC 解码一致。

## 权重与字典

固定部署来自 PaddlePaddle 发布的 `PP-OCRv6_tiny_rec`，模型仓 revision `0736086f72f666350ebcdc0c3a504eeac89cdfad`，模型卡声明 Apache-2.0。原生部署有 82 个参数张量、8 个缓冲张量及 1,103,710 个参数元素。线性层保留 Paddle 的输入维在前布局。 [模型卡](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec/tree/0736086f72f666350ebcdc0c3a504eeac89cdfad)

| 文件 | SHA-256 |
| --- | --- |
| `inference.pdiparams` | `bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57` |
| `inference.json` | `b5b14770c7dcf092781e92f4278a2ae5f95048f08b4b8a04140e88cb2745f147` |
| `ppocrv6_tiny_dict.txt` | `c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd` |

字典来自 Apache-2.0 PaddleOCR v3.7.0，固定提交 `b03f46425e8ff4442b268ce449e3eef758146cd4`。原文件的 6904 个条目保持顺序，索引 0 为 blank，最后追加 ASCII 空格。 [上游字典](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/ppocr/utils/dict/ppocrv6_tiny_dict.txt)

检测部署来自 Apache-2.0 的 `PP-OCRv6_tiny_det`，模型仓 revision `d3177d4e5551463292a61e27cfca2b53e7c3fe9d`，包括 162 个状态张量。 [模型卡](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det/tree/d3177d4e5551463292a61e27cfca2b53e7c3fe9d)

| 检测文件 | SHA-256 |
| --- | --- |
| `inference.pdiparams` | `853f7ed317d4f2f80de646842e5bbc32f9d39c601562cbe466cda42e4bafb1b1` |
| `inference.json` | `935c18972799dd8f2a2ff424b9f8b2c6adee4b89f3a76f0746210ec33ba9b3d8` |

## 训练、续训与评估

识别使用 `PpOcrV6TinyRecTraining`、`PpOcrV6SmallRecTraining` 或 `PpOcrV6MediumRecTraining` 的 CTC 和 NRTR 两项监督。`PpOcrV6TinyDetTraining`、`PpOcrV6SmallDetTraining` 和 `PpOcrV6MediumDetTraining` 的 DB 主头与三个辅助头共用 `ppocrv6_det_loss`。命令行支持从随机初态训练 FP32 Adam，使用固定尺寸和按 seed/epoch 洗牌。官方数据增强和完整训练配方仍需单独验证。

### Medium

识别配方在 `recipes/vision/suite/ppocrv6-medium-rec.json`，模型标识为 `ppocrv6_medium_rec`。PPLCNetV4 有 14 个骨干块，LightSVTR 宽度为 192，四层 NRTR 解码器宽度为 512，CTC 和 NRTR 分别输出 18,710 和 18,714 类。模型含 55,527,798 个可训练参数元素。支持 32、48、64 像素高的固定训练画布、按面积分配批次的多尺度采样和冻结骨干微调。裁片验证统一使用 48 像素高度。配方、模型、Adam、随机数及数据游标参与续训。 [官方识别配方](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml)

```powershell
liuding-forge-vision ocr-train --recipe medium-train.json --init-weights PP-OCRv6_medium_rec_pretrained.pdparams --steps 26 --checkpoint pause.checkpoint
liuding-forge-vision ocr-train --recipe medium-train.json --resume pause.checkpoint --steps 26 --checkpoint last.checkpoint
liuding-forge-vision ocr-val --recipe medium-val.json --checkpoint last.checkpoint --output lines.json
```

固定识别训练权重共 232,651,336 字节。导入覆盖 441 个官方浮点状态，其中 39 项转置，一项仅取标签长度合同所需的前 26 个位置，原生 BatchNorm 的 61 个计数器从零开始。 [官方训练权重](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_medium_rec_pretrained.pdparams)

Medium 检测训练使用 `recipes/vision/suite/ppocrv6-medium-det.json` 和 `ppocrv6_medium_det`。`PpOcrV6MediumDetTraining` 包含 PPLCNetV4、八组可重参数化 RepLKPAN 投影、四个 IntraCL、DB 主头与三个辅助头。可从随机初态训练，或通过 `--init-weights` 使用固定 Paddle 部署权重微调。导入将融合卷积映射到展开的训练图，额外卷积分支从零开始，七个训练专用 DB 概率头复制主收缩头的初值。官方固定发布页提供部署权重，本地展开使用合成的分支、BatchNorm 和辅助头初值。 [官方检测训练配方](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/configs/det/PP-OCRv6/PP-OCRv6_medium_det.yml) · [固定发布页](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/docs/version3.x/module_usage/text_detection.md)

微调配方可设 `"det_freeze_bn_stats": true` 固定 BatchNorm 统计量，并继续训练仿射参数。选择较低的学习率时应同步调整调度选项。检查点保留训练游标、Adam、随机数，以及配方启用的 EMA。检测评估模板为 `recipes/vision/suite/ppocrv6-medium-det-val.json`，接受 `--checkpoint` 或 `--weights`。`ocr` 和 `ocr-eval` 接受 `--det-model ppocrv6_medium_det --det-checkpoint`。`PpOcrV6MediumDet` 和 `create_ppocrv6_medium_det` 加载融合部署权重。 [官方检测部署包](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv6_medium_det_infer.tar)

在 Windows 的 AMD Radeon PRO W7900（gfx1100）上，使用 AMD Clang 24.0.0、LibTorch 2.14.0 和 ROCm 10.1.0，开启 `JYPPX_LIUDING_VISION_GPU_KERNELS` 并编译 `gfx1100` 时，medium 检测训练可加速 DB 末层转置卷积的权重梯度。适用输入为批量 2、640×640、连续 FP32。其他尺寸、自动混合精度、严格确定性模式、图捕获和高阶求导沿用 ATen 计算。训练配方与检查点格式相同。

```powershell
liuding-forge-vision ocr-train --recipe medium-det-finetune.json --init-weights medium_det/inference.pdiparams --steps 24 --checkpoint det-pause.checkpoint
liuding-forge-vision ocr-train --recipe medium-det-finetune.json --resume det-pause.checkpoint --steps 40 --checkpoint det-last.checkpoint
liuding-forge-vision ocr-val --recipe medium-det-val.json --checkpoint det-last.checkpoint --output detection.json
```

官方参考为 PaddleOCR v3.7.0，提交 `b03f46425e8ff4442b268ce449e3eef758146cd4`。上游源码和 PaddlePaddle 的 medium 模型卡均声明 Apache-2.0。固定输入如下。 [上游许可](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/LICENSE) · [识别模型卡](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec/tree/e5a92bcbc5cc1b494628e458d267778f0704fd7c) · [检测模型卡](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det/tree/8e0f56fb2ef86b461d99cfc7ac5c137738985f61)

| Medium 输入 | SHA-256 |
| --- | --- |
| `PP-OCRv6_medium_rec_pretrained.pdparams` | `c4a110423c23739f157ff870e27f41649d8c89e4c8df5230c2cd2e9fd90a7e92` |
| 检测 `inference.pdiparams` | `85218d2e3d98f5a21c58b4220627be923a97aee5db3cc71f39536ab31ac53960` |
| 检测 `inference.json` | `0f1a7ec35da36173529c7a60238b7f7919e3831929c3f700ad90ad4896adecd5` |
| `ppocrv6_dict.txt` | `b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d` |

### Tiny 与 small

small 检测训练在 `"task":"det"` 的配方中指定 `"det_model":"ppocrv6_small_det"`。small 配方可使用 PaddleOCR v3.7.0 的 Adam 耦合 L2 系数 `1e-5` 和 EMA 衰减上限 `0.9997`。`ocr-train --resume` 要求配方、模型和训练图像身份一致。独立检测评估使用相同模型标识，可加载 small 检查点或固定部署权重，small DB 框阈值为 `0.45`。从随机初态训练 small 时使用 `ocr-train`，续训使用原生检查点。 [官方 small 训练配方](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/configs/det/PP-OCRv6/PP-OCRv6_small_det.yml)

三种容量的检测训练均在主头与辅助头使用 PaddleOCR v3.7.0 的二值化算式 `1 / (1 + exp(-50 * (shrink - threshold)))`。旧检查点仍可加载，续训后新增更新使用此算式。 [固定 DB 头源码](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/ppocr/modeling/heads/det_db_head.py)

```powershell
liuding-forge-vision ocr-train --recipe small-train.json --checkpoint pause.checkpoint --steps 500
liuding-forge-vision ocr-train --recipe small-train.json --resume pause.checkpoint --checkpoint last.checkpoint --steps 250
liuding-forge-vision ocr-val --recipe small-test.json --checkpoint last.checkpoint --output metrics.json
```

small 检测配方可通过 `ocr-train --init-weights inference.pdiparams` 从固定 Paddle 发布权重开始微调。C++ 入口 `PpOcrV6SmallDetTraining(weights)` 校验整个文件，将融合卷积映射回训练图并构造等效的评估态 BatchNorm。七个训练专用 DB 概率头从主收缩头复制初值，各自参与训练。接受的权重文件为 9,817,888 字节，SHA-256 为 `5043d4ccc8d63402ccea8feefcee4db57077431a873e78d2191836a178a492da`，许可为 Apache-2.0。 [固定模型卡](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det/tree/106c97591b235f607453300d9fc8c1cad1b25488)

从部署权重微调时，配方可设 `"det_freeze_bn_stats": true`，让 86 个 BatchNorm 层沿用保存的统计量，同时训练仿射参数、卷积和 DB 各头。该选项要求 small 检测配方及 `--init-weights` 或 `--resume`，并参与恢复身份校验。恢复只需原配方和检查点。训练报告和检查点记录 `initial_weights_sha256`。

```powershell
liuding-forge-vision ocr-train --recipe small-finetune.json --init-weights small_det/inference.pdiparams --checkpoint small-finetune.checkpoint --steps 125
```

检测训练配方可设 `"paddle_ema_decay": 0.9998`，启用 PaddleOCR v3.7.0 的阈值式 EMA。衰减上限取 `[0,1)`，从零开始累积参数和浮点缓冲区，每次 Adam 更新后使用 `min(上限, (1+step)/(10+step))`，其中 `step` 为该次更新前的已完成步数。检查点保存原模型和未校正的 EMA。续训同时恢复两者，要求配方继续使用相同选项。`ocr-val --checkpoint`、`ocr --det-checkpoint` 和 `ocr-eval --det-checkpoint` 加载经过偏差校正的 EMA 浮点权重，整数 BatchNorm 计数使用原模型的保存值。省略该字段时沿用当前模型权重及旧检查点格式。识别配方不接受该字段。

在同一条 64 步 Paddle 短训轨迹上，使用原权重和 EMA 权重在 128 张独立留出页上分别评估，两者在同一默认 DB 后处理下均未输出检测框。官方完整配方的收敛表现仍需验证。 [PaddleOCR 固定检测配方](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/configs/det/PP-OCRv6/PP-OCRv6_tiny_det.yml)

Windows/W7900 上用 256 张 COCO-Text 派生页进行 FP32 随机初始化训练，B4、640×640、16 轮、两轮预热与余弦调度。通过公开 CLI 在第 256 和 512 步恢复，完成全部 1,024 步。默认 DB 阈值下，最终检查点在训练页和 128 张独立留出页上均未输出检测框。固定部署检测权重在同一留出集的固定 640×640 画布下达到 27.91% Hmean。该实训使用原生 DB 监督与固定尺寸预处理，官方 ICDAR2015 增强配方仍待独立验证。

固定画布诊断中，第 512 和 1,024 步的留出图仍有轮廓通过最小尺寸筛选，但在默认候选上限内，最高框均分分别为 0.2745 和 0.2807，低于 0.40。用训练图重新估计最终检查点的 BatchNorm 统计后，训练集和留出集仍未输出检测框。

在同一批 256 张训练图上重放固定版本 PaddleOCR 的数据变换。使用官方 DB 监督时，固定拉伸产生约 63.3 万收缩图正像素，仅启用官方随机裁剪和补边时为 36.4～37.1 万。组合颜色、几何与裁剪时有 21～24 张图没有收缩图正像素，加入 CopyPaste 后降至 7～8 张。这是 COCO-Text 页的训练数据重放，官方 ICDAR2015 配方的训练质量仍待评估。

以相同随机初态和批次顺序，在 W7900 用原生检测图、损失和 Adam 读取参考生成的 640×640 批次，比较固定拉伸和完整 PaddleOCR 增强。两组均使用官方 DB 标签，各完成 256 次更新。128 页留出集在第 128 和 256 步的定位与端到端 Hmean 均为零，完整增强组第 256 步在固定和动态画布下均无预测框。该对照采用 COCO-Text 派生数据和原生学习率计划，未使用官方 EMA。

使用 ICDAR2015 Challenge 4 的 1,000 张训练图和 500 张测试图，Windows/W7900 的公开检测训练从随机初态运行三轮，共 750 步。配方使用固定 640×640 画布、B4、两轮预热、Adam 耦合 L2 和阈值式 EMA，第 500 步恢复后完成剩余更新。最终 EMA 检查点在 500 张测试图的固定和动态画布下均输出零框。另对第 500 和 750 步分别读取原模型和 EMA，四组在动态长边 960 和默认 DB 阈值下均输出零框。固定部署权重的原生定位 Hmean 在固定和动态画布下分别为 29.79% 和 38.28%。在同一测试集、部署权重和长边 960 上限下，用 PaddleOCR v3.7.0 的检测评估器统一计分，C++ 与 Paddle 的定位 Hmean 分别为 38.28% 和 37.87%。按同一输出顺序匹配和原样转写规则，整页严格转写 Hmean 分别为 17.28% 和 17.34%。官方增强训练和收敛仍待验证。

检测和识别默认使用固定 `learning_rate`。设定 `"lr_schedule":"paddle_cosine"` 可启用 PaddleOCR v3.7.0 的线性预热与余弦调度。可选 `warmup_epochs` 为不超过 `epochs` 的非负整数，默认 0。使用预热时首步学习率为 0，随后线性增长，预热后的第一步使用基础学习率。余弦周期按完整计划更新数计算，每轮包含最后一个不足批大小的批次。续训按保存的下一次更新编号计算学习率，启用的调度及预热设置参与恢复身份。调度训练报告含 `last_learning_rate`。 [PaddleOCR 固定调度源码](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/ppocr/optimizer/learning_rate.py)

`ocr-train` 在 Adam 更新前检查梯度。发现 NaN 或 Inf 时终止本次训练并保留已有检查点，错误报告包含任务、参数名和从零计数的更新步及轮内批次。修正问题后使用上一个有效检查点执行 `--resume`。

配方中的 `manifest` 和 `dictionary` 相对配方文件解析。 [tiny 检测配方](../../../recipes/vision/suite/ppocrv6-tiny-det.json) · [small 检测配方](../../../recipes/vision/suite/ppocrv6-small-det.json) · [tiny 识别配方](../../../recipes/vision/suite/ppocrv6-tiny-rec.json) · [small 识别配方](../../../recipes/vision/suite/ppocrv6-small-rec.json)

```json
{"schema_version":1,"task":"rec","nrtr_mode":"paddle_3_7","manifest":"lines.json","dictionary":"ppocrv6_tiny_dict.txt","device":"cpu","height":48,"width":320,"batch":2,"epochs":10,"seed":42,"learning_rate":0.001}
```

tiny 识别模板的 `"nrtr_mode":"paddle_3_7"` 使用 6910 类 NRTR、无偏置的内存投影和返回零的 padding 嵌入。已有配方的 `"paddle"` 继续用原 6909 类布局，省略字段或显式使用 `"legacy"` 则选原带偏置的 6909 类布局。续训要求模式一致。`ocr-val` 和整图推理从 tiny 识别检查点读取模式。直接使用 C++ 时，tiny 训练模型构造函数接收模式枚举、固定权重的完整字节，或无参选择 `legacy`。

检测和识别配方均可通过 `l2` 为 Adam 设置全局耦合 L2。PaddleOCR v3.7.0 tiny 配方的系数为检测 `1e-6`、识别 `3e-5`。检测 stem BatchNorm 的权重和偏置豁免全局系数。识别配方的 `ctc_hidden_l2` 对应 `ctc1`、`ctc_l2` 对应 `ctc2`，两项都作用于对应投影的权重和偏置，官方系数均为 `1e-5`。非零专用系数覆盖全局系数，省略或设为零时对应投影沿用全局系数。各字段均须为有限非负数，省略和显式设为零使用同一续训身份。非零系数须在续训时保持一致。检测配方拒绝这两个识别专用字段。 [官方检测配方](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/configs/det/PP-OCRv6/PP-OCRv6_tiny_det.yml) · [官方识别配方](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/configs/rec/PP-OCRv6/PP-OCRv6_tiny_rec.yml)

`ocr-train --init-weights PP-OCRv6_tiny_rec_pretrained.pdparams` 在 `paddle_3_7` 配方下加载固定官方识别训练权重后新建 Adam，适用于微调。该文件为 71,528,759 字节，SHA-256 为 `960cb4aa5276e3ac235b7f671fb8c9a7c1c1423617da0f96da66a33d0ed53f84`。C++ 校验完整文件后加载张量。恢复时使用 `--resume`，只需已生成的检查点和同一配方。 [官方发布页](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/docs/version3.x/module_usage/text_recognition.md) · [tiny 训练权重](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_rec_pretrained.pdparams)

small 识别配方用 `"task":"rec"` 与 `"rec_model":"ppocrv6_small_rec"`。其 PPLCNetV4 主干连接 LightSVTR 单投影 CTC 分支和四层 NRTR 解码器，分别输出 18,710 和 18,714 类。配方默认选 `paddle_3_7`，支持全局 `l2` 和唯一 CTC 投影的 `ctc_l2`。设全局 L2 时，五个 stem BatchNorm 层的权重和偏置仍为零衰减。small 的模型标识参与恢复与验证。公开 CLI 入口为 `ocr-train` 和 `ocr-val`。 [官方 small 识别配方](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/configs/rec/PP-OCRv6/PP-OCRv6_small_rec.yml)

small 字典 `ppocrv6_dict.txt` 的原始 18,708 个条目按文件顺序，CTC 索引 0 为 blank，末尾追加 ASCII 空格。字典 SHA-256 为 `b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d`。固定训练权重为 124,912,348 字节，SHA-256 为 `25c9bd54b0e5900916e8bb6ada938abeffb1eac1baedac0ca54a45b1c9310825`。导入逐字段覆盖 422 个浮点状态并保留 58 个为零的原生 BN 计数器。PaddleOCR 固定源码和 small 模型卡使用 Apache-2.0。 [官方字典](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/ppocr/utils/dict/ppocrv6_dict.txt) · [small 训练权重](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_small_rec_pretrained.pdparams) · [small 模型卡](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec/tree/bd619643acac4b9650c040234da8d944476ee3f1)

small 的 `ocr-train` 配方可将 `height` 设为 32、48 或 64，每次训练使用固定高度，默认 48。续训要求高度一致。`ocr-val` 的识别配方使用 48 像素高度，可评估这三种训练高度产生的检查点。

设定 `"rec_sampling":"multi_scale"` 可让 small 在训练中使用宽 320、不同高度的批次。使用默认 48×320 配方画布，`batch` 表示 32 像素高的批大小。48 和 64 像素高的批大小按同一像素预算向下取整，最少为 1。每轮覆盖全部裁片，最后一组不足额时从该轮起点回填。样本与批次遵循原生种子对应的确定性顺序。学习率调度使用实际每轮批数，续训校验采样模式并恢复至下一批。报告的 `sample_visits` 含本次调用的重复访问，`batches_per_epoch` 为每轮更新数。`ocr-val` 统一使用 48×320。多尺度模式复用现行识别预处理，Paddle 的拼接和图像增强独立验证。 [官方采样器](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/ppocr/data/multi_scale_sampler.py)

small 从固定官方权重微调时，可在训练配方中设定 `"rec_freeze_backbone":true`。PPLCNetV4 主干以评估模式执行，保留权重和 BatchNorm 统计量。Adam 只更新 LightSVTR CTC 与 NRTR 分支。首次运行提供 `--init-weights`，续训使用相同选项和 `--resume`，检查点保留完整识别模型供 `ocr-val` 使用。默认全量微调，省略此字段与设为 `false` 等效。

```powershell
liuding-forge-vision ocr-train --recipe small-rec-train.json --init-weights PP-OCRv6_small_rec_pretrained.pdparams --checkpoint pause.checkpoint --steps 20
liuding-forge-vision ocr-train --recipe small-rec-train.json --resume pause.checkpoint --checkpoint last.checkpoint
liuding-forge-vision ocr-val --recipe small-rec-validation.json --checkpoint last.checkpoint --output metrics.json
liuding-forge-vision ocr-val --recipe small-rec-validation.json --weights PP-OCRv6_small_rec_pretrained.pdparams --output baseline.json
```

识别清单使用 `[{"image":"line.png","text":"OCR 文本"}]`。行标签支持固定字典内的字符，最多 25 个，且须能在 40 个 CTC 时间步内对齐。检测配方设 `task` 为 `det`，省略 `dictionary`，画布宽高为 64 到 4000 内的 32 倍数。检测清单使用 `[{"image":"page.png","boxes":[{"quad":[[12,8],[90,8],[90,28],[12,28]],"ignore":false}]}]`，四边形沿边界顺序排列，坐标属于解码后的原图。两种清单的图片路径均相对清单解析。

`.txt` 清单也可使用 PaddleOCR 常用格式。每行是图像路径、制表符及文字标签，检测标签改为由 `points` 和 `transcription` 组成的 JSON 数组。`transcription` 为 `###` 的区域参与忽略掩码。忽略标注可用一个重复顶点或边上的共线点表示有序三角形，其面积与边界用于训练掩码和评估。

```powershell
liuding-forge-vision ocr-train --recipe train.json --init-weights PP-OCRv6_tiny_rec_pretrained.pdparams --checkpoint pause.checkpoint --steps 20
liuding-forge-vision ocr-train --recipe train.json --resume pause.checkpoint --checkpoint last.checkpoint
liuding-forge-vision ocr-val --recipe validation.json --checkpoint last.checkpoint --output metrics.json
liuding-forge-vision ocr-val --recipe validation.json --weights PP-OCRv6_tiny_rec_pretrained.pdparams --output baseline.json
```

分段训练在命令成功结束时原子发布 checkpoint。续训要求配方、标注、图像内容和设备身份一致，恢复模型及缓冲区、Adam、进程 RNG 和更新游标。训练内核受后端确定性约束。验证使用单独清单，tiny 识别和两种检测模型可用 `--weights inference.pdiparams` 评估对应的固定部署权重。tiny 和 small 识别验证均接受各自的固定 `.pdparams` 训练权重，以评估模式运行 CTC 并核验完整文件身份。识别输出字典字符的 CER 与整行精确匹配率，检测按四边形 IoU 大于 0.5 作一次匹配并报告 precision、recall、Hmean。忽略区域覆盖超过预测框面积一半时剔除该预测。该评估口径需与具体数据集的官方评估器分别报告。

评估识别微调时，在同一份独立留出清单上分别使用初始化权重和训练检查点运行 `ocr-val`。与 PaddleOCR 训练图对照时，固定预处理张量、两类目标标签、批次顺序（包括尾批）、Adam 正则分组和每步学习率。使用各框架自己的 dropout 随机数时，记录设备和随机种子。比较精确转写时保留空格，并注明 PaddleOCR 的 `RecMetric` 默认忽略空格。 [PaddleOCR 固定评估器](https://github.com/PaddlePaddle/PaddleOCR/blob/b03f46425e8ff4442b268ce449e3eef758146cd4/ppocr/metrics/rec_metric.py)

使用 `--output` 写入训练或验证报告时，报告路径须与配方、清单、图像、识别字典和使用的模型文件各自独立。命令也会拒绝通过硬链接指向这些输入。

## 复现差分测试

使用独立 Python 测试环境中的 PaddlePaddle CPU 3.3.1、NumPy 和 safetensors，从固定静态包和字典生成测试输入。

```powershell
python tests/scripts/generate_ppocrv6_tiny_rec_reference.py <paddle-static-dir> <ppocrv6_tiny_dict.txt> <reference-dir>
python tests/scripts/generate_ppocrv6_tiny_det_reference.py <paddle-det-static-dir> <reference-dir> --image <sample.png>
python tests/scripts/generate_ppocrv6_tiny_det_reference.py <paddle-medium-det-static-dir> <medium-reference-dir> --capacity medium --image <sample.png>
python tests/scripts/generate_ppocrv6_tiny_loss_reference.py <PaddleOCR-v3.7.0-checkout> <reference-dir>/training_loss.safetensors
cmake -S . -B <build> -DJYPPX_LIUDING_BUILD_MODELS_OCR=ON -DJYPPX_LIUDING_BUILD_TESTS=ON -DJYPPX_LIUDING_OCR_REFERENCE_DIR=<reference-dir>
cmake --build <build> --config Release --target jyppx_test_ppocrv6_tiny_rec
ctest --test-dir <build> -C Release -R PpOcrTiny --output-on-failure
```

差分测试需要启用 `interop` 以读取开发夹具。固定部署测试覆盖检测和识别完整状态、不同输入形状的全量概率及 CTC 解码。训练损失夹具比较固定输入的各分项及梯度。`--image` 夹具生成额外依赖 Python OpenCV。

将 `JYPPX_LIUDING_OCR_MEDIUM_DET_REFERENCE_DIR` 指向 medium 检测夹具目录，使用 `ctest -R PpOcrMediumDetectorReference` 对照 257 个部署状态、三个人工输入的完整收缩概率图和阈值掩码。提供 `--image` 可增加有文本的真实页面。
