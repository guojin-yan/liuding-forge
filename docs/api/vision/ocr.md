# PP-OCRv6 tiny 文本行识别

`JYPPX_LIUDING_BUILD_MODELS_OCR=ON` 启用 C++ 组件 `jyppx::liuding::models_ocr`。它依赖 `core` 和 `nn`。使用已安装组件时，CMake 项目可请求 `find_package(jyppx REQUIRED COMPONENTS models_ocr)`。产品运行依赖 LibTorch。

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

组件的范围为部署文本行识别。完整识别训练、图像文本检测和整图 OCR 流水线需要独立接入。

## 复现差分测试

使用独立 Python 测试环境中的 PaddlePaddle CPU 3.3.1、NumPy 和 safetensors，从固定静态包和字典生成测试输入。

```powershell
python tests/scripts/generate_ppocrv6_tiny_rec_reference.py <paddle-static-dir> <ppocrv6_tiny_dict.txt> <reference-dir>
cmake -S . -B <build> -DJYPPX_LIUDING_BUILD_MODELS_OCR=ON -DJYPPX_LIUDING_BUILD_TESTS=ON -DJYPPX_LIUDING_OCR_REFERENCE_DIR=<reference-dir>
cmake --build <build> --config Release --target jyppx_test_ppocrv6_tiny_rec
ctest --test-dir <build> -C Release -R PpOcrTiny --output-on-failure
```

差分测试需要启用 `interop` 以读取开发测试夹具，验证覆盖完整状态、三种宽度的全量概率以及 CTC 分类和解码。
