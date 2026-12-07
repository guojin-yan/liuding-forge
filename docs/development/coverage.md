# 覆盖率 owner 与采集 profile

`coverage-policy.json` v2 将源码归属与已审阅的数值基线分开。19 个已测量 owner 登记 covered、total、minimum_percent 三重 ratchet，`baseline_observation` 或顶层 `baseline` 记录其来源。七个可选组件的首次基线来自选定的 Linux CPU profile，其中 telemetry_http 仅覆盖 curl 路径。其余八个 owner 已登记源码归属，数值基线处于 `pending-observation`。存在 pending owner 时，coverage gate 始终拒绝通过，即使该次报告的比例达到 100%。

## 只检查源码归属

在源码根目录执行以下维护命令，不需要运行 CMake、产品、gcovr 或真实覆盖率采样：

```bash
python3 scripts/validation/coverage_gate.py coverage-policy.json \
  --audit-owners --source-root . --output out/coverage-owner-review/owners.json
```

该命令扫描 `include/jyppx` 与 `src/jyppx` 的 C/C++ 候选，每个文件须恰有一个组件 owner；报告未出现的新模块也不能逃过归属检查。`liuding.hpp` 是唯一登记的非执行例外，必须同时匹配完整 SHA-256 和纯 include/guard 语法；字节改变、出现可执行实体或报告含非零指标均拒绝。组件的公开头、私有 inline、生成代码仍留在各自 owner，生成文件不会因来源而自动排除。

owner audit 的 exit 0 仅表示静态归属有效，输出明确包含 `coverage_evaluated=false`、`release_qualified=false`。它不表示 CTest、基线或发布门槛通过。

## 实际选定采集 profile

Linux lane 使用 `v1-selected-cpu`，显式开启 Core/interop/data/nn/optim/training/experiment、data_image/vision_render/models/serving、onnx_export/onnx_runtime/onnx_serving、bundle_signing、telemetry_native/telemetry_http 和 tools。此 profile 对应已有数值基线的 19 个 owner，Windows 专用 WinHTTP 源码保持属于 telemetry_http，Linux 只编译其 curl 路径。MIGraphX runtime/serving、OCR/RCNN/extended/YOLO 模型以及 vision ops/tasks 需要在包含其组件的配置中采集基线。Windows、声明 CUDA、实际网络、任务质量和资源资格分别验收。

该 profile 的 ONNX 导出要求 LibTorch 2.14.1。手动 CI 作业使用 Ubuntu 22.04、GCC/gcov 11.4 和 gcovr 8.6。CI 在配置前按依赖清单核对归档 SHA-256，准备 ORT 1.23.2、静态 OpenSSL 3.5.9、nanopb 和五个 FetchContent 源码树。curl 取自 Ubuntu 系统 SDK，作业输出包版本，CMake 缓存记录实际库和版本头的摘要。作业即使因测试或覆盖率策略失败也上传已有报告。[CI 依赖准备脚本](../../scripts/validation/stage-coverage-ci.sh)

本机或测试机采集时，先准备依赖并提供显式输入。`data_image` 要求将锁定的 tinyxml2 和 yaml-cpp 归档放到 `third_party/downloads/`，在初始缓存中以 `FETCHCONTENT_SOURCE_DIR_JYPPX_IMAGE_TINYXML2` 和 `FETCHCONTENT_SOURCE_DIR_JYPPX_IMAGE_YAML` 提供对应的已展开源码。

```bash
export CMAKE_PREFIX_PATH='<已审阅的绝对 LibTorch 路径>'
export JYPPX_COVERAGE_DEPENDENCY_CACHE='<已审阅的绝对 CMake 初始缓存路径>'
export JYPPX_COVERAGE_DEPENDENCY_CACHE_SHA256='<已冻结的64位小写SHA-256>'
export JYPPX_COVERAGE_OFFLINE_INPUTS='<已审阅的绝对本地输入JSON路径>'
export JYPPX_COVERAGE_OFFLINE_INPUTS_SHA256='<该JSON已冻结的64位小写SHA-256>'
export JYPPX_LIUDING_BUILD_PARALLEL_LEVEL=2
bash scripts/validation/run-coverage.sh
```

依赖缓存是协调者审阅的 CMake 输入文件，SHA 必须事先冻结；它标识输入字节，不代替对应 SDK/二进制、许可或安全审查。另提供的本地输入 JSON 必须绑定同一 init-cache SHA，完整列出 nlohmann JSON、SQLite 和 GoogleTest 的锁定本地归档与预展开源码根：

```json
{
  "schema_version": 1,
  "kind": "jyppx-coverage-offline-inputs",
  "init_cache_sha256": "<实际init-cache的64位小写SHA-256>",
  "fetchcontent": {
    "jyppx_nlohmann_json": {"archive": "/reviewed/json.tar.xz", "source_root": "/reviewed/json"},
    "jyppx_sqlite": {"archive": "/reviewed/sqlite.zip", "source_root": "/reviewed/sqlite"},
    "googletest": {"archive": "/reviewed/googletest.zip", "source_root": "/reviewed/googletest"}
  }
}
```

上述是输入模板，路径和 init-cache SHA 须替换为协调者实际审阅的身份。归档摘要由 `coverage_dependencies.py` 固定，调用者不能另填摘要替换依赖。helper 在 CMake 前核 JSON/init-cache SHA、三个归档身份、完整安全成员边界，以及每个预展开树与相应归档的完整文件集合和字节；不解包、不修复缓存、不下载。缺失、修改、额外文件、链接或越界成员均前置拒绝。FULLY_DISCONNECTED 不负责首次 populate，所以只有归档而没有预展开源码根仍会拒绝。

lane 强制 `FETCHCONTENT_FULLY_DISCONNECTED:BOOL=ON` 和 `FETCHCONTENT_UPDATES_DISCONNECTED:BOOL=ON`，并显式传入三个已验证的 `FETCHCONTENT_SOURCE_DIR_*:PATH`。configure 后先核断网 BOOL 与精确 source PATH，再核原 18 个 profile 选项确为预期 BOOL/type/value，随后才构建。结束前再次核输入与实际 cache，记录初次和结束回执。该机制覆盖当前三条 FetchContent fallback；init-cache、SDK 配置和测试代码仍是需根审阅的代码输入，不宣称为任意代码提供网络沙箱。

共享平台构建由协调者串行安排，编译与 gcovr 并行仅允许 1 或 2，并覆盖 CMAKE_BUILD_PARALLEL_LEVEL。CTest 同时显式 `--parallel 1`、覆盖继承的 CTEST_PARALLEL_LEVEL；训练不扩并行。

lane 要求 clean committed source，使用独立 `out/coverage/linux/{build,report}`，保留依赖输入 SHA、实际配置缓存 SHA、源码身份、CTest 与 policy 分别的状态。CTest 失败后仍尝试采集，并分别记录其退出码。待建基线的 owner 若未出现在报告中，工具仍保存其余 owner 的实测指标，并列出待建基线及已测 owner 的门槛差距。已建立基线的 owner 必须出现，报告中出现的 owner 必须具备三项分母。

需要限定测试范围时，可设置单行 `JYPPX_COVERAGE_EXCLUDE_TEST_REGEX`，其值原样传给 CTest 的 `-E`。例如 `export JYPPX_COVERAGE_EXCLUDE_TEST_REGEX='^NativeOtlpHttpTrustedTls$'` 可排除该项；元数据记录 `ctest_excluded_test_regex` 并将 `coverage_profile` 标为 `v1-selected-cpu-filtered`。该选项与 packaging 标签排除组合使用，原 owner 和覆盖率策略仍执行；筛选结果只证明实际执行范围，完整 profile 验收还须补齐排除项。

采集先校验 GCC 11.4 计数与 notes 的版本、函数、控制流及文件身份，普通计数仍受有限 `2^36` 上限约束。仅已审源码的 SHA256 固定循环可按实际入口次数接纳精确倍数，gcovr 使用对应的有限传输上限；XML 中其他位置的越限计数仍拒绝。XML 生成后及流程结束前再次核对完整计数和源码身份，不缩放或忽略异常正计数。原始校验收据及两次 XML 校验结果保存在 report 目录，模块 covered、total 和 minimum_percent 三重规则保持独立。

## 维护验证与基线审阅

`CoverageOwnerPolicyToolUnitTests` 使用小型明确标记的 synthetic fixture，检查 pending 拒绝、漏 owner、前缀交叠、聚合头例外及 profile 缓存拒绝。`CoverageOfflineDependenciesToolUnitTests` 以合成归档/源码检查锁定身份、缺失、篡改、成员边界、链接和实际 cache 的拒绝；CLI 的生产 pin 不接受调用者覆盖。`CoverageHitSanityToolUnitTests` 检查合成 GCC 二进制的配对、异常计数和控制流边界，以及 XML 逐条命中和输入变化的拒绝。Linux `CoverageLaneProtocolUnitTests` 主要使用假 CMake/CTest/gcovr 和明确替换为 synthetic pin 的私有 helper 副本，验证继承并行、输入缺失、断网 cache 改动、结束身份变化及错误路径；测试筛选另使用真实 CTest 和本地文件标记，确认排除命令没有执行。这些 fixture 数字和 pin 均不进入实际 policy 或发布证据。

真实采样后，先审阅每组件来源、完整 instrumentation 和观测身份，再登记新增 owner 的真实基线；covered 与 total 使用原始整数，minimum_percent 使用 gate 对该比例相同的六位小数计算。生成源码仍归其组件，须核实际编译选项和 gcno；仅含描述符数据且没有可执行记录的文件不产生额外分母，不能按 generated 身份排除。分阶段采样须在 observation 中保留原中断、唯一合同数、实际通过与条件 skip，不能标为单次完整运行。

基线登记与当次门槛判定分别进行。旧 owner 的三重 ratchet 继续逐项检查，历史分母变化、比例缺口及既有失败须独立审计，不因新增基线关闭；禁止清零或降低旧门槛来消除失败。该 Linux CPU 基线也不授予 Windows WinHTTP、CUDA、完整任务质量或发布资格。
