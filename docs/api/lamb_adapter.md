# LAMB 优化器

公共头文件为 `<jyppx/liuding/optim/lamb_adapter.hpp>`，类型为 `optim::LambOptimizerAdapter`，链接 `jyppx::liuding::optim`。

使用原生 Tensor 内核。先计算带 bias correction 的 Adam 矩，再向更新方向加入衰减，最后按每个绑定 Tensor 计算 trust ratio：`min(||parameter||,10)/||direction||`，任一范数为零时使用 1。两个 beta 在 `[0,1)`，epsilon 为正，学习率与衰减非负。

ROCm LibTorch 2.14 及以上构建中，同设备、连续且互不依赖的 FP32 参数组有界合并范数回读，保留逐 Tensor 范数与 CPU double trust ratio。每块最多暂存 16 个更新方向、合计 8 MiB；单个超大方向独占一块，此上限不代表训练总显存。参数重叠、梯度与组内参数存储重叠、非连续或其他类型及图捕获时沿用逐参数路径；其他后端和版本同样沿用原路径。设备和版本支持范围以[兼容性声明](../../compatibility.json)为准。

```cpp
auto optimizer = std::make_shared<jyppx::liuding::optim::LambOptimizerAdapter>(
    "optimizer.lamb",
    std::vector<jyppx::liuding::optim::LambParameterGroup>{
        {.group_id = "decay",
         .parameters = parameter_bindings,
         .options = {.learning_rate = 1e-3,
                     .beta1 = 0.9,
                     .beta2 = 0.999,
                     .epsilon = 1e-6,
                     .weight_decay = 1e-2}}});
```

参数绑定和调用生命周期遵循[优化器公共约定](optim.md#优化器选择)。构造时提供稳定 optimizer ID、组 ID 和唯一参数 ID；`step()` 先执行可选 closure，再检查完整梯度集合。未定义梯度跳过且保留对应参数步数；稀疏或 shape/dtype/device 不匹配的梯度在更新前拒绝。`completed_steps()` 只在更新成功后推进，`set_learning_rates()` 统一校验全部组后提交。

首次更新前可通过 `SingleDeviceStrategy::prepare()` 同步模型参数放置；参数身份、shape、stride、组顺序和选项保持固定。

## 检查点

`LambOptimizerCheckpointParticipant` 使用 schema2，固定完整参数拓扑、算法选项、运行库版本及 producer 信息，保存成功更新计数、各组当前学习率及各参数状态存在位、独立步数、`exp_avg` 和 `exp_avg_sq`；支持校验后迁移 schema1。

恢复先验证 manifest、拓扑、字段大小及全部候选 Tensor，成功后才替换状态；失败保留原状态。格式为有界的 storage-neutral 字段，不接受 pickle、LibTorch archive 或其他优化器状态。保存和恢复期间暂停训练修改；完整任务恢复还需模型、数据、RNG 与调度器，见[协调器](checkpoint_coordinator.md)。
