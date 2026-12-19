# Cheetah：消费级硬件优化方法

研究日期：2026-12-19。按本地提交差分核读推理相关改动，未构建、运行模型或复测性能。下文性能数据来自项目记录。

- 完整 commit：`047c2eb12637dfa97fcfa57f19878f2b3620ce4d`
- 提交时间：`2026-12-19T12:05:18+08:00`
- 提交主题：docs: the issue-driven workflow + the contribution ladder in CONTRIBUTING
- 源码状态：本地工作树干净。
- 源仓库：https://github.com/DA3M0/Cheetah.git
- [上轮 e3451a528 至本轮 047c2eb12 的差异](https://github.com/DA3M0/Cheetah/compare/e3451a52872c95e8c3af0d347c20dbd55004c6fa...047c2eb12637dfa97fcfa57f19878f2b3620ce4d)，最近可达标签 `v1.5.1`。[统一快照](../SNAPSHOTS.md)及 CSV 索引保留上轮版本。

规模较小的 Rust/C 引擎，Safetensors 准备格式、native CPU 后端和独立 Vulkan 后端。适合学习内存页控制的基本机制，也展示了声明的 tier 与真实设备迁移可能不一致。

## 本轮变化：减少提交等待，区分两种 KV 优化

- [Mistral 执行器](../../../inferences/Cheetah/src/chat/registrations/mistral.rs)在 KV 已迁至设备且满足批处理条件时，可通过 [Vulkan Batch](../../../inferences/Cheetah/src/chat/vulkan/batch.rs) 把多个算子录入一次命令缓冲区。中间结果可直接留在设备，提交后统一等 fence，结束前 host 镜像可能仍是旧值。`CHEETAH_VK_BATCH=0` 可对照逐算子路径。这里合并的是一次解码中的多次派发。
- [native 计算路径](../../../inferences/Cheetah/src/chat/native/ops.rs)的 Q8 多行矩阵乘让同一权重块服务多个 prompt token。另一个独立改动是 KV 选择器缺省返回 true，旧字段注释仍写 f32。比较 prefill 时应固定 KV 精度，避免把量化误差和批处理收益混在一起。
- 对 ComfyUI，先统计每个去噪步的提交与等待次数。连续算子只在输出确实需要回到 CPU 时同步，同时验证异常退出后缓冲区能否复用。

## 方法与策略

下表“已实现”仅指找到对应代码，不代表当前入口必然启用或已在本机验证。默认/可选/实验条件以该行说明为准。

| 方法 | 源码机制与目的 | 执行条件、边界与风险 | 主要源码 |
| --- | --- | --- | --- |
| mmap 权重准备格式 | manifest 索引 shard、tensor offset、dtype 和 shape，native CPU 直接读映射数据。 | 信任边界要检查 tensor span；格式支持和量化缓存路径不同。 | [src/chat/native/store.rs](../../../inferences/Cheetah/src/chat/native/store.rs) |
| 真实 host 页控制 | native set_tier 为 resident 主动 touch 页，为 disk 用 MADV_DONTNEED；按层释放 disk tier。 | DONTNEED 是映射/RSS 提示，不等于把文件从系统 page cache 清除，也不是硬内存上限。 | [src/chat/native/store.rs](../../../inferences/Cheetah/src/chat/native/store.rs) |
| Ant 驻留计划和预算 | 按 unit 跟踪计划层级、resident/evicted 集合，低价值 unit 优先退让。 | engine 明说 accelerator/host-resident 后端部分转换只更新 bookkeeping；不能认定 Vulkan 已实现同等真实分页。 | [src/chat/engine.rs](../../../inferences/Cheetah/src/chat/engine.rs)、[cheetah_memory.c](../../../inferences/Cheetah/cheetah_memory.c) |
| CPU SIMD 与量化点积 | native toolbox 分派 BF16/F16/F32 与 Q8/Q4 计算，AVX2 等内核避免通用 tensor 框架开销。 | Q4/Q8 是精度选择；不能认为相对原始模型零损失。 | [src/chat/native/kernels.rs](../../../inferences/Cheetah/src/chat/native/kernels.rs)、[src/chat/native/ops.rs](../../../inferences/Cheetah/src/chat/native/ops.rs)、[src/chat/precision/q4.rs](../../../inferences/Cheetah/src/chat/precision/q4.rs) |
| Chunked prefill | native CPU 把 prompt 分块做 batched GEMM，复用权重读取。 | CHEETAH_PREFILL_CHUNK 控制行数，长输入需兼顾 scratch 与延迟。 | [src/chat/native/ops.rs](../../../inferences/Cheetah/src/chat/native/ops.rs)、[src/chat/native/decoder.rs](../../../inferences/Cheetah/src/chat/native/decoder.rs) |
| Q8 KV 和前缀快照 | native 默认 Q8 KV 减少常驻与快照容量；PrefixCache 查最长 token 前缀并 LRU 淘汰。 | `CHEETAH_KV_Q8=0` 恢复 f32；命中/未命中首轮分开测。 | [src/chat/native/ops.rs](../../../inferences/Cheetah/src/chat/native/ops.rs)、[src/chat/engine.rs](../../../inferences/Cheetah/src/chat/engine.rs) |
| Vulkan 压缩权重读取 | GLSL Q4 shader 在乘加中读取 nibble 与 row scale，省去全量 FP32 展开。 | 当前所读 shader 是逐输出循环 K 的基础实现，没有据此认定 Tensor Core 等级优化。 | [matmul_q4.comp](../../../inferences/Cheetah/matmul_q4.comp)、[src/chat/vulkan/transformer.rs](../../../inferences/Cheetah/src/chat/vulkan/transformer.rs) |
| 后端边界和热启动 | ModelForward 隔离 native/Vulkan；serve 预热后接请求，重用持久引擎。 | native 为主要页控制证据；不同后端的支持状态应分别列出。 | [src/chat/engine.rs](../../../inferences/Cheetah/src/chat/engine.rs)、[src/chat/registry.rs](../../../inferences/Cheetah/src/chat/registry.rs) |

## 对 ComfyUI 的借鉴

适合学习 mmap 生命周期、格式边界与前缀 key；不宜把 Ant 的统一命名直接当作成熟 GPU 分层实现。可用它提醒团队：预算表必须和 driver/RSS 观测核对。

## 下次跟踪

分别检查 Vulkan KV 常驻和 Ant 权重回收的调用链，区分 RSS、OS cache、device allocation；记录 native CPU 的数据规模。

- [跨项目方法索引](../METHODS.md)
- [ComfyUI 迁移与实验清单](../COMFYUI.md)
- [上轮源码定位与固定版本链接](../evidence.csv)
