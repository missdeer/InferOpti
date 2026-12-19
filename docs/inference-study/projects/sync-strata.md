# sync-strata：消费级硬件优化方法

研究日期：2026-12-19。按本地提交差分核读推理相关改动，未构建、运行模型或复测性能。下文性能数据来自项目记录。

- 完整 commit：`275293c23cc1cef93854c066dd021f2108b624c7`
- 提交时间：`2026-12-14T14:14:03+09:00`
- 提交主题：Sync-Strata 0.2.1: fixes, the app source of 0.2.1, engine/ at sync-strata-engine 0.2.1
- 源仓库：https://github.com/hiruhiru2005/sync-strata.git
- [上轮 22b5db9dd 至本轮 275293c23 的差异](https://github.com/hiruhiru2005/sync-strata/compare/22b5db9ddd60768fab3a33cb19fbde36084e2dec...275293c23cc1cef93854c066dd021f2108b624c7)，对应标签 `v0.2.1`。[统一快照](../SNAPSHOTS.md)及 CSV 索引保留上轮版本。
- 外层锁定的 [engine](https://github.com/hiruhiru2005/sync-strata-engine/tree/f68a60b3c4a5474ad5292dafeb760d1c054df6de) 为 `f68a60b3c4a5474ad5292dafeb760d1c054df6de`。本地 engine 仍在 `824dc0a7811456465bb9864c676381c2d7c72b5f`，外层显示 `M engine`。下表按锁定对象定位，未切换工作树。

外层是 Sync-Strata 应用，engine/ 是独立 Git 子模块。优化重点是 Sync 量化包与 trellis 格式/内核协同；外层 commit 不能代替 engine commit。

## 本轮变化：先选模型，再估计磁盘代价

[engine 版本说明](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/SYNC-STRATA.md)指出，0.2 系列改以 Strata 0.2.23 为基础，旧版基于 0.2.7。内核目录也多了一层 `engine/`。比较两代代码时需扣除上游同步部分。

[应用说明](../../../inferences/sync-strata/README.md)区分已安装 RAM 与当下空闲 RAM。自动选择会考虑新增的 Sync-L，64 GB 及以上主机可选该档。空闲容量不足时提示部分数据留在 SSD，保持所选模型。Melc-L 属于 Qwen4-35B-A3B，需单独选择；其长上下文开关见 [cli_settings.py](../../../inferences/sync-strata/app/launcher/cli_settings.py)。[wintune.py](../../../inferences/sync-strata/app/launcher/wintune.py) 则按各档专家大小估算留在文件中的比例。

ComfyUI 可把权重版本固定在工作流里，启动前分别显示可驻留比例和预计溢出量。实测应保持权重不变，改变可用内存，比较冷读、热读和每步等待。

## 方法与策略

下表“已实现”仅指找到对应代码，不代表当前入口必然启用或已在本机验证。默认/可选/实验条件以该行说明为准。

| 方法 | 源码机制与目的 | 执行条件、边界与风险 | 主要源码 |
| --- | --- | --- | --- |
| 量化包和执行器联合设计 | Sync-XS/S/M/L 与 Melc-L 使用与 upstream 不同的模型/engine 格式，配套 CPU/GPU 读取和计算。 | README 明示与 upstream Strata、llama.cpp 格式不兼容。 | [README.md](../../../inferences/sync-strata/README.md)、[engine/src/kernels/cpu/tq_cpu.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/kernels/cpu/tq_cpu.cpp) |
| 可替换 trellis codebook | tq_lut 装载内置或 pack 指定 LUT，校验内容并生成 host/device 所需形式。 | codebook 和 bitstream 必须成对；这不是普通均匀 INT2 的替换。 | [engine/src/kernels/tq_lut.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/kernels/tq_lut.cpp) |
| codebook 的 int8 表示 | 将二维 codebook 点映射为 int8 pair 和全局 scale，供整型点积路径使用。 | LUT 量化本身有误差；不能标为对原始浮点模型无损。 | [engine/src/kernels/cuda/tq_lut_i8.cuh](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/kernels/cuda/tq_lut_i8.cuh) |
| 按专家/投影混合 trellis 率 | tq_mix 允许同层不同专家的 gate/up 和 down 使用不同 K，随 blob 传递对应信息。 | K 是格式参数，不能一律当成每权重 K bit；接口注明 QuantLab/local builds 范围。 | [engine/include/strata/kernels/tq_mix.hpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/include/strata/kernels/tq_mix.hpp) |
| CPU ISA 分派 | TQ CPU 路径识别 AVX2、AVX-VNNI、AVX512 等，实现表解码/计算路径。 | 先检查 ISA 再选择；同一最优路径不保证跨 CPU 成立。 | [engine/src/kernels/cpu/tq_cpu.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/kernels/cpu/tq_cpu.cpp)、[engine/src/kernels/cpu/tq_avx2.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/kernels/cpu/tq_avx2.cpp)、[engine/src/kernels/cpu/tq_avx512.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/kernels/cpu/tq_avx512.cpp) |
| 激活解包复用实验 | UNPACK_ONCE 让池任务复用已解包 q8/scale/sum，避免每个任务重复准备。 | 源码注明实验/特定精确行路径；并非普遍默认。 | [engine/src/kernels/cpu/tq_cpu.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/kernels/cpu/tq_cpu.cpp) |
| GPU 量化点积和 MMQ | IQ/TQ GPU kernel 与 prompt MMQ 配套，压缩权重在运算时解码，减少展开存储。 | 额外 lookup/解码是否划算取决于矩阵形状和批大小。 | [engine/src/kernels/cuda/iq_kernels.cu](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/kernels/cuda/iq_kernels.cu)、[engine/src/prefill/moe_mmq.cu](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/prefill/moe_mmq.cu) |
| 继承分层、图与投机 | 保留 Strata 的专家缓存、CPU 池、CUDA Graph、prefill/decode 分路及 drafter。 | 要用 engine 的具体版本对照；外层 UI/安装器本身不提供新的推理数学。 | [engine/src/core/expert_cache.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/core/expert_cache.cpp)、[engine/src/core/graph.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/core/graph.cpp)、[engine/src/spec/draft_policy.cpp](https://github.com/hiruhiru2005/sync-strata-engine/blob/f68a60b3c4a5474ad5292dafeb760d1c054df6de/engine/src/spec/draft_policy.cpp) |

## 对 ComfyUI 的借鉴

借鉴“先为目标硬件确定压缩格式，再把加载、传输、激活准备和 kernel 一起设计”。对 DiT 需重新校准量化质量和大 GEMM 吞吐；不能把低位宽 LLM pack 直接当作图像质量结论。

## 下次跟踪

单独跟踪外层与 engine；区分发布 Sync 格式和 QuantLab 的 local-only 实验；跟踪 AVX2 无 AVX512 的真实 CPU 成本。

- [跨项目方法索引](../METHODS.md)
- [ComfyUI 迁移与实验清单](../COMFYUI.md)
- [上轮源码定位与固定版本链接](../evidence.csv)
