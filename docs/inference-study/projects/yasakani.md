# yasakani：消费级硬件优化方法

研究日期：2026-12-19。按本地提交差分核读推理相关改动，未构建、运行模型或复测性能。下文性能数据来自项目记录。

- 完整 commit：`7b9bbee21f868199f9a19b2286405ec0cd25a9a5`
- 提交时间：`2026-12-19T15:56:39+09:00`
- 提交主题：docs: document merged PR #124 opt-in Mistral 5 Nano target in v0.7.7
- 源码状态：本地工作树干净。
- 源仓库：https://github.com/yasakani-dev/yasakani.git
- [上轮 631fdfd01 至本轮 7b9bbee21 的差异](https://github.com/yasakani-dev/yasakani/compare/631fdfd01f071bdb9131e26da8e06d5ddc39b2a8...7b9bbee21f868199f9a19b2286405ec0cd25a9a5)，对应标签 `v0.7.7`。[统一快照](../SNAPSHOTS.md)及 CSV 索引保留上轮版本。

专用压缩格式与 CUDA kernel 协同设计的引擎，低位权重、KV 压缩、copy/edit proposal、宽验证 pass 是主要策略。其极高编辑吞吐与输入复用高度相关，不是通用图像推理加速倍数。

## 本轮变化：按依赖淘汰多轮缓存，分开验证各引擎

[Qwen4CommittedTurnCache](../../../inferences/yasakani/python/yasakani/qwen4_tokenizer.py) 将已提交轮次交给 [TranscriptStore](../../../inferences/yasakani/python/yasakani/transcript_store.py)。它记录父子关系，同时限制节点数和估算字节数，淘汰优先考虑叶子并保护祖先。复用的是会话内容及分词结果，不能凭这里的命中率推算 GPU KV 复用量。ComfyUI 可在共享文本编码的分支工作流上比较普通 LRU 和保护祖先的策略，计量重算时间、常驻字节和切换 LoRA 后的失效行为。

[0.7.7 说明](../../../inferences/yasakani/CHANGELOG.md)中的 Mistral 5 Nano 是单独开启的 Linux CUDA 单流目标，依赖 Basalt 核心。[窗口提议器](../../../inferences/yasakani/src/mistral5/window.hpp) 针对请求内的周期记录生成候选，仍由目标模型验证。默认 Python 服务和 Windows DLL 不能直接套用该路径的结果。

原来的 `gemm_compressed.cu`、`attention_kv4q.cu` 等文件已移除。下表按当前 Q35 实现定位，其他模型的格式、内核和工作区需分别核对。

## 方法与策略

下表“已实现”仅指找到对应代码，不代表当前入口必然启用或已在本机验证。默认/可选/实验条件以该行说明为准。

| 方法 | 源码机制与目的 | 执行条件、边界与风险 | 主要源码 |
| --- | --- | --- | --- |
| 带旋转的压缩权重格式 | YSKN tensor 记录 trellis/LUT/scale/stream 与输入输出旋转描述，运行时按其 layout 读取。 | 私有容器及预处理不是标准 INT4；相对原始模型存在量化质量差异。 | [src/format.hpp](../../../inferences/yasakani/src/format.hpp)、[src/q35_g6.cu](../../../inferences/yasakani/src/q35_g6.cu) |
| 压缩权重直接 MMA | Q35 G6 提供预解码、`cp.async` 搬运和有符号 int8 MMA，累加使用 int32。 | 需计入预解码缓冲和 scale，按实际选核统计。 | [src/q35_g6.cu](../../../inferences/yasakani/src/q35_g6.cu) |
| 宽 pass 与稳定求和 | wide/exact-sum GEMV 将更多 proposal 一次验证，固定数值求和约束以接近或匹配小 pass。 | `Engine35::test_xsum` 要求 17–64 行及 exact-sum 模式；更宽需要额外 workspace。 | [src/engine35.cpp](../../../inferences/yasakani/src/engine35.cpp) |
| copy-from-input 索引 | CopyIndex 维护四 token window 哈希链，选顺序续拷或最长 backward match 作为 draft。 | 只产生 proposal，target 仍验证；对非复制型输出接受率较低。 | [src/copy_index.hpp](../../../inferences/yasakani/src/copy_index.hpp) |
| 重复编辑规则学习 | EditCopy 在两个不同输入位置得到同替换证据才提出规则；根据 unchanged/miss 计数停用不划算规则。 | 源码明确由调用方 target verification 保证正确；不是跳过模型直接替换字符串。 | [src/edit_copy.hpp](../../../inferences/yasakani/src/edit_copy.hpp) |
| KV 低位与旋转 codec | KV 压缩/旋转与 fused attention 路径配套，减少长上下文容量与读带宽。 | 不同 KV mode 的误差不同；不能把相对压缩模型的 exact pass 称为 BF16 无损。 | [src/kvx_codec.cuh](../../../inferences/yasakani/src/kvx_codec.cuh)、[src/q35_atx_kvx.cu](../../../inferences/yasakani/src/q35_atx_kvx.cu)、[src/q35_atx_rotg4.cuh](../../../inferences/yasakani/src/q35_atx_rotg4.cuh) |
| Prefill v2 与上下文快照 | Q35 默认启用，`YSKN_Q35_PF_V2=0` 关闭。v2 调整布局、共享行压缩、输出 head 计算及快照；旧模式保留对照。 | 更大 workspace 可能不适合小卡；Python 入口和 C++ 环境开关的默认不是同一层。 | [src/prefill_mode.hpp](../../../inferences/yasakani/src/prefill_mode.hpp)、[src/q35_prefill.cu](../../../inferences/yasakani/src/q35_prefill.cu)、[src/engine35.cpp](../../../inferences/yasakani/src/engine35.cpp) |
| 图与多请求状态 | engine35 缓存不同 pass、MTP、多 slot 图并清理失效图；每个 stream 有自己的采样状态。 | 共享 pass 的形状和状态需验收；多请求并不总比单请求顺序编辑快。 | [src/engine35.cpp](../../../inferences/yasakani/src/engine35.cpp)、[README.md](../../../inferences/yasakani/README.md) |
| 按真实编译代码检查能力 | select_gpu 同时检查设备 compute capability 与探针 kernel 的 ptxVersion；PDL/bulk prefetch 仅在实际代码可用时开。 | 新 GPU 上运行旧架构编译码，不代表自动具备新架构指令。 | [src/gpu_caps.cu](../../../inferences/yasakani/src/gpu_caps.cu) |
| 质量与 benchmark 分项披露 | README 区分量化质量、首次/热 prompt、复制任务、并发限制及自检范围。 | 项目数字条件不统一，不能把编辑 tok/s 与 diffusion steps/s 或图片/秒换算。 | [README.md](../../../inferences/yasakani/README.md) |

## 对 ComfyUI 的借鉴

值得借鉴压缩布局内算、启动能力检查、宽度不变性测试，以及拒绝低收益 proposal 的原则。复制 draft/编辑规则仅能帮助 ComfyUI 内的文本模型环节，对 DiT 无直接替换。

## 下次跟踪

追踪较小卡的 workspace fallback、KV 质量、宽 pass 的数值自检和 cold/repeated 分类；所有推测性加速要报告 target calls、proposal cost 和接受长度。

- [跨项目方法索引](../METHODS.md)
- [ComfyUI 迁移与实验清单](../COMFYUI.md)
- [上轮源码定位与固定版本链接](../evidence.csv)
