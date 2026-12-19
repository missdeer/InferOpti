# kinetic：消费级硬件优化方法

研究日期：2026-12-19。按本地提交差分核读推理相关改动，未构建、运行模型或复测性能。下文性能数据来自项目记录。

- 完整 commit：`f6440a7b6663f9052d3ce6f76d97d6784e49315b`
- 提交时间：`2026-12-15T19:28:07+01:00`
- 提交主题：docs: how the Qwen4 numbers of the 15.12.2026 build were measured (#66)
- 源码状态：本地工作树干净。
- 源仓库：https://github.com/Veloresearch/kinetic.git
- [上轮 1b671b9ee 至本轮 f6440a7b6 的差异](https://github.com/Veloresearch/kinetic/compare/1b671b9eea0db10c1d22c51bf524d496d6c6736c...f6440a7b6663f9052d3ce6f76d97d6784e49315b)，最近可达标签 `v0.1.1-20261215`。[统一快照](../SNAPSHOTS.md)及 CSV 索引保留上轮版本。

独立 Rust 引擎，包含 CPU、CUDA、Vulkan 和统一模型块；重点是重复工作复用、投机、exact state 和混合放置。首次编辑和重复编辑应分别报告。

## 本轮变化：稀疏 KV 和专家缓存争用同一块显存

[CUDA 分层计划](../../../inferences/kinetic/crates/kinetic-models/src/cuda/tiers.rs)只对存在稀疏注意力层的模型估算整段 KV 占用。默认超过设备容量的 1/4 时启用 XLC-1。GPU 保留索引和部分块，选中的缺失块从 RAM 或文件补回再算注意力。[命令行](../../../inferences/kinetic/crates/kinetic-cli/src/main.rs)可用 `--off xlc-1` 关闭，`--kv-dir` 指定目录。这里的精确性以同模型、同表示的全驻留路径为参照，实验性低位 `--kv-store` 需要另测。

[版本记录](../../../inferences/kinetic/CHANGELOG.md)还说明，CUDA 上使用 DFlash2 需显式指定 `--model-draft`，因为草稿模型会挤占专家缓存。评估时交叉切换草稿与 KV 分层，记录每次验证接受长度、专家换入量和 KV 缺页等待。迁移到 ComfyUI 时可借鉴按访问范围补块的机制，前提是算子本来就能确定所需块；全局注意力不能直接跳读其余位置。

## 方法与策略

下表“已实现”仅指找到对应代码，不代表当前入口必然启用或已在本机验证。默认/可选/实验条件以该行说明为准。

| 方法 | 源码机制与目的 | 执行条件、边界与风险 | 主要源码 |
| --- | --- | --- | --- |
| 模型块共享执行语义 | 模型层组织为通用 block，CPU/CUDA/Vulkan 提供执行；从 GGUF/KTC 读取格式元数据。 | 支持范围按 family/backend 而异，不因为 parser 能读就保证能算。 | [crates/kinetic-models/src/model.rs](../../../inferences/kinetic/crates/kinetic-models/src/model.rs)、[crates/kinetic-models/src/loader.rs](../../../inferences/kinetic/crates/kinetic-models/src/loader.rs) |
| 专家缓存按大小分池 | `share_cache` 按槽大小分池，以专家字节数乘每 token 的层访问次数分配预算。已能全驻留的池让出剩余额度。 | 预留设备空间并计 dense、cache、staging；不能只按专家数量均分。 | [crates/kinetic-models/src/offload/plan.rs](../../../inferences/kinetic/crates/kinetic-models/src/offload/plan.rs) |
| CPU/GPU/NVMe 分层 | dense 优先在 GPU，专家装不下时 host/file backing；计划记录 host_rate、copy_rate。 | 适用 MoE；低命中率时 PCIe 与主存成为限制。 | [crates/kinetic-models/src/offload/plan.rs](../../../inferences/kinetic/crates/kinetic-models/src/offload/plan.rs)、[crates/kinetic-models/src/offload/cache.rs](../../../inferences/kinetic/crates/kinetic-models/src/offload/cache.rs) |
| 持久 prefix state | Warm 在内存字节预算和可选磁盘中保存最长共同前缀；recurrent state 只在已保存 mark 截断。 | 常规标记以 256 token 为基准，最宽 8192。项目记录中 CPU 路径另可从上轮 prompt 末尾向下对齐到 32 token 恢复，间距可用 `--cache-spacing` 调整；需对齐 batch 边界才能严格复现相关路径。 | [crates/kinetic-models/src/warm/mod.rs](../../../inferences/kinetic/crates/kinetic-models/src/warm/mod.rs)、[crates/kinetic-models/src/warm/disk.rs](../../../inferences/kinetic/crates/kinetic-models/src/warm/disk.rs) |
| 多请求共享权重 pass | Convoy 收集当前各 sequence 下一次工作，凑齐或至多等 5ms 后一人运行共享 pass；Seat 管理加入退出。 | 吞吐优先会增加等待；慢客户端通过 away 释放设备持有权。 | [crates/kinetic-models/src/convoy.rs](../../../inferences/kinetic/crates/kinetic-models/src/convoy.rs) |
| 树形投机与 proposal 组合 | Draft 表达 token/parent/chance，包含 lookup、MTP、DSpark、companion 等来源。 | target 仍须逐路径验证；不是输出可直接复制输入。 | [crates/kinetic-models/src/speculative/draft.rs](../../../inferences/kinetic/crates/kinetic-models/src/speculative/draft.rs)、[crates/kinetic-models/src/speculative/mod.rs](../../../inferences/kinetic/crates/kinetic-models/src/speculative/mod.rs) |
| 策略和采样一致性 | plain 和 verify 共用 Policy，greedy 可不下载全部 logits；采样按必要范围取 scores。 | 消除大词表 D2H 对 LLM 有用，对图像 denoiser 不一定有对应瓶颈。 | [crates/kinetic-models/src/speculative/policy.rs](../../../inferences/kinetic/crates/kinetic-models/src/speculative/policy.rs) |
| CUDA Graph 与按形状 kernel | CUDA backend 提供 capture/replay、tile/flash attention、小行数/大 batch 不同矩阵乘。 | 可用能力和 batch 数值差异需要单独验收。 | [crates/kinetic-cuda/src/graph.rs](../../../inferences/kinetic/crates/kinetic-cuda/src/graph.rs)、[crates/kinetic-cuda/src/attention.rs](../../../inferences/kinetic/crates/kinetic-cuda/src/attention.rs)、[crates/kinetic-cuda/src/gemv.rs](../../../inferences/kinetic/crates/kinetic-cuda/src/gemv.rs) |
| Hadamard basis 的格式契约 | Folds 读取模型声明的旋转/逆变换权重、sign 表、分块与 layout，要求所有声明都有消费方。 | 它是支持特定 checkpoint 的路径，不代表对任意模型自动做无损量化。 | [crates/kinetic-models/src/folds.rs](../../../inferences/kinetic/crates/kinetic-models/src/folds.rs) |
| 已披露的正确性和统计边界 | CHANGELOG 将 split 重置遗漏 CPU 侧 recurrent/卷积状态列为已修复，并分列首次与重复编辑。 | 属上游修复记录，仍需用第二次请求与新进程对照。 | [CHANGELOG.md](../../../inferences/kinetic/CHANGELOG.md)、[README.md](../../../inferences/kinetic/README.md) |

## 对 ComfyUI 的借鉴

缓存必须有严格的依赖 key 和状态边界；跨请求凑 pass 要有短等待上限；同一权重的多个任务合批不等于随意同时启动多个 GPU forward。

## 下次跟踪

优先回归 split-state 一致性和 cold/repeated 分项统计；对 exactness 必须指明相对哪一个 backend、量化和 batch 边界。

- [跨项目方法索引](../METHODS.md)
- [ComfyUI 迁移与实验清单](../COMFYUI.md)
- [上轮源码定位与固定版本链接](../evidence.csv)
