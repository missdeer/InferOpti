# Speedy：消费级硬件优化方法

研究日期：2026-12-19。按本地提交差分核读推理相关改动，未构建、运行模型或复测性能。下文性能数据来自项目记录。

- 完整 commit：`bb762b958aaaf541e48b2a10988361da55a371cc`
- 提交时间：`2026-12-13T16:15:17+02:00`
- 提交主题：Speedy 0.7.4: updates that really update, and faster Qwen4 (#67)
- 源码状态：本地工作树干净。
- 源仓库：https://github.com/DevDock-AI/Speedy.git
- [上轮 1f172963a 至本轮 bb762b958 的差异](https://github.com/DevDock-AI/Speedy/compare/1f172963a0a483672381e74254b283df22c25e81...bb762b958aaaf541e48b2a10988361da55a371cc)，对应标签 `v0.7.4`。[统一快照](../SNAPSHOTS.md)及 CSV 索引保留上轮版本。

Strata 的测量与配置导向分支，既有推理路径调整，也有面向 agent 的服务端行为调整。后一类不应混入 GPU 算子提速统计。不同版本的 Strata 之间有目录和时间差，文件差异不自动等于 Speedy 独创。

## 本轮变化：Qwen4 的多卡分工按链路调整

[generate.cpp](../../../inferences/Speedy/src/program/generate.cpp) 的 `pcie_auto_split_ok()` 让分层切卡时的各阶段按各自链路探测值调整 PCIe 专家份额。默认值受 `STRATA_Q4_OPT` 构建和 `STRATA_UPSTREAM_DEFAULTS` 影响，`STRATA_PCIE_AUTO_SPLIT=0` 可关闭。全专家驻留、批处理和 peer 路径另有条件。

[0.7.4 记录](../../../inferences/Speedy/CHANGELOG.md)同时引入从 Strata 移植的 Q4_K、Q5_K、Q6_K、Q8_0 专家核。作者用 UD-Q4_K_XL 回放 40 个 agent 请求，每种配置两轮，双 RTX 3080（20+10 GB）从 220.8 到 227.4 tok/s，单卡 20 GB 从 161.5 到 164.6 tok/s。样本少且同时改了内核，不能单独归因于自动分工。

[Qwen4 配置说明](../../../inferences/Speedy/docs/QWEN4.md)列出延后 CPU 专家、8 位混合层和多卡协助 prefill 的数值影响。ComfyUI 多卡测试可固定精度与分层位置，只切换传输比例，按卡统计实际带宽、等待和峰值。

## 方法与策略

下表“已实现”仅指找到对应代码，不代表当前入口必然启用或已在本机验证。默认/可选/实验条件以该行说明为准。

| 方法 | 源码机制与目的 | 执行条件、边界与风险 | 主要源码 |
| --- | --- | --- | --- |
| 按硬件验证的默认组合 | speedy_defaults 给未设置的环境变量填一组 production defaults，保留用户 override 与 upstream defaults 退出。 | 注释测量基准是特定 RTX 3080 配置；不能假定适合任意 8GB/12GB 显卡。 | [src/program/speedy_defaults.hpp](../../../inferences/Speedy/src/program/speedy_defaults.hpp) |
| 显式关闭有损路由省略 | Speedy 预设将 ROUTE_TAIL_SKIP=0；将数值质量和执行加速分开。 | 这只是一个开关的默认，不保证所有路径跨后端逐位相同。 | [src/program/speedy_defaults.hpp](../../../inferences/Speedy/src/program/speedy_defaults.hpp) |
| CPU 等待及传输策略 | 配置 PIN_BY_NEED、VERIFY_DEFER_CPU 及阈值、EXCHANGE_ROTATE，协调 CPU miss 与 GPU 路径。 | 是否触发要看 verify.cpp 的分支和真实命中率。 | [src/program/speedy_defaults.hpp](../../../inferences/Speedy/src/program/speedy_defaults.hpp)、[src/core/verify.cpp](../../../inferences/Speedy/src/core/verify.cpp) |
| Prefill 工作区与执行区域 | 开启 PF_GROUP_SCRATCH、PF_HC_REGION，调整大块 prompt 的 scratch/区域执行。 | 属于负载和显存相关调优；注释中数字是项目记录，不是本次复测。 | [src/program/speedy_defaults.hpp](../../../inferences/Speedy/src/program/speedy_defaults.hpp)、[src/prefill/prefill.cpp](../../../inferences/Speedy/src/prefill/prefill.cpp) |
| 量化 MMQ 保持压缩布局计算 | MoE prompt 对 K-quant/Gyro 等分派量化矩阵乘，避免通用 FP16 展开路径的工作区。 | 编译和运行开关共同控制，支持格式表决定实际命中。 | [src/prefill/moe_mmq.cu](../../../inferences/Speedy/src/prefill/moe_mmq.cu) |
| 可选核模块及回退 | 独立 K-quant DSO 在 cache 定尺寸前加载，核对 ABI 与参数大小；缺失/失败回到 FP16。 | 模块装载本身占资源，必须在剩余显存规划前做。 | [src/prefill/mmq_kq_loader.cpp](../../../inferences/Speedy/src/prefill/mmq_kq_loader.cpp) |
| Attention 和 KV 预取 | 生产默认启用 PROMPT_ATTN_IMMA 与 KV_PREFETCH，配合已有量化 KV/attention 路径。 | 不能只从默认值推断端到端收益，应测 attention 占比和 cache 压力。 | [src/program/speedy_defaults.hpp](../../../inferences/Speedy/src/program/speedy_defaults.hpp)、[src/core/layer.cpp](../../../inferences/Speedy/src/core/layer.cpp) |
| 投机与前缀复用 | 延续 suffix drafter、draft policy、会话缓存，配套服务端请求生命周期。 | agent 防循环/工具调用修复是成功率与重试成本优化，不是纯 kernel 优化。 | [src/spec/draft_policy.cpp](../../../inferences/Speedy/src/spec/draft_policy.cpp)、[src/spec/suffix_drafter.cpp](../../../inferences/Speedy/src/spec/suffix_drafter.cpp)、[src/core/conversation_state.cpp](../../../inferences/Speedy/src/core/conversation_state.cpp) |

## 对 ComfyUI 的借鉴

最值得学的是固定硬件上先做好基线和默认组合，再决定是否写新 kernel。原生新增贡献标为 Personal & Non-Commercial，商业代码复用不能直接按 Strata 的 MIT 推定。

## 下次跟踪

升级后先核对实际加载的 Qwen4 engine 版本，再分别核对默认值和服务端行为；在同一版本和同一量化包上做比较。

- [跨项目方法索引](../METHODS.md)
- [ComfyUI 迁移与实验清单](../COMFYUI.md)
- [上轮源码定位与固定版本链接](../evidence.csv)
