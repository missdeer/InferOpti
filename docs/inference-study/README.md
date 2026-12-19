# 消费级硬件推理引擎源码学习档案

本档案覆盖 **16 个项目**，用于本地推理部署与 ComfyUI 后端优化。2026-12-19 按源码差分更新了其中 15 份笔记，QuixiInfer 沿用原提交。各项目当前分析版本见笔记开头。研究以静态核读为主，未在本机复测上游性能数字。

主要结论：这批项目的共同价值包括**权重与状态分层、显存和锁页预算、数据搬运与计算重叠、压缩布局与算子协同、跨请求复用、按硬件成本调度、严格数值验证**。用“节点间异步 + 单节点新算法”概括会漏掉资源规划和重复工作消除。

最直接的图像参考是 **XeStrata 的 LayerStream/DiT/VAE**、**TensorFold 的图像 family**，其次是 Strata 的原生图像实验。Maya 的 CPU/GPU 成本选择与三级存储经验很有价值，但大量机制依赖 MoE，不能照搬到 dense DiT。**已有 ComfyUI 本地基线也包含预取和图捕获，后续要比较差异和净收益。**

## 阅读入口

**准备部署或调优时，先读[消费级硬件本地推理优化指南](LOCAL_INFERENCE.md)。** 从首字慢、长文卡顿、显存溢出等症状定位瓶颈，估算容量与速度上限，再做对照实验和验收。

| 文档 | 用途 |
| --- | --- |
| [版本快照](SNAPSHOTS.md) | 初次采集的 Git commit、嵌套子模块、基线与定位方式 |
| [跨项目方法索引](METHODS.md) | 按问题检索方法，比较可迁移性和代价 |
| [ComfyUI 迁移与实验清单](COMFYUI.md) | 对照当前实现，确定候选改进与验收要求 |
| [研究范围与跟踪记录](TRACKING.md) | 已覆盖路径、未核读范围、后续更新流程 |
| [snapshots.json](snapshots.json) | 机器可读的 HEAD、日期、主题、分支、remote、工作区状态及 gitlink |
| [evidence.csv](evidence.csv) | 265 个源码/说明定位条目，附固定 commit 的远端链接 |
| [source-files.csv](source-files.csv) | 22,181 个纳入清单的源码、测试和工具文件及 SHA-256 |
| [inventory-summary.json](inventory-summary.json) | 所有项目统一的扩展名、排除规则及文件计数 |

统一快照和 CSV/JSON 索引保留 2026-11-26 原 15 个项目的采集版本。2026-11-30 追加的 h3-ncnn-vulkan 单独记录版本和证据。新版分析请沿项目笔记中的提交差异和源码链接核对。

## 逐项目记录

| 项目 | 本轮重点 | 方法笔记 |
| --- | --- | --- |
| Strata | 专家缓存、CPU 池、图、投机、pinned 预算、图像实验 | [Strata](projects/Strata.md) |
| Maya | 按实测成本分工、NUMA、DSA 分块、分层流式执行 | [Maya](projects/Maya.md) |
| XeStrata | 原生 SYCL、DiT 层流式预取、条件缓存、W8A8、VAE tile | [XeStrata](projects/XeStrata.md) |
| XeMaya | XeStrata 基础上的模型适配、直接读取、批量装填、prompt 保留 | [XeMaya](projects/XeMaya.md) |
| Speedy | 固定硬件默认组合、MMQ、CPU/GPU 等待、工程验证 | [Speedy](projects/Speedy.md) |
| Sync-Strata | trellis 量化包、codebook、混合率、CPU ISA 与 GPU 算子 | [sync-strata](projects/sync-strata.md) |
| Basalt | Blackwell 格式/算子协同、persistent kernel、peer tier | [basalt](projects/basalt.md) |
| QuixiInfer | RAM/NVMe tier、io_uring、KV 页、显存借还、连续服务 | [QuixiInfer](projects/QuixiInfer.md) |
| Cheetah | mmap 与页控制、native CPU、Q8 KV、Vulkan 能力边界 | [Cheetah](projects/Cheetah.md) |
| Kinetic | 前缀 exact state、共享 pass、树形投机、专家分池 | [kinetic](projects/kinetic.md) |
| Splash | Apple 统一内存治理、Metal 调优、ANE/GPU 分工 | [splash](projects/splash.md) |
| TensorFold | 内存准入、arena、图缓存、Qwen/MOSS 图像与窄范围 ComfyUI 接入 | [TensorFold](projects/TensorFold.md) |
| YASAKANI | 压缩计算、KV codec、copy/edit draft、宽 pass 与能力检查 | [yasakani](projects/yasakani.md) |
| tqLLM | TQ/TQT校准与native GEMM、成本交点、自动fit、KV分层、驻留重规划、精度契约 | [tqLLM](projects/tqLLM.md) |
| RustingStrata | Rust后端、专家mailbox协作、Grouped prefill、编译缓存、Vulkan资源预检与恢复、预算化校准 | [RustingStrata](projects/RustingStrata.md) |
| h3-ncnn-vulkan | 视频 DiT 全上下文注意力、FFN 分块、时间表预计算、阶段预算与 VAE 输出 | [h3-ncnn-vulkan](projects/h3-ncnn-vulkan.md) |

## 如何理解覆盖程度

已对每个项目的目录、说明、推理实现入口和相关核心源文件做静态阅读，沿内存、计算、缓存和调度路径记录方法。**这不是所有清单文件的逐行全量审计**；文件清单用于定位和后续差分，不代表逐个文件已核读。详细取舍与仍需深挖的部分见 [TRACKING.md](TRACKING.md)。没有把 README 的性能数字当成本次测量，也没有判定这些项目在目标消费卡上的速度排名。

RustingStrata是独立Rust执行路径，部分HIP兼容实现注明参考Strata；同名不代表完整继承同一执行器。

主线关系应理解为代码与思路的继承：Strata → Speedy / Sync-Strata / Basalt；Maya 有 Strata 血缘并发展模型专用执行器；XeStrata 源自 Strata；XeMaya 的直接基础是 XeStrata，参考 Maya 的模型与量化方案。**未根据目录名称假定所有分支都从同一个版本分叉，也未声称所有相同方法都是各项目独立发明。**

原技术路线文档见 [ComfyUI-Optimization-tech.md](../../ComfyUI-Optimization-tech.md)。本档案保留源码层面的事实、边界和待验证项，后续实测结果应作为独立记录追加。
