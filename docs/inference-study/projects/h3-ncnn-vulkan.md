# h3-ncnn-vulkan：为什么快、为什么省，以及 ComfyUI 可以借鉴什么

研究日期：2026-11-30。静态核读本地源码，并读取该版本绑定的 ncnn 核心实现；没有构建、下载模型或运行性能/质量测试。下面区分源码事实、作者成绩和迁移推断。

- h3-ncnn-vulkan commit：`c416e9d94be9136c33276b23a4e99c666c19ec37`，本地 tracked clean。
- ncnn gitlink：`e8a008917ed6e477b14abf48ccb3a95fe6a778f6`。本地嵌套子模块未初始化，本次从官方仓库读取此固定版本的 `net.cpp`、`option.cpp/h`、`allocator.cpp`、`command.cpp`、Vulkan GEMM/SDPA 和普通 Flash Attention shader。
- [项目固定版本](https://github.com/nihui/h3-ncnn-vulkan/tree/c416e9d94be9136c33276b23a4e99c666c19ec37)、[ncnn 固定版本](https://github.com/Tencent/ncnn/tree/e8a008917ed6e477b14abf48ccb3a95fe6a778f6)。这是独立追加研究，没有重新采集原 15 项目的 CSV/JSON 总清单。

## 1. 先给结论

它的优势是把 H3 做成专门的推理流水线：**消除重复计算、采用合适的 GPU 算子、按阶段限制存活数据，再把放不下的权重分层存放和流送**。无 Python/PyTorch 依赖有利于部署与降低基础开销，但不能单凭这一点解释大矩阵计算提速。

“资源低”主要指受控的工作集，不是模型文件小，也不意味着运行快。README 的 T2VA 模型集合约 128 GB，完整集合约 206 GB；磁盘流送还需要额外临时空间。模型仍然很大。

最值得迁移的是 **modulation 预计算、按阶段及设备规划内存、词表按行读取、VAE 分块并流式输出**。rough K/V 和少步 LoRA 是另外的质量/速度选择，不能混进默认路径收益。

## 2. 作者数字能证明到什么程度

以下来自本地 [README](../../../inferences/h3-ncnn-vulkan/README.md)，日期标为 2026-11-27，不是本次测量：

| 负载与设备 | stable-diffusion.cpp Vulkan | 本项目 | 时间比值 |
| --- | ---: | ---: | ---: |
| T2VA，832×480，124 帧，RX9060XT | 83.81 s | 59.98 s | 1.40× |
| 同上，RTX3060 | 375.59 s | 138.93 s | 2.70× |
| FL2VA，832×480，56 帧，RX9060XT，rough 0 | 46.19 s | 30.97 s | 1.49× |

T2VA 表只测 DiT 第二步；FL2VA 表标为 DiT step。两表均写 14 GiB RAM budget，未在这些表格中完整交代显存预算、驱动、磁盘、权重驻留比例及重复次数。不能据此判断对 PyTorch/CUDA/ComfyUI 的倍数，也不能把单步成绩当作首请求或整段视频耗时。

同一 FL2VA 示例中 rough 3 为 23.96 s，相比本项目 rough 0 的 30.97 s，额外约 1.29×、耗时降低约 22.6%；此项伴随数值与生成结果变化。

## 3. 推理流程和内存生命周期

```text
参考图视觉编码 → 文本编码 → 参考图/音频 VAE 编码
    → 命中 modulation bank，或先运行 producer 烘焙
    → 加载 DiT，完成所有片段的去噪
    → 释放 DiT → 音频 VAE 解码
    → 视频 VAE 分块解码 → 逐帧交给编码器 → 输出文件
```

[pipeline.cpp](../../../inferences/h3-ncnn-vulkan/src/pipeline.cpp) 按阶段遍历 clips，而不是每个片段重新加载一整套模型；相邻片段复用共享关键帧的编码。`H3ModelSet` 只有一个 `net_`，切换组件时先释放旧组件，同组件则复用。

因此模型权重部分的峰值更接近“当前阶段组件的峰值”，而不是所有组件之和。但条件编码、其他片段的 latent/音频等仍可能存活；代码专门把这些计入预算，不应把总峰值简单写成 `max(模型权重)`。见 [models.cpp](../../../inferences/h3-ncnn-vulkan/src/models.cpp)、[memory_budget.cpp](../../../inferences/h3-ncnn-vulkan/src/memory_budget.cpp)。

## 4. 为什么快：五个机制

### 4.1 Flash Attention 降低 attention 临时内存和显存读写

绑定版本的 [SDPA Vulkan](https://github.com/Tencent/ncnn/blob/e8a008917ed6e477b14abf48ccb3a95fe6a778f6/src/layer/vulkan/sdpa_vulkan.cpp#L571) 在 dtype、设备能力、维度对齐及 head 输出宽度满足条件时走 Flash Attention；[shader](https://github.com/Tencent/ncnn/blob/e8a008917ed6e477b14abf48ccb3a95fe6a778f6/src/layer/vulkan/shader/sdpa_fa.comp#L230) 按块执行 online softmax。此分支直接生成输出；fallback 才显式分配 `dst_seqlen × src_seqlen × num_heads` 的 `qk_cross`。

好处：不把完整的每头 attention 分数矩阵写入显存，长视频 token 多时尤其重要。它降低存储和访存成本，**没有把全 attention 的计算复杂度从二次变成线性**。

Flash Attention 与 cooperative matrix 是两个条件分支：没有硬件矩阵路径仍可能使用普通 FA；也可能因设备/形状限制退回普通 SDPA。未运行目标 GPU，不能断言实际命中了哪条核。

### 4.2 BF16 存储与设备矩阵指令协同

[models.cpp](../../../inferences/h3-ncnn-vulkan/src/models.cpp) 对文本编码器、DiT 和 modulation producer 开启 BF16 packed/storage，视觉和 VAE 使用 FP32；没有对全模型使用 INT4/INT8。相对 FP32，BF16 张量的原始存储字节减半，降低权重与激活流量。

底层 [GEMM](https://github.com/Tencent/ncnn/blob/e8a008917ed6e477b14abf48ccb3a95fe6a778f6/src/layer/vulkan/gemm_vulkan.cpp#L81) 检查 BF16 cooperative matrix 能力，选择矩阵块、打包形状和工作组；能力不满足会回退。因此 BF16 storage 不等于任何 GPU 都有原生 BF16 高吞吐计算，也不意味着总峰值显存必然减半。

### 4.3 把只依赖时间表的 modulation 从 DiT 中拿出来

这是本项目最值得注意的专用优化。DiT 接收每个 block 的 `adaln_XX_raw` 和最后的 `final_raw`，由独立 producer 基于时间特征提前生成；请求命中 bank 后，不必重新加载和运行 producer。`Transformer` 通过很小的 selector 把少数时间值对应的表映射到各类 token。

- 共 50 个 block 加 1 张 final 表，bank 使用 BF16，按 step seek/read，不一次载入全 bank。
- 对固定模型、调度与输入模态，时间表不依赖具体 prompt 和随机噪声，可以跨请求复用。
- 缓存键包含模型文件指纹、调度/步数、workflow、参考模态，特定路径还包含 LoRA 信息；读取有表头和逐步 checksum 检查。大权重文件指纹采用采样，并非全文件密码学哈希。
- producer 仍保留给不匹配的时间表做烘焙，准备后可卸载。

每个不同时间值的表数据约 `(50×5376×6×3 + 5376×2)×2 = 9.25 MiB`；这不是零成本，但把大权重上的投影换成相对小的表读取。没有模型文件和 profiler，未量化它单独贡献多少速度和容量收益。

证据：[condition_tables.cpp](../../../inferences/h3-ncnn-vulkan/src/condition_tables.cpp)、[modulation_builder.cpp](../../../inferences/h3-ncnn-vulkan/src/modulation_builder.cpp)、[transformer.cpp](../../../inferences/h3-ncnn-vulkan/src/transformer.cpp)、[scheduler.cpp](../../../inferences/h3-ncnn-vulkan/src/scheduler.cpp)。

### 4.4 权重流送尽量重叠搬运与计算

项目把设备/host 权重预算传给 ncnn。绑定版本的 [allocator](https://github.com/Tencent/ncnn/blob/e8a008917ed6e477b14abf48ccb3a95fe6a778f6/src/allocator.cpp#L1931) 按加载顺序先填设备驻留区、再 host 驻留区、最后临时磁盘映射；这是有预算的静态分层，不是 MoE 热专家 LRU。

[VkComputePrivate::resolve_weights](https://github.com/Tencent/ncnn/blob/e8a008917ed6e477b14abf48ccb3a95fe6a778f6/src/command.cpp#L624) 按当前 dispatch 的权重组分配临时设备视图，提交前一组计算，让当前组的 host memcpy / transfer 与其重叠；用 fence、semaphore、barrier 保护上传和旧权重生命周期。等待前一组计算完成后才释放旧组。

这能减小 GPU 等待，但不消除 SSD/PCIe 字节数，具体重叠取决于队列、硬件、页缓存和计算时长。低预算通常更慢，增加可用预算可提高驻留比例。

理想流水线的粗略下界是：`每步时间 ≥ max(GPU计算时间, 非驻留上传字节/有效H2D带宽, 冷磁盘读取字节/有效磁盘带宽)`。实际还有同步、host copy、首尾空泡等成本，不能用这个式子作为性能预测。

### 4.5 可选 rough 模式减少条件 token 的重复处理

[rough_graph.cpp](../../../inferences/h3-ncnn-vulkan/src/rough_graph.cpp) 重写计算图，在每个 attention 前接入 `H3ReferenceKV`；复用步跳过文本/参考行的更新，只计算活动视频/音频行的 query 及后续路径，再拼回缓存 K/V。活动 query 仍然 attend 完整 K/V，不是直接丢掉参考上下文。

| 模式 | 缓存行 | 更新时机，按用户看到的 forward 编号 |
| --- | --- | --- |
| 0，默认 | 无 | 每次完整计算 |
| 1 | 文本 | 1、3、5… |
| 2 | 文本和参考 | 1、3、5… |
| 3 | 文本和参考 | 仅第一次 |

**这是近似优化。** 初始文本/参考输入固定，不代表经过联合 attention 后每层 hidden/K/V 都不变。不能将其宣传为通用无损 prefix cache。

它还增加持久显存：代码参数为 50 层、K/V 各一份、56 heads、head width 128、每元素 2 字节，即每缓存一行约 **1.367 MiB**，1000 行约 **1.34 GiB**，还没算分配取整。默认 cache ceiling 为 6144 MiB，容量不足会报错。见 [reference_kv.cpp](../../../inferences/h3-ncnn-vulkan/src/reference_kv.cpp)。

少步 LoRA/pi-H3 又是独立维度：默认 `-l 50` 实际运行 49 次 DiT；2/4 forward 等依赖对应 adapter 和调度，属于模型/采样改变，不能归为执行器的等质量加速。

## 5. 为什么资源低：四项具体做法

| 做法 | 实际节约什么 | 边界 |
| --- | --- | --- |
| 词表按行读取 | 不把完整 embedding 表搬进 RAM/GPU；151936×5120 的 BF16 表约 1.45 GiB，128 个 token 对应行仅 1.25 MiB | 这是词表部分的算例，不是整个文本编码器只占 1.25 MiB；视觉替换行另处理。见 [text_encoder.cpp](../../../inferences/h3-ncnn-vulkan/src/text_encoder.cpp) |
| 阶段模型轮换 | 不同时常驻 TE、DiT、VAE 等全部权重 | 会增加组件切换的装载成本；单请求策略未必适合多用户吞吐 |
| 权重分层与流送 | 让 RAM/VRAM 只保存部分权重及当前执行工作集 | 总权重、临时磁盘文件和 IO 成本仍存在，映射页可能留在 RSS |
| VAE 空间分块、时间分片、逐帧输出 | 限制每次 VAE 工作集，避免保存整段 FP32 RGB 视频 | 当前实现保留同一时间片的 tile 结果、拼接 clip 和 previous clip，不是只保留一个 tile 或一帧 |

[h3_config.h](../../../inferences/h3-ncnn-vulkan/src/h3_config.h) 指定 VAE 空间 tile 为 16 latent、重叠 4 latent，即对应 256 像素边长、64 像素重叠；时间上取 5+2 latent，经解码、裁剪和 overlap blend 连续输出。这里是固定 tile 方案，不是自适应搜索最大 tile。见 [vae.cpp](../../../inferences/h3-ncnn-vulkan/src/vae.cpp)、[vae_tiles.cpp](../../../inferences/h3-ncnn-vulkan/src/vae_tiles.cpp)。分块可能增加重叠计算，存在接缝、时序和全局算子数值差异，不能只测显存。

更有价值的是预算实现：

- 解析 ncnn graph、传播 shape、跟踪张量存活与临时空间，模拟分配池，而不是只加总参数字节。
- 读取权重 header、计算 packed/矩阵核布局，区分加载峰值与 forward 峰值。
- 通过真实设备的 buffer memory requirements、对齐、subgroup/矩阵能力校准分配；预算包含 staging、流送槽、rough KV、VAE tile、VP9 frame pool、多片段保留结果等。
- 先尝试全权重驻留；预算不足再规划 device/host/disk 配额；统一内存设备核查 RAM+VRAM 合计；阶段开始还检查可用容量是否下降。

证据：[memory_budget.cpp](../../../inferences/h3-ncnn-vulkan/src/memory_budget.cpp)、[shape_memory.cpp](../../../inferences/h3-ncnn-vulkan/src/shape_memory.cpp)、[allocation_layout.cpp](../../../inferences/h3-ncnn-vulkan/src/allocation_layout.cpp)、[runtime.cpp](../../../inferences/h3-ncnn-vulkan/src/runtime.cpp)。

README 的 832×480、124 帧约 1664 MiB RAM / 4992 MiB VRAM 是指定条件下、磁盘流送方案的规划预算，**不是实际进程峰值保证，也不是前述速度表的同一预算配置**。操作系统和驱动另需容量，文件映射的驻留页也可能导致进程 RAM 超预算。ncnn 在 finalize 时有页回收提示，但不能据此保证每次消费权重后立即回收或实现硬 RSS 限额。

## 6. 对 ComfyUI 的借鉴顺序

原 [ComfyUI 基线研究](../COMFYUI.md) 已确认当时本地实现有异步 offload、预取、分块 graph 与低显存生命周期；本次未重新审计其当前版本。因此要比较增量效果，避免再造已有功能。

| 顺序 | 建议 | 最小验证 |
| --- | --- | --- |
| P0 | 先拆出 cold load、conditioning、DiT、VAE、编码，以及真实 RAM/VRAM 与 IO | 固定模型/输入/步数，分别测冷请求、热请求、各驻留预算，保留结果质量对照 |
| P1 | 对一个确定 DiT 做 timestep/modulation 预计算 | 证明只依赖时间表和模型参数；覆盖 sampler/shift、dtype、LoRA/patch 失效；比较关键中间张量和端到端时间 |
| P1 | 做阶段预算与模型生命周期协调 | 先包含活跃模型、保留 latent、scratch、pinned/staging、外部占用；不用一开始就复制整套 ncnn shape 模拟器 |
| P1 | 优化 embedding 的按行 materialize | 仅当现有加载路径仍整体 materialize 时尝试；保证 tied embedding/output head、patch 和训练相关语义不被破坏 |
| P1 | VAE 与视频 writer 串流衔接 | 对照已有 tiled VAE，检查峰值、输出拷贝、边缘接缝、帧边界与编码器缓存；FP32 帧不要整段攒在 RAM |
| P2 | 调整已有 weight streaming 的驻留比例、组大小和事件管理 | 量每步实际 H2D/磁盘字节和暴露等待；验证取消、异常、尺寸/LoRA 变化和在途缓冲生命周期 |
| P3 | 将 rough K/V 作为明确可选的质量实验 | 固定 seed 和运动/身份/音频测试，统计额外 KV 显存；不能把所有模型的 text prefix 当作数学不变 |

不建议为了去掉 Python 重写全部 ComfyUI，也不建议仅因 Vulkan 跨平台就替换已有 CUDA 后端。这个项目的成绩只说明其特定 H3/Vulkan 实现有优势；CUDA 路径若已有成熟 attention/GEMM，优势大小需要同输入测试。

## 7. 仍需验证的部分

- 没有取得模型 `.param/.bin`，不能完整复原转换后的算子图、producer 权重规模和模型级融合，未核读不存在于该 checkout 的转换脚本。
- 没有 GPU trace，不能给 Flash Attention、modulation、BF16、流送各自分摊提速百分比；也没有证明某张卡命中 cooperative matrix。
- 当前调用在 `run_model()` 中提取 host 输出，`sample_clip()` 在 CPU 上做 Euler，再给下一步上传输入；不能称为去噪全程 GPU 常驻或完全无同步。
- 没有运行画质、声音和时序对照；rough、少步 adapter、VAE tile 的可接受程度保持待验证。

建议第一项实际优化实验选 **单一模型的 modulation 预计算**：数学依赖较明确，改动面容易控制，既能削减重复计算，也可能避免一部分权重流送。若 profiler 显示此路径占比很小，就先做预算与数据生命周期，不能预设收益倍数。
