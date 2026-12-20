我认为这个方向非常值得深入研究。而且你的 SVS 架构，实际上具备一些 **LLM 不具备的、更加有利于计算优化的先天条件**。

因为 LLM 在推理时不知道未来的 token，而你的系统在渲染之前就已经知道：

- 完整的音素序列；
- 完整的音符时间；
- 每个音素的持续时间；
- 每一帧的 F0；
- 哪些位置是稳态元音；
- 哪些位置发生爆破、摩擦、换气；
- 哪些控制参数发生了变化；
- 哪些区间根本没有发生编辑；
- 当前使用的是哪一个歌手。

这意味着你可以进行比 LLM 更精确的**条件计算、静态编译、特征复用与增量计算**。

我的总体建议是：

> **不要单纯追求更小的模型，而是追求每秒歌声所必需的最少计算量。允许模型拥有较大的参数容量，但绝不允许模型在不需要的位置重复计算。**

尤其是对于你这个可控性优先的系统，乐谱本身就可以充当一个非常准确的计算调度器。

---

# 一、先给出完整的优化路线排名

以下分成三类：

- **A 类：数学等价或计算图等价优化**，优先实施，不需要重新训练。
- **B 类：数值近似优化**，通常不改变模型能力，但必须验证数值误差。
- **C 类：架构优化**，需要训练和消融，不能预先承诺无损。

| 技术 | 来源 | 训练加速 | 推理加速 | 显存降低 | 风险 | 推荐 |
|---|---|---|---|---|---|---|
| 冻结模块离线特征缓存 | LLM/Speech | 很高 | 高 | 高 | A | ★★★★★ |
| 音色参数预编译 | Prefix Cache / Hypernetwork | 中 | 高 | 中 | A | ★★★★★ |
| 乐谱编码缓存 | KV Cache 思想 | 低 | 很高，编辑时 | 中 | A | ★★★★★ |
| 增量局部重新渲染 | Prefix Cache | 无 | 极高，编辑时 | 可变 | A/C | ★★★★★ |
| 算子融合 | LLM Kernel 优化 | 高 | 高 | 中 | A/B | ★★★★★ |
| 静态 Shape + CUDA Graph | LLM Serving | 高 | 高 | 可变 | A/B | ★★★★★ |
| 音频有效帧打包 | Sequence Packing | 高 | 中 | 高 | A | ★★★★★ |
| 输入低频、输出高频 | 多尺度网络 | 很高 | 很高 | 高 | C | ★★★★★ |
| 非对称层维度 | Bottleneck | 高 | 高 | 高 | C | ★★★★★ |
| 直接预测 VAE latent | 蒸馏/表示压缩 | 中 | 潜在很高 | 高 | C | ★★★★★ |
| 事件驱动动态计算 | Adaptive Compute | 高 | 高 | 中 | C | ★★★★★ |
| LoRA/低秩音色条件 | PEFT | 高，适配时 | 中 | 高 | C | ★★★★★ |
| FlashAttention/SDPA | LLM | 低至中 | 低至中 | 中 | B | ★★★★ |
| 稀疏局部注意力 | Long-context LLM | 低至中 | 中 | 中 | C | ★★★ |
| GQA/MQA | LLM KV 压缩 | 低 | 低 | 低 | C | ★★ |
| MoE | LLM | 不确定 | 不确定 | 低 | C | ★★ |
| INT8 | LLM 量化 | 低 | 视硬件而定 | 高 | B/C | ★★★★ |
| INT4 | LLM 量化 | 低 | 不确定 | 很高 | 较高 | ★★ |
| Mamba/SSM | 长序列建模 | 不确定 | 不确定 | 中 | C | ★★ |
| 投机解码 | LLM | 无 | 不适用 | 无 | — | 不需要 |

其中最值得你重点研究的，我认为是这六个：

1. **音素级重计算，帧级轻计算。**
2. **静态音色编译。**
3. **分层缓存与增量渲染。**
4. **直接预测 VAE 后验隐变量。**
5. **乐谱事件驱动的稀疏计算。**
6. **训练时富模型，部署时单路径轻模型。**

---

# 二、先判断瓶颈：你很可能根本不需要优先优化 Attention

你的架构：

```text
ScoreEncoder
    4 × Transformer，192 dim

AcousticDecoder
    6 × ResBlock，192 dim
    3 × F0 ResBlock，192 dim

VAE-SiFiGAN
    16 × WaveNet PosteriorEncoder
    Source Generator
    Filter Generator
```

LLM 中被研究最多的 Attention，不一定是你这里最贵的部分。

## 2.1 时间分辨率决定计算规模

假设一段 10 秒歌声：

| 表示层级 | 序列长度 |
|---|---:|
| 乐句 | 1–4 |
| 音符 | 20–100，示例 |
| 音素 | 80–200，示例 |
| 50 Hz | 500 |
| 100 Hz | 1000 |
| 200 Hz | 2000 |
| 24 kHz 波形 | 240000 |

以 120 个音素为例，Transformer Attention 矩阵：

$$
120^2=14400
$$

而 200 Hz 上如果使用全局 Attention：

$$
2000^2=4000000
$$

两者相差近 278 倍。

但你的 Transformer 本来就主要运行在音素级。

这已经相当于天然做了 Token Compression。

真正密集的计算可能出现在：

- 200 Hz 的宽通道卷积；
- WaveNet PosteriorEncoder；
- 大量高采样率卷积；
- SiFiGAN 的 F0 自适应采样；
- 数据搬运；
- 小算子调用；
- 重复插值和张量变换。

### 粗略计算一下

假设一个标准 1D 卷积：

```text
Cin = 192
Cout = 192
kernel = 5
T = 200 每秒
```

MAC 数量：

$$
200\times192\times192\times5
=36.86M
$$

如果九个残差块，每块两层这样的卷积：

$$
36.86M\times18
=663.55M\ MAC/s
$$

还没算声码器。

这只是依据示例卷积配置计算的理论值，不是你仓库的实际统计。

因此，如果花很大力气优化音素 Transformer，而它只占总耗时的 5%，即便把它加速十倍，端到端也仅有：

$$
S=\frac{1}{0.95+0.05/10}
\approx1.047
$$

约 4.7% 加速。

**先 Profile，后改架构。**

建议建立一个专门的：

```text
scripts/bench_runtime.py
```

输出：

```text
score_encoder_ms
timing_expand_ms
acoustic_trunk_ms
f0_branch_ms
speaker_condition_ms
control_render_ms
vae_posterior_ms
source_generator_ms
filter_generator_ms
f0_preparation_ms
post_dsp_ms
cpu_gpu_sync_ms

peak_vram_mb
rtf
p50_ms
p95_ms
p99_ms
```

分别测试：

```text
B=1：0.25 / 1 / 5 / 15 / 60 秒
B=8：2 / 4 / 8 秒
单音符编辑
单旋钮修改
整句换歌手
Few-shot
完整训练 step
```

PyTorch Profiler 可以直接分析 CPU、GPU、算子耗时、形状和显存，并定位编译图断裂。([docs.pytorch.org](https://docs.pytorch.org/docs/stable/profiler.html?utm_source=openai))

---

# 三、最值得搬运的 LLM 技术之一：KV Cache 思想

## 3.1 原版 KV Cache 并不适合直接照搬

LLM：

```text
第 1 token → KV
第 2 token → 复用前面 KV
第 3 token → 复用前面 KV
```

主要是因为它是自回归模型。

而你的模型：

```text
完整乐谱 → 一次并行前向 → 完整声学输出
```

没有逐 token 解码。

因此标准 KV Cache、GQA、MQA 对你的首次整句生成帮助有限。这些技术本身主要解决自回归 Transformer 增量解码时反复读取和保存 K/V 的问题。([arxiv.org](https://arxiv.org/abs/2405.12981?utm_source=openai))

但是，**Prefix Caching 背后的中间表示复用思想，非常适合歌声编辑器。**

---

## 3.2 建议建立一个六级缓存系统

```text
L0  Singer Cache
    参考音频 → 音色身份、音色原型

L1  Score Cache
    歌词、音素、音符 → 音素语义特征

L2  Timing Cache
    时长、边界 → 展开索引、位置编码

L3  Acoustic Cache
    内容、音色条件 → 声学隐藏层

L4  Mel / Latent Cache
    最终声学特征、VAE 后验均值

L5  Waveform Cache
    输出波形
```

用户修改不同参数时，只让依赖这些参数的节点失效。

| 用户操作 | 需要重新计算 |
|---|---|
| 调整最终 Gain | 仅波形 DSP |
| 调整最终 EQ | 仅波形 DSP |
| 调整 mel 亮度 | mel 控制 + Posterior + 声码器 |
| 调整气声激励 | 声码器相关分支 |
| 调整颤音 | F0 相关声学分支 + 声码器 |
| 调整 tension | 依赖 tension 的声学层及下游 |
| 更换歌手 | 音色相关声学层及下游 |
| 修改一个辅音 | 相关上下文及下游 |
| 改变音素时长 | 时间轴及受影响区域 |
| 改变歌词 | 相关乐谱上下文及下游 |
| 未修改再次播放 | 直接读取波形 |

这里需要按照真实计算图建立依赖关系。

例如你现在的 ScoreEncoder 也接收 MIDI，那么修改 MIDI 时不能无条件复用旧的 ScoreEncoder 输出。可以通过后面提到的条件分离改进这个问题。

---

## 3.3 缓存的实际存储成本很低

假设完整歌曲长度 5 分钟：

$$
300\times200=60000\text{ 帧}
$$

fp16：

| 缓存 | 存储 |
|---|---:|
| 200 Hz × 192 dim hidden | 23.04 MB |
| 200 Hz × 128 dim hidden | 15.36 MB |
| 200 Hz × 80 mel | 9.60 MB |
| 200 Hz × 30 latent | 3.60 MB |
| 24 kHz mono fp32 wav | 28.80 MB |

即使每首歌保留若干关键缓存，也没有必要达到很夸张的内存占用。

如果是桌面编辑器，完全可以：

```text
磁盘缓存：工程文件、音色、完整 mel、wav
CPU 内存：当前歌曲关键隐藏层
GPU 显存：当前正在编辑的乐句
```

和 LLM 一样做分级缓存，但这里缓存的单位不是 token，而是乐句、时间区间和渲染阶段。

---

# 四、增量渲染：可能是编辑场景下收益最大的技术

这是我特别推荐你优先做的。

因为你的目标不是批量合成一堆歌曲，而是类似 VOCALOID 的可编辑乐器。

假设用户修改：

```text
一首 180 秒歌曲中的一个 200 ms 音符。
```

如果每次都重新生成整首歌：

```text
180 秒重新处理
```

如果只需要重新生成它及前后上下文：

```text
200 ms 编辑
+ 500 ms 左上下文
+ 500 ms 右上下文
= 1.2 秒
```

理论工作量比例：

$$
180/1.2=150
$$

这里不是承诺实际获得 150 倍延迟加速，而是说明可避免的计算量有多大。

## 4.1 实现方式：Dirty Range Propagation

每个模块明确声明：

```python
class Dependency:
    left_context: int
    right_context: int
    input_dependencies: set[str]
    global_context: bool
```

当用户修改：

```python
dirty = Interval(start=2.15, end=2.35)
```

逐层传播：

```text
ScoreEncoder       → 受影响的音素上下文
Timing             → 受影响帧区间
AcousticDecoder    → 扩展卷积感受野
VAE Posterior      → 扩展感受野
SiFiGAN            → 扩展波形上下文
DSP                → 扩展滤波器状态
```

对于卷积：

$$
R=1+\sum_l(k_l-1)d_l
$$

这是步长均为 1 时的感受野公式；对于上采样网络要按实际步长逐层换算。

举例：

```text
kernel = 5
dilation = [1, 2, 4, 1, 2, 4]
```

单层卷积序列：

$$
R=1+4\times14=57
$$

200 Hz 下约 285 ms。

如果每块包含两层相同卷积，感受野就需要重新计算，不能沿用这个值。

---

## 4.2 需要特别注意四种破坏局部性的操作

### ① 全局双向 Attention

一个音素改变，可能改变整句所有隐藏层。

解决：

- 以乐句为单位缓存；
- 或训练局部双向 Attention；
- 或明确限定局部上下文。

不能直接用旧 KV 替换而声称数学等价。

### ② 跨时间归一化

例如计算整句均值、方差的归一化。

一个局部修改可能影响全句。

尽量使用：

- 每帧通道归一化；
- 固定统计量；
- 部署期固定的 BN。

### ③ 连续 F0 插值

修改一侧有声节点，可能改变整个相邻清音段的插值。

脏区间必须覆盖这条插值依赖。

### ④ 正弦相位累积

$$
\phi_t=\sum_{k\leq t}2\pi f_k/f_s
$$

改变前面的 F0，会影响后续相位。

所以需要区分：

- 严格整句等价模式；
- 局部编辑一致性模式。

可以在明确的乐句静音边界重置相位，或者设计分段相位锚点，但这些属于新的渲染契约，必须重新验收，不是可以随便声明无损的优化。

---

# 五、静态音色编译：比 KV Cache 更适合你的 Zero-shot 系统

这是我认为非常具有潜力，而且实现难度低的部分。

你现在的音色条件：

```text
256 dim singer embedding
    ↓
Projection
    ↓
FiLM
    ↓
多个 Decoder Block
```

如果同一个歌手唱一首歌，这个 embedding 在数万帧里没有变化。

为什么要一直重新计算？

## 5.1 音色加载时提前计算所有静态 FiLM 参数

普通：

$$
\gamma_l,\beta_l=G_l(e_s)
$$

$$
h'_l=\gamma_lh_l+\beta_l
$$

改为：

```text
加载歌手：
    计算全部 gamma / beta
    缓存

歌曲渲染：
    直接使用已缓存的 gamma / beta
```

```python
@dataclass
class CompiledSinger:
    embedding: Tensor
    film_gamma: tuple[Tensor, ...]
    film_beta: tuple[Tensor, ...]
    timbre_prototypes: Tensor
    register_table: Tensor
    adapter_weights: dict
```

如果你当前已经在 `[B,D]` 上计算 FiLM 再广播，那么单次渲染节省有限，但反复编辑和分块调用仍然可以受益。

如果目前错误地先扩展到 `[B,T,D]` 再做静态音色投影，那么应当立即修改。

---

## 5.2 更进一步：把静态 FiLM 折叠进卷积权重

假设：

$$
y=Wx+b
$$

$$
y'=\gamma\odot y+\beta
$$

则：

$$
W'=\mathrm{diag}(\gamma)W
$$

$$
b'=\gamma\odot b+\beta
$$

于是：

$$
y'=W'x+b'
$$

即：

```text
原始：
Conv → Mul → Add

编译：
Speaker-specific Conv
```

这在数学上可以完全等价。

适用于：

- 静态歌手 FiLM；
- 推理期固定的全局风格；
- 某些可合并的线性 Adapter；
- Conv 后紧接的 BN。

PyTorch 也提供了评估模式下将卷积与 BatchNorm 合并的正式实现。([docs.pytorch.org](https://docs.pytorch.org/docs/main/generated/torch.nn.utils.fuse_conv_bn_eval.html?utm_source=openai))

注意不能跨越：

- 非线性激活；
- 动态 F0 条件；
- 随时间变化的 style；
- 依赖输入的归一化；
- 不满足线性合并条件的残差结构。

这一点很适合你的「可加载神经声库」理念。

---

## 5.3 音色原型也可以预编译成查找表

上轮我建议了音素条件音色原型。

现在可以进一步优化：

```text
12 类音素
× 3 个音区
× 128 dim 音色条件
```

导入音色时直接生成：

```python
timbre_table[phoneme_group, register, channel]
```

部署期间：

```python
timbre = timbre_table[phone_group, register]
```

再根据连续音高进行相邻音区插值。

这样：

```text
原来：
200 Hz × 每帧深层 MLP

现在：
一次预计算 + Lookup + 插值
```

如果原型生成网络还依赖实时输入，则只预计算其中与歌手、音素类别、固定音区有关的部分。

这是非常适合该项目的**静态条件计算消除**。

---

# 六、输入输出不同参数：强烈推荐非对称架构

你提到输入输出使用不同参数，这在你的系统中非常有意义。

但我不会照搬 LLM 的词嵌入与输出层权重共享。

因为你的输入是音素，输出是连续 mel；两者没有天然适合共享的词表矩阵。

我建议借鉴的是：

> **在低时间分辨率处使用高容量模型，在高时间分辨率处使用低容量模型。**

## 6.1 当前架构最大的问题

如果全面使用：

```text
192 dim × 200 Hz × 大量卷积
```

意味着一个已经持续 500 ms 的 `/a/` 元音，和一个音素身份频繁变化的 20 ms 快速辅音，获得几乎相同的密集计算预算。

这显然存在冗余。

## 6.2 推荐架构

```text
                       Score
                         │
                         ▼
           Heavy Phoneme Encoder
               192~256 dim
               3~4 Layers
               音素级运行
                         │
           ┌─────────────┴────────────┐
           ▼                          ▼
    Context Trunk                Event / F0
      50 Hz                        200 Hz
      128 dim                      64 dim
      4~6 Blocks                   2~3 Blocks
           │                          │
           └─────────────┬────────────┘
                         ▼
                 200 Hz Fusion
                   96~128 dim
                    2 Blocks
                         │
                         ▼
                    Mel / Latent
```

最重要的是：

**200 Hz 的音素身份、边界距离、F0、清浊、瞬态和控制条件必须始终直达高速分支。**

不能让它们先经过 50 Hz 压缩再尝试恢复。

因此这不是退回旧版的 50 Hz 主干。

是：

```text
低频负责容量
高频负责精度
```

---

## 6.3 理论计算量差异很大

假设卷积计算量近似：

$$
C\propto T D^2
$$

原主干：

$$
200\times192^2
$$

改成 50 Hz、128 dim：

$$
50\times128^2
$$

比例：

$$
\frac{50\times128^2}{200\times192^2}
=\frac19
$$

也就是说，在相同块数和卷积核配置下，该部分理论 MAC 降为约九分之一。

当然仍要加回新的高速支路。

以相同卷积类型、相同每块层数为简化假设：

| 模块 | Hz | Dim | Blocks | 相对计算量 |
|---|---:|---:|---:|---:|
| 原主干 | 200 | 192 | 9 | 100% |
| 新低频主干 | 50 | 128 | 6 | 7.4% |
| 新高速支路 | 200 | 64 | 3 | 3.7% |
| 新融合层 | 200 | 128 | 2 | 9.9% |
| 新结构合计 | — | — | — | 约 21% |

即示例卷积部分的理论 MAC 可以降到约五分之一。

这不包含声码器、投影、访存和算子开销，也不是实测加速倍数。

### 为什么我认为它特别有潜力？

因为你可以将更多模型容量放在音素级：

```text
192 → 256 dim
4 层 Transformer
```

加强：

- 日语上下文；
- 连音；
- 音素关系；
- 歌词解释；
- 风格；
- 特殊音素。

同时大幅降低帧级计算。

有机会在降低运行成本的情况下，反而提升咬字和上下文质量。

---

# 七、比稀疏注意力更合适的方案：事件驱动稀疏计算

这是我最希望你进行研究的一项架构创新。

LLM 使用稀疏 Attention，是因为不是每个 token 都需要与所有其他 token 建立联系。

而你的歌声模型还有更进一步的信息：

**不是每一帧都需要同样复杂的计算。**

## 7.1 发音状态天然存在不同复杂度

| 状态 | 所需计算 |
|---|---|
| 长时间静音中心 | 极低 |
| 持续稳定元音 | 低 |
| 稳态鼻音 | 低至中 |
| 持续颤音 | 明确曲线 + 低至中 |
| 元音过渡 | 中 |
| 换气 | 中 |
| 极短辅音 | 高 |
| 爆破释放 | 很高 |
| 促音闭塞边界 | 高 |
| 快速音高跳转 | 高 |
| 快速控制变化 | 高 |

因此可以建立两个计算分支：

```text
Base Renderer
    所有帧运行
    轻量、连续、稳定

Detail Renderer
    仅在需要细节的位置运行
    较重、局部、高精度
```

$$
M_t=M_t^{base}+g_tR_t^{detail}
$$

其中：

$$
g_t\in[0,1]
$$

由明确的乐谱和事件判断。

---

## 7.2 不建议使用学习式 Router

LLM 的 MoE 使用学习式 Router 决定专家。

但你的项目已经知道哪里重要。

使用：

```python
detail_needed = (
    near_phoneme_boundary
    | short_phoneme
    | consonant_release
    | fricative_transition
    | large_pitch_change
    | rapid_control_change
    | breath_event
)
```

再根据 Detail Renderer 的感受野扩张这些区间。

这比让一个学习式门控猜测哪里值得计算更可靠。

特别是你最关注的极短快歌：

```text
普通长音：
    大部分时间走廉价分支

极短快歌：
    自动启用完整细节计算
```

即：

> **允许快歌更贵，但不能为了平均速度而降低快歌表现。**

这与项目目标完全一致。

---

## 7.3 实现时要注意一个严重陷阱

下面这种写法不会真正加速：

```python
detail = expensive_network(x)
output = base + mask * detail
```

因为重计算已经完成。

正确思路是：

```text
找出需要计算的连续区间
        ↓
按固定长度分块
        ↓
增加上下文 halo
        ↓
将需要的块压成一个 batch
        ↓
只运行这些块
        ↓
裁掉 halo
        ↓
scatter 回完整时间轴
```

可以借鉴 LLM 的 Block Sparse 计算。

例如：

```text
block_size = 16 frames = 80 ms
```

每块有一个 active 标志。

如果某首极快歌曲所有块都 active，则正常退化为完整网络。

同时必须记录：

```text
active_ratio
effective_active_ratio_after_halo
sparse_dispatch_overhead
```

如果加上上下文后超过 70%–80% 的块都需要计算，通常就值得直接测试密集路径是否更快。

这个功能属于架构候选，不是现有权重下可以无损删帧的技巧。需要训练阶段引入同样的稀疏机制，并验证与密集教师的差异。

---

# 八、一个可能带来巨大收益的方向：直接预测 VAE-SiFiGAN latent

这是结合你现有系统后，我认为最值得做的一个架构实验。

你目前：

```text
AcousticDecoder hidden
        ↓
80 dim normalized mel
        ↓
反归一化
        ↓
80 dim dB mel
        ↓
再归一化
        ↓
16 层 WaveNet PosteriorEncoder
        ↓
30 dim latent
        ↓
SiFiGAN Decoder
```

上游公开的 VAE-SiFiGAN 接口确实使用 80 维 dB mel 和连续 F0，并提供预训练模型。([github.com](https://github.com/zodiac-18/VAE-SiFiGAN))

但是，你的声学模型自己已经是一个神经网络。

为什么不让它额外学习：

```text
乐谱条件 → 30 dim posterior mean
```

直接跳过 PosteriorEncoder？

## 8.1 类似 LLM 的中间表示蒸馏

训练时离线：

```text
GT mel
   ↓
Frozen PosteriorEncoder
   ↓
GT posterior mean z
   ↓
缓存
```

正常训练：

```text
Score + F0 + Singer + Controls
              ↓
      Acoustic Renderer
        ┌─────┴─────┐
        ▼           ▼
     Mel Head    Latent Head
     80 dim       30 dim
```

部署：

```text
Score
   ↓
Acoustic Renderer
   ↓
30 dim latent
   ↓
Frozen SiFiGAN Decoder
   ↓
Waveform
```

这样理论上移除：

- 80→30 的完整 PosteriorEncoder 前向；
- 中间重复特征处理；
- 部分显存；
- 部分声码器前向延迟。

但最终收益要看 PosteriorEncoder 在总耗时中的实际占比。

---

## 8.2 损失设计

$$
z^*=E_{\mathrm{post}}(M_{\mathrm{GT}})
$$

$$
L=
L_{\mathrm{mel}}
+\lambda_zL_{\mathrm{latent}}
+\lambda_\Delta L_{\Delta z}
$$

其中：

$$
L_{\mathrm{latent}}
=
\frac{1}{TD}
\sum_{t,k}
\left|
\frac{\hat z_{t,k}-z^*_{t,k}}
{\sigma_{z,k}+\epsilon}
\right|
$$

另外可以在训练后期加入少量：

$$
L_{\mathrm{consistency}}=
\left|
\hat z-E_{\mathrm{post}}(\hat M)
\right|
$$

防止两个输出域产生完全不同的语义。

必要时少量通过冻结的 SiFiGAN Decoder 回传声学和身份损失。

---

## 8.3 离线 latent 缓存非常便宜

15 h：

$$
15\times3600\times200\times30\times2
=648\text{ MB}
$$

800 h：

$$
800\times3600\times200\times30\times2
=34.56\text{ GB}
$$

这是 fp16 的主体存储计算。

因此即使最终不用直接预测 latent，预先做小规模实验也很便宜。

---

## 8.4 这个方案最大的缺陷：可能破坏现有 mel 控制

你现在的：

- brightness；
- formant；
- 部分 energy；
- 其他依赖 mel 的 DSP；

都作用在 mel 域。

直接跳到 latent 就绕开了这些控制。

因此必须保留双路径。

### 路径一：Reference

```text
mel → DSP → PosteriorEncoder → Generator
```

### 路径二：Fast

```text
latent → Generator
```

如果用户开启需要 mel DSP 的参数，则回退 Reference 路径。

或者再研究：

$$
\Delta z=
E_{\mathrm{post}}(DSP(M,u))
-E_{\mathrm{post}}(M)
$$

训练一个轻量控制 Adapter 预测 latent 修正。

但不能直接假设 latent 平移等于共振峰平移，或者 latent 增益等于波形增益。

### 我的建议

将此方案作为实验性优化分支，不要替换现在已经建立的 80 mel 主契约。

如果经实测：

- Fast 与 Reference 基础音色相同；
- F0 性能不下降；
- 极短音素不下降；
- Zero-shot 保持；
- 显著加速；

再考虑升级为默认部署路径。

---

# 九、在完全不改模型结构的情况下，先消灭重复计算

这一部分是你现在就可以实施的。

## 9.1 移除重复归一化

当前：

$$
M=f\odot s+\mu
$$

声码器再：

$$
M'=\frac{M-\mu}{s}
$$

数学上：

$$
M'=f
$$

因此当没有 mel DSP 或其他需要 dB 域的处理时，可以直接：

```python
mel_norm = acoustic_decoder.forward_normalized(...)

z = posterior_encoder(mel_norm)

wav = generator(z, f0)
```

保留对外的：

```python
forward_db()
```

以确保特征契约不变。

还可以把 dB 加性参数转换到归一化域。

例如：

$$
M'=M+g
$$

则：

$$
f'=f+\frac{g}{s}
$$

brightness 同理：

$$
f'_k=f_k+\frac{r_k}{s_k}
$$

这样不需要来回反归一化。

注意 formant 插值不能简单地对归一化 mel 做相同的 bin 插值，因为不同频带有不同的均值和标准差。

这一优化属于数学等价，但 fp32 舍入顺序变化可能导致非逐位一致，需要数值门验证。

---

## 9.2 推理时只计算 Posterior Mean

既然推理使用：

$$
z=\mu_z
$$

那么应该检查：

```text
logs head 是否仍计算？
exp(logs) 是否仍计算？
epsilon 是否仍创建？
KL 中间量是否仍创建？
```

如果输出层是：

```python
stats = conv(h)  # 60 dim
mu, logs = stats.chunk(2, dim=1)
```

在确认输出排列及权重结构之后，部署可以导出仅包含 μ 的 30 维投影。

```python
mu = conv_mu(h)
```

这不能省掉前面的 16 层 WaveNet，但能删掉不需要的尾部计算。

同样移除：

- duration 辅助头；
- boundary 辅助头；
- 训练用不确定度头；
- GRL；
- Teacher 分支；
- 训练用判别器；
- SSL 入口；
- 只用于监督的预测头。

训练仓库和部署模型不必拥有相同的参数集合。

只需要必要的推理计算相同。

---

## 9.3 避免实际物化大规模重复张量

特别检查：

```python
spk.repeat(1, T, 1)
```

优先改为广播：

```python
spk[:, None, :]
```

或者：

```python
spk[:, None, :].expand(-1, T, -1)
```

但要检查后续是否又调用 `contiguous()` 导致实际分配。

还要重点排查：

```text
200 Hz → 24 kHz repeat_interleave
多层分别计算相同连续 F0
每个分支分别计算 pitch embedding
反复 transpose().contiguous()
频繁 cat 后接 1×1 Conv
```

例如你的声码器中：

$$
d_l=\frac{f_s}{df_l\cdot cf0}
$$

可以先计算：

$$
q=\frac{f_s}{cf0}
$$

再按层：

$$
d_l=q/df_l
$$

全无声例外单独处理，并保留 F0 自适应索引所需的数值精度。

对于插值后马上被采样的张量，如果 Profile 证明是瓶颈，可以进一步研究融合插值和索引读取，避免完整创建多份高采样率中间张量。

---

# 十、训练加速最值得借鉴的 LLM 思路：冻结前缀缓存

## 10.1 Frozen 不等于 Free

你现在可能有这样的训练：

```text
冻结基础声学模型
训练 Timbre Adapter
```

每一步：

```text
ScoreEncoder forward
BaseDecoder forward
TimbreAdapter forward
Loss
Backward
```

虽然前面的参数冻结了，但前向照样要算。

如果这些内容不会变化，完全可以离线缓存：

```text
ScoreEncoder → cached hidden
BaseDecoder prefix → cached hidden
Teacher output → cached targets
```

训练：

```text
Cached hidden
      ↓
Timbre Adapter
      ↓
Output layers
      ↓
Loss
```

这就是适配训练版的 Prefix Caching。

非常适合你的：

- 15 h 声学模型完成后的 Zero-shot 训练；
- 3 h 多歌手音色训练；
- tension 控制训练；
- Few-shot；
- 风格适配；
- 小型教师蒸馏。

---

## 10.2 要重新考虑音色注入的位置

如果每一个 Decoder Block 都从第一层开始接收歌手条件，那么换歌手就必须重新运行整个网络。

可以改成：

```text
Shared Content Backbone
       │
       │  这些层与歌手无关，可以缓存
       ▼
Articulation Features
       │
       ▼
Speaker-conditioned Tail
       │
       ▼
Final Mel / Latent
```

例如：

```text
6 个主干 Block
    前 3~4 个：内容、发音、音素位置
    后 2~3 个：音色、声道
3 个高速 Block
    F0、清浊、瞬态及音色细节
```

优点：

- 换歌手不重算所有声学层；
- Few-shot 可以缓存前缀；
- 内容与音色更容易分离；
- 音色模型更难改变时长；
- 音色适配更便宜。

缺点：

过晚注入音色可能损失歌手特有发音方式。

建议消融：

```text
Speaker injection:
    all blocks
    last 2/3
    last 1/2
    last 1/3
```

寻找满足 Zero-shot COS 和咬字约束的最晚注入位置。

---

## 10.3 3 h 音色训练缓存需要多少？

假设缓存：

```text
3 h
200 Hz
128 dim
fp16
```

$$
3\times3600\times200\times128\times2
=552.96\text{ MB}
$$

非常小。

即使整个基础歌声模型训练相对昂贵，你之后仍然可以非常便宜地尝试：

- 不同音色 Adapter；
- 不同 LoRA rank；
- 不同原型条件；
- 不同风格设计；
- 不同 Few-shot 策略。

注意缓存只对真正冻结、推理模式、输入及增强条件固定的前缀有效；随机增强、Dropout、BN 状态变化、前缀前的可训练条件变化，都必须使缓存失效。

---

# 十一、LoRA：应该用，但不是越多越好

LoRA 的核心优势是：

$$
W'=W+BA
$$

适配时只更新低秩矩阵，部署时固定的 LoRA 可以合并回原权重，因此不必增加额外推理层。([arxiv.org](https://arxiv.org/abs/2106.09685?utm_source=openai))

对于你：

## 最适合使用 LoRA 的位置

```text
音色 Projection
Decoder 后半段 1×1 Conv
FFN Linear
Timbre basis
Style-conditioned projection
```

## 不优先使用的位置

```text
确定性 F0 编译器
时长分配器
音素 ID 表
边界事件头
声码器 F0 自适应采样
全部层的统一低秩适配
```

举例：

一个：

$$
192\times192
$$

线性层，参数：

$$
36864
$$

Rank 4：

$$
192\times4+4\times192=1536
$$

约为原参数的 4.17%。

Rank 8：

$$
3072
$$

约为 8.33%。

### 但是要特别注意

LoRA 减少的是：

- 可训练参数；
- 梯度存储；
- 优化器状态；
- 音色包大小。

不意味着整个网络计算量同样降到 4%。

如果使用跨全模型 LoRA，仍然可能需要完整主干的前向和输入梯度传播。

因此我认为最省资源的是：

> **冻结可缓存前缀 + 最后少量层 LoRA。**

而不是全网络 QLoRA。

---

# 十二、LLM 的 Sequence Packing：非常适合你的训练

你虽然已经使用：

```text
bucket_by_length
valid_len
masked loss
```

但是需要明确：

**Loss Mask 不会阻止卷积处理 Padding。**

例如一个 batch：

```text
样本 A：8 秒
样本 B：6 秒
样本 C：3 秒
样本 D：1 秒
```

普通 padding：

$$
8\times4=32s
$$

有效音频：

$$
8+6+3+1=18s
$$

有效比例：

$$
18/32=56.25\%
$$

43.75% 对应填充位置，仍可能消耗声学前向计算。

---

## 12.1 第一优先：固定有效帧预算

不要只用固定：

```yaml
batch_size: 16
```

建议：

```yaml
batch:
  max_valid_frames: 12800
  max_phonemes: 2048
  max_samples: 64
  bucket_by_length: true
```

12800 帧对应：

$$
12800/200=64s
$$

根据长度自动改变 batch size。

---

## 12.2 第二优先：固定长度训练裁剪

例如：

```text
2.56 秒 = 512 帧
5.12 秒 = 1024 帧
10.24 秒 = 2048 帧
```

好处：

- 固定计算图；
- 更少 Padding；
- 更适合 CUDA Graph；
- 更容易控制显存；
- 更方便数据预取。

但不能简单裁掉两边，否则模型容易学到没有真实上下文的边界。

建议：

```text
[左上下文][有效监督区][右上下文]
```

损失只计算有效监督区。

对被切开的音素保留原始持续时长、起止位置和音素内部位置，不要把裁剪点伪装成音素起点。

---

## 12.3 直接拼多个样本时必须隔离卷积

LLM 的 Packing 一般通过 block mask 隔离不同文本。

卷积网络则需要额外处理：

```text
样本 A | 样本 B
```

如果直接拼接，卷积会跨越样本边界，导致：

- 不同歌手串扰；
- 人工音素过渡；
- 虚假边界；
- 其他样本的声学信息泄漏。

必须通过足够的保护区、按段卷积或显式边界掩码保证隔离。

对于你的模型，我更推荐先做固定长度裁剪和高质量分桶，只有 Padding 浪费仍然很高时再实现真正的跨样本 Packing。

---

# 十三、FlashAttention、稀疏 Attention、GQA 是否值得采用？

## 13.1 FlashAttention：采用，但不投入大量开发

FlashAttention 是一种通过减少显存读写实现精确 Attention 加速的方法，并不需要改为近似注意力。([arxiv.org](https://arxiv.org/abs/2205.14135?utm_source=openai))

建议先使用 PyTorch SDPA：

```python
y = F.scaled_dot_product_attention(
    q, k, v,
    attn_mask=mask,
    dropout_p=self.dropout if self.training else 0.0,
    is_causal=False,
)
```

让框架根据硬件、dtype 和 mask 情况选择后端。

你的音素级序列很短，因此不要预期它会显著改变整体 RTF。

尤其不要为了使用某个 FlashAttention kernel 强行增加模型维度。

---

## 13.2 稀疏局部 Attention：意义主要是保证编辑局部性

你的系统可能比起速度，更需要这一点。

例如：

```text
每个音素只关注：
前 8 个音素
后 8 个音素
本乐句条件
局部音符关系
```

这将：

- 限制修改传播；
- 提高缓存可用性；
- 支持长歌曲切块；
- 减少远端歌词影响；
- 有利于低延迟预览。

但是，四层局部 Attention 的有效上下文会逐层扩大，不能认为窗口 8 就只影响 8 个音素。

另外，使用普通 dense Attention 加一个稀疏 mask，不代表计算就会变稀疏。

如果序列很短，稀疏 kernel 的调度成本甚至可能更大。

我的建议：

```text
先保留音素级全局 Attention。
按乐句缓存。
需要更细粒度增量编辑时，再改局部 Attention。
```

---

## 13.3 GQA/MQA：暂时不值得

你只有：

```text
4 heads
4 层
192 dim
音素级序列
```

K/V 缓存并不是主要内存占用。

不值得优先研究：

- GQA；
- MLA；
- 跨层 KV 共享；
- KV Cache 量化；
- PagedAttention 专用分页机制。

这些技术在大型自回归模型中的强收益，无法直接迁移到你的 NAR 系统。

---

# 十四、MoE：不要做传统 MoE，做静态音色专家基

传统 MoE：

```text
Token
  ↓
Router
  ↓
Top-k Experts
  ↓
Gather
  ↓
Combine
```

对你当前的小模型而言，很可能得不偿失。

因为：

- 每一个专家太小；
- 每个 batch 的 token 不多；
- 稀疏路由开销明显；
- 专家负载不平衡；
- 动态 Shape 不利于编译；
- 容易发生时间方向的专家切换。

但是，可以采用一个更适合歌手音色的变体。

## 14.1 Singer-Compiled Mixture of Bases

假设：

$$
W_s=W_0+\sum_{k=1}^{K}\alpha_k(e_s)B_k
$$

其中：

- $$W_0$$：共享基础参数；
- $$B_k$$：音色变化基；
- $$\alpha_k$$：参考歌手预测的组合系数。

导入音色时：

```text
Speaker Embedding
       ↓
预测 8~32 个系数
       ↓
合并音色基
       ↓
得到当前歌手专用权重
```

渲染：

```text
普通单个网络
```

不需要逐帧 Router。

还可以令：

$$
B_k=U_kV_k
$$

使用低秩表示。

这种方式可以看成：

- Hypernetwork；
- 音色基展开；
- 可编译的条件低秩 Adapter；

的结合。

### 有什么优势？

- 可以拥有较多音色参数容量；
- 一次只使用一套合并权重；
- 推理不需要重复运行多个专家；
- 可以直接做音色插值；
- Few-shot 只优化几十个系数也可以作为初级适配。

注意：

如果条件系数依赖音高、当前音素、动态表现力，则不能全部提前合并。应把全局音色和局部动态音色分开。

这个方案尤其适合你 15 h + 3 h 多歌手的路线，可以作为普通 FiLM 的对照实验。

---

# 十五、算子融合、编译、CUDA Graph：第一批应该立刻应用

PyTorch 编译器支持通过算子融合、减少中间读写、降低 Python 调度等方式改善运行性能。`reduce-overhead` 模式也可以在满足条件时使用 CUDA Graph，但可能增加额外工作区显存，并非所有模型都适用。([docs.pytorch.org](https://docs.pytorch.org/docs/stable/generated/torch.compile.html?utm_source=openai))

## 15.1 推荐先分别编译子模块

不要一上来：

```python
system = torch.compile(system)
```

因为你有：

- 音素可变长度；
- 音符展开；
- 条件分支；
- F0 自适应索引；
- DSP；
- 缓存；
- 统计量检查。

这些可能导致大量 graph break。

建议：

```python
acoustic_core = torch.compile(
    acoustic_core,
    mode="default",
)

posterior = torch.compile(
    posterior,
    mode="reduce-overhead",
)

generator = torch.compile(
    generator,
    mode="reduce-overhead",
)
```

按子模块测试。

对固定部署 Shape 再比较：

```text
default
reduce-overhead
max-autotune
eager
```

编译不是必然更快，尤其是短任务和大量可变长度输入。不同 Shape 的重编译和冷启动时间需要单独计入。([docs.pytorch.org](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.reducing_compile_time.html?utm_source=openai))

---

## 15.2 建立固定帧数的推理池

```text
64 frames    320 ms
128 frames   640 ms
256 frames   1.28 s
512 frames   2.56 s
1024 frames  5.12 s
2048 frames  10.24 s
```

不同长度的渲染请求进入最接近的 Shape 桶。

但是：

- 要正确处理上下文；
- 避免 padding 改变 F0 插值；
- 避免 padding 干扰卷积；
- 要与原始长度直接推理做数值对照。

如果输入变化非常大，应该比较动态 Shape 与固定 Shape 桶的实际收益，而不是无限增加编译版本。

---

## 15.3 常见无损部署优化

```python
model.eval()

with torch.inference_mode():
    output = model(inputs)
```

`inference_mode()` 比一般的关闭梯度模式进一步减少视图和版本追踪开销，但仍然需要显式调用 `.eval()`。([docs.pytorch.org](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html?utm_source=openai))

另外检查：

- 可物化并移除的 WeightNorm；
- 可融合的 Conv + BN；
- 推理时是否还运行训练辅助头；
- 是否存在重复的 `.to(device)`；
- 是否存在逐帧 Python 调用；
- 是否存在 `.item()` 强制同步；
- 是否每批重复检查完全静态的权重统计量；
- 是否重复分配固定大小的中间 buffer；
- 是否每次都重新加载声码器；
- 是否存在不必要的 CPU↔GPU 数据往返。

这些优化对小型 NAR 网络往往比引入复杂注意力架构更直接。

---

# 十六、精度优化：不要盲目照搬 LLM 的 INT4

你的声学模型不是语言模型。

它需要生成：

- 连续谱包络；
- 精细频率变化；
- 极低能量擦音；
- 相位连续的激励；
- 细小颤音；
- 高频噪声比例。

量化造成的微小误差可能以可听的连续伪影出现。

我建议分模块精度：

| 模块 | 训练 | 推理初始建议 |
|---|---|---|
| Score Transformer | BF16 AMP | FP16/BF16 |
| Acoustic Conv | BF16 AMP | FP16/BF16 |
| Timbre Adapter | BF16 AMP | FP16 |
| VAE Posterior | 冻结 | FP16/BF16 对照 |
| SiFiGAN Filter | 冻结 | FP16 对照 |
| F0 轨 | FP32 | FP32 |
| MIDI/cents 转换 | FP32 | FP32 |
| 累积音素时间 | 整数/FP64 | 整数/FP64 |
| 激励相位累积 | 高精度分块 | 高精度分块 |
| 膨胀索引计算 | 原有高精度 | 原有高精度 |
| 反归一化 | FP32 | FP32 |
| 最终 DSP | FP32 | FP32 |

## 16.1 尤其不能忽略 F0 的低精度问题

BF16 的有效尾数精度相对较低。

在某些频率区间，邻近数值间隔在相对意义上可以达到接近百分之一的量级。

而：

$$
1\text{ cent}\approx0.0578\%
$$

所以如果把整条精细 F0 曲线直接长期保存在 BF16 中，数个 cents 的量化是完全可能发生的。

对于你强调严格音分控制的系统：

**参数控制轨必须和神经隐藏层使用不同的精度策略。**

不要为了省下几 KB 的 F0 缓存而破坏最核心的功能。

---

## 16.2 参数量化的优先级

推荐：

```text
FP32 Reference
    ↓
Mixed FP16
    ↓
部分 Linear / Conv INT8
    ↓
选择性 QAT
```

不建议第一阶段：

```text
整个声码器 INT4
整个声学模型 INT4
F0、相位计算低精度
```

另外，你的 VAE-SiFiGAN 按 20.68 M 参数估算：

| 参数精度 | 纯权重存储 |
|---|---:|
| FP32 | 82.72 MB |
| FP16 | 41.36 MB |
| INT8 | 20.68 MB |
| INT4 | 10.34 MB |

从 FP16 到 INT4 节省约 31 MB 纯权重。

如果实际运行显存主要来自激活、卷积工作区和音频中间张量，那么这 31 MB 未必值得承担声码器量化风险。

---

# 十七、训练时应该避免的几个“伪优化”

## 17.1 Gradient Checkpointing 不一定适合你

它本质上是用计算换显存。

如果你的模型已经能容纳合理 batch，Checkpointing 增加的重计算可能使训练更慢。

推荐：

```text
显存不足 → 先去除无用激活和冻结分支
          ↓
缓存静态特征
          ↓
减少 padding
          ↓
局部 checkpoint
```

而不是默认全模型开启。

## 17.2 8-bit Optimizer 不一定值得

假设你的声学网络只有 5 M 参数。

标准 Adam 的两份 FP32 状态：

$$
5M\times2\times4=40MB
$$

即便大幅压缩，也只能节省几十 MB。

对于你的网络，通常应该先检查 200 Hz 激活和波形级损失的显存规模。

## 17.3 参数共享不等于推理加速

例如把九个卷积块共享权重：

```text
9 个不同 Block
→
1 个 Block 重复调用 9 次
```

模型文件变小了，但前向次数没有减少。

因此：

- 权重共享解决模型存储；
- 动态计算解决实际运算；
- 缓存解决重复运算；
- 算子融合解决调度与访存。

这些必须分开判断。

---

# 十八、如果声码器才是真正瓶颈怎么办？

很有可能在你把声学模型优化到一定程度后，VAE-SiFiGAN 占据大部分运行时间。

假设实测：

```text
ScoreEncoder         3%
AcousticDecoder     17%
VAE Posterior       20%
Waveform Generator  57%
DSP                  3%
```

这只是示意。

即便把整个声学模型加速五倍，端到端速度提升仍会受到限制。

这时候才值得研究更轻量的波形后端。

## 18.1 第一选择：保留现有 SiFiGAN，优化 Posterior 和生成器运行

优先：

- 直接预测 latent；
- 缓存 posterior；
- 分离静态条件；
- 合并 WeightNorm；
- 选择性 FP16；
- 融合 F0 自适应索引；
- 固定长度编译；
- 增量渲染。

## 18.2 第二选择：蒸馏轻量声码器

研究：

```text
Frozen VAE-SiFiGAN Teacher
           ↓
Explicit F0-conditioned Student
           ↓
Lightweight Generator
```

可以考虑频域波形生成。

例如：

- iSTFTNet；
- Vocos；
- 显式源滤波 + iSTFT；
- DDSP 激励 + 小型神经残差。

iSTFTNet 和 Vocos 的原始研究都展示了通过频域合成减少大量波形域神经计算的潜力。Vocos 论文在其测试条件下报告了相较传统时域声码器显著的速度优势。([arxiv.org](https://arxiv.org/abs/2203.02395?utm_source=openai))

但不能直接把普通 Vocos 替换进你的系统，然后假设旋钮和 F0 精度保留。

如果一定要设计下一代后端，我会倾向：

```text
200 Hz acoustic latent
            │
      ┌─────┴──────┐
      ▼            ▼
Explicit F0     Neural filter
excitation      coefficients
      │            │
      └─────┬──────┘
            ▼
    Frequency-domain synthesis
            ▼
          iSTFT
```

保留显式源激励，避免完全依赖 mel 隐式恢复音高。

这是第三阶段研究，不建议在现有声码器还没有完成真实验证时就更换。

---

# 十九、我建议的最终高效率架构

结合以上优化，我会逐步把系统演进成这样：

```text
━━━━━━━━━━━━━━━━ 音色加载阶段 ━━━━━━━━━━━━━━━━

Reference Audio
      │
      ├── Frozen Singer Encoder
      ├── Timbre Prototype Extraction
      ├── Register Statistics
      └── Optional Few-shot LoRA
                   │
                   ▼
            Singer Compiler
                   │
        ┌──────────┼──────────┐
        ▼          ▼          ▼
   FiLM Table   Timbre LUT   Merged Weights
        └──────────┼──────────┘
                   ▼
             Compiled Singer


━━━━━━━━━━━━━━━━ 乐谱编译阶段 ━━━━━━━━━━━━━━━━

Score
  │
  ▼
Deterministic Score Compiler
  │
  ├── Phoneme Timeline
  ├── Exact F0
  ├── Timing
  ├── Articulation Events
  ├── Control Curves
  └── Active Block Map
              │
              ▼
     Cached Phoneme Encoder
         192~256 dim


━━━━━━━━━━━━━━━━ 声学渲染阶段 ━━━━━━━━━━━━━━━━

       Phoneme Features
              │
      ┌───────┴────────┐
      ▼                ▼
  50 Hz Context    200 Hz Event
  128 dim          64 dim
  Dense            Dense Lightweight
      │                │
      └───────┬────────┘
              ▼
      200 Hz Fusion
        96~128 dim
              │
       Detail Refinement
       Event-driven Blocks
              │
      ┌───────┴────────┐
      ▼                ▼
  Mel Head         Latent Head
    80 dim            30 dim
      │                │
   Mel DSP             │
      │                │
  Posterior            │
      └───────┬────────┘
              ▼
   Frozen SiFiGAN Decoder
              │
          Final DSP
              │
         Wave Cache
```

这几个优化不是要求同时实现，而是一个可逐步验证的最终方向。

### 参数分配建议

| 模块 | 建议预算 |
|---|---:|
| 音素语义编码器 | 1–2 M |
| 低频声学主干 | 0.5–1.5 M |
| 高频细节分支 | 0.2–0.6 M |
| 事件与时间条件 | 0.1–0.3 M |
| 音色残差 | 0.2–0.8 M |
| 风格控制 | 0.05–0.3 M |
| 输出头 | <0.1 M |
| 声学合计 | 约 2–6 M |
| 声码器 | 既有 20.68 M，后续按实测优化 |

其中音色识别器不计入持续运行的 Renderer，因为只在加载参考音频时使用。

---

# 二十、实际实施顺序：我会按收益风险比分四轮

## Round 1：严格等价优化，不重新训练

这一轮最先做。

- [ ] CPU、GPU 独立 Profile。
- [ ] 移除训练辅助分支。
- [ ] 缓存参考音色 embedding。
- [ ] 预计算静态 FiLM。
- [ ] 移除重复 F0 特征计算。
- [ ] 移除无意义归一化往返。
- [ ] 推理仅计算 posterior mean。
- [ ] 检查并合并可折叠 WeightNorm、Conv-BN。
- [ ] 避免物化重复张量。
- [ ] 固定推理 Shape 桶。
- [ ] 按子模块测试编译。
- [ ] 固定有效帧预算训练。
- [ ] 冻结模块离线缓存。
- [ ] 建立乐句缓存。
- [ ] 后置 DSP 与波形缓存分离。

这一轮只允许既定数值容差内变化，不改变模型定义。

## Round 2：数值优化，不改变训练目标

- [ ] 声学隐藏层 BF16/FP16。
- [ ] 声码器选择性 FP16。
- [ ] 保留 F0、相位、时间轨精度。
- [ ] CUDA Graph。
- [ ] SDPA。
- [ ] 固定长度训练裁剪。
- [ ] 异步数据加载。
- [ ] Few-shot 冻结前缀缓存。
- [ ] 声音编辑依赖图。

## Round 3：结构性加速，需要消融

- [ ] 50 Hz Context + 200 Hz Detail。
- [ ] 192/128/96/64 非对称维度。
- [ ] 音色延后注入。
- [ ] 音色 Lookup Table。
- [ ] 低秩音色基。
- [ ] 直接预测 30 维 VAE latent。
- [ ] 事件驱动细节分支。
- [ ] 局部 Attention。
- [ ] 完整增量重新渲染。

## Round 4：只有声码器成为明确瓶颈时

- [ ] 自适应卷积专用优化。
- [ ] 选择性 INT8。
- [ ] 轻量声码器蒸馏。
- [ ] 频域生成后端。
- [ ] 原生 CPU 实时部署。

---

# 二十一、如何保证这些优化真的“不影响效果”？

这一点必须制定非常严格的对照协议。

建议保存一个永远不被替换的 FP32 Reference 模型。

## 等价优化的验收

```text
Exact Score Timeline
Exact Sample Count
Exact Control Curve
Exact Silence Policy
Exact Cache Invalidation
Numerical Mel Difference
Numerical Latent Difference
Waveform Difference
```

缓存命中路径必须和禁用缓存的完整渲染做直接对照。

## 架构优化的验收

以下为建议的非劣效目标，不是现有结果：

| 指标 | 优化后要求 |
|---|---:|
| Zero-shot cosine 均值 | 相对基线下降不超过 0.005 |
| Zero-shot cosine P10 | 下降不超过 0.01 |
| 音色目标 | 仍满足独立评测 COS > 0.7 |
| 20–40 ms 音素召回 | 下降不超过 0.5 个百分点 |
| 促音漏读 | 不显著恶化 |
| F0 编辑误差 P50 | 恶化不超过 1 cent |
| F0 编辑误差 P95 | 恶化不超过 3 cents |
| 音素位移 P95 | 不跨出原有验收档位 |
| 输出总长度 | 完全一致 |
| 参数零位 | 完全恒等 |
| 风格连续性 | 不出现新的明显不连续 |
| 音质 | 盲听非劣效 |
| 最坏情况延迟 | 单独报告 |

同时给每项实验记录：

```text
冷启动
首次整句渲染 RTF
连续整句渲染 RTF
单音符修改延迟
单旋钮修改延迟
换歌手延迟
CPU 峰值内存
GPU 峰值显存
训练有效音频秒/秒
达到目标指标所需 GPU 小时
```

特别是最后一项。

训练 step 快两倍，但收敛需要三倍 step，不能叫加速。

---

# 二十二、我的最终建议：哪些 LLM 技术最值得搬，哪些不用搬？

如果按照你当前的实际情况排序：

| LLM 思想 | 在你的 SVS 中的最佳对应 |
|---|---|
| KV Cache | 乐谱、声学隐藏层、mel、latent、波形分层缓存 |
| Prefix Cache | 冻结声学前缀与 Few-shot 中间特征缓存 |
| Paged Cache | 按乐句和时间区间管理渲染缓存 |
| Sparse Attention | 事件驱动细节块 + 局部音素注意力 |
| MoE | 音色加载时一次性合并的低秩音色基 |
| Token Compression | 音素级高容量编码 + 多速率帧级渲染 |
| Sequence Packing | 固定有效帧预算与长度桶 |
| LoRA | 后段音色和风格可加载适配 |
| Knowledge Distillation | VAE 后验隐变量蒸馏 |
| Quantization | 隐藏层低精度，控制轨高精度 |
| CUDA Graph | 固定帧长乐句推理池 |
| Kernel Fusion | FiLM、归一化、激励准备和条件融合 |
| Adaptive Compute | 稳态廉价，极短音符完整计算 |
| Speculative Decoding | 不适用，保持 NAR |
| GQA/MLA | 暂时不值得投入 |

---

# 最后给出我的判断

如果你的目标是**用最少资源做出足够强、足够可靠、能真正放进歌声编辑器的神经引擎**，我会把主要研究预算分配给以下四件事：

### 第一：训练只计算真正需要学习的部分

15 h 基础模型完成后：

- 冻结内容和发音前缀；
- 离线缓存中间特征；
- 只训练小型音色、风格、控制 Adapter；
- 声码器不参与日常训练；
- 波形级损失稀疏调用。

### 第二：推理只计算发生改变的部分

- 音色导入时静态编译；
- 乐谱一次编码；
- 用户编辑局部失效；
- 控制参数按依赖重算；
- 播放不重新合成。

### 第三：将容量和时间精度彻底分开

- 音素级使用较强的模型；
- 50 Hz 学习慢变化声学结构；
- 200 Hz 负责真实发音精度；
- 极短音符与瞬态允许获得更多计算；
- 普通稳态元音不浪费算力。

### 第四：研究直接预测 VAE 后验均值

这是我认为当前架构中最值得独立立项的加速实验。它有机会在保留现有预训练生成器的情况下，省掉一个完整的神经特征编码过程，而且不需要再训练 GAN。

---

**我认为最理想的最终产品不是一个极小的神经网络，而是一个拥有丰富知识、却几乎从不重复计算的神经合成引擎。**

LLM 主要是在解决「如何用更少的资源生成未知的下一个 token」，而你的乐谱驱动 SVS 可以更进一步：

> **在声音产生之前，就已经知道哪里需要计算、哪里可以复用、哪里必须精确执行、哪里可以只做廉价的确定性处理。**

这才是你相对于普通端到端歌声生成模型最大的架构优势。