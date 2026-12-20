我建议你现在进入**架构定型阶段**，而不是继续无限制地搜索模型结构。

尤其是考虑到你目前实际的数据规模已经明确到约 **11 h 独立有声数据、5 名歌手**，又希望后续扩展到大规模无标注训练、Zero-shot、Few-shot 和商业引擎级参数编辑，那么当前最重要的不是找到某个理论上最优的网络，而是：

> **选择一套上限足够高、下限足够可靠、以后增加功能不需要重新训练整个模型的架构。**

我重新核对了 Synthesizer V Studio 2 Pro 的参数、Vocal Modes、音素编辑系统，以及 VOCALOID 的传统与 AI 引擎参数定义。我的结论是：你现在的控制体系确实还需要一次比较大的重新规划，但**完全不需要给每一个用户可调参数都增加一个神经网络条件**。

真正需要声学主干学习的底层控制维度，可能只有大约 8–14 个。通过乐谱编译、参数曲线、声学条件组合、声码器源控制和后处理，可以向用户提供 40 个甚至更多有实际意义的参数。

下面我分五部分讲：

1. 三个架构选项最终如何决定。
2. 如何避免反复全量训练。
3. 预计训练时间与资源。
4. VOCALOID / Synthesizer V 参数完整映射及作用位置。
5. 推荐最终训练架构与控制系统。

---

# 一、三个架构选项：我建议直接这样定型

## 1.1 最终决策

| 架构选项 | 我的决定 | 默认配置 | 是否需要反复训练 |
|---|---|---|---|
| 音素级局部 Attention | **采用** | 4 层，局部半径 12–16 | 不需要全量 A/B |
| 全局双向 Token | **不采用** | 用独立只读全局条件代替 | 否 |
| 延迟音色注入 | **采用** | 前 3 个 low block 不注入，后 3 个注入 | 不需要全量 A/B |
| High branch 音色条件 | **采用弱注入** | 低秩、残差、零初始化 | 可单独训练 |
| Timbre Adapter | **保留并启用训练能力** | rank 8–16 | 可独立训练 |
| 增量局部渲染 | **分阶段采用** | 乐句级精确缓存优先 | 不需要训练 |
| 严格固定感受野 | **架构上预留** | 禁止不必要的全局时间操作 | 首轮训练前确定 |
| 相位锚点 | **采用乐句级锚点** | 在明确静音/断句处重置 | 需要验证，不一定重训 |
| 50 Hz Context | 暂时不引入 | 保留已有 200 Hz | 后续按 Profile 决定 |
| 直接预测 VAE latent | 暂时不替换主路线 | 可选辅助输出头 | 后续独立实验 |
| 全量声码器微调 | 不采用 | 冻结 | 否 |

这是一个偏向**长期产品开发和降低试错成本**的选择，不是宣称每一项都已经通过实验得到最优结果。

---

# 二、局部 Attention：建议直接采用，但要调整你的设计

你对局部 Attention 的判断基本正确，但有三个地方需要修正。

## 2.1 不建议使用双向全局 Token

你提出：

> 句首或乐句边界 token 与所有位置互相可见。

这会破坏你希望获得的严格局部性。

例如：

```text
Layer 1:
音素 100 → Global Token

Layer 2:
Global Token → 音素 1
```

只需要两层，任何位置的修改就可以传播到远端。

所以，虽然其他 token 使用局部 Attention，整体上依然具有全局依赖。

### 推荐改成只读全局条件

```text
Global Conditions:
    singer_identity
    user_style
    language
    tempo
    time_signature
    global_expression
    register_profile
```

这些参数由外部提供，不允许通过整句音素隐藏层重新计算。

```text
固定全局条件 ──────────────┐
                         ↓
音素序列 → Local Attention → Local Context
```

允许所有音素读取同一组固定的信息，但不能允许一个被编辑的音素通过这些全局条件反向影响整句。

尤其注意：

- 如果全局音域来自整首歌曲的统计，修改一个音符也可能使其变化；
- 如果全局风格来自当前整句隐藏层池化，也会破坏局部性；
- 可以将这类信息设为用户可锁定的编译条件。

**全局信息可以存在，但全局隐式依赖应尽量避免。**

---

## 2.2 我建议的局部窗口

```yaml
score_encoder:
  dim: 192
  layers: 4
  heads: 4
  ffn_dim: 512
  attention_type: local_bidirectional
  local_radius: [8, 12, 12, 16]
  global_token: false
  position_encoding: relative
```

理论最大单侧传播范围：

$$
R_{\mathrm{effective}}=8+12+12+16=48
$$

即前后各 48 个音素。

这已经能覆盖相当丰富的上下文。

如果非常重视单音符编辑的局部性，可以进一步使用：

```yaml
local_radius: [6, 8, 8, 10]
```

最大单侧 32 个音素。

我个人会选择第二组作为第一版默认设计。

原因是你的系统已经具备显式的：

- 音符；
- 时长；
- 发音角色；
- F0；
- 连音信息；
- 音素位置；
- 全局风格。

不需要依赖 Transformer 自己猜出非常长距离的音乐结构。

### 还有一个需要处理的问题：位置编码

如果使用绝对音素序号：

```text
PE(1), PE(2), PE(3), ...
```

用户在前面插入一个音素，后面所有音素的序号都可能改变。

即使 Attention 是局部的，后续隐藏层仍会发生变化。

所以推荐：

- 相对位置偏置；
- 局部位置编码；
- 音符/乐句内位置；
- 或具有相对位移性质的位置编码。

不使用全曲绝对 token 序号作为唯一的位置语义。

---

## 2.3 不要为了速度实现复杂稀疏 Kernel

你的音素序列长度只有几百。

第一版：

```text
普通 Attention + band mask
```

就可以。

但必须修正一个性能认识：

**仅添加带状 mask，并不会保证实际计算量由 $$O(L^2)$$ 降到 $$O(LR)$$。**

如果底层仍然运行密集矩阵乘法，那么大多数理论节约不会发生。并且 PyTorch 不同 Attention 接口的布尔 mask 语义存在反转，某些 mask 还可能影响融合算子的选择。([docs.pytorch.org](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html?utm_source=openai))

我建议选择局部 Attention 的理由不是速度，而是：

1. 控制编辑影响边界。
2. 支持未来增量渲染。
3. 降低对整句隐式上下文的依赖。
4. 避免后续为了局部渲染而重新训练整个 ScoreEncoder。

这项改动越早实施越好。

---

# 三、延迟音色注入：建议采用中期注入，而不是极晚注入

我不建议做两个极端：

```text
所有层注入音色
```

或者：

```text
只有最后输出头注入音色
```

前者容易让内容和音色纠缠，后者可能不足以表达歌手之间的声道、发声方式和辅音差异。

## 3.1 推荐的最终结构

```text
ScoreEncoder
     │
     ▼
200 Hz Content
     │
     ▼
Low Block 1    Content Only
Low Block 2    Content Only
Low Block 3    Content Only
     │
     ├────────────── Content Cache
     │
     ▼
Low Block 4    + Speaker FiLM
Low Block 5    + Speaker FiLM
Low Block 6    + Speaker FiLM
     │
     ├────────────── Timbre Cache
     │
     ▼
High Block 1   + F0 / VUV / Event
High Block 2   + F0 / Phonation Controls
High Block 3   + F0 / Weak Timbre Adapter
     │
     ▼
Mel Output
```

配置：

```yaml
acoustic_decoder:
  n_low_blocks: 6
  n_high_blocks: 3

  speaker:
    inject_at_low_block: 4
    low_film: [false, false, false, true, true, true]
    high_film: [false, false, false]
    high_timbre_adapter: true
    adapter_rank: 8

  controls:
    inject_articulation_at: early
    inject_register_at: mid
    inject_phonation_at: high
```

这里约定 block 从 1 开始计数。

### 为什么选择第 4 个 block？

不是因为第 4 个经过实验一定最好，而是这个位置提供了很好的工程平衡：

- 前一半适合内容特征缓存；
- 后一半仍然有足够的非线性表达能力；
- 后续冻结早期主干做 Few-shot 非常方便；
- 不需要等到最后一层才修改音色；
- 对现有 6+3 架构改动较少。

---

## 3.2 不建议把所有音色条件都放到 High Branch

尤其是你未来准备实现：

- 连续音色变化；
- 男声/女声声道厚度；
- Tone Shift；
- Vocal Modes；
- 气声；
- 张力；
- 假声；
- 强弱发声。

这些参数实际上属于不同声学层次。

建议拆成三组：

| 层级 | 条件 | 注入位置 |
|---|---|---|
| 内容与发音 | 音素、时长、爆破、连音、咬字 | Early |
| 身份与声道 | Singer、音色插值、声道厚度、音区、开口 | Mid |
| 声源与细节 | F0、张力、周期性、气声、发声力度 | High |

这样模型内部每一组条件的职责更明确。

---

## 3.3 零初始化不能同时把所有路径都置零

例如：

$$
h'=h+gA(h,s)
$$

如果同时：

```text
g = 0
A 的输出投影 = 0
```

那么：

$$
\frac{\partial L}{\partial A}=0
$$

同时：

$$
\frac{\partial L}{\partial g}=0
$$

可能整个新分支无法正常开始学习。

推荐二选一：

```text
gate = 1
adapter output projection = 0
```

或者：

```text
gate = 0
adapter 正常初始化
```

对于相对基础歌手的严格恒等，更建议使用：

$$
\Delta e=e_{\mathrm{target}}-e_{\mathrm{base}}
$$

$$
h'=h+A(h,\Delta e)
$$

通过无偏置条件投影、显式乘法等结构保证：

$$
A(h,0)=0
$$

而不是仅依赖训练开始时的零初始化。

---

## 3.4 五名训练歌手对 Zero-shot 的限制

这一点我仍然建议非常认真地对待。

即使把延迟音色注入设计得非常好，只有五名训练歌手，也不足以证明模型能够在整个身份空间可靠插值。

我不推荐：

```text
11 h × 5 歌手
→ 全量训练
→ 测 COS
→ 失败后再重新训练
```

我推荐从第一次正式训练开始，就额外引入上一轮讨论的：

```text
11 h 精标主数据
+
约 3 h 多歌手自动挑选数据
+
冻结预训练歌手编码器
```

如果这部分数据没有完整对齐，可以在第一阶段先不参与完整主干训练，只参与后段音色 Adapter 训练。

这样无需直接启动 800 h 路线。

---

# 四、增量渲染：建议增加第四种方案——以乐句为确定性编译单元

我认为你目前的三档划分还遗漏了一个性价比特别高的方案。

既不需要整首歌全量重新生成，也不需要实现严格逐帧局部等价。

## 4.1 把乐句定义为独立、确定性的渲染单元

```text
一首歌
  ├── Phrase 001
  ├── Phrase 002
  ├── Phrase 003
  ├── Phrase 004
  └── Phrase 005
```

每个 Phrase 拥有：

```python
PhraseRenderUnit:
    stable_id
    score
    phonemes
    absolute_start
    duration_samples
    f0_curve
    control_curves
    singer_config
    phase_anchor
    noise_key
    boundary_context
```

每个单元独立渲染。

用户修改 Phrase 003：

```text
Phrase 001：复用
Phrase 002：复用或边界失效
Phrase 003：重新生成
Phrase 004：复用或边界失效
Phrase 005：复用
```

这样可以得到真正定义明确的：

> **同一份工程在全量渲染和增量渲染时，走完全相同的乐句计算过程。**

不是先生成整曲，然后近似地把某一块换掉。

而是整曲本来就由这些确定性乐句组成。

---

## 4.2 这可以在不改变模型权重的情况下实施

前提是你把以下内容定义为新的标准推理契约：

- 以真实休止、换气或用户指定边界优先分句；
- 分句结果持久化；
- 不因为一句内音符变化自动重新划分整首歌；
- 分句边界采用明确的 F0 插值政策；
- 每句独立确定相位状态；
- 噪声使用稳定的分句标识和绝对采样索引；
- 跨句上下文变化时传播缓存失效；
- 最终拼接使用与全量渲染完全一样的规则。

仅设置相同随机 seed 不一定能复现任意随机访问区间的噪声；还需要索引稳定的随机流或缓存噪声。

在这些约束下，可以保证：

```text
完整工程重新渲染
=
同一分句契约下的增量重新渲染
```

是否能逐位一致，还取决于数值后端和确定性设置。

它不保证等于旧版单次整曲前向的结果。

但我认为对产品而言，前一种等价性才是你真正需要的。

---

## 4.3 最终分成三档

| 模式 | 用途 | 行为 |
|---|---|---|
| Reference | 工程验证 | 整句完整计算 |
| Production | 正式导出、正常编辑 | 确定性乐句缓存，受影响乐句重算 |
| Interactive | 拖动参数、试听 | 更小局部窗口近似渲染 |

建议首版优先完成 Production。

Interactive 后做。

严格逐帧局部等价，暂时没有必要承担这么大的工程费用。

---

# 五、怎样避免反复全量训练？

核心方法是：

> **一次训练基础网络，后续通过冻结前缀、残差 Adapter 和共享检查点解决大部分架构探索。**

不建议做：

```text
8 种架构
× 3 个随机种子
× 30000 steps
```

对于你的项目阶段，性价比很低。

---

## 5.1 建议采用分阶段淘汰，而不是完整网格搜索

### 阶段 0：不训练，先确定不可逆选择

直接决定：

- 局部 Attention；
- 相对位置；
- 中后期音色注入；
- 音素与音符解耦；
- 200 Hz 事件输入；
- 控制条件接口；
- 预训练声码器冻结；
- 乐句确定性缓存；
- 控制轨的单位、正负方向和默认值。

这些都是现在确定更划算的东西。

### 阶段 1：小规模功能学习测试

```text
数据：30–60 分钟
更新：500–1500 次
```

目的不是判断最终 Zero-shot，而是检查：

- mel 是否能正常下降；
- 音素是否能够被模型利用；
- 30 ms 辅音是否被抹掉；
- F0 条件是否有效；
- 歌手条件是否被忽略；
- 控制是否能产生正确方向的响应；
- 新增 Adapter 是否有梯度；
- 是否存在 loss 量级错误。

这类测试不需要做很多架构组合。

### 阶段 2：正式训练前段

```text
真实全部训练集
3000–5000 optimizer updates
保存共享 checkpoint
```

如果训练正常，直接从这里继续正式训练，不浪费前面的计算。

如果发现晚注入音色不足，可以从同一个 checkpoint：

```text
分支 A：继续原音色 Adapter
分支 B：扩大 rank / 增加注入层
```

各训练 1000–2000 步进行有限筛选。

这并不能替代所有全量消融，但足以指导是否存在明显架构问题。

### 阶段 3：只保留一个完整主训练

```text
继续训练至 15k–30k
```

### 阶段 4：独立控制及音色扩展

冻结：

```text
ScoreEncoder
Early Acoustic Blocks
Timing
Vocoder
```

训练：

```text
TimbreAdapter
PhonationAdapter
ArticulationAdapter
StyleAdapter
```

这样后续增加参数不需要重新从零训练全部声学模型。

---

## 5.2 最好预留可扩展接口，而不是预留几十个无意义输入通道

例如定义：

```python
class AcousticCondition:
    articulation
    identity
    vocal_tract
    register
    phonation
    style
```

每一种条件通过独立的小投影进入主干：

$$
h'=h+
A_{\mathrm{art}}(h,c_a)+
A_{\mathrm{tract}}(h,c_t)+
A_{\mathrm{source}}(h,c_s)
$$

以后增加一个控制，只需要：

- 添加一个条件编码器；
- 添加一个零位恒等的残差；
- 使用冻结主干训练；
- 进行输出侧验收。

不要为了未来可能支持 60 个旋钮，第一轮训练就输入 60 个没有可靠标注的参数。

---

# 六、这个项目最终训练需要多长时间？

先给一个可以用于规划的数字。

由于你没有提供当前 GPU 型号、显存、实测 step time、梯度累积次数以及真实数据加载吞吐，下面是**基于明确计算假设的预算估计，不是该项目的实测训练速度**。

我以以下条件为基础：

```text
11–15 h 高质量数据
200 Hz
192 dim
4 层 Transformer
6 + 3 Acoustic Blocks
冻结 VAE-SiFiGAN
冻结 Speaker Encoder
离线缓存 mel、F0、音色
BF16 AMP
每次 optimizer update 消费约 64 秒有效音频
单卡训练
```

## 6.1 建议训练步数

| 阶段 | 训练对象 | 更新次数 |
|---|---|---:|
| 功能学习测试 | 全声学 | 500–1500 |
| 基础声学 | 主干 | 15000–25000 |
| 快歌与短音素强化 | 主干及事件层 | 2000–5000 |
| Zero-shot 音色 | 后段及音色 Adapter | 3000–8000 |
| 连续控制 | 控制 Adapter | 3000–8000 |
| 稀疏波形身份校准 | 部分层 | 500–2000 |
| Few-shot 验证 | 目标歌手 Adapter | 100–2000 |

其中一些阶段可以合并。

建议第一版预算：

```text
最低可用验证：约 15000 updates
完整基础模型：约 25000 updates
带完整音色和控制：约 35000–45000 updates
```

不建议直接沿用所有阶段各 100000 steps 的旧预算。

---

## 6.2 训练时间换算

$$
T_{\mathrm{hours}}=
\frac{N_{\mathrm{updates}}\times t_{\mathrm{update}}}{3600}
$$

其中 `t_update` 必须包含全部梯度累积 microbatch，而不是只统计一次 forward。

| 每个 optimizer update 耗时 | 15000 步 | 25000 步 | 40000 步 |
|---:|---:|---:|---:|
| 30 ms | 7.5 min | 12.5 min | 20 min |
| 50 ms | 12.5 min | 20.8 min | 33.3 min |
| 100 ms | 25 min | 41.7 min | 1.11 h |
| 200 ms | 50 min | 1.39 h | 2.22 h |
| 300 ms | 1.25 h | 2.08 h | 3.33 h |
| 500 ms | 2.08 h | 3.47 h | 5.56 h |
| 1 s | 4.17 h | 6.94 h | 11.11 h |

### 我的预算建议

如果你的实现优化正常、预处理完成、声码器不参与常规训练：

| 项目 | 建议预留单卡时间 |
|---|---:|
| 基础模型 | 1–4 h |
| 快歌及咬字强化 | 0.3–1.5 h |
| 音色 Adapter | 0.3–2 h |
| 控制 Adapter | 0.3–2 h |
| 稀疏波形级监督 | 0.5–3 h |
| 验证、导出、异常检查 | 0.5–2 h |

**我会把第一版完整训练的工程预算先定在约 3–15 GPU 小时，不含大规模离线数据处理。**

这个预算是按上述声学更新约百毫秒到数百毫秒、部分波形更新更昂贵的情景制定的。真实速度可能明显超出或低于该区间。

如果实际使用的是消费级中端显卡，或者当前代码存在大量小算子、同步和数据加载问题，就需要按实测上调。

### 最简单的精确估算方法

正式开训前跑：

```text
100 steps warmup
500 steps measured
```

记录：

```text
optimizer_updates_per_second
audio_seconds_per_second
mean_update_ms
p95_update_ms
peak_vram
validation_seconds
```

只要获得这五个数字和 GPU 型号，就可以把训练预算从「数小时到十几小时」收紧到相当准确的范围。

---

## 6.3 800 h 版本的时间

仍按每个更新 64 秒有效数据：

$$
800\times3600/64=45000
$$

即 45000 个更新约等于消费一遍 800 h。

| 更新次数 | 200 ms/update | 500 ms/update | 1 s/update |
|---:|---:|---:|---:|
| 45000 | 2.5 h | 6.25 h | 12.5 h |
| 90000 | 5 h | 12.5 h | 25 h |
| 180000 | 10 h | 25 h | 50 h |

但 800 h 最大的不确定性可能是预处理：

- 人声质量筛选；
- 音素识别；
- F0；
- SSL；
- 音色特征；
- 数据 IO；
- 伪标过滤。

例如某个预处理流程整体达到：

```text
RTF = 0.05
```

那么：

$$
800\times0.05=40h
$$

单独预处理就需要约 40 小时等效串行运行时间。

所以我仍然建议：

**先用精标 11 h + 精选约 3 h 多歌手数据完成第一版。不要让 800 h 成为正式训练的启动条件。**

---

# 七、最重要的问题：VOCALOID / Synthesizer V 参数究竟应该加在哪里？

这是我认为本轮最值得深入讨论的部分。

先明确一个原则：

> **DSP 并不是低级方案。能用明确数学关系可靠完成的控制，就不应该交给神经网络猜测。**

真正要避免的不是 DSP，而是：

- 用后处理冒充发声方式改变；
- 用全局 EQ 冒充声道变化；
- 用音量变化冒充演唱力度；
- 用噪声叠加冒充真实气声；
- 用后处理移调冒充声区转换。

你需要将控制划分为五个执行层。

## 7.1 五层控制体系

| 层级 | 名称 | 位置 | 主要职责 |
|---|---|---|---|
| L1 | Score / Performance | 声学模型之前 | 音素、时间、音高、颤音、滑音 |
| L2 | Acoustic | 声学主干内部 | 音色、声区、张力、咬字、发声方式 |
| L3 | Spectral | mel 输出之后 | 频谱微调、明亮度、包络修正 |
| L4 | Excitation / Vocoder | 激励及声码器 | 周期性、噪声、粗糙度、特殊声源 |
| L5 | Waveform | 最终波形 | 增益、EQ、动态、效果 |

一个用户参数可以同时操作多层。

例如：

```text
Power
    → L2 发声力度
    → L2 张力
    → L2 高频谐波结构
    → L5 可选响度补偿
```

这比：

```text
Power → mel + 6 dB
```

更符合用户预期。

---

# 八、Synthesizer V Studio 2 Pro 参数逐项映射

根据 Dreamtonics 官方手册，目前基础参数包括 Loudness、Tension、Breathiness、Gender、Tone Shift、Pitch Deviation、Vibrato Envelope、Voicing、Mouth Opening、Rap Intonation。除此以外还有 Vocal Modes、音素时长与强度、爆破音位置与强度、表达式控制等。([sv2.docs.dreamtonics.com](https://sv2.docs.dreamtonics.com/en/parameters?utm_source=openai))

下面是我建议的实现映射。

这里的映射是对**用户可观察功能**的设计，不代表商业引擎内部一定采用相同算法。

## 8.1 基础参数映射表

| SynthV 参数 | 真实控制目标 | 主要位置 | 是否需要神经模型学习 | 当前项目状态 |
|---|---|---|---|---|
| Loudness | 音量 | L5 | 否 | energy 应拆分 |
| Tension | 发声松紧、声带压紧感 | L2 + L4 | **是** | 现有 FiLM 需完善 |
| Breathiness | 气流与周期声混合 | L2 + L4 | **是** | 当前激励混合不足 |
| Gender | 声道厚度、共振峰 | L2 + L3 | 建议 | 当前 mel 移位需改 |
| Tone Shift | 不改变真实 F0 的声区变化 | L2 | **是** | 缺失 |
| Pitch Deviation | 相对音高曲线 | L1 | 否 | 已部分具备 |
| Vibrato Envelope | 时变颤音深度 | L1 | 否 | 需扩展 |
| Voicing | 周期发声量 | L2 + L4 | **是** | 需区分 VUV |
| Mouth Opening | 元音开口形态 | L2 | **是** | 缺失 |
| Rap Intonation | 说唱音高、重音和语调 | L1 + L2 | 部分 | 缺失 |
| Phoneme Timing | 音素起止 | L1 | 否 | 已具备基础 |
| Phoneme Strength | 音素发音强度 | L2 + L5 | **建议** | 缺失 |
| Plosive Timing | 爆破释放时间 | L1 + L2 | 事件响应需要 | 缺失 |
| Plosive Strength | 爆破强度 | L2 + L3 | **建议** | 缺失 |
| Vocal Modes | 演唱风格组合 | L1 + L2 | **是** | 缺失 |
| Expression Pad | 多轴表现力组合 | 参数编译器 | 部分 | 缺失 |
| AI Retake | 局部表现力重新规划 | Performance Planner | 可选 | 缺失 |

其中最值得你新增、且不能靠普通后处理解决的四项是：

1. **Tone Shift**
2. **Mouth Opening**
3. **Phonation / Tension**
4. **Phoneme Strength / Plosive Control**

---

# 九、VOCALOID 参数逐项映射

官方手册对传统 VOCALOID 和 VOCALOID:AI 的参数做了区分。传统参数包含辅音速度、动态、弯音、Exciter、Growl、Cross Synthesis、气息、口型、角色、明亮度、清晰度以及滑音时机等；AI 轨则提供不同的参数子集，包括 Expression 和 Attack。([rsc-net.vocaloid.com](https://rsc-net.vocaloid.com/assets/pdf_files/cc/VOCALOID_Reference_Manual_ENG.pdf#page=50))

## 9.1 传统及 AI 参数映射

| VOCALOID 参数 | 建议内部控制 | 执行层 | 主干是否需要学习 |
|---|---|---|---|
| VEL / Velocity | `consonant_duration_scale` | L1 | 否 |
| DYN / Dynamics | `gain_db` | L5 | 否 |
| PIT / Pitch Bend | `pitch_deviation_cents` | L1 | 否 |
| PBS | MIDI 弯音范围 | L1 | 否 |
| POR | `portamento_position` | L1 | 否 |
| BRI | `spectral_brightness` | L3/L5 | 否 |
| CLE / CLR | `clarity` | L2 + L3 | 部分 |
| BRE | `aspiration` + `phonation` | L2 + L4 | 是 |
| AIR | `air_level` | L2 + L4 | 是 |
| OPE / Mouth | `mouth_opening` | L2 | 是 |
| GEN / Character | `vocal_tract_scale` | L2 + L3 | 建议 |
| XSY / Cross Synthesis | `timbre_morph` | L2 | 是 |
| GWL / GRW | `roughness` + `subharmonic` | L4 + L2 | 建议 |
| Exciter | `presence` + `effort` | L2 + L3 | 部分 |
| EXP / Expression | `effort` + `dynamic_contour` | L2 + L5 | 是 |
| ATK / Attack | `attack_articulation` | L2 | 是 |
| Accent | `attack_energy` + `effort` | L2 + L5 | 部分 |
| Decay | `note_energy_decay` | L1 + L5 | 否 |
| Vibrato | 颤音参数组 | L1 | 否 |
| Opening/Ending Effects | 起音、尾音参数组合 | L1 + L2 | 部分 |

因此，如果只看参数名称，两家引擎有很多旋钮实际上指向相近的内部控制。

甚至相近参数的正负方向也可能不同。例如 Synthesizer V 的 Gender 增大偏向较厚、较男性化的声道感，而 VOCALOID 手册中的 Character 增大偏向较女性化的发音。兼容层必须做方向和响应曲线转换。([sv2.docs.dreamtonics.com](https://sv2.docs.dreamtonics.com/en/parameters?utm_source=openai))

不要直接通过名称建立一一对应关系。

---

# 十、哪些参数必须放在声学模型中？

这是最核心的架构决策。

我建议将神经声学控制维度定义为下面这十二个。

## 10.1 第一组：声道条件 Vocal Tract

| 参数 | 含义 | 推荐作用位置 |
|---|---|---|
| `tract_length` | 声道长度及整体共振峰尺度 | Mid |
| `mouth_opening` | 元音开口度 | Mid |
| `nasality` | 鼻腔共鸣程度 | Mid |
| `register` | 胸声、混声、头声倾向 | Mid/High |

## 10.2 第二组：声源条件 Phonation

| 参数 | 含义 | 推荐作用位置 |
|---|---|---|
| `effort` | 发声力度 | Mid/High |
| `tension` | 压紧、松弛 | High |
| `aspiration` | 气流和吸气噪声 | High/Vocoder |
| `periodicity` | 周期发声保留程度 | High/Vocoder |
| `roughness` | 粗糙度、非规则声源 | High/Vocoder |

## 10.3 第三组：发音条件 Articulation

| 参数 | 含义 | 推荐作用位置 |
|---|---|---|
| `articulation_strength` | 音素执行强度 | Early/High |
| `attack_strength` | 起音、爆破、硬起音 | Early/High |
| `release_strength` | 尾音释放和收束 | Early/High |

外加独立的：

```text
speaker_identity
timbre_morph
style_residual
```

这些是身份和高层风格，不混进上述物理参数的定义中。

---

## 10.4 但是首轮不建议同时训练这十二个参数

以目前 11 h、5 名歌手的数据，全部控制维度同时训练，很可能出现：

- 条件高度相关；
- 模型忽略部分参数；
- 张力和力度变成同一个参数；
- 气声与清浊互相抵消；
- 口型与音色互相污染；
- 控制标签成为声学重建捷径。

因此我推荐：

### V1 必训或至少重点建立监督的六个参数

```text
1. effort
2. phonation_balance
3. register
4. articulation_strength
5. attack_strength
6. vocal_tract_shape
```

其中 `vocal_tract_shape` 可以先是一个二至四维表示，而不是强行将口型和声道长度完全解耦。

### V1.5 再拆分

```text
tension
aspiration
periodicity
mouth_opening
release_strength
```

### V2

```text
nasality
roughness
vocal_fry
growl
special_phonation
```

现在可以先把完整接口定义好，未通过训练和验收的参数标为不可用，而不是对应一个实际上无响应的旋钮。

---

# 十一、几个最重要参数应该如何实现？

## 11.1 Tone Shift：强烈建议加入，这是当前架构最值得新增的控制之一

Synthesizer V 对 Tone Shift 的官方定义是：

**不改变实际演唱音高，改变歌手仿佛在更高或更低音区演唱的感觉。** ([sv2.docs.dreamtonics.com](https://sv2.docs.dreamtonics.com/en/parameters?utm_source=openai))

你已有显式 F0 和源滤波声码器，特别适合实现这个参数。

### 引入双音高轨

```text
Pitch Physical
Pitch Register
```

物理音高：

$$
p_{\mathrm{physical}}(t)
=
p_{\mathrm{note}}(t)+\Delta p_{\mathrm{user}}(t)
$$

声区音高：

$$
p_{\mathrm{register}}(t)
=
p_{\mathrm{physical}}(t)+u_{\mathrm{tone}}
$$

其中 $$u_{\mathrm{tone}}$$ 单位为半音。

例如：

```text
实际 F0：C4
Tone Shift：+5
```

目标效果：

```text
实际唱 C4
但声道、发声方式具有在 F4 演唱的倾向
```

网络分工：

```text
Physical F0
    → 谐波位置
    → 显式激励
    → 自适应膨胀
    → 实际音高

Register Pitch
    → 声区条件
    → 谱包络
    → 声源力度
    → 胸声/头声倾向
```

### 关键问题

不能只是训练时：

```text
physical_pitch == register_pitch
```

然后推理时随便把它们拆开。

这样训练数据没有给模型提供二者独立变化的证据，模型完全可能忽略其中一个。

推荐通过以下方式提供监督：

1. 用同歌手、同元音、不同音区的稳定段估计声区包络。
2. 预测去除谐波细节的声区相关谱包络。
3. 在不改变实际 F0 的情况下改变包络条件。
4. 对可信的保共振峰移调样本做少量增强，保留原声区标签。
5. 使用输出 F0 验证 Tone Shift 不影响真实音高。

初期先开放：

```text
-3 ~ +3 semitones
```

通过验收后再尝试：

```text
-6 ~ +6 semitones
```

不要直接给出 ±12 半音并假设可靠。

---

## 11.2 Tension 和 Power 必须拆开

现在许多系统容易把：

```text
响度
力度
张力
明亮度
```

混成一件事。

但用户实际上可能希望：

- 轻声、紧绷；
- 大声、松弛；
- 小声但坚实；
- 大声但带气息；
- 只是调整音量。

因此建议明确：

| 参数 | 定义 | 是否改变响度 |
|---|---|---|
| Gain | 纯输出音量 | 是 |
| Effort | 发声用力程度 | 可以 |
| Tension | 声源压紧程度及谐波结构 | 可以有限改变 |
| Brightness | 频谱明亮度 | 默认可补偿 |
| Presence | 重点频段存在感 | 默认可补偿 |

### Effort 的标签

可以从以下指标获得代理标签：

- 相对歌手和音区的能量；
- 谐波能量；
- 高频周期成分；
- 发音起音斜率；
- 持续段发声强弱。

### Tension 的标签

可以从以下指标构建候选代理：

- 谐波谱倾斜；
- H1–H2 类特征；
- 高频谐波衰减；
- 周期性；
- 声源频谱形态。

但这些特征受音素、F0、声道共振和录音条件影响，不能直接当成真实生理张力。

应按：

```text
歌手 × 元音类别 × 音区
```

做归一化。

例如：

$$
T_{\mathrm{relative}}
=
T_{\mathrm{observed}}
-
\hat T_{\mathrm{baseline}}(s,p,F_0)
$$

你要学习的是相对变化，而不是让高音歌手天然具有更大的 tension 数值。

---

## 11.3 Breathiness、Air 和 Voicing 要重新定义

这是一个很重要的问题。

当前使用：

```text
80% noise mixture
```

无法完整对应这三个参数。

我建议定义两个内部自由度：

$$
E_{\mathrm{periodic}}
$$

$$
E_{\mathrm{aperiodic}}
$$

分别代表周期成分能量和非周期成分能量。

进一步：

$$
G=
10\log_{10}(E_p+E_a)
$$

$$
B=
10\log_{10}
\frac{E_a+\epsilon}{E_p+\epsilon}
$$

其中：

- $$G$$：总能量；
- $$B$$：非周期/周期相对比例。

然后建立用户映射：

| 用户控制 | 内部行为 |
|---|---|
| Breit​hiness | 改变周期与气流平衡，可保持总能量 |
| Air | 增强或削弱气流成分 |
| Voicing | 优先改变周期成分 |
| Whisper | 降低周期性，同时保留相应声道和气流 |
| Gain | 两部分同时乘增益 |

需要明确：这几个用户参数不可能都作为完全独立、绝对正交的物理自由度。

因此必须定义组合顺序和冲突规则。

## 11.4 VUV 不等于 Voicing

```text
VUV：
    该帧是否应当具有有声发音

Voicing：
    在允许有声的情况下，保留多少周期性
```

例如：

```text
/a/ + Voicing=0.2
```

期望是接近耳语的 `/a/`。

不是：

```text
把 /a/ 的 F0 设置成 0
然后直接变成静音
```

也不是：

```text
把 /s/ 强制生成周期激励
```

所以内部建议：

```python
voicing_policy
periodic_strength
aspiration_strength
```

三者分离。

现有冻结 VAE-SiFiGAN 是否能稳定响应源端变化，需要实际检查。如果不能，应训练一个很小的源条件 Adapter，而不是马上全量微调声码器。

---

## 11.5 Mouth Opening 不能用普通 Formant Shift 替代

Mouth Opening 不是把所有频率统一向上或向下移动。

改变元音开口程度，涉及特定元音的共振结构变化。

例如：

```text
/a/ 的开口变化
```

与：

```text
/i/ 的开口变化
```

不应使用相同的频谱位移。

推荐：

$$
h'=h+
A_{\mathrm{mouth}}
(h,p,F_0,u_{\mathrm{mouth}})
$$

输入必须带：

```text
phoneme identity
vowel category
neighbor context
F0
speaker identity
```

可以配合音素条件谱包络基：

$$
\Delta E=B_p a(u)
$$

其中 $$B_p$$ 按元音变化。

### 监督来源

- 低音区可靠的共振峰估计；
- 元音类别内的相对 F1/F2 变化；
- 配对朗读和歌唱；
- 受约束的谱包络增强；
- 人工挑选少量明显开口/闭口对照。

高 F0 条件下共振峰估计可能不稳定，需要降低对应监督权重。

同时必须增加音素保持约束：

```text
调节 /i/ 的开口
不应直接变成 /e/
```

这是比统一平移 6 个 mel bin 更值得投入的方向。

---

# 十二、哪些控制应该纯粹采用 DSP？

这一部分我建议你保持坚定，不要为了所谓神经程度而把它们重新学习。

## 12.1 完全确定性的乐谱和 F0 控制

| 参数 | 建议单位 | 作用方式 |
|---|---|---|
| Note Pitch | MIDI | 基础音高 |
| Fine Tune | cents | 音高偏移 |
| Pitch Bend | cents | 曲线叠加 |
| Pitch Bend Sensitivity | semitone | MIDI 映射 |
| Pitch Drift | cents | 显式慢变化 |
| Vibrato Depth | cents | 调制深度 |
| Vibrato Rate | Hz | 调制速率 |
| Vibrato Delay | ms | 起始延迟 |
| Vibrato Attack | ms | 建立时间 |
| Vibrato Release | ms | 结束时间 |
| Vibrato Phase | rad | 初始相位 |
| Vibrato Shape | 曲线 | 正弦/非对称等 |
| Portamento Duration | ms | 滑音长度 |
| Portamento Position | ms/% | 滑音中心 |
| Portamento Curve | 曲率 | 滑音形态 |
| Overshoot | cents | 超调 |
| Undershoot | cents | 下探 |
| Scoop | cents/ms | 起音滑入 |
| Fall | cents/ms | 尾音滑落 |
| Pitch Quantize | % | 对谱面收束程度 |

这些不需要通过神经模型预测用户要求的最终数值。

但声学模型和声码器需要**消费最终 F0**，而不是只在波形生成后移调。

所以这里的 DSP 是确定性的演唱计划，不是后期波形修复。

---

## 12.2 确定性音素时间参数

| 参数 | 作用方式 |
|---|---|
| Phoneme Start | 设置音素起点 |
| Phoneme End | 设置音素终点 |
| Consonant Duration | 辅音时长 |
| Consonant Velocity | 辅音时长的兼容映射 |
| Preutterance | 辅音提前 |
| Vowel Anchor | 元音起点 |
| Consonant Offset | 辅音位置微调 |
| Closure Duration | 闭塞时长 |
| Plosive Timing | 爆破释放位置 |
| Geminate Duration | 促音闭塞时长 |
| Nasal Duration | 拨音时长 |
| Breath Timing | 换气位置 |
| Legato | 是否重新起音 |
| Reattack | 是否执行重起音 |
| Release Timing | 尾音释放位置 |

这些由 Deterministic Timing Solver 负责。

但要注意：

> 参数值由确定性系统决定，声学执行能力由模型学习。

例如你明确设置爆破音发生在某一帧，不代表模型必然在该帧生成清晰的爆破声。

因此 `Plosive Timing` 虽然是确定性输入，模型仍然需要相应事件条件和监督。

---

## 12.3 适合最终 WAV 后处理的参数

| 参数 | 推荐方法 | 是否重新跑模型 |
|---|---|---|
| Gain | 样本增益 | 否 |
| Volume Envelope | 时变增益 | 否 |
| Pan | 声像 | 否 |
| Fade In/Out | 包络 | 否 |
| EQ | 参数均衡器 | 否 |
| Presence | 特定频段 EQ | 否 |
| De-esser | 动态频带衰减 | 否 |
| Compressor | 动态处理 | 否 |
| Limiter | 峰值限制 | 否 |
| Saturation | 非线性效果 | 否 |
| Reverb | 混响 | 否 |
| Delay | 延迟 | 否 |
| Stereo Width | 空间处理 | 否 |
| Pure Brightness | 倾斜滤波 | 否 |
| Output Breath Trim | 带事件掩码的气息音量修正 | 否，有限度 |

这样的参数调节可以非常快，甚至在播放过程中实时完成。

我建议将现在的 `energy` 改成：

```text
Gain：WAV 后处理
Effort：声学模型条件
```

并且两者都保留。

---

# 十三、哪些参数适合 mel 域？

mel 域并不是所有控制的最佳位置。

它的主要优势是：

- 位于神经声码器之前；
- 可以利用已有声学结构；
- 不需要重新运行整个声学模型；
- 允许时变谱包络修改。

## 13.1 推荐的 mel 控制

| 参数 | 推荐程度 | 实现 |
|---|---|---|
| Brightness | 高 | 平滑谱倾斜 |
| Spectral Tilt | 高 | 频率相关增益 |
| Formant Trim | 高 | 平滑包络频率变形 |
| Harmonic Color | 中 | 受限谱包络修正 |
| Vowel Brightness | 高 | 元音区间掩码 |
| Consonant Boost | 中高 | 音素及频段条件增益 |
| Sibilance | 高 | 擦音高频段控制 |
| Plosive Accent | 中 | 局部瞬态频带增强 |
| Low/High Color | 高 | 低高频比例 |
| Timbre Fine Correction | 高 | 音色原型残差 |
| Soft Formant Compensation | 中高 | 歌手/音区补偿 |

### 不建议只使用 mel 实现的参数

```text
Tone Shift
真实 Tension
真实 Breathiness
Vocal Fry
Growl
真实 Mouth Opening
Chest/Head Voice
复杂歌手身份变化
```

这些参数涉及更多声源或发音结构。

---

## 13.2 一个非常实用的设计：同一个旋钮拥有两种实现质量

例如：

```text
Brightness:
    Fast  → Waveform EQ
    Full  → Acoustic brightness + EQ compensation

Gender:
    Fast  → Spectral envelope warp
    Full  → Vocal tract condition + fine warp

Breathiness:
    Fast  → Excitation adjustment
    Full  → Phonation model + excitation

Tension:
    Fast  → 已验证的声学 Adapter
    Full  → 声源和声学联合条件
```

用于拖动试听的快速模式和正式渲染模式可以共享参数语义。

但是两者的输出差异必须经过校准。

如果用户拖动时听到的效果与正式导出完全不同，就不能称为可用的预览系统。

---

# 十四、连续音色控制：建议支持三种互相独立的控制

不要把所有音色改变都称为 Gender。

## 14.1 第一种：Timbre Strength

在基础歌手和目标参考歌手之间连续变化。

$$
z(t)=z_0+\lambda(t)(z_s-z_0)
$$

```text
0.0  基础歌手
0.5  中间身份
1.0  目标歌手
```

在归一化身份空间可使用归一化插值或球面插值，再经过身份投影。

但更推荐在已经训练好的音色条件空间或者音色残差空间进行插值，并验证身份变化是否单调。

---

## 14.2 第二种：Cross Synthesis

两个或多个目标歌手之间连续变化。

$$
c(t)=
\sum_{i=1}^{N}w_i(t)c_i
$$

约束：

$$
w_i\geq0,\quad\sum_iw_i=1
$$

```text
Singer A  60%
Singer B  30%
Singer C  10%
```

这里可以混合的是：

- 全局身份条件；
- 音色低秩基系数；
- 音素原型；
- 音区统计；
- 高层风格残差。

不建议默认：

```text
0.6 × Waveform A
+ 0.4 × Waveform B
```

因为后者是两个人声的叠加，容易出现相位抵消、合唱感和音色重影，不是单个中间身份。

### 部署优化

静态音色比例：

```text
预先合并 FiLM / Adapter
```

动态音色比例：

```text
预计算各歌手 FiLM
逐帧混合条件
```

例如：

$$
\gamma(t)=
(1-w(t))\gamma_A+w(t)\gamma_B
$$

$$
\beta(t)=
(1-w(t))\beta_A+w(t)\beta_B
$$

这样不需要把完整网络运行两遍。

但如果 FiLM 生成器本身是非线性的，插值 FiLM 和先插值 embedding 再生成 FiLM 是两种不同的音色语义，要选择其中一种作为固定契约。

---

## 14.3 第三种：Vocal Tract / Character

不改变身份目标，只改变某些声音特征。

例如：

```text
更厚
更薄
更年轻感
更成熟感
更明亮
更鼻腔
更靠前
```

具体底层：

```text
tract_length
mouth_opening
nasality
spectral_tilt
register
```

它与 Cross Synthesis 是独立的。

例如：

```text
目标歌手 A
+
Tone Shift +2
+
稍微减小声道尺度
+
增加气声
```

用户应该仍然能够听出是歌手 A 的一种声音变体。

当然，大幅声道调整天然可能降低身份 cosine，不能要求所有身份编辑在极端状态下仍保持完全不变。

---

# 十五、如何实现类似 Synthesizer V 的 Vocal Modes？

这一点很值得专门设计。

官方 Vocal Modes 并不仅仅影响音色，还可以分别调整音高、音色和发音三个方向的应用程度。([sv2.docs.dreamtonics.com](https://sv2.docs.dreamtonics.com/en/voice-panel?utm_source=openai))

这实际上非常适合你现有的显式乐谱架构。

## 15.1 不建议每个 Vocal Mode 都训练一套独立模型

推荐把 Vocal Mode 定义为多个底层参数的组合。

```python
VocalMode:
    name
    pitch_profile
    articulation_profile
    phonation_profile
    vocal_tract_profile
    style_residual
```

例如：

| 参数 | Soft | Power | Whisper | Bright | Dark | Falsetto |
|---|---:|---:|---:|---:|---:|---:|
| Effort | − | ++ | − | + | 0 | − |
| Tension | − | + | − | + | 0 | 依歌手 |
| Aspiration | + | − | ++ | 0 | 0 | + |
| Periodicity | 0/− | + | −− | 0 | 0 | 依歌手 |
| Register | 0 | 0 | 0 | + | − | ++ |
| Brightness | − | + | 0 | ++ | −− | + |
| Attack | − | ++ | − | + | 0 | − |
| Articulation | 0 | + | 0 | + | 0 | 0 |

这是预设设计的初始方向，不是经过数据验证的发声规律。

剩余无法用基础参数解释的特征，再交给一个低维 Style Adapter。

---

## 15.2 每个 Vocal Mode 分四条强度曲线

我会比 Synthesizer V 再多拆一个维度：

```text
Mode: Power

Pitch Strength           0–100%
Timing Strength          0–100%
Pronunciation Strength   0–100%
Timbre Strength          0–100%
```

默认在 Strict 模式下：

```text
Pitch Strength            0%
Timing Strength           0%
Pronunciation Strength  100%
Timbre Strength         100%
```

这意味着：

> 用户可以要求唱得更有力量，但完全不允许改变音高曲线和音符时间。

或者：

```text
Power Timbre         70%
Soft Pronunciation   30%
Falsetto Register    20%
```

通过组合产生新的表现力。

这正是你的项目可以在显式可控性上超越常规开源 SVS 的地方。

---

## 15.3 AI Retake 也不需要引入推理扩散

可以分成：

```text
Pitch Retake
Timing Retake
Pronunciation Retake
Timbre Retake
```

分别对允许变化的表现力轨进行重新规划。

例如：

$$
c'=c+\alpha A(x,\epsilon)
$$

通过确定性 seed 获得不同候选，冻结用户锁定的数据。

```text
同一 seed → 同一结果
更换 seed → 新的表现力方案
锁定 F0 → 不得改变 F0
锁定音素时间 → 不得改变音素时间
```

甚至第一版不需要训练额外生成模型。

可以先用：

- 若干组已验证的规则模板；
- 参数化曲线；
- 多个发声风格预设；
- 有界且可复现的候选偏移。

后续再训练一个很小的 Performance Planner。

---

# 十六、控制训练最困难的问题其实是标签，而不是模型

你可以很容易给网络增加十二个 float 条件。

难点是网络如何知道：

```text
这个声音是高 tension
这个声音是高 effort
这个声音是高 brightness
这个声音是更大的 mouth opening
```

如果没有可靠标签，模型可能只是把这些条件作为重建目标的低维编码。

## 16.1 建议建立四类标签

| 类型 | 示例 | 可靠性 | 处理方法 |
|---|---|---|---|
| 确定性标签 | F0、时长、曲线增益 | 高 | 直接使用 |
| 可测声学标签 | 能量、周期比例、谱倾斜 | 较高 | 自动提取并校准 |
| 相对声学代理 | Tension、Register、Opening | 中低 | 分歌手/音素/音区归一化 |
| 高层风格 | Power、Cute、Emotional | 不定 | 组合预设或少量人工确认 |

不要把第四类直接当成精确监督目标。

---

## 16.2 推荐非常重要的训练方法：同条件反事实扫描

固定：

```text
歌词
音素边界
F0
Singer
其他控制
```

只改变一个参数：

```text
-1.0
-0.5
 0.0
+0.5
+1.0
```

对输出计算目标代理：

$$
q_i(y)
$$

要求：

$$
q_i(y_{-1})\leq
q_i(y_{-0.5})\leq
q_i(y_0)\leq
q_i(y_{0.5})\leq
q_i(y_1)
$$

同时限制不该变化的参数：

$$
L_{\mathrm{cross}}
=
\sum_{j\notin Allowed(i)}
w_j
\left|
q_j(y_u)-q_j(y_0)
\right|
$$

这个方法比仅仅训练：

```text
真实音频 → 提取控制标签 → 重建真实音频
```

更接近你真正的控制目标。

为了减少训练计算：

```text
普通 batch：单次重建
约 10% batch：反事实双渲染
约 1%–5% batch：波形侧验证或监督
```

比例是建议初始值。

特别注意不能让网络通过破坏自然度来欺骗目标代理，需要同时保留发音、身份、谱包络和自然声音约束。

---

# 十七、参数系统还必须增加的工程能力

参数数量并不等于可控性。

真正接近成熟编辑器，需要一个完整的参数编译器。

## 17.1 每个参数都有明确的定义

```python
ParameterSpec:
    name
    unit
    minimum
    maximum
    neutral
    scope
    interpolation
    execution_layer
    combination_rule
    dependencies
    lock_priority
    confidence
    supported
```

例如：

```yaml
tone_shift:
  unit: semitone
  min: -6
  max: 6
  neutral: 0
  scope: frame
  layer: acoustic
  interpolation: monotone
  affects_physical_f0: false
  requires_trained_adapter: true
```

## 17.2 参数支持不同范围

```text
Project
Track
Phrase
Note
Mora
Phoneme
Frame
```

例如：

```text
Track:
    Breathiness +0.20

Phrase:
    Breathiness +0.10

Note:
    Breathiness -0.15

Frame curve:
    Breathiness +0.05
```

编译后结合实际参数的单位及组合规则获得最终轨。

音分和 dB 可以采用加性组合。

音色混合需要归一化权重。

物理概率需要有界转换。

音素时间则必须通过约束求解，而不是简单逐层叠加。

---

## 17.3 每个参数支持锁定

```text
AUTO
RELATIVE
ABSOLUTE
LOCKED
DISABLED
```

例如：

```text
F0 = LOCKED
Timing = LOCKED
Tension = RELATIVE
Breathiness = ABSOLUTE
Style = AUTO
```

无论选择什么 Vocal Mode、什么歌手、什么 Retake，都必须遵守锁定约束。

也要区分：

```text
未设置参数
```

和：

```text
用户显式设置参数为 0
```

因为用户设置气声为 0，可能表示完全关闭气声；而默认中性值 0 可能表示保留歌手原有气声。

这两种语义不能共享同一个没有额外状态的数值。

---

# 十八、我建议最终对外提供的参数面板

如果目标是达到 VOCALOID / Synthesizer V 参数覆盖，并在日语快歌编辑上形成优势，我建议第一版最终公开以下参数组。

## A. Pitch：音高

```text
Pitch Deviation
Pitch Bend Sensitivity
Pitch Correction
Pitch Drift

Portamento Duration
Portamento Position
Portamento Shape

Overshoot
Undershoot
Scoop
Fall
```

## B. Vibrato：颤音

```text
Depth
Rate
Delay
Attack
Release
Phase
Shape
Envelope
```

## C. Timing & Articulation：发音

```text
Phoneme Timing
Phoneme Strength
Consonant Velocity
Consonant Preutterance
Vowel Anchor
Closure Length
Plosive Timing
Plosive Strength
Geminate Strength
Nasal Duration
Legato
Reattack
Attack Strength
Release Strength
```

## D. Voice：音色

```text
Singer Identity
Timbre Strength
Cross Synthesis
Gender / Character
Tone Shift
Mouth Opening
Nasality
Brightness
Clearness
```

## E. Phonation：发声

```text
Effort / Power
Tension
Breathiness
Air
Voicing
Whisper
Roughness
Growl
Vocal Fry
```

## F. Style：演唱风格

```text
Vocal Mode Mix

Pitch Influence
Timing Influence
Pronunciation Influence
Timbre Influence

Expression
Retake
Humanization
```

## G. Mixing：输出

```text
Gain
Dynamics Envelope
Presence
Sibilance
EQ
De-esser
Pan
Compression
```

这已经有六十多个可定义的用户控制项。

但其中：

- 约三十多个由确定性计划与 DSP 负责；
- 一部分为多个底层参数的组合；
- 真正需要学习的基础神经声学维度约十二个；
- 特殊发声能力必须按数据与验收逐步开放。

**不需要训练六十个独立条件模型。**

也不能因为接口定义出来就宣称全部参数已经可用。

---

# 十九、建议最终冻结的技术架构

```text
                         Reference Audio
                                │
                         Singer Encoder
                                │
                      Singer / Style Compiler
                                │
                 ┌──────────────┴──────────────┐
                 │                             │
            Timbre Identity               Vocal Modes
                 │                             │
                 │                             ▼
乐谱 ──> Score Compiler ───────────────> Parameter Compiler
           │                                  │
           ├── Note Timeline                   ├── Pitch
           ├── Mora Timeline                   ├── Timing
           ├── Phoneme Timeline                ├── Articulation
           └── Event Timeline                  ├── Phonation
                                               └── Style
                         │
                         ▼
                  Immutable Render Plan
                         │
                         ▼
              Local Phoneme Transformer
                192 dim / 4 Layers
                         │
                         ▼
                   200 Hz Expansion
                         │
                         ▼
              Content Blocks 1 ~ 3
               + Articulation / Event
                         │
                      [Cache]
                         │
                         ▼
              Timbre Blocks 4 ~ 6
               + Speaker Identity
               + Cross Synthesis
               + Vocal Tract
               + Register
                         │
                      [Cache]
                         │
                         ▼
              High-Speed Blocks 1 ~ 3
               + Physical F0
               + Effort / Tension
               + Aspiration / Voicing
               + Attack / Release
               + Small Timbre Adapter
                         │
                         ▼
                     80 Mel
                         │
               Spectral Control DSP
                         │
                         ▼
               Frozen VAE-SiFiGAN
               + Source Control
                         │
                         ▼
                      24k WAV
                         │
                 Waveform Control
                         │
                         ▼
                 Phrase Render Cache
```

这套结构保留了你已完成的大部分系统，也为未来优化留出了足够空间。

---

# 二十、最终建议：下一次正式训练前究竟做什么

如果由我来制定当前仓库的最终执行计划，我会严格限制首轮修改范围。

## 必须在首次完整训练前完成

- [ ] 音素级局部 Attention，默认 `[6,8,8,10]`。
- [ ] 相对位置表示，不使用双向全局 Token。
- [ ] 音符、mora、音素、事件独立时间轴。
- [ ] 延迟音色注入，前三层内容，后三层音色。
- [ ] 高支路增加弱音色 Adapter。
- [ ] 200 Hz 音素绝对位置、相对位置、边界距离。
- [ ] 独立的物理 F0 与声区条件接口。
- [ ] 独立的 Gain 与 Effort。
- [ ] 独立的 VUV 与周期强度。
- [ ] 音素强度、爆破位置和释放事件条件。
- [ ] 预留声道组、声源组、风格组 Adapter。
- [ ] 冻结 VAE-SiFiGAN。
- [ ] 确定性乐句分段和缓存契约。
- [ ] 建立包含极短音素的固定验证集。

## 首次完整训练后再增加

- [ ] 复杂 Mouth Opening。
- [ ] 多人连续音色混合。
- [ ] Tone Shift 独立变化校准。
- [ ] 气声、周期、张力的反事实训练。
- [ ] Vocal Mode 预设和连续插值。
- [ ] Few-shot 专用音色 Adapter。
- [ ] 更细粒度局部重渲染。
- [ ] Growl、Vocal Fry 特殊声源。
- [ ] 多尺度架构优化。
- [ ] VAE latent 快速路径。

---

# 最后的结论

我认为你现在最需要避免的是两种倾向：

第一种是**为了强调可控性，试图将所有控制都交给 DSP**。这样容易得到可预测但缺乏真实发声变化的引擎。

第二种是**为了增加神经模型表现力，试图将所有参数都交给神经网络**。这样会重新失去拼接式引擎的可靠性。

最好的方案是将它们明确分工：

| 控制目标 | 最合适的执行者 |
|---|---|
| 什么时候唱 | 确定性时间编译器 |
| 唱什么音素 | 乐谱与发音事件系统 |
| 唱多高 | 显式 F0 |
| 颤音、滑音怎么变化 | 参数化曲线 |
| 谁在唱 | 神经音色条件 |
| 用什么声区唱 | 神经声区条件 |
| 用什么口型唱 | 音素相关声道模型 |
| 唱得多用力 | 声学发声模型 |
| 有多少气息、周期性 | 声学模型与激励系统 |
| 明暗和频谱微调 | mel / WAV DSP |
| 最终音量多大 | WAV DSP |
| 风格如何组合 | 参数编译器与小型 Style Adapter |

**你的模型最有价值的地方应该是学习真实发声规律，而不是学习如何执行加减乘除。**

我会以一次正式主干训练、若干次低成本 Adapter 训练为目标，选择局部音素 Attention、中期音色注入、独立声源声道条件和乐句级确定性渲染。这样未来即使不断增加参数，也不需要反复推翻主模型。

最终你做出来的应该是一台**可编程的神经人声乐器**：它能够像拼接式引擎一样接受精确指令，又能根据歌手身份、声区、发声力度和演唱方式，生成拼接式引擎难以穷举的连续声音变化。