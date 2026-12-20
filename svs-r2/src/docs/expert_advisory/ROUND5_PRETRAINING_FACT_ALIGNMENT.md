# 总结结论

这版计划已经接近可以正式训练，但在启动完整训练前，我建议先修正几处**事实口径和配置矛盾**。其中有三项属于 P0：

1. **参数规模对不上。**
2. **15h 路线实际数据量与名称不一致。**
3. **`score_layers=3` 与 `local_radius=[6,8,8,10]` 不一致。**

在不大幅改架构的前提下，我建议采用：

> **保留当前 200 Hz NAR 主干、音素级局部 Attention、冻结 VAE-SiFiGAN；增加硬音素/事件帧条件，延迟音色注入，移除不生效的 loss 声明，加入一个零初始化的小型 200 Hz 后端细化模块，并将严格控制与自然度增强分成两个分支。**

这样不会推翻现有仓库，能够明显提高：

- 极短音素执行；
- 音素边界稳定性；
- 音色条件的泛化；
- 输出平滑度；
- 后续连续控制扩展能力。

---

# 一、当前计划中必须先修正的事实问题

## 1. 参数规模算术不一致

当前表格写的是：

```text
全模型：25,369,887
声学侧可训练：3,307,548
冻结 VAE-SiFiGAN：20,684,574
```

但：

$$
3,307,548+20,684,574=23,992,122
$$

与全模型参数量的差额为：

$$
25,369,887-23,992,122=1,377,765
$$

因此当前表述不完整。差额很可能来自：

- speaker encoder；
- speaker projection；
- 额外冻结模块；
- 其他 embedding、统计量或辅助模块。

建议改成：

```text
全模型参数：25,369,887
其中：
  声学主干可训练：3,307,548
  VAE-SiFiGAN 冻结：20,684,574
  说话人/其他模块：1,377,765
```

但不要猜，应该由代码自动生成。

建议新增：

```bash
python scripts/count_params.py \
  --config config/15h.yaml \
  --device cpu \
  --json outputs/param_audit_15h.json
```

输出至少包括：

```json
{
  "total": 25369887,
  "trainable": 3307548,
  "frozen": 22062339,
  "vae_sifigan": 20684574,
  "speaker_encoder": null,
  "speaker_projection": null,
  "acoustic_decoder": null,
  "score_encoder": null,
  "auxiliary_heads": null,
  "by_module": {}
}
```

同时必须验证：

```text
sum(by_module) == total
trainable + frozen == total
```

如果 speaker encoder 使用外部权重但部署冻结，也应明确计入：

```text
全模型参数
部署常驻参数
训练可训练参数
部署额外一次性参数
```

这四个概念不要混用。

---

## 2. “15h 路线”实际数据量不清楚

当前数据表写的是：

```text
9072 段 / 28.61 h
全量口径标注 45.54 h / 有声 29.96 h
```

但训练计划称为：

```text
15h 路线
```

这必须解释清楚。

建议增加以下字段：

```yaml
dataset:
  source_manifest: ...
  selected_manifest: ...
  selected_segments: 9072
  selected_audio_hours: 28.61
  selected_voiced_hours: 29.96
  training_hours_by_valid_len: ...
  training_hours_by_voiced_mask: ...
  nominal_route_name: 15h
  route_name_basis: "historical subset name"
```

目前至少有四种可能口径：

1. 原始文件标注时长；
2. 有效 segment 时长；
3. 去除静音后的有声时长；
4. 实际被 sampler 消费的有效帧时长。

必须明确“15h”到底指什么。

如果当前 `manifest.jsonl` 实际包含 28.61 h，那么路线应改名为：

```text
28.6h labeled route
```

或者：

```text
15h-equivalent voiced route
```

但不能继续写成“15h 路线”而让读者以为只训练了 15 h。

建议新增脚本：

```bash
python scripts/report_manifest_stats.py \
  --manifest .../feat15h/manifest.jsonl \
  --out outputs/manifest_stats.json
```

输出：

```text
segments
raw_hours
valid_hours
voiced_hours
train_hours
val_hours
unique_tracks
unique_singers
hours_by_singer
hours_by_source
hours_by_alignment_level
hours_by_reference_is_target
```

---

## 3. `score_layers` 与 `local_radius` 不一致

当前架构写：

```text
score_layers=3（15h）
local_radius=[6,8,8,10]
```

但 3 层 ScoreEncoder 不应该有 4 个 Attention 半径。

必须二选一：

### 方案 A：15h 使用 3 层

```yaml
score_layers: 3
local_radius: [6, 8, 8]
```

### 方案 B：使用 4 层

```yaml
score_layers: 4
local_radius: [6, 8, 8, 10]
```

我建议 15h 版本采用方案 A：

```yaml
score_layers: 3
local_radius: [6, 8, 8]
```

原因：

- 15h 版本已经使用 `d_model=128`；
- 音素序列只有几百；
- 三层已经足够提供约 22 个音素的传播半径；
- 减少一次 Transformer block；
- 与当前轻量路线一致。

base 版本可以继续：

```yaml
score_layers: 4
local_radius: [6, 8, 8, 10]
```

必须加配置断言：

```python
assert len(local_radius) == score_layers
```

---

## 4. `max_valid_frames` 运行命令与配置冲突

配置写：

```text
max_valid_frames=12800
≈64 s
```

但复现命令覆盖：

```text
data.max_valid_frames=25600
```

25600 帧对应：

$$
25600/200=128s
$$

这又超过：

```text
max_segment_sec=60s
```

因此当前命令不是严格复现配置。

建议 15h 主训练固定为：

```bash
data.max_valid_frames=12800
```

如果确实要用 25600，应同时改：

```yaml
data:
  max_segment_sec: 128
  max_valid_frames: 25600
```

但从资源和稳定性角度，我建议首轮不要这么做。

推荐复现命令改为：

```bash
python scripts/04_joint_finetune.py \
  --config config/15h.yaml \
  --manifest .../feat15h/manifest.jsonl \
  --stats .../feat15h/stats.json \
  --device cuda \
  --steps 30000 \
  --allow-random-spk \
  --overrides \
    train.amp=true \
    train.amp_dtype=bf16 \
    train.batch_size=16 \
    train.grad_accum=1 \
    data.max_valid_frames=12800
```

但如果使用 `--allow-random-spk`，不得把该实验标记为 Zero-shot 音色结果。

---

## 5. 吞吐和训练时长不一致

当前有三组数字：

```text
8.0 it/s
6000 步耗时 1015.2 s
0.169 s/step
30000 步理论约 1 h
```

其中：

$$
1015.2/6000=0.1692s/step
$$

所以：

$$
30000\times0.1692=5076s
\approx84.6min
$$

而 8 it/s 对应：

$$
30000/8=3750s
\approx62.5min
$$

因此：

- 8.0 it/s 可能是纯训练 loop 吞吐；
- 0.169 s/step 可能包含验证、日志、保存或同步；
- 30000 步“约 1 h”不能直接由当前实测 wall time 得出。

建议报告：

```text
pure_train_step_time
wall_clock_step_time
validation_overhead
checkpoint_overhead
effective_it_per_second
```

正式预算应使用 wall-clock：

```text
6000 steps: 1015.2 s
30000 steps: approximately 84.6 min
```

再额外加：

```text
validation + checkpoint + startup overhead
```

我会给首轮完整训练预留：

```text
1.5–2.5 小时单卡 wall-clock
```

而不是写死“1 h”。

---

## 6. 6000 步历史结果不能与当前计划混写

当前写：

```text
early_stop_patience=0（15h）
历史实跑 6000 早停，best 在 step 2000
```

这两者必须明确区分。

建议改成：

```text
当前配置：
  max_steps=30000
  early_stop_patience=0

历史实验：
  实际训练至 step=6000
  采用旧配置 early_stop_patience=8
  best checkpoint=step 2000
  该结果不代表当前 HEAD 的最终结果
```

此外，`best 在 step 2000` 说明当前 `val_loss` 可能并不适合作为唯一模型选择标准，或者训练后期发生了过拟合/条件漂移。

建议首轮不使用自动早停，而保存：

```text
step 2000
step 5000
step 10000
step 15000
step 20000
step 30000
```

用统一离线评估脚本选择模型，而不是只看 `val_loss`。

---

# 二、我建议保持不变的部分

当前有几项方向是正确的，不建议为了追求“更自然”而推翻。

## 1. 保留 200 Hz 主干

200 Hz 对以下目标仍然有价值：

- 5 ms 时间可编辑；
- 极短音素；
- 边界定位；
- 快速 F0 变化；
- 颤音起止；
- 事件条件。

不要因为自然度问题退回 50 Hz 主干。

---

## 2. 保留音素级局部 Attention

当前使用：

```yaml
attention: local_bidirectional
local_radius: [6,8,8]
```

这一设计主要是为了：

- 局部归纳偏置；
- 未来增量渲染；
- 控制编辑影响范围；
- 避免整句隐式依赖。

但不要把它当成当前主要加速来源。

首轮只做一个对照：

```text
local attention
vs
full attention
```

使用 500–1500 步小规模测试即可，不要为此做两次完整训练。

如果：

- loss 差异小；
- 快歌指标不降；
- 编辑局部性更好；

就保留 local。

---

## 3. 保留冻结 VAE-SiFiGAN

当前冻结声码器是正确选择。

理由是：

- 15h 小数据不足以支撑声码器稳定微调；
- 声码器微调容易破坏 F0 控制；
- 目前主要瓶颈在声学模型、音色条件和控制契约；
- 训练成本更低；
- 结果更容易复现。

如果后续发现 GT mel 输入下声码器已经限制自然度，再单独研究 Adapter，不要在主训练里解冻完整声码器。

---

## 4. 保留 80 维 log-mel(dB) 主契约

当前目标域清晰：

```text
80-dim log-mel(dB)
24 kHz
hop=120
200 Hz
```

不要因为想加入更多控制而重新引入：

```text
mcep → mel
```

如果要辅助建模，可以增加：

- 5 维短时头；
- 事件头；
- 谱包络头；
- VAE latent 辅助头。

但不要改变部署主输出契约。

---

# 三、最小修改架构建议

我不建议此时引入 50 Hz 主干、MoE、扩散、全新声码器或完整风格网络。

首轮只增加三处。

---

## 3.1 增加硬音素与事件帧条件

当前 `frame_cond` 不能只依赖 coverage 混合的隐藏层。

建议在展开后额外拼接以下低维条件：

```text
hard_phoneme_embedding
previous_phoneme_embedding
next_phoneme_embedding
relative_position
elapsed_ms
remaining_ms
boundary_distance
articulation_class
```

最小版本可以只加入：

```text
phone_id_embedding: 16~32 dim
relative_position: 1
elapsed_ms: 1
remaining_ms: 1
boundary_distance: 2
articulation flags: 4~8
```

总增加约 24–48 维。

形式：

$$
c_t=
[c_t^{soft},
c_t^{hard},
u_t,
a_t,
r_t,
d_t,
e_t]
$$

其中：

- $$c_t^{soft}$$：当前覆盖率展开；
- $$c_t^{hard}$$：主要音素身份；
- $$u_t$$：音素内部相对位置；
- $$a_t$$：已过时间；
- $$r_t$$：剩余时间；
- $$d_t$$：边界距离；
- $$e_t$$：发音事件。

这项改动对极短音素的收益通常比再加一层 Transformer 更值得。

---

## 3.2 延迟音色注入，但不要完全移除高支路音色

建议首轮配置：

```yaml
speaker:
  inject_low_blocks: [false, false, false, true, true, true]
  inject_high_blocks: [false, false, true]
  adapter_rank: 8
  adapter_zero_identity: true
```

也就是：

```text
Low Block 1–3：内容、边界、F0，不注入 speaker
Low Block 4–6：加入 speaker FiLM
High Block 3：加入弱音色 Adapter
```

这样可以：

- 缓存前 3 个 low blocks；
- 让音素和边界更 speaker-agnostic；
- 让音色仍然有足够的中后层容量；
- 支持后续 Few-shot 只训练后段 Adapter。

但是，如果当前 `speaker_encoder` 仍是随机初始化，必须分开报告：

```text
random speaker condition
pretrained speaker condition
speaker disabled
```

不要把随机 speaker embedding 的结果称为 Zero-shot。

---

## 3.3 增加小型零初始化 Mel Detail Refiner

当前主干输出可能会出现：

- 元音过平；
- 边界过硬；
- 高频谱包络不连续；
- 短时细节不足；
- 低频主干和高速支路相加后的局部伪影。

可以在最终 mel 输出前加入一个很小的后端细化模块：

```text
AcousticDecoder output
        ↓
2 × depthwise-separable Conv1d residual block
        ↓
zero-init 80-dim residual projection
        ↓
final mel
```

建议：

```yaml
mel_refiner:
  enabled: true
  dim: 128
  blocks: 2
  kernel_size: 5
  dilation: [1, 2]
  dropout: 0.05
  zero_init_output: true
  event_gate: true
```

形式：

$$
\hat M=
M_{\mathrm{base}}
+g_{\mathrm{event}}\Delta M_{\mathrm{detail}}
$$

注意不能让它对所有帧无条件自由改写。

建议：

- 在边界、起音和短事件附近允许更强；
- 在稳定元音区只允许小残差；
- 不能读取或改变时间、F0 轨；
- 最终输出仍然只监督 mel。

这类模块参数量可以控制在几十万以内，比扩大整个 decoder 风险低很多。

---

# 四、Loss 方面的最小修改

## 4.1 当前实际生效 loss 要重新写清楚

15h lyric-only 实际生效的是：

```text
L1
LΔ1
LΔ2
Lshort
Lbnd
Lpitch
Lvoicing
Lduration
```

以下当前不生效或休眠：

```text
Ladv
Lbap
Lunc
Lssl
Ltension
```

建议文档将它们分成两张表：

### Active losses

```text
L1
LΔ1
LΔ2
Lshort
Lbnd
Lpitch
Lvoicing
Lduration
```

### Inactive / reserved losses

```text
Ladv: use_entry_adv=false
Lbap: bap_dim=0
Lunc: use_uncertainty=false
Lssl: lyric-only 不读取 ssl_units
Ltension: use_style_condition=false
```

否则读者会误以为当前模型已经使用了对抗、SSL、tension 和 BAP。

---

## 4.2 Duration loss 需要降级为辅助头

如果部署时用户输入的是确定音素时长，那么主渲染路径不应依赖 duration prediction。

建议：

```text
duration prediction:
  训练保留
  主路径不使用
  仅作为 timing planner 辅助
```

或者直接：

```yaml
duration_head:
  enabled: false
```

在严格模式下，必须满足：

$$
d_{\mathrm{render}}=d_{\mathrm{user}}
$$

不能因为 duration head 预测了另一个值而改变 200 Hz 展开。

如果保留 loss，建议把权重从：

```text
0.05
```

降为：

```text
0.01~0.02
```

或者仅在 `auto_duration=true` 时启用。

---

## 4.3 Boundary BCE 建议加入类别平衡

边界标签极度稀疏，当前：

$$
L_{\mathrm{bnd}}
=
\frac{1}{|M|}
\sum_t BCE(b_t,\hat b_t)
$$

容易被大量负帧主导。

最小修改有两个选择：

### 方案 A：正样本加权

```python
BCEWithLogitsLoss(pos_weight=...)
```

### 方案 B：正负分别归一化

$$
L_{\mathrm{bnd}}
=
\frac{1}{|M^+|}\sum_{t\in M^+}L_t
+
\lambda_-
\frac{1}{|M^-|}\sum_{t\in M^-}L_t
$$

我更建议方案 B，因为不同 batch 的边界数量差异较大。

另外，文档必须明确：

```text
radius=4 个 200 Hz 帧
```

不要只写：

```text
radius=1@50Hz→×4
```

防止实现者误解为半径 1 个 200 Hz 帧。

---

## 4.4 `Lshort` 的结构要写成确定事实

当前表中写：

```text
5 维：3 分带能量/RMS/谱通量
```

建议明确为：

```text
short_head output = [
  band_energy_low,
  band_energy_mid,
  band_energy_high,
  short_rms,
  spectral_flux
]
```

同时补充：

```text
window length
hop
frequency bands
target extraction code
mask
whether used at inference
```

例如：

```yaml
short_head:
  dim: 5
  bands_hz:
    - [0, 2000]
    - [2000, 6000]
    - [6000, 12000]
  rms_window_ms: ...
  flux_window_ms: ...
  inference_output: false
```

如果这些短时目标只是训练辅助头，部署导出时应该删除。

---

## 4.5 不建议现在加入波形级 loss

当前声码器冻结，若把 waveform loss 接进训练：

- 每步都需要跑声码器；
- 显存和训练时长增加；
- 梯度路径变长；
- 声码器误差可能污染声学模型；
- 15h 阶段的控制回归更难稳定。

当前先使用：

```text
mel L1
Δmel
Δ²mel
short event
boundary
F0
voicing
```

已经足够做第一轮。

如果后续自然度不足，优先给 5%–10% batch 做波形级验证，不要直接把 waveform loss 作为主损失。

---

# 五、如何在不牺牲可控性的情况下提升自然度

当前自然度提升应遵守一个原则：

> **所有新增自然度模块只能改谱包络和局部细节，不能改绝对时间、物理 F0 和锁定控制轨。**

## 推荐优先级

### 1. 数据和条件修正

优先于扩大模型：

- 加入硬音素 ID；
- 加入相邻音素；
- 加入音素内部位置；
- 加入边界距离；
- 加入发音类别；
- 修正短音素标签；
- 处理静音、促音、拨音。

这往往是自然度和咬字同时提升的最便宜方式。

### 2. 延迟音色注入

减少：

- 音色对内容路径的污染；
- speaker embedding 过拟合；
- 参考音色导致的音高/发音漂移。

### 3. 小型 Mel Refiner

只做局部谱细化。

### 4. 后期风格 Adapter

冻结基础渲染器，只训练：

```text
phonation adapter
style adapter
timbre adapter
```

不要为了自然度重新训练全部主干。

### 5. 只在必要时做声码器 Adapter

必须先验证：

```text
GT mel → frozen VAE-SiFiGAN
```

如果 GT mel 已经自然度不足，才考虑声码器适配。

---

# 六、控制参数应该如何分层

当前项目的方向是正确的，但建议把参数明确分成四类，而不是全部称为“旋钮”。

---

## A. 严格确定性控制：不交给神经网络预测

这些控制应直接进入 RenderPlan。

### 音高

```text
MIDI pitch
fine tune
pitch bend
pitch correction
portamento
scoop
fall
overshoot
undershoot
vibrato depth
vibrato rate
vibrato delay
vibrato attack/release
```

最终形成：

$$
F_0^{physical}(t)
$$

声学模型只能消费它，不能修改它。

---

### 时间

```text
phoneme start
phoneme end
consonant duration
preutterance
vowel anchor
closure duration
plosive timing
geminate duration
nasal duration
reattack
legato
```

最终形成：

```text
phoneme_timeline
event_timeline
```

模型不能改写它。

---

### 纯输出混音

```text
gain
volume envelope
pan
fade
limiter
compressor
reverb
delay
stereo width
```

这些适合 WAV 后处理，不要浪费神经模型容量。

---

## B. Mel 域控制：适合确定性或半确定性处理

```text
brightness
spectral tilt
presence
sibilance
consonant boost
low/high color
fine timbre correction
```

但要注意：

- 亮度修改后需要做能量补偿；
- formant 不能简单按 mel bin 平移；
- 不能让 DSP 改变 F0；
- 不要在清音和有声段使用完全相同的规则。

---

## C. 声学主干必须学习的控制

这些无法可靠地只靠后处理完成：

```text
effort
tension
register
tone shift
mouth opening
nasality
phonation
periodicity
aspiration
roughness
growl
vocal fry
articulation strength
attack strength
release strength
```

最小首版建议只开放：

```text
effort
register
phonation_balance
articulation_strength
attack_strength
vocal_tract_shape
```

内部可以逐渐拆成：

```text
tension
aspiration
periodicity
mouth_opening
nasality
roughness
```

不要一开始就给用户开放所有参数。

---

## D. 组合型高级参数

```text
Vocal Mode
Expression
Emotion
Style
Cross Synthesis
Timbre Strength
```

这些不应直接对应一个独立神经条件，而应编译为多个底层控制：

$$
c(t)=
c_{\mathrm{explicit}}(t)
+
P_{\mathrm{mode}}z_{\mathrm{mode}}
+
A_{\mathrm{style}}(t)
$$

例如 `Power` 可以编译为：

```text
effort +0.35
tension +0.20
attack_strength +0.25
brightness +0.10
aspiration -0.10
```

这比为每一个 mode 训练一个独立模型更节省资源，也更容易做到连续插值。

---

# 七、当前版本最适合的控制接口

建议先实现以下内部条件组：

```python
AcousticCondition:
    # 严格控制
    physical_f0
    voicing_policy
    phoneme_position
    boundary_distance
    articulation_event

    # 声道
    vocal_tract_shape
    register
    mouth_opening

    # 声源
    effort
    tension
    periodicity
    aspiration
    roughness

    # 身份
    speaker_embedding
    timbre_strength

    # 高层风格
    style_residual
```

但是 15h 首轮实际训练只启用：

```python
active:
    physical_f0
    voicing_policy
    phoneme_position
    articulation_event
    speaker_embedding
    effort
    articulation_strength
```

其余接口可以预留，但标记：

```text
implemented interface
not trained
not enabled
```

这比现在把 `tension`、`ssl`、`adv`、`bap` 都写进 loss 表但实际关闭更清楚。

---

# 八、数据切分建议

当前没有独立 test 集，这是一个明显缺口。

## 1. 至少建立三种固定切分

### Track split

同歌手不同歌曲：

```text
train 80%
val   10%
test  10%
```

用于普通泛化。

### Singer split

整名歌手留出：

```text
train singers
val singers
test singers
```

用于 Zero-shot 音色。

但目前只有 5 名歌手时，测试统计会非常不稳定。可以先做：

```text
leave-one-singer-out
```

然后报告每位歌手结果，而不是只报平均值。

### Source split

按数据集来源留出：

```text
train: 部分数据集
test: 某个完整来源
```

用于检测数据集风格泄漏。

---

## 2. 增强数据必须继承原始 split

例如：

```text
track_001 原始版本 → train
track_001 变速版本 → train
track_001 移调版本 → train
```

不能让派生版本进入 val 或 test。

建议在 manifest 中加入：

```json
{
  "source_track_id": "...",
  "augmentation_parent_id": "...",
  "split_group": "...",
  "split": "train"
}
```

并加入断言：

```python
assert split(source_track_id) == split(augmented_sample)
```

---

# 九、speaker 相关的最重要建议

当前命令使用：

```text
--allow-random-spk
```

这对于功能冒烟可以接受，但对于主模型质量判断不应该接受。

建议正式训练分成三条明确路线：

## Route A：无 speaker 条件基线

```text
speaker disabled
```

目标：

- 测试纯乐谱和声学主干；
- 作为控制性基线；
- 不宣称 Zero-shot。

## Route B：预训练 speaker encoder

```text
speaker encoder frozen
speaker projection trainable
```

这是正式 Zero-shot 路线。

## Route C：随机 speaker embedding

只用于：

```text
代码打通
维度检查
梯度检查
CPU smoke
```

不能用于质量结论。

最终报告必须明确：

```text
Route C 结果不计入 Zero-shot 结论。
```

---

# 十、训练流程建议：最小修改版

## Phase 0：不训练

先运行：

```bash
python scripts/smoke_test.py \
  --config config/smoke.yaml
```

当前应保持：

```text
151/151
15/15
```

另外新增：

```bash
python scripts/count_params.py ...
python scripts/report_manifest_stats.py ...
python scripts/check_repro_contract.py ...
```

## Phase 1：短功能训练

```text
数据：30–60 分钟
步数：1000–1500
```

检查：

- mel 是否下降；
- F0 是否利用；
- boundary 是否不坍缩；
- short head 是否有梯度；
- speaker 条件是否有梯度；
- 30–60 ms 音素是否被抹掉；
- duration 是否偷偷改变严格时间；
- `valid_len` 是否正确。

## Phase 2：正式声学训练

当前建议：

```yaml
train:
  max_steps: 30000
  early_stop_patience: 0
  save_every: 1000
  eval_every: 500
  batch_size: 16
  grad_accum: 1
  amp: true
  amp_dtype: bf16
  lr: 1.0e-4
  weight_decay: 0.01
  grad_clip: 1.0
```

但应统一使用：

```yaml
data:
  max_valid_frames: 12800
```

正式训练保存：

```text
step_2000
step_5000
step_10000
step_15000
step_20000
step_30000
```

## Phase 3：冻结基础模型，单独训练控制和音色

```text
冻结：
  ScoreEncoder
  Timing
  Low Block 1–3
  VAE-SiFiGAN

训练：
  Low Block 4–6 的 speaker adapter
  high branch timbre adapter
  phonation adapter
  style adapter
```

这样可以在不重训整个模型的情况下探索：

- speaker 注入位置；
- timbre rank；
- tension；
- effort;
- breathiness;
- register;
- Vocal Mode。

---

# 十一、当前训练时长的更可靠估计

按你提供的实际 wall-clock：

```text
6000 步 = 1015.2 秒
```

则：

$$
0.1692s/step
$$

### 30000 步纯训练估计

$$
30000\times0.1692
=5076s
\approx84.6min
$$

加上：

- 启动；
- 评估；
- checkpoint；
- 数据预取；
- 日志；
- 最终导出；

建议预算：

```text
约 1.5–2.5 小时 / 单卡
```

如果使用纯训练吞吐 8 it/s，则理论下限约：

```text
1.04 小时
```

但不能用理论吞吐替代 wall-clock。

### 建议最终报告三项

```text
理论训练时间：约 1.04 h
历史 wall-clock 外推：约 1.41 h
工程预算：约 1.5–2.5 h
```

如果加入每步波形级身份 loss，时间可能显著增加，不应混入这个估计。

---

# 十二、最终推荐配置

这是我认为当前版本最小且值得实施的修改方案。

```yaml
model:
  score_layers: 3
  score_dim: 128
  score_heads: 4
  score_ffn: 384
  local_attention: true
  local_radius: [6, 8, 8]

  use_abs_pos_emb: false
  relative_bias: true

  acoustic:
    dec_dim: 128
    n_resblocks: 6
    high_layers: 4
    res_dropout: 0.05

  frame_condition:
    hard_phoneme: true
    prev_next_phoneme: true
    relative_position: true
    elapsed_ms: true
    remaining_ms: true
    boundary_distance: true
    articulation_event: true

  speaker:
    enabled: true
    pretrained_required: true
    inject_low_blocks: [false, false, false, true, true, true]
    inject_high_blocks: [false, false, true]
    adapter_rank: 8
    zero_identity: true

  mel_refiner:
    enabled: true
    blocks: 2
    dim: 128
    zero_init_output: true
    event_gate: true

  duration:
    strict_render_uses_input: true
    prediction_is_auxiliary: true

  vocoder:
    frozen: true
    deterministic: true

loss:
  l1: 1.0
  delta1: 0.1
  delta2: 0.03
  short: 0.1
  boundary: 1.0
  pitch: 0.5
  voicing: 0.5
  duration_aux: 0.01
  adv: 0.0
  bap: 0.0
  uncertainty: 0.0
  ssl: 0.0
  tension: 0.0
```

这不是最终最优配置，但它：

- 不改变 200 Hz 主契约；
- 不改变 80 mel 输出；
- 不解冻声码器；
- 不引入扩散；
- 不引入复杂 MoE；
- 不增加大的训练成本；
- 对短音素、音色解耦和自然度都有直接帮助；
- 为后续连续控制预留了清晰接口。

---

# 最终判断

当前计划的主要问题不是模型太小，也不是训练步数不够，而是**文档事实、配置实际值和实验结论还没有完全对齐**。

在正式训练前，优先修复：

1. 参数统计；
2. 数据时长口径；
3. ScoreEncoder 层数和 radius；
4. `max_valid_frames`；
5. 实际 wall-clock；
6. active/inactive loss；
7. 独立 test；
8. speaker encoder 路线；
9. 短时辅助头定义；
10. 训练与部署时间条件是否严格一致。

模型架构方面，我建议：

> **保留当前主干，只增加硬音素/事件条件、延迟音色注入和零初始化 Mel Refiner。**

控制系统方面，我建议：

> **时间、物理 F0、增益、颤音、滑音等严格参数由确定性编译器/DSP负责；effort、tension、register、mouth opening、phonation、roughness 等真实发声参数由声学主干或后段 Adapter 负责；brightness、presence、EQ 等频谱微调放在 mel/WAV 层。**

这样可以在最小修改下同时提高：

- 指令遵循；
- 极短音素可靠性；
- Zero-shot 扩展能力；
- 输出自然度；
- 训练复现性；
- 后续参数控制的可扩展性。

最重要的是，不要把当前的 151/151 冒烟门、15/15 控制门和 6000 步历史 loss 直接当成模型已经达到目标的证据。它们说明工程链路基本可靠，但真正需要继续验证的是：

```text
30–60 ms 音素是否保留
预测 F0 是否严格执行
speaker 条件是否真的被使用
未见歌手是否保持身份
后期自然度增强是否不破坏控制
局部编辑是否保持影响范围
```

这几个指标才是下一阶段最值得投入资源的地方。
