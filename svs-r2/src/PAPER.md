# 可控性优先的全 200 Hz 非自回归乐谱驱动歌声合成系统：设计与实现

> 本文按仓库当前训练代码与当前实现口径（`README.md`、`EXPERT_IMPROVEMENT_PLAN.md`）撰写。所有架构、超参、损失与流程均可在代码中逐条核对；未经验证的性能一律留白，不作宣称。

## 摘要

我们描述一个面向"严格指令遵循、丰富可控参数、零样本音色克隆"三种目标的非自回归（non-autoregressive, NAR）乐谱驱动歌声合成（score-driven SVS）系统。与以自然度（MOS）为单一优化目标的主流方案不同，本系统把**可控性与指令遵循**列为第一优先级，MOS 仅作自然度参考。系统的主干运行在 **200 Hz（5 ms 帧率）**，音素时长与边界可落到任意 5 ms 格点；声学解码器直接输出 **80 维 log-mel(dB)**，与下游声码器输入域同域，从而避免了以往 mcep→mel 的有损桥接。声码器采用 **VAE-SiFiGAN**（20.68 M 预训练参数，后验编码器 16 层 WaveNet → 30 维隐变量 → 源-滤波解码器），训练用重参数采样并施加 KL-to-prior 锚定，推理用后验均值保证确定性。系统提供六个人工可调旋钮：五个确定性 DSP（能量、明亮度、共振峰、颤音、气声）与一个学习式 FiLM 张力（tension，默认关闭）；零位严格恒等。音色条件由 256 维自监督说话人编码器提供，部署期冻结以支持零样本克隆，无参考音频时回退默认音色。我们给出数据契约、乐谱编码、覆盖率加权时长展开、200 Hz 边界监督、损失组合、分阶段课程与训练正确性保障的完整实现口径，并报告当前验证状态（主冒烟门 114/114、控制门 15/15）与诚实留白（真实 800 h 训练、听感 ABX、ROSVOT 日语验证、tension 输出侧扫描等尚未验收）。

**关键词**：歌声合成；非自回归；乐谱驱动；可控性；200 Hz 时序；VAE-SiFiGAN；零样本音色克隆；指令遵循

---

## 1 引言

乐谱驱动歌声合成的目标是把一份乐谱（音素序列 + 每个音素的时长 + 音符音高 MIDI）渲染为歌声波形，同时让用户对音高、时长、音色与演唱技巧进行精细控制。主流神经方法以自回归建模或隐式韵律学习追求自然度，但可控性往往只能通过后验编辑实现，难以保证"改一个音高就精确偏移相应音分""缩短一个音素边界就移动相应毫秒"。

本文将可控性作为一等公民，提出并实现一个**非自回归、乐谱驱动、显式 F0、双入口共享解码器**的 SVS 系统。其设计取舍可概括如下：

1. **指令遵循优先，MOS 仅参考**：验收以客观指令遵循指标（音分/毫秒单调性、旋钮串扰、零样本 ABX）为主，不把自然度作为唯一目标；接受默认无参输出偏合成。
2. **全 200 Hz 主干**：音素展开、边界监督与声学输出统一在 200 Hz，避免 50 Hz 主干带来的 20 ms 量化瓶颈；短音符（促音、极短辅音）与音高拐点可被精确表达。
3. **声码器同域**：声学目标与声码器输入同为 80 维 log-mel(dB)，不做有损特征桥接，重建损失直接监督声码器实际消费的量。
4. **确定性优先的可控性**：五个旋钮用确定性 DSP 在 mel/F0/激励域实现，天然单调、构造性低串扰；第六个张力旋钮才用学习式 FiLM 且默认关闭。
5. **零样本音色优先**：256 维自监督说话人编码器在部署期冻结，避免记忆训练歌手；无参考音频时回退默认音色。

本文的组织：第 2 节给出系统总览与设计约束；第 3 节说明数据表示；第 4 节详述模型各模块；第 5 节给出训练目标、课程与优化配置；第 6 节报告验证体系与当前状态；第 7 节列局限与留白；第 8 节总结。

---

## 2 系统总览

### 2.1 设计目标与硬约束

| 目标 | 实现取向 |
| --- | --- |
| 严格听谱、短音符精确 | 200 Hz 音素展开与边界头；F0 偏移可置零；真值时长曝光 |
| 丰富参数 + 严格遵循 | 5 个确定性 DSP + 1 个学习式 tension；零位恒等；输入/输出侧都测 |
| 零样本克隆 | 自监督说话人编码器，部署期冻结；窄瓶颈 + 入口对抗防泄漏 |
| 不引入推理扩散 | 声学解码与声码器均为前馈；推理用后验均值、无采样随机性 |

不变项：非自回归、乐谱驱动、显式 F0、保留大规模解码器预训练路线、部署只走歌词入口、不引入推理扩散。数据分离由用户离线完成，不在本系统内实现。

### 2.2 整体架构

系统由五条主线构成，训练期双入口、部署期单入口：

```text
[训练]
音频入口: SSL单元(50Hz) ──AudioEntry──> content ──上采样──┐
                                                        ├──> 共享解码器.forward_200 ──> 80维 log-mel(dB)
歌词入口: (音素,时长,音高) ──ScoreEncoder(4层Transformer)──┘         │
                                    └──> 200Hz边界头 / F0头 / 清浊头 / 时长头
参考音频 ──自监督说话人编码器(冻结)──> 256维 spk ──FiLM──> 解码器
80维 mel + 连续F0 ──VAE-SiFiGAN──> 24kHz波形 ──48k高频旁路──> 48kHz波形

[部署]
乐谱 + 参考音频 ──> 歌词入口 ──> 解码器 ──> VAE-SiFiGAN ──> (可选48k旁路) ──> 波形
```

关键模块与配置（`config/base.yaml`，实现见 `svs/`）：

| 模块 | 实现文件 | 关键配置 |
| --- | --- | --- |
| 乐谱编码 | `svs/models/score_encoder.py` | 4 层 Transformer，`d_model=192`，4 头，FFN=512，dropout 0.1 |
| 时序展开与边界 | `svs/models/timing.py` | 200 Hz 覆盖率加权展开；`boundary_radius=1`（50 Hz 帧）×4 |
| 声学解码 | `svs/models/acoustic_decoder.py` | 6 个 1D 残差主干 + 3 个 F0 条件高速支路块，`dec_dim=192` |
| 音色编码 | `svs/models/speaker_encoder.py` | ECAPA 风格，`spk_dim=256`，部署期冻结 |
| 声码器 | `svs/models/vae_vocoder.py` | VAE-SiFiGAN，20.68 M，80 维 dB 输入，30 维 latent |
| 高频旁路 | `svs/models/highfreq.py` | sinc 上采样 + Linkwitz-Riley 互补掩码频域交叉淡化 |
| 控制渲染 | `svs/models/control_render.py` | 5 个确定性 DSP；`tension` 见 `style_condition.py` |
| 判别器 | `svs/models/discriminator.py` | UnivNet MPD + MRD |

### 2.3 帧率与字段契约

- 采样率 24 kHz，hop=120 → **200 Hz 帧率**（5 ms/帧）；n_fft=win=1024，80 个 mel 频带，fmin=0、fmax=12 kHz。
- 数据集以毫秒落盘音素时长，读取端按 `mel_frame_rate=200` 转换为 200 Hz 帧数；`valid_len` 为 200 Hz 有效帧数，所有损失按有效段掩码计算。
- 元数据单一真源：manifest/npz 承载 `track_id`、`seg_duration_hours`、`start_sample`、`valid_len`、`reference_is_target` 等字段；`reference_is_target` 作为 `[B]` 标量进 batch，供评测过滤自参考样本。

---

## 3 数据表示与特征

### 3.1 声学目标域：80 维 log-mel(dB)

声学目标是 **80 维 log-mel(dB)**，采用 librosa 口径

$$
M_{k,t}=20\log_{10}\!\big(\mathrm{clip}(\mathrm{mel}_{k,t},\,10^{-7})\big),
$$

由 vendored 提取器（`third_party/vaesifigan/utils/features.py`）产出：24 kHz、70 Hz 高通 FIR、n_fft=1024（hann）、hop=120、reflect padding。该域与 VAE-SiFiGAN 原生输入逐位一致。历史 A 路线的 43 维 WORLD mcep+bap 现仅作审计与控制反演标签保留在 npz 中，不进重建损失；`bap_dim=0`、`mcep_dim=80`，旧 `lam_bap` 为有意保留的死配置（恒乘零）。

**不做 mcep→mel 桥接**：VAE-SiFiGAN 是 SiFi-GAN 的直接迭代且自带预训练，先降级到 mcep 再升维到 mel 属不可逆、口径错配，无收益，故明确取消。

### 3.2 乐谱与 F0 表示

乐谱三元组为 `(phn_id, phn_dur, note_pitch)`：`phn_id` 为音素索引（0 为 padding/pau），`phn_dur` 为 200 Hz 帧数（允许小数），`note_pitch` 为 MIDI（0=rest）。F0 以谱面音高为骨架，由网络预测小幅对数偏移：

$$
f_t = \begin{cases}
b(p_t)\,e^{\,a\tanh(\eta_t)}, & p_t>0,\\
0, & p_t=0,
\end{cases}
\qquad b(p)=440\cdot 2^{(p-69)/12},
$$

其中 `f0_expr_scale=a=0.12`（约 ±2 半音的表达空间）。严格模式（`strict_pitch`）将偏移置零，使音高精确等于谱面；颤音/滑音仍可由推理期 `vibrato` 旋钮叠加。清浊由独立 head 给出并在 rest 帧门控为零。

### 3.3 统计量单一真源

VAE 的 `logmsp_mean/logmsp_scale` 与权重 sha256 存于版本管理的 `config/vae_stats.json`（由 `scripts/export_vae_stats.py` 导出，`svs/utils/vae_stats.py` 统一读取），不得放在 `outputs/`。解码器把它注册为 buffer 随 checkpoint 走；声码器构造时断言其逐位等于 checkpoint buffer 且 sha256 一致（`VAESiFiGANWrapper._assert_stats_consistency`）。部署路径缺统计量直接抛错，不静默回退 0/1。

---

## 4 模型方法

### 4.1 乐谱编码器（ScoreEncoder）

`ScoreEncoder` 把音素级乐谱编码为帧级内容。音素嵌入与音高投影相加并加位置嵌入：

$$
h_i^{0}=\mathrm{Emb}(\mathrm{phn}_i)+\mathrm{Linear}(p_i)+\mathrm{PE}_i,
$$

经 4 层带 `key_padding_mask` 的 Transformer 编码后，接四个轻量 head：时长（softplus+1，bias 初始化到典型音素时长以保持初始损失量级）、F0 偏移、清浊 logits、以及自带边界标签。编码同时输出 `frame_hidden`、`pitch_frames` 供展开与严格模式使用。

### 4.2 200 Hz 覆盖率加权音素展开与边界

`expand_200hz` 把音素级隐藏序列展开到 200 Hz 帧级条件。给定每个音素的帧数 $d_i$，累积帧 $c_i=\sum_{j\le i}d_j$。采用**累积取整分配**保证总帧数 $=\mathrm{round}(\sum_i d_i)$：

$$
n_i=\mathrm{round}(c_i)-\mathrm{round}(c_{i-1}).
$$

对每个音素边界，在帧 $f=\lfloor c_i\rfloor$ 写入覆盖率加权混合：

$$
\mathbf{o}_{f}= \alpha\,\mathbf{h}_i+(1-\alpha)\,\mathbf{h}_{i+1},\qquad \alpha=c_i-\lfloor c_i\rfloor .
$$

这使边界移动在 200 Hz 声学特征上连续可测——缩短音素 30 ms 即 −6 帧，不再被 50 Hz 的 20 ms 量化抹掉。对相邻亚帧音素（多个边界落到同一帧）的稀有情形，用区间 $[c_{j-1},c_j)$ 与 $[f,f+1)$ 的精确 overlap 加权重算，避免丢失中间音素。实现全向量化（无 Python 循环、无 `.item()` 同步点），CPU 单次由 11.7 ms 降至 0.48 ms。

`boundary_target_200` 在 200 Hz 直接构造边界软标签：边界中心为 $\mathrm{round}(c_i)$，半径 `radius=4` 帧（±20 ms，对应配置 `boundary_radius=1` 的 50 Hz 帧 × 4），用差分数组向量化写入并取累积和；只保留两侧均有效、且中心落在 `total_frames` 内的边界，排除右补零造成的句末伪边界。

### 4.3 声学解码器（AcousticDecoder）

主干运行于 200 Hz。音色 embedding 经小投影后以 FiLM 注入残差主干；F0 条件由半音（/48 归一）、清浊、以及**仅双侧有声帧保留**的半音差分三通道构成，经卷积编码后注入高速支路：

$$
\mathbf{h}=\mathrm{ResBlocks}_{6}(\mathbf{c}_{200},\,\mathrm{FiLM}(\mathrm{spk})),\qquad
\mathbf{h}_2=\mathrm{ResBlocks}_{3}(\mathrm{Conv}(\mathbf{h}),\,\mathrm{FiLM}(\mathrm{cond}_{f0})).
$$

两条支路分别投影到 80 维后相加得到归一化域特征 $\mathbf{f}=\mathrm{low}(\mathbf{h})+\mathrm{high}(\mathbf{h}_2)$，再精确反归一化到 dB 对外输出：

$$
\hat{M}=\mathbf{f}\odot\mathbf{s}+\boldsymbol{\mu}.
$$

所有输出头 `act=False`（无界线性），避免 SiLU 下界（−0.2785）与 dB 值域不相交导致训练卡死。内部在归一化域预测（`O(1)`、各频带配平），对外输出 dB；fp32 仿射往返误差 <1e-3（非逐位无损）。边界头挂在 200 Hz 高速支路 $\mathbf{h}_2$ 上，输出 `[B,T200]` logits，仅在训练期使用。可选的不确定度头默认关闭。

### 4.4 自监督说话人编码器

`SelfSupervisedSpeakerEncoder` 为 ECAPA 风格：三层逐通道翻倍的 Conv1d+BN+SiLU、SE 通道注意力、mean+std 统计池化、线性投影 + LayerNorm，输出 L2 归一化 256 维 embedding。LayerNorm（而非 BN）保证 B=1 单参考推理稳定。训练期解冻微调（`01d_train_speaker.py`：AAM-softmax + SupCon + EMA 自蒸馏），部署期冻结随模型导出，避免记忆训练歌手、保持零样本泛化；可选从 WeSpeaker/CAM++/ECAPA 权重按键名与形状匹配初始化（`weights_only=True` 防 pickle 执行）。无参考音频时回退训练歌手平均 embedding（默认音色）。

为防止音色经 SSL 内容路径泄漏，部署保留 64 维窄瓶颈、入口梯度反转判别器（`EntryDiscriminator`，`grl_alpha=0.1`），训练参考取同人异句。

### 4.5 VAE-SiFiGAN 声码器

`VAESiFiGANWrapper` 包装上游 VAE-SiFiGAN（MIT，20,684,574 参数），对外接口与旧 SiFi-GAN 完全一致，故 SVSSystem/训练/推理/冒烟无需改签名。链路为：

$$
\hat M \xrightarrow{(\cdot-\mu)/\sigma} \mathrm{PosteriorEncoder}_{16\,\mathrm{WaveNet}}
\rightarrow (\mu_z,\sigma_z) \rightarrow z \rightarrow \mathrm{SiFiGAN\ decoder}(s(\mathrm{cf0}),z,d)\rightarrow \hat x .
$$

关键口径：

- **连续 F0**：清音帧按有声帧线性插值（`continuous_f0`，与上游 `to_continuous_f0` 逐位对齐；首尾用端值填充，单有声帧整段常数）。
- **正弦激励**：逐采样相位累加，$\mathrm{radians}=(\mathrm{interp}(\mathrm{cf0})/f_s)\bmod 1$，$\phi_t=\sum_{k\le t}2\pi\,\mathrm{radians}_k$，$s_t=\sin(\phi_t)\cdot\text{sine\_amp}$；按 2π 取余并支持 `phase_state` 分块续接。
- **F0 自适应膨胀**：$d_\ell=f_s/(df_\ell\cdot \mathrm{cf0})$（float64 计算，`cf0=0` 时取 1），逐层 repeat 到采样率。
- **训练重参数、推理后验均值**：$z=\mu_z+\epsilon\sigma_z$（训练），$z=\mu_z$（推理，`infer_block` 强制确定性），保证可导且推理无随机性。
- **KL 锚定**：对 $z\sim\mathcal N(\mu_z,\sigma_z^2)$ 施加 $\mathcal L_{\mathrm{KL}}=\tfrac12\sum(\mu_z^2+\sigma_z^2-1-2\log\sigma_z)$，按 `valid_len` 帧级掩码，防 `logs` 分支无约束漂移（`voc_lam_kl=0.01`）。
- 统计量 fp32 标准化，分块长度严格等于 $T\cdot\mathrm{hop}$，长度不符直接报错，禁止静默 pad/truncate。

有意偏离上游：线性 F0 上采样且不做上游的 20 Hz 平滑；时变 F0 下相对上游 sine 分量 $max|\Delta|\approx2.3\times10^{-3}$（已实测记录）。

### 4.6 48 kHz 高频补全旁路

在 24 kHz 主干之上叠加一条窄带旁路，目标 12–24 kHz。流程：sinc 上采样到 48 kHz → 两路分别 STFT → **Linkwitz-Riley 互补掩码**频域交叉淡化（$M_{\mathrm{low}}+M_{\mathrm{high}}=1$，4/8 阶 Butterworth 级联，交叉 10/12 kHz）→ iSTFT。禁止时域直加（相位/延迟不对齐会在交叉频率产生抵消凹陷）。双模：有源模式直接借源音频 48 kHz 高频（相位天然对齐）；无源模式由 32 K 参数轻量生成器（`LightHighFreqGenerator`，输出层零初始化）预测，训练以对齐的 48 kHz 目标监督并含时域对齐损失。无源部署须先训练 `highfreq_gen.pt` 并配置 `generator_ckpt`，否则生成器零输出=不补高频（推理端明确告警）。

### 4.7 可控参数机制

六个旋钮，signed `[-1,1]`、中性值 0，中性时逐位恒等：

| 旋钮 | 作用点 | 满量程 | 实现 |
| --- | --- | --- | --- |
| energy | mel(dB) | ±12 dB | dB 域加常数（=线性域乘常数），不 clip 以保持正交 |
| brightness | mel(dB) | ±6 dB 斜率 | 沿 mel bin 的零均值线性斜率，整体均值不变 |
| formant | mel(dB) | ±6 bin | 谱包络沿 mel 轴平移；逐帧减均值再插值再加回，能量零串扰 |
| vibrato | F0 | ±60 cents @5.5 Hz | cents 域加性正弦调制，仅有声帧生效 |
| breathiness | 激励 | 80% 噪声 | 噪声按激励 RMS 归一后线性混合；走 sine/noise scale 钩子 |
| tension | 主干/支路 FiLM | 学习式 | `StyleCondition` 零初始化（ControlNet 式），默认关闭 |

dB 域的加性/插值操作保证单调性且不破坏 VAE 归一化先验。前三个 mel 旋钮刻意不做硬 clip——否则高频 bin 堆到上界会抬高亮度代理，制造伪串扰（实测能量→亮度串扰由 47.7% 消除）。tension 为唯一学习式旋钮，因训练标签因果方向与推理相反，**默认关闭**，须经 Step6 显式训练并在输出侧以"同谱不同 tension"扫描验收后再开启。

---

## 5 训练方法

### 5.1 损失函数

**声学侧**（Step1/2/3）：

- 声学重建：归一化域 masked L1，$\mathcal L_{\mathrm{rec}}=\frac{1}{|\mathcal M|D}\sum_{t\in\mathcal M}\sum_k\big|\frac{\hat M-\mu}{s}-\frac{M-\mu}{s}\big|=\frac{1}{|\mathcal M|D}\sum_{t\in\mathcal M}\sum_k\big|\frac{\hat M-M}{s}\big|$；统计量来自 VAE checkpoint 同源的 `vae_mean/vae_scale`（注：此式已按专家指正修正，代码实现 `(p-μ)/s-(t-μ)/s` 与该式一致）。
- onset 加权：在 boundary 邻域 ±2 帧把起点区误差权重设为 $1+\text{boost}=3$，强化短音符/边界响应。
- 动态损失：$\mathcal L_{\Delta}$（一阶）与 $\mathcal L_{\Delta^2}$（二阶）时间差分 L1，约束 onset 变化与短音符加速度；对常数与线性斜率不敏感，故不与能量旋钮冲突（权重各 0.1）。
- 辅助损失：时长在 log 帧数空间 MSE（避免原始帧数 MSE 主导，$O(10^4)$ → $O(1)$）；F0 只在真值有声帧监督（半音/12 归一）；清浊 BCEWithLogits 按 `valid_len` 掩码（实测全帧 1.127 vs 掩码 0.127）；边界 BCE `[B,T200]` × `[B,T200]`（修复过广播成 `[B,B,T]` 的缺陷）；入口对抗 GRL（0.3）。
- 权重：`lam_f0=0.5`、`lam_bnd=1.0`、`lam_ssl=0.3`、`lam_adv=0.3`、`grl_alpha=0.1`。

**声码器侧**（Step 07）：

$$
\mathcal L_{G}= \lambda_{mel}\mathcal L_{\mathrm{mel}}+\lambda_{adv}\mathcal L_{\mathrm{LSGAN}}+\lambda_{fm}\mathcal L_{FM}+\lambda_{KL}\mathcal L_{\mathrm{KL}},
$$

其中 $\lambda_{mel}=45$（归一化 log-mel L1）、$\lambda_{adv}=1$（LSGAN/MSE）、$\lambda_{fm}=2$、$\lambda_{KL}=0.01$、**无 wav L1**；源正则 $\lambda_{res}=0$（VAE 激励叠加该正则与预训练先验冲突，关闭）。生成器/判别器的 mel 与对抗损失均按 `valid_len` 逐条有效段截断（不再吃整段 padding）。

### 5.2 分阶段训练课程

| 阶段 | 数据 | 内容 | 冻结/可训 |
| --- | --- | --- | --- |
| 01d 音色编码器 | 800 h 无标 | AAM + SupCon + EMA 自蒸馏 | 编码器可训 |
| 07 声码器 | 最干净 10–20 h | VAE-SiFiGAN 微调（warmup/disc/joint/all 四阶段） | G/D 交替，joint 冻结 D |
| Step1 (02) 解码器预训练 | 800 h 中高质量桶 | SSL→200 Hz content→80 维 mel 重建 | 冻结乐谱/歌词入口与判别器；解码器可训 |
| Step2 (03) 歌词桥接 | 50 h 伪精标 | 冻结解码器，训歌词入口匹配教师表征 + 200 Hz 边界 | 解码器 `.eval()` 真冻结，仅入口+边界头 |
| Step3 (04) 联合微调 | 50 h + 仅乐谱批次 | 解冻；混仅乐谱；真值 F0/音素概率线性退火到 0 | 全链路，早停看仅乐谱验证损失 |
| Step6 (06b) 控制 | 50 h + 反演控制 | tension FiLM 训练（零位恒等 + 对比项） | 冻结主干，只训控制层 |

三段语义要点：Step1 走 `forward_audio_200`，使预算最大的预训练阶段产出的主干与 Step2/3/部署**完全同构**（旧 50 Hz 路径两路径 L1 差 7.6×、RF 660 vs 180 ms，已废弃）；Step2 用音频入口教师表征（冻结、上采样到 200 Hz）蒸馏歌词入口；Step3 的 `f0_override` 语义保证 score 只前向一次，解码条件与辅助监督同源。Stage-J `voc_pred_mel_mix` 支持在声码器微调中把 GT mel 逐步替换为声学模型预测 mel，弥合 train/infer 分布差（声学模型 eval/frozen）。

### 5.3 优化与工程配置

| 对象 | 优化器 | LR / 调度 | 其他 |
| --- | --- | --- | --- |
| 声学 Step1/2/3 | AdamW(0.9, 0.999), wd=0.01 | 1e-4（Step3 ×0.5），warmup 1500 + cosine→0.1× | bf16 AMP、grad_clip 1.0、累积、早停 + best ckpt + keep-last-3 |
| 声码器 G/D | Adam(0.5, 0.9), wd=0 | 分层 `source=5e-5`、`filter=1e-4`，CosineAnnealingLR（$T_{\max}=\lceil steps/accum\rceil$） | grad_norm 10、EMA 0.999、三阶段 warmup/disc/joint |
| 音色编码器 | AdamW | warmup + cosine | AAM + SupCon + EMA，BN buffer 同步 |

`max_steps=100000`、`val_frac=0.1`（`val_split_mode=track`，可切 singer 做零样本证据）、`eval_every=1000`、`early_stop_patience=8`、`save_every=2000`、`bucket_by_length` 按 `valid_len` 分桶减少 padding。声学侧 warmup+cosine+早停三项承诺均由 `svs/train/scheduler.py` 与 `Trainer` 兑现并加门。

### 5.4 训练正确性保障

多轮独立审查实测确认并修复了以下"只有真实数据才触发"的缺陷，均加反向门：可训参数未进 optimizer（trainable 与 optimizer 参数一致性断言、分组互斥验证）、验证集是训练集子集、F0 损失无清浊掩码、冻结模块 `.eval()` 未生效、padding 伪边界、清浊掩码量级失衡、边界 BCE 广播错误、取模导致 speaker id 坍缩（改连续映射 + `singer_id` 回退）、外部 `phn_id` 越界（`phn_full.max() >= n_phonemes` 硬报错）、空标签段照常落 npz（跳过并计数）。任何真实缺陷都遵循"实测确认 → 修复 → 门覆盖 → 文档同步 → 提交"闭环，不成立项以实测推翻并记录，不虚构修复。

---

## 6 实验设置与验证

### 6.1 验证体系

验证分三层，均由 `scripts/smoke_test.py` 与 `scripts/10a_verify_controls.py` 承载：

1. **结构/数值门**：主冒烟门 **123/123**、控制门 **15/15**，无 FAIL/SKIP；覆盖 VAE wrapper（20.68 M、80 维、输出长 $T\cdot120$、可导、分块 RMS<2e−3、对比真实上游 sine）、200 Hz 展开守恒与边界精度、数据域与统计量一致性、各训练脚本端到端跑通，以及专家轮次新增门（词表分离、帧条件、F0 三档、控制语义、音色原型/Adapter、短时辅助头、15h 配置）。
2. **可控性门**：零位恒等（max|diff|=0）、单调性、串扰、极端档不崩；`10a --enrich` 按 `dur_unit` 把 ms 转帧。
3. **指令遵循客观门**：G6-auto 用合成压力数据、以预测 mel 能量包络互相关位移测量 onset/边界移动位置误差，30/40/50/60/80 ms 分桶 P50/P95 ≤ 5 ms，已通过；+50 cents 音高编辑与 onset 分桶 P50/P95 的训练后指标待真实权重。

端到端 01d/02/03/04/05/06b/07/08/09/00b 合成路径全部跑通。声码器权重（82 MB）已从 ModelScope 镜像 `syxppp/vae-sifigan-svs` 提供下载，sha256 由 `svs/utils/vae_stats.py` 校验。

### 6.2 当前状态小结

| 维度 | 状态 |
| --- | --- |
| 主干 / 声码器 | 全 200 Hz；VAE-SiFiGAN 80 维 dB + 连续 F0，无 mcep→mel bridge；统计量单一真源 |
| 控制 | 5 个确定性 DSP 已接线；tension 默认关闭、训后再开 |
| 门 | 主 123/123、控制 15/15 |
| 音色编码器 | 代码已实现（256 维自监督）+ 多参考聚合/音素原型库/低秩 Adapter 模块；无真实 800 h 训练权重 |
| 乐谱链 ROSVOT | 外部门禁（`--align-cmd`），仓库内未接入 |

---

## 7 局限与诚实留白

本系统是**实现完整、验证分层**的工程成果，以下项目尚无真实训练/听辨证据，均明确留白而非宣称达成：

- **真实 800 h 训练与听感 ABX**：未进行，所有性能预期均为条件预测；`09_eval` 目前是结构代理指标，不能替代母语者听写 ABX。
- **ROSVOT 日语验证**：ROSVOT 在中文训练、论文仅验证跨语言到英文，日语未验证；Step0 需以 GTSinger/CC0 人工标注片段做日语 note accuracy 门禁，不达标回退 pyshiro + RMVPE + 1 h 人工校准。
- **zero-shot 音色 ABX**：编码器代码已就位但未在真实数据上训练，未见歌手相似度未验收。
- **tension 输出侧**：训练标签因果方向与推理相反，可能被学成"目标慢变量旁路编码"；维持默认关闭，须输出侧 held-out 扫描验收。
- **G6-listen**：日语母语者 mora 听写/促音漏听/元音起点误差需真实日语对齐数据与母语者，不因 G6-auto 通过而宣称整体通过。
- **48 kHz 实时性**：RT P99/underrun 未实测；40 ms 现场 MIDI 档需流式卷积缓存，首版不宣称。
- **默认音色回退**、训练后客观指令遵循指标（Q14/Q16）属后续外向门，非代码回归。

---

## 8 结论

我们给出一个可控性优先的全 200 Hz 非自回归乐谱驱动 SVS 系统的完整设计与实现：以 200 Hz 覆盖率加权展开与边界监督保障短音符与指令精度；以 80 维 log-mel(dB) 同域输出与 VAE-SiFiGAN（KL 锚定、后验均值推理）消除有损桥接并保证波形生成质量；以五个确定性 DSP 加一个学习式 FiLM 提供丰富且正交的控制；以冻结的自监督说话人编码器支持零样本克隆。系统在工程层完整、门体系分层通过（主 123/123、控制 15/15），并在数据契约、训练正确性与部署口径上做了大量实测驱动的修复。真实大规模训练、听感 ABX 与若干训练后验收项仍是后续工作，本文按实现现状如实记录，不作超出证据的宣称。

---

## 9 专家评审后的架构修订（2026-12-16）

两位资深 SVS 专家的两轮建议已原样存档于 `docs/expert_advisory/`，整合路线见 `EXPERT_IMPROVEMENT_PLAN.md`。核心原则从「接受大量控制条件的声学预测模型」转为**确定性乐谱执行器 + 受约束神经渲染器**，并采纳「15 h 精标学唱法 + 2–5 h 多歌手无标学音色 + 冻结预训练音色编码器 + 音素条件原型库 + 低秩 Timbre Adapter + 可选教师音色差异蒸馏」的最优解。本轮已落地的代码级修订：

- **音素词表**：PAD=0 / SIL=1 / PAU=2 / BR=3 / CL=4 / N=5 分离，有效静音不再与无效填充共享语义（兼容旧数据 `0+dur>0`）。
- **帧条件与硬身份**：`ScoreEncoder` 增加硬音素身份 + 前/后音素嵌入 + 音素内相对位置 + 绝对 elapsed/remaining ms + 起止/短音素事件 + 指数时间基（17 维），零初始化末层保持初始行为；`pitch_frames` 改为硬时间索引，禁止 rest(0)→note 的覆盖率混合。
- **F0 权限**：三档 Strict 0 / Assisted ±25 cents（默认）/ Natural ±50 cents，推理端硬钳制；08 支持 `--f0-mode` 与 `--strict-pitch`。
- **控制语义**：Brightness 做线性能量代理补偿；Formant 改为平滑包络平移 + 残差保真 + 帧均值守恒；Vibrato 新增独立 depth/rate/phase/delay/attack/release（保留旧接口）；Breathiness 改等功率混合；新增波形域精确 `gain_db`（与 mel 域 energy 分离）。
- **音色最优解模块**：`svs/models/timbre.py` 提供多参考加权聚合、音素×音区原型库（置信度回退）、低秩 `TimbreAdapter`（基础歌手结构恒等、强度线性可调）；解码器可选接入。
- **短时瞬态监督**：`ShortTimeAuxHead` 预测分带能量/短窗 RMS/正向谱通量（mel 域代理），02/03/04 接入短时损失，缓解 42.67 ms 分析窗对短音素的抹平。
- **训练与资源配置**：VAE-SiFiGAN 默认冻结（`vocoder.frozen: true`，07 默认跳过，`--unfreeze` 才微调）；48 kHz 旁路默认暂停；新增轻量 `config/15h.yaml`（128 维、30k 步上限、eval 500、lr 2e-4、spk frozen、冻结声码器）。
- **验收工具**：`scripts/12_control_benchmark.py` 覆盖硬约束（长度/零位/确定性/Strict F0）、编辑局部性与旋钮响应矩阵；主冒烟扩为 127/127、控制门 15/15。

- **第三轮系统优化（2026-12-16 晚）**：依据第三份专家意见（`docs/expert_advisory/ROUND3_LLM_RUNTIME_OPTIMIZATION.md`，评估见 `EXPERT_IMPROVEMENT_PLAN.md` §7）落地 Round 1 子集：分阶段运行时基准 `bench_runtime.py`；`compile_singer` 静态音色编译（预计算 spk embedding 与低主干 FiLM）；`RenderCache` L0 歌手/L1 乐谱分层缓存（内容哈希失效，`infer(cache=...)`）；Transformer `need_weights=False` 走 SDPA 快速路径；`LengthBucketSampler` 有效帧预算组批（12800 帧≈64 s）。多尺度 50/200 主干、直接 latent 预测、事件稀疏计算、CUDA Graph/编译等需真实训练或 GPU 实测，保留为后续消融，不改现有全 200 Hz 契约。
- **第四轮架构定型（2026-12-17）**：依据 `docs/expert_advisory/ROUND4_ARCHITECTURE_FREEZE_AND_CONTROLS.md`（评估见 `EXPERT_IMPROVEMENT_PLAN.md` §8），ScoreEncoder 改为音素级**局部双向 Attention**（默认半径 `[6,8,8,10]`，无全局 token，相对位置偏置，关闭全曲绝对位置）；AcousticDecoder 改为**中期延迟音色注入**（6 个 low block 前 3 个仅内容、第 4 块起注入 Speaker FiLM），高支路启用 rank=8 低秩 TimbreAdapter（零门控、mask 隔离）；新增**乐句级确定性渲染**（`split_phrase_spans` + `SVSSystem.infer_phrased` + `RenderCache` phrase 存储，08 `--phrase-mode`）与 `ParameterSpec` 参数契约骨架。15h 声学侧实测 3,307,548 参数（仍 2–6M 预算内）。主 smoke 127/127、控制门 15/15。12 维神经声学控制、Tone Shift 双音高轨、Mouth Opening、Vocal Modes 等需训练/标签/输出侧验收，明确列为延后，不宣称可用。

**诚实边界**：上述改动是架构与工程落地；专家给出的全部性能数字（零样本 COS>0.70、F0 误差 P50/P95、音素召回等）仍需真实 15 h / 多歌手数据训练与听感 ABX 验收，本文与仓库均未宣称达标。

---

## 参考文献

1. Ogita, K. *VAE-SiFiGAN*（github.com/zodiac-18/VAE-SiFiGAN, MIT）——本系统声码器上游，20.68 M 预训练权重。
2. Chomeyama. *SiFi-GAN* ——源-滤波并行声码器谱系，VAE-SiFiGAN 的直接前身。
3. RickyL-2000 et al. *ROSVOT*（ACL 2024, MIT）——歌声 MIDI/边界自动标注，日语验证为外部门禁。
4. Desplanques, B., Thienpondt, J., Demuynck, K. *ECAPA-TDNN* ——说话人编码器骨干风格来源。
5. WeSpeaker / CAM++ ——可选说话人预训练权重来源。
6. Jang, W. et al. *UnivNet* ——多分辨率 + 多周期判别器（MPD/MRD）。
7. Deng, J. et al. *ArcFace / AAM-softmax* ——说话人分类角度间隔损失。
8. Khosla, P. et al. *Supervised Contrastive Learning* ——同簇/同曲正样本对比损失。
9. Linkwitz, S., Riley, P. ——互补交叉滤波器（flat-summation），用于 48 kHz 频域高频拼接。

> 注：以上为方法出处与项目内实际引用的组件，未给出页码/编号以避免不准确引用；完整 vendored 许可见各 `third_party/` 子目录与仓库根 `LICENSE`。
