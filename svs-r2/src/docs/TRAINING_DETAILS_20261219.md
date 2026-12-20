# 训练细节与结果（2026-12-19 BW-1 首轮）— 供外部评审

> **版本边界声明（二次评审 2026-12-19 晚）**：
> - **§1–§9 是 patch 之前 6000 步早停实验的历史记录**（旧课程 `step>=total//4`、
>   `early_stop_patience=8`、旧日志键 `mcep_l1`、验证强制预测 F0）。**这些数字不能用于评价
>   当前实现**——课程、日志口径、早停、验证指标已在 §10 / §11 修改，且当前尚无 patch 后重训结果。
> - **§10 是实验 0/1 的基础设施整改**（已落地、但只经 CPU smoke 回归，不代表真实数据/GPU 结论）。
> - **§11 是二次评审 P0/P1 的语义门修复**（dB 反归一化、F0 单位、ref 真值审计、参数审计误报等）。
> - 任何 Go/No-Go 判断必须等 **patch 后真实重训 ≥12000 步** 的四条件/分源/分歌手/分 fallback 表。

本文把**数据、处理、模型、损失函数、优化与 LR、结果**逐项写清，便于请他人判断如何改进。
所有数值来自两条路径：`config/15h.yaml` + `scripts/04_joint_finetune.py` 实际代码，以及
SCNet BW-1 上的真实训练日志（6000 步早停）。部署环境见 `docs/HPC_BW_20261219.md`。

---

## 0. 任务定义

**乐谱驱动（score-driven）非自回归歌声合成**。输入只有乐谱侧条件（音素序列 + 音素时长 + 音符音高），
输出 80 维 log-mel(dB) 声学特征（24 kHz / 200 Hz 帧率），再由**冻结**的 VAE-SiFiGAN 声码器还原波形。

- 训练脚本：`scripts/04_joint_finetune.py`（15h 路线下 Step1+Step3 合并，纯 lyric-only，不读 SSL 单元）
- 配置：`config/15h.yaml`
- 模型规模（2026-12-20 当前 HEAD 实测，`scripts/count_params.py --mode train|deploy`）：全模型 **25,435,738** 参数（含冻结 VAE-SiFiGAN 20,684,574；Mel Refiner 68,342），可训练 **2,919,283**、冻结 **22,516,455**；部署导出常驻 **24,300,265**（缓存 speaker embedding 时运行图 **23,853,769**，speaker encoder 446,496 为一次性）。历史快照 25.37 M / 声学侧 3.31 M 为整改前口径，不再作为当前值。

## 1. 数据

### 1.1 来源与规模

| 源 | 曲目数 | 说明 |
|---|---:|---|
| GTSinger-Japanese | 2000 | 日语精标，48 kHz，有 phoneme 级对齐（`presegmented=1`，不再切分） |
| Namine-ritsu-singing-db | 380 | 波音リツ，HTS label（100 ns 单位） |
| jaCappella | 250 | 阿卡贝拉，需按主导音高拟合对齐偏移 |
| PJS_corpus_ver1.1 | 100 | PJS 手工标注 |
| ONIKU_KURUMI_UTAGOE_DB | 56 | |
| Kiritan_singing | 50 | |
| JSUT-song | 26 | |
| **合计输入** | **2862 曲目** | |
| **切分后训练段** | **9072 段 / 28.61 小时** | 20 s 乐句切分放大（见 §1.3） |

预处理产物：`/work1/share/henley979/svs-data/feat15h/{npz,manifest.jsonl,stats.json}`（9072 个 npz，约 23 GB）
数据契约门（`20_validate_unified.py --check-ja-parts-f0`）：**0 FAIL**。
空标签段跳过：**0**。

### 1.2 音频与特征

| 项 | 值 |
|---|---|
| 采样率 | 24 000 Hz（原始 48 kHz 用 **scipy.signal.resample_poly 多相滤波**抗混叠降采样） |
| 帧移 / 窗长 / FFT | hop 120（5 ms）/ win 1024 / n_fft 1024 |
| Mel | 80 维，`f_min=0`，`f_max=12000`，**功率谱 L1 幅度（power=1.0）**，`normalized=True`，HTK mel scale，`norm=None` |
| 声学目标 | **80 维 log-mel(dB)**，200 Hz（`mel_frame_rate`） |
| 审计标签（不进重建损失） | WORLD `mcep 40 维`、`bap 3 维`（仅审计/控制反演） |
| F0 / voicing | WORLD `dio` + `stonemask`，200 Hz |
| 控制量 | 6 维（能量/音高偏移/亮度/气声/张力/颤音），50 Hz（`ds_factor=4`） |
| 音色参考 | `ref_mel`：**同人异句**参考；缺失时回退目标自身并告警（本次日志有出现） |

### 1.3 切分规则（`01_extract_features.py: phrase_segments_from_align`）

按静音段切乐句：`segment_sec=20.0`、`min_silence_sec=0.25`、`edge_silence_sec=0.3`、
`max_segment_sec=60.0`；超长乐句优先在 pause 中点切，其次音素边界。
`presegmented=1` 的样本（GTSinger 2000 条）整段不切。

切分后段长分布（200 Hz 帧）：P5 604 / P25 1435 / **P50 2216** / P75 3204 / P95 3901，均值 2270
→ 约 **3.0 s / 7.2 s / 11.1 s / 16.0 s / 19.5 s**，均值 11.35 s。

### 1.4 归一化统计（`stats.json`，全量 9072 段拟合）

- `acoustic_mean[:3] = [-60.75, -62.62, -61.14]`，`acoustic_std[:3] = [14.54, 14.32, 16.13]`（80 维，逐带）
- `controls_p01 = [-0.868, -22.487, 0.061, 0.0, 0.0, -21.449]`
- `controls_p99 = [1.176, -8.7e-12, 0.208, 222.93, 7.8125, -4.457]`
- 控制量用 **1%/99% 百分位**归一化（`fit_control_normalizer`，scale 下限 1e-3）
- 声学域归一化用 **VAE 的 `logmsp_mean/scale` 单一真源**（`config/vae_stats.json`），不是上面那组 WORLD 统计量

### 1.5 划分

`val_frac=0.1`、`val_split_mode=track`（**曲目级留出**：同一首歌的分段不会跨 train/val）。
验证集禁增广。`augment_enabled=false`（本轮无增广）。

## 2. 模型

| 模块 | 配置 |
|---|---|
| 主干宽度 | `d_model=128`，`low_rate=50`，`high_rate=200`，`ds_factor=4` |
| 乐谱编码器 | 3 层 Transformer，4 头，FFN 384，dropout 0.1，**局部双向注意力** `local_radius=[6,8,8]`（单侧音素半径，第五轮方案A：3层=3半径；base 仍为 4层 `[6,8,8,10]`），相对位置偏置，无绝对位置编码 |
| 时长头 | 音素级，`dur_init_frames=25`，监督在 **log 帧空间** |
| 声学解码器 | 200 Hz：6 个 ResBlock（kernel 5, dropout 0.05）+ 96 维 4 层卷积上采样支路，`dec_dim=128` |
| 边界头 | `boundary_radius=1`，200 Hz，BCE |
| F0 | `f0_mode=assisted`，`f0_expr_scale=0.0145`（乐谱音高 + 预测残差） |
| 音色 | `spk_dim=256`，`spk_enc_channels=128`，`spk_mode=frozen`；低块第 4 层起 FiLM 注入；低秩 Adapter `timbre_rank=8` |
| 短时辅助头 | 5 维（分带能量 / 短窗 RMS / 正向谱通量） |
| 声码器 | VAE-SiFiGAN，**冻结**，`use_lora=true`(rank 8)，`first_layer_reinit=true` |
| 判别器 | UnivNet（本轮 `use_entry_adv=false`，**不启用**） |
| 不确定度头 | `use_uncertainty=false`（**关闭**） |
| 扩散 | `use_diffusion=false` |

## 3. 训练课程（condition scheduling）

> ⚠️ **历史实现（patch 前）**：下表是 6000 步早停那轮的实际课程。当前实现已改为
> §10.1 的绝对步数连续概率，旧表仅供解释历史 val 轨迹，不代表当前代码。

原始实验配置：`max_steps=30000`；原始课程时间轴：`total=30000`，`step` 从 0 起（**历史值，非当前配置**）：

| 机制 | 规则 |
|---|---|
| **仅乐谱批次**（score_only） | `step >= total//4` 且 `step % 3 == 0` → 用预测 F0/时长、跳过音频入口；**前 25% 步只用配对批次** |
| 用预测时长 | 概率 `p_dur = schedule_prob(step, total, gt_phn_start=1.0, gt_phn_end=0.0)` 线性退火到 0 |
| 用预测 F0 | `step >= total//4` 且（`step % 4 == 0` 或 `p_f0 < 0.5 且 step%2==0`）；前 25% 步禁用 |
| 验证口径 | `eval_use_pred_dur=false`（用 GT 时长）、**强制预测 F0**（部署同构）、`_force_score_only=true` |

## 4. 损失函数（完整公式）

代码位置：`scripts/04_joint_finetune.py: make_step_fn()`、`svs/train/losses.py`、
`svs/models/score_encoder.py: auxiliary_losses()`

```
L_total = L_mel + λ_bnd · L_bnd + λ_f0 · ( L_f0 + L_voicing + 0.1 · L_dur )

L_mel   = L_L1 + λ_Δ1 · L_Δ1 + λ_Δ2 · L_Δ2 + λ_short · L_short
```

### 4.1 各项定义

| 项 | 定义 | 权重（15h） |
|---|---|---:|
| `L_L1` | 80 维 log-mel(dB) 在 **VAE 归一化域** `(x-μ)/σ` 的 **masked L1**（按 `valid_len` 掩码，按通道平均） | 1.0 |
| `L_Δ1` | 一阶时间差分 L1（同样归一化域，相邻帧掩码相乘） | `λ_Δ1 = lam_delta = 0.1` |
| `L_Δ2` | 二阶时间差分 L1（归一化域） | `λ_Δ2 = lam_delta2 = 0.03` |
| `L_short` | 5 维短时辅助头 vs `short_time_targets(mel)` 的 **SmoothL1**（masked） | `λ_short = lam_short = 0.1`（`use_short_loss=true`） |
| `L_bnd` | 200 Hz 边界标签 `BCEWithLogits`（masked，`boundary_radius=1` 平滑） | `λ_bnd = lam_bnd = 1.0` |
| `L_f0` | `MSE( f0_pred_semitone/12 , f0_gt_semitone/12 )`，**仅 GT 浊音帧且有效帧** | `λ_f0 = lam_f0 = 0.5` |
| `L_voicing` | `BCEWithLogits(voicing_logits, voicing_gt)`，**仅有效帧**（padding 不计） | 同上 ×0.5 |
| `L_dur` | `MSE( log(dur_pred) , log(dur_gt) )`，**仅有效音素** | 同上 ×0.5×0.1 = 0.05 |
| `L_adv`（GRL） | 音频入口对抗（判别器） | `λ_adv=0.3` → **本轮不启用**（`use_entry_adv=false`） |
| `L_bap` | 旧 43 维 mcep+bap 路径 | `λ_bap=5.0` → **不生效**（`bap_dim=0`） |
| `L_unc` | 不确定度 NLL 正则 | `λ_unc=0.1` → **不生效**（`use_uncertainty=false`） |
| `L_ssl` | SSL 单元交叉熵 | `λ_ssl=0.3` → **不启用**（15h lyric-only） |

### 4.2 设计意图（便于评审判断合理性）

- **归一化域 L1**：dB 静音 −140 dB 与有声 −20 dB 不再等权，逐带配平，避免静音主导
- **Δ1/Δ2**：对常数与线性斜率不敏感 → 只约束"变化"和"加速度"，不与能量/音高旋钮冲突，
  覆盖起音、极短辅音的时序细节
- **短时辅助头**：显式给分带能量/短窗 RMS/谱通量监督，补 L1 对瞬态不敏感的问题
- **F0 只在浊音帧算、用半音/12**：避免 `f0_to_semitone(0)=0` 造成 5 个八度量级不可约损失
- **dur 在 log 空间**：原始帧数 MSE 会让时长项占损失 96.9–99%、梯度是 mel 的 126 倍（历史事故）

## 5. 优化与 LR

| 项 | 值 |
|---|---|
| 优化器 | AdamW |
| 基础 LR | **2e-4**（`lr`），声学侧主干 |
| weight decay | 0.01 |
| LR 日程 | **warmup 500 步线性 → cosine 衰减到 `min_lr_ratio × lr = 2e-5`** |
| 梯度裁剪 | `clip_grad_norm_` 全局范数 **1.0** |
| 混合精度 | **AMP bf16**（本轮 CLI 开启；`15h.yaml` 默认 `amp: false`），bf16 无 GradScaler |
| batch（本轮） | **`batch_size=16`，`grad_accum=1`，`max_valid_frames=25600`** |
| batch（yaml 原值） | `batch_size=8`，`grad_accum=2`，`max_valid_frames=12800` |
| 有效帧/update | 本轮约 **22.5 k 帧**；原配置约 21.5 k（2×10.75 k）→ **两者等价，故 LR 日程与步数语义不变** |
| 分桶 | `bucket_by_length=true`（按 `valid_len` 贪心组批，减少 padding） |
| 日志/保存 | `log_every=20`、`save_every=1000`、`keep_last_k=3`、`eval_every=500` |
| 早停 | 历史实验值：`early_stop_patience=8`（连续 8 次评估无改善即停）；当前 patch：`0`（关闭）|
| epochs | 每 update ≈82 s 有效音频 → 30000 步 ≈ 35 遍数据（yaml 注释口径） |

> 为什么改 batch：按真实段长分布，`bs=8/cap=12800` 分桶后微批**平均只有 4.73 条 / 10 750 帧（≈54 s）**，
> 对 64 GB 卡明显偏空。改为 `bs=16/cap=25600/accum=1` 保持每 update 有效帧不变，只减少每步开销。
> 稳态实测从 3.7 it/s 提升到 **8.0 it/s**。

## 6. 训练结果（真实 6000 步，早停）

| 项 | 值 |
|---|---|
| 硬件 | BW-1 **单卡** 64 GB，AMP bf16 |
| 步数 | **6000 / 30000**（早停） |
| 早停原因 | `step 6000: val 连续 8 次未改善 (best=1.3078)` |
| **best 验证指标** | **1.3078**（best.pt 存于 **step 2000**） |
| 总耗时 | **1015.2 s**（16.9 min），`0.169 s/step` |

### 6.1 验证指标轨迹（每 500 步）

| step | best 更新后的 val（仅乐谱条件 mel 重建，归一化域 L1） |
|---:|---:|
| 500 | 1.5695 |
| 1000 | 1.3536 |
| 1500 | 1.3348 |
| **2000** | **1.3078 ← best** |
| 2500–6000 | 未再改善（8 次） |

### 6.2 训练损失轨迹

| step | loss | acoustic | boundary | mcep_l1 | delta_l1 | delta2_l1 | short_aux |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.5638 | 1.2206 | 0.7242 | 0.9262 | 0.1014 | 0.0823 | 2.8173 |
| 500 | 1.3251 | 0.7358 | 0.0829 | 0.6828 | 0.1185 | 0.1398 | 0.3699 |
| 4060 | 0.9267 | 0.5908 | 0.0248 | — | — | — | — |
| **6000** | **1.4998** | **0.4760** | **0.0263** | **0.4450** | **0.0921** | **0.0988** | **0.1886** |

> 注意口径：日志里的 `acoustic` 不是纯重建 L1，而是 **`L_mel` 总和**（含 `λ_Δ1·L_Δ1 + λ_Δ2·L_Δ2 + λ_short·L_short`）；
> 同时 `paired_mel` 被赋成同一个值（`04_joint_finetune.py`），这也是为什么 6000 步 `acoustic=0.476` 而总 `loss=1.4998`
> —— 差值主要来自 `λ_bnd·L_bnd` 与 `λ_f0·(...)`。这是**历史指标命名缺陷**；当前日志主键已由 `mcep_l1`
> 改为 `mel_l1`（旧键保留同值别名），并成对记录 `*_raw/*_weighted`，评审请以 §10.2 的新口径为准。

## 7. 评审视角：已知的薄弱点（建议从这里问）

1. **早停太早**：best 在 step 2000（总预算 30000 的 6.7%），随后 5000 步平台。三种可能，需外部判断优先级：
   - LR 偏大（2e-4 + bs 16），后段 cosine 尚未降到低位就已早停
   - 数据量（28.6 h）与 3.31 M 可训练参数不匹配（当前 HEAD 可训练 2.92 M），容量不是瓶颈而是优化/正则
   - 课程在 step 7500 才引入"仅乐谱批次"，但 6000 步就停了 → **课程未真正执行**（验证一直用仅乐谱条件，训练侧未对齐，造成 val 与 train 分布不一致）
2. **音色编码器随机初始化**（`--allow-random-spk`，E2-02 未闭合）→ 音色未学，可能占用容量
3. **审计标签未用于训练**：mcep/bap 只记录不监督（`bap_dim=0`），控制反演依赖它们，但声学损失只用 mel
4. **无增广**（`augment_enabled=false`），`dur_jitter/pitch_bend` 未启用
5. **无 GAN、无声码器微调**（声码器全程冻结，只训声学侧）
6. **不确定度头关闭**（`use_uncertainty=false`），`lam_unc` 是死配置
7. **验证指标可解释性弱**：归一化域 L1，未换算回 dB，也没有 MCD/F0 RMSE/听感代理
8. **指标命名混淆**：`acoustic` = `L_mel` 总和、`paired_mel` 与 `score_only_mel` 同值（§6.2 说明）
9. **`04` 末尾打印 `0.0000`**：`history["score_only_mel"]` 为空时 `sum([])/max(1,0)`，与 `best_val_metric=1.3078` 矛盾（显示 bug）

## 8. 复现/续训

```bash
# 完整复现（BW-1，单卡）
bash scripts/hpc_bw/run_train_bw.sh
# 等价命令
run_py scripts/04_joint_finetune.py --config 15h \
  --manifest .../feat15h/manifest.jsonl --stats .../feat15h/stats.json \
  --device cuda --out .../out/step3_joint_bw --steps 30000 --allow-random-spk \
  --overrides train.amp=true train.amp_dtype=bf16 \
              train.batch_size=16 train.grad_accum=1 data.max_valid_frames=25600
```

```bash
# 续训（从 step 6000 继续，先关掉早停以免再次触发）
--ckpt .../out/step3_joint_bw/step_6000.pt --steps 30000 \
  --overrides ... train.early_stop_patience=0
```

产物：`best.pt`（step 2000，122 361 261 B，sha256 `e8cd23a6…2353a`）、`joint.pt`（step 6000）、
`step_2000/3000/4000/5000/6000.pt`、`train_stats.json`；另导出 `best_model_only.pt`（纯 `model`，101.7 MB）。

## 9. 可直接抛给评审的具体问题

1. `λ_bnd=1.0`、`λ_f0=0.5` 与 `L_mel` 同量级是否合理？6000 步时 `L_bnd=0.026` 已很小，是否应把权重降下来、
   把容量让给 mel？
2. 归一化域 L1 + Δ1(0.1) + Δ2(0.03) + short(0.1) 的组合，是否存在对谱细节过度平滑的风险？是否该加
   多尺度 STFT 或感知损失（需判别器/预训练特征）？
3. 课程（前 25% 配对、之后 1/3 步仅乐谱）在 6000 步早停下**根本没走到**（阈值 7500）。是否应改为按比例
   提前（例如 `total` 用"实际期望步数"而非配置上限）？
4. 只有 28.6 h 数据时，3.31 M 可训练参数（当前 2.92 M） + d_model=128 是否偏大？是否该先做小模型对照？
5. 验证指标换成 dB 域 MCD / F0 RMSE / voicing F1 是否更有说服力？
6. 早停 patience=8 × 500 步 = 4000 步，在 30000 预算下是否过于激进？

---

## 10. 整改落实（2026-12-19 实验 0/1 基础设施；非重训结果）

本节记录根据外部回复 `docs/answer-20261219.md` 完成的**代码/日志/验证基础设施**改动；
真实重训仍在 GPU/HPC 上进行，本文不声称任何新的收敛结论。

### 10.1 训练/验证条件错位与课程

- 原实现：`step >= total//4`（30k 配置 => 7500 步）启动 pred F0 / score-only，
  本轮 6000 步早停，课程从未启动；验证却强制 `_force_pred_f0=true`、`_force_score_only=true`。
- 现实现：`svs/train/curriculum.py` 以**绝对步数连续概率**抽样：
  `p_pred_f0` 500→2000 由 0→1、`p_pred_dur` 1000→3000 由 0→1、
  `p_score_only` 1500→4500 由 0→0.33，确定性哈希抽样可复现且相邻步无跳变。
  验证固定测四条件 `gt_dur_gt_f0 / gt_dur_pred_f0 / pred_dur_gt_f0 / pred_dur_pred_f0`，
  主条件默认 `gt_dur_pred_f0`（`eval_primary_condition` 可配），early-stop/best 与之绑定。
- `config/15h.yaml` 的 `early_stop_patience` 改为 **0**（预算仍 30000，至少跑完 12000 步课程阶段）。
- `eval_use_pred_dur=false` 的前提已写清：部署 `08_infer.py` 默认不传 `--use-pred-dur`，
  使用**外部给定的准确时长**；`--use-pred-dur` 才是时长模型预测，四条件验证覆盖两种来源。

### 10.2 日志拆分、损失消融与命名

- 04 每步记录 `mel_l1/delta1/delta2/short/boundary/f0/voicing/duration/total`，并成对记录
  `*_raw/*_weighted`（如 `delta1_weighted = lam_delta × delta1_raw`），训练与验证同口径；
  另有条件概率、有效/有声帧数、`grad_norm`、`learning_rate`。
- `λ_f0` 拆为 `λ_pitch=0.5 / λ_voicing=0.5 / λ_duration=0.05`，默认与旧式
  `λ_f0*(f0+voicing+0.1*dur)` 等效；`loss_variant=a|b|c|d` 对应专家建议的 A/B/C/D 消融。
- 80 维 log-mel 重建的日志主键由 `mcep_l1` 改为 `mel_l1`，旧键保留为同值别名。
- 日志键语义：`acoustic` 是加权 mel 域总和（含 Δ1/Δ2/short）；`paired_mel` 与
  `score_only_mel` 取同一个 mel 域总和，**仅区分本步模型输入是否走纯乐谱分支**，
  并非「有没有音频监督目标」——两者都有配对 mel 目标。验证统一强制走仅乐谱分支，
  四条件只切换 duration/F0 来源。

### 10.3 验证指标与审计

- `svs/train/metrics.py` 新增原始 dB 域 mel MAE（高/低频分区）、LSD、Δmel、瞬态/静音/
  有声/无声区域误差、F0 RMSE(cents)/corr/octave error、voicing P/R/F1、unvoiced FPR、
  duration MAE(帧/ms)/MAPE、boundary F1/onset 位置误差，以及 source/singer/ref 回退分组。
- 启动时落盘 `param_audit.json` 与 `ref_fallback_audit.json`：
  - `vocoder.frozen=true` 时 04 不训练声码器；VAE-SiFiGAN wrapper **不消费 LoRA**
    （`lora_injected=0`），`first_layer_reinit` 在 04 为空操作（未重初始化任何参数）；
    旧 sifigan 后端在 07 的 `--pretrained` 分支改为**先加载再重初始化** input_conv，
    且只冻结已加载官方权重的 LoRA base，避免随机 base 被永久锁死。
  - `ref_mel` 回退统计覆盖 train/val、per singer、per source（含分段长度），
    `data.forbid_ref_fallback=true` 时存在回退即 `RuntimeError`（音色实验 A–D 用）。
- `04` 末尾空 `history` 不再打印 `0.0000`，改 `N/A` + 告警；`best_val_metric` 与打印指标同源，
  checkpoint metadata 写入完整验证字典；时间拆分为 pure-train/eval/checkpoint/total。

### 10.4 实验矩阵（操作口径）

| 实验 | 操作 | 观察 |
|---|---|---|
| 0（审计） | 15h 默认配置（关早停），跑 ≥12000 步 | 四条件曲线、拆分损失、审计 JSON |
| 1（课程） | 已落在 15h 默认课程键 | 与旧 best 比：训练末/四条件/各损失分量 |
| 2（LR） | `--steps 8000\|15000\|30000`（固定步数、无早停） | 完整验证曲线，不混改课程/损失 |
| 3（损失） | `--overrides train.loss_variant=a\|b\|c\|d` | 高频/瞬态/F0/F1/听感；边界/F0/dur 固定 |
| 4（音色） | `spk_mode`、`--allow-random-spk`、`data.forbid_ref_fallback=true` | no/random/pretrained/adapter；禁止目标自参考 |
| 5（容量） | `--overrides model.d_model=64\|192` | 同课程/验证/步数比较吞吐与指标 |

回归：`python scripts/smoke_test.py`（当前 157/157；本节历史快照 151/151）、
`python scripts/smoke_controls.py`（15/15）、`02/03/04 --config smoke --synthetic --steps 2`；`check_repro_contract.py`（14/14）；
Windows 下需先设 `$env:PYTHONUTF8=1; $env:PYTHONIOENCODING='utf-8'`。

---

## 11. 二次评审修复（2026-12-19 晚，P0 语义门 + P1 审计/日志门）

外部二次评审指出 §10 的 patch 仍有语义错误与审计误报；本节为逐项修复记录。
**本节的 151/151 smoke 只证明 CPU 软件契约/回归门通过，不代表真实数据、真实权重、
GPU 训练或听感验收通过**；dB 指标与真实 ref 审计在此已形成代码闭环，但真实数据数值门仍待重训。

### 11.1 P0（必须修，已修）

| 问题 | 修复 | 代码位置 |
|---|---|---|
| "dB 域指标"实际传归一化张量，`-70dB` 静音阈值失真 | 指标调用前 `denormalize_acoustic()` 显式反归一化；支持标量/[C]/[1,C,1]；无 stats 时输出 `acoustic_domain_code=0`/`db_metrics_valid=0`，**不得当 dB 门** | `04_joint_finetune.py` + `svs/train/metrics.py` |
| F0 单位契约不闭合（semitone/residual vs Hz） | 模型输出新增权威字段 `f0_pred_hz`；指标 `f0_unit="hz"` 强校验，其它单位 raise；`f0_unit_suspected` 标记疑似 semitone；数值门 200/200=0、200/400=1200、200/100=1200、200/210≈84 cents | `score_encoder.py` + `metrics.py` |
| ref 回退审计靠 manifest 启发式，非真实 dataloader 选择 | `audit_ref_fallback` 改用 `build_reference_selection()`（01/dataset/审计单一真源），逐样本记录 target/reference/id/selection_method；元数据冲突单独计数不覆盖真值 | `svs/train/audit.py` + `svs/data/reference.py` |
| LoRA base 泄漏误报（`not loaded_names` 分支） | 只把"已加载官方权重且仍 requires_grad"的 base 判为泄漏 | `svs/train/audit.py` |
| `reinitialized_params` 硬编码 0；07 路径无重初始化审计 | 按 name→numel 真实计算；07 在 load+reinit 后调用 `audit_parameters` 并落盘 `param_audit.json` | `svs/train/audit.py` + `07_train_vocoder.py` |

### 11.2 P1（已修）

- **四条件不是只覆盖开关**：smoke 用 `sample_condition` 验证四条件 (use_pred_f0,use_pred_dur) 组合唯一，
  并验证 GT/pred F0 输入产生不同 cents。四条件命名语义：`gt_dur_gt_f0` / `pred_dur_gt_f0` 是
  **诊断上限**（用 GT F0，仅跳过音频入口），只有 `pred_dur_pred_f0` 是严格部署同构条件。
- **adv 日志统一**：新增 `adv_raw/adv_weighted`，加入 adv 后 `total`/`total_raw` 同步更新为含 adv 值；
  `acoustic_reconstruction` 的 extra 用 `setdefault` 合并，不再覆盖新日志字段；`bap_raw/unc_raw` 单列。
- **课程曝光比例**：smoke 在 5 个窗口统计实际 `sample_condition` 曝光比例，与期望概率误差 <0.05。
- **指标语义**：`f0_corr` 常数序列返回 `f0_corr_valid=0`（不得解读为零相关）；
  boundary 新增事件级 ±1 帧 F1（`boundary_f1_event_tol1`）；duration 新增短/长分组 MAE 与
  `duration_mae_ms`，padding 规则 `(phn_id!=0)|(dur>0)` 保留真实 silence 音素。
- **VAE LoRA 死配置**：`use_lora=true` 对 `vae_sifigan` 是死配置，配置加载时自动置 false 并打印提示；
  审计字段 `strict_vocoder_frozen` / `vocoder_base_trainable_params` / `vocoder_lora_trainable_params`
  区分 base 与 LoRA，frozen=true 时只有 base 可训才告警。
- **`val_loss` 语义**：四条件验证输出 `val_loss_semantics=alias_of:<primary>/loss` 和
  `primary_condition`，避免外部脚本误以为是四条件平均值。
- **文档版本边界**：§1–§9 明确标为历史记录（见开头版本声明），§10/§11 为当前实现。

### 11.3 仍未闭合的语义门（必须真实重训才能确认）

1. **真实 dB 域数值**：`config/vae_stats.json` 存在时 dB 指标才有效；需确认真实 manifest 的
   VAE stats 已注入、静音阈值 `-70dB` 在原始 dB 域成立。
2. **真实 F0 来源**：确认 `batch["f0"]` 与 `score["f0_pred_hz"]` 在真实 npz 上均为 Hz。
3. **真实 ref 选择**：`build_reference_selection` 按 audio_path 去重；需确认真实 manifest 的
   singer_id/audio_path 字段可用，`selection_trace_preview` 在真实 ref_audit.json 中正确。
4. **四条件曲线 Go/No-Go**：关闭早停、真实重跑 ≥12000 步后输出四条件/分源/分歌手/分 fallback 表。

---

## 12. 第三次评审修复（2026-12-19 晚二轮，P0/P1/P2）

外部第三次评审指出 §11 仍有默认值/fallback 造成的误标风险。本节逐项修复记录；
**本节 151/151 smoke 同样只证明 CPU 软件契约门，真实数据门见 §12.3**。

### 12.1 P0（已修）

| 问题 | 修复 |
|---|---|
| build_reference_selection 疑似缺 import（评审只看 diff） | 模块级 import 本就存在；再在函数内加局部 import 防御循环依赖；新增 smoke 真调用 audit_ref_fallback()（非源码级假门），并验证 dataset/audit 函数对象同一 |
| compute_validation_metrics 默认 acoustic_domain="db" 允许旧调用误标 | 默认改 "unknown" 并对非 db/normalized 直接 raise；所有调用方必须显式声明；非 db 域不返回 `*_db` 键（改 `*_native`），外部脚本无法误用 |
| F0 验证路径仍允许 score.get("f0_pred_hz", score["f0_pred"]) 隐式回退 | 正式验证路径直接用 score["f0_pred_hz"]，缺字段 RuntimeError；旧键仅留给兼容推理代码 |
| F0 单位检测只看 GT 不看 pred | `_check_f0_unit` 同时检查 pred/gt 值域，任一 99 分位 <=24 即 f0_unit_suspected=1；不硬编码 40Hz 下限以免误伤低男声 |

### 12.2 P1/P2（已修）

- ref 审计：全量 selection_trace（不再只 preview）+ fallback_ids / metadata_mismatch_ids /
  cross_split_reference_ids；reference_pool_scope="full_dataset" 明确"train/val 可互相引用"的实验定义；
  dataset 已确认用同一 build_reference_selection（__init__ 预算 + __getitem__ setdefault）。
- bap/unc：bap_raw/unc_raw 从 acoustic_reconstruction 的 extra 真实提取（bap_l1/unc_spread），
  不再伪造 0；新增 bap_weighted/unc_weighted/active 标记。
- adv 日志：每步都记录 adv_raw/adv_weighted/adv_active（score_only 步为 0），可算 exposure ratio。
- total 命名：total_before_adv / total_with_adv / total_weighted 明确语义；
  total_raw/total 保留兼容键，均指向最终含 adv 的 weighted total。
- val_dict 类型：compact 只收数值字段；val_loss_semantics/primary_condition 作为字符串
  单独存 Trainer stats 顶层，防止下游假定 dict[str,float] 崩溃。
- 边界事件 F1：新增 boundary_gt_event_count/boundary_pred_event_count；
  smoke 覆盖多事件、重复预测、漏检、近邻间隔 2 帧可区分。
- duration 分组：duration_short_count/duration_long_count/duration_mae_short_frames/
  duration_mae_long_frames 加入 DEFAULT_GROUP_KEYS（source/singer 分组也输出）。
- README/文档：措辞由"代码闭环已完成"改为"代码路径已实现，通过合成/伪造数据 smoke，
  真实数据同源性/字段覆盖待真实重训确认"；§3 标注"原始实验配置 max_steps=30000"，
  §5 早停行标注"历史实验值 8；当前 patch 0"。

### 12.3 仍未闭合（真实数据门）

1. ref_fallback_audit.json 的 selection_source=selection_function、selection_trace 字段
   在真实 manifest 上是否完整（singer_id/audio_path 可用）。
2. config/vae_stats.json 真实注入后 db_metrics_valid=1，-70dB 静音阈值成立。
3. 真实 batch["f0"]/score["f0_pred_hz"] 均为 Hz，f0_unit_suspected=0。
4. train_stats.json 的 val_loss_semantics=alias_of:gt_dur_pred_f0/loss、
   primary_condition=gt_dur_pred_f0 与四条件曲线一致。
5. patch 后真实重训 ≥12000 步，输出四条件/分源/分歌手/分 fallback 表后再谈 Go/No-Go。
