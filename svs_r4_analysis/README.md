# SVS r4 模型分析报告（2026-12-21）

> 范围：r4 全量训练（作业 1480751，30000 步）复盘 + 推理音质诊断 + 参数规模与 CPU 实时评估。
> 数据来源：`train_bw_r4.log`、`train_stats.json`、`train_history.json`、`param_audit.json`、r2 `train_stats.json`/日志、`feat15h` manifest、以及本地 CPU 复现推理（`joint.pt` / `best.pt`）。
> 复现推理样本：`s00_item_00001`（18.78 s，3756 帧@200Hz，79 音素，singer_id=7 / JA-Tenor-1，属训练折）。分析脚本与原始输出见文末附录。

---

## 0. 结论摘要（TL;DR）

1. **训练没有过拟合**：是「接近收敛的轻微欠拟合/平台期」。val mel_l1 从 2k 步 0.6143 一路降到 30k 步 0.5415；train/val mel 差仅 ~0.03→0.055。`best@8000` 是综合 loss 被 boundary BCE 标定变软 + duration 辅助项抬升造成的假象——按 mel，30k 最好。
2. **duration 退化**（155→262 ms）是 r4 独有的**训练动力学问题**：`pred_dur_alignment=warp` 把主损失对 `dur_pred` 的约束切断（栅格由 dur_pred 搭、目标跟着栅格走），dur 头只剩 `lam_duration=0.01` 的 log-MSE；中途 6.5k–17k 出现 `warp_grid_ratio` 1.5→0.44 的塌缩 + grad 4.6 的失稳，之后回不到初始精度。r2（无 warp）同一指标全程稳定 150–155 ms。
3. **三项听感问题的根因都在声学模型预测的 mel，不在声码器**（用 GT mel 过同一冻结声码器的 oracle 对照：底噪 −41.6 dBFS、响度 −18.7 dBFS，与参考一致）：
   - **底噪/开头静音噪声**：预测 mel 在静音/清音段被高估（unvoiced 平均 +5 dB，开头静音 +9.3 dB）→ 声码器照着过高的谱包络合成出 −33.8 dBFS 的噪声（参考 −41.3）。把 unvoiced 帧 mel 压 −10 dB，底噪立刻回到 −39.9 dBFS，且有声段几乎不变。
   - **细微电流声 / 早期 Vocaloid 质感**：预测 mel **过度平滑**——帧间 |Δ| 只有 GT 的 0.20 倍、逐帧能量动态范围只有 GT 的 56%（p95−p5 9.1 vs 16.4 dB）、带间细节 0.58 倍；输出 1–2 kHz 能量比参考低 ~8.9 dB。典型的 L1 回归均值均值化 + 冻结声码器见过的是真实 mel（从未适配预测 mel）。
   - **声音小**：波形 RMS −21.8 vs 参考 −18.6 dBFS（−3.3 dB），峰值 −12.5 vs −7.4 dBFS；动态范围压缩 + 1–2 kHz 缺失 + 推理端无任何响度归一化。虽然预测 mel 的**平均 dB** 反而比 GT 高 +2 dB（静音段被高估），但能量被摊平、峰值被压低。
4. **参数规模**：总 25.0 M，其中冻结 VAE-SiFiGAN 20.7 M；名义可训 3.27 M（其中 0.52 M 是不参与前向的 `pos_emb`，**有效可训 ≈2.75 M**）——对 25.8 h / 23 歌手确实偏小、偏欠拟合，但**不是离谱**。**CPU 实时瓶颈不在这些参数**：sandbox 单线程实测 18.78 s 音频渲染 24.0 s（RTF 1.28），其中声码器 23.7 s（98.5%），score+lyric+decoder 合计 0.24–0.37 s（≈RTF 0.02）。**把可训主干参数 +60%~+150%（V1/V2 方案）对总 RTF 的影响 <1%**，可放心略微上调；真正要保/改善 CPU 实时应优化声码器本身（多线程/ONNX/量化/蒸馏），而不是压声学模型。
5. **上一轮 eval 对齐修复**只改 `_eval_mode` 分支：不改训练梯度/步数/ckpt；`gt_dur_*` 条件与主指标（`gt_dur_pred_f0`）不变，best/早停不变；只让 `pred_dur_*` 条件从「错位伪指标（loss≈27）」变为有效指标。

---

## 1. 训练与数据概况

| 项 | 值 |
|---|---|
| 数据 | 9072 段 / 23 位歌手 / 约 28.6 h（按 200 Hz `valid_len`）；train 8165 段≈25.7 h，val 907 段≈2.9 h |
| 切分 | `val_split_mode=track`（同歌手不同曲目），`augment_enabled=false` |
| 模型 | 总 24,996,410 参数；冻结 21,726,921（vocoder 20,684,574；另 voc_disc/disc/audio_entry 等）；名义可训 3,269,489（**有效≈2,745,201**，`score_encoder.pos_emb` 524,288 在 `use_abs_pos_emb=false` 下不参与前向） |
| 可训分布 | score_encoder 1.148 M（含 pos_emb 0.524 M 未用）、decoder 1.950 M、lyric_entry 0.164 M、identity_bridge 7.2 k |
| 训练量 | 30000 步；`max_valid_frames=25600` 预算组批 → 名义 ~10.7 段/~22.3k 帧（~112 s）/步 ≈ 930 h ≈ **36 遍**；warp 掩码后日志 `valid_frame_count` 均值 14.9k 帧/步 ≈ 622 h ≈ **24 遍** |
| 时间 | 2 h 42 m：pure train 4870 s（81 min）+ eval 3999 s（67 min）；`eval_every=2000`，四条件 × 15 次 |
| 其它 | 30000 步，无早停；LR cosine 1e-4→1e-5；四条件 eval 主条件 `gt_dur_pred_f0` |

---

## 2. 过拟合还是欠拟合？（训练数据 + 评估）

**结论：不是过拟合；是接近收敛的轻微欠拟合/平台期。**

### 2.1 主条件（gt_dur_pred_f0）验证曲线

| 指标 | 2k | 8k(best) | 16k | 22k | 30k | 趋势 |
|---|---|---|---|---|---|---|
| mel_l1 | 0.6143 | 0.5626 | 0.5515 | 0.5424 | **0.5415** | 持续降（−11.8%） |
| mel_mae_db | 190.2 | 173.7 | — | — | **166.8** | 持续降 |
| lsd_db | 232.8 | 210.2 | — | — | **201.2** | 持续降 |
| f0_mae_cents | 71.52 | 71.37 | 69.95 | 70.43 | **70.55** | 缓降后持平 |
| voicing_f1 | 0.9448 | 0.9457 | — | — | **0.9461** | 持平 |
| boundary_f1 | 0.9971 | 0.9863 | — | — | 0.9829 | 微降（−0.014） |
| duration_mae_ms | 155.1 | 173.4 | 199.0 | 232.9 | 261.7 | **异常恶化（见 §3）** |
| 综合 loss | 1.2204 | **1.2013** | 1.2173 | 1.2136 | 1.2322 | 8k 后不再刷新 |

### 2.2 依据

- **val 未掉头**：听感核心指标 mel_l1 / MAE / LSD / F0 全程改善，没有出现"train 降 val 升"。
- **train–val gap 小且稳定**：训练 mel_l1（日志分箱）0.666→0.577→…→0.487；与 val 差：2k ~0.037 → 12k ~0.022 → 30k ~0.055（相对 ~10%），没有持续放大。
- **为什么 best=8000**：8k→30k，mel 项 0.5626→0.5415（−0.021）、voicing −0.006、short −0.002，但 boundary BCE 0.0467→0.0981（+0.051，F1 保持 0.98+，只是概率标定变软）＋ duration 0.012→0.0206（+0.009），净 +0.031 → 总 loss 1.2013→1.2322。**按 mel 指标 30k 最好**。
- **注意**：val 每个条件只取前 20 个 batch（≈320/907 段、19031 音素，固定子集），单点有噪声（如 6000 步 1.3643 是毛刺）；但 14k→30k 的 mel 改善趋势一致。

### 2.3 按 SVS 常理 + 训练量

- 3.27 M 名义可训（有效 2.75 M）+ 25.7 h + 23 位歌手 + ~24–36 遍（无增广）：训练量属于**中等偏足**，但**不是训过头**（很多 10–20 h 的 SVS 跑 100k+ step / 更多 epoch 仍在改善）。
- 反而更像**容量受限的欠拟合**：train 与 val 都停在 mel_l1 ~0.48–0.54（归一化域，约 8–10 dB MAE），train/val 仍差 0.05，val 还在缓慢下降；LR 已退火到 1e-5，曲线趋平。
- 因此：继续加步数收益很小；提升空间在**容量**、**损失/目标**（防均值化）与**声码器失配**，以及修 duration 这类结构问题。

### 2.4 r2 → r4 对照（warp 修复的收益）

| | r2 | r4 |
|---|---|---|
| train mel_l1（末段） | ~0.70 | ~0.48 |
| train f0 loss（末段） | 15–18（错位严重） | 0.75 |
| train total loss（末段） | 10–11 | 1.05 |
| val 主条件 best / final | 1.3128@1500 → 2.45（崩） | 1.2013@8000 → 1.2322（稳） |
| val boundary_f1 最终 | 0.407 | 0.983 |
| val duration_mae 最终 | 154 ms | 262 ms（退化） |

---

## 3. duration 退化分析

### 3.1 现象与证据

**val `duration_mae_ms`（主条件）r2 vs r4：**

| step | 2k | 4k | 6k | 8k | 10k | 12k | 16k | 20k | 24k | 30k |
|---|---|---|---|---|---|---|---|---|---|---|
| r2 | 164.2 | 187.4 | 151.5 | 150.9 | 151.4 | 153.3 | 152.5 | 153.7 | 154.8 | **154.1** |
| r4 | 155.1 | 186.5 | 256.4 | 173.4 | 207.9 | 184.6 | 199.0 | 215.1 | 244.6 | **261.7** |

- 30k 时长音素 MAE 52.3 帧 ≈ 平均音素时长（抽样两份 npz：均值 47.5–53 帧 = 238–266 ms，中位 32 帧），即基本退化为无效预测；MAPE 820%。
- 训练自身 duration log-MSE 也从 ~1.0（2k–3k 步）升到 1.8–1.9（末段）——**train 与 val 同步变差**，不是过拟合。

**关键训练量 `warp_grid_ratio`（预测总时长 / GT 总时长，只统计 warp 步）：**

| step 区间 | 3–4k | 4–5k | 5–6k | 6–7k | 7–8k | 8–9k | 10–11k | 11–12k | 12–13k | 13–14k | 16–17k | 18–19k | 20–21k | 24–25k | 28–29k | 29–30k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ratio | 1.01 | 1.13 | 1.34 | 1.50 | 0.90 | 0.66 | 0.64 | **0.44** | 0.50 | 0.47 | 0.55 | 1.04 | 1.02 | 1.03 | 1.20 | 1.17 |

- 6.5k 步先「拉长」到 1.50，7k 后塌缩，11–12k 最低 **0.44**（预测总时长不到真值一半）；同时 7–17k 出现失稳：grad_norm 冲到 4.5–4.6、train f0 loss 2.8–3.2、train duration loss 4.4。
- duration loss 与 |log ratio| 相关 0.59：ratio 0.35→dur 2.74，0.60→1.74，0.81→1.51，1.08→1.58，1.66→2.12（最优在 0.8–1.1）。
- 18k 后 ratio 回到 ~1，但 dur_mae 回不到早期水平（173@8k → 262@30k）；ratio 均值 1.17 说明总长又偏长、且逐音素误差极大（总和抵消）。

### 3.2 潜在原因（按可能性排序）

1. **warp 对齐切断了主损失对 `dur_pred` 的约束（根因）**：`pred_dur_alignment=warp` 下，帧栅格由 `dur_pred` 构建（`expand_200hz` 的 `repeat_interleave(d.round())` 不可导），GT 目标按预测栅格重采样（[scripts/04_joint_finetune.py](/tmp/r4/04_joint_finetune.py#L105-L130)）。因此 mel/F0/voicing/boundary 主损失对 duration 误差**不敏感**——dur_pred 偏大/偏小，主损失照样能拟合重采样后的目标。dur_head 唯一直接监督是 `lam_duration=0.01` 的 log-MSE（约占总量 1.8%，日志 `duration_weighted=0.01×duration`）。
2. **共享表示漂移 + 弱正反馈**：dur_head 读 `encode_notes` 的 h；h 的主要梯度来自 mel/F0/voicing。r2 中 duration 错了会让主损失（错位）炸掉，主任务变相"看守"了时长；warp 后主任务不需要 h 保留时长信息，dur_head 的读数随时间失真（train duration loss 由 1.0→1.8 也印证 h 的时长信息在流失）。dur 偏差又改变栅格，且 `target_frames=T_ac(GT 长)` 的截断/掩码（[04_joint_finetune.py](/tmp/r4/04_joint_finetune.py#L115-L128)）让有效监督范围随 ratio 变化（pred>GT 时只监督前缀、pred<GT 时尾部 mask），形成 7–17k 的失稳塌缩。
3. **辅助损失形式/权重与评估口径不一致**：log 空间 MSE 对长音素绝对误差不敏感（短音素主导梯度），评测用 ms MAE；0.01 权重在大梯度下抓不住漂移，且没有总时长锚定。
4. **输入特征本身弱（不是 bug）**：`encode_notes` 只吃 phn_id + note_pitch + 位置，没有拍点/音符时值/歌手；r2 的 154 ms 已说明这个头天花板低。warp 把这点放大成退化。

### 3.3 怎么修

**A. 配置级（下个 run 直接可试，改动最小）**
- `train.lam_duration: 0.01 → 0.05~0.1`；或把 duration loss 改成 log-ratio 的 smooth-L1（+ 少量绝对帧 L1），更抗 outlier、和 ms-MAE 更对齐。
- **warp 网格锚定**（最直接止漂）：加 `log(sum(dur_pred)/sum(phn_dur))^2` 项（即 `log(warp_grid_ratio)^2`，系数 0.05–0.1）；或在构造 warp 时把 `dur_pred` 总长按 `GT_total/pred_total` 归一 / 限制在 `[0.75,1.25]×GT`（只影响训练栅格，部署仍用原始 dur_pred）。
- 保留部分 GT-网格锚定批次：`train.curriculum_pred_dur_max: 0.8`（约 20% 步用 GT 时长网格）。

**B. 监控**
- 把 `warp_grid_ratio`（train 与 val 都记）和 `duration_mae_ms` 做告警：ratio 出 `[0.7,1.4]` 或 dur_mae > 200 ms 即报警。上一轮 eval 对齐修复后，`pred_dur_*` 条件的 val loss 也会直接反映 duration 质量（legacy 口径下永远是 ~27，掩盖了问题）。

**C. 结构性（下一轮实验）**
- 给 dur_head 更好输入（音符时值/拍点/歌手 embedding）或独立小分支，减少共享 h 漂移；或加 grid-consistency 监督。
- 现 checkpoint 使用：主链路（外部给时长）用 `joint.pt`(30k)；**不要用 30k 的 dur_head 开 `--use-pred-dur`**；必须用预测时长时 `best.pt`(8k, 173 ms) 稍好但不理想。

---

## 4. 推理音质问题分析（本轮新增）

### 4.0 方法

- 本地 CPU 复现 `08_infer.py`（r4 代码 + r4 `joint.pt` / `best.pt`，`--ref-audio` 用同曲片段注册，seed=1234，默认 controls=0，`strict_pitch=false`），样本 `s00_item_00001`（18.78 s）。
- 对照实验：同一冻结声码器直接吃 **GT mel + GT f0/voicing**（oracle），以及「pred mel + GT f0/voicing」「GT mel + pred f0/voicing」做归因分解。
- 输出样本：`samples/infer_joint_sample.wav`、`samples/infer_best_sample.wav`、`samples/ref_item1.wav`。

### 4.1 底噪（尤其开头静音）

| 指标 (dBFS) | GT 参考 | joint (30k) | best (8k) | 声码器 oracle(GT mel) |
|---|---|---|---|---|
| RMS 全曲 | −18.55 | −21.83 | −22.86 | −18.71 |
| RMS 有声段 | −17.71 | −21.07 | −22.09 | −17.87 |
| RMS 清音/静音段 | −40.45 | **−31.33** | −32.65 | −41.56 |
| RMS 开头静音 | −41.31 | **−33.85** | −37.63 | −42.42 |
| 有声−底噪隔离度 | 22.74 | **10.26** | 10.57 | 23.69 |

**归因（对照实验）**：
- oracle（GT mel）底噪 −41.6，与参考一致 → 声码器本身没问题；
- `pred mel + GT f0/vo` 与 `pred mel + pred f0/vo` 结果相同（−31.3）；`GT mel + pred f0/vo` 也干净（−41.6）→ **底噪由预测 mel 决定，跟 F0/voicing 预测无关**；
- 把 pred mel 的 GT-unvoiced 帧压到 −100 dB → 底噪掉到 −92 dB（开头 −87 dB）→ 完全由静音段 mel 电平驱动；
- 把 excitation 噪声 `noise_scale` 从 1 降到 0（噪声源清零）输出 RMS 几乎不变 → **不是声码器加性噪声源的问题**，是声码器按过高的谱包络"正常合成"出了噪声/谐波。
- 预测 mel 在静音段高估：unvoiced 平均 −54.05 vs GT −59.02（**+5.0 dB**）；开头静音 −47.44 vs −56.77（**+9.34 dB**）；unvoiced 帧 mel MAE 9.68 dB；整体 MAE 7.70 dB。
- 另：`voicing_pred` 在静音上偏活跃（unvoiced 帧均值 0.212，38.9% >0.1，15.5% >0.5；f0_pred 在 unvoiced 39% / 开头 100% 非零），会让发音边界/气口处条件偏向"有声"，进一步削弱静音抑制。

**原因链条**：L1 回归的"向均值收缩" + 静音帧在总损失里权重极低 → 静音帧预测偏高 5–9 dB → 冻结声码器按此 mel 合成 → 开头与停顿出现明显底噪。

**修法**：
1. 训练侧（根本）：静音/清音帧 mel 损失加权（如 `voicing_gt<0.5` 帧权重 2–5×），或加 **silence-floor hinge loss**：对 GT 为静音（帧能量低于阈值）的帧惩罚 `pred > gt + margin`；加 voicing 边界帧（气口）样本权重。
2. 推理侧（立即可用）：**静音门控**——在 vocoder 前按 voicing 掩码把清音帧 mel 衰减 10–15 dB。实测（用 GT-unvoiced 掩码）：−6 dB→底噪 −36.4、−10 dB→−39.9、−20 dB→−48.6 dBFS，而有声段 RMS 仅 −21.07→−21.09/−21.12（几乎不变），能把隔离度从 10 dB 拉回 20+ dB。注意需用校准过的 `voicing_pred` 阈值（并做平滑/迟滞，避免切掉清辅音）；更稳的替代做法是按预测 mel 能量做噪声门。
3. 声码器侧：Stage-J pred-mel 微调（`scripts/07_train_vocoder.py` 的 `voc_pred_mel_mix>0`，混合预测 mel 训练）让声码器适应预测 mel 的静音/噪声纹理；注意 config 中 `vocoder.use_lora=true` 对 `vae_sifigan` 是**死配置**（build 日志已提示 `lora_injected=0`），当前并没有做过 LoRA 声码器适配。

### 4.2 细微电流声 / 早期 Vocaloid 质感

证据（主条件/统计）：

| 指标（voiced 帧） | GT 参考 | joint | best |
|---|---|---|---|
| 预测 mel：帧间 \|Δ\| 均值（比值 vs GT） | 1.20 | **0.24（0.20×）** | 0.28（0.24×） |
| 预测 mel：带间 \|Δ\| 均值（比值 vs GT） | 6.76 | 3.93（0.58×） | 3.75（0.55×） |
| 逐帧平均 dB 的 std | 5.08 | **2.75** | 3.02 |
| 逐帧平均 dB 的 p95−p5 动态范围 | 16.37 | **9.14** | 9.09 |
| 输出波形带能量（相对总能量 dB）1–2 kHz | −16.46 | **−25.34** | −23.01 |
| 输出 flatness（voiced） | 0.0019 | 0.0014 | 0.0021 |
| HNR 代理（voiced） | 0.972 | 0.959 | 0.844 |
| 清音/静音段 flatness | 0.2064 | **0.0078** | — |
| 声码器 oracle 清音段 flatness | 0.2032 | （同左） | — |

- **预测 mel 过度平滑**（时间细节只有 GT 的 1/5、动态范围只有 56%）：这是单点 L1 回归的条件均值化典型表现；模型把谐波涟漪/瞬态/包袱都"抹平"了。
- **输出中 1–2 kHz 比参考低 8.9 dB**，说明声码器生成的主谐波带能量偏弱、频谱偏"糊"；清音/静音残余的频谱平坦度只有 0.008（参考 0.206）→ 残余更像**音调性/周期性蜂鸣（"电流声"）**而不是宽带噪声。
- **冻结声码器与预测 mel 的失配**：VAE-SiFiGAN 是上游用真实 log-mel 训练的，当前声码器完全冻结（`vocoder.frozen=true` 且 LoRA 死配置），从未适配"平滑后的预测 mel"→ 输出带早期 Vocaloid 式的机械/电子质感；同时 `highfreq.enabled=false`（仅 24 kHz，12 kHz 以上无内容）。
- 该样本 F0 误差也不小：MAE 137 cents（RMSE 260，p95 699，8 度错误 9.5%），voicing precision 0.966/recall 0.958（FP 104 帧）；pred F0 帧间 |Δ| 均值 3.2 cents（稳态平滑）但 std 46.6（音界跳变）——会增加机械感，但不是主因。

**修法**：
1. 损失端（抓过平滑）：提高时频细节权重——如 Δmel / Δ²mel 权重上调、加多分辨率 STFT 谱损失或对高能量帧/瞬态帧加权；避免"仅 L1 on 归一化 mel"。
2. 声码器端：跑 **Stage-J pred-mel 微调**（07 脚本 `voc_pred_mel_mix>0`，混合 GT/pred 归一化域 mel 训练）以弥合 train/infer 分布差；若只想小改可解冻声码器顶层/做真正的 LoRA（wrapper 目前不消费 LoRA，需要实现或直接部分微调）。
3. 容量端：小幅加容（见 §5，V1/V2）降低 mel 重建误差（当前 voiced MAE 7.3 dB）。
4. 推理端：`--f0-mode assisted/strict` 限制 F0 残差；避免 F0 噪声带来的抖动感。

### 4.3 声音小

- 输出整体 RMS −21.83 dBFS vs 参考 −18.55（**−3.3 dB**）；峰值 −12.46 vs −7.41 dBFS（−5 dB）；未削波（clip=0）。
- 虽然预测 mel 的**平均 dB 比 GT 高 +2.0 dB**，但这是"安静带被高估"造成的；**能量集中的 1–2 kHz 反而低 ~8.9 dB**，且逐帧能量动态范围只有 GT 的 56%（见 4.2）→ 感知响度更低。
- 推理链路 `save_wav` 原样写 float32→WAV，**没有任何归一化/增益**；`--gain-db` 默认 0。

**修法**：
1. 快速：推理后处理加**响度/峰值归一化**（如目标 peak −1 dBFS 或 −16 LUFS）；`08_infer` 已有 `--gain-db` 临时可用（本样本 +3 dB 即可对齐参考 RMS）。
2. 根本：训练目标/损失改善动态范围（与 4.2 同源）；或在推理时按声学能量/目标响度做 per-utterance 校准。
3. 可选：把 48k 高频旁路打开（当前 `highfreq.enabled=false`），能提升"亮/响"的感知，但需先训练/有源。

---

## 5. 参数规模与 CPU 实时评估

### 5.1 现状

| 模块 | 参数量 | 角色 |
|---|---:|---|
| score_encoder | 1,148,095（含未用 pos_emb 524,288） | 可训，语素级 Transformer（3 层·128d·FFN384，local attn） |
| lyric_entry | 246,657（训练可训 164,352） | 可训，2 层投影 |
| AcousticDecoder | 1,982,034 | 可训，low 6 ResBlock(128) + high 4 ResBlock(96) + MelRefiner(2) + TimbreAdapter |
| identity_bridge | 7,168 | 可训，192→256 rank16 |
| VAESiFiGANWrapper | 20,684,574 | **冻结**（上游 VAE-SiFiGAN，24 kHz，hop120） |
| 其它（disc/audio_entry/voc_disc） | ~927,882 | 冻结、部署不在图 |
| **合计 / 名义可训 / 有效可训** | **24,996,410 / 3,269,489 / ≈2,745,201** | |

### 5.2 CPU 实测（本沙箱：2 vCPU，torch 线程=1；18.78 s 音频 / T=3756 帧）

| 阶段 | 耗时 | 占渲染 |
|---|---:|---:|
| score_encoder | 0.04 s | 0.2% |
| lyric_entry | 0.03 s | 0.1% |
| AcousticDecoder | 0.19–0.30 s | ~0.9% |
| **Vocoder（冻结）** | **23.7–24.9 s** | **~98.5%** |
| 合计（单次渲染） | 24.0–25.2 s → RTF 1.28–1.34 | — |
| 歌手注册（仅一次，ERes2NetV2+前端） | 3.66 s | 不在渲染路径 |

- 该沙箱只有 2 核且线程扩不动（threads=2 反而 25.8 s）；仓库历史 `infer_report` 在另一台 CPU 上是 5.12 s 音频 0.74 s（RTF 0.144，同款 VAE 声码器）→ 部署机上只要多核正常，实时余量是够的。
- **结论：CPU 瓶颈在冻结声码器，不在可训主干。** 可训主干合计只占 ~1.5% 渲染时间（RTF≈0.02）。

### 5.3 参数是否过小 / 能否上调

- **偏小，且确实欠拟合**（§2）：有效可训 2.75 M vs 25.7 h / 23 歌手；预测 mel 误差 ~7.3–9.7 dB、过度平滑；val 仍在缓降。但不是"离谱的小"，更不是唯一原因（损失/声码器失配同样关键）。
- **上调容量对 CPU 实时几乎无影响**：只需保持可训骨干 ≪ 声码器。实测候选方案（`variants.py`，同 T=3756、1 线程）：

| 方案 | 关键改动 | score | lyric | decoder | 总参数 | 有效可训≈ | 非声码器耗时 | 相对声码器增量 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V0 现状** | — | 1.148 M | 0.247 M | 1.982 M | 24.996 M | 2.75 M | 236 ms | — |
| **V1 温和（推荐）** | n_resblocks 6→8, high_layers 4→6, high_dim 96→128, mel_refiner dim 128→160/blocks 3, timbre_hidden 96→128/rank 8→16 | 1.148 M | 0.247 M | **3.173 M** | **26.187 M** | ≈4.46 M | 361 ms | +125 ms ≈ **0.5%** |
| **V2 稍大** | V1 + d_model/dec_dim 128→160, score_ffn 384→512, score_layers 3→4 (local_radius `[6,8,8,10]`), score_heads 4 | 1.924 M | 0.385 M | **4.110 M** | **28.155 M** | ≈6.31 M | 441 ms | +205 ms ≈ **0.85%** |
| V3 激进（不推荐先上） | 192d / 10 ResBlock / 8 high layers | 2.646 M | 0.554 M | 7.442 M | 32.515 M | ≈10.54 M | 1034 ms | +798 ms ≈ 3.3% |

（增量以声码器 23.7 s 为基准；RTF 增量 V1 +0.007、V2 +0.011、V3 +0.043。）

- **建议**：先走 **V1**（decoder 1.98→3.17 M，总 26.2 M，训练/推理成本几乎不变，改动不动 d_model 系列，checkpoint 反正要重训）；若数据/增广跟上、想再要增益可上 **V2**（≈6.4 M 可训，仍 <1% RTF 增量）。注意：
  - 改结构 → 旧 `joint.pt`/`best.pt` 权重**不兼容**，需从头训（可保留当前权重作对照）。
  - 容量↑后过拟合风险↑（23 位歌手、25.7 h、无增广），建议同时开 `augment_enabled` 或加 dropout/weight decay，并观察 train/val gap。
  - 真正保证 CPU 实时：若部署机多核仍不够，优先优化声码器（`torch.set_num_threads` / ONNX / int8 / 蒸馏轻声码器 / 分块流式 + 编辑缓存 `RenderCache`），而不是回头砍声学模型。

### 5.4 顺带发现的配置问题

- `vocoder.use_lora: true` + `lora_targets: [fn.blocks.9.convs1, ...]` 在 `vae_sifigan` 下是**死配置**：`build()` 已打印 `lora_injected=0` 并置 false，wrapper 不消费 LoRA → 声码器从未做过任何适配/微调。
- `score_encoder.pos_emb`（524,288 参数）在 `use_abs_pos_emb: false` 下不参与前向，却因训练脚本 `set_requires_grad([model.score_encoder], True)` 被纳入 optimizer（白占 AdamW 状态）；不计入有效可训更准确。

---

## 6. 上一轮 eval 对齐修复的影响（`b704c1a`）

- 代码：`train.eval_pred_dur_alignment`（默认 `follow`，跟随 `train.pred_dur_alignment`；可 `legacy` 回退）。`eval` 的 `pred_dur_*` 条件也按 warp 重采样目标、并用 `vl_use`（`min(GT,pred)`）做有效长度。
- **对训练零影响**：只改 `_eval_mode` 分支；梯度/步数/LR/ckpt 不变。`gt_dur_*` 条件与主指标 `gt_dur_pred_f0` 不变 → best/早停/最终选模完全不变。
- **对评估**：`pred_dur_gt_f0` / `pred_dur_pred_f0` 从错位伪指标（loss≈27、boundary BCE≈20、F1≈0.2）变为有效指标（与训练同栅格、同口径，预计 loss 回到 ~1.x 量级、boundary F1 回到 ~0.98；需用新代码重评确认）。
- **口径注意**：与 r3 消融/旧报告里的 pred_dur 数字不可直接比；需要旧口径显式 `eval_pred_dur_alignment=legacy`。旧 r4 stats 是修复前产物（legacy）。
- **额外收益**：修复后 `pred_dur` 条件会直接反映持续时长质量（duration 漂移），成为 §3 的早期预警；若以后把主条件改为 pred_dur，选模才正确。

---

## 7. 下一步建议（优先级）

| 优先级 | 动作 | 预期解决 | 成本 |
|---|---|---|---|
| P0 | 静音/清音帧加权 + silence-floor hinge loss | 底噪、部分音量 | 损失小改 + 重训 |
| P0 | `lam_duration` 0.05–0.1 + warp grid 锚定（log ratio L2）+ 监控 | duration 退化 | 配置/小改 + 重训 |
| P1 | 细节损失（Δmel 权重↑ / 多分辨率 STFT）、F0 更稳 | 电流声/机械感 | 损失改动 + 重训 |
| P1 | Stage-J pred-mel 声码器微调（`voc_pred_mel_mix>0`） | 电流声、底噪、响度 | 07 微调，需算力 |
| P1 | 推理端：响度归一化 + 静音 mel 门控 | 声音小、开头底噪 | 代码小改，立即可用 |
| P2 | 容量上调 V1（或 V2） | 欠拟合/细节 | 重训（RTF 影响<1%） |
| P2 | 声码器 CPU 优化（多线程/ONNX/缓存） | CPU 实时 | 部署工程 |

---

## 附录 A：测量与复现

- 本地环境：`/tmp/taenv`（torch 2.9.1+cpu、torchaudio、soundfile、librosa、scipy）；仓库 `/tmp/svsrepo`（HEAD `b704c1a`）；权重 `/tmp/r4/ckpt/{joint,best}.pt`；声码器 `pretrained/vaesifigan/vaesifigan.pkl`；speaker checkpoint 在 gitcode 仓库已带。
- 复现推理：
  ```bash
  python scripts/08_infer.py --config 15h --manifest /tmp/r4/local_manifest.jsonl \
    --stats /tmp/r4/feat15h_stats.json --ckpt /tmp/r4/ckpt/joint.pt \
    --ref-audio /tmp/r4/item1.wav --out /tmp/r4/infer_joint --device cpu
  ```
- 分析脚本：`/tmp/r4/analyze_audio.py`（波形/RMS/频谱/oracle）、`analyze_mel.py`（mel 偏差/平滑度/静音）、`diag_model.py`（voicing/f0 统计+计时）、`diag_f0.py`、`diag_decomp.py`（底噪归因/门控实验）、`diag_noise.py`、`bench_threads.py`（线程/耗时）、`variants.py`（候选配置参数量/耗时）。
- 产物：`/tmp/r4/infer_joint/{sample.wav, acoustic.npy, infer_report.json}`、`/tmp/r4/infer_best/`；本报告同目录 `samples/` 下有 `infer_joint_sample.wav`、`infer_best_sample.wav`、`ref_item1.wav`。

## 附录 B：关键原始数字

### B.1 r4 eval（gt_dur_pred_f0/loss）
2000:1.2204* / 4000:1.2199* / 6000:1.3643 / **8000:1.2013\*** / 10000:1.2805 / 12000:1.3176 / 14000:1.2353 / 16000:1.2173 / 18000:1.2819 / 20000:1.2330 / 22000:1.2136 / 24000:1.2183 / 26000:1.2378 / 28000:1.2416 / 30000:1.2322

### B.2 mel 预测误差（s00_item_00001）
- joint: bias +2.01 dB；MAE all 7.70 / voiced 7.27 / unvoiced 9.68 dB；level pred −47.58 vs gt −49.58（voiced −46.17/−47.54；unvoiced −54.05/−59.02）；leading silence +9.34 dB。
- best: bias +1.78；MAE 7.89 / 7.64 / 9.04；unvoiced −55.55 vs −59.02；leading +6.29 dB。
- oracle 声码器（GT mel）: RMS −18.71，voiced −17.87，unvoiced −41.56，lead −42.42。
- 静音 mel 衰减实验（GT-unvoiced 掩码，pred mel）：−6 dB→底噪 −36.40/lead −38.97；−10 dB→−39.93/−43.45；−20 dB→−48.55/−56.05（voiced 恒 ~−21.09）。
- excitation noise_scale=0 vs 1：output RMS 不变（−21.83/−21.07/−31.32/−33.85）。
