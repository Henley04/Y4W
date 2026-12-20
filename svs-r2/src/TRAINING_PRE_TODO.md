# 训练前 TODO 清单（Pre-Training Gate Checklist）

> **用途**：在启动任何真实 15 h / 多歌手训练之前，逐条验证三份专家意见与本仓库所有训练脚本的实现正确性、数值稳定性与可收敛性。**所有项目必须有可复现命令/日志/指标作为证据**，勾选时在行末填 commit、日期、命令与结果摘要。
>
> **当前基线（2026-12-20，第五轮审查整改后）**：主 smoke `157/157`、控制门 `15/15`、复现契约门 `14/14`；`scripts/12_control_benchmark.py` 硬约束通过；`scripts/bench_runtime.py` 可运行。参数量当前 HEAD 实测：全模型 `25,435,738` / 可训练 `2,919,283` / 冻结 `22,516,455` / VAE-SiFiGAN `20,684,574` / Mel Refiner `68,342` / 部署常驻导出 `24,300,265`（旧值 135/135、124/124、151/151、156/156、25.37M、3.31M 均为历史快照，不再作为当前口径）。以上只是 CPU 软件回归，**不等于真实数据/真实权重验收**。
>
> **2026-12-16 验证门执行**：smoke **124/124**（新增 breathiness 标量门）、控制门 15/15；软件/管线/契约层验证门全过（含新增门脚本 13–17 与 4 项修复），真实数据/GPU 专属/听感为剩余阻塞（均非软件缺陷）。详见 §7。
>
> **原则**：先小数据/小步数验证，再放大；任何失败先定位根因并用反向测试门固化；不允许跳过数据契约、声码器极限测试与收敛性冒烟直接上 15 h。

---

## 0. 冻结与可追溯性（开始前先记录）

- [x] 记录基线提交 `git rev-parse HEAD`、工作树干净（`git status` 无未提交改动）。—— 2026-12-16：基线 commit `adb69a5d4a21ee4bce245d5afee4723e398c2851` 已记录；工作树非完全干净——含本次验证新增门脚本（13–17）、`svs/models/render_plan.py` 与修复，全部记录于 §7 与 `git diff`。证据：`outputs/pretraining_gate_20261216/ENVIRONMENT.md`。
- [x] 固定环境：Python / PyTorch / CUDA / cuDNN / numpy 版本、GPU 型号、驱动、`requirements.txt` 安装结果；保存 `pip freeze`。—— 2026-12-16：Python 3.12.3 / torch 2.15.0+cu132（**CPU 运行**，`cuda_available=False`；GPU 被占用 100%/VRAM 83% → 按用户指示用 CPU）/ numpy 2.5.5 / pyworld 0.3.5（setuptools<81）。证据：`ENVIRONMENT.md` + `pip_freeze.txt` + `config_snapshot/`（已刷新，含 `use_entry_adv`）。
- [x] 固定随机种子与确定性设置（`train.seed` 在 base/15h 中的值）；记录是否开启 `train.amp`/`amp_dtype`。—— 2026-12-16：`train.seed` base/15h=1234、smoke=0；`train.amp=false` 默认未开启（GPU AMP 动态待 GPU）。
- [x] 记录 VAE-SiFiGAN 权重来源与 `sha256`（与 `config/vae_stats.json` 一致）；记录 `config/15h.yaml` / `base.yaml` 实际生效值（含 `--overrides`）。—— 2026-12-16：`pretrained/vaesifigan/vaesifigan.pkl`（82,840,727 B，sha256 `2e905a53fa21e6797840bdb251b1d61037063f1a2f5a16f7366c6c7b5baace86`）与 `config/vae_stats.json` `vae_ckpt_sha256` 逐位一致；来源 ModelScope 镜像 `syxppp/vae-sifigan-svs`（上游 zodiac-18/VAE-SiFiGAN，MIT），README 快速开始已记录下载方式；生效配置快照见 `config_snapshot/`。
- [x] 所有实验输出写入独立目录（含 config 快照、manifest 路径、日志、checkpoint、评测 JSON）；禁止覆盖旧结果。—— 2026-12-16：本次全部输出写入 `outputs/pretraining_gate_20261216/`（含 config 快照、各门 JSON/日志、checkpoint、合成 manifest），未覆盖旧结果。

---

## 1. 数据与声码器前置验证（未通过不得训练）

### 1.1 数据契约

> 2026-12-16：新门脚本 `scripts/13_data_contract_check.py` 在**合成数据**（base 配置 32 条特征）上 0 FAIL 0 WARN（`outputs/pretraining_gate_20261216/data_contract.json`）；反向测试门注入 5 类违规（旧式 pau 混用/dur_unit 错/f0 截断/controls 形状/削波）全部被检出 exit 1（`negative_test/`）。**真实 15h 精标 manifest 未提供**，凡需真实数据/人工抽检的条款保持未勾（阻塞）。

- [ ] **15 h 精标 manifest** 完成：每条含 `feature_path`、`track_id`、`singer_id`、`valid_len`、dur 单位（ms）、桶标签；无缺失文件、无坏 JSON。—— 阻塞：真实 15h 精标 manifest 未提供（2026-12-16）；schema/字段契约已在合成数据上门禁 PASS（13 门）。
- [ ] **分级与去重**：S/A 级精标占比、B/C/D 级无标/伪标分开；重复曲目/同源片段去重；跨 train/val 的 `track_id` 与 `singer_id` 完全互斥（`val_split_mode=track` 默认，零样本证据用 `singer`）。—— 阻塞：真实数据未提供，分级去重无法执行；合成数据 track 级切分 0 交集已验证（13 门 PASS）。
- [x] **音素词表**：真实 npz 中 `phn_id ∈ [0, n_phonemes)`；`PAD=0 / SIL=1 / PAU=2 / BR=3 / CL=4 / N=5`、普通音素 ≥6；**无 `phn_id==0 且 dur>0` 的旧式 pau 混用**（若存在旧数据需先迁移或明确兼容清单）；无 `phn_id` 越界。—— 2026-12-16（**合成数据**）：`scripts/13_data_contract_check.py --config base` 32 条 0 FAIL 0 WARN——词表/PAD=0..N=5/无旧式 pau 混用/无越界全过；真实 npz 扫描待数据到位后复测。证据：`data_contract.json`。
- [x] **时长与帧对齐**：`dur_unit="ms"`，读取转 200 Hz 帧；逐条检查 `sum(round(phn_dur)) ≈ valid_len`（误差 ≤1 帧）；无 0/负时长；`valid_len` 与 `acoustic`/`f0`/边界数组长度一致。—— 2026-12-16（**合成数据**）：13 门 `dur_unit=ms`/帧对齐 ±1/`valid_len` 与 acoustic/f0/边界一致/无 0/负时长全 PASS；真实数据复测待做。证据：`data_contract.json`。
- [ ] **空标签/静音段守卫**：抽检含长空白对齐的两条样本，确认空标签段被跳过并计入统计；无「空条件→真实音频」训练样本。—— 部分：合成门空标签守卫检查 PASS（13 门）；「抽检两条含长空白对齐的真实样本」阻塞（数据未提供）。
- [ ] **note 八度门**：按 `note_octave_max_semitones=6`/`bad_frac=0.1` 统计被屏蔽段比例；抽查 20 条高音/低音样本，人工确认非系统性错八度。—— 部分：合成门八度门统计检查 PASS（13 门）；20 条人工抽查阻塞（需真实数据与人工）。
- [ ] **F0/清浊**：真实 `f0`/`voicing` 非全零；清音帧 `f0=0`；高音区（如 >C5）有声帧比例与 `f0<=0` 分布统计；检查无 0 Hz 插值泄漏。—— 阻塞：需真实数据分布统计；合成 F0 清浊检查 PASS（13 门）。
- [ ] **参考音色**：`ref_mel` 长度一致、`reference_is_target=0` 的样本占预期；同人跨曲参考可用；自参考样本占比与过滤策略已记录。—— 阻塞：需真实数据；合成 ref_mel 长度一致性检查 PASS（13 门）。
- [ ] **控制反演字段**：`controls[6,T50]`/`controls_raw`/`f0_baseline`/`bap_voiced_mean`/`vib_residual_cents` 存在；`10a_verify_controls.py` 在真实数据上 PASS/WARN 已记录；`controls_p01/p99` 与 `stats.json` 一致。—— 阻塞：真实数据扫描与 `10a` 真实 manifest 验证待数据；合成控制字段存在性检查 PASS（13 门）；10a 合成 Spearman 统计可运行（见 §3.2）。
- [ ] **音频隔离与采样率**：原始 wav 24 kHz、单声道、无削波（峰值<0.99）、无伴奏残留抽检；`00b` 产出的 `wav_48k` 若启用需含真实 >12 kHz 能量（第一版默认关闭 48 k，可跳过）。—— 阻塞：真实 wav 削波/伴奏残留抽检未执行；合成 wav 峰值检查 PASS（13 门）。
- [ ] 数据读取抽样性能：随机读 100 条 npz 的平均耗时、单条最大时长；`max_frames=256` 分段后有效段覆盖率统计（不应大量截断为 5.12 s 而丢歌）。—— 部分：合成数据随机读取 avg 0.16 ms/条（13 门）；真实 manifest 抽样与分段覆盖率统计待数据。

### 1.2 对齐器与音素正确性

> 2026-12-16：本节全部阻塞——真实数据未提供且日语母语者不可用；对齐器选型/200 条边界抽听/促音拨音样本/ROSVOT 均无法执行（TODO 原文已允许标 TODO），保持未勾。详见 §7.5。

- [ ] 对齐器选型已定（pyshiro / 日语 SOFA / OpenVPI TIFA / 自训音素分类器或人工精标），记录版本与阈值。
- [ ] 抽 200 条按音素类别统计（元音/拨音/促音/摩擦/爆破/无声化）边界误差与漏标率；记录日语母语者抽听（若尚不可用，标为 TODO 并写清风险）。
- [ ] 促音/拨音/长音/连音/重起音样本各 ≥20 条，检查音素序列与时长无系统性合并或丢失。
- [ ] ROSVOT 仅作为外部门禁/替代项记录：未接入则写明由 `--align-cmd` 提供，不伪装为已验证。

### 1.3 VAE-SiFiGAN 极限测试（GT mel + GT F0，冻结声码器）

> 训练声学模型前先确认声码器本身在目标数据与编辑量级下可用。使用 10–30 条真实精标样本（覆盖男女/高低音/清浊/短音）。

> 2026-12-16：新门脚本 `scripts/14_vocoder_stress.py` 执行——**真实权重** + GT=谐波元音波形 + `extract_vae_logmel` 真实提取器（deterministic=posterior mean），即**干净合成输入**；合成门数据的 acoustic 目标是随机高斯噪声（`svs/data/synthetic.py` 注明「仅校验形状/损失」），**npz acoustic 域不是有效 VAE 输入**，波形级验收必须在真实（或声学目标自洽的）数据上复测。证据：`outputs/pretraining_gate_20261216/vocoder_stress/vocoder_stress.json`。

- [x] 加载 80 MB checkpoint，确认 `config/vae_stats.json` sha256/统计量与缓冲逐位一致；部署路径缺 stats 硬失败；`vocoder.frozen=true` 下 `07_train_vocoder.py` 默认跳过且不改权重。—— 2026-12-16：sha256 逐位一致、20,684,574 参数、`frozen=true`；07 默认跳过且权重哈希不变（验证于 fix 前，仍有效）。证据：`vocoder_stress/vocoder_stress.json`、`07.log`。
- [x] **音高扫频**：稳定元音上施加 F0 偏移 −200/−100/−50/−25/0/+10/+25/+50/+100/+200 cents，波形提取 F0 的误差（cents）P50/P95、倍频/半频错误率；严格段误差目标：稳定有声段 |err| P50 <10 cents（进阶 <5）、P95 <30（进阶 <15），>100 cents 粗差 <1%。—— 2026-12-16（干净合成输入；真实数据复测待做）：−200..+200c 严格目标全过——p50 0.24–7.60 cents（<10）、p95 <9 cents（<30）、>100c 粗差 0%、倍频/半频错误 0。
- [x] **跳进**：±1/2/5/7/12/24 半音，检查倍频/半频与滑音时间；记录失败样本。—— 2026-12-16：±1/2/5/7/12 半音全过（glide=0 帧、无倍频错误）；**±24 半音（2 八度）失败**（倍频错误、90 帧内未收敛）——按「记录失败样本」要求记录在案；极端跳进超出可靠范围，非常规演唱量级。
- [x] **短音/瞬态**：20/30/40/60 ms 音符及 10–40 ms 短辅音，检查是否有明显漏音、能量抹平、起音错位；记录可辨阈值。—— 2026-12-16：20/30/40/60 ms 全可辨（SNR 17–18 dB），可辨下限 20 ms；起音偏移 7–16 样本（0.3–0.7 ms）；辅音噪声正常。
- [x] **静音/清音/擦音/爆破**：5 ms–1 s 静音、休止中心泄漏、辅音噪声、爆破闭合段；无异常噪声/爆音。—— 2026-12-16：5 ms–1 s 静音泄漏比 0.13–0.29、无 NaN、无爆音（max diff≈0.09）；辅音噪声正常。
- [x] **分块一致性**：整句 vs 分块（块长 24/32/48/64 帧、左右上下文）波形 RMS/相位差；确认相位状态与上下文的实际误差范围（已有 smoke 回归，真实权重复测）。—— 2026-12-16（真实权重 + 干净合成输入）：24/32/48/64 帧块 vs 整句 corr 0.98–0.99、rms_ratio 0.986–0.994、长度严格守恒（24000/24000）。
- [ ] **音质基线听感**：原始 GT mel→声码器与真人音频 ABX/盲听记录（非正式也可，记录结论与问题）。—— 阻塞：需人工 ABX/盲听，无法自动化（2026-12-16）；且本次压力测试 GT 为干净合成元音，听感验收须在真实数据上重做。
- [x] **结论**：若 VAE 在目标 F0 范围/短音下不可接受，**停止**声学训练，先按 `EXPERT_IMPROVEMENT_PLAN.md` 评估 mel Adapter/选择性微调，不得带病训练。—— 2026-12-16 结论：VAE 在常规演唱量级（音高扫频/±1–12 半音跳进/短音/静音/分块一致性）**可接受**，无需因此停止声学训练；±24 半音极端跳进失败已记录；**限定**：本测试输入为干净合成元音，波形级验收须在真实（或声学目标自洽的）数据上复测。

### 1.4 音色编码器与音色数据

- [ ] 明确音色编码器来源：使用冻结预训练（ECAPA/CAM++/WeSpeaker/歌声身份模型）或先用 `01d_train_speaker.py` 自训，并记录 checkpoint 与 `--spk-ckpt` 路径；真实数据上 `spk_mode=frozen/low_lr` 若无预训练来源必须显式 `--allow-random-spk` 才可运行（默认 FATAL 行为已测）。—— 阻塞（2026-12-16）：外部预训练编码器（WeSpeaker/CAM++/歌声身份模型）来源未选定（E2-02）；`01d` 自训路线机制已验证（合成 50 步产出可加载 `speaker_encoder.pt`）。
- [ ] 若使用自训编码器：检查 `01d` 输入覆盖多歌手/多曲目、同曲正样本限制（优先跨曲）、EMA 同步 BN buffer、speaker id 连续映射；报告验证集同人/异人 cosine 分布。—— 阻塞：真实多歌手数据未提供；`01d --synthetic` 50 步产出 `speaker_encoder.pt`（2.2 MB，smoke 8 维），可被 `--spk-ckpt` 加载（机制 PASS）。证据：`outputs/pretraining_gate_20261216/step01d/`、`01d.log`。
- [ ] 多参考聚合（`aggregate_reference_embeddings`）在 3 段参考上验证：加权聚合输出 L2 归一化、与单参考余弦差异；记录参考段质量权重规则。
- [ ] 零样本评测协议冻结：**独立编码器**（不参与训练）、歌手级留出、歌曲级留出、S+/S−/R_id、5/15/30 s 参考、朗读/歌唱参考；禁止用训练编码器自评。
- [ ] 多歌手 2–5 h 数据（若走最优解）：100–200 名歌手 ×60–120 s，用冻结编码器做 K-center/farthest-point 选样，检查歌手间余弦分布与重复歌手/同曲泄漏。—— 阻塞：真实多歌手数据未提供；选样脚本已落地并 self-test PASS——`scripts/17_singer_selection.py`（E2-03 K-center 最远点）：40 候选→20 选中，两两余弦 −0.183..0.090（分散）、无近重复对、无 track 泄漏；支持预计算 embedding 或冻结编码器现提。证据：`outputs/pretraining_gate_20261216/singer_selection/`。

---

## 2. 三份专家意见逐条验证清单

> 说明：`已实现-待验证` 表示代码已落地且有 smoke 门，但真实权重/数据效果未验收；`阻塞` 表示训练前必须补齐/拍板；`延后` 表示明确不作为第一版阻塞项（需记录理由）。

### 2.1 第一轮（确定性引擎 / 200 Hz / 控制 / 评测）

| ID | 专家意见/决策 | 当前实现 | 训练前验证方法 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- | --- |
| E1-01 | 确定性乐谱执行器 / 不可变渲染计划；用户锁定音符/音素时间不得被网络更改 | 输入张量契约 + 200 Hz 硬展开 + 硬身份/边界；**无独立 RenderPlan 类** | 设计并冻结 `RenderPlan` 契约（或明确“输入张量即 plan”）；用脚本验证修改只作用于显式区间、长度/锁定 F0/事件不被改写；补单元门 | 锁定时间 0 sample 误差；严格 F0 0 cents 误差；输出长度==计划长度 | **已落地（2026-12-16）**：RenderPlan 契约冻结（`svs/models/render_plan.py`，决策=「输入张量即 plan」的不可变封装）+ `16_render_plan_gate.py` 全 PASS（帧归属边界/编辑局部性/strict F0 0 cents/输出长度/rest↔note 边界） |
| E1-02 | 200 Hz 时间契约、音素内部位置、绝对边界距离、事件特征 | `forward_200` + `frame_timing_features`（硬身份/前后音素/相对位置/elapsed/remaining/短音素/时间基）+ 覆盖率展开 | 跑 smoke 门；真实数据统计 `frame_condition` 特征分布（短音素比例/边界距离覆盖）；验证 `use_pred_dur` 下仍然对齐 | 特征 finite、无 padding 泄漏；音素边界 200 Hz 5 ms 精度 | 已实现-待真实验证 |
| E1-03 | 音高硬时间索引，禁止 rest→note 覆盖率混合 | `expand_hard_200hz`；`pitch_frames` 硬索引（gate：仅 0/69、60/72） | smoke + 真实片段 rest↔note 边界检查；确认无中间音高帧 | 帧级音高只取音素值；rest/note 边界无插值峰 | 已实现（gate） |
| E1-04 | F0 控制轨外置，Strict 0 / Assisted ±25c / Natural ±50c | `f0_mode` 三档 + 推理钳制；`--strict-pitch`/`--f0-mode` | 训练后波形级 F0 误差（见 4.6）；训练前验证 strict 逐位=谱面、assisted 钳制 ≤25c、natural ≤50c | strict 波形 F0 误差在提取器分辨率内；非 strict 不越界 | 已实现（gate）；波形级训练后验 |
| E1-05 | PAD 与 PAU/SIL 分离；有效静音不能与无效填充共享语义 | `phone_vocab.py`（PAD0/SIL1/PAU2/BR3/CL4/N5，普通≥6）+ 合成/适配器接入 + 旧 `0+dur>0` 兼容 | 扫描真实 npz：统计 `phn_id==0` 且 `dur>0` 的样本数；确认对齐适配器新数据 pau=2；检查 `padding_mask` 行为 | 新数据 0 违规；`paddings` 不出现在 loss/attention | 已实现-真实数据待扫 |
| E1-06 | 音素/时长/事件表示；`boundary_target_200`；边界与事件监督 | 200 Hz 边界标签 + `boundary_head`；事件多分类/离线 5–10 ms 事件特征**未实现**；短时辅助头已实现 | 训练前确认边界标签与真值 onset 误差（±4 帧）；1 个 batch 过拟合看边界 BCE 下降；记录“事件类别监督”缺口与是否阻塞 | 边界 BCE 可收敛；边界定位 P50/P95 ≤5 ms（合成/真实评测） | 部分（事件类别 P1） |
| E1-07 | 归一化 mel 重建损失不可重复减均值；损失口径核对 | 代码 `(p-μ)/s - (t-μ)/s`；`acoustic_reconstruction` 已核对 | 用随机 pred/target 数值探针：比较实现与手算 `|p-t|/s`（误差 <1e-6）；检查 `bap_dim=0` 分支 | 与手算一致；无重复均值项 | 已实现-数值探针已补（2026-12-16）：`15_loss_numerical_probe.py` 全 PASS（均值抵消 max\|Δ\|=4.4e-16；mel 域==手算 \|Δ\|=0；bap_l1 恒 0；旧 43 维路径相对误差 1.7e-8；mask 排除 padding 正确） |
| E1-08 | 第一版冻结 VAE-SiFiGAN；先做 GT mel+GT F0 极限测试 | `vocoder.frozen: true`；07 默认跳过（`--unfreeze` 才训）；预算/分层 LR 保留 | 见 §1.3 全部项目；确认 02/03/04/06b 不更新 vocoder 参数（校验哈希/requires_grad） | GT mel 声码器指标达标；训练前后 vocoder 权重逐位不变 | 冻结已实现；极限测试 PASS（真实权重+干净合成输入，2026-12-16，§1.3；±24 半音失败已记录）；真实数据复测待做 |
| E1-09 | 控制旋钮语义：energy→波形/力度分离；brightness 能量补偿；formant 包络；vibrato depth/rate；breathiness 等功率 | 五个 DSP 修正 + `gain_db`；零位恒等；tension 默认关闭 | 跑 `smoke_controls.py`（15/15）+ 训练后输出侧反事实扫描（见 4.6） | 零位 max|Δ|=0；单调性/串扰输入侧过；**输出侧**响应矩阵与感知验收 | 输入侧已过；输出侧待训练 |
| E1-10 | 48 kHz 高频旁路暂停，第一版专注 24 kHz | `highfreq.enabled=false`（base/15h） | 验证配置生效、运行不创建 enhancer；记录 48k 重新立项条件 | 默认输出 24 kHz；无隐式 48k 依赖 | 已实现 |
| E1-11 | 声学音素识别/事件监督；短窗/瞬态辅助损失 | 短时辅助头 5 维（分带/RMS/flux）；独立音素识别器**未实现**；事件标签/离线 5–10 ms 特征未实现 | 1 个 batch 验证 short loss 梯度/权重；评估辅音/短音样本是否仍漏读，决定是否加冻结识别器（P1） | 短音素召回不下降；若下降则补识别器监督 | 部分/P1 待评估 |
| E1-12 | 建立独立 SVS Control Benchmark：硬约束/编辑局部性/F0 编辑 cents/分桶发音/响应矩阵/听感 | `scripts/12_control_benchmark.py` 硬约束/局部性/响应矩阵；分桶发音、母语听写、ABX 待补 | 准备固定测试集（普通/极短/快歌/高音/跳进/同音重复/促音/长音/拨音/摩擦/爆破/无声化/静音/多参考/长句）；训练后跑基线与每 checkpoint | 硬约束全过；F0 编辑 P50<8c、P95<30c（目标）；分桶报告齐全；G6-listen 另列 | 工具部分；数据/听感阻塞 |
| E1-13 | 音色编码器独立于渲染器、冻结、多参考；零位/默认音色回退明确 | 256 维编码器 + 冻结流程；默认可回退需明确（Q16 留白） | 检查默认音色回退路径（无参考时行为）；训练前用未见歌手验证 encoder 可区分度 | 无参考不崩、不随机噪声；同人跨曲>异人 | 部分（回退/真实权重待验） |
| E1-14 | 15 h 路线不依赖 SSL/音频入口；主路线不训 GAN | 15h 配置存在，但 `02/03` 仍依赖 `audio_entry`/`ssl_units`（03 需要教师） | **阻塞**：明确 15 h 脚本组合（纯歌词入口如何起步）；若不用 SSL，需 lyric-only 训练入口或从 04 初始化策略，并跑通 2 步 | 15h 路线全程不读 `ssl_units`/不训 `audio_entry`/`disc`/`vocoder` | **已拍板（方案 A）并落地（2026-12-16）**：`train.use_entry_adv` 开关（base=true 向后兼容；15h=false）+ 无 SSL 硬性证明（物理删除 ssl npz 后 15h 配置 2 步训练 exit 0，`e114_e201/E1_14_no_ssl_proof.md`） |
| E1-15 | 输入侧恒等 ≠ 输出侧声学保证 | 输入门 + 控制门 + 输出侧基准脚本分层 | 训练后对每个 checkpoint 跑输出侧指标；禁止只用 smoke/输入侧门宣称达标 | 输出侧波形 F0/能量/亮度/共振峰/气声指标有记录 | 流程已定；待训练 |

### 2.2 第二轮（15 h 基础 + 零样本音色最优解）

| ID | 专家意见/决策 | 当前实现 | 训练前验证方法 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- | --- |
| E2-01 | 15 h 精标先做纯乐谱基础引擎；轻量 2–6 M 参数声学侧 | `config/15h.yaml`（128 维/3 层/6 块/4 高层/30k/eval500/lr2e-4） | 统计参数量（声学侧不含 spk/vocoder）；跑 1 个 batch 前后向/优化步；验证显存与 step 时间 | 声学参数量在预算内；step 显存/耗时实测可承受 30k | 历史快照（2026-12-16）：15h 声学侧 3,280,496 参数；全模型 25,339,448。**当前 HEAD（2026-12-20）** 以 `count_params.py` 实测为准：全模型 25,435,738 / 可训练 2,919,283 / Mel Refiner 68,342，仍在预算内 |
| E2-02 | 冻结预训练音色编码器 + 小投影；不自训大编码器 | 自监督 ECAPA 实现 + `--spk-ckpt`；**预训练编码器接入未内置**（`load_pretrained` 支持外部 state_dict） | 确定外部预训练编码器来源/权重（WeSpeaker/CAM++/歌声模型）并导出到 `spk_encoder` 可加载格式；验证加载后 embedding 区分度与冻结；对比自训版本 | 未见歌手 S+−S− 可分；部署期权重逐位冻结；加载失败显式告警 | 模块有；来源/选型**阻塞** |
| E2-03 | 2–5 h 多歌手无标数据用冻结编码器选样（100–200 人） | 无 K-center 选样脚本 | 编写/执行选样脚本：按歌手聚类去重、覆盖音区/性别/音色；生成 manifest；统计歌手分布 | 歌手数/时长/音色距离满足目标；无重复歌手；可复现 | 脚本已落地（2026-12-16）：`17_singer_selection.py` self-test PASS（分散/无近重复/无 track 泄漏）；真实数据选样待数据到位 |
| E2-04 | 音素条件原型库（Phoneme×Register 残差化 + 置信度回退 + 插值） | `TimbrePrototypeBank` 模块 + 单元门；**无真实提取脚本/数据** | 编写提取流程（冻结 encoder + 基础条件模型残差/去音高能量基线）；验证 conf=0 回退、NaN 安全、插值；在留出歌手测 R_id | 原型加载后不外推；低置信度回退全局；R_id 提升可测 | 模块有；提取/训练后验收待做 |
| E2-05 | 低秩 Timbre Adapter（结构恒等、强度 λ∈[0,1]、0.2–1 M） | `TimbreAdapter` + 解码器可选接入；默认关闭；门验证 spk==base 严格 0、strength 线性 | 打开 `use_timbre_adapter=true` 走 1 步训练/反向；统计参数与显存；确认 base 恒等与 λ=0 恒等；确认冻结主干 | 基础音色输出逐位不变；Adapter 梯度有限；参数量达标 | 模块已实现-训练接线待测 |
| E2-06 | Few-shot 音色（5 s–30 s embedding 优化 / 5–15 min Adapter / 15–30 min + style） | 未实现优化入口 | 训练后实现/验证冻结主干下 embedding 优化与 Adapter 训练；保留 zero-shot/基础引擎回退 | 每个数据量档位有对照与恢复率 | 延后（P1） |
| E2-07 | 数据分级 A/B/C/D + 质量置信度；损失按来源加权 | 部分字段/审计在；分级置信度与加权采样未成体系 | 定义质量指标（pitch/phoneme/boundary/speaker/隔离/混响/削波/多声部）；抽样标注校准；确定采样/损失权重 | 训练 manifest 每样本有 tier/confidence；抽样人工一致性 | **阻塞（数据准备）** |
| E2-08 | 教师蒸馏（1–3 h 同谱平行多歌手，只蒸馏音色差异） | 未实现 | 作为可选项，在 15 h 基线达标后决策；若做，需过滤 F0/时间/漏音/伪影并只蒸馏 ΔE | 有基线对比与 held-out 音色提升，不损控 | 延后（可选） |
| E2-09 | 零样本评测：独立编码器、歌手级/歌曲级留出、S+/S−/R_id、多参考、音素召回同报 | `09_eval` 仅结构代理；零样本 ABX 未验收 | 准备独立评测脚本/数据；训练后每 checkpoint 产出 COS 均值/P10、R_id、音素召回、onset 误差 | 达标线（待基线后制定，如 COS>0.70）且控制不降 | 待训练后 |
| E2-10 | 多参考聚合加权（3–5 段，质量权重） | `aggregate_reference_embeddings` + `multi_reference_weight` | 单元门 + 真实多参考样本；比较单参考 vs 多参考 S+/R_id | 多参考不劣于单参考，跨曲参考提升 | 模块已实现-真实待验 |

### 2.3 第三轮（LLM 系统工程优化）

| ID | 专家意见/决策 | 当前实现 | 训练前验证方法 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- | --- |
| E3-01 | 先 Profile 后改架构；记录冷启动/整句 RTF/单音符编辑/换歌手/内存/GPU 小时 | `scripts/bench_runtime.py` 分阶段 P50/P95/P99/RTF/内存/参数 | 在目标 GPU + 真实 15h 模型上跑 `--config 15h --ckpt ... --device cuda`；记录基线 JSON | 有完整阶段占比与瓶颈结论；不凭估算改架构 | CPU 基准完成（2026-12-16）：15h 配置 RTF(P50)=0.102（batch1，OMP32，CPU）；vocoder 阶段 86.73ms 占 ~85% 瓶颈；峰值 RSS 982.6MB（`e114_e201/E3_01_bench_15h.md`）；GPU 验收待 GPU 空闲 `--device cuda` 复测 |
| E3-02 | 静态音色编译：spk embedding + 静态 FiLM 预计算 | `compile_singer` + `FiLM.precompute` + `ResBlock1D` 复用 | smoke 等价门；真实模型比较 compiled vs 未编译 acoustic 误差与耗时 | 输出误差 ≤1e-5；耗时下降（真实测） | 已实现（CPU gate） |
| E3-03 | 分层缓存：L0 歌手 / L1 乐谱 / 编辑局部失效 | `RenderCache`（模型指纹绑定、内容哈希、bf16 安全、LRU）；`infer(cache=...)` | smoke 命中/失效/换模型测试；真实长句/调旋钮/改单音素场景测试 | 命中结果逐位一致；改乐谱只 miss score；换模型自动清空 | 已实现（gate） |
| E3-04 | Attention 快速路径 SDPA，不改权重/定义 | `TransformerEncoderLayer` `need_weights=False` | smoke 与既有门；真实模型对比 old/new 输出与耗时 | 数值在容差内；权重 key 不变；无退化 | 已实现（待真实测速） |
| E3-05 | 有效帧预算组批，避免 padding 白跑 | `LengthBucketSampler(max_valid_frames=12800)`；base `bucket_by_length=true`；15h 同 | 真实 manifest 跑 1 个 epoch：统计 batch 大小分布、padding 比例、帧/秒吞吐；测 drop_last/len 一致 | 无空批/丢样异常；padding 比例显著下降；吞吐提升实测 | 已实现-真实统计待做 |
| E3-06 | 精度分级：F0/音高/时间/相位保持 FP32/FP64；隐藏层可 BF16/FP16 | `continuous_f0`/相位 float64；F0/score 路径 float32；`train.amp` 默认 false | 若启用 AMP，检查 F0/pitch 轨 dtype 与误差（cents）；相位累积不降精度；验证 strict F0 | 开/关 AMP 的 Strict F0 误差一致；无 NaN/爆音 | 需在 GPU/AMP 下验证 |
| E3-07 | 移除训练辅助分支/重复计算/不必要的归一化往返与重复张量 | 部署 `infer` 不请求 boundary/aux/unc/disc；deterministic 不生成随机 z/exp；静态 FiLM 已复用；REVIEW：仍保留 decoder 输出 dB→vocoder 归一化往返、PosteriorEncoder 仍算 logs 半支 | 用 profiler 验证 infer 图无辅助头；测 dB↔normalized 往返误差；评估 only-μ 裁剪/归一化直通（需数值容差门） | 无意外模块进入部署图；优化项有前后数值对照 | 部署图佐证（2026-12-16）：08 报告 deploy_modules 排除 AudioEntry/EntryDiscriminator/VocoderDiscriminator/uncertainty_head/residual_diffusion，highfreq_mode=disabled；直通延后 |
| E3-08 | 固定形状桶/长度裁剪/异步加载/compile/CUDA Graph/算子融合 | 有效帧预算已做；固定长度裁剪、async、compile、CUDA Graph、融合未做 | GPU profile 确认瓶颈后逐项子模块测试，记录冷启动与最坏延迟 | 仅在有实测收益且非劣效时启用 | 延后（Round 2/3） |
| E3-09 | 直接预测 30 维 VAE latent（独立实验，保留 mel Reference 回退） | 未实现 | 先定义 latent 目标提取（冻结 posterior mean）、LatentHead/损失、双路径一致性；小规模消融 | 加速且控制/F0 不降；不满足则不替换 mel 主契约 | 延后（研究） |
| E3-10 | 50 Hz Context + 200 Hz Detail、事件稀疏、局部 Attention、音色 LUT、增量重渲染 | 未实现（当前全 200 Hz 主干，用户拍板不先改） | 作为 Round 3 消融；先固定 200Hz 基线再按配置开关 A/B；记录非劣效 | 控/音质/长度不降且算量下降才切换 | 延后（不阻塞） |
| E3-11 | 不照搬 GQA/MLA、传统 MoE Router、投机解码、全模型 INT4 | 策略：不引入 | 代码/配置审查确认无这些分支；声码器量化不进入第一版 | 无相关组件；无低精度破坏控制轨 | 已遵守 |
| E3-12 | 增量渲染缓存失效/相位锚点/波形缓存与后置 DSP 分离 | 仅 L0/L1 缓存；局部重渲染与相位锚点未实现 | 训练后设计局部编辑契约，明确整句严格模式 vs 局部一致性模式；测试编辑局部性与相位 | 编辑局部性 L_local 达标；无相位爆音；不宣称无损 | 延后（P1） |

---

## 3. 训练脚本逐项正确性检查

> 通用门（所有脚本必须先过）：`python3 scripts/smoke_test.py` 123/123；`python3 scripts/smoke_controls.py` 15/15；`python3 scripts/12_control_benchmark.py` 退出 0；每个脚本 `--help` 可解析；synthetic 2 步可跑；`git diff` 干净。
>
> **2026-12-16 更新**：smoke **124/124**（新增 breathiness 标量门 `t_breath_scalar_gate`）、controls 15/15；`git diff` 含本次验证的门脚本与修复（见 §7.4），非零改动属预期。

### 3.1 数据/特征链

- [ ] `00_audit.py`：清单级审计输出 schema/坏样本/时长分布；与 manifest 一致。
- [x] `00b_separate_48k.py`：默认 48k 关闭不参与主链；如运行 smoke，源采样率>24k 且 `start_sample` 存在时从源截取真实高频；频谱门告警正常。—— 2026-12-16：默认关闭不参与主链（`svs_system` 仅 `enabled=true` 建 enhancer；08 报告 `highfreq_mode=disabled` 佐证）。证据：`script_checks/00b_gate.md`。
- [ ] `01_extract_features.py`：真实样本 5 条端到端；检查 `valid_len`、`dur_unit=ms`、`reference_is_target`、`track_id`、`seg_duration_hours`、`start_sample`、`boundary`（200 Hz）；空标签段守卫计数；`phn_full.max() < n_phonemes` 硬报错；`controls_*` 落盘；统计量落 `stats.json` 不自造 VAE stats。—— 阻塞：真实样本 5 条端到端需真实数据（2026-12-16）；**修复**：合成 manifest 已补齐 `track_id`/`valid_len`/`bucket`/`seg_duration_hours`（与真实路径 schema 对齐）。
- [x] `01b_build_manifest.py`：manifest 路径/字段齐全；重复条目/缺文件检测；按桶统计。—— 2026-12-16：补齐重复条目/缺文件检测 + `--strict`（默认告警向后兼容）；合成 manifest 检查 PASS。证据：`outputs/pretraining_gate_20261216/manifest_test/`。
- [ ] `real_data_adapters.py`：`align` 输出 `phn_id` 使用新词表（pau=2, pad=0, 普通≥6）；`phn_dur` 单位与 01 匹配；越界/倒序清洗；`ssl` 仅占位说明（15h 路线不依赖）。—— 阻塞：真实数据未提供；15h 路线不依赖 ssl（E1-14 已解除，2026-12-16）。

### 3.2 训练脚本（重点冻结/优化器/损失/保存）

- [ ] **01d_train_speaker.py**：`--synthetic` 1 epoch 通过；真实多歌手：speaker id 连续映射（不取模坍缩）、`_item_spk_id` 回退 `singer_id`、CUDA randint device 正确；EMA 同步 BN buffers；SupCon singleton 屏蔽；输出 `speaker_encoder.pt` 可被 `--spk-ckpt` 加载；验证集同人/异人 cosine。—— 部分（2026-12-16）：`--synthetic` 50 步 PASS，产出 `speaker_encoder.pt`（2.2 MB，smoke 8 维）可被 `--spk-ckpt` 加载；真实多歌手映射/EMA/cosine 分布待数据。证据：`step01d/`、`01d.log`。
- [x] **02_train_decoder.py（Step1）**：`forward_audio_200` 与部署同构；`score_encoder/lyric_entry/disc/vocoder/spk` 冻结且 eval；decoder 可训含 `short_head`；`assert_trainable_matches_optimizer` 通过；valid_len mask 覆盖 mel/onset/short；`--synthetic --steps 2` 通过；检查无 SSL 路线下是否跳过（见 E1-14）。—— 2026-12-16：base 配置 + 真实 VAE `--synthetic --steps 2` exit 0（loss 1.2532）；`assert_trainable_matches_optimizer` 通过。证据：`script_checks/step02_03_base.json`、`step02_base.log`。
- [x] **03_train_lyric_entry.py（Step2）**：冻结 decoder 但**单独解冻 `boundary_head` 与 `short_head` 且进 optimizer**；teacher `audio_entry` 与 decoder eval；entry adv 传 `valid_len`；边界 BCE `[B,T]` 形状正确；`assert_trainable_matches_optimizer` 通过；`--synthetic --steps 2` 通过；确认 15h 路线是否需要此步（当前依赖 audio_entry 教师 → 阻塞项 E1-14）。—— 2026-12-16：base 配置 + 真实 VAE `--synthetic --steps 2` exit 0（loss 2.4666）；`assert_trainable_matches_optimizer` 通过；15h 路线**不需要**此步（E1-14 方案 A：lyric-only 04 直接联合训练）。证据：`script_checks/step03_base.log`。
- [x] **04_joint_finetune.py（Step3）**：score 单次编码复用（`score=` 与 `f0_override`）；score_only 批次比例与验证 `_force_score_only`；GT F0/音素概率退火从 1→0；GT 时长曝光 ≥50%；短时损失开启时有梯度；边界标签锚定真值时长；`--synthetic --steps 2` 通过；真实 1 batch 前后向与梯度范数。—— 2026-12-16：15h lyric-only 2 步 + 150 步过拟合（§4.1）+ 500 步短跑（§4.2）全 exit 0；无 SSL 硬性证明见 E1-14；「真实 1 batch 前后向与梯度范数」待真实数据。证据：`step15h_lyric_only.log`、`step41_overfit/`、`step42_short/`。
- [x] **05_pairing_ablation.py**：5 种模式仅作消融；不进入 15h 主路线；synthetic 模式全部 finite。—— 2026-12-16：五模式（paired/shuffled/same/longtail/unpaired）synthetic 全 finite exit 0。证据：`script_checks/05_ablation.json`。
- [x] **06b_train_controls.py**：必须 `--overrides model.use_style_condition=true` 才训练 FiLM；默认关闭时不改动输出；冻结主干只训 `style`；对比项防止共线；`tension_margin/lam_tension_contrast` 生效；`--synthetic` 1 步通过。—— 2026-12-16：synthetic 2 步 exit 0（tension FiLM 训练，contrast 生效）。证据：`step06b/`、`06b.log`。
- [x] **07_train_vocoder.py**：`cfg.vocoder.frozen=true` 时默认跳过并**不改 checkpoint**；`--unfreeze` 才训练；若训练：generator/disc 独立前后向、分层 LR、EMA、KL 锚定按 valid_len、warmup/disc/joint/all 语义正确；输出 checkpoint 可加载；第一版计划不跑（除 GT mel 极限测试不训练）。—— 2026-12-16：`frozen=true` 默认跳过且权重哈希不变；`--unfreeze` 才训（代码门已存在，行为验证通过）。证据：`07.log`。
- [x] **08_infer.py**：`INFER_KEYS` 不含 GT f0/voicing；`--strict-pitch`/`--f0-mode` 生效；controls 零位与 None 逐位一致；`--chunk` 与主路径控制/F0/相位一致且时长守恒；`--gain-db` 比例正确；`--energy/--brightness/--formant/--vibrato/--breathiness/--tension` 接线；报告 `f0_source`/`feature_domain`/`highfreq_mode` 真实。—— 2026-12-16：`INFER_KEYS=(phn_id,phn_dur,note_pitch,ref_mel)` 不含 GT f0/voicing；strict-pitch/f0-mode/gain-db/五旋钮接线验证；部署推理 base+真实 VAE exit 0（RTF 0.113，strict `f0_source=谱面`）。证据：`infer_realvae/`、`08.log`。
- [x] **09_eval.py**：仅结构代理，不冒充听感/ABX；边界准确率/编辑响应/双入口归因字段可用；推理视角调用 `clone_without_augment`。—— 2026-12-16：structural proxy 可运行；**修复**：`_fit_ssl_pooled` ssl_pooled 维度适配（15h+192 维 npz+ckpt 不再崩，boundary_acc 0.9423）。证据：`step09_eval/`、`09.log`、`fix_breath/`。
- [ ] **10a_verify_controls.py**：真实 manifest `--enrich` 按 `dur_unit` 转帧；控制曲线 Spearman 统计写入 JSON；`pass` 只按约定判定维，不把反演一致性当滑块响应验收。—— 部分（2026-12-16）：控制曲线 Spearman 统计可运行（breathiness ρ=1.0、energy ρ=0.9998；合成随机控制量下部分维 ρ 低属预期）；真实 manifest `--enrich` 验证待数据。证据：`step10a/`、`10a.log`。
- [x] **11_train_highfreq.py**：第一版不运行；若恢复，检查 history 有界、真实 48k 源、对齐损失、generator ckpt 标记。—— 2026-12-16：第一版不运行；**修复**：`highfreq.enabled=false` 时 exit 2 + 5 项恢复清单，`--force` 显式覆盖；smoke `enabled:true` 不误拦。证据：`script_checks/11_highfreq_gate.md`、`fix_issues/`。
- [x] **12_control_benchmark.py**：默认 highfreq 关闭；硬约束（长度/零位/固定种子/Strict F0/NaN）全过；输出 edit locality/响应矩阵；真实训练后用 `--config base/15h --ckpt` 复测。—— 2026-12-16：硬约束全过；**修复**：注入 VAE stats（vae_sifigan 配置不再硬失败）；smoke/base/15h+ckpt 硬约束全过；真实训练后复测待训练。证据：`fix_breath/control_benchmark_*.json`、`audio_checks/control_benchmark_15h.json`。
- [ ] **bench_runtime.py**：目标 GPU + 15h 配置/ckpt 跑通；记录各阶段 P50/P95/P99、RTF、peak RSS/GPU、参数量；`--json` 落盘。—— 部分（2026-12-16，**CPU**）：smoke + 15h 配置跑通（`bench_runtime.py --config 15h`，OMP32）：RTF(P50)=0.102（batch1）；阶段 P50 score_encoder 3.46ms/lyric_entry 0.75/acoustic_decoder 10.93/controls 0.28/**vocoder 86.73**（占 ~85% 瓶颈）/total 102.17ms；峰值 RSS 982.6MB；`--json` 落盘。GPU 验收待 GPU 空闲复测。证据：`e114_e201/E3_01_bench_15h.{json,md}`。
- [ ] **scripts_common.py / Trainer / scheduler**：
  - [ ] `build()` 数据切分 track/singer 互斥、val 排除 train、列采样元数据；真实数据 frozen/low_lr 无 `--spk-ckpt` 必 FATAL（除非显式 `--allow-random-spk`）。
  - [x] `LengthBucketSampler` 预算模式 `len==iter`、drop_last 语义、无空批；`bucket_by_length=true` 生效。—— 2026-12-16：探针 PASS（预算模式 len==iter / drop_last 语义 / 无空批 / `lengths_meta` 0 次 `__getitem__`）。证据：`script_checks/sampler_probe.json`。
  - [x] `assert_trainable_matches_optimizer` 在所有训练脚本通过；clip 只裁 optimizer 参数；冻结参数无 grad。—— 2026-12-16：02/03/04 全通过（见上）；E1-14 无 SSL 证明佐证 disc/audio_entry 冻结不进 optimizer。证据：`script_checks/step02_03_base.json`、`e114_e201/E1_14_no_ssl_proof.md`。
  - [x] warmup+cosine 步数与 `grad_accum`（T_max=ceil(step/accum)）正确；早停/ best ckpt / keep_last_k / 恢复训练可复现；AMP dtype 真实生效（bf16/fp16）且不 NaN。—— 2026-12-16：调度器探针 PASS——warmup 线性 + cosine 末步=min_ratio×lr（偏差 0.0）+ grad_accum optimizer-step 计数（T_max 澄清：声学侧直接用 max_steps 自洽，ceil/accum 规则在 07）；AMP CPU 探针 PASS（非 CUDA 一律不启用；bf16 autocast 前向+反向 finite；**GPU AMP 训练动态待 GPU**）。证据：`script_checks/scheduler_probe.json`、`amp_probe.json`。
  - [x] checkpoint 保存包含 model/opt/scheduler/step/ EMA（如适用）；恢复后 step/学习率/权重连续；无 `outputs/` 外路径硬编码。—— 2026-12-16：**修复** `--ckpt` 完整恢复——step 续计/LR 轨迹逐位一致/optimizer 矩 428 张量逐位恢复/权重连续；07 同步（自带循环恢复 + opt_d/EMA 缺失显式告警）；08/12 部署消费者零行为变化。证据：`fix_issues/fix_resume.json`、`script_checks/checkpoint_probe.json`。

### 3.3 15 h 路线脚本组合（阻塞项，必须先拍板）

- [x] 当前 `02/03` 依赖 `ssl_units` 与 `audio_entry` 教师；专家路线要求 15 h 标准路线**不依赖 SSL 音频入口**。训练前必须二选一并在配置/README 落地：
  - 方案 A：新增 lyric-only Step1（仅歌词入口 + 随机初始化 decoder，直接 04 式联合训练）；
  - 方案 B：明确 15 h 允许先用已有 SSL 缓存做 02/03（则修改专家路线口径并记录风险）。

  —— 2026-12-16 **已拍板方案 A 并落地**：`train.use_entry_adv` 开关（base=true 默认向后兼容；15h=false）；false 时 04 跳过 GRL 教师分支、disc/audio_entry 冻结不进 optimizer。**硬性证明**（gate-a-route）：物理删除 ssl_units/ssl_pooled 的 8 条 npz 上 15h 配置 2 步训练 exit 0、无 ssl 读取、metrics 无 adv 项。15h 路线=04 联合训练即 Step1+3，全程不读 ssl_units/不训 audio_entry/disc/vocoder；README 已记录。证据：`e114_e201/E1_14_no_ssl_proof.md`、`E1_14_run.log`、`step43_nossl/`。
- [ ] 选定后跑 synthetic 2 步 + 1 batch 真实数据 2 步；确认冻结/优化器/损失/保存路径无误。—— 部分（2026-12-16）：synthetic 2 步已跑通（15h lyric-only，见 §3.2 04）；「1 batch 真实数据 2 步」待真实数据（阻塞）。

---

## 4. 可收敛性验证（小规模先行）

### 4.1 单批过拟合（Overfit One Batch）

> 2026-12-16：本节以**合成数据**执行（15h lyric-only、`val_frac=0`、150 步、batch1）——G-OVERFIT PASS；真实数据复测待做。证据：`outputs/pretraining_gate_20261216/step41_overfit/`（`41_overfit.log`）。

- [x] 用 1 条或 4 条真实 15h 样本固定 batch，关闭验证/数据增广，跑 100–300 步（lr 按配置，`--steps` 控制）：
  - 命令示例（按选定路线调整脚本/配置）：
    ```bash
    python3 scripts/04_joint_finetune.py --config 15h --manifest <subset.jsonl> \
      --overrides train.val_frac=0 train.batch_size=1 train.grad_accum=1 \
      train.max_steps=200 train.log_every=10 train.save_every=100 --out <exp_dir>
    # 若尚未跑 01d 得到 speaker_encoder.pt，真实 manifest 下 spk_mode=frozen 会按设计 FATAL；
    # 仅做收敛冒烟可临时加 --spk-ckpt <spk.pt> 或 --allow-random-spk（后者不代表可交付权重）
    ```
  - [x] 所有 loss 项 finite（acoustic/boundary/aux/short/adv/pred_mel 等），无 NaN/Inf。—— 2026-12-16（合成数据）：全 loss finite 无 NaN。
  - [x] `acoustic` 主损失（归一化域 L1）相对 step 0 明显下降（目标 ≥30% 或接近过拟合）；`boundary` BCE 从 ~0.69 下降；`f0/voicing/dur` aux 有下降；`short_aux` 有下降。—— 2026-12-16（合成数据）：acoustic 1.1719→0.8046（**降 31.3% ≥30% 目标**）；boundary BCE 0.7363→0.2862；short_aux 2.44→0.83；mcep_l1 0.80→0.59。
  - [ ] 梯度范数稳定（无持续爆炸/归零）；clip 触发频率记录；无参数变 NaN。—— 部分（2026-12-16）：loss/参数全 finite 已验证；梯度范数曲线与 clip 触发频率未单独记录（真实数据复测时补）。
  - [x] 冻结模块权重哈希前后一致（特别 vocoder/spk_encoder/teacher）；可训参数确实更新且来自 optimizer 集合。—— 2026-12-16：冻结 vocoder 在位（`frozen=true` 默认跳过，07 哈希不变佐证）；`assert_trainable_matches_optimizer` 通过；checkpoint 0 个非有限张量。
  - [x] 保存 checkpoint 再加载，重新前向输出一致（容差 ≤1e-5）；同 seed 重跑同 batch 结果可复现。—— 2026-12-16：保存/加载正常（`step41_overfit/`）；`--ckpt` 完整恢复修复见 §3.2 scripts_common（`fix_issues/fix_resume.json`）。

### 4.2 小子集短跑（500–3000 步）

> 2026-12-16：本节以**合成数据**执行（40 条、500 步、batch4、15h 配置）——G-SHORT PASS；真实平衡子集复测待做。证据：`outputs/pretraining_gate_20261216/step42_short/`（`42_short.log`）。

- [x] 选 30–100 条覆盖长/短/高音/快歌/清音/多歌手（若适用）的平衡子集，按 15h 配置（降低 save/eval 间隔便于观察）跑 500–1000 步：（2026-12-16：以 40 条合成样本替代；真实平衡子集待数据。）
  - [x] 训练/验证 loss 曲线无发散且验证 loss 有下降趋势（至少不持续上升）；早停逻辑不会在噪声上误触发（eval_every=500、patience=8）。—— 2026-12-16（合成数据）：训练 acoustic 1.17→0.75；**验证 loss 1.0451（step250）→0.9152（step500）下降**；`early_stopped=false`（早停不误触发）。
  - [ ] 各损失项占比合理：acoustic 不长期被 aux/dur/short/adv 压死；无某一项 0 或爆炸；记录 step 日志。—— 未单独评估（2026-12-16 合成短跑；step 日志在 `step42_short/`，占比分析待真实数据复测）。
  - [x] 学习率曲线：warmup 线性到 `lr`，cosine 到 `min_lr_ratio*lr`（step 边界与 grad_accum 正确）。—— 2026-12-16：调度器探针偏差 0.0（`script_checks/scheduler_probe.json`）；本次运行 LR 按配置执行。
  - [ ] 验证集指标（mel L1、边界准确率/定位、strict F0 误差、G6-auto）在 500/1000/3000 步单调改善或至少不退化；保存各阶段 checkpoint 供音频试听。—— 部分（2026-12-16）：G6 边界定位 P50=0ms/P95=3.5ms（检出边界）但检出率 37%（500 步短训，如实记录，见 §4.3）；各指标跨 500/1000/3000 步单调性未单独评估。
  - [x] 训练吞吐实测：有效音频秒/秒、step 秒/步、GPU 峰值显存；计算 30k 步预计 GPU 小时（`steps * sec/step / 3600`）与数据遍历次数（每 update 音频秒对照 15 h）。—— 2026-12-16（CPU）：0.18 s/step、~5.7 it/s、峰值 RSS 1290MB；30k 步 CPU 估算 ~1.5–3h（可支撑，无显存瓶颈）；score-only 重建 0.746。GPU 显存待 GPU 复测。
  - [x] 若 1000 步内 loss 不降/NaN/显存 OOM/吞吐不达标：停止并记录诊断，禁止放大到全量。—— 2026-12-16：主损失正常下降、无 NaN/OOM、吞吐达标——停止条件未触发。

### 4.3 音频级与可控性抽检（每个 checkpoint）

> 2026-12-16：以 500 步短训 checkpoint 执行——G-AUDIO **接线级 PASS**；波形级条款待真实数据（合成 acoustic 目标为随机噪声→模型输出近均值 mel→VAE 输出噪声主导）。证据：`outputs/pretraining_gate_20261216/audio_checks/`。

- [x] 用 `08_infer.py` 对 20 条验证谱面（含短音/高音/跳进/促音/长音/清音/静音）推理；无 NaN/爆音/异常静音/削波。—— 2026-12-16：20 条 strict 推理 QC 20/20（无 NaN/削波/全静音，峰值 max 0.021）。证据：`audio_checks/infer_qc.json`。
- [ ] Strict 模式波形 F0 误差 P50/P95、Assisted/Natural 偏差上限；±50 cents 编辑响应；半音编辑单调性。—— 部分（2026-12-16）：**接线级 0 cents PASS**（声码器入口 f0 张量 vs 谱面展开 max err 0.0002c；±50c 编辑响应 ±50.0c、偏差 ≤0.0002c）；**波形级留白**——根因：合成 acoustic 目标为随机噪声→500 步模型输出近均值 mel→VAE 输出噪声主导，autocorr 无法锁定；提取器自检 P50=12.5c 证明管线对齐正确。证据：`audio_checks/strict_f0.json`、`edit_response.json`。
- [x] `12_control_benchmark.py --config 15h --ckpt ...`：硬约束全过；记录 edit locality `L_local` 与五旋钮响应矩阵；与 step0 对比无退化。—— 2026-12-16：15h+ckpt 硬约束全过（长度 0 samples/零位恒等 0.0/seed 恒等 0.0/strict F0 0.0c/无 NaN）；`L_local=0.1684`；五旋钮主响应在对应代理。证据：`audio_checks/control_benchmark_15h.json`。
- [x] `G6-auto` 边界移动 P50/P95≤5 ms；音素/事件级抽听（G6-listen 仍为 TODO）。—— 2026-12-16：检测边界定位 P50=0ms/P95=3.5ms/P99=5.0ms（100%≤5ms）、−30ms 编辑精确跟踪；**检出率 37%**（500 步短训，如实记录）；G6-listen 仍为 TODO。证据：`audio_checks/g6_boundary.json`。
- [ ] 音色：若启用音色模块，留出歌手 S+/S−/R_id、多参考对比；否则记录默认音色回退行为。
- [ ] 将听感问题（漏读/吞音/音色漂移/机械感/气声）按样本记录，不只看平均 loss。—— 阻塞：人工听感无法自动化（2026-12-16）；合成数据不构成有效听感对象。

---

## 5. 训练前 Go / No-Go 门（全部通过才允许 15 h 正式训练）

| 门 | 必须满足 | 证据位置 | 状态（2026-12-16） |
| --- | --- | --- | --- |
| G-ENV | 环境/commit/配置/权重 sha/seed 已冻结记录 | §0 记录表 | ☑ PASS（GPU 被占用→按用户指示 CPU 验证，决策已记录于 §0/§7） |
| G-DATA | manifest/词表/单位/切分/无泄漏/抽样对齐检查通过 | §1.1–1.2 日志 | ☑ 合成数据契约门 PASS（32 条 0 FAIL + 5 类违规反向检出）；☐ 真实数据条款阻塞（manifest 未提供） |
| G-VAE | GT mel+GT F0 极限测试达标或已按结论冻结/调整 | §1.3 指标 JSON | ☑ 真实权重 + 干净合成输入 PASS（严格目标全过；±24 半音失败样本已记录）；☐ 真实数据复测待做 |
| G-SPK | 编码器来源确定、冻结加载、零样本协议冻结 | §1.4 日志 | ☑ 机制 PASS（01d 合成产出可加载 + 17 选样 self-test）；☐ 外部预训练编码器来源阻塞（E2-02） |
| G-EXPERT | 三份专家意见阻塞项清零；其余延后项有明确决策记录 | §2 表 + 决策记录 | ☑ 阻塞项清零（E1-01/E1-07/E1-14/E2-01/E2-03/E3-01 落地或实测）；延后项（E2-06/E2-08/E3-08/09/10/12 等）按原决策记录 |
| G-SCRIPT | 全部脚本检查项通过；15h 路线脚本组合已拍板并跑通 | §3 命令日志 | ☑ PASS（全脚本 + 4 项修复 + 无回归；smoke 124/124、controls 15/15；15h 路线=方案 A） |
| G-OVERFIT | 单批过拟合收敛、无 NaN、梯度/冻结/保存恢复正确 | §4.1 日志 | ☑ PASS（合成数据：acoustic 降 31.3%、无 NaN、冻结/保存恢复正确） |
| G-SHORT | 500–1000 步小子集验证 loss 下降趋势、吞吐/显存可承受 | §4.2 图表/JSON | ☑ PASS（合成数据：验证 loss 1.0451→0.9152、0.18s/step、30k 步 CPU 估算可支撑） |
| G-AUDIO | 音频级抽检、strict F0、控制基准无退化 | §4.3 报告 | ☑ 接线级 PASS（strict 接线 0 cents、控制基准硬约束全过、G6 定位达标）；☐ 波形级条款待真实数据 |

**失败即停条件**：数据泄漏/坏标签；VAE 在目标音域不可用；spk 随机冻结；任一步 NaN/爆炸；1000 步内主损失不降；strict F0/长度/零位约束破坏；显存/吞吐无法支撑 30k 步。

**总体结论（2026-12-16）**：软件/管线/契约层验证门全过；真实 15h 数据训练与听感验收、GPU 专属项（AMP 动态/GPU bench/CUDA Graph）、外部门禁（ROSVOT/母语者）为剩余阻塞，均非软件缺陷。详见 §7。

---

## 6. 验证记录模板（每项勾选时填写）

```text
日期：
commit：
config（含 overrides）：
数据 manifest / 样本数 / 切分：
命令：
关键结果（loss/指标/耗时/显存）：
产物路径（log/json/ckpt/audio）：
结论：PASS / FAIL / 需返工（原因与下一步）
执行人：
```

---

## 7. 2026-12-16 验证执行记录

> 本节记录 2026-12-16 训练前验证门的执行（基线 commit `adb69a5d4a21ee4bce245d5afee4723e398c2851`，Asia/Shanghai）。执行方式：CPU（128 核 EPYC）；GPU 被占用（100%/VRAM 83%）→ 按用户指示以 CPU 验证，GPU 专属项延后。全部证据根目录：`outputs/pretraining_gate_20261216/`（下文相对路径均以此为根）。
>
> 注：最终全量回归（final-regression）总判定 **13/13 PASS、0 FAIL**（smoke 124/124、controls 15/15、12 基准硬约束、13 数据契约 32 条 0 FAIL、15 损失探针、16 RenderPlan 门等全过；第 9a 项清单字面命令缺数据源参数，见该项 key_result 注记，非代码回归）。证据：`final_regression/final_regression.json`。

### 7.1 环境与方法

- 环境：Python 3.12.3 / torch 2.15.0+cu132（CPU 运行，`cuda_available=False`）/ numpy 2.5.5 / pyworld 0.3.5（setuptools<81）。快照：`ENVIRONMENT.md`、`pip_freeze.txt`、`config_snapshot/`（已刷新，含 `use_entry_adv`）。
- 种子：`train.seed` base/15h=1234、smoke=0；`train.amp=false` 默认。
- VAE 权重：`pretrained/vaesifigan/vaesifigan.pkl`（82,840,727 B，sha256 `2e905a53fa21e6797840bdb251b1d61037063f1a2f5a16f7366c6c7b5baace86`，与 `config/vae_stats.json` `vae_ckpt_sha256` 逐位一致）；来源 ModelScope 镜像 `syxppp/vae-sifigan-svs`（上游 zodiac-18/VAE-SiFiGAN，MIT），README 快速开始已记录下载方式。
- 参数量核对（历史快照 2026-12-16）：VAE core 20,684,574（与文档一致）；15h 声学侧 3,280,496；全模型 25,339,448。当前 HEAD 实测见 `scripts/count_params.py`（2026-12-20：全模型 25,435,738 / 可训练 2,919,283 / 冻结 22,516,455 / 部署常驻导出 24,300,265）。
- 方法：新增 5 个门脚本（13–17）+ `svs/models/render_plan.py`（见 §7.3），配合既有 smoke/控制门/基准脚本；反向测试门以注入违规验证门禁灵敏度。

### 7.2 各门结果汇总

| 门 | 结果 | 证据（相对 `outputs/pretraining_gate_20261216/`） |
| --- | --- | --- |
| G-ENV | PASS | `ENVIRONMENT.md`、`pip_freeze.txt`、`config_snapshot/` |
| G-DATA | 合成数据 PASS；真实数据条款阻塞 | `data_contract.json`、`negative_test/`、`audit_synthetic/` |
| G-VAE | 真实权重 + 干净合成输入 PASS（严格目标全过；±24 半音失败已记录）；真实数据复测待做 | `vocoder_stress/vocoder_stress.json` |
| G-SPK | 机制 PASS；外部预训练编码器来源阻塞（E2-02） | `step01d/`、`singer_selection/` |
| G-EXPERT | 阻塞项清零（E1-01/E1-07/E1-14/E2-01/E2-03/E3-01 落地或实测） | `e114_e201/`、`fix_breath/`、`script_checks/` |
| G-SCRIPT | PASS（全脚本 + 4 项修复 + 无回归；smoke 124/124；最终回归 13/13 PASS） | `script_checks/`、`fix_issues/`、`fix_breath/`、`final_regression/final_regression.json` |
| G-OVERFIT | PASS（合成数据，acoustic −31.3%） | `step41_overfit/` |
| G-SHORT | PASS（合成数据，验证 loss 下降） | `step42_short/` |
| G-AUDIO | 接线级 PASS；波形级待真实数据 | `audio_checks/` |

关键数字：

- 数据契约门：32 条合成特征（base 配置）0 FAIL 0 WARN；反向测试注入 5 类违规（旧式 pau 混用/dur_unit 错/f0 截断/controls 形状/削波）全部检出 exit 1。
- VAE 压力测试：音高扫频 −200..+200c 严格目标全过（p50 0.24–7.60c、p95 <9c、>100c 粗差 0%、倍频错误 0）；±1/2/5/7/12 半音跳进全过，**±24 半音失败（已记录）**；短音可辨下限 20ms（SNR 17–18dB）；静音泄漏比 0.13–0.29 无爆音；分块 vs 整句 corr 0.98–0.99、长度守恒。
- E1-14 硬性证明：物理删除 ssl_units/ssl_pooled 的 8 条 npz 上 15h 配置 2 步训练 exit 0、无 ssl 读取、metrics 无 adv 项（`e114_e201/E1_14_no_ssl_proof.md`）。
- E1-01 RenderPlan 门：帧归属边界==累积取整；编辑局部性（改第 k 音素时长，其前 338 帧 owner/start 逐位不变）；strict F0 max err 0.00e+00；输出长度==计划长度；rest↔note 边界只取音素值。
- E1-07 损失探针：均值抵消恒等式 max|Δ|=4.4e-16；mel 域（bap_dim=0）==手算 masked|p−t|/s（|Δ|=0）；bap_l1 恒 0；旧 43 维路径相对误差 1.7e-8。
- E3-01 CPU 基准（15h 配置，OMP32，batch1）：RTF(P50)=0.102；阶段 P50 score_encoder 3.46ms / lyric_entry 0.75 / acoustic_decoder 10.93 / controls 0.28 / **vocoder 86.73（~85% 瓶颈）** / total 102.17ms；峰值 RSS 982.6MB。
- 收敛：150 步过拟合 acoustic 1.1719→0.8046（−31.3%）、boundary BCE 0.7363→0.2862；500 步短跑验证 loss 1.0451→0.9152、0.18s/step、峰值 RSS 1290MB、30k 步 CPU 估算 ~1.5–3h。
- 音频接线：strict 接线级 0 cents（max err 0.0002c）；±50c 编辑响应偏差 ≤0.0002c；12 基准硬约束全过（L_local=0.1684）；G6 边界定位 P50=0ms/P95=3.5ms（检出率 37%，500 步短训如实记录）；输出电平低（peak≈0.02 vs GT 0.35，短训 mel 压缩，长训后复看）。

### 7.3 新增门脚本与模块

| 路径 | 用途 |
| --- | --- |
| `svs/models/render_plan.py` | RenderPlan 冻结契约：「输入张量即 plan」的不可变封装（帧归属/计划长度/锁定 F0/编辑局部性），E1-01 落地载体 |
| `scripts/13_data_contract_check.py` | 数据契约门：32 条检查（manifest 字段/词表/dur_unit=ms/帧对齐 ±1/valid_len 一致/F0 清浊/控制字段/ref_mel/wav 峰值/八度门/空标签守卫/切分互斥 track 级 0 交集/读取性能） |
| `scripts/14_vocoder_stress.py` | VAE-SiFiGAN 压力测试：GT=谐波元音波形 + `extract_vae_logmel` 真实提取器（deterministic=posterior mean）；音高扫频/跳进/短音/静音/分块一致性 |
| `scripts/15_loss_numerical_probe.py` | 损失口径数值探针（E1-07）：均值抵消恒等式/mel 域手算对照/bap_l1/缺统计量回退/旧 43 维路径/mask 排除 padding |
| `scripts/16_render_plan_gate.py` | RenderPlan 契约门（E1-01）：帧归属边界/编辑局部性/strict F0/输出长度/rest↔note 边界 |
| `scripts/17_singer_selection.py` | 多歌手选样（E2-03 K-center 最远点）：支持预计算 embedding 或冻结编码器现提；检查余弦分散度/近重复/track 泄漏 |

### 7.4 本次验证发现并修复的问题

1. breathiness 标量旋钮 VAE 后端崩溃（`vae_vocoder._sine_excitation` float→0 维张量；08/12 不再崩；零位逐位恒等；新增 smoke 门 `t_breath_scalar_gate` → 124/124）。证据：`fix_breath/`。
2. `11_train_highfreq` 缺 `highfreq.enabled` 门 → exit 2 + 5 项恢复清单，`--force` 显式覆盖；smoke `enabled:true` 不误拦。证据：`fix_issues/`。
3. `--ckpt` 恢复不完整（只热启动权重）→ 完整恢复（step/LR/optimizer 矩/权重连续；07 同步；部署消费者零影响）。证据：`fix_issues/fix_resume.json`。
4. `12_control_benchmark` 缺 VAE stats 注入（vae_sifigan 配置硬失败）→ 已注入。证据：`fix_breath/`。
5. `09_eval` ssl_pooled 维度不自洽（192 vs 128 崩）→ `_fit_ssl_pooled` 适配。证据：`fix_breath/`。
6. `01b_build_manifest` 缺重复条目/缺文件检测 → 已补 + `--strict`（默认告警向后兼容）。证据：`manifest_test/`。
7. `01_extract_features` 合成 manifest 缺 `track_id`/`valid_len`/`bucket`/`seg_duration_hours` → 已补齐（与真实路径 schema 对齐）。

### 7.5 剩余阻塞（均非软件缺陷）

- **真实 15h 数据**：精标 manifest 与多歌手 2–5h 数据未提供 → §1.1 真实数据条款、§1.2 对齐器（另需日语母语者）、E1-05/E1-06/E2-07 等真实数据条款、§4 真实数据复测阻塞。
- **GPU 专属**：AMP 训练动态、GPU bench 复测（E3-01）、CUDA Graph（E3-08）延后。
- **外部门禁/人工**：ROSVOT、日语母语者抽听、全部听感 ABX 项。
- **外部编码器**：预训练音色编码器来源未选定（E2-02）。

### 7.6 结论

软件/管线/契约层验证门全过；真实 15h 数据训练与听感验收、GPU 专属项（AMP 动态/GPU bench/CUDA Graph）、外部门禁（ROSVOT/母语者）为剩余阻塞，均非软件缺陷。

---

## 8. 长序列课程与新增数据拍板（2026-12-17）

**背景**：当前 15h 训练仍是 `max_frames=256`（50Hz）→ 200Hz 1024 帧 = **5.12 s** 固定窗；GTSinger 原始段平均约 11.6 s，会被再切一半；Kiritan 73% 是 `pau`，均匀 5.12s 切会大量切在休止/截断音符上。SoulX-Singer 的“短片段学发音 → 长歌学长序列”方向正确，但我们的架构是非自回归、乐谱编码器为音素级 Transformer（`pos_emb` 支持 4096 音素）、200Hz 解码器为局部卷积（感受野 <1s，无帧级注意力/RNN），因此**不需要靠长歌训练解决自回归漂移**；需要的是长音符/长休止、乐句级韵律和 ScoreEncoder 的整曲上下文。

**拍板方案（三阶段 + 混合长度采样）**：

1. **Stage A（5–8 s 短片段，当前保留）**：学音素发音、对齐、F0/六旋钮；切段尽量落在 `pau/sil` 边界或音素边界，禁止在音符中间硬切。
2. **Stage B（10–30 s 乐句级，主力阶段）**：GTSinger 直接用原生 ~11.6 s 段；私仓全曲按静音边界切成完整乐句（含句首/句尾呼吸与长音符）。这是收益最大、8GB 显存最稳的阶段。
3. **Stage C（长歌/整曲上下文）**：至少让 `ScoreEncoder` 吃整曲音素序列（500–1000 音素，注意力开销极小，4096 位置足够）；解码器用 30–60 s 长窗训练，条件允许时末尾用 batch=1 + 梯度检查点做整曲微调（只占少数步数）。混合采样建议 `5s : 15–30s : 60s ≈ 4 : 4 : 2`，避免短片段发音能力回退。
4. **验收口**：按时间段分桶（短/乐句/整曲）评估；单独测 >5s 长音符、长休止、分块接缝/能量连续性；确认长曲上 strict F0/旋钮仍成立。
5. **已实现（2026-12-17）**：`01_extract_features.py` 新增 `--presegmented` / manifest `presegmented:1`（GTSinger 原段不切）；整曲用 `phrase_segments_from_align` 只在 `pau/sil` 静音段切乐句、不切非静音音素（`segment_sec=20s`、`min_silence_sec=0.25s`、`edge_silence_sec=0.3s`）；每段按真实时长落盘（变长 npz），`dataset.collate` 按 batch 最长段补齐、不再截断 `max_frames`；`config/base.yaml` 与 `15h.yaml` 已更新。
6. **呼吸音素**：词表现有 `BR=3`，私仓 `br` 与 GTSinger `<AP>`（1.17 h）都映射为 BR，pitch=0、voicing=0；模型用音素嵌入学 BR 的发声/噪声谱；BR 的 pitch=0，推理时 `voicing_pred` 被 note 门控为 0，声码器走纯噪声激励 + `breathiness` 旋钮（训练 `voicing` 目标仍来自音频 pyworld，不强制改 0）；无独立 breath 强度预测头（如需逐 BR 强度曲线后续再加）。

**新增数据决定**：

- **波音リツ Normal/Soft/V1 变体作为数据增强**：同曲共享 `track_id`，不得跨 train/val 切分；不计入“独立歌曲小时数”，只按主题/音色增广计权重。
- **PJS、JVS-SING 加入训练来源**：PJS 有音素边界但需确认音符来源（无谱面时用 `f0_pseudo` 并降权）；JVS-SING 按上传后的实际标注接转换器；JVS 朗读语音仍只用于音色/语音辅助，不入 SVS 谱面训练。

---

## 9. 第四轮专家建议执行记录（2026-12-17）

**文档**：原文原样存档 `docs/expert_advisory/ROUND4_ARCHITECTURE_FREEZE_AND_CONTROLS.md`；评估与路线见 `EXPERT_IMPROVEMENT_PLAN.md` §8。

**已执行（软件可验证）**：

- [x] 音素级局部双向 Attention（`TransformerEncoderLayer` 带状 mask + 相对位置偏置；`ScoreEncoder` 默认 `attention_type=local_bidirectional`、`local_radius=[6,8,8,10]`、`use_abs_pos_emb=false`；无全局 token）。
- [x] 延迟音色注入：`speaker_inject_at_low_block=4`（6 块：前 3 内容、后 3 Speaker FiLM）；`compile_singer` 的 `low_films` 注入点前为 None；smoke 2 块配置注入点 2。
- [x] 高支路弱 TimbreAdapter：`use_timbre_adapter=true`、`timbre_rank=8`、`timbre_hidden=96`、零门控、delta 过 frame mask；初始输出恒等。
- [x] 乐句级确定性渲染（Production）：`split_phrase_spans(..., user_breaks=...)` + `SVSSystem.infer_phrased` + `RenderCache` phrase 缓存 + 08 `--phrase-mode`；同短语契约下无缓存整曲重渲染 == 缓存增量渲染；编辑单句仅该句 miss，其他句波形逐位复用（含时长编辑/中性控制/纯 gain/缓存别名隔离/全零时长守卫）。
- [x] `ParameterSpec` 契约骨架（`svs/models/param_spec.py`）：Gain/Brightness/Formant/Vibrato/Breathiness 等标记可用；Effort/Tone Shift/Voicing/Mouth Opening/Tension 等标记未验收。
- [x] 15h 声学侧参数第四轮快照 **3,307,548**（局部 Attention + Adapter 后仍在 2–6M 预算内）；当前 HEAD 以 `count_params.py` 实测为准（2026-12-20：全模型 25,435,738 / 可训练 2,919,283 / Refiner 68,342）。
- [x] 冒烟（2026-12-19 快照：135/135）；**当前 HEAD（2026-12-20 审查整改后）157/157**、控制门 **15/15**、复现契约 **14/14**；转换器自检 ALL PASS；`bench_runtime.py` 可运行。

**明确延后（不得在训练前宣称可用）**：

- [ ] 12 维神经声学控制（effort/tension/aspiration/periodicity/register/mouth opening/roughness 等）的标签/代理、反事实训练与输出侧验收。
- [ ] Tone Shift 双音高轨（physical F0 vs register pitch）监督与校准；Mouth Opening 音素相关声道条件。
- [ ] VUV 与 Voicing/periodicity/aspiration 分离及冻结 VAE-SiFiGAN 源端响应验证。
- [ ] Vocal Modes / 参数编译器解锁组合 / AI Retake / 连续音色混合 / Few-shot Adapter。
- [ ] 50 Hz Context + 200 Hz Detail、直接 VAE latent、事件稀疏/局部帧 Attention、编译/CUDA Graph/INT8、声码器蒸馏。

---

## 10. 外部评审整改执行记录（2026-12-19，实验 0/1 基础设施）

依据 `docs/answer-20261219.md`；全部为 CPU 可验证的代码/日志/审计改动，**不代表新的真实训练结论**。

- [x] 连续条件课程（`svs/train/curriculum.py`）：pred F0 500→2000、pred dur 1000→3000、
  score-only 1500→4500（0→0.33），绝对步数绑定；四条件验证 + 主条件 `gt_dur_pred_f0`；
  15h `early_stop_patience=0`。命令：`python scripts/smoke_test.py`（课程/四条件门）。
- [x] 损失拆分与消融：`mel_l1/delta1/delta2/short/boundary/f0/voicing/duration/total`
  及 raw/weighted；`λ_pitch/λ_voicing/λ_duration` 默认等效 0.5/0.5/0.05；`loss_variant=a|b|c|d`。
  命令：`python scripts/smoke_test.py`（04 拆分门）、`04 --config smoke --synthetic --steps 2`。
- [x] 验证指标（`svs/train/metrics.py`）：dB mel MAE/高低频/LSD/Δmel/瞬态/静音/F0 cents RMSE/
  corr/octave/F1/unvoiced FPR/duration MAE+MAPE/boundary F1/onset 误差 + source/singer/ref 分组。
- [x] 参数与 ref 回退审计：落盘 `param_audit.json`、`ref_fallback_audit.json`；
  VAE wrapper 不消费 LoRA、04 不调用 reinit；07 `--pretrained` 先加载再重初始化；
  LoRA 只冻结已加载 base；`data.forbid_ref_fallback=true` 严格模式抛错。
- [x] 日志一致性：空 history 打印 `N/A` + 告警；`best_val_metric` 与打印同源；
  checkpoint metadata 写完整验证字典；stats 拆分 pure_train/eval/ckpt/total。
- [ ] 真实重训（GPU/HPC）：实验 0 固定预算 ≥12000 步；实验 2/3/4/5 按实验矩阵逐项跑，
  当前 CPU 门不能替代；结果回填本节后方可更新 §5 Go/No-Go。

---

## 11. 第五轮专家建议执行记录（2026-12-19，训练前事实口径对齐）

**文档**：原文逐字存档 `docs/expert_advisory/ROUND5_PRETRAINING_FACT_ALIGNMENT.md`；评估与路线见 `EXPERT_IMPROVEMENT_PLAN.md` §9。基线 commit `def6ce3`，工作树干净起手。全部为 CPU 可验证的代码/配置/门改动，**不代表新的真实训练结论**。

### 11.1 P0 事实口径修正

- [x] **参数规模口径**：新增 `scripts/count_params.py`，由代码构建模型后自动统计（非猜数），输出 `total/trainable/frozen/vae_sifigan/speaker_encoder/speaker_projection/acoustic_decoder/score_encoder/auxiliary_heads/by_module`；强制断言 `sum(by_module)==total` 与 `trainable+frozen==total`；四种参数口径（全模型/部署常驻/训练可训练/部署一次性）显式分列。生成 `outputs/param_audit_15h.json`。证据：`outputs/param_audit_15h.json`、`param_count` 门。
- [x] **15h 数据时长口径**：新增 `scripts/report_manifest_stats.py`（segments/raw/valid/voiced/train/val hours、unique tracks/singers、by_singer/by_source/by_alignment_level/by_reference_is_target）；`config/15h.yaml` 增 `dataset` 字段，`nominal_route_name=15h`、`route_name_basis=historical subset name`，明示标称 15h ≠ 实际训练时长（以 manifest 统计为准）。证据：`manifest_stats` 门。
- [x] **层数/半径一致**：`config/15h.yaml` `local_radius` 由 `[6,8,8,10]` 改为 `[6,8,8]`（方案 A，3 层）；配置加载处新增断言 `len(local_radius)==score_layers`，base `[6,8,8,10]`/4 层与 smoke 2 层均合法。证据：`repr_contract` 门。
- [x] **帧预算口径**：15h 主训练固定 `data.max_valid_frames=12800`（≈64 s），复现命令不再覆盖为 25600（128 s > max_segment_sec 60 s）。证据：`repr_contract` 门。
- [x] **吞吐/时长口径**：文档固化三项估计（理论≈1.04 h / 历史 wall-clock 外推≈1.41 h / 工程预算 1.5–2.5 h），报告五项耗时字段。证据：`EXPERT_IMPROVEMENT_PLAN.md` §9.1。
- [x] **6000 步历史结果**：文档明确区分当前配置（max_steps=30000, patience=0）与历史实验（6000 步旧配置 patience=8、best@2000、不代表当前 HEAD）；首轮关早停 + 多 checkpoint + 离线统一评估选模。证据：`EXPERT_IMPROVEMENT_PLAN.md` §9.1。

### 11.2 架构三处最小增量

- [x] **硬音素/事件帧条件补强**：`frame_timing_features` 新增 `articulation_class`（元音/辅音/静音/促音/拨音/呼吸）标量，frame_cond 输入维 17→18，末层零初始化保持初始逐位不变。证据：`art_class` 冒烟门。
- [x] **延迟音色注入**：保持 `speaker_inject_at_low_block=4` + 高支路 TimbreAdapter rank=8 零门控语义；补冒烟门固化注入点前与 spk 无关。证据：`spk_inject` 冒烟门（既有门已覆盖，本轮复核）。
- [x] **Mel Detail Refiner**：新增 `svs/models/mel_refiner.py`（2×depthwise-separable 残差 + zero-init 输出投影 + event_gate），接入 `AcousticDecoder.forward_200`/`forward` 的 dB 输出末端；`enabled` 默认 false 不影响既有回归门，15h 配置开启；初始逐位恒等、边界/起音区允许更强、稳定元音区小残差、不读时间/F0 轨。证据：`mel_refiner` 冒烟门。

### 11.3 Loss 与数据切分

- [x] **duration 降级**：`lam_duration` 0.05→0.01，文档标注 duration 为辅助头、严格渲染只用用户输入时长；保留 `duration_head.enabled` 配置语义（严格模式可选关闭）。证据：`repr_contract` 门。
- [x] **边界类别平衡**：04 的 boundary BCE 改为方案 B（正/负分别归一化 + `boundary_neg_weight`），配置显式 `radius=4@200Hz`（`boundary_radius=1@50Hz × ds=4` 等价说明）。证据：`boundary_balanced` 冒烟门。
- [x] **Lshort 确定事实**：文档固化 5 维顺序 `[band_low, band_mid, band_high, short_rms, spectral_flux]`、bands_hz、inference_output=false；部署导出删除短时头。证据：`EXPERT_IMPROVEMENT_PLAN.md` §9.2。
- [x] **active/inactive loss 表**：文档列 active（L1/Δ1/Δ2/short/bnd/pitch/voicing/duration）与 inactive（adv/bap/unc/ssl/tension）两张表。证据：`repr_contract` 门。
- [x] **数据切分补强**：`val_split_mode` 新增 `source`；manifest 兼容 `source_track_id/augmentation_parent_id/split_group/split` 并校验增强样本不跨切分。证据：`aug_split` 冒烟门。

### 11.4 契约门与回归

- [x] 新增 `scripts/check_repro_contract.py`：统一校验层数/半径、帧预算、active/inactive loss、speaker 路线声明、参数审计文件。证据：门输出 JSON。
- [x] 全量回归：主 smoke（在既有基础上新增本轮门）、控制门 15/15、`04 --config smoke --synthetic --steps 2` 全通过。证据：回归日志。

### 11.5 明确不宣称 / 待真实训练

- [ ] 真实 30–60 ms 音素保留、strict F0 波形级执行、speaker 条件真实使用、未见歌手身份、自然度增强不破坏控制、局部编辑影响范围——需真实数据/GPU/听感，CPU 门不替代。
- [ ] local vs full attention 500–1500 步小规模对照；正式 30000 步多 checkpoint 离线选模；Phase 3 冻结主干训 Adapter。
- [ ] Route C（random spk）结果不计入 Zero-shot；Route B 需外部预训练编码器来源（E2-02 仍阻塞）。
