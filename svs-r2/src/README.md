# 可控性优先的乐谱驱动非自回归歌声合成（nonauto-svs）

**现状（2026-12-20，第五轮审查整改后）**：全 200 Hz 主干 + 80 维 log-mel(dB) 声学域 + VAE-SiFiGAN 预训练声码器 + 确定性控制旋钮 + 冻结音色编码器/原型库/低秩 Adapter；第四轮架构定型已落地**音素级局部双向 Attention（相对位置）**、**延迟音色注入**与**乐句级确定性渲染缓存**；第五轮落地 **one-hot `articulation_class` 帧条件**（由 `phone_map_ja.json` 符号自动生成 LUT）、**F0-free 的零初始化 Mel Refiner**（只读 `high_in(low_trunk)` + 显式事件列）、**边界 BCE 正负分别归一化（支持 soft 标签）**、**duration 严格渲染门** 与 **增强样本 split 继承校验**。训练前验证门（当前 HEAD）：**主 smoke 157/157、控制门 15/15**；`count_params.py --mode train|deploy` 实测全模型 **25,435,738** 参数（可训练 2,919,283 / 冻结 22,516,455 / VAE-SiFiGAN 20,684,574 / Mel Refiner 68,342；部署常驻导出图 24,300,265），恒等式全过；`check_repro_contract.py` 14/14 通过。历史快照（旧 HEAD，不再作为当前口径）：smoke 127/127 → 151/151 → 156/156，参数 25.37M，声学侧 3.31M。**剩余阻塞（均非软件缺陷）**：真实 15h 数据训练与听感/波形级验收（“15h”为历史子集名，实际训练小时由 `build` 启动日志/`report_manifest_stats.py` 实测打印）、GPU 专属项（AMP 动态/GPU bench/CUDA Graph）、外部门禁（ROSVOT/日语母语者）与外部音色编码器来源（E2-02）。

## 文档地图（只保留现状、当前论文/路线与五份专家原文）

| 文档 | 作用 |
| --- | --- |
| `README.md` | 当前状态、架构口径、运行方式（本文件） |
| `DATA_FORMAT.md` | 训练数据格式契约、统一音素词表、各数据集转换方式与命令 |
| `TRAINING_PRE_TODO.md` | **训练前 TODO 清单**：专家意见逐条验证 + 训练脚本正确性/可收敛检查 |
| `EXPERT_IMPROVEMENT_PLAN.md` | 五份专家意见的整合评估、最优路线与执行边界/状态（§9 为第五轮） |
| `PAPER.md` | 按当前实现撰写的技术论文（方法快照） |
| `docs/expert_advisory/ROUND1_ENGINE_AND_CONTROL.md` | 专家第一轮：确定性引擎、200 Hz、控制与评测 |
| `docs/expert_advisory/ROUND2_ZEROSHOT_TIMBRE.md` | 专家第二轮：15 h 基础模型、零样本音色最优解 |
| `docs/expert_advisory/ROUND3_LLM_RUNTIME_OPTIMIZATION.md` | 专家第三轮：LLM 式缓存/编译/分层计算优化 |
| `docs/expert_advisory/ROUND4_ARCHITECTURE_FREEZE_AND_CONTROLS.md` | 专家第四轮：架构定型、局部 Attention/延迟音色注入、VOCALOID/SynthV 控制映射 |
| `docs/expert_advisory/ROUND5_PRETRAINING_FACT_ALIGNMENT.md` | 专家第五轮：训练前事实口径对齐（参数规模/时长口径/层数半径/帧预算/吞吐/历史结果）、架构三处最小增量、控制四层分类 |

> 历史方案（v1.0 全文、旧 43 维 A 路线、旧设计/审查/验证报告等）已删除；当前口径以本 README、`EXPERT_IMPROVEMENT_PLAN.md` 与代码为准。专家原文只存档不改写；其中性能目标（COS>0.70、F0 P50/P95 等）均不是实测结果。

## 核心约束与现状

- **非自回归、乐谱驱动、显式 F0、无推理扩散**；部署只走歌词入口。
- **时间契约**：24 kHz、hop=120、200 Hz（5 ms/帧）；音素时长以 ms 落盘、读取转 200 Hz 帧；边界/音高/事件按 200 Hz 硬时间索引，**音高不经过覆盖率混合**。
- **声学域**：80 维 log-mel(dB)，与 VAE-SiFiGAN vendored 提取器逐位一致；mcep/bap 仅作审计/控制反演标签，**不做 mcep→mel bridge**。
- **声码器**：VAE-SiFiGAN（20,684,574 参数；PosteriorEncoder 16 层 WaveNet → 30 维 latent → 源-滤波解码器）；`config/vae_stats.json` 为标准化统计量单一真源，部署缺 stats 硬失败；训练用重参数采样 + KL 锚定（0.01），推理用 posterior mean；第一版默认 **冻结**（`vocoder.frozen: true`）。预训练权重 `pretrained/vaesifigan/vaesifigan.pkl`（82,840,727 B，sha256 `2e905a53…ace86`，与 `vae_stats.json.vae_ckpt_sha256` 指纹一致）从 ModelScope 镜像 `syxppp/vae-sifigan-svs` 下载（上游 [zodiac-18/VAE-SiFiGAN](https://github.com/zodiac-18/VAE-SiFiGAN)，MIT）。
- **声学主干**：ScoreEncoder（Transformer）→ 200 Hz 覆盖率加权展开 + 硬身份/前后音素/位置/事件/时间基帧条件 → AcousticDecoder（6 残差块 + 3 高速支路块）→ 输出归一化域预测、反归一化 dB。
- **音高权限**：`f0_mode`: strict=0 / assisted=±25 cents（默认）/ natural=±50 cents；`--strict-pitch` 逐位等于谱面。
- **音素词表**：`PAD=0 / SIL=1 / PAU=2 / BR=3 / CL=4 / N=5`，普通音素从 6 起；兼容旧数据 `0+dur>0`。
- **六旋钮**：energy（mel dB 发声力度）、brightness（谱倾斜 + 线性能量补偿）、formant（平滑包络平移）、vibrato（F0 cents）、breathiness（等功率激励混合）、tension（学习式 FiLM，默认关闭）；另有波形域精确 `gain_db`；中性值逐位恒等。
- **音色**：256 维自监督说话人编码器（部署期冻结）；多参考聚合、音素×音区原型库、低秩 TimbreAdapter（基础歌手结构恒等 + 强度 λ）。
- **辅助监督**：onset 加权 + masked L1、mel 一/二阶差分、时长（log 帧）/F0（仅有声）/清浊掩码、200 Hz 边界 BCE、短时辅助头（分带能量/短窗 RMS/谱通量）、入口对抗 GRL。
- **运行时**：`compile_singer` 静态音色编译、`RenderCache` L0 歌手/L1 乐谱缓存（模型指纹绑定、内容哈希失效）、SDPA 快速路径（`need_weights=False`）、有效帧预算组批（`max_valid_frames=12800`≈64 s）。
- **48 kHz 旁路**：能力保留，默认 `highfreq.enabled=false`（按专家建议第一版专注 24 kHz）。

## 快速开始

```bash
pip install -r requirements.txt

# 0) VAE-SiFiGAN 预训练权重（base/15h 主链需要；smoke 小后端不需要）
#    镜像：ModelScope syxppp/vae-sifigan-svs（上游 zodiac-18/VAE-SiFiGAN，MIT）
python3 - <<'PY'
from modelscope import snapshot_download
snapshot_download('syxppp/vae-sifigan-svs',
                  local_dir='pretrained/vaesifigan')
PY
#    或手动下载 vaesifigan.pkl 到 pretrained/vaesifigan/vaesifigan.pkl
#    校验：sha256 应等于 config/vae_stats.json 的 vae_ckpt_sha256

# 1) 主冒烟（CPU，157 项）与控制门（15 项）
python3 scripts/smoke_test.py
python3 scripts/smoke_controls.py

# 2) 控制基准（硬约束/编辑局部性/响应矩阵）
python3 scripts/12_control_benchmark.py

# 3) 分阶段运行时基准（默认 smoke 小模型）
python3 scripts/bench_runtime.py --config smoke --frames 200 --batch 1 --iters 3

# 4) 合成数据跑通训练步（真实训练请按 TRAINING_PRE_TODO.md）
python3 scripts/02_train_decoder.py --config smoke --synthetic --steps 2
python3 scripts/03_train_lyric_entry.py --config smoke --synthetic --steps 2
python3 scripts/04_joint_finetune.py --config smoke --synthetic --steps 2

# 4b) 数据契约门 + VAE-SiFiGAN 极限测试（训练前验证门 §1.1/§1.3）
python3 scripts/13_data_contract_check.py --config base \
  --manifest <features/manifest.jsonl> --out <gate>/data_contract.json
python3 scripts/14_vocoder_stress.py --config base \
  --ckpt pretrained/vaesifigan/vaesifigan.pkl \
  --manifest <features/manifest.jsonl> --out <gate>/vocoder_stress

# 4c) 数据转换（GTSinger/STARS/SoulX/PJS/私仓 lab/JSUT HTS/jaCappella -> align npz）；15h 提取加 --no-ssl
python3 scripts/18_convert_align.py --self-test
python3 scripts/19b_download_gtsinger_ja.py  # GTSinger Japanese 2000 wav -> datasets/GTSinger
python3 scripts/19_build_unified.py   # 批量：datasets/_converted/{manifest.jsonl,align/,inventory.json}
python3 scripts/20_validate_unified.py --check-ja-parts-f0  # 原始标注回放+转换准确性（0 FAIL 才训练）
python3 scripts/01_extract_features.py --config 15h \
  --manifest datasets/_converted/manifest.jsonl --no-ssl \
  --out outputs/features_15h
# 或单条/旧式外部命令仍可：--align-cmd "python3 scripts/18_convert_align.py --format gtsinger --label <label.json> --wav {wav} --out {out}"

# 5) 部署推理（严格音高 / 旋钮）
python3 scripts/08_infer.py --config smoke --synthetic --strict-pitch \
  --energy 0.2 --brightness 0.2 --gain-db 3 --f0-mode strict
```

## 训练配置

| 配置 | 用途 |
| --- | --- |
| `config/base.yaml` | 主配置（VAE-SiFiGAN、80 维 dB、200 Hz、帧条件、短时辅助损失、VAE 冻结、48k 关闭、有效帧预算 12800） |
| `config/smoke.yaml` | CPU 冒烟极小配置（sifigan 小后端，无 80 MB 权重依赖） |
| `config/15h.yaml` | 专家第二轮 15 h 精标独立路线（"15h"为历史子集名，**不是实测训练小时**；真实值见启动日志与 `report_manifest_stats.py` 的四口径统计）：128 维轻量主干、3 层 Transformer、`local_radius=[6,8,8]`（第五轮方案 A，len==layers）、**one-hot `articulation_class`**（`articulation_strength` 仅预留未接线/未训练）、F0-free 零初始化 Mel Refiner、duration 辅助头(λ=0.01；strict render 恒用输入时长)、边界正负归一化(λ_-=0.5)、30k 步上限、eval 500、lr 1e-4、spk frozen；**lyric-only**（`train.use_entry_adv=false`，E1-14 方案 A：04 联合训练即 Step1+3，全程不读 ssl_units/不训 audio_entry/disc/vocoder） |

真实训练前的完整 checklist（数据契约、VAE 极限测试、三个专家意见逐条验证、脚本正确性、收敛性验证、Go/No-Go 门）见 **`TRAINING_PRE_TODO.md`**。

## 验证与诚实边界

- 已通过：主 smoke **157/157**（覆盖第五轮 5 类契约门 + 审查整改门：Mel Refiner 零初始化/事件门/F0-free/单次调用/padding 零残差；符号驱动 `articulation_class` one-hot；边界 BCE hard/soft 正负归一化；source 切分 unknown 审计 + 真实增强不同 track_id 继承；显式帧预算策略；duration strict 反向测试；训练/部署输出契约与参数审计双模式），控制门 **15/15**、`12_control_benchmark.py` 硬约束、`bench_runtime.py` 可运行；**第五轮 Phase 0 工具门**：`count_params.py --mode train|deploy`（全模型 25,435,738 / 可训练 2,919,283 / 冻结 22,516,455 / VAE 20,684,574 / Refiner 68,342 / 部署常驻导出 24,300,265，恒等式全过）、`report_manifest_stats.py`、`check_repro_contract.py`（**14/14**）全过；历史快照：smoke 127/127 → 151/151 → 156/156（旧 HEAD），参数 25.37M / 声学侧 3.31M 均为整改前口径。2026-12-16 验证门（CPU，基线 adb69a5d）：数据契约门（32 条 0 FAIL + 5 类违规注入反向检出）、VAE-SiFiGAN 压力测试（真实权重 + 干净合成输入，严格目标全过；±24 半音失败样本已记录）、损失数值探针（E1-07）与 RenderPlan 契约门（E1-01）全 PASS、15h 无 SSL 路线硬性证明（E1-14 方案 A）、E3-01 CPU 基准（RTF P50=0.102）、合成数据收敛冒烟（G-OVERFIT/G-SHORT PASS）、音频接线级抽检（strict 接线 0 cents）、最终全量回归 **13/13 PASS**——执行记录见 `TRAINING_PRE_TODO.md` §7。
- **smoke 证明力边界**：157/157 仅表示 **CPU 软件契约/回归门通过**，不代表真实数据、真实权重、GPU 训练或听感验收通过。dB 指标与 ref 审计的**代码路径已实现，并通过合成/伪造数据 smoke**；真实数据同源性、VAE stats 注入、F0 Hz 字段覆盖、selection_trace 字段真实性**待真实重训确认**；详见 `docs/TRAINING_DETAILS_20261219.md` §11.3。
- **对抗/控制能力口径**：15h 首轮实际接线的条件维度为 `physical_f0 / voicing_policy / phoneme_position / articulation_event / articulation_class / speaker_embedding`；`effort / articulation_strength / tension / register / mouth_opening / phonation / roughness / style` 等**仅预留接口或仅实现未训练**（tension 学习式 FiLM 默认关闭），对外不得写成已启用训练。
- **验证集口径**：模型选择/早停主验证集用 `val_split_mode: track`（曲目级留出）；`singer` 用于未见歌手泛化；`source` 只做跨数据集来源级**域审计**，不能替代主验证集（来源仅 7 个且风格/录音条件差异大），且 `strict_source_split=true` 可对 unknown 来源硬失败。
- 未验证/留白：**真实数据波形级/听感验收**（合成 acoustic 目标为随机噪声→VAE/F0 波形级验收须在真实数据上复测；听感 ABX/G6-listen 为人工项）；真实 800 h/15 h 训练；**GPU 专属项**（AMP 训练动态/GPU bench 复测/CUDA Graph）；ROSVOT 日语验证与母语者抽听（外部门禁）；zero-shot ABX 与目标 COS；外部音色编码器来源（E2-02）；tension 输出侧扫描；48 kHz 实时性；专家第三轮中的多尺度主干/直接 latent 预测/事件稀疏/compile 等需训练与 GPU 实测。
- 许可证：仓库根 `LICENSE`（MIT）；`third_party/vaesifigan/` 保留上游 MIT 许可。

## HPC（BW-1 异构加速卡）部署

SCNet 华中一区 BW-1 单卡部署与首次真实训练的完整记录（环境配方、复现步骤、结果、续训、已知问题）：

- [`docs/HPC_BW_20261219.md`](docs/HPC_BW_20261219.md) — 部署/环境/复现/续训/问题
- [`docs/TRAINING_DETAILS_20261219.md`](docs/TRAINING_DETAILS_20261219.md) — **数据、处理、损失函数、LR、结果与待改进点（供评审）**
- HPC 运维脚本：[`scripts/hpc_bw/`](scripts/hpc_bw/README.md)

要点：节点自带 DTK 25.04.4 无法枚举 BW 卡，必须用「镜像内 DTK 26.04 用户态 + 宿主机 `/opt/hyhal` 运行时」；
特征提取需按曲目分片并行（01 本身单线程）；无 torchaudio 时 mel 走纯 torch 兜底。

## 2026-12-19 评审整改（实验 0/1：实现与日志审计）

依据 [`docs/answer-20261219.md`](docs/answer-20261219.md)，首轮 6000 步早停时课程从未启动
（`total//4=7500`），训练主用 GT F0/时长而验证强制 pred F0/score-only，故原曲线不能判定过拟合。
已改动：

- **条件课程**：`svs/train/curriculum.py` 按绝对步数连续概率抽样（pred F0 500→2000、
  pred dur 1000→3000、score-only 1500→4500 至 0.33），不再有硬阈值跳变；验证四条件
  （GT/pred dur × GT/pred F0）单独报告，主条件默认 `gt_dur_pred_f0`（`eval_primary_condition` 可配）。
- **早停**：`config/15h.yaml` 改为 `early_stop_patience: 0`（预算仍 30000 步；实验 0 至少 12000）。
- **日志**：04 每步记录 `mel_l1/delta1/delta2/short/boundary/f0/voicing/duration/total`
  及 `*_raw/*_weighted`、`p_gt_dur/p_pred_dur/p_score_only/p_pred_f0`、有效/有声帧数、
  `grad_norm/learning_rate`；train/val 同口径。`λ_f0` 拆为 `λ_pitch/λ_voicing/λ_duration`
  （默认 0.5/0.5/0.05 等效），`loss_variant=a|b|c|d` 做 A–D 损失消融。
- **验证指标**：新增 dB 域 mel MAE/高低频/LSD/Δmel/瞬态/静音、F0 RMSE(cents)/corr/
  octave error、voicing P/R/F1、unvoiced FPR、duration MAE/MAPE、boundary F1/onset 位置误差，
  并按 source/singer/ref 是否回退分组（`svs/train/metrics.py`）。
- **审计**：启动时打印并落盘 `param_audit.json`（trainable/frozen/LoRA/reinit 清单；
  VAE wrapper 不消费 LoRA、`first_layer_reinit` 在 04 为空操作）、`ref_fallback_audit.json`
  （train/val × per singer/source 回退比例与分段长度；`data.forbid_ref_fallback=true` 硬失败）。
  07 的 `--pretrained` 改为先加载再按配置重初始化 input_conv；LoRA 只冻结已加载的 base。
- **命名/语义**：`mcep_l1` 改名 `mel_l1`（保留别名）；部署 `use_pred_dur=false` 表示使用
  外部给定的准确时长（08 默认路径），`--use-pred-dur` 才用时长模型预测值，两种条件都在验证表内。
- 空 `history` 不再打印 `0.0000`，改 `N/A` + 告警；checkpoint metadata 写入完整验证字典。
  Windows 跑 smoke 需 `$env:PYTHONUTF8=1; $env:PYTHONIOENCODING='utf-8'`。

复现：`python scripts/smoke_test.py`（当前 157/157；此前 135/135 为 2026-12-19 快照）、
`python scripts/smoke_controls.py`（15/15）、
`python scripts/04_joint_finetune.py --config smoke --synthetic --steps 2`。真实重训仍走
`scripts/hpc_bw/run_train_bw.sh`（GPU/HPC）。实验 2 用 `--steps 8000|15000|30000` 固定步数关早停；
实验 3 用 `--overrides train.loss_variant=a|b|c|d`；实验 5 用 `--overrides model.d_model=64|192`。

## 2026-12-20 第五轮审查整改（P0 语义修复）

- **`articulation_class`**：删除手写音素 ID 集合，改为 `phone_map_ja.json` **符号驱动** LUT
  （`classify_phone_symbol` + `build_articulation_lut`）；新增 `ART_UNKNOWN`，未知符号/词表外 ID
  不静默归入辅音；帧条件从 1 维归一化标量改为 **7 维 one-hot**（`FRAME_TIMING_FEATURE_DIM=24`）。
- **增强样本 split（真实漏洞）**：`_canonical_track_key` 让 `track_id=t1_speed_110,
  source_track_id=t1` 真实派生样本继承父曲目组键；`assert_augmentation_split` 增加父样本缺失
  检出、显式 `source_split` 兜底与 train/val 组级互串检出；`source` 模式 unknown 来源逐曲目拆组
  并按 `strict_source_split` 告警/硬失败。
- **Mel Refiner 语义**：解码器改为传 `h_event = high_in(low_trunk)`（注入 F0 FiLM **之前**的
  F0-free 投影）+ 显式事件列 `event_feats`（`is_start/is_end/is_short/min_dist`）；不再读
  F0-conditioned `h2`。事件先验保证边界/短音素门值高于稳定区；padding 残差严格为 0；
  `forward` / `forward_200` 每次前向各只调用一次 Refiner（新增 hook 计数与输入 F0 无关测试）。
- **边界 BCE**：抽为 `svs/train/losses.py::boundary_bce_loss`，以 soft 权重
  `L+ + λ_-·L-` 分别归一化，hard 0/1 与旧口径等价、soft 标签不再被 `>0.5` 二分；
  04 记录 `boundary_raw_elem/pos_loss/neg_loss/positive_ratio/neg_weight`。
- **duration strict**：`SVSSystem.infer` 在 `strict_render=true` 或 `auto_duration=false` 时
  强制不消费 `dur_head` 预测时长（恒用外部 `d_user`）；仅 `strict_render=false &&
  auto_duration=true` 时 `use_pred_dur=true` 才生效；新增反向测试。
- **配置契约**：删除武断的 `budget_sec < 0.5*max_segment_sec` 规则，改为显式
  `segment_over_budget_policy: fatal|single_batch|chunk` + `allow_single_sample_over_budget`；
  单段超预算在 `fatal` 下报错、`chunk` 下要求 `0<segment_sec*fr<=预算`。
- **参数与可复现**：`count_params.py` 增加 `--mode train|deploy` 与部署导出图口径
  （删除训练专用辅助头/legacy `upsample`；`spk_encoder` 列为一次性）；checkpoint metadata
  写入 `loss_config`（含 Lshort 目标提取版本/边界权重/Refiner 配置）。主文档参数量统一为当前
  HEAD 实测值，旧值仅标注为历史快照。
- 仍属**训练后待验证**（非本轮可承诺）：Mel Refiner 真实自然度收益、边界权重标定
  （0.25/0.5/1.0 短跑比较）、稳定区残差正则、声码器 Adapter 等见 `EXPERT_IMPROVEMENT_PLAN.md` P1/P2。

## 目录

```text
svs/
  models/       score_encoder, timing, acoustic_decoder, vae_vocoder, control_render,
                timbre, speaker_encoder, style_condition, highfreq, svs_system,
                render_plan（RenderPlan 冻结契约，E1-01）
  data/         dataset, synthetic, augment, control_inversion, phone_vocab
  train/        losses, trainer, scheduler, curriculum, metrics, audit
  utils/        audio, duration, f0, vae_stats, cache, short_features
scripts/        00..12 训练/推理/验证脚本 + 12_control_benchmark.py + bench_runtime.py
                + 13_data_contract_check.py（数据契约门）+ 14_vocoder_stress.py（VAE 极限测试）
                + 15_loss_numerical_probe.py（损失数值探针）+ 16_render_plan_gate.py（RenderPlan 契约门）
                + 17_singer_selection.py（多歌手 K-center 选样，E2-03）
config/         base.yaml / smoke.yaml / 15h.yaml / vae_stats.json
pretrained/     vaesifigan/vaesifigan.pkl（VAE-SiFiGAN 预训练权重，需自行下载，见快速开始）
docs/expert_advisory/  五份专家建议原文
```
