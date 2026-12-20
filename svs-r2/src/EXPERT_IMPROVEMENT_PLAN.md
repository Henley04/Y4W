# 专家建议落地与最优实现路线（2026-12-16，后续改进权威文档）

> **权威性**：本文与三份原始专家建议（`docs/expert_advisory/ROUND1_ENGINE_AND_CONTROL.md`、`ROUND2_ZEROSHOT_TIMBRE.md`、`ROUND3_LLM_RUNTIME_OPTIMIZATION.md`）共同构成**后续改进的唯一权威方向**。与本文冲突的旧方案口径以本文为准；实现状态、验收门与代码事实以仓库实际代码与 `README.md` / 验证门为准。专家给出的所有数字目标（COS>0.7 等）均为**待验证目标，不是已实测结果**。
>
> **来源**：用户向两位资深 SVS 专家提出模型期望后得到的两轮建议，原文已原样存档于 `docs/expert_advisory/`，不得改写原文；本文是面向本仓库的整合、取舍与执行清单。

---

## 1. 最高级别的架构原则

从「接受大量控制条件的声学预测模型」转为：

> **确定性乐谱执行器 + 受约束神经网络渲染器**：由确定性程序决定唱什么、何时唱、唱多高、唱多久、如何编辑；神经网络只在这个不可违背的条件下决定目标歌手应该如何发声。把可靠性做成架构属性，把自然度和表现力做成可逐步升级、随时旁路的能力。

三条不可违反的权限链：

1. **音高权限**：用户绝对 F0 > 锁定音高曲线 > 谱面音高 + 用户弯音 > 手动装饰 > 自动表达残差。声学网络不得拥有 ±2 半音的 F0 权限；Strict 模式残差严格为 0。
2. **时间权限**：音符起止、已锁定的音素边界、输出总长度由确定性计划给出，网络不得自行移动、增删、延长；未指定音素时长才允许预测后受约束分配。
3. **控制权限**：用户显式设置的 gain/pitch/timing/vibrato/breath/tension 优先于任何学习式风格；学习式风格只能作为可旁路、结构上零位恒等的低维残差。

## 2. 采纳的最优解（E + G + 少量 C）

第二轮专家给出的帕累托最优候选：**15 h 精标学唱法 + 2–5 h 多歌手无标数据学音色变化 + 冻结预训练音色编码器识别人 + 音素条件原型库保留个体细节 + 小型低秩 Timbre Adapter 把身份映射到声学空间 + 必要时 1 h 大型 SVC 教师数据补足**。

| 组件 | 结论 | 资源/口径 |
| --- | --- | --- |
| 基础声学渲染器 | 15 h 精标单歌手/少歌手，纯乐谱入口 | 轻量 2–5 M 参数（128 维、3 层 Transformer、6 块解码器） |
| 训练预算 | 小数据路线独立配置 `config/15h.yaml` | 初始 10k–30k updates；每 update 48–96 s 音频；eval 间隔 500；不盲目跑满 100k |
| 声码器 | **VAE-SiFiGAN 第一版完全冻结**（不微调、不训 GAN、不做 KL 适配） | 先做 GT mel + GT F0 极限测试；必要时只上零初始化 mel Adapter |
| 音色编码器 | 优先冻结的成熟预训练编码器（ECAPA/CAM++/歌声身份编码器），只训小投影 | 参考编码只在加载音色时运行一次，可缓存；不再把自训 ECAPA 当主路线 |
| 零样本音色 | 冻结身份向量 + 音素条件原型库 + 置信度回退 + 低秩残差 Adapter | 原型主体约 4 KB/音色包；Adapter 0.2–1 M |
| Few-shot | 冻结主干，仅优化 embedding / 原型 / Timbre Adapter | 5 s–30 s 免训练；5–15 min 训 Adapter；保留零样本与基础引擎 |
| 多歌手数据 | 100–200 名音色差异充分的歌手，每人 60–120 s，总量 2–5 h | 用冻结身份编码器做 K-center/farthest-point 采样；只需高可信 F0 + 元音/音素区间 |
| 教师蒸馏（可选） | 1–3 h 同谱平行多歌手数据，**只蒸馏音色差异**而非教师完整 mel | 过滤 F0/时间偏移/漏音/伪影；部署不需要教师 |
| 48 kHz 高频旁路 | **暂停**（`enabled=false` 默认） | 第一版专注 24 kHz；需要 48 kHz 时先提供重采样并明确标注非原生 |
| 800 h 全量预训练 | 暂缓；优先从 800 h 中选最有价值的 3–10 h | 800 h 最大价值是筛选，不是全部灌入 |
| 推理 | 一次前馈、确定性、非自回归、无扩散 | 后验均值 + 固定 seed 噪声流 |

## 3. 架构与数据改造决策（第一轮建议的 P0 收口）

| 项 | 决策 | 本轮落地 |
| --- | --- | --- |
| 200 Hz 契约 | 保留 200 Hz 作为**时间契约与输出帧率**；不强制所有隐藏层都跑 200 Hz（后续可做多尺度消融） | 保留；新增音素内部位置/绝对时间/事件特征 |
| 乐谱表示 | 音素身份、硬身份、前后音素上下文、音素内部位置、边界距离、短音素事件并行；不再只依赖覆盖率混合 | `ScoreEncoder` 帧条件模块 |
| 音高与覆盖率 | 音素内容允许覆盖率混合；**音高/音符身份必须硬时间索引**，禁止 rest(0)→note 线性混合 | `pitch_frames` 改硬索引 |
| F0 残差 | Strict=0；Assisted=±25 cents；Natural=±50 cents；默认 Assisted | `f0_mode` 三档 + 推理钳制 |
| 边界监督 | 保留边界头，叠加声学事件/音素一致性为目标；边界半径与事件权重归一 | 边界权重已按权重和归一；事件损失列入 P1 |
| PAD/PAU/SIL | 0 保留为 PAD；SI L=1、PAU=2、BR=3、CL=4、N=5 独立；有效静音不得与填充共享语义 | 新增 `svs/data/phone_vocab.py` 并接入合成/适配器/编码器 |
| 短时瞬态 | 增加短窗能量/分带/谱通量辅助头与损失（先 mel 域代理，后续离线 5/10 ms 特征）；清浊仍由 ScoreEncoder 清浊头监督 | 新增辅助头 + 损失 + 训练接线 |
| 时长预测 | 严格渲染主链使用显式时长；预测时长作为独立建议/辅助模式 | 保持 `use_pred_dur` 非默认；文档明确 |
| VAE | 80 维 dB 同域保留；第一版冻结；KL 标准正态锚定不等于原论文条件先验，若要恢复需按 V1–V5 升级 | 配置 `vocoder.frozen: true`；07 默认跳过 |
| 控制语义 | Energy→波形域精确 gain（新增 `gain_db`）与发声力度分离；Brightness 做线性能量补偿；Formant 改包络平移；Vibrato 新增独立 depth/rate/phase；Breathiness 改等功率混合 | `control_render.py` + `infer` |
| 零位恒等 | 学习式模块用结构恒等（`A(x,0)=0` 或 `A(x,e)-A(x,e0)`），不能只靠零初始化 | TimbreAdapter 结构恒等 |
| 48 kHz | 默认暂停，配置关闭 | `highfreq.enabled: false`（能力保留） |

## 4. 验收体系：SVS Control Benchmark

新增/强化以下**真实引擎行为**验收（与软件回归测试 114+ 门分开定位）：

- **硬约束**：总波形长度 0 sample 误差；锁定音符/音素时间 0 计划误差；Strict F0 在浮点容差内一致；参数零位严格恒等；同配置固定 seed 逐位一致；长句零漂移；无 NaN/Inf；极端输入不崩。
- **客观控制**：波形级 F0 误差（稳定段 P50<10 / P95<30 cents，进阶 5/15）；±50 cents 编辑响应 P50<8 cents；半音编辑单调性>99%；倍频/半频单列。
- **时间与发音**：按音素长度分桶（5–10 / 10–20 / 20–30 / 30–40 / 40–60 / 60–100 / >100 ms）统计 Phone Recall、PER、Mora Error、Onset MAE/P95、Deletion/Substitution；区分绝对 onset 与编辑响应误差；G6-auto 的整段互相关只作第一层。
- **编辑局部性**：`L_local = Σ_{t∉Ω_r}|ΔM_t| / (Σ_t|ΔM_t|+ε)`；记录影响起止位置、非编辑区 mel/F0 差异、后续时间漂移。
- **旋钮响应矩阵**：有限差分 `J_ij=∂q_j/∂u_i`，允许合理耦合（tension→brightness 等），但 gain→F0、style→timing 必须为 0。
- **零样本**：独立评估编码器（不参与训练）；报告同人跨曲 S+、异人 S−、身份恢复比例 `R_id=(S_syn−S−)/(S+−S−)`；分 5/15/30 s、朗读/歌唱参考；歌手级留出与歌曲级留出；同时报告音素召回与 onset 误差，禁止只看 cosine。
- **严格留白**：所有目标数字（COS>0.70、P10>0.55、R_id>75% 等）在真实训练前不得写成结果。

## 5. 执行清单与状态

### 本轮已落地（2026-12-16，代码可核对）

- [x] 三份专家建议原样存档为权威文档 + 本整合路线图（`README.md` 文档地图指向）。
- [x] `svs/data/phone_vocab.py`：PAD=0 / SIL=1 / PAU=2 / BR=3 / CL=4 / N=5 常量、统一 padding 谓词；合成数据与对齐适配器接入（pau 不再用 0）。
- [x] `ScoreEncoder` 帧条件：硬音素身份 + 前/后音素嵌入 + 音素内相对位置 + 绝对 elapsed/remaining ms + 起止事件 + 短音素标记 + 边界距离 + 指数时间基；末层零初始化保持初始行为。
- [x] 音高硬时间索引：`pitch_frames` 不再经过覆盖率混合（消除 rest→note 错误中间音）。
- [x] F0 三档（Strict 0 / Assisted ±25 cents / Natural ±50 cents），默认 Assisted；推理钳制与 08 `--f0-mode`。
- [x] 控制语义升级：Brightness 线性能量补偿；Formant 平滑包络平移 + 残差保真 + 帧均值守恒；Vibrato 独立 depth/rate/phase/delay/attack/release 语义（保留旧接口兼容）；Breathiness 等功率混合 + VAE 激励钩子；新增波形域精确 `gain_db`。
- [x] 最优解音色模块：`svs/models/timbre.py`（多参考加权聚合、音素×音区原型库 + 置信度回退、低秩 TimbreAdapter + 基础歌手结构恒等 + 强度 λ），解码器可选接入。
- [x] 短时辅助头与损失：分带能量 / 短窗 RMS / 谱通量 辅助目标（mel 域代理，5 维；清浊仍由 ScoreEncoder 现有清浊头监督），02/03/04 接线，权重可配。
- [x] 声码器默认冻结（`vocoder.frozen: true`，07 默认跳过并给出 GT-mel 极限测试指引）；48 kHz 默认关闭。
- [x] 独立小数据配置 `config/15h.yaml`（128 维轻量模型、30k 上限、eval 500、lr 2e-4、spk frozen）。
- [x] 新增 `scripts/12_control_benchmark.py`（硬约束/编辑局部性/响应矩阵）与 7 项专家轮次冒烟门（主 smoke 114→**121/121**，控制门保持 15/15）。
- [x] 子代理审查修复（2026-12-16）：Step2 开启短时损失时 `short_head` 同步解冻进 optimizer；`apply_breathiness` 支持 `[B]`/`[B,T]` 张量广播；Formant 小通道数 C=2/4 不再改变长度；timing 空音素序列 L=0 守卫；legacy 50Hz forward 不套用 200Hz 帧条件；原型库 NaN 安全回退。

### 训练前必须完成（P0 剩余，需真实数据）

- [ ] 用真实日语歌声 GT mel + GT F0 做 VAE-SiFiGAN 极限测试（±10/25/50/100/200 cents、±5/7/12 半音、20–60 ms 阶跃、600/800/1000 Hz、静音、清音、10–40 ms 短音、颤音、分块一致性）。
- [ ] 强制对齐器对比（pyshiro / 日语 SOFA / OpenVPI TIFA / 自训音素分类器），抽样按音素类别统计；ROSVOT 不再是 800 h 阻塞条件。
- [ ] 数据分级 S/A/B/C/D 与逐样本质量置信度（pitch/phoneme/boundary/speaker/隔离度/混响/削波/多声部），损失按来源加权。
- [ ] 15 h 精标路线按 `config/15h.yaml` 训出首个纯乐谱基础引擎；不启用 SSL 音频入口、不训 GAN、不训声码器、不训说话人编码器、不自训 800 h。
- [ ] 评测集与 SVS Control Benchmark 脚本化（硬约束/编辑局部性/F0 编辑响应/分桶发音/响应矩阵），固定留出歌手与歌曲。

### 训练后 / P1（首版实际训练后）

- [ ] 冻结预训练音色编码器对照（ECAPA/CAM++/歌声编码器）；多参考聚合（最好跨歌曲）。
- [ ] 2–5 h 多歌手无标数据（100–200 人 × 60–120 s）用冻结编码器 K-center 选样；只在高可信元音/有声段训练音色模块。
- [ ] 音素条件原型库提取（基础条件模型残差化，去音高/能量基线）与置信度回退；Few-shot embedding/Adapter。
- [ ] 反事实输出侧控制训练（5–15% batch 双/三渲染，mel 域代理优先）；允许耦合矩阵；编辑局部性验收；事件/音素一致性监督（独立冻结识别器）。
- [ ] 音素后验音频入口替代连续 SSL（仅当需要大规模无标预训练时）；精标/伪标/后验混合采样（40/30/30 起）。
- [ ] 输出侧 tension 扫描与 48 kHz 重新立项。

### P2（核心指标达标后才做）

- [ ] 多尺度（50/100 Hz 上下文 + 200 Hz 细节）资源优化消融。
- [ ] 声码器输入 Adapter / 必要时的条件先验微调 / 教师音色差异蒸馏（只蒸馏 ΔE）。
- [ ] 实时流式与增量缓存；高频补全；更激进的推理压缩。

## 6. 明确不采纳/降级项

- 不引入推理扩散、不自回归、不让不可解释大型风格 latent 主导声学输出。
- 不再把 `800 h SSL 预训练` 作为 15 h 版本的前置依赖；音频入口降级为可选/离线工具（无标音色、无标 Few-shot 适配）。
- 不把 `0` 同时当 PAD 与 PAU；不把音高经过覆盖率插值；不把输入侧恒等当输出侧声学保证。
- 不用整段能量互相关替代逐音素/逐事件验收；不用同一评估编码器既训练又验收。
- 专家给出的 15 h/3 h 预算是实验起点而非已验证最优；实际训练前先用 500–1000 步实测吞吐再排预算。

---

## 7. 第三轮专家建议：LLM 系统工程优化（2026-12-16 晚）

> 原文已逐字存档：`docs/expert_advisory/ROUND3_LLM_RUNTIME_OPTIMIZATION.md`。本节先给**我的评价与边界判断**，再给执行状态；原文中的速度/显存比例均为理论估算或示例，不是本仓库实测。

### 7.1 我的评价：方向正确，但要分「现在可做」「训练后验证」「不应直接照搬」

**强烈同意（立刻可做且低风险）**

1. **先 Profile 再改架构**：音素 Transformer 序列只有 10² 级，真正的密集计算在 200 Hz 卷积、WaveNet 与 SiFiGAN；成立 `scripts/bench_runtime.py` 并分阶段计时/分位延迟是最高优先级。
2. **静态音色编译 + 缓存**：同一首歌 spk embedding 与静态 FiLM 参数在数万帧不变，应只算一次；乐谱编码结果在「只改旋钮/只换歌手」时可复用。这与前两轮「加载音色包」的产品形态完全一致。
3. **有效帧预算与长度桶**：`Loss Mask 不会阻止卷积处理 Padding` 是事实；当前固定 `batch_size` 会浪费显存/算力，应按 `max_valid_frames` 动态组批（跨样本 Packing 涉及卷积隔离，先不做）。
4. **选择性精度**：F0/音高/时间/相位必须 FP32 或 FP64，不能为省缓存用 BF16；声码器不盲目 INT4——尤其本系统最核心卖点是严格音分控制。
5. **不要照搬 GQA/MLA、传统 MoE Router、投机解码**：NAR 一次并行前向，这些 LLM 自回归组件收益不成立；同意将「MoE」换成加载音色时合并的低秩音色基。
6. **直接预测 VAE latent 作为独立实验**：能省 PosteriorEncoder，但会绕开 mel 域 brightness/formant 控制；必须保留 mel Reference 路径，不能在未验证前替换 80 维 mel 主契约。
7. **增量渲染价值大，但必须承认非严格等价**：全局双向 Attention、卷积感受野、连续 F0 插值、正弦相位累积都会把局部编辑传播到整句；必须区分「严格整句模式」与「局部编辑一致性模式」并显式声明缓存失效/相位策略，不能宣称无损。

**需要保留的边界（不直接执行）**

- **50 Hz Context + 200 Hz Detail 非对称主干**：与前两轮专家建议一致，属于 Round 3 结构消融（需训练验证）；且用户此前拍板「主干 200 Hz」。本轮**不替换现有全 200 Hz 主干**，只把基准与缓存做好；后续以配置开关做 A/B 消融，任何切换必须通过非劣效验收。
- **事件驱动稀疏计算 / 局部 Attention / 音色延后注入 / 音色基 MoE / 声码器蒸馏**：均为需重训与真实数据消融的架构项，本轮不预先承诺无损或加速。
- **torch.compile / CUDA Graph / INT8**：先在真实 GPU 上用本仓库 Profile 确认瓶颈，再按子模块逐个测试；当前 CPU 沙箱无 GPU，不能产出真实加速数字。
- **训练冻结前缀缓存**：价值很高（15 h 基础模型完成后只训 Adapter），但需要真实数据与稳定冻结前缀；本轮先提供推理级缓存与静态编译基础设施。

### 7.2 本轮执行（Round 1：严格等价 / 可验证子集）

- [x] `docs/expert_advisory/ROUND3_LLM_RUNTIME_OPTIMIZATION.md` 原样存档 + 本节评估。
- [x] `scripts/bench_runtime.py`：分阶段（score / lyric entry / decoder / controls / vocoder / 总计）耗时、P50/P95/P99、RTF、峰值内存与参数量，支持 `--config/--seconds/--batch/--device/--json`；CPU 与 GPU 通用。
- [x] 静态音色编译：`SVSSystem.compile_singer(ref_mel)` 预计算 spk embedding 与所有低主干静态 FiLM `(gamma,beta)`；`infer(..., compiled_singer=...)` 直接复用；`FiLM.precompute` 让同一块的多个卷积复用一次 MLP（不再每卷积重复算）。
- [x] 分层缓存：`svs/utils/cache.py::RenderCache` 提供 L0 歌手缓存（ref_mel→compiled singer）与 L1 乐谱缓存（phn/dur/pitch→score），按内容哈希自动失效；`SVSSystem.infer(..., cache=...)` 命中时跳过对应编码；支持编辑后只重算变化层（当前至少 score/singer）。
- [x] Attention 快速路径：`TransformerEncoderLayer` 改 `need_weights=False`，让 PyTorch `nn.MultiheadAttention` 走 SDPA/快速 kernel；不改变任何权重键与模型定义。
- [x] 有效帧预算组批：`LengthBucketSampler` 支持 `max_valid_frames`（按总有效帧数贪心组批，默认关闭；base/15h=12800 帧≈64 s），减少 padding 前向浪费。
- [x] 推理确定性审计：`VAESiFiGANWrapper` 在 `deterministic=True` 时仅用 posterior mean，不创建 `randn/exp(logs)`、不生成 `_latent_stats`；训练辅助头/判别器不在部署图内。F0/相位/时间轨保持 FP32/FP64（相位累积 float64）。
- [x] 冒烟门覆盖：静态编译与缓存命中逐位等价/失效、Attention 快速路径、有效帧预算组批、bench 辅助函数；主 smoke 121→**123/123**、控制门保持 15/15。
- [x] 子代理审查修复：缓存绑定模型指纹（实例+参数/缓冲版本+设备，换模型自动清空）；`infer`/`compile_singer` 用 try/finally 精确恢复各子模块训练态（不再把冻结 eval 模块重置为 train）；预算模式 `drop_last` 与 `__len__`/`__iter__` 一致；base 开启 `bucket_by_length` 使预算生效；`bench_runtime` 支持 `--ckpt`/`--json` 并注入 VAE stats；`tensor_key` 支持 bf16 与设备；`compiled_singer` 优先同源 spk_emb 避免错配。

### 7.3 待真实模型/GPU/训练后验证（Round 2–4，不宣称已完成）

- [ ] 真实训练权重上的 Profile 与瓶颈归因；GPU 上按子模块实测 compile/CUDA Graph 收益与冷启动成本。
- [ ] 声学归一化域直通（省 dB↔normalized 往返）与 only-μ 投影裁剪：需数值容差门与真实 VAE 权重对照。
- [ ] 固定长度裁剪（带左右上下文、损失只算监督区）、跨样本 Packing 的卷积隔离、异步数据加载。
- [ ] 直接预测 30 维 VAE 后验均值（Latent Head + 双路径 Reference 回退 + 一致性损失）——列为独立实验。
- [ ] 50 Hz Context + 200 Hz Detail、事件驱动 Detail 分支、局部 Attention、音色延后注入、音色基（低秩）合并。
- [ ] 增量局部重渲染与相位锚点契约、乐句缓存、波形缓存与后置 DSP 分离。
- [ ] 声码器选择性 FP16/INT8、轻量声码器蒸馏/频域后端（仅当 Profile 证明声码器为瓶颈时）。

---

## 8. 第四轮专家建议：架构定型与控制系统（2026-12-17）

> 原文逐字存档：`docs/expert_advisory/ROUND4_ARCHITECTURE_FREEZE_AND_CONTROLS.md`。核心主张：**停止无限制搜索结构，进入架构定型阶段**——在约 11 h 独立有声、5 歌手、后续需扩展无标训练/Zero-shot/Few-shot/商业级参数编辑的约束下，选择「上限足够高、下限可靠、以后加功能不必重训全模型」的架构；用户参数可以很多，但真正需要声学主干学习的底层维度约 8–14 个，其余交给乐谱编译/确定性 DSP/声码器源控制/后处理。

### 8.1 我的评估与取舍

**采纳并本轮执行（不需要等真实训练即可定型/验证）**

1. **音素级局部双向 Attention**（不设全局双向 token）：默认半径 `[6,8,8,10]`，只读全局条件（歌手/风格/语言/速度等）由外部提供，不允许通过整句隐藏层互传；用相对位置偏置而非全曲绝对音素序号。它主要解决编辑局部性/未来增量渲染/降低整句隐式依赖，**不宣称 dense matmul 真的变 O(LR) 或加速**。
2. **延迟音色注入**：6 个 low block 中前 3 个仅内容、第 4 块起注入 Speaker FiLM；高支路保留低秩弱音色 Adapter（rank 8–16，当前 8，零初始化门控 + mask 隔离）。为后续冻结前缀/Few-shot 预留接口。
3. **乐句级确定性渲染（Production 模式）**：以真实静音/换气或用户边界分句，每句为独立确定性渲染单元；同短语契约下「整曲重新渲染 == 缓存增量渲染」，不与旧版单次整句前向混为同一语义。
4. **参数契约骨架**：新增 `ParameterSpec` 注册表，明确各参数的执行层/作用域/锁定/是否已验收；未通过训练与输出侧验收的 `effort`、`tone_shift`、`voicing`、`mouth_opening` 等标为 `supported=False`，禁止对外宣称可用。

**保留边界/延后（训练后再做）**

- **控制大改需标签与反事实训练**：12 个神经声学维度（V1 六项 effort/phonation_balance/register/articulation_strength/attack_strength/vocal_tract_shape）需要真实标签/代理监督与同条件反事实扫描；当前只有 `tension` 学习式 FiLM（默认关闭、输出侧未验收）与确定性旋钮，不能直接宣称支持 Vocal Modes / 完整 SynthV/VOCALOID 参数。
- **Tone Shift 双音高轨**（physical F0 vs register pitch）需同歌手同元音不同音区监督/保共振峰移调增强；**Mouth Opening** 不能等同于统一 formant shift；**V1.5/V2** 的 tension/aspiration/periodicity/mouth/release/nasality/roughness 等均延后。
- **VUV 与 Voicing/periodicity/aspiration 分离**：当前冻结 VAE-SiFiGAN 只有 f0>0/noise 混合与 `breathiness` 旋钮，是否响应源端变化需真实检查；必要时训小型源条件 Adapter 而非全量微调。
- **50 Hz Context + 200 Hz Detail**：继续不引入（保持全 200 Hz 主干），按 Profile 与真实训练后再决定受控消融。
- **直接预测 VAE latent**：不替换主路线；**全量声码器微调**不采用（VAE frozen）。
- **Gain 与 Effort 分离**：波形域 `gain_db` 已在；`effort` 声学条件需训练，暂列 `supported=False`。
- **事件驱动稀疏、torch.compile/CUDA Graph、INT8、蒸馏、多人连续音色混合、AI Retake、Few-shot Adapter**：均需真实 GPU/真实权重或训练后验证，本轮不做性能宣称。

### 8.2 本轮执行（代码可核对）

- [x] `docs/expert_advisory/ROUND4_ARCHITECTURE_FREEZE_AND_CONTROLS.md` 原样存档 + 本节评估。
- [x] `svs/models/modules.py::TransformerEncoderLayer`：支持 `local_radius` 带状双向 mask + 可学习相对位置偏置 `rel_pos_bias[2R+1, nhead]`；padding 查询行安全占位不产生 NaN；`local_radius=None` 保持旧全注意力与权重键。
- [x] `svs/models/score_encoder.py`：配置 `attention_type: local_bidirectional`、`local_radius: [6,8,8,10]`、`use_abs_pos_emb: false`；`pos_emb` 保留 state_dict 键但默认不参与前向/不训练；15h 轻量配置 3 层使用 `[6,8,8]`。
- [x] `svs/models/acoustic_decoder.py`：延迟音色注入 `speaker_inject_at_low_block`（base/15h=4，smoke=2；1-based；显式 0 表示旧全块注入）；注入点前的 FiLM 参数冻结（不占 optimizer）；`compile_singer` 只为注入点之后的块预计算 `low_films`；高支路 `TimbreAdapter` 默认启用（`timbre_rank: 8`、`timbre_hidden: 96`、零门控、delta 经 frame mask 隔离；初始仍逐位零调制）。
- [x] `svs/models/render_plan.py::split_phrase_spans` + `SVSSystem.infer_phrased` + `RenderCache` phrase 存储：按 `PAU/SIL/BR`（单音素 ≥ `min_pause_sec`）或显式 `phrase_breaks` 音素边界分句，逐句独立渲染；短语噪声种子只由**短语内容+全局 seed** 决定（与 controls/tension/gain/绝对位置/是否启用缓存无关，保证中性恒等与纯 gain 比例）；缓存返回克隆避免别名污染；缓存键绑定模型指纹/歌手/输入/控制；同短语契约下无缓存整曲重渲染与缓存增量渲染逐位一致；未编辑短语波形逐位复用（包括仅改前句时长）。
- [x] `scripts/08_infer.py`：新增 `--phrase-mode`（Production 模式；与 `--chunk`/`--src-48k` 互斥；报告 `render_mode`/`phrase_render`）。
- [x] `svs/models/param_spec.py`：ParameterSpec 注册表（L1–L5 执行层、单位/范围/中性值/作用域/支持状态），`supported=False` 参数禁止对外宣称可用。
- [x] 配置：base/15h/smoke 增加局部 Attention、相对位置、延迟注入、rank=8 Adapter 键；15h 声学侧参数第四轮快照 **3,307,548**（当时在 2–6M 预算内）；当前 HEAD 实测见 §9.1 与 `count_params.py`（全模型 25,435,738 / 可训练 2,919,283）。
- [x] 冒烟门（第四轮快照）：局部 Attention 有效半径外逐位不变+邻域确实变化、2/6 块注入点前 low block 与 spk 无关、注入点前 film 冻结、高支路 Adapter 零调制/rank=8/frame_mask 隔离、编译歌手一致、乐句缓存/编辑局部性/中性恒等/纯 gain/别名隔离/时长编辑后句命中/用户边界/整曲重渲染逐位一致、ParameterSpec 支持状态；当时主 smoke **127/127**、控制门 **15/15**（当前 HEAD 157/157）。
- [x] 修正旧 `use_pred_dur` 分辨力门：无绝对位置 + 局部注意力下全同音素/音高对位置置换等变，改用不同音素/音高验证开关生效（模型语义正确，非放宽门）。

### 8.3 未执行的控制系统路线图（文档化，不宣称已可用）

- V1 需先建立标签/代理：`effort`、`phonation_balance`、`register`、`articulation_strength`、`attack_strength`、`vocal_tract_shape`；V1.5 再拆 tension/aspiration/periodicity/mouth/release；V2 nasality/roughness/vocal_fry/growl。
- 参数编译器：Project/Track/Phrase/Note/Mora/Phoneme/Frame 作用域、锁定语义（AUTO/RELATIVE/ABSOLUTE/LOCKED/DISABLED）、组合规则；未设置与显式 0 区分。
- Vocal Modes 作为底层参数组合 + 四条强度轨（Pitch/Timing/Pronunciation/Timbre），不训练独立模型；AI Retake 先用规则/预设/有界偏移，不引入推理扩散。
- 同条件反事实扫描（约 10% batch 双渲染、1–5% 波形侧验证）与交叉参数约束损失，待真实训练阶段实施。

---

## 9. 第五轮专家建议：训练前事实口径对齐与架构微改（2026-12-19）

> 原文逐字存档：`docs/expert_advisory/ROUND5_PRETRAINING_FACT_ALIGNMENT.md`。核心主张：**当前计划的主要问题不是模型太小或步数不够，而是文档事实、配置实际值与实验结论尚未对齐**；在启动正式训练前先修正 6 类事实口径，架构上只做三处最小增量（硬音素/事件帧条件、延迟音色注入、零初始化 Mel Refiner），不推翻现有 200 Hz 主干、局部 Attention、冻结 VAE-SiFiGAN 与 80 维 log-mel(dB) 主契约。

### 9.1 事实口径修正（P0，与本仓库实测核对后落地）

| 意见项 | 意见指出的矛盾 | 本仓库核对结论 / 落地 |
| --- | --- | --- |
| 参数规模算术 | 3,307,548 + 20,684,574 ≠ 25,369,887，差额 1,377,765 未说明 | 不猜数；新增 `scripts/count_params.py` 由代码自动生成分模块审计并落盘，强制校验 `sum(by_module)==total`、`trainable+frozen==total`。区分「全模型/部署常驻/部署导出图/部署一次性/训练可训练」口径。**当前 HEAD 实测（2026-12-20）**：`--mode train` 全模型 25,435,738 / 可训练 2,919,283 / 冻结 22,516,455 / VAE-SiFiGAN 20,684,574 / Mel Refiner 68,342；`--mode deploy` 部署常驻导出 24,300,265，缓存 speaker embedding 时运行图 23,853,769（speaker encoder 446,496 为一次性）。历史 25,369,887 为旧 HEAD 数字，不再作为当前口径 |
| 15h 路线时长口径 | 标称 15h 实为 28.61 h 标注 / 29.96 h 有声 | `config/15h.yaml` 新增 `dataset` 口径字段（nominal_route_name / route_name_basis / 各级时长）；新增 `scripts/report_manifest_stats.py` 统计 segments/raw/valid/voiced/train/val/唯一歌手/来源等，明确「15h」为历史子集名而非实际训练时长 |
| score_layers vs local_radius | 3 层配 4 个半径 | 采纳方案 A：15h `score_layers: 3` + `local_radius: [6,8,8]`；base 维持 `[6,8,8,10]`；配置加载处加断言 `len(local_radius)==score_layers`（非法组合 FATAL） |
| max_valid_frames 冲突 | 命令覆盖 25600（128 s）超过 max_segment_sec=60s | 15h 主训练统一 `data.max_valid_frames=12800`（≈64 s），复现命令不再覆盖为 25600；check_repro_contract 门校验 |
| 吞吐/时长口径 | 8 it/s vs 0.169 s/step vs「约 1h」混写 | 文档固化三项：理论下限≈1.04 h、历史 wall-clock 外推≈1.41 h（1015.2s/6000 步→5076 s/30000 步）、工程预算 1.5–2.5 h 单卡；报告 pure_train/wall_clock/validation/checkpoint/effective 五项 |
| 6000 步历史结果 | 当前 early_stop=0 与「历史 6000 步早停 best@2000」混写 | 文档明确区分「当前配置」与「历史实验（旧配置 patience=8，best@2000，不代表当前 HEAD）」；首轮固定步数关早停，多 checkpoint（2000/5000/10000/15000/20000/30000）+ 统一离线评估选模 |

### 9.2 本轮采纳并执行（软件可验证）

1. **硬音素/事件帧条件补强**：现有 `frame_timing_features` 已含 hard cur/prev/next 音素嵌入 + 相对位置 + elapsed/remaining + cover + 起止/短音素 + log 时长 + 最近边界距离 + 5/15/40/100 ms 指数时间基（17 标量）；本轮增加 `articulation_class`。**审查整改后**：LUT 由 `config/phone_map_ja.json` 的符号自动生成（含 `ART_UNKNOWN`，未知符号/越界 ID 不静默归入辅音），帧条件采用 **7 维 one-hot**（总 `FRAME_TIMING_FEATURE_DIM=24`，避免标量类别的伪序关系），末层零初始化保持初始行为不变。
2. **延迟音色注入**：现有 `speaker_inject_at_low_block=4`（前 3 内容 + 后 3 FiLM）+ 高支路 TimbreAdapter rank=8 零门控已与意见一致；本轮不改语义，只在文档用 `inject_low_blocks=[F,F,F,T,T,T]` / `inject_high_blocks=[F,F,T]` 表达，并补冒烟门固化。
3. **零初始化 Mel Detail Refiner**：新增 `svs/models/mel_refiner.py`（2×depthwise-separable 残差 + zero-init 输出投影 + event_gate），接入 decoder 的 dB 输出末端；`enabled` 默认 false（不改既有回归门），15h 配置开启；初始逐位恒等。**审查整改**：输入改为注入 F0 FiLM 之前的 F0-free `h_event = high_in(low_trunk)` + 显式事件列（`is_start/is_end/is_short/min_dist`），不再读 F0-conditioned `h2`；padding 残差严格为 0；每次前向仅调用一次。
4. **Loss 口径重构**：`lam_duration` 由 0.05 降为 0.01（duration 降级为辅助头，严格渲染只用用户输入时长；`infer` 在 strict/auto_duration 下强制不消费 dur_head）；边界 BCE 改为方案 B（正/负**分别归一化** + `boundary_neg_weight`，抽为 `losses.boundary_bce_loss`，soft 标签按权重保留而非 `>0.5` 二分；hard 0/1 与旧公式等价），配置显式写 `radius=4@200Hz`；文档列 active/inactive 两张表；Lshort 明确 5 维顺序并写入 checkpoint `loss_config` metadata。
5. **数据切分补强**：`val_split_mode` 新增 `source`（仅作跨数据集来源级域审计，不替代 track 主验证集）；`_canonical_track_key` 让增强派生样本继承父曲目键（真实 `track_id=t1_speed_110, source_track_id=t1` 不再误判）；`assert_augmentation_split` 检出 split 不一致、父样本缺失、train/val 组级互串；unknown 来源审计按 `strict_source_split` 告警/硬失败。
6. **复现契约门**：新增 `scripts/check_repro_contract.py` 统一校验层数/半径、帧预算策略、active/inactive loss 声明、F0-free Refiner 接线、speaker 路线声明、参数审计恒等式（当前 14/14）。

### 9.3 保留边界（意见明确「保持不变」）

- 200 Hz 全主干、音素级 local_bidirectional Attention、冻结 VAE-SiFiGAN、80 维 log-mel(dB) 输出契约：全部维持，不因自然度诉求回退 50 Hz / 解冻声码器 / 重引 mcep→mel。
- 不引入 50 Hz 双尺度、MoE、推理扩散、波形级 loss；local vs full attention 只做 500–1500 步小规模对照。
- 不把 157/157 冒烟门、15/15 控制门、6000 步历史 loss 当成模型能力证据；下一阶段重点验证 30–60 ms 音素保留、strict F0 执行、speaker 条件真实使用、未见歌手身份、自然度增强不破坏控制、局部编辑影响范围。

### 9.4 speaker 三条路线（文档化，杜绝随机 embedding 冒充 Zero-shot）

- Route A：`speaker disabled` 基线，测试纯乐谱主干，不宣称 Zero-shot。
- Route B：预训练 speaker encoder 冻结 + 投影可训，唯一正式 Zero-shot 路线。
- Route C：`--allow-random-spk`，仅代码打通/维度/梯度/CPU smoke，**结果不计入 Zero-shot 结论**。

### 9.5 控制参数四层分类（第五轮第六节，采纳为对外口径）

参数不再统称"旋钮"，按执行层分四类（与 `svs/models/param_spec.py` 的 L1–L5 对齐）：

- **A 严格确定性（不交给网络）**：MIDI pitch/fine tune/bend/correction/portamento/scoop/fall/overshoot/vibrato 全套 → 物理 F0 轨；phoneme start/end、辅音时长、preutterance、vowel anchor、closure、geminate、nasal、reattack、legato → phoneme/event timeline；gain/volume/pan/fade/limiter/compressor/reverb/delay/stereo width → WAV 后处理。声学模型只能消费，不能改写。
- **B Mel 域确定性/半确定性**：brightness/spectral tilt/presence/sibilance/consonant boost/low-high color/fine timbre → mel/WAV 层；注意亮度能量补偿、formant 非 mel-bin 平移、DSP 不改 F0、清浊分规则。
- **C 声学主干必须学习**：effort/tension/register/tone shift/mouth opening/nasality/phonation/periodicity/aspiration/roughness/growl/vocal fry/articulation/attack/release strength；首版只开放 effort/register/phonation_balance/articulation_strength/attack_strength/vocal_tract_shape，其余预留。
- **D 组合型高级参数**：Vocal Mode/Expression/Emotion/Style/Cross Synthesis/Timbre Strength 编译为多底层控制 `c(t)=c_explicit+P_mode·z_mode+A_style(t)`（如 Power=effort+.35/tension+.20/attack+.25/brightness+.10/aspiration−.10），不为每个 mode 训独立模型。

### 9.6 AcousticCondition 接口（第五轮第七节）

定义内部条件组：严格（physical_f0/voicing_policy/phoneme_position/boundary_distance/articulation_event）、声道（vocal_tract_shape/register/mouth_opening）、声源（effort/tension/periodicity/aspiration/roughness）、身份（speaker_embedding/timbre_strength）、高层风格（style_residual）。**当前 15h 首轮实际接线**：`physical_f0 / voicing_policy / phoneme_position / articulation_event / articulation_class / speaker_embedding`。`effort / articulation_strength / tension / register / mouth_opening / tension / phonation / roughness` 等**仅预留接口 / 未接线未训练**（不得写成已启用）；对外文档必须区分「已实现未训练」与「首轮实际训练」。

### 9.7 训练流程（Phase 0–3，第五轮第十节，本轮仅落地 Phase 0 代码）

- **Phase 0（不训练，本轮已落地）**：`smoke_test.py`（当前 157/157，含第五轮审查整改门）、`smoke_controls.py`（15/15）、`count_params.py --mode train|deploy`、`report_manifest_stats.py`、`check_repro_contract.py`（14/14）全过。
- **Phase 1（短功能训练，待真实数据）**：30–60 min 数据、1000–1500 步；检查 mel 下降/F0 利用/boundary 不坍缩/short head 有梯度/speaker 条件有梯度/30–60 ms 音素未抹掉/duration 未偷改严格时间/valid_len 正确；记录 mel L1、delta1/2、short、boundary positive/negative、F0、voicing、duration、refiner residual（stable/event）、speaker grad norm。
- **Phase 2（正式声学训练，待真实数据）**：`max_steps=30000 / early_stop_patience=0 / save_every=1000 / eval_every=500 / batch_size=16 / grad_accum=1 / amp=true bf16 / lr=1e-4 / wd=0.01 / grad_clip=1.0`，统一 `max_valid_frames=12800`；固定多 checkpoint（2000/5000/10000/15000/20000/30000）+ 统一离线评估选模，不只看 val_loss。
- **Phase 3（冻结基础训控制/音色，待真实数据）**：冻结 ScoreEncoder/Timing/Low Block 1–3/VAE-SiFiGAN；训练 Low Block 4–6 speaker adapter、high branch timbre adapter、phonation adapter、style adapter。

### 9.8 下一阶段重点验证指标（第五轮最终判断）

不把 157/157、15/15、6000 步历史 loss 当成模型能力证据；真正要验证：30–60 ms 音素是否保留、预测 F0 是否严格执行、speaker 条件是否真的被使用、未见歌手是否保持身份、自然度增强是否不破坏控制、局部编辑是否保持影响范围。

### 9.10 第五轮审查整改（2026-12-20，P0 语义修复）

- `articulation_class` 改为符号驱动 LUT（`phone_map_ja.json`）+ 7 维 one-hot + `ART_UNKNOWN`，不再手写 ID / 标量类别。
- 增强 split 用规范父曲目键（`source_track_id/augmentation_parent_id`），真实不同 `track_id` 派生样本不再误判；新增父样本缺失、显式 `source_split`、train/val 组级互串与 unknown 来源审计。
- Mel Refiner 改为 F0-free：解码器传 `high_in(low_trunk)`（F0 FiLM 之前）+ 显式事件列 `event_feats`；新增 F0 无关性、padding 零残差、event > stable gate、单次调用/hook 计数测试。
- 边界 BCE 抽为 `boundary_bce_loss`，soft 标签权重化（不再 `>0.5` 二分），hard 与旧实现等价；04 记录 pos/neg/raw/ratio/weight。
- `infer` 强制 `strict_render_uses_input_duration` / `auto_duration` 门；`validate_config_contract` 改用显式 `segment_over_budget_policy`；`count_params.py --mode train|deploy`；checkpoint metadata 写 `loss_config`；文档统一当前 HEAD 实测参数量（25,435,738）与 smoke 157/157，旧 25.37M/127/151/156 仅作历史标注。

### 9.9 执行状态

- [x] 第五轮意见原样存档 + 本节评估路线（`docs/expert_advisory/ROUND5_PRETRAINING_FACT_ALIGNMENT.md`）。
- [x] 控制分层、AcousticCondition 接口、speaker 路线、Phase 0–3、验证指标已写入。
- [ ] 各项代码/门/配置落地状态见 `TRAINING_PRE_TODO.md` §11；Phase 1–3 需真实数据/GPU，本轮不执行。
