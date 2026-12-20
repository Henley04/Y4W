# 训练数据格式契约与数据集转换（DATA_FORMAT）

> 适用版本：2026-12-19（与 `config/phone_map_ja.json`、`scripts/18_convert_align.py`、`scripts/19_build_unified.py`、`scripts/19b_download_gtsinger_ja.py`、`scripts/20_validate_unified.py`、`scripts/01_extract_features.py`、`scripts/13_data_contract_check.py` 同步）。所有新数据（GTSinger/JA、JVS、PJS、后续上传）必须先按本文转换，再进入训练。

## 0. 本地原始数据落地与统一转换（2026-12-19）

- ModelScope `syxppp` 名下 10 个训练相关数据集已全量下载到 `/workspace/datasets/<repo>/`（约 16 GB 压缩包；解压后约 22 GB 落在 `datasets/_extracted/<repo>/<zip名>/`，不纳入 git），逐仓库对比远端 blob 路径与本地文件，**全部 10 个仓库零缺失**（清单 `datasets/_download_manifest.jsonl`，不含密钥）。
- **GTSinger 日语部分**：从 ModelScope `AI-ModelScope/GTSinger` 拉取 `processed/Japanese/{metadata,phone_set,spker_set}.json` + 2000 条日语歌声 wav（3.34 GB，48 kHz/24-bit）到 `datasets/GTSinger/`（`scripts/19b_download_gtsinger_ja.py`，公开 resolve 接口，不写密钥）。其他语言、Paired Speech、TextGrid/MusicXML 未下载。
- 解压时修复了波音リツ zip 的非 UTF-8 文件名（cp437→shift_jis）；`datasets/_extracted/`、`datasets/GTSinger/`、`datasets/_converted/` 均在 `datasets/` 下不入库。
- **用户明确排除**：`ja-singing-phoneme-annotated`（46 条 YouTube 样张）自 2026-12-19 起**不计入**统一 manifest、时长与任何训练统计；`inventory.json.excluded_datasets` 留档，旧 align 目录已清理。

### 0.1 数据集清单、链接与统一转换状态（实测）

| 数据集（ModelScope） | 原始音频实测（wav / 时长） | 统一转换产物 | 训练角色 / 状态 |
| --- | --- | --- | --- |
| [kiritan_singing](https://www.modelscope.cn/datasets/syxppp/kiritan_singing) | 50 / 3.522 h | `lab`（秒制）+ `--midi` → **50 align**；标注 3.5185 h / 有声 0.9441 h | 15h 精标（alignment_level=4，1 歌手） |
| [namine-ritsu-singing-db](https://www.modelscope.cn/datasets/syxppp/namine-ritsu-singing-db)（5 包） | 380 / 25.847 h（含尾部静音；标注只到歌曲结束） | 100ns `lab` + `--midi` → **380 align**；标注 22.6048 h / 有声 15.1329 h | 精标主力（level=4，1 歌手）；`Ver2.0.2` 110 条同曲同长重复（6.478 h，`duplicate=1`）；Normal/Soft/V1 160 条同曲声库/移调变体（`is_augmentation=1`，共享 `track_id`）；2 首末尾 `pau` 超音频 0.4–0.5 s 已按音频时长裁切 |
| [oniku-kurumi-utagoe-db](https://www.modelscope.cn/datasets/syxppp/oniku-kurumi-utagoe-db) | 56 / 1.477 h | 100ns `lab` + `--midi` → **56 align**；标注 1.3135 h / 有声 1.0179 h | 15h 精标（level=4，1 歌手） |
| [PJS_corpus_ver1.1](https://www.modelscope.cn/datasets/syxppp/PJS_corpus_ver1.1) | 203 / 0.608 h（100 歌 + 100 朗读 + 3 背景） | `pjs-manual-labels-main` 手工 lab + `--midi` → **100 首歌声 align**；标注 0.4476 h / 有声 0.3166 h | 15h 精标（level=4）；自动 lab 的 1 个 `xx` 已映射 `SIL`；朗读/背景不进 SVS |
| [jsut-song](https://www.modelscope.cn/datasets/syxppp/jsut-song) | 27 / 0.414 h | HTS full-context `hts` → **26 align**；标注 0.3998 h / 有声 0.3315 h | 精标（level=3）；`045.wav` 无对应 `.lab`（1 首仅音频） |
| [ja-singing-phoneme-annotated](https://www.modelscope.cn/datasets/syxppp/ja-singing-phoneme-annotated) | 46 / 0.262 h | **已排除**（不生成 align、不进 manifest） | 按用户 2026-12-19 指令排除，不计入任何训练时长/统计 |
| [AI-ModelScope/GTSinger](https://www.modelscope.cn/datasets/AI-ModelScope/GTSinger)（仅 Japanese） | 2000 / 6.449 h（3.34 GB，48 kHz/24-bit） | `gtsinger-official`（日语 `processed/Japanese/metadata.json` + 2000 wav）→ **2000 align**；标注 6.4494 h / 有声 5.0700 h | 精标主力（level=4，`presegmented=1`，2 歌手 JA-Soprano-1/JA-Tenor-1，36 个 singer-song 组合）；`<SP>→PAU`、`<AP>→BR`、`ph` 去 `_ja` |
| [soulx-singer-jp-data](https://www.modelscope.cn/datasets/syxppp/soulx-singer-jp-data) | 1984 / 14.247 h（`ms` 1690=12.929 h；PJS 294=1.318 h） | `metadata_ms.json` 1690 条 → **1690 align**；标注 12.8272 h / 有声 8.1263 h | `ms` 歌唱（level=3，197 个视频源）；`metadata_ms` 为 `mora_metadata_ms_mora.json` 去尾部 `<SP>` 的前缀（1690/1690 逐项一致，1532 条余量已标 `<SP>`）；PJS 100 条与 PJS 仓库重复不重复计，`psm2/psp2` 未单独计；soulx 内 GTSinger 2832 JSON 仅注释参考（音频用上方 GTSinger 原仓） |
| [jvs_music_ver1](https://www.modelscope.cn/datasets/syxppp/jvs_music_ver1) | 400 / 4.003 h（200 独立 raw 内容 ≈ 2.286 h + 同曲 modified 副本） | **audio_only 清单 400 条**（无 align） | 无歌词/音素/音符标注，仅 Melodyne `.mpd` 工程（非公开文本格式），暂不可进 SVS；`alignment_level=0` |
| [jaCappella](https://www.modelscope.cn/datasets/syxppp/jaCappella) | 403 / 7.187 h（可用 5 分轨 ×50 曲 = 250 / 4.459 h；其余 mixture/percussion） | `*_SVS.musicxml` + 5 分轨 → **250 align**；标注 4.4589 h / 有声 3.3671 h | 精标（level=3）；每曲常数时间偏移（F0 音符匹配 50 曲 0.806–1.000，均值 0.952），全 250 分轨 F0 校验有声命中中位 0.972（min 0.777）；歌词→音素启发式（见 §4.2） |
| [jvnv](https://www.modelscope.cn/datasets/syxppp/jvnv) | 1615 / 3.944 h | **speech 清单 1615 条**（转录 + `nv_label` 路径） | 情感语音/非语言发声辅助，不进 SVS（`speech_only`） |

> 未下载/不用于训练：`ja-singing-voice-base`（89 GB，用户明确质量差不用）、`ja-singing-voice-score90plus`（26 GB，同上）、`jp-svs-artifacts`（工程产物）、`namine-ritsu-utau-tools`（UTAU 工具）。`voice-actor-stat-corpus` 仅音色/语音辅助。

### 0.2 训练音频可用总时长（转换后实测）

`python3 scripts/19_build_unified.py` 生成 `datasets/_converted/`：`manifest.jsonl`（SVS 可对齐）、`manifest_audio_only.jsonl`、`manifest_speech.jsonl`、`align/<source>/<id>.npz`、`inventory.json`、`singer_map.json`、`jacappella_offsets.json`。
`python3 scripts/20_validate_unified.py [--check-ja-parts-f0]` 对原始标注与转换结果逐条回放校验并写 `validation_report.json`（当前 **0 FAIL / 7 WARN**：1 处 Kiritan 重叠裁切、6 条 Namine 末端 PAU 超音频裁切；详见 §4.5）。

| 口径 | 条数 | 标注总时长 | 非静音/有声时长 | 说明 |
| --- | ---: | ---: | ---: | --- |
| 全部已转换 align（含重复/增强） | 4552 | 52.0196 h | 34.3064 h | `manifest.jsonl`；`svs_manifest_items_nondup=4442` |
| 精标/对齐（level≥3, 去 duplicate） | 4442 | 45.5417 h | 29.9614 h | 新增 GTSinger 2000 + jaCappella 250；含 Namine 同曲增强 |
| **精标/对齐（不含增强主版本）** | 4282 | 35.8928 h | **23.5186 h** | 主版本（Ver2 + Kiritan + Oniku + JSUT + PJS + SoulX ms + GTSinger JA + jaCappella） |
| 弱标注（level=2） | 0 | 0 | 0 | `ja-singing-phoneme-annotated` 已按要求**排除，不计入** |
| 未对齐/无标注歌声 | 400 | — | — | 4.0025 h 原始音频：仅 JVS-MuSiC（jaCappella 已转 level=3） |
| 语音辅助 | 1615 | — | — | JVNV 3.944 h（不进 SVS manifest） |

**口径结论**：本地统一转换后，**精标/强对齐有声歌声 29.96 h（含同曲变体增强）/ 23.52 h（独立主版本）**，标注总时长 45.54 h / 35.89 h；**可满足 15 h 路线且余量明显改善**（新增 GTSinger 5.07 h 有声与 jaCappella 3.37 h 有声）。歌手数：Kiritan/波音リツ/ONIKU/PJS/JSUT 各 1 + GTSinger JA 2（Soprano/Tenor）+ jaCappella 19 + SoulX ms 197 视频源（非严格歌手身份）。测试/验证仍必须按 `track_id`（同曲各版本共享）+ `singer_id` 分组，禁止随机按段切分。

## 1. 统一数据链路（四层）

```text
Layer 0 原始音频 + 标注源（GTSinger official metadata / STARS JSON / SoulX metadata / PJS 手工 lab / Kiritan·波音·ONIKU lab / JSUT HTS / jaCappella SVS MusicXML）
   │  scripts/19_build_unified.py（批量，产出 manifest.jsonl + align/）或
   │  scripts/18_convert_align.py（单条：--format gtsinger/gtsinger-official/stars/soulx/lab/hts/pjs-lab）
   ▼
Layer 1 align npz（对齐中间件；manifest 的 align_path 或 --align-cmd 输出）
   │  scripts/01b_build_manifest.py + scripts/01_extract_features.py（15h 加 --no-ssl）
   ▼
Layer 2 特征 npz + features/manifest.jsonl（训练直接消费；00b 可选 48k，第一版关闭）
   │  scripts/13_data_contract_check.py（必须 0 FAIL）
   ▼
Layer 3 训练样本（48000/15h 路线用 04；不读 ssl 字段）
```

## 2. Layer 0：统一音频清单（01b 输入 / 01 的 `--manifest`）

JSONL，每行：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `id` | str | 是 | 全局唯一（建议 `track_id` 或 `video_id`；分段后会派生 `item_xxxxx_sNNN`） |
| `audio_path` | str | 是 | 24 kHz 单声道 wav 最佳；44.1 kHz MP3 也可被 01 重采样（先分离人声更佳） |
| `track_id` | str | 是（生成特征时写入） | 曲目级去重/切分键；同曲多段共享 |
| `singer_id` | int | 是 | 连续/非连续整数均可（01d 会显式映射；不可混用歌手与上传频道名当 ID） |
| `source` | str | 推荐 | `gtsinger_ja` / `kiritan` / `namine_ritsu` / `oniku_kurumi` / `pjs` / `jvs_sing` 等 |
| `presegmented` | 0/1 | GTSinger 必填 | 1=音频已按乐句预切分（如 GTSinger），`01` 整段不切；也可用 CLI `--presegmented` |
| `duration_hours` | float | 推荐 | 曲目时长（小时） |
| `clean_solo` / `has_lyrics` / `has_score` / `separation_artifact` | 0/1 | 推荐 | 质量审计字段；`has_score=0` 的样本不可进 15h 精标 SVS |
| `alignment_level` | 0–4 | 推荐 | 0 纯音频 / 1 可信歌词无时标 / 2 自动听写 / 3 可信歌词+乐谱 / 4 人工精标 |
| `bucket` | str | 推荐 | `high_fast` / `high` / `mid` / `low`（用于评测分桶/采样） |

> 只有 `alignment_level≥3`（尤其 GTSinger/人工/高质量对齐）才能作为 **15h 精标**；`ja-singing-voice-*` 原始 YouTube 音频无歌词/音素/音高，`has_score=0`，不能直接进 SVS 训练（见 §4）。

## 3. Layer 1：align npz（`--align-cmd` 输出）

`01_extract_features.py` 对整曲调用一次 `--align-cmd '... --wav {wav} --out {out}'`，读取三个必需键：

| 键 | dtype/shape | 单位/契约 |
| --- | --- | --- |
| `phn_id` | int64 `[L]` | `config/phone_map_ja.json` 统一 ID：`0=PAD`（仅 padding）、`1=SIL`、`2=PAU`、`3=BR`、`4=CL`、`5=N`（拨音/ɴ）、`6..54` 普通音素（含 `dʲ/tʲ/ɸʲ`）。**新数据禁止 `phn_id==0 且 dur>0`** |
| `phn_dur` | float32 `[L]` | **50 Hz 帧数**（秒 × 50，可为小数）。`01` 的 `slice_align_by_time` 按 50Hz 帧切片，再 `×20` 写成最终 **ms**；不要在这里写 ms！ |
| `note_pitch` | float32 `[L]` | 逐音素 MIDI（与 `phn_id` 等长）；0 = 休止/无音高（`<SP>`/`pau`/`cl/q/ʔ`）；**`<AP>`/`br` 是呼吸音素 BR=3，pitch=0 但保留独立音素 ID**。由音符区间与音素区间**最大重叠**分配（多音 melisma 也正确） |
| `note_source` | str 标量 | 可选审计：`score`（谱面/标注）/`f0_pseudo`（PJS 从音频 F0 估计）/`none` |

**不能截断到前 5.12s / 不能在音素中间切**：align 必须返回整曲或该预切分原段。`01` 现在支持两种模式：① 预切分音频（GTSinger 等，manifest `presegmented: 1` 或 `--presegmented`）整段不切；② 整曲按标注 `pau/sil` 静音段切成完整乐句，绝不在非静音音素中间切。每段按真实时长落盘（变长 npz），`collate` 只在 batch 内补齐到最长段，不再固定截断 `max_frames`。允许 `phn_dur` 小数以保留 1 ms 级边界（200Hz=5ms 帧）。

### 3.1 统一音素词表

- `config/phone_map_ja.json`：`reserved_ids` 0–5；普通 IPA 音素占 6–54（45 个基础 + `dʲ=52/tʲ=53/ɸʲ=54`）；`aliases` 覆盖 PJS/私仓罗马字（`g→ɡ, r→ɾ, y→j, sh→ɕ, ch→tɕ, my→mʲ, ky→kʲ, dy→dʲ, ty→tʲ, fy→ɸʲ, f→ɸ, u→ɯ` 等）、`<SP>/pau→PAU(2)`、`<AP>/AP/br/BD→BR(3 呼吸)`、`Edge/GlottalStop→CL(4)`、`xx→SIL(1)`；另补 GTSinger 无声化/长辅音别名（`i̥→i`、`ɯ̥→ɯ`、`ɨ̥→ɨ`、`pː→p`、`ɴː→N`、`ɰ̃→N`）与 Namine 大写无声化元音（`A/E/I/U/O→a/e/i/ɯ/o`）。
- 最大 ID=54 < `data.n_phonemes=64`（无需扩表）；未知符号会**硬报错**，禁止静默分配漂移 ID。
- 旧 `phone_map.csv`（ARPAbet→IPA）只做来源说明；新转换一律经 `config/phone_map_ja.json`，保证跨数据集同一音素同一 ID。
- **歌词/文本与音素标注冲突规则（2026-12-19 用户要求）**：一律**以音素标注为准**（`ph`/`phoneme`/`.lab`/HTS 音素字段），歌词/文本仅作参考。演唱读错、连读、长音、促音、无声化等以音素标注为准（如 GTSinger `txt` 词级与 `ph` 音素级数量不同属正常，不得用歌词反推/改写音素）。校验脚本 `20_validate_unified.py` 只用音素做真值回放。

## 4. 转换器实现、来源决策与数据限制（2026-12-19 实测）

### 4.1 来源决策（2026-12-19 更新）
- **15h 精标/强对齐训练用**：私仓 `kiritan_singing`、`namine-ritsu-singing-db`、`oniku-kurumi-utagoe-db`，`PJS` 手工标注歌声，`JSUT-song`，`soulx-singer-jp-data/ms`（1690 条），**GTSinger Japanese 原仓 2000 条**，**jaCappella 250 分轨**；合计见 §0.2。
- **波音リツ变体**：Normal / Soft / V1 作为同曲声库/移调**数据增强**（`is_augmentation=1`，与主版本共享 `track_id`，切分不得跨集）；`Ver2.0.2` 与 `Ver2` 同曲同长（110 条，6.478 h）标 `duplicate=1`，统计与训练按需排除。
- **已排除**：`ja-singing-phoneme-annotated`（用户 2026-12-19 明确不能算，已从 manifest/时长/统计移除）；`ja-singing-voice-base` / `score90plus`（质量差不用）、`jp-svs-artifacts`（工程产物）、`jvnv`（情感语音，仅 speech manifest）、`jvs_music_ver1`（无标注，仅 audio-only 清单）。
- **GTSinger Japanese**：`AI-ModelScope/GTSinger` 的 `processed/Japanese/metadata.json` 2000 条 + 对应 wav（6.45 h 原始 / 5.07 h 非静音；2 歌手 `JA-Soprano-1`/`JA-Tenor-1`，36 个 singer-song 组合）；`<SP>→PAU(2)`、`<AP>→BR(3)`、`ph` 去 `_ja` 后缀、`ep_pitches` 为音高；`presegmented=1`（官方段不再切）。
- **jaCappella**：50 曲 × 5 分轨（lead_vocal/soprano/alto/tenor/bass，250 wav / 4.459 h）有 `*_SVS.musicxml` 乐谱 + SVS 改写日语歌词；**实测并非无标注**——乐谱是固定 tempo 符号谱，音频开头含每曲不同的恒定前导静音，用 lead_vocal F0 与乐谱音高中点搜索得到每曲常数偏移（50 曲匹配率 0.806–1.000 均值 0.952），转换后 250 分轨 F0 命中中位 0.972（见 §4.5）。已转 level=3；mixture / vocal_percussion（仅打击/无歌词）不计。

### 4.2 转换器实现（已取代“待写专用转换器”）
核心在 `svs/data/align_convert.py`，命令行 `scripts/18_convert_align.py`，批量统一 `scripts/19_build_unified.py`；输出统一为
`phn_id int64[L]` / `phn_dur float32[L]`（**50Hz 帧**，可小数）/ `note_pitch float32[L]`（MIDI，休止=0）/ `note_source`。

- **统一 lab 解析 `parse_lab`**：自动识别时间制（末值 >1e4 视为 100ns tick ÷1e7，否则秒制；也可 `--time-scale 100ns|sec`）。`--format lab` 配 `--midi` 读取 MIDI 音高；`pjs-lab` 兼容扩展为同一路径（有 `--midi` / 同目录 `.mid` 时优先 MIDI，其次 `--pitch-from-f0` / `--allow-zero-pitch`）。`lab_to_arrays` 额外做两处安全裁切：超过音频时长的末端标注截到 `dur_sec`（Namine 2 首末尾 `pau` 超 0.4–0.5 s）；相邻音素重叠时裁切到前一音素结束（Kiritan 06 一处起点笔误，避免后续累计漂移）。
- **MIDI 音高 `midi_note_intervals`**：依赖 `mido`，按 tempo map 换算绝对秒；逐音素与音符区间**最大重叠**（无重叠取最近音符）；SIL/PAU/BR/CL 强制 0。
- **HTS full-context（JSUT-song）**：`--format hts`，行首两列为 100ns 起止，第三列 `type@prev2^prev-current+next` 取 `-current+`，`/F:` 第一个整数为 MIDI 音高。
- **SoulX metadata（ms / 其它）**：沿用 `--format soulx`（phoneme token 拆分 + `ph_weight` 加权时长 + note_pitch）。`metadata_ms.json` 是 `mora_metadata_ms_mora.json` 真源去掉尾部 `<SP>` 的前缀（1690/1690 逐项一致；1532 条余量被 mora 真源标为 `<SP>`，故尾部音频未纳入、训练忽略，不是错位）。
- **GTSinger Japanese**：`gtsinger-official` 读取 `processed/Japanese/metadata.json` 单条（`ph/ph_durs/ep_pitches`），`ph` 去 `_ja` 后缀、`<SP>→PAU(2)`、`<AP>→BR(3)`、休止 pitch=0；`19_build_unified.py` 对 2000 条逐条写出 `align/gtsinger_ja/gtsinger_ja_XXXX.npz`，`presegmented=1`，`track_id=gtsinger|singer|song`（同曲多技巧/Control 组不跨切分）。
- **jaCappella（`svs/data/jacappella_convert.py`）**：
  - `parse_musicxml` 读取 `*_SVS.musicxml`（歌词已改写为 SVS 发音；**tempo 必须用 `sound/@tempo` 四分音符 BPM，不能被 6/8 曲的 `per-minute` 八分音符数覆盖**——修复过 aogebatoutoshi 2× 时长错误）；
  - `estimate_score_offset`：lead_vocal 用 pyworld F0 → 音符中点与乐谱 MIDI 音高 ±1 半音命中率，0–9 s 搜索后 5 ms 细化，得到每曲常数偏移；缓存 `_converted/jacappella_offsets.json`；
  - `build_part_arrays`：`*_SVS.musicxml` 歌词→mora→音素（假名→音素规范表来自 SoulX ms 实标注统计：じ=dʑi、を=o、ん=ɴ→N、っ=cl 等；非词汇 scat `AH/TUM/LA...` 按罗马字近似）；多 mora 音符按 mora 等分、mora 内辅音/元音按比例拆分；melisma/连音重复上一元音；休止/间隙/首尾静音用 `PAU` 补齐使 `sum(phn_dur)=音频时长`；每个音素写对应音符 MIDI 音高（休止/事件=0）。
- **词表扩展 `config/phone_map_ja.json`**（`n_phonemes_required=55`，与 `n_phonemes=64` 兼容）：
  - 新增 IPA 音素：`dʲ=52`、`tʲ=53`、`ɸʲ=54`；别名 `dy→dʲ`、`ty→tʲ`、`fy→ɸʲ`（波音リツ/ONIKU 的でゃ/てゃ/ふゃ行）；
  - `Edge → CL(4)`、`GlottalStop → CL(4)`（喉切/声门闭锁）；
  - `xx → SIL(1)`（PJS 自动 lab 的 1 个未知占位；PJS 精标训练改用 `pjs-manual-labels-main` 手工标注，不含 `xx`）。
  - 原有 `A/E/I/U/O → a/e/i/ɯ/o`（Namine 无声化大写）保留。
- **统一 manifest 字段（`19_build_unified.py` 产出）**：`id, audio_path, track_id, singer_id, source, presegmented, duration_hours/seconds, clean_solo, has_lyrics, has_score, separation_artifact, alignment_level, bucket, phoneme_aligned, align_path, label_path, note_source, is_augmentation, duplicate, label_sec, voiced_sec`；另含溯源字段 `midi_path`（lab 源）、`label_entry/technique/group`（GTSinger）、`annotation_confidence/offset_sec/score_notes`（jaCappella）。`scripts/01_extract_features.py` 支持 manifest 内 `align_path` 直接消费（无需再传 `--align-cmd`）。

### 4.3 暂不能直接转 SVS align 的数据（不伪造对齐）
- **JVS-MuSiC（`jvs_music_ver1`）**：400 wav 只有音频与 Melodyne `.mpd` 工程（GNB 私有二进制压缩格式，无公开 phoneme/lyric/score 标注）；4.003 h（200 条 raw 独立内容 ≈ 2.286 h）。当前只进 audio-only 清单（`alignment_level=0`, `phoneme_aligned=0`），仅可作音色/无标注歌唱储备。
- **JVNV**：1615 wav / 3.944 h 为带情感朗读语音（4 说话人）；转录与 `nv_label` 已写入 `manifest_speech.jsonl`，不进入 SVS manifest。
- **ja-singing-phoneme-annotated**：已按用户指令排除（不进任何清单/统计）。
- **soulx 内 GTSinger 标注副本**：`annotations/gtsinger` 2832 JSON 仍保留作注释参考；训练音频使用 `AI-ModelScope/GTSinger` 原始日语部分（见 §4.1/§4.2）。

### 4.4 切分策略（已实现，与 §3 一致）
- GTSinger 原生段 `presegmented: 1` 整段不切；Kiritan/波音リツ/ONIKU/PJS/JSUT/SoulX ms/jaCappella 按 `01.phrase_segments_from_align` 只在 `pau/sil` 静音段内切乐句（长静音中间丢弃、仅留 `edge_silence_sec=0.3s`；不切入非静音音素；`segment_sec=20s` 合并上限；单段超长优先在静音切、再退音素边界）。
- 歌手：Kiritan/波音リツ/ONIKU/PJS/JSUT 各 1；GTSinger JA `JA-Soprano-1`、`JA-Tenor-1`；jaCappella meta 中 19 个 singer_id；SoulX ms 197 个视频源（非严格歌手身份）。训练/验证必须按 `singer_id` + `track_id` 分组，禁止随机段切分。

### 4.5 脚本化准确性校验（`scripts/20_validate_unified.py`，2026-12-19 实跑）
`python3 scripts/20_validate_unified.py [--check-ja-parts-f0]` 对 4552 条 manifest 逐条做**独立原始标注回放**（不调用转换函数）：
- 通用：id 唯一/路径存在/字段齐全/无 `ja_singing_phoneme`；align 契约（ID 范围、非正时长、NaN、休止音高=0、音高范围）；总时长 vs 音频；标注结束后的尾部是否真静音（超过 0.5 s 时抽样峰值，>0.03 判越界；soulx ms 仅当 mora 真源确认余量 `<SP>` 时接受）。
- lab 源：独立解析 lab 时间/音素/重叠/间隙，逐条重算 phn_id/50Hz 时长/MIDI 最大重叠音高并与 align 对比；Kiritan 1 处原始重叠裁切、Namine 6 条（2 首×3 版本）末端 `pau` 超音频 0.4–0.5 s 裁切 → 已修并留 WARN。
- HTS/GTSinger/SoulX ms：分别按原始 HTS 行、`processed/Japanese/metadata.json`（ph/ph_durs/ep_pitches）、`metadata_ms.json` 回放；SoulX 额外核对 `metadata_ms` 与 `mora_metadata_ms_mora` 1690/1690 前缀一致、1532 条尾部 `<SP>` 余量一致。
- jaCappella：250 分轨对应 50 曲 × 5 声部完整性、MusicXML 音符数/偏移缓存/置信度一致、首末有声位置 vs 乐谱+offset、`sum(phn_dur)=音频时长`；`--check-ja-parts-f0` 并行验 250 分轨 F0：有声命中 min **0.777** / 中位 **0.972**（覆盖中位 0.9695），0 条 <0.75。
- **歌词 vs 音素冲突规则**：**音素始终为准**。GTSinger 的 `txt` 是词级歌词、`ph` 是音素级真值，2000/2000 条目二者 token 数本来就不同（读错/连读/长音以 `ph` 为准，不把 `txt` 当约束）；SoulX ms 同样以 `phoneme` 为准；转换与校验都只用 ph 做真值。
- 结果：**0 FAIL / 7 WARN**（`raw.overlap_repaired`×1、`raw.overrun_clipped`×6）；inventory 计数/小时与 manifest 重算一致；报告 `datasets/_converted/validation_report.json`。

## 5. 转换命令（可直接作为 01 的 `--align-cmd`）

```bash
# 0) 新数据集转换自检
python3 scripts/18_convert_align.py --self-test

# 0) GTSinger 原始 processed/Japanese/metadata.json 单条（预切分段，推荐）
python3 scripts/18_convert_align.py --format gtsinger-official \
  --metadata processed/Japanese/metadata.json --entry "Japanese#JA-Soprano-1#Breathy#...#0000" \
  --wav /path/audio/0000.wav --out /tmp/align/0000.npz

# 1) GTSinger 词级 JSON（绝对时间 + note_start/end）
python3 scripts/18_convert_align.py --format gtsinger \
  --label annotations/gtsinger/JA-Soprano-1/Vibrato/voyage/Vibrato_Group/0000.json \
  --wav /path/audio/0000.wav --out /tmp/align/0000.npz

# 2) 音素标注集/STARS（相对时间；--time-base auto 自动识别）
python3 scripts/18_convert_align.py --format stars \
  --label /path/label/utt.json --wav /path/audio/utt.wav --out /tmp/align/utt.npz

# 3) SoulX metadata（整曲 entry；可按 entry 生成 align 供 01 模板调用）
python3 scripts/18_convert_align.py --format soulx \
  --metadata metadata_mora_main.json --entry ja_JA-Soprano-1_00099df0_0000 \
  --out /tmp/align/entry.npz

# 4) PJS lab（无音高；F0 伪音高需 wav，或显式允许 0 音高仅作辅助）
python3 scripts/18_convert_align.py --format pjs-lab \
  --lab annotations/pjs/lab/pjs001.lab --wav /path/pjs001.wav \
  --pitch-from-f0 --out /tmp/align/pjs001.npz

# 5) 私仓 lab（自动识别秒制 Kiritan / 100ns 波音リツ·ONIKU/PJS；优先同目录 .mid 或 --midi）
python3 scripts/18_convert_align.py --format lab \
  --lab /path/mono_label/33.lab --midi /path/midi_label/33.mid \
  --wav /path/wav/33.wav --out /tmp/align/kiritan_33.npz

# 6) JSUT-song HTS full-context label
python3 scripts/18_convert_align.py --format hts \
  --label /path/jsut-song_label/todai_child/003.lab --wav /path/003.wav \
  --out /tmp/align/jsut_003.npz

# 7) 批量：全部本地数据集 -> 统一 manifest + align npz + inventory（§0.2）
python3 scripts/19b_download_gtsinger_ja.py   # 首次：拉 GTSinger Japanese 2000 wav + metadata（3.34GB）
python3 scripts/19_build_unified.py --datasets datasets --out datasets/_converted
python3 scripts/20_validate_unified.py --check-ja-parts-f0
```

接到 01（15h lyric-only 必须加 `--no-ssl`）：统一 manifest 已带 `align_path` 时可直接消费，不再需要逐数据集拼 `--align-cmd`：

```bash
python3 scripts/01_extract_features.py --config 15h \
  --manifest datasets/_converted/manifest.jsonl --no-ssl \
  --out features_15h
python3 scripts/13_data_contract_check.py --config 15h \
  --manifest features_15h/manifest.jsonl --out data_contract.json
```

（按来源/精标筛选时先过滤 manifest：`alignment_level>=3 and phoneme_aligned==1 and duplicate==0`；需要 Namine 增强时保留 `is_augmentation=1`。）若用旧式逐条外部命令，仍可传：
`--align-cmd "python3 scripts/18_convert_align.py --format stars --label /path/label.json --wav {wav} --out {out}"`。

> `--no-ssl`：15h 路线不提取/不写 `ssl_units/ssl_pooled`（`train.use_entry_adv=false` 也不读）；`base` 800h/双入口路线仍用 `--ssl-cmd`。

## 6. Layer 2：特征 npz + manifest（01 输出，训练直接消费）

特征 npz 关键字段（与 `13_data_contract_check.py` 一致）：

- `acoustic [80,T200]`：80 维 log-mel(dB)，200Hz；padding 用 `vae_mean`（中性）。
- `f0/voicing [T200]`；`mel [80,T200]`（log-mel 审计/参考）；`mcep [40,T200]`/`bap [3,T200]`（仅控制反演/审计）。
- `phn_id [L200]`、`phn_dur [L200]`（**ms**，`dur_unit="ms"`）、`note_pitch [L200]`；`sum(round(ms→200Hz))` 与 `valid_len` 误差 ≤1 帧。
- `boundary [T200]`（0–1）；`wav [T200*120]`（24k）；`ref_mel [80,16]`；`reference_is_target` 标量；`controls [6,256]`/`controls_raw`/`f0_baseline`/`bap_voiced_mean`/`vib_residual_cents`；`start_sample/seg_samples`；`spk_id`。
- `valid_len`=200Hz 有效帧数；`track_id/singer_id/bucket/seg_duration_hours/feature_path` 写入 manifest。

硬性校验：`13_data_contract_check.py` 必须 exit 0（词表无 `phn_id==0&dur>0`、无越界、dur_unit=ms、帧对齐、幅度/削波、八度门、切分互斥）。

## 7. 新数据接入 Checklist

- [ ] 判断角色：SVS 精标 / 原始歌声待标注 / 语音（音色或语音辅助）；语音数据禁止进 SVS manifest。
- [ ] 歌手 ID 用稳定整数映射（不直接用频道名/路径 hash 碰撞）；同曲多段共享 `track_id`。
- [ ] 音频：24k mono 优先；若用 MP3/44.1k 双声道，先分离人声并检查削波/静音。
- [ ] 对齐 JSON 检查：时间单位秒；`ph_start/ph_end` 相对/绝对由转换器自动识别；音符边界与音素边界匹配；多音 melisma 按区间重叠分配。
- [ ] 转换后跑 `18_convert_align.py --self-test`、`19_build_unified.py` 与 `20_validate_unified.py [--check-ja-parts-f0]`（必须 `ok=true / 0 FAIL`），再跑 `13_data_contract_check.py`；检查 `<SP>/<AP>/q/cl/ɴ` 映射；未知音素加 `config/phone_map_ja.json` 并重新生成映射（**禁止就地漂移 ID**）。
- [ ] 歌词与音素冲突时以音素标注为准；报告中歌词-音素 token 数不同只作统计，不改写音素。
- [ ] 转换器/格式变更后同步更新本文与 `TRAINING_PRE_TODO.md`，并提交。
