"""阶段脚本公共参数与构建逻辑。"""
from __future__ import annotations

import argparse
import os
import sys

# 保证从任意 cwd 执行 scripts/*.py 时都能导入 svs 包
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from svs.config import load_config, resolve_config_path, validate_config_contract
from svs.data.dataset import SVSDataset, collate
from svs.models.svs_system import SVSSystem
from svs.utils.io import load_ckpt, set_seed


class LengthBucketSampler(Sampler):
    """按 valid_len 分桶：相近长度进同一 batch，减少 padding 占比与 RF 泄漏。"""

    def __init__(self, dataset, batch_size, seed=0, drop_last=False, lengths_meta=None,
                 max_valid_frames=None):
        self.ds, self.bs = dataset, int(batch_size)
        self.seed, self.drop_last = int(seed), bool(drop_last)
        self.max_valid_frames = (int(max_valid_frames)
                                 if max_valid_frames not in (None, 0, "0", "") else None)
        self.lengths = []
        # 审查 P2-4：旧实现逐项 dataset[i]（真实数据是完整 np.load + 增广），800h
        # 启动开销大。优先读 manifest 元数据 valid_len（01 已落），无元数据才回退
        # dataset[i]；回退时用无增广视图，避免把训练期随机扰动带进分桶长度。
        # 第八轮 F7：val 切分后 train_dataset 是 Subset（无 .items），若只认
        # dataset.items 会回退逐项 np.load。build 显式传入按 train_ids 映射好的
        # 元数据（lengths_meta），恢复「只读 JSONL、不 np.load」承诺。
        items = lengths_meta if lengths_meta is not None else getattr(dataset, "items", None)
        for i in range(len(dataset)):
            v = None
            if items is not None and i < len(items):
                meta = items[i] if isinstance(items[i], dict) else {}
                v = meta.get("valid_len")
            if v is None:
                src = dataset.clone_without_augment() if hasattr(dataset, "clone_without_augment") else dataset
                it = src[i]
                v = it.get("valid_len")
                if v is None:
                    v = np.asarray(it["f0"]).shape[-1]
            self.lengths.append((i, int(np.asarray(v).reshape(-1)[0])))
        self.epoch = 0

    def __iter__(self):
        # PyTorch 2.x 的 _MultiProcessingDataLoaderIter 在初始化时会对 batch_sampler
        # 调用两次 iter()（__init__ 一次、_reset 一次）而只消费第二个生成器。
        # 旧实现在 __iter__ 入口就自增 self.epoch，导致 num_workers>0 的每轮实际
        # 用的是 epoch+1 的洗牌结果，与 num_workers=0 顺序不一致（探针可复现）。
        # 改为生成器内计算种子、整轮耗尽时才自增 epoch：同一 epoch 重复 iter 幂等。
        rng_seed = self.seed + self.epoch

        def _gen():
            rng = np.random.RandomState(rng_seed)
            ids = list(self.lengths)
            rng.shuffle(ids)
            ids.sort(key=lambda x: x[1])
            batches = []
            if self.max_valid_frames is None:
                for s in range(0, len(ids), self.bs):
                    chunk = ids[s:s + self.bs]
                    if self.drop_last and len(chunk) < self.bs:
                        break
                    batches.append([i for i, _ in chunk])
            else:
                batches = self._budget_batches(ids)
            rng.shuffle(batches)
            for b in batches:
                yield b
            self.epoch += 1

        return _gen()

    def _budget_batches(self, pairs):
        """按有效帧预算贪心组批（pairs: [(id, length)]，已按长度升序）。

        drop_last 在预算模式下只丢弃最后一个不足 batch_size 的尾批（与常规语义一致）；
        预算导致的中间小批是预期的变长 batch，保留。
        """
        batches, cur, cur_frames = [], [], 0
        for i, ln in pairs:
            if cur and (len(cur) >= self.bs or
                        (cur_frames + ln > self.max_valid_frames)):
                batches.append([j for j, _ in cur])
                cur, cur_frames = [], 0
            cur.append((i, ln))
            cur_frames += ln
        if cur:
            batches.append([j for j, _ in cur])
        if self.drop_last and batches and len(batches[-1]) < self.bs:
            batches.pop()
        return batches

    def _budget_batch_count(self):
        lens = sorted(ln for _, ln in self.lengths)
        pairs = [(i, ln) for i, ln in enumerate(lens)]
        return len(self._budget_batches(pairs))

    def __len__(self):
        if self.max_valid_frames is not None:
            return self._budget_batch_count()
        if self.drop_last:
            return len(self.lengths) // self.bs
        return (len(self.lengths) + self.bs - 1) // self.bs


def add_common_args(parser: argparse.ArgumentParser, desc: str):
    parser.add_argument("--config", default="base", help="配置名或 yaml 路径")
    parser.add_argument("--synthetic", action="store_true", help="使用内存合成数据（无需真实音频）")
    parser.add_argument("--manifest", default=None, help="特征 manifest JSONL（每条含 feature_path）")
    parser.add_argument("--n-items", type=int, default=32, help="synthetic 模式样本数")
    parser.add_argument("--out", default=None, help="输出目录")
    parser.add_argument("--steps", type=int, default=None, help="覆盖 train.max_steps")
    parser.add_argument("--seed", type=int, default=None, help="覆盖 train.seed")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ckpt", default=None, help="加载已有 checkpoint")
    parser.add_argument("--init-backbone-from", default=None,
                        help="S0 主干热启动（仅 speaker.route=pretrained_external）：从旧 legacy "
                             "checkpoint 只加载非音色主干权重，跳过并重新初始化音色条件链路"
                             "（spk_encoder/identity_bridge/domain_adapter/decoder.spk_proj/"
                             "decoder.low_blocks.*.film.*/decoder.timbre.*）；不恢复 optimizer/step")
    parser.add_argument("--spk-ckpt", default=None,
                        help="§2 音色编码器顺序依赖：01d_train_speaker.py 产出的 speaker_encoder.pt。"
                             "声学训练(02/04)须先 01d 预训练再经此加载后冻结/低LR，"
                             "不得与主干从零联合训练（否则损害 zero-shot）")
    parser.add_argument("--stats", default=None,
                        help="01_extract_features.py 产出的 stats.json（mcep/bap/controls 目标域统计量；"
                             "VAE logmsp 统计量在 config/vae_stats.json，不由此注入）")
    parser.add_argument("--allow-random-spk", action="store_true",
                        help="第七轮 Q6：真实数据上 spk_mode=frozen/low_lr 但未提供可验证的 "
                             "01d --spk-ckpt 或含 spk 权重的完整 --ckpt 时，默认致命错误防止"
                             "随机音色编码器被静默冻结并写入 ckpt。仅当明确接受随机音色时开启")
    parser.add_argument("--overrides", nargs="*", default=[], help="key=value 覆盖配置")
    parser.set_defaults(desc=desc)
    return parser


class _CfgCollate:
    """可序列化的 collate 包装：cfg 作为实例属性。

    DataLoader num_workers>0 时 collate_fn 会被 pickle 传给 worker 进程，
    闭包 lambda 不可 pickle（Windows/Python 3.14 直接报错），故用模块级类。
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, batch):
        return collate(batch, self.cfg)


def _canonical_parent_id(item) -> str:
    """增强样本父曲目 ID（source_track_id / augmentation_parent_id），无则空串。"""
    if not isinstance(item, dict):
        return ""
    v = item.get("source_track_id") or item.get("augmentation_parent_id")
    return str(v).strip() if v not in (None, "") else ""


def _canonical_track_key(item, idx=0) -> str:
    """规范曲目键：增强派生样本优先继承父曲目 ID，而非它自己的派生 track_id。

    真实增强样本形如 ``track_id=t1_speed_110, source_track_id=t1``；若按
    track_id 分组会与父样本 t1 分到不同组（审查指出的真实漏洞）。
    """
    if not isinstance(item, dict):
        return f"__synth_{idx}"
    parent = _canonical_parent_id(item)
    if parent:
        return parent
    track = str(item.get("track_id", "") or "").strip()
    if track:
        return track
    raw_id = str(item.get("id", "") or "").strip()
    if not raw_id:
        fp = str(item.get("feature_path", "") or "")
        raw_id = os.path.basename(fp).rsplit(".", 1)[0] if fp else ""
    if raw_id:
        import re
        song = re.sub(r"_s\d+$", "", raw_id)
        if song:
            return song
    return f"__synth_{idx}"


def _item_source(item, items=None, _seen=None):
    """第五轮 8.1：从 manifest item 推断数据集来源（与 audit.infer_source 同口径）。
    用于 source 切分模式（整来源留出，检测数据集风格泄漏）。
    增强样本缺来源字段时经 source_track_id 向父样本追溯。
    """
    if not isinstance(item, dict):
        return "unknown"
    for k in ("source", "corpus", "dataset", "dataset_name"):
        if item.get(k) not in (None, ""):
            return str(item[k])
    text = " ".join(str(item.get(k, "") or "") for k in
                    ("audio_path", "track_id", "id", "feature_path")).lower()
    for token, name in (("gtsinger", "gtsinger_ja"), ("namine", "namine"),
                        ("jacappella", "jacappella"), ("pjs_corpus", "pjs_corpus"),
                        ("pjs", "pjs_corpus"), ("oniku", "oniku"), ("kiritan", "kiritan"),
                        ("jsut", "jsut_song"), ("jvs_music", "jvs_music"),
                        ("jvnv", "jvnv"), ("soulx", "soulx_singer_jp")):
        if token in text:
            return name
    parent = _canonical_parent_id(item)
    if parent and items:
        seen = set() if _seen is None else _seen
        if parent not in seen:
            seen.add(parent)
            for jt in items:
                if jt is item or not isinstance(jt, dict):
                    continue
                jid = str(jt.get("track_id") or jt.get("id") or "")
                if jid == parent:
                    src = _item_source(jt, items=None, _seen=seen)
                    if src != "unknown":
                        return src
    return "unknown"


def audit_source_split(items):
    """统计 source 切分下 unknown 来源比例，供 warning / strict fatal 门使用。"""
    items = list(items or [])
    total = len(items)
    unknown = sum(1 for it in items if _item_source(it, items=items) == "unknown")
    return {"total": total, "unknown": unknown,
            "unknown_ratio": (float(unknown) / total) if total else 0.0}


def assert_augmentation_split(items, train_ids=None, val_ids=None):
    """第五轮 8.2 + 审查整改：增强样本必须继承原始 track 的 split，不得跨切分泄漏。

    校验：
      1) 增强样本 ``split`` 必须与父样本（或显式 ``source_split``）一致；
      2) 含 ``source_track_id``/``augmentation_parent_id`` 且 track_id 与父不同的真实
         派生样本，规范分组键（父曲目）必须与父样本同组；
      3) 父样本不在 manifest 且无显式 ``source_split`` → 违规（不得静默放过）；
      4) 若提供 train_ids/val_ids，规范曲目组不得跨 train/val 两侧。
    返回违规列表（空=合规）。
    """
    violations = []
    if not items:
        return violations
    n = len(items)
    # 基础曲目索引：track_id / id -> 首次出现下标
    by_track = {}
    for j, jt in enumerate(items):
        if not isinstance(jt, dict):
            continue
        for key in ("track_id", "id"):
            v = jt.get(key)
            if v not in (None, ""):
                by_track.setdefault(str(v), j)

    split_of = {}   # parent/source id -> 期望 split（用于同一来源多派生一致性）
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        parent_id = _canonical_parent_id(it)
        own_id = str(it.get("track_id") or it.get("id") or "")
        is_derived = bool(parent_id) and parent_id != own_id
        sp = it.get("split")
        source_split = it.get("source_split")
        if is_derived:
            pj = by_track.get(parent_id)
            has_parent = pj is not None and pj != i
            if not has_parent and source_split in (None, ""):
                violations.append({
                    "idx": i, "source_track_id": parent_id,
                    "reason": "augmented sample parent not found in manifest and no source_split"})
            if has_parent:
                # 真实增强样本 track_id 不同也必须与父样本同规范组
                ik = _group_key(it, i, split_mode="track", items=items)
                pk = _group_key(items[pj], pj, split_mode="track", items=items)
                if ik != pk:
                    violations.append({
                        "idx": i, "parent_idx": pj, "source_track_id": parent_id,
                        "reason": "augmented sample group key differs from parent"})
            exp_split = (items[pj].get("split") if has_parent else None)
            if exp_split in (None, ""):
                exp_split = source_split
            if sp not in (None, "") and exp_split not in (None, "") \
                    and str(sp) != str(exp_split):
                violations.append({
                    "idx": i, "source_track_id": parent_id,
                    "split": str(sp), "expected": str(exp_split),
                    "reason": "augmented sample split differs from source track"})
        # 显式 split 字段一致性（同一父/来源下所有派生样本必须同 split）
        if parent_id and sp not in (None, ""):
            prev = split_of.setdefault(parent_id, str(sp))
            if prev != str(sp):
                violations.append({
                    "idx": i, "source_track_id": parent_id,
                    "split": str(sp), "expected": prev,
                    "reason": "augmented sample split differs from source track"})
    # 组级 train/val 不互串（仅当调用方传入下标集合）
    if train_ids is not None and val_ids is not None:
        tr_groups = {}
        va_groups = {}
        for i in train_ids:
            if 0 <= int(i) < n:
                tr_groups.setdefault(_group_key(items[int(i)], int(i), "track", items), []).append(int(i))
        for i in val_ids:
            if 0 <= int(i) < n:
                va_groups.setdefault(_group_key(items[int(i)], int(i), "track", items), []).append(int(i))
        for k in sorted(set(tr_groups) & set(va_groups), key=str):
            violations.append({
                "reason": "train/val share canonical track group",
                "group": list(k) if isinstance(k, tuple) else k,
                "train_idx": tr_groups[k][:5], "val_idx": va_groups[k][:5]})
    return violations


def _group_key(item, idx, split_mode="track", items=None):
    """审查 P0-2：数据分组键，保证同一首歌/同一歌手不跨训练/验证两侧。

    真实 manifest item 有 ``singer_id`` 与 ``id``（如 ``item_00000_s000``），
    同一首歌的相邻分段共享 ``item_00000`` 前缀。
      - split_mode="track"（默认）：组键 (singer_id, 规范曲目 id)。规范曲目 id
        优先取 source_track_id/augmentation_parent_id（增强派生继承父曲目），
        其次 track_id，最后去掉 _sNNN 分段后缀按曲目分组。防同曲分段泄漏，
        但同歌手不同歌可分属 train/val（内部早停偏乐观）。
      - split_mode="singer"：组键仅 singer_id，实现歌手级留出（未见面歌手验证，
        第七轮审查 Q11）。同一歌手的所有曲目同侧。
      - split_mode="source"：整数据集来源留出（域审计用，不替代主验证集）；
        unknown 来源按曲目拆开避免全部聚成一组，且 build 会告警/strict 硬失败。
    合成数据无曲目概念：track 模式每段独立成组；singer 模式若无 singer_id
    则退回每段独立（避免 smoke 无法切分）。
    """
    singer = str(item.get("singer_id", "")) if isinstance(item, dict) else ""
    if split_mode == "singer":
        if singer:
            return (singer,)
        parent = _canonical_parent_id(item)
        return (parent,) if parent else (f"__synth_{idx}",)
    # 第五轮 8.1：source 模式=整数据集来源留出，检测数据集风格泄漏。
    # 同一来源的所有歌手/曲目同侧；增强派生样本用其 source_track_id 继承来源。
    if split_mode == "source":
        src = _item_source(item, items=items)
        if src == "unknown":
            # unknown 不聚成单一巨组（否则验证集为空/全部同侧），但 build 会告警或 strict 失败。
            return ("__unknown_source__", _canonical_track_key(item, idx))
        return (src,)
    # 2026-12-17：优先使用 manifest 的 track_id（同一首歌的各技巧/控制分组共享该键，
    # 如 GTSinger 的 "JA-Soprano-1|明日への手紙"）。审查整改：增强派生样本以
    # source_track_id/augmentation_parent_id 为规范曲目键，避免与父样本分到不同组。
    track = _canonical_track_key(item, idx)
    return (singer, track)


def compute_val_split(dataset, val_frac, seed=0, split_mode="track"):
    """按歌曲/歌手分组切分 train/val，返回 (train_ids, val_ids)。

    val_frac<=0 时返回 (全部, 空)，行为逐位不变。否则按组随机洗牌，累加整组
    直到验证样本数达到 round(N*val_frac)；至少 1 条、至多 N-1 条。
    split_mode="track"（默认）= (singer,song) 曲目级留出；"singer"= 歌手级留出
    （第七轮审查 Q11，供未见面歌手泛化评估）；"source"= 来源级留出（域审计）。
    """
    n = len(dataset)
    val_frac = float(val_frac or 0.0)
    if val_frac <= 0 or n <= 1:
        return list(range(n)), []
    target = max(1, min(n - 1, int(round(n * val_frac))))
    # 统一取底层的原始 items（增强元数据在 items 上；dataset[i] 可能套增广）
    if hasattr(dataset, "items") and dataset.items is not None:
        items = list(dataset.items)
    else:
        items = [dataset[i] for i in range(n)]
    # 按组聚合索引
    groups = {}
    for i in range(n):
        groups.setdefault(_group_key(items[i], i, split_mode=split_mode, items=items), []).append(i)
    keys = list(groups.keys())
    rng = np.random.RandomState(int(seed))
    rng.shuffle(keys)
    val_ids, val_count = [], 0
    for k in keys:
        g = groups[k]
        val_ids.extend(g)
        val_count += len(g)
        if val_count >= target:
            break
    val_ids = sorted(val_ids)
    val_set = set(val_ids)
    train_ids = [i for i in range(n) if i not in val_set]
    if not train_ids:   # 极端：一组覆盖全部 → 强制留 1 条训练
        train_ids = [val_ids.pop()]
        val_ids = sorted(val_ids)
    return train_ids, val_ids


def build(args, need_model=True, deploy=False):
    """构建 cfg/dataset/loader/model。

    deploy=True（部署路径 08）：vae_sifigan 拿不到 VAE 统计量时**硬失败**；
    训练骨架 / smoke 默认 deploy=False：缺统计量只告警放行。
    """
    cfg = load_config(resolve_config_path(args.config), args.overrides)
    # 第五轮 P0-3/P0-4：配置事实一致性硬门（local_radius/score_layers、帧预算策略等）。
    # 训练脚本经 build() 统一触发；strict=True 时冲突立即 ValueError，不等到开训后。
    validate_config_contract(cfg)
    # 音色身份路线双轨（方案 E2-02）：legacy=旧自监督编码器；pretrained_external=冻结外部
    # 编码器 + IdentityBridge。配置校验失败立即报错（维度/特征域/注入边界）。
    from svs.speaker.config import (
        ROUTE_LEGACY, ROUTE_PRETRAINED, check_identity_contract, get_speaker_cfg,
        validate_speaker_config, verify_weight_file,
    )
    spk_cfg = validate_speaker_config(cfg)
    speaker_route = str(spk_cfg.route)
    # 01 产物 stats.json（mcep/bap/controls 等 A 路线目标域统计），VAE 常量不再从这里读。
    stats_path = getattr(args, "stats", None)
    if stats_path and os.path.exists(stats_path):
        import json
        with open(stats_path, "r", encoding="utf-8") as fh:
            st = json.load(fh)
        cfg.data.mcep_mean = st.get("mcep_mean", 0.0)
        cfg.data.mcep_std = st.get("mcep_std", 1.0)
        cfg.data.bap_mean = st.get("bap_mean", 0.0)
        cfg.data.bap_std = st.get("bap_std", 1.0)
    # hotfix H1/H2：VAE 常量单一真源 = config/vae_stats.json（版本管理、非生成，
    # 与 01 产物彻底解耦）。部署路径 required=True 硬失败，训练/smoke 告警放行。
    from svs.utils.vae_stats import inject_vae_stats
    is_vae = str(getattr(cfg.vocoder, "arch", "")) == "vae_sifigan"
    inject_vae_stats(cfg, required=(deploy and is_vae),
                     context="build(deploy)" if deploy else "build(train)")
    # 二次评审 P1-10：VAE-SiFiGAN wrapper 不消费 LoRA（use_lora 对 vae_sifigan 是死配置）。
    # 配置加载时自动置 false 并写入 resolved_cfg，避免"以为 LoRA 生效"的误判。
    if is_vae and bool(getattr(cfg.vocoder, "use_lora", False)):
        cfg.vocoder.use_lora = False
        cfg.vocoder.use_lora_resolved_reason = "vae_sifigan wrapper does not consume LoRA"
        print("[build][resolve] vocoder.use_lora=true 对 vae_sifigan 是死配置，"
              "已在配置层自动置 false（lora_injected=0，非 LoRA 训练）")
    if args.steps is not None:
        cfg.train.max_steps = args.steps
    if args.seed is not None:
        cfg.train.seed = args.seed
    set_seed(cfg.train.seed)
    dataset = SVSDataset(
        manifest=args.manifest, cfg=cfg, synthetic=args.synthetic, n_items=args.n_items
    )
    # 审查 P0-2：训练/验证按歌曲+歌手分组切分，训练集必须排除验证 ids。
    # split 存到 dataset 上，供 build_acoustic_train_extras 复用同一 val_ids，
    # 保证训练侧排除的与验证侧使用的是完全相同的下标集合。
    from torch.utils.data import Subset
    # 部署路径（08）不做训练/验证切分：它只取 dataset[0] 做推理演示。
    val_frac = 0.0 if deploy else float(getattr(cfg.train, "val_frac", 0.0) or 0.0)
    val_split_mode = str(getattr(cfg.train, "val_split_mode", "track") or "track").lower()
    train_ids, val_ids = compute_val_split(dataset, val_frac, seed=cfg.train.seed,
                                            split_mode=val_split_mode)
    if val_frac > 0:
        print(f"[build] 验证集切分模式: {val_split_mode}"
              + ("（歌手级留出，未见面歌手泛化）" if val_split_mode == "singer" else
                 "（来源级留出，检测数据集风格泄漏；仅作域审计，不替代曲目级主验证集）"
                 if val_split_mode == "source" else "（曲目级留出）"))
    # 第五轮 8.1 审查整改：source 切分 unknown 来源不得静默成一组。
    if not deploy and val_split_mode == "source":
        _src_audit = audit_source_split(getattr(dataset, "items", []) or [])
        print(f"[build] source split 来源审计: unknown={_src_audit['unknown']}/"
              f"{_src_audit['total']} ({_src_audit['unknown_ratio']:.1%})")
        if _src_audit["unknown"] > 0:
            if bool(getattr(cfg.data, "strict_source_split", False)):
                raise RuntimeError(
                    f"[data][FATAL] source split 含 unknown 来源 {_src_audit['unknown']}/"
                    f"{_src_audit['total']}（strict_source_split=true）")
            print("[build][WARN] source split 存在 unknown 来源样本；unknown 组按曲目拆开，"
                  "请补全 source 字段（strict_source_split=true 可硬失败）")
    # 数据时长实测口径（第五轮 P0-2）：不把「15h」等标称名当实测训练小时。
    if not deploy:
        try:
            _tr_items = getattr(dataset, "items", []) or []
            _fr = float(getattr(cfg.data, "mel_frame_rate", 200) or 200)
            def _hours(ids):
                h = 0.0
                n_ok = 0
                for i in ids:
                    if 0 <= int(i) < len(_tr_items) and isinstance(_tr_items[int(i)], dict):
                        vl = _tr_items[int(i)].get("valid_len")
                        if vl is not None:
                            try:
                                h += float(vl) / _fr / 3600.0
                                n_ok += 1
                            except (TypeError, ValueError):
                                pass
                return h, n_ok
            tr_h, tr_n = _hours(train_ids if val_ids else range(len(_tr_items)))
            va_h, va_n = _hours(val_ids) if val_ids else (0.0, 0)
            nominal = str(getattr(getattr(cfg, "dataset", None), "nominal_route_name", "") or "")
            print(f"[build] 实测数据时长（valid_len@{_fr:g}Hz，nominal={nominal or 'n/a'} 仅为历史名）: "
                  f"train={tr_h:.3f}h/{tr_n}段 val={va_h:.3f}h/{va_n}段"
                  + (f" total={tr_h + va_h:.3f}h" if val_ids else ""))
        except Exception as exc:
            print(f"[build][WARN] 实测时长统计跳过: {exc}")
    dataset._train_ids = train_ids
    dataset._val_ids = val_ids
    # 第五轮 8.2：增强样本 split 继承校验（仅当 manifest 含相关字段时生效）。
    if not deploy:
        aug_items = getattr(dataset, "items", []) or []
        has_aug_meta = any(isinstance(it, dict) and (
            _canonical_parent_id(it)) for it in aug_items)
        if has_aug_meta:
            aug_violations = assert_augmentation_split(aug_items, train_ids, val_ids)
            if aug_violations:
                raise RuntimeError(
                    f"[data][FATAL] 增强样本 split 继承违规 {len(aug_violations)} 条，"
                    f"示例 {aug_violations[:3]}；派生版本不得进入与原始 track 不同的切分")
            print("[build] 增强样本 split 继承校验通过（规范父曲目键同侧/同 split）")
    # 2026-12-19 实验 0：ref_mel 回退（目标自身作音色参考）统计；严格模式可硬失败。
    # 部署路径不做训练/验证切分，无需审计；审计结果挂 dataset 供 04 落盘 JSON。
    dcfg = getattr(cfg, "data", None)
    if speaker_route == ROUTE_PRETRAINED:
        # V2：参考来自身份 embedding 缓存的跨曲池；禁止回退目标自身。
        if not deploy and not getattr(args, "synthetic", False):
            ref_report = dataset.speaker_reference_audit(
                train_ids, val_ids, forbid=bool(getattr(dcfg, "forbid_ref_fallback", True)))
            dataset._ref_fallback_audit = ref_report
            print(f"[build][speaker.ref] 跨曲参考池审计: total={ref_report['total']} "
                  f"train={ref_report.get('train_total')} val={ref_report.get('val_total')} "
                  f"fallback={ref_report['fallback']}（禁止回退目标自身）")
        else:
            dataset._ref_fallback_audit = {
                "route": speaker_route, "source": "synthetic",
                "total": len(dataset), "fallback": 0, "fallback_ids": []}
    else:
        do_ref_audit = not deploy and (
            bool(getattr(dcfg, "audit_ref_fallback", True)) or
            bool(getattr(dcfg, "forbid_ref_fallback", False)))
        if do_ref_audit:
            from svs.train.audit import audit_ref_fallback, print_ref_fallback_audit
            try:
                dataset._ref_fallback_audit = audit_ref_fallback(
                    dataset, train_ids, val_ids,
                    forbid=bool(getattr(dcfg, "forbid_ref_fallback", False)))
                print_ref_fallback_audit(dataset._ref_fallback_audit)
            except RuntimeError:
                raise
            except Exception as exc:      # 审计失败不得阻断训练（严格模式除外）
                print(f"[audit][WARN] ref fallback 审计跳过: {exc}")
    train_dataset = Subset(dataset, train_ids) if val_ids else dataset
    collate_fn = _CfgCollate(cfg)
    drop_last = len(train_dataset) >= cfg.train.batch_size
    # FINAL_PLAN §7.3：DataLoader workers + pin_memory + persistent_workers。
    # 默认 num_workers=0（smoke/CPU 与确定性优先）；真实 GPU 训练在 base.yaml 开启。
    # 注意：CPU smoke 用 0，避免多进程 fork 下的随机性与开销。
    n_workers = int(getattr(cfg.data, "num_workers", 0) or 0)
    pin = bool(getattr(cfg.data, "pin_memory", False)) and n_workers > 0
    persistent = bool(getattr(cfg.data, "persistent_workers", False)) and n_workers > 0
    loader_kwargs = dict(collate_fn=collate_fn, num_workers=n_workers,
                         pin_memory=pin, persistent_workers=persistent)
    if bool(getattr(cfg.data, "bucket_by_length", False)):
        # 第八轮 F7：Subset 无 .items，需把底层元数据按 train_ids 显式映射给 sampler，
        # 否则分桶退化为逐项 np.load（真实 800h 启动 IO 不可接受）。
        lengths_meta = None
        base_items = getattr(dataset, "items", None)
        if val_ids and base_items is not None:
            lengths_meta = [base_items[j] if isinstance(base_items[j], dict) else {}
                            for j in train_ids]
        loader = DataLoader(
            train_dataset,
            batch_sampler=LengthBucketSampler(train_dataset, cfg.train.batch_size,
                                              seed=cfg.train.seed, drop_last=drop_last,
                                              lengths_meta=lengths_meta,
                                              max_valid_frames=getattr(cfg.data, "max_valid_frames", None)),
            **loader_kwargs,
        )
        print("[build] bucket_by_length=true：按 valid_len 分桶"
              + (f"，max_valid_frames={getattr(cfg.data,'max_valid_frames',None)}"
                 if getattr(cfg.data, "max_valid_frames", None) else "")
              + ("（用了 train_ids 元数据映射）" if lengths_meta is not None else ""))
    else:
        loader = DataLoader(
            train_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=drop_last,
            drop_last=drop_last,
            generator=torch.Generator().manual_seed(cfg.train.seed),
            **loader_kwargs,
        )
    if val_ids:
        print(f"[build] 训练/验证分组切分：train={len(train_ids)} val={len(val_ids)} "
              f"（验证已从训练排除）")
    model = SVSSystem(cfg) if need_model else None
    # 第七轮 Q6：跟踪 spk_encoder 是否来自可验证的预训练来源（01d 或完整 ckpt）。
    setattr(model, "_spk_pretrained", False) if model is not None else None
    if model is not None and speaker_route == ROUTE_PRETRAINED:
        # 冻结外部编码器不进入训练图；真实训练/部署必须验证权重 lock 指纹。
        _info = verify_weight_file(cfg, require_file=(not getattr(args, "synthetic", False)))
        print(f"[build] 身份后端: backend={spk_cfg.backend} rev={spk_cfg.model.revision} "
              f"weight_sha256={str(_info.get('sha256') or 'missing')[:12]}… "
              f"bridge=192→{spk_cfg.identity_bridge.output_dim}(rank={spk_cfg.identity_bridge.rank}) "
              f"domain_adapter={'on' if getattr(model, 'domain_adapter', None) is not None else 'off'}")
    if args.ckpt and model is not None:
        import torch as _torch
        _payload = _torch.load(args.ckpt, map_location="cpu", weights_only=False)
        _sd = _payload.get("model", {}) if isinstance(_payload, dict) else {}
        if speaker_route == ROUTE_PRETRAINED:
            # V2：身份契约（后端/权重哈希/前端版本/桥接版本）必须与当前配置一致；
            # 旧 legacy ckpt 缺 identity_contract 会被拒绝，并提示 --init-backbone-from。
            _saved = ((_payload.get("extra") or {}).get("identity_contract")
                      if isinstance(_payload, dict) else None)
            check_identity_contract(_saved, model.identity_contract, context="build:--ckpt")
        # 完整 ckpt 中若有 spk_encoder.* 键（非缺失）则视为已预训练来源。
        _has_spk = any(k.startswith("spk_encoder.") for k in _sd)
        # 复用已加载 payload（避免二次读盘）；TRAINING_PRE_TODO §3.2 完整恢复：
        # model 权重在此加载，step/optimizer/scheduler 由 Trainer（或 07 自带循环）
        # 经 model._resume_payload 继续恢复，保证恢复后 step/学习率/权重连续。
        load_ckpt(args.ckpt, model, strict=False, payload=_payload)
        if _has_spk or speaker_route == ROUTE_PRETRAINED:
            setattr(model, "_spk_pretrained", True)
        print(f"[build] 已加载 checkpoint: {args.ckpt}"
              + ("（含 spk_encoder 权重）" if _has_spk else "（无 spk_encoder 权重）"))
        if isinstance(_payload, dict):
            # 挂在 model 上供 Trainer.run 自动续接（08/12 等部署消费者不读取，零影响）。
            setattr(model, "_resume_payload", _payload)
            _r_step = int(_payload.get("step", 0) or 0)
            _r_keys = [k for k in ("model", "optimizer", "step", "scheduler")
                       if _payload.get(k) is not None]
            print(f"[build] 恢复信息: step={_r_step}，ckpt 含键={_r_keys}"
                  "（训练脚本将续接 step/optimizer；scheduler 相位按当前 step 重建）")
    # S0 主干热启动（仅 pretrained_external）：复用旧 legacy ckpt 的声学主干，音色条件
    # 链路（旧 spk_encoder/identity_bridge/adapter/spk_proj/low-block FiLM/timbre）重置。
    init_backbone = getattr(args, "init_backbone_from", None)
    if init_backbone and model is not None:
        if speaker_route != ROUTE_PRETRAINED:
            raise SystemExit(
                "[build][FATAL] --init-backbone-from 仅用于 speaker.route=pretrained_external（S0 主干热启动）")
        if args.ckpt:
            raise SystemExit(
                "[build][FATAL] --init-backbone-from 与 --ckpt 不能同时使用（热启动不恢复 step/optimizer）")
        _ws = load_backbone_warmstart(model, init_backbone)
        setattr(model, "_identity_warmstart", _ws)
        setattr(model, "_spk_pretrained", True)
        print(f"[build] S0 主干热启动: {init_backbone} 加载 {_ws['loaded']} 键；跳过/重置 "
              f"{_ws['skipped']} 键（音色条件 {_ws['skipped_speaker_condition']}，"
              f"模型待初始化 {_ws['reset_missing']}）")
    # §2 顺序依赖（审查 P2）：01d 自监督预训练 → --spk-ckpt 加载 → 声学阶段冻结/低LR。
    # 01d 产物 payload 键为 "state_dict"（裸键 blocks.*），直接 strict 加载到
    # model.spk_encoder 子模块（其 state_dict 同为裸键）；维度/结构不符立即报错。
    spk_ckpt = getattr(args, "spk_ckpt", None)
    if spk_ckpt and model is not None:
        if speaker_route == ROUTE_PRETRAINED:
            raise SystemExit(
                "[build][FATAL] speaker.route=pretrained_external 不使用 --spk-ckpt（旧自监督编码器）；"
                "身份编码器由 svs/speaker 独立加载并冻结，训练批次读 precomputed ref_spk_raw。")
        load_speaker_ckpt(model, spk_ckpt)
        setattr(model, "_spk_pretrained", True)
        print(f"[build] 已加载 01d 音色编码器: {spk_ckpt}")

    # 第七轮 Q6（P0）：真实数据上 frozen/low_lr 若无可验证预训练来源，禁止静默冻结
    # 随机音色编码器（会被写进 ckpt，让音色克隆退化为随机投影）。synthetic/smoke
    # 路径豁免（它们不产出可交付模型）。显式 --allow-random-spk 可自愿绕过。
    if (model is not None and speaker_route != ROUTE_PRETRAINED
            and getattr(args, "manifest", None) and not getattr(args, "synthetic", False)):
        spk_mode = str(getattr(getattr(cfg, "train", cfg), "spk_mode", "frozen")).lower()
        if spk_mode in ("frozen", "low_lr") and not getattr(model, "_spk_pretrained", False) \
                and not getattr(args, "allow_random_spk", False):
            raise SystemExit(
                f"[build][FATAL] 真实训练 spk_mode={spk_mode} 但没有可验证的音色编码器预训练来源："
                "请先跑 01d 并用 --spk-ckpt 加载，或用含 spk_encoder 权重的完整 --ckpt 继承；"
                "若明确接受随机音色，显式加 --allow-random-spk。"
            )
    if model is not None:
        if speaker_route == ROUTE_PRETRAINED:
            _bt = bool(getattr(getattr(model, "identity_bridge", None), "training", False)) and any(
                p.requires_grad for p in model.identity_bridge.parameters())
            print(f"[build] 音色路线: route=pretrained_external backend={spk_cfg.backend} "
                  f"encoder_source=frozen_external zero_shot_eligible=YES "
                  f"identity_bridge_trainable={_bt}")
        else:
            _spk_mode = str(getattr(getattr(cfg, "train", cfg), "spk_mode", "frozen")).lower()
            _spk_src = "pretrained" if getattr(model, "_spk_pretrained", False) else "random_init"
            _zs = "YES" if _spk_src == "pretrained" else "NO(随机音色编码器不计入 Zero-shot)"
            print(f"[build] 音色路线: spk_mode={_spk_mode} encoder_source={_spk_src} "
                  f"zero_shot_eligible={_zs}")
    return cfg, dataset, loader, model


def _is_speaker_condition_key(name: str) -> bool:
    """S0 主干热启动时需跳过/重置的音色条件链路键（方案 §13/§14）。"""
    if name.startswith(("spk_encoder.", "identity_bridge.", "domain_adapter.",
                        "decoder.spk_proj.", "decoder.timbre.")):
        return True
    # low-block FiLM 是静态音色注入；high-block film 由 F0/voicing 条件驱动，保留。
    if name.startswith("decoder.low_blocks.") and ".film." in name:
        return True
    return False


def load_backbone_warmstart(model, path):
    """从旧 legacy checkpoint 仅加载非音色声学主干（S0 初始化），重置音色条件链路。

    不恢复 optimizer/step/scheduler（新训练从 step 0 开始）；缺失的非音色主干键
    直接报错，绝不降级为部分随机初始化。
    """
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = payload.get("model", payload) if isinstance(payload, dict) else None
    if not isinstance(sd, dict):
        raise ValueError(f"[warmstart] 无法解析 checkpoint state_dict: {path}")
    own = model.state_dict()
    loaded, skipped = {}, []
    for k, v in sd.items():
        if _is_speaker_condition_key(k):
            skipped.append(k)
            continue
        if k in own and tuple(own[k].shape) == tuple(v.shape):
            loaded[k] = v
        else:
            skipped.append(k)
    missing = [k for k in own if k not in loaded]
    bad_missing = [k for k in missing if not _is_speaker_condition_key(k)]
    if bad_missing:
        raise RuntimeError(
            f"[warmstart] 旧 checkpoint 缺少非音色主干键 {len(bad_missing)} 个: {bad_missing[:8]}")
    model.load_state_dict(loaded, strict=False)
    return {
        "from": str(path),
        "loaded": len(loaded),
        "skipped": len(skipped),
        "skipped_speaker_condition": sum(1 for k in skipped if _is_speaker_condition_key(k)),
        "reset_missing": len(missing),
    }


def load_speaker_ckpt(model, path, use_ema=False):
    """把 01d_train_speaker.py 产出的 speaker_encoder.pt 加载到 model.spk_encoder。

    - payload 支持 "state_dict"（训练末）与 "ema_state_dict"（更稳的自蒸馏权重）；
    - 01d 存的是 SelfSupervisedSpeakerEncoder 裸键（blocks.* / pooling.* 等），
      与 model.spk_encoder.state_dict() 的键一致，直接对该子模块 strict 加载；
    - strict=True：维度（spk_dim）或结构不符必须报错，避免静默随机初始化伪装成预训练。
    """
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    key = "ema_state_dict" if use_ema and "ema_state_dict" in payload else "state_dict"
    if key not in payload:
        raise KeyError(f"[spk-ckpt] {path} 缺 '{key}' 键，不是 01d speaker_encoder.pt？")
    sd = payload[key]
    # 01d payload 与 model.spk_encoder.state_dict() 都是裸键（blocks.* / pooling.*），
    # 直接对 spk_encoder 子模块 strict 加载即可；若个别人存了带 spk_encoder. 前缀的
    # 整键，则去掉前缀以兼容。两种方式归一到裸键。
    bare = {}
    for k, v in sd.items():
        bare[k[len("spk_encoder."):] if k.startswith("spk_encoder.") else k] = v
    info = model.spk_encoder.load_state_dict(bare, strict=True)
    assert not info.missing_keys and not info.unexpected_keys, (
        f"[spk-ckpt] 加载不匹配 missing={info.missing_keys[:5]} "
        f"unexpected={info.unexpected_keys[:5]}")
    return key


def build_acoustic_train_extras(cfg, dataset, optimizer):
    """FINAL_PLAN §7.2/§7.3：为声学训练统一构建 scheduler + 验证集拆分。

    返回 (scheduler, eval_loader, eval_kwargs)。所有能力由 cfg.train 开关控制，
    默认（smoke / 未开启）时 scheduler 为常数 LR、eval_loader=None，行为逐位不变。
    - lr_schedule='cosine' + warmup_steps>0 → linear warmup + cosine 衰减；
    - val_frac>0 → 从 dataset 尾部切出验证子集（固定 seed，不参与训练）；
    - early_stop_patience / keep_last_k → 传给 Trainer 做早停与滚动存档。
    """
    from torch.utils.data import DataLoader, Subset
    from svs.train.scheduler import build_acoustic_scheduler

    scheduler = build_acoustic_scheduler(cfg, optimizer)
    eval_loader = None
    eval_kwargs = dict(
        eval_every=int(getattr(cfg.train, "eval_every", 0) or 0),
        early_stop_patience=int(getattr(cfg.train, "early_stop_patience", 0) or 0),
        keep_last_k=int(getattr(cfg.train, "keep_last_k", 0) or 0),
    )
    # 审查 P0-2：复用 build() 已算好的分组 val_ids（与训练 loader 排除的完全一致），
    # 不再从 dataset 尾部另切——那会让验证集成为训练集子集，早停/best 失效。
    val_ids = list(getattr(dataset, "_val_ids", []) or [])
    if val_ids:
        # 子代理审查 P1：验证集必须禁增广（否则早停看的是抖动/移调后的分布）。
        # 用禁增广浅拷贝，items/cfg 与训练侧共享但 __getitem__ 不施加随机增广。
        eval_ds = dataset.clone_without_augment() if hasattr(dataset, "clone_without_augment") else dataset
        n_workers = int(getattr(cfg.data, "num_workers", 0) or 0)
        pin = bool(getattr(cfg.data, "pin_memory", False)) and n_workers > 0
        eval_loader = DataLoader(
            Subset(eval_ds, val_ids),
            batch_size=cfg.train.batch_size, shuffle=False,
            collate_fn=_CfgCollate(cfg),
            num_workers=n_workers, pin_memory=pin,
            persistent_workers=(bool(getattr(cfg.data, "persistent_workers", False))
                                and n_workers > 0),
        )
        # 反向断言：训练 ids 与验证 ids 不得相交（即便被外部误改也能抓到）
        train_ids = set(getattr(dataset, "_train_ids", []) or [])
        assert not (train_ids & set(val_ids)), "P0-2: 训练/验证 ids 相交"
        if eval_kwargs["eval_every"] <= 0:
            eval_kwargs["eval_every"] = max(1, int(getattr(cfg.train, "max_steps", 1)) // 10)
        print(f"[build] 验证集分组切分：{len(val_ids)}/{len(dataset)} 条 "
              f"（与训练互斥），eval_every={eval_kwargs['eval_every']}")
    return scheduler, eval_loader, eval_kwargs


def set_requires_grad(modules, value: bool):
    for module in modules:
        for p in module.parameters():
            p.requires_grad_(value)


def freeze_legacy_unused(model):
    """冻结 forward_200 路径不读取的 legacy 50Hz 子模块（decoder.upsample、
    lyric_entry.boundary_head）。它们在 200Hz 训练里没有前向、梯度恒为 None，
    若留在 optimizer 中会空占 AdamW 状态并让 grad_freeze 探针失败。
    """
    mods = []
    dec = getattr(model, "decoder", None)
    if dec is not None and getattr(dec, "upsample", None) is not None:
        mods.append(dec.upsample)
    le = getattr(model, "lyric_entry", None)
    if le is not None and getattr(le, "boundary_head", None) is not None:
        mods.append(le.boundary_head)
    set_requires_grad(mods, False)
    return mods


def freeze_for_acoustic_training(model):
    """审查 P0-1：返回声学训练中不应参与训练的后端模块并冻结。

    SVSSystem 里 ``vocoder``（20.68M VAE）、``voc_disc``（UnivNet）、
    ``highfreq``（48k 旁路）默认 requires_grad=True，但它们分别由 07/11 单独训练，
    在 02/03/04/05 的声学 optimizer 里从不收集。若不清冻结，这些参数requires_grad
    悬空：grad 越过零化累积、并被 Trainer 计入裁剪范数形成幻影（实测 step1/step3
    泄漏 262 参数、step2/step4 泄漏 60 参数）。返回清单供 Trainer frozen_modules
    使用，保证 model.train() 后仍 eval（不激活 dropout）。
    """
    modules = [model.vocoder, model.voc_disc]
    hf = getattr(model, "highfreq", None)
    if hf is not None:
        modules.append(hf)
    modules = [m for m in modules if m is not None]
    set_requires_grad(modules, False)
    return modules


def configure_spk_encoder(model, cfg, mode="frozen"):
    """按 speaker.route 配置音色模块可训性。

    pretrained_external（V2）：冻结外部编码器不在此模型内；IdentityBridge 按
    identity_bridge.trainable 控制可训性（S0 默认可训、与 decoder 同主 LR 组），
    domain_adapter 启用的 S1 权重外载后一律冻结。legacy 路径行为保持原样。
    """
    route = str(getattr(model, "speaker_route", "legacy"))
    if route == "pretrained_external":
        frozen = []
        bridge = getattr(model, "identity_bridge", None)
        if bridge is not None:
            spk_cfg = getattr(model, "spk_cfg", None)
            icfg = spk_cfg.get("identity_bridge", {}) if spk_cfg is not None else {}
            trainable = bool(icfg.get("trainable", True))
            set_requires_grad([bridge], trainable)
            if not trainable:
                frozen.append(bridge)
        adapter = getattr(model, "domain_adapter", None)
        if adapter is not None:
            set_requires_grad([adapter], False)
            frozen.append(adapter)
        return frozen
    return _configure_spk_encoder_legacy(model, cfg, mode)


def _configure_spk_encoder_legacy(model, cfg, mode="frozen"):
    """§2 顺序依赖（审查 P2）：按 train.spk_mode 设置音色编码器的可训性。

    - frozen(默认)：冻结 spk_encoder（requires_grad=False + 需切 eval），符合方案
      §2.1「训练后冻结」，保住 zero-shot；返回需加入 frozen_modules 的列表。
    - low_lr / joint：解冻，交给训练脚本单独 LR / 主 LR；返回空列表。
    推荐流程：01d 预训练 → --spk-ckpt 加载 → frozen 或 low_lr，禁止 joint（损害 zero-shot）。
    """
    mode = str(mode or "frozen").lower()
    if mode == "frozen":
        set_requires_grad([model.spk_encoder], False)
        return [model.spk_encoder]
    if mode in ("low_lr", "joint"):
        set_requires_grad([model.spk_encoder], True)
        if mode == "joint":
            import sys
            print("[spk][WARNING] spk_mode=joint：从零联合训练音色编码器会记忆训练歌手、"
                  "损害 zero-shot 泛化（方案§2.1 本意为训练后冻结）。非消融请勿使用。",
                  file=sys.stderr)
        return []
    raise ValueError(f"[spk] 未知 spk_mode={mode!r}，应为 frozen|low_lr|joint")


def params_of(*modules):
    seen, out = set(), []
    for module in modules:
        for p in module.parameters():
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                out.append(p)
    return out


def assert_trainable_matches_optimizer(model, optimizer, context=""):
    """审查 P0-1：断言「模型可训参数集合 == optimizer 参数集合」。

    Trainer 的梯度裁剪只作用于 optimizer 参数（见 trainer.py::_optimizer_params），
    因此任何 requires_grad=True 却不在 optimizer 的参数都会成为「梯度泄漏」：
    它的 grad 越过 zero_grad 累积，还会被误计入裁剪范数压制真实梯度。反过来，
    optimizer 里若有 requires_grad=False 的参数则是静默占位（浪费状态、误导读者）。
    两边必须严格相等。声学 02/03/04/05 在构造完 optimizer 后立即调用。
    """
    tag = f"[{context}] " if context else ""
    trainable = {id(p): p for p in model.parameters() if p.requires_grad}
    opt_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    leaked = [p for pid, p in trainable.items() if pid not in opt_ids]   # 可训但没进 opt
    dead = [pid for pid in opt_ids if pid not in trainable]              # 在 opt 但不可训
    if leaked or dead:
        def names(params):
            return [getattr(p, "_name", "?") or "?" for p in params[:5]]
        raise RuntimeError(
            f"{tag}可训参数与 optimizer 不一致：泄漏(可训未进opt)={len(leaked)} "
            f"{names(leaked)}，占位(在opt不可训)={len(dead)}。"
            "请同步 set_requires_grad 与 params_of 的模块清单。"
        )
    return len(trainable)


def default_out(args, name):
    return args.out or os.path.join(_ROOT, "outputs", name)
