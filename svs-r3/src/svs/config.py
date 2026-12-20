"""配置加载：YAML -> 支持属性访问的 AttrDict。"""
from __future__ import annotations

import copy
import os
import yaml


class AttrDict(dict):
    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return value

    def __setattr__(self, key, value):
        self[key] = value

    @classmethod
    def from_dict(cls, obj):
        out = cls()
        for k, v in obj.items():
            out[k] = cls.from_dict(v) if isinstance(v, dict) else copy.deepcopy(v)
        return out


# 两处 bool 字面量集合必须一致（审查 P3 第五轮）：旧实现新键路径认 on/off，
# 而已有 bool 键覆盖路径只认 "1"/"true"/"yes" —— `--overrides vocoder.use_lora=on`
# 被静默解析成 False。统一到这两个常量，"1"/"0" 仅对已有 bool 键兼容。
_BOOL_TRUE = ("true", "yes", "on")
_BOOL_FALSE = ("false", "no", "off")


def _coerce_new_value(val: str):
    """新键没有旧值可参考类型：按字面量推断 bool/int/float，否则保留字符串。"""
    low = val.strip().lower()
    # 审查 P3-5：新键的 "1"/"0" 必须是 int（bool 语义错误且 isinstance 判断失效）；
    # bool 只认显式词，与已有 bool 键覆盖路径共用 _BOOL_TRUE/_BOOL_FALSE。
    if low in _BOOL_TRUE:
        return True
    if low in _BOOL_FALSE:
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_config(path: str, overrides: list[str] | None = None) -> AttrDict:
    """读取 yaml；overrides 形如 ['model.d_model=128', 'train.seed=1']。

    允许新增 yaml 中不存在的键（含缺失的中间节点）；已有键保持原类型强转。
    """
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = AttrDict.from_dict(raw or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override 需要 key=value 形式: {item}")
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p not in node:
                node[p] = AttrDict()
            elif not isinstance(node[p], dict):
                raise ValueError(f"override 路径 {key!r} 经过非字典节点 {p!r}")
            node = node[p]
        last = parts[-1]
        if last not in node:
            node[last] = _coerce_new_value(val)
            continue
        old = node[last]
        if isinstance(old, bool):
            low = val.strip().lower()
            if low in _BOOL_TRUE or low == "1":
                node[last] = True
            elif low in _BOOL_FALSE or low == "0":
                node[last] = False
            else:
                raise ValueError(
                    f"bool override {key!r} 只接受 true/false/yes/no/on/off/1/0，收到 {val!r}")
        elif isinstance(old, int):
            node[last] = int(float(val))
        elif isinstance(old, float):
            node[last] = float(val)
        else:
            node[last] = val
    return cfg


def resolve_config_path(name_or_path: str) -> str:
    if os.path.isabs(name_or_path) and os.path.exists(name_or_path):
        return name_or_path
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(root, "config", name_or_path)
    if not candidate.endswith(".yaml"):
        candidate += ".yaml"
    return candidate


def validate_config_contract(cfg: AttrDict, strict: bool = True) -> list[str]:
    """第五轮专家建议 P0-3/P0-4；审查整改：配置事实一致性断言。

    校验并返回问题列表（strict=True 时有问题直接 ValueError）：
      1. local_bidirectional 模式下 len(local_radius) == score_layers（列表形式）；
         标量 local_radius 视为「所有层共用同一半径」，合法。
      2. 帧预算契约（不再用武断的 1/2 阈值）：
         - max_valid_frames 不得为负；0/null 表示关闭预算（固定 batch_size）。
         - 当单段最大帧数 max_segment_sec*mel_frame_rate > max_valid_frames 时，
           必须由显式策略 data.segment_over_budget_policy 决定：
             fatal（默认）→ 配置矛盾，报错；
             single_batch（或 allow_single_sample_over_budget=true）→ 允许单样本成批；
             chunk → 要求 data.segment_sec 切块后每块 <= 预算（0<chunk*fr<=预算）。
           其它取值 → 未知策略报错。
      3. max_segment_sec 与 mel_frame_rate 换算一致（仅提示，不 fatal）。

    设计取舍：不在 load_config 内自动调用（避免历史 ckpt/旧配置的临时构造被硬失败），
    由 scripts_common.build（训练脚本 03/04/07 等与部署 08 统一经过）与复现契约门显式调用；
    ScoreEncoder 构造处另有等价硬断言。
    """
    problems = []
    m = getattr(cfg, "model", None)
    d = getattr(cfg, "data", None)
    if m is None:
        return problems
    attn = str(getattr(m, "attention_type", "full")).lower()
    is_local = attn in ("local", "local_bidirectional", "local_bidir")
    lr_cfg = getattr(m, "local_radius", None)
    n_layers = int(getattr(m, "score_layers", 0))
    if is_local and isinstance(lr_cfg, (list, tuple)) and len(lr_cfg) != n_layers:
        problems.append(
            f"local_radius 长度={len(lr_cfg)} 与 score_layers={n_layers} 不一致"
            f"（第五轮方案A/B：须精确相等；当前 local_radius={list(lr_cfg)}）")
    if d is not None:
        mf = int(getattr(d, "max_valid_frames", 0) or 0)
        seg = float(getattr(d, "max_segment_sec", 0) or 0)
        fr = float(getattr(d, "mel_frame_rate", 200) or 200)
        if mf < 0:
            problems.append(f"max_valid_frames={mf} 不得为负（0=关闭预算）")
        elif mf > 0 and seg > 0 and fr > 0:
            seg_frames = seg * fr
            if seg_frames > mf + 1e-6:
                policy = str(getattr(d, "segment_over_budget_policy", "fatal") or "fatal").lower()
                allow = bool(getattr(d, "allow_single_sample_over_budget", False))
                if allow:
                    policy = "single_batch"
                if policy == "fatal":
                    problems.append(
                        f"单段上限 max_segment_sec={seg:g}s({seg_frames:.0f}帧) 超过帧预算 "
                        f"max_valid_frames={mf}({mf / fr:.2f}s)；如需允许请显式设 "
                        f"segment_over_budget_policy=single_batch 或 chunk（或 allow_single_sample_over_budget=true）")
                elif policy == "single_batch":
                    pass
                elif policy == "chunk":
                    chunk = float(getattr(d, "segment_sec", 0) or 0)
                    if not (chunk > 0 and chunk * fr <= mf + 1e-6):
                        problems.append(
                            f"segment_over_budget_policy=chunk 需要 0<data.segment_sec*{fr:g} <="
                            f"max_valid_frames={mf}，当前 segment_sec={chunk:g}s")
                else:
                    problems.append(
                        f"未知 segment_over_budget_policy={policy!r}"
                        f"（支持 fatal | single_batch | chunk）")
    if strict and problems:
        raise ValueError("[config_contract] " + "; ".join(problems))
    return problems
