"""Step3 条件课程：连续概率调度 + 确定性条件抽样（专家 2026-12-19 建议）。

设计目标（回答 docs/answer-20261219.md 问题 3 / 实验 1）：
- 不再使用 `step >= total // 4` 这类硬阈值，避免条件分布在第 7500 步瞬间跳变；
- 课程按**绝对步数**绑定预计训练预算（500 / 1000 / 1500 附近启动），
  即使总预算被早停/短跑截断也更早进入部署同构条件；
- 三个条件独立连续抽样：
    p_pred_f0    0 -> 1.0   （默认 500 起，ramp 1500 -> 2000 到 1.0）
    p_pred_dur   0 -> 1.0   （默认 1000 起，ramp 2000 -> 3000 到 1.0）
    p_score_only 0 -> 0.33  （默认 1500 起，ramp 3000 -> 4500 到 0.33）
  旧配置 `gt_f0_start/end`、`gt_phn_start/end` 仅在没有新键时作为回退；
- 训练日志中的 p_gt_dur / p_pred_dur / p_score_only / p_pred_f0 是**调度概率**
  （期望曝光比例），实际每步是否采用由确定性哈希抽样决定（可复现、互不相干）；
- 验证期由 Trainer 通过 `_force_pred_f0` / `_force_pred_dur` / `_force_score_only`
  显式覆盖，不依赖随机抽样，且验证四种条件组合见 `EVAL_CONDITIONS`。
"""
from __future__ import annotations

from .losses import schedule_prob

# 验证四条件组合（回答 §实验 0：train/val 四种条件组合）：
# key -> 两个强制覆盖开关；score_only 由 Trainer.eval_score_only 统一强制为 True
# （验证不接音频入口/GRL 分支，只比较条件替换）。
EVAL_CONDITIONS = {
    "gt_dur_gt_f0": {"_force_pred_dur": False, "_force_pred_f0": False},
    "gt_dur_pred_f0": {"_force_pred_dur": False, "_force_pred_f0": True},
    "pred_dur_gt_f0": {"_force_pred_dur": True, "_force_pred_f0": False},
    "pred_dur_pred_f0": {"_force_pred_dur": True, "_force_pred_f0": True},
}


def linear_ramp(step, start, ramp):
    """step <= start 返回 0；[start, start+ramp] 线性升到 1；之后保持 1。"""
    step = float(step)
    start = float(start)
    ramp = float(ramp)
    if step <= start:
        return 0.0
    if ramp <= 0:
        return 1.0
    return max(0.0, min(1.0, (step - start) / ramp))


def _hash01(step, salt):
    """确定性 [0,1) 伪随机（整数哈希；不同 salt 为互不相干的抽样流）。"""
    x = (int(step) * 0x9E3779B1 + int(salt) * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x2C1B3C6D) & 0xFFFFFFFF
    x ^= x >> 12
    x = (x * 0x297A2D39) & 0xFFFFFFFF
    x ^= x >> 15
    return x / 4294967296.0


def curriculum_probs(cfg, step):
    """返回当前步的条件调度概率（期望曝光比例）。"""
    tr = cfg.train
    total = max(1, int(getattr(tr, "max_steps", 1) or 1))
    # ---- predicted F0：优先新连续课程键；旧配置回退 gt_f0_start/end ----
    if hasattr(tr, "curriculum_pred_f0_start"):
        p_pred_f0 = linear_ramp(
            step, float(getattr(tr, "curriculum_pred_f0_start", 500)),
            float(getattr(tr, "curriculum_pred_f0_ramp", 1500)))
    else:
        p_gt = schedule_prob(step, total, float(getattr(tr, "gt_f0_start", 1.0)),
                             float(getattr(tr, "gt_f0_end", 0.0)))
        p_pred_f0 = 1.0 - p_gt
    # ---- predicted duration ----
    if hasattr(tr, "curriculum_pred_dur_start"):
        p_pred_dur = linear_ramp(
            step, float(getattr(tr, "curriculum_pred_dur_start", 1000)),
            float(getattr(tr, "curriculum_pred_dur_ramp", 2000)))
    else:
        p_gt = schedule_prob(step, total, float(getattr(tr, "gt_phn_start", 1.0)),
                             float(getattr(tr, "gt_phn_end", 0.0)))
        p_pred_dur = 1.0 - p_gt
    # ---- score-only（仅乐谱输入；0 -> curriculum_score_only_max）----
    so_max = float(getattr(tr, "curriculum_score_only_max", 0.33))
    p_score_only = so_max * linear_ramp(
        step, float(getattr(tr, "curriculum_score_only_start", 1500)),
        float(getattr(tr, "curriculum_score_only_ramp", 3000)))
    p_pred_f0 = max(0.0, min(1.0, p_pred_f0))
    # r3 消融：可选上限（默认 1.0 保持 r2 课程不变）；用于 Q3 的 p_pred_dur≤0.5 检验。
    pred_dur_max = float(getattr(tr, "curriculum_pred_dur_max", 1.0))
    p_pred_dur = max(0.0, min(1.0, p_pred_dur, pred_dur_max))
    # r3 消融 Q4：先以 GT 时长预训 N 步再引入预测时长（默认 0 不改变 r2 课程）。
    gt_pretrain = int(getattr(tr, "ablation_gt_pretrain_steps", 0) or 0)
    if gt_pretrain > 0 and int(step) < gt_pretrain:
        p_pred_dur = 0.0
    p_score_only = max(0.0, min(1.0, p_score_only))
    return {
        "p_pred_f0": p_pred_f0,
        "p_gt_f0": 1.0 - p_pred_f0,
        "p_pred_dur": p_pred_dur,
        "p_gt_dur": 1.0 - p_pred_dur,
        "p_score_only": p_score_only,
    }


def sample_condition(cfg, step):
    """按连续概率抽样训练步条件；验证期强制开关优先。

    返回 dict：use_pred_f0 / use_pred_dur / score_only + probs（调度概率）。
    """
    probs = curriculum_probs(cfg, step)
    tr = cfg.train
    force_pf = getattr(tr, "_force_pred_f0", None)
    force_pd = getattr(tr, "_force_pred_dur", None)
    force_so = bool(getattr(tr, "_force_score_only", False))
    if force_pf is not None:
        use_pred_f0 = bool(force_pf)
    else:
        use_pred_f0 = _hash01(step, 1) < probs["p_pred_f0"]
    if force_pd is not None:
        use_pred_dur = bool(force_pd)
    else:
        use_pred_dur = _hash01(step, 2) < probs["p_pred_dur"]
    score_only = force_so or (_hash01(step, 3) < probs["p_score_only"])
    # score-only 语义：模型输入只有乐谱条件 -> F0/voicing 必须用预测头
    # （与旧 Step3 `if score_only or use_pred_f0` 一致；除非验证显式 force False，
    # 但四种验证条件里 gt_f0 条件本身 _force_score_only 由 Trainer 强制，见 step_fn）。
    if force_pf is None and score_only:
        use_pred_f0 = True
    return {
        "use_pred_f0": bool(use_pred_f0),
        "use_pred_dur": bool(use_pred_dur),
        "score_only": bool(score_only),
        "probs": probs,
    }
