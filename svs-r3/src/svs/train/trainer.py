"""轻量通用训练循环：固定步数、梯度裁剪、可选 AMP、定期日志与 checkpoint。

FINAL_PLAN §7.2/§7.3 兑现：可选 linear-warmup+cosine 调度（由外部 build 并传入）、
验证早停 + best ckpt、keep-last-k。全部默认关闭，未接线的调用方行为逐位不变。
"""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict, deque

# 审查 P2-3：history 每条曲线有界，100k 步不再线性增长（scripts 写 json 时
# 本就排除 history，这里仅守护长跑进程内存）。与 07_train_vocoder 的 maxlen 一致。
HISTORY_MAXLEN = 2000

import torch
from tqdm import tqdm

from ..utils.io import save_ckpt


def resolve_amp_dtype(cfg, device_type="cpu"):
    """审查 P0-4：解析 AMP dtype，返回 ``(dtype|None, use_scaler)``。

    此前 Trainer 硬编码 ``torch.cuda.amp.autocast()``（默认 fp16）+ 无条件
    GradScaler，完全忽略 ``cfg.train.amp_dtype``；文档承诺 bf16 却静默走 fp16。
    抽成纯函数便于在 CPU 上做回归（含反向测试），无需真实 GPU。
    """
    tr = getattr(cfg, "train", None)
    if tr is None or not getattr(tr, "amp", False) or device_type != "cuda":
        return None, False
    name = str(getattr(tr, "amp_dtype", "fp16")).lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16, False   # bf16 数值范围与 fp32 相同，无需 loss scaling
    if name in ("fp16", "float16", "half"):
        return torch.float16, True
    raise ValueError(f"[Trainer] 未知 amp_dtype={name!r}（支持 bf16/fp16）")


def loss_config_metadata(cfg):
    """第五轮审查 P1：把损失/条件/Refiner 的实际配置写入 checkpoint metadata。

    这样任何 checkpoint 都能追溯 Lshort 目标提取口径、边界平衡权重、articulation
    编码方式与 Mel Refiner 开关，不依赖外部 YAML 记忆。
    """
    tr = getattr(cfg, "train", None)
    m = getattr(cfg, "model", None)
    mr = getattr(m, "mel_refiner", None) if m is not None else None
    mr_enabled = bool(mr and getattr(mr, "enabled", False))
    return {
        "loss_variant": str(getattr(tr, "loss_variant", "full") or "full"),
        "use_short_loss": bool(getattr(tr, "use_short_loss", False)),
        "lam_short": float(getattr(tr, "lam_short", 0.0) or 0.0),
        "short_target_extraction": {
            "module": "svs.utils.short_features.short_time_targets",
            "version": "short_features_v1_200hz",
            "channels": ["band_low", "band_mid", "band_high", "rms_db_scaled", "flux_rel"],
        },
        "lam_delta": float(getattr(tr, "lam_delta", 0.0) or 0.0),
        "lam_delta2": float(getattr(tr, "lam_delta2", 0.0) or 0.0),
        "lam_bnd": float(getattr(tr, "lam_bnd", 0.0) or 0.0),
        "boundary_class_balanced": bool(getattr(tr, "boundary_class_balanced", False)),
        "boundary_neg_weight": float(getattr(tr, "boundary_neg_weight", 1.0) or 1.0),
        "lam_pitch": float(getattr(tr, "lam_pitch", getattr(tr, "lam_f0", 0.5))),
        "lam_voicing": float(getattr(tr, "lam_voicing", getattr(tr, "lam_f0", 0.5))),
        "lam_duration": float(getattr(tr, "lam_duration", 0.05)),
        "articulation_encoding": "one_hot_symbol_lut",
        "mel_refiner": {
            "enabled": mr_enabled,
            "dim": int(getattr(mr, "dim", 0)) if mr_enabled else 0,
            "blocks": int(getattr(mr, "blocks", 0)) if mr_enabled else 0,
            "event_gate": bool(getattr(mr, "event_gate", False)) if mr_enabled else False,
            "zero_init_output": bool(getattr(mr, "zero_init_output", False)) if mr_enabled else False,
        },
    }


def eval_frozen_modules(model, explicit=None):
    """FINAL_PLAN §4「冻结即真冻结」：把冻结模块切回 eval。

    `model.train()` 会无差别打开所有子模块的 Dropout/BatchNorm，冻结模块作为
    教师时前向带噪。本函数必须在 `model.train()` 之后调用，否则会被覆盖。

    通用规则：自身及后代参数全部 requires_grad=False 的模块才 eval，避免误伤
    内部仍含可训练参数的父模块；`explicit` 供调用方列出冻结模块兜底。
    """
    for module in model.modules():
        params = list(module.parameters())
        if params and all(not p.requires_grad for p in params):
            module.eval()
    for module in explicit or []:
        module.eval()


class Trainer:
    def __init__(self, cfg, model, optimizer, out_dir, device=None,
                 scheduler=None, frozen_modules=None,
                 eval_loader=None, eval_fn=None, eval_every=None,
                 early_stop_patience=0, keep_last_k=0, eval_max_batches=20,
                 train_modules=None, eval_score_only=False, eval_overrides=None,
                 eval_conditions=None, eval_primary_condition=None):
        self.cfg = cfg
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.out_dir = out_dir
        self.device = device or torch.device("cpu")
        self.frozen_modules = list(frozen_modules or [])
        # 审查 P1-3：整体冻结的父模块（如 decoder）被 explicit eval 会连带把单独解冻的
        # 子模块（boundary_head）也切到 eval；train_modules 在每次 eval_frozen_modules
        # 之后强制恢复 train（只改 Dropout/BN 行为，不改 requires_grad）。
        self.train_modules = list(train_modules or [])
        # 审查 P1-4：验证时强制 score_only，兑现方案「早停看仅乐谱验证损失」。
        self.eval_score_only = bool(eval_score_only)
        # eval_overrides：验证期临时写入 cfg.train 的键（如 _force_pred_dur），
        # _evaluate 结束恢复；让 eval_fn 能区分训练步与验证步（验证 step 恒为 0）。
        self.eval_overrides = dict(eval_overrides or {})
        # 2026-12-19 评审实验 0：验证四种条件组合（每项为可合并到 cfg.train 的覆盖字典）；
        # None=旧单条件验证，行为兼容。eval_primary_condition 指定早停/best 用哪一条件。
        self.eval_conditions = (dict(eval_conditions)
                                if isinstance(eval_conditions, dict) and eval_conditions else None)
        self.eval_primary_condition = eval_primary_condition
        self._last_val_metric_key = "val_loss"
        self._last_val_condition = None
        self.model.to(self.device)
        os.makedirs(out_dir, exist_ok=True)
        # 审查 P0-4：真正读取 cfg.train.amp_dtype；bf16 免 GradScaler，
        # fp16 才用 GradScaler。未开 AMP / 非 CUDA 时保持逐位不变。
        self.amp_dtype, use_scaler = resolve_amp_dtype(cfg, self.device.type)
        self.scaler = torch.cuda.amp.GradScaler() if use_scaler else None
        # 验证早停 / best ckpt（默认关闭：eval_loader/eval_fn 需同时给定）
        self.eval_loader = eval_loader
        self.eval_fn = eval_fn
        self.eval_every = eval_every          # None=读 cfg.train.eval_every
        self.early_stop_patience = max(0, int(early_stop_patience or 0))
        self.keep_last_k = max(0, int(keep_last_k or 0))
        self.eval_max_batches = max(1, int(eval_max_batches))

    def _eval_once(self, cfg, tr, overrides):
        """单条件验证遍历：返回 {metric: mean/sum}（含 "loss"）。

        2026-12-19 实验 0：聚合 eval_fn 返回的完整 metrics 字典（此前直接丢弃）。
        帧数类 key（`*_count` 且非分组 key）跨 batch 求和，其余按 batch 均值；
        旧 eval_fn 只返回 (loss, {}) 时仍可用（loss → "loss"）。
        """
        total, count = 0.0, 0
        sums = defaultdict(float)
        cnts = defaultdict(int)
        old_overrides = {}
        _missing = object()
        if tr is not None:
            for k, v in overrides.items():
                if isinstance(tr, dict):
                    old_overrides[k] = tr.get(k, _missing)
                    tr[k] = v
                else:
                    old_overrides[k] = getattr(tr, k, _missing)
                    setattr(tr, k, v)
        try:
            for i, batch in enumerate(self.eval_loader):
                if i >= self.eval_max_batches:
                    break
                batch = {k: (v.to(self.device) if torch.is_tensor(v) else v)
                         for k, v in batch.items()}
                loss, metrics = self.eval_fn(self.model, batch, cfg, 0)
                lv = float(loss.detach()) if torch.is_tensor(loss) else float(loss)
                if not math.isfinite(lv):
                    lv = 0.0
                total += lv
                count += 1
                md = dict(metrics or {})
                md.setdefault("loss", lv)
                for k, v in md.items():
                    if torch.is_tensor(v):
                        if v.numel() == 1:
                            v = float(v.detach().float().reshape(-1)[0])
                        else:
                            v = float(v.detach().float().mean())
                    if isinstance(v, bool):
                        v = float(v)
                    if not isinstance(v, (int, float)):
                        continue
                    fv = float(v)
                    if not math.isfinite(fv):
                        continue
                    sums[k] += fv
                    cnts[k] += 1
        finally:
            if tr is not None:
                for k, v in old_overrides.items():
                    if isinstance(tr, dict):
                        if v is _missing:
                            tr.pop(k, None)
                        else:
                            tr[k] = v
                    elif v is _missing:
                        try:
                            delattr(tr, k)
                        except AttributeError:
                            pass
                    else:
                        setattr(tr, k, v)
        out = {}
        for k, s in sums.items():
            # 帧/样本计数类 key 跨 batch 求和；其余（含分组指标）取均值。
            if k.endswith("_count"):
                out[k] = float(s)
            else:
                out[k] = float(s / max(1, cnts[k]))
        out["loss"] = float(total / max(1, count))
        return out

    def _evaluate(self, cfg):
        """在验证 loader 上计算监控指标（越小越好），评估后恢复 train 状态。

        返回扁平 dict（值均为 float）；primary 指标键存于
        `self._last_val_metric_key`（默认 "val_loss"）。兼容旧 eval_fn 仅返回
        (标量 loss, {}) 的调用方。eval_conditions 非空时逐条件评估，键形如
        `<condition>/<metric>`，并令 `val_loss` 与 primary 条件的 `loss` 绑定同一值。
        """
        was_training = self.model.training
        self.model.eval()
        tr = getattr(cfg, "train", None)
        old_force = getattr(tr, "_force_score_only", False) if tr is not None else False
        old_eval_mode = getattr(tr, "_eval_mode", False) if tr is not None else False
        if tr is not None:
            if self.eval_score_only:
                tr._force_score_only = True   # 让 Step3 的 eval_fn 走「仅乐谱」分支
            tr._eval_mode = True             # step_fn 据此追加验证指标（非训练日志）
        try:
            with torch.no_grad():
                if self.eval_conditions:
                    flat = {}
                    for cond_name, cond_ov in self.eval_conditions.items():
                        merged = dict(self.eval_overrides)
                        merged.update(cond_ov or {})
                        res = self._eval_once(cfg, tr, merged)
                        for k, v in res.items():
                            flat[f"{cond_name}/{k}"] = float(v)
                    primary = self.eval_primary_condition
                    if primary not in self.eval_conditions:
                        primary = ("gt_dur_pred_f0"
                                   if "gt_dur_pred_f0" in self.eval_conditions
                                   else next(iter(self.eval_conditions)))
                    self._last_val_condition = primary
                    self._last_val_metric_key = f"{primary}/loss"
                    flat["val_loss"] = float(flat.get(self._last_val_metric_key, 0.0))
                    # 二次评审 P1-9：val_loss 是泛化别名，显式写出语义，避免外部脚本
                    # 误以为是四条件平均值。数值与 primary/loss 同源。
                    flat["val_loss_semantics"] = f"alias_of:{self._last_val_metric_key}"
                    flat["primary_condition"] = primary
                    return flat
                res = self._eval_once(cfg, tr, self.eval_overrides)
                self._last_val_condition = None
                self._last_val_metric_key = "val_loss"
                out = {k: float(v) for k, v in res.items() if k != "loss"}
                out["val_loss"] = float(res.get("loss", 0.0))
                out["val_loss_semantics"] = "single_condition/val_loss"
                out["primary_condition"] = "single"
                return out
        finally:
            if tr is not None:
                if self.eval_score_only:
                    tr._force_score_only = old_force
                tr._eval_mode = old_eval_mode
            if was_training:
                self.model.train()
                eval_frozen_modules(self.model, self.frozen_modules)
                for module in self.train_modules:
                    module.train()

    def _optimizer_params(self):
        """返回 optimizer 实际持有的参数（去重）。

        审查 P0-1：梯度裁剪必须只作用于可优化参数。此前用
        ``self.model.parameters()`` 会把「requires_grad=True 但不在 optimizer」
        的泄漏参数（如 Step2 单独解冻的 boundary_head）计入范数，使真实梯度的
        有效 LR 被幻影范数长期压低；同时从机制上保证裁到的都有 step。
        """
        seen, out = set(), []
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    def _apply_resume(self, resume, max_steps):
        """TRAINING_PRE_TODO §3.2 完整恢复：step/optimizer/scheduler 相位续接。

        model 权重已由 build()（scripts_common）从 --ckpt 加载；这里恢复：
          - optimizer 状态（Adam 矩等）：有则 load_state_dict，缺则告警从头；
          - step：训练从 ckpt step 继续计数，max_steps 仍是总预算，到点即停；
          - scheduler：ckpt 存有 scheduler 状态则直接恢复；未存（save_ckpt 现状）
            则按当前 step 重建相位——warmup+cosine（LambdaLR）是 step 的纯函数，
            last_epoch 快进到 start_step 即与连续训练逐位一致。
        resume 为 None 时本函数不做任何事（无 --ckpt 的旧行为逐位不变）。
        """
        if not isinstance(resume, dict):
            return 0
        start_step = max(0, int(resume.get("step", 0) or 0))
        opt_state = resume.get("optimizer")
        if opt_state is not None:
            try:
                self.optimizer.load_state_dict(opt_state)
                print(f"[Trainer] 恢复：optimizer 状态已恢复（Adam 矩/step 计数）")
            except (RuntimeError, KeyError, ValueError, TypeError) as exc:
                print(f"[Trainer][warn] optimizer 状态恢复失败，从初始状态继续: {exc}")
        else:
            print("[Trainer][warn] checkpoint 未保存 optimizer 状态，从初始状态继续")
        if self.scheduler is not None and start_step > 0:
            sched_state = resume.get("scheduler")
            if sched_state is not None:
                try:
                    self.scheduler.load_state_dict(sched_state)
                    print("[Trainer] 恢复：scheduler 状态已恢复")
                    return start_step
                except (RuntimeError, KeyError, ValueError, TypeError) as exc:
                    print(f"[Trainer][warn] scheduler 状态恢复失败，改按 step 重建相位: {exc}")
            # LambdaLR/CosineAnnealingLR 相位重建：last_epoch=start_step-1 后 step()
            # 一次 → last_epoch=start_step，lr=base_lr*lr_lambda(start_step)。
            # 连续训练中第 start_step 次更新恰用 lr_lambda(start_step)，逐位一致。
            self.scheduler.last_epoch = start_step - 1
            self.scheduler.step()
            print(f"[Trainer] 恢复：scheduler 相位按 step={start_step} 重建（warmup+cosine 纯函数）")
        if start_step > 0:
            print(f"[Trainer] 恢复：从 step={start_step} 继续（max_steps={max_steps} 为总预算）；"
                  "数据加载器从头遍历（ckpt 未存 data RNG），step/学习率/权重/优化器矩连续")
        return start_step

    @staticmethod
    def _grad_norm(params, clip=None):
        """计算梯度 L2 范数（裁剪前）；clip>0 时原地裁剪并返回裁剪前范数。"""
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return 0.0
        if clip is not None and clip > 0:
            gn = torch.nn.utils.clip_grad_norm_(params, clip)
            return float(gn.detach()) if torch.is_tensor(gn) else float(gn)
        total = torch.sqrt(sum(g.detach().float().pow(2).sum() for g in grads))
        return float(total)

    def run(self, loader, step_fn, max_steps=None, ckpt_name="last.pt", log_fn=None,
            resume=None):
        cfg = self.cfg
        # P0-1：裁剪范围在训练开始时固定为 optimizer 参数快照。
        clip_params = self._optimizer_params()
        max_steps = max_steps or cfg.train.max_steps
        # 完整恢复（TRAINING_PRE_TODO §3.2）：resume 显式传入优先；否则自动读取
        # build() 挂在 model 上的 _resume_payload（--ckpt 时存在）。无 --ckpt 时
        # 两者皆无 → start_step=0，行为与旧版逐位一致。
        if resume is None:
            resume = getattr(self.model, "_resume_payload", None)
        start_step = self._apply_resume(resume, max_steps)
        accum = max(1, int(getattr(cfg.train, "grad_accum", 1)))
        self.model.train()
        # 必须在 model.train() 之后：否则冻结模块的 Dropout 0.1 会被重新激活
        eval_frozen_modules(self.model, self.frozen_modules)
        for module in self.train_modules:
            module.train()
        t0 = time.time()
        pure_train_sec = 0.0
        eval_sec = 0.0
        ckpt_sec = 0.0
        eval_count = 0
        pbar = tqdm(range(start_step, max_steps), desc="train", dynamic_ncols=True)
        history = defaultdict(lambda: deque(maxlen=HISTORY_MAXLEN))
        step = start_step
        data_iter = iter(loader)
        micro = 0
        eval_every = self.eval_every
        if eval_every is None:
            eval_every = int(getattr(cfg.train, "eval_every", 0) or 0)
        do_eval = (self.eval_loader is not None and self.eval_fn is not None
                   and eval_every > 0)
        best = float("inf")
        best_step = None
        best_val_metrics = None
        best_val_condition = None
        best_val_metric_key = None
        last_val_metrics = None
        last_val_condition = None
        last_val_metric_key = None
        val_history = []          # list of {step, metric_key, condition, primary, metrics}
        bad_steps = 0
        saved_steps = deque()
        if self.keep_last_k > 0 and os.path.isdir(self.out_dir):
            # 2026-12-17：断点续训时沿用已有 step_*.pt 计数，否则 keep_last_k 只在本次
            # 进程内生效，多次续训会无限堆积旧 step ckpt。
            import re as _re
            existing = []
            for fn in os.listdir(self.out_dir):
                m = _re.fullmatch(r"step_(\d+)\.pt", fn)
                if m:
                    existing.append((int(m.group(1)), os.path.join(self.out_dir, fn)))
            for _, p in sorted(existing):
                saved_steps.append(p)
            while len(saved_steps) > self.keep_last_k:
                old = saved_steps.popleft()
                if os.path.exists(old):
                    os.remove(old)
        while step < max_steps:
            t_batch = time.time()
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            if micro == 0:
                self.optimizer.zero_grad(set_to_none=True)
            if self.amp_dtype is not None:
                # bf16/fp16 共用 torch.autocast（统一 API），dtype 由 cfg 决定。
                # scaler 仅 fp16 时非 None：bf16 直接 backward，无 loss scaling。
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    loss, metrics = step_fn(self.model, batch, cfg, step)
                if self.scaler is not None:
                    self.scaler.scale(loss / accum).backward()
                else:
                    (loss / accum).backward()
            else:
                loss, metrics = step_fn(self.model, batch, cfg, step)
                (loss / accum).backward()
            micro += 1
            pure_train_sec += time.time() - t_batch
            # 梯度累积：攒满 accum 个 micro-batch 才推进一步
            if micro < accum:
                continue
            micro = 0
            t_opt = time.time()
            lr_now = float(self.optimizer.param_groups[0].get("lr", 0.0))
            gn = 0.0
            if self.scaler is not None:
                if cfg.train.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    gn = self._grad_norm(clip_params, cfg.train.grad_clip)
                else:
                    gn = self._grad_norm(clip_params)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                gn = self._grad_norm(clip_params, cfg.train.grad_clip)
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            pure_train_sec += time.time() - t_opt
            step += 1
            # 2026-12-19 实验 0：每步记录完整指标（含 total / grad_norm / learning_rate）。
            step_metrics = {k: float(v.detach()) if torch.is_tensor(v) else float(v)
                            for k, v in dict(metrics or {}).items()}
            step_metrics.setdefault("total", float(loss.detach()) if torch.is_tensor(loss)
                                    else float(loss))
            step_metrics["grad_norm"] = float(gn)
            step_metrics["learning_rate"] = float(lr_now)
            for k, v in step_metrics.items():
                if math.isfinite(v):
                    history[k].append(v)
            if step % cfg.train.log_every == 0 or step == 1:
                # lr 一并打印：--ckpt 恢复后可直接对比「恢复前后 LR 轨迹一致」
                # （TRAINING_PRE_TODO §3.2 恢复验收口径）。
                msg = (f"step {step}/{max_steps} loss={step_metrics['total']:.4f} "
                       f"lr={lr_now:.6e} grad_norm={gn:.4f}")
                msg += " " + " ".join(
                    f"{k}={v:.4f}" for k, v in step_metrics.items()
                    if k not in ("total", "grad_norm", "learning_rate"))
                pbar.set_postfix_str(msg)
                if log_fn:
                    log_fn(step, step_metrics["total"], dict(step_metrics))
                else:
                    tqdm.write(msg)
            if cfg.train.save_every and step % cfg.train.save_every == 0:
                t_ck = time.time()
                step_ckpt = os.path.join(self.out_dir, f"step_{step}.pt")
                save_ckpt(step_ckpt, self.model, self.optimizer, step,
                          extra={"step": step, "save_kind": "periodic",
                                 "loss_config": loss_config_metadata(cfg),
                                 "val_metrics": dict(last_val_metrics or {}),
                                 "val_metric_key": last_val_metric_key,
                                 "val_condition": last_val_condition,
                                 "best_val_metric": (best if do_eval and math.isfinite(best)
                                                     else None),
                                 "best_val_metric_key": best_val_metric_key})
                ckpt_sec += time.time() - t_ck
                if self.keep_last_k > 0:
                    saved_steps.append(step_ckpt)
                    while len(saved_steps) > self.keep_last_k:
                        old = saved_steps.popleft()
                        if os.path.exists(old):
                            os.remove(old)
            # 验证早停 + best ckpt（验证返回完整字典；best 与打印用同一变量）
            if do_eval and step % eval_every == 0:
                t_ev = time.time()
                val_dict = self._evaluate(cfg)
                eval_sec += time.time() - t_ev
                eval_count += 1
                primary_key = self._last_val_metric_key
                val_metric = float(val_dict.get(primary_key, val_dict.get("val_loss", 0.0)))
                last_val_metrics = dict(val_dict)
                last_val_condition = self._last_val_condition
                last_val_metric_key = primary_key
                history["val_metric"].append(val_metric)
                # val_history 保留每条件同口径分量（排除 by_source/by_singer/by_fallback
                # 分组键，避免长跑 JSON 膨胀）；完整字典见 last/best_val_metrics 与
                # checkpoint metadata["extra"]["val_metrics"]。
                # 二次评审 P1-9：val_history 只收数值指标；字符串语义字段
                # （val_loss_semantics/primary_condition）单独存到顶层，避免下游
                # 假定 metrics={str:float} 的脚本崩溃。
                compact = {k: v for k, v in val_dict.items()
                           if k.count("/") <= 1 and isinstance(v, (int, float))
                           and not isinstance(v, bool) and math.isfinite(float(v))}
                val_history.append({
                    "step": step, "metric_key": primary_key,
                    "condition": self._last_val_condition,
                    "primary": val_metric, "metrics": compact,
                })
                if len(val_history) > 200:
                    del val_history[:-200]
                if val_metric < best - 1e-6:
                    best = val_metric
                    best_step = step
                    best_val_metrics = dict(val_dict)
                    best_val_condition = self._last_val_condition
                    best_val_metric_key = primary_key
                    bad_steps = 0
                    t_ck = time.time()
                    save_ckpt(os.path.join(self.out_dir, "best.pt"),
                              self.model, self.optimizer, step,
                              extra={"step": step, "save_kind": "best",
                                     "loss_config": loss_config_metadata(cfg),
                                     "val_metric": val_metric,
                                     "val_metric_key": primary_key,
                                     "best_val_metric": best,
                                     "val_condition": self._last_val_condition,
                                     "val_metrics": dict(val_dict)})
                    ckpt_sec += time.time() - t_ck
                    pbar.set_postfix_str(
                        f"step {step}/{max_steps} {primary_key}={val_metric:.4f} *best")
                else:
                    bad_steps += 1
                    pbar.set_postfix_str(
                        f"step {step}/{max_steps} {primary_key}={val_metric:.4f} "
                        f"(best={best:.4f})")
                    if self.early_stop_patience > 0 and bad_steps >= self.early_stop_patience:
                        tqdm.write(f"[early-stop] step {step}: {primary_key} 连续 {bad_steps} "
                                   f"次未改善 (best={best:.4f})，提前停止")
                        break
            pbar.update(1)
        pbar.close()
        t_ck = time.time()
        last_primary = (last_val_metrics.get(last_val_metric_key)
                        if (last_val_metrics and last_val_metric_key) else None)
        save_ckpt(os.path.join(self.out_dir, ckpt_name), self.model, self.optimizer, step,
                  extra={"step": step, "save_kind": "last",
                         "loss_config": loss_config_metadata(cfg),
                         "val_metric": last_primary,
                         "val_metric_key": last_val_metric_key,
                         "best_val_metric": best if do_eval and math.isfinite(best) else None,
                         "best_val_metric_key": best_val_metric_key,
                         "val_condition": last_val_condition,
                         "val_metrics": last_val_metrics or {}})
        ckpt_sec += time.time() - t_ck
        elapsed = time.time() - t0
        # 恢复运行时 sec/step 只摊本次实际执行的步数（step - start_step）。
        sec_per_step = elapsed / max(1, step - start_step)
        return {
            "steps": step,
            "resumed_from": start_step,
            "steps_run": step - start_step,
            "elapsed_sec": elapsed,
            "sec_per_step": sec_per_step,
            # 2026-12-19 实验 0：时间拆分（纯训练/验证/checkpoint/总墙钟，单位秒）
            "pure_train_sec": pure_train_sec,
            "eval_sec": eval_sec,
            "ckpt_sec": ckpt_sec,
            "eval_count": eval_count,
            # best 与打印绑定同一变量（04 直接使用 stats["best_val_metric"]）
            "best_val_metric": (best if do_eval and math.isfinite(best) else None),
            "best_val_step": best_step,
            "best_val_metric_key": best_val_metric_key,
            "best_val_condition": best_val_condition,
            "best_val_metrics": best_val_metrics or {},
            "last_val_metrics": last_val_metrics or {},
            "val_metric_key": best_val_metric_key or self._last_val_metric_key,
            # 二次评审 P1-9：语义字段单独存顶层，不混入 numeric metrics 字典。
            # 无验证集（smoke val_frac=0）时仍按配置给出期望语义，避免 JSON 出现 None。
            "val_loss_semantics": (
                (last_val_metrics or {}).get("val_loss_semantics")
                or (f"alias_of:{self.eval_primary_condition}/loss"
                    if self.eval_conditions and self.eval_primary_condition
                    else "single_condition/val_loss")),
            "primary_condition": (
                (last_val_metrics or {}).get("primary_condition")
                or (self.eval_primary_condition if self.eval_conditions else "single")),
            "val_history": val_history,
            "early_stopped": bool(do_eval and self.early_stop_patience > 0
                                  and bad_steps >= self.early_stop_patience),
            "history": dict(history),
        }
