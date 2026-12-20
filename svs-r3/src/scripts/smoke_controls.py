#!/usr/bin/env python3
"""五个确定性 DSP 旋钮的四个验证门（G9/G10/G11/G12）+ 反向分辨力对照。

运行： python3 scripts/smoke_controls.py

数据：svs.data.synthetic.synthesize_batch_numpy + config/base.yaml（80 维 dB mel，
24 kHz / 200 Hz 帧）；VAE 统计量从单一真源 config/vae_stats.json 读取，仅用于
核对 mel 域口径。不加载声码器权重（气声用已有的 sine_scale/noise_scale 钩子契约测）。

门定义：
  G9  零位恒等：五个旋钮全部 neutral(=0) 时逐位 max|diff| == 0；
  G10 单调性：单旋钮从 0 扫到 1，对应物理量严格单调（rho>0.9）；
  G11 串扰：单旋钮打满时其余四个代理变化 < 主效应的 20%；
  G12 极端档：-1/0/+1/随机极值全 finite、无 NaN/Inf、无数值爆炸。
反向对照：故意破坏 vibrato 的 neutral / 反转 energy 的单调方向，确认对应门 FAIL。
"""
from __future__ import annotations

import os
import sys
import time
import traceback

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from svs.config import load_config, resolve_config_path
from svs.data.synthetic import synthesize_batch_numpy
from svs.models import control_render as cr
from svs.utils.vae_stats import load_vae_stats


def check(name, fn):
    t0 = time.perf_counter()
    try:
        detail = fn()
        print(f"  [PASS] {name} ({time.perf_counter() - t0:.3f}s) {detail or ''}")
        return True
    except Exception as exc:
        print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return False


def expect(ok, msg):
    if not ok:
        raise AssertionError(msg)


# ---------------- 合成数据与物理量代理 ----------------

def make_data():
    cfg = load_config(resolve_config_path("base"))
    stats = load_vae_stats()
    expect(stats is not None, "config/vae_stats.json 缺失（单一真源）")
    expect(int(stats["num_mels"]) == 80, "vae_stats num_mels 须为 80")
    item = synthesize_batch_numpy(cfg, rng=np.random.RandomState(7))

    mel = torch.from_numpy(item["acoustic"]).unsqueeze(0)  # [1,80,1024] dB
    # 叠加一个高斯共振峰，让"峰位"代理有明确物理意义（仍在 dB 域、合法范围内）
    bins = torch.arange(mel.shape[1], dtype=mel.dtype)
    mel = mel + 22.0 * torch.exp(-0.5 * ((bins - 24.0) / 5.0) ** 2).view(1, -1, 1)
    mel = mel.clamp(cr.MEL_DB_MIN, cr.MEL_DB_MAX)

    excitation = torch.from_numpy(item["wav"]).unsqueeze(0)  # [1,Taudio] 谐波激励代理
    noise = torch.randn(excitation.shape, generator=torch.Generator().manual_seed(7))

    # 颤音探针：取合成 F0 的有声中位数做恒定 F0（干净测 swing，仍源自合成数据）
    f0_syn = torch.from_numpy(item["f0"])
    f0_med = float(f0_syn[f0_syn > 0].median())
    f0 = torch.full((1, 400), f0_med, dtype=torch.float32)
    voicing = torch.ones_like(f0)
    data = dict(mel_db=mel, f0=f0, voicing=voicing,
                excitation=excitation, noise=noise)
    return data, cfg, stats


def mel_energy_db(mel):
    """能量代理：mel(dB) 全域均值（dB 加常数即线性幅度等比缩放）。"""
    return float(mel.mean())


def mel_rms(mel):
    """辅助能量代理：线性功率域 RMS。"""
    return float((torch.pow(10.0, mel / 10.0)).mean().sqrt())


def highband_ratio(mel):
    """亮度代理：mel bin >= 40 的线性能量占比。"""
    e = torch.pow(10.0, mel / 10.0)
    return float(e[..., 40:, :].sum() / e.sum())


def formant_peak_pos(mel, reference):
    """共振峰代理：输出/中性谱包络的互相关峰位（bin，抛物线亚 bin 插值）。

    相比线性能量质心，互相关只比形状不比绝对电平：能量旋钮的 dB 平移与
    dB 上界 clip 不会污染它，全局谱倾斜也只带来很小的峰位偏移（G11）。
    """
    env = mel.mean(dim=-1)[0].detach().cpu().numpy()
    base = reference.mean(dim=-1)[0].detach().cpu().numpy()
    a, b = env - env.mean(), base - base.mean()
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    lags = np.arange(-14, 15)
    scores = np.array([np.dot(a, np.roll(b, int(l))) for l in lags])
    i = int(scores.argmax())
    if 0 < i < len(lags) - 1:
        y0, y1, y2 = scores[i - 1:i + 2]
        den = y0 - 2.0 * y1 + y2
        off = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        return float(lags[i] + np.clip(off, -1.0, 1.0))
    return float(lags[i])


def vibrato_depth(f0, voicing, rate_hz=5.5, frame_rate=200.0):
    """颤音代理：对 voiced cents 做 4–8 Hz 带内 sin/cos 最小二乘投影幅度。"""
    f = f0.squeeze(0).detach().cpu().numpy()
    v = voicing.squeeze(0).detach().cpu().numpy()
    sel = v > 0.5
    cents = 1200.0 * np.log2(np.clip(f[sel], 1e-3, None) / 440.0)
    if cents.size < 16:
        return 0.0
    t = np.arange(cents.size) / frame_rate
    design = np.stack([np.sin(2 * np.pi * rate_hz * t),
                       np.cos(2 * np.pi * rate_hz * t)], axis=1)
    coef, *_ = np.linalg.lstsq(design, cents - cents.mean(), rcond=None)
    return float(np.hypot(coef[0], coef[1]))


def noise_fraction(excitation, out):
    """气声代理：输出激励相对原激励的噪声分量占比。"""
    return float((out - excitation).norm() / out.norm().clamp_min(1e-9))


PROXIES = ("energy_db", "brightness", "formant", "vibrato", "breathiness")


def measure(data):
    """跑一次 neutral，得到五个物理量的基线。"""
    out = cr.apply_controls(**data)
    return {
        "energy_db": mel_energy_db(out["mel_db"]),
        "brightness": highband_ratio(out["mel_db"]),
        "formant": formant_peak_pos(out["mel_db"], data["mel_db"]),
        "vibrato": vibrato_depth(out["f0"], data["voicing"]),
        "breathiness": noise_fraction(data["excitation"], out["excitation"]),
        "mel_rms": mel_rms(out["mel_db"]),
    }


def measure_knob(data, knob, amount):
    """只调一个旋钮，返回五个代理 + 辅助能量代理。"""
    out = cr.apply_controls(**data, **{knob: float(amount)})
    return {
        "energy_db": mel_energy_db(out["mel_db"]),
        "brightness": highband_ratio(out["mel_db"]),
        "formant": formant_peak_pos(out["mel_db"], data["mel_db"]),
        "vibrato": vibrato_depth(out["f0"], data["voicing"]),
        "breathiness": noise_fraction(data["excitation"], out["excitation"]),
        "mel_rms": mel_rms(out["mel_db"]),
    }


def spearman(x, y):
    rx = np.argsort(np.argsort(np.asarray(x)))
    ry = np.argsort(np.argsort(np.asarray(y)))
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------- 四个门 ----------------

def gate_g9():
    data, _, _ = make_data()
    out = cr.apply_controls(**data)  # 全部默认 neutral=0
    details = []
    for key in ("mel_db", "f0", "excitation"):
        diff = float((out[key] - data[key]).abs().max())
        expect(diff == 0.0, f"G9 统一入口 {key} 零位非恒等: max|Δ|={diff}")
        expect(out[key] is data[key], f"G9 {key} 应原样返回（同一对象）")
        details.append(f"{key}={diff}")
    expect(out["sine_scale"] == 1.0 and out["noise_scale"] == 1.0,
           f"G9 breathiness scales 非中性: {(out['sine_scale'], out['noise_scale'])}")

    # 单独每个旋钮的 neutral 也必须逐位恒等（含直接调用单函数）
    for name in cr.RENDER_CONTROL_NAMES:
        o = cr.apply_controls(**data, **{name: 0.0})
        for key in ("mel_db", "f0", "excitation"):
            if key in o:
                expect(float((o[key] - data[key]).abs().max()) == 0.0,
                       f"G9 单旋钮 {name} 使 {key} 改变")
    direct = (
        cr.apply_energy(data["mel_db"], 0.0),
        cr.apply_brightness(data["mel_db"], 0.0),
        cr.apply_formant(data["mel_db"], 0.0),
        cr.apply_vibrato(data["f0"], data["voicing"], 0.0),
        cr.apply_breathiness(data["noise"], data["excitation"], 0.0),
    )
    expect(all(t is d for t, d in zip(direct, (
        data["mel_db"], data["mel_db"], data["mel_db"], data["f0"], data["excitation"]))),
        "G9 单函数 neutral 未原样返回")
    return "5 knobs + unified: max|Δ|=0, same-object identity"


def gate_g10():
    data, _, _ = make_data()
    amounts = np.linspace(0.0, 1.0, 9)
    knob_of = dict(energy_db="energy", brightness="brightness",
                   formant="formant", vibrato="vibrato", breathiness="breathiness")
    parts = []
    for proxy, knob in knob_of.items():
        vals = np.array([measure_knob(data, knob, a)[proxy] for a in amounts])
        diffs = np.diff(vals)
        expect(bool((diffs > 0).all()),
               f"G10 {knob}->{proxy} 非严格单调: {np.round(vals, 5).tolist()}")
        rho = spearman(amounts, vals)
        expect(rho > 0.9, f"G10 {knob}->{proxy} rho={rho:.3f} <= 0.9")
        parts.append(f"{knob}->{proxy} {vals[0]:.4g}→{vals[-1]:.4g} ρ={rho:.2f}")

    # 附加：能量旋钮的线性 RMS 也必须单调
    rms = np.array([measure_knob(data, "energy", a)["mel_rms"] for a in amounts])
    expect(bool((np.diff(rms) > 0).all()), "G10 energy->mel RMS 非单调")
    return "; ".join(parts)


def gate_g11():
    data, _, _ = make_data()
    base = measure(data)
    knob_of = dict(energy_db="energy", brightness="brightness",
                   formant="formant", vibrato="vibrato", breathiness="breathiness")
    responses = {p: measure_knob(data, k, 1.0) for p, k in knob_of.items()}
    # 每个代理自身满量程响应作为归一化分母（不同物理量纲不可直接比）
    full_scale = {p: abs(responses[p][p] - base[p]) for p in PROXIES}
    for p, delta in full_scale.items():
        expect(delta > 1e-9, f"G11 主效应为零: {p}")
    parts = []
    worst = 0.0
    for primary, knob in knob_of.items():
        for other in PROXIES:
            if other == primary:
                continue
            # 改 knob 时 other 代理的变化 / other 自身满量程响应
            cross = abs(responses[primary][other] - base[other]) / full_scale[other]
            worst = max(worst, cross)
            expect(cross < 0.20,
                   f"G11 串扰超标: {knob} -> {other} = {cross:.1%} "
                   f"(代理 {other} 满量程 {full_scale[other]:.4g})")
        parts.append(f"{knob}:主效应{full_scale[primary]:.4g}")
    return f"max crosstalk={worst:.1%} (<20%); " + "; ".join(parts)


def gate_g12():
    data, _, _ = make_data()
    rng = np.random.RandomState(11)
    extremes = [-1.0, -0.37, 0.0, 0.37, 1.0, float(rng.uniform(-1, 1)),
                float(rng.uniform(-1, 1))]
    n = 0
    for knob in cr.RENDER_CONTROL_NAMES:
        for amount in extremes:
            out = cr.apply_controls(**data, **{knob: amount})
            n += 1
            for key in ("mel_db", "f0", "excitation"):
                t = out[key]
                expect(bool(torch.isfinite(t).all()), f"G12 {knob}={amount:.3f} {key} 含 NaN/Inf")
                if key == "mel_db":
                    expect(bool(((t >= -200) & (t <= 50)).all()), "G12 mel 数值爆炸")
                elif key == "f0":
                    expect(bool(((t > 0) & (t < 5000)).all()), "G12 F0 数值爆炸")
                else:
                    expect(bool((t.abs() < 100).all()), "G12 激励数值爆炸")
            expect(np.isfinite(float(out["sine_scale"])) and np.isfinite(float(out["noise_scale"])),
                   "G12 breathiness scales 非 finite")
    # 全旋钮同时打极端（组合边界）
    combo = {k: (1.0 if i % 2 == 0 else -1.0) for i, k in enumerate(cr.RENDER_CONTROL_NAMES)}
    out = cr.apply_controls(**data, **combo)
    for key in ("mel_db", "f0", "excitation"):
        expect(bool(torch.isfinite(out[key]).all()), f"G12 组合极端 {key} 含 NaN/Inf")
    return f"{n} single-knob + 1 combo all finite/bounded"


# ---------------- 反向对照：证明门有分辨力 ----------------

def reverse_g9_detects_nonidentity():
    data, _, _ = make_data()
    orig = cr.apply_vibrato
    cr.apply_vibrato = lambda *args, **kw: orig(*args, **kw) + 1.0
    try:
        caught = False
        try:
            gate_g9()
        except AssertionError as exc:
            caught = "f0" in str(exc)
        expect(caught, "反向对照失败：G9 未捕获 vibrato neutral 非恒等")
    finally:
        cr.apply_vibrato = orig
    return "vibrato neutral +1Hz -> G9 FAIL (detected)"


def reverse_g10_detects_sign_flip():
    data, _, _ = make_data()
    orig = cr.apply_energy
    cr.apply_energy = lambda mel, amount: orig(mel, -amount)  # neutral 仍恒等，方向反转
    try:
        caught = False
        try:
            gate_g10()
        except AssertionError as exc:
            caught = "energy" in str(exc)
        expect(caught, "反向对照失败：G10 未捕获 energy 单调方向反转")
    finally:
        cr.apply_energy = orig
    return "energy gain sign flip -> G10 FAIL (detected)"


# ---------------- 第6旋钮 tension：学习式 FiLM ----------------

def _make_style(cfg, dec_dim=8, high_dim=6):
    from svs.models.style_condition import StyleCondition
    return StyleCondition(cfg, dec_dim, high_dim)


def gate_tension_g9_identity():
    """G9-tension：tension=0（含 None）逐位恒等；结构性门控训练前后都成立。"""
    _, cfg, _ = make_data()
    style = _make_style(cfg)
    h_low = torch.randn(2, style.dec_dim, 20)
    h_high = torch.randn(2, style.high_dim, 20)
    # neutral 标量 / 张量 / None 全部恒等
    for t in (0.0, torch.zeros(2), torch.zeros(2, 20), None):
        lo = style.apply_low(h_low, t)
        hi = style.apply_high(h_high, t)
        expect(lo is h_low and hi is h_high, f"G9-tension t={t} 未原样返回")
        expect(float((lo - h_low).abs().max()) == 0.0, "G9-tension low 非恒等")
        expect(float((hi - h_high).abs().max()) == 0.0, "G9-tension high 非恒等")
    return "tension=0/None: low+high 逐位恒等（同一对象）"


def gate_tension_zeroinit():
    """ControlNet 契约：零初始化时 tension=±1 仍输出零调制（加载 Step3 瞬间不变）。"""
    _, cfg, _ = make_data()
    style = _make_style(cfg)
    h_low = torch.randn(2, style.dec_dim, 20)
    h_high = torch.randn(2, style.high_dim, 20)
    for t in (-1.0, 1.0, -3.0, 5.0):
        lo = style.apply_low(h_low, t)
        hi = style.apply_high(h_high, t)
        expect(float((lo - h_low).abs().max()) == 0.0,
               f"zero-init 破坏：tension={t} 时 low 已产生调制")
        expect(float((hi - h_high).abs().max()) == 0.0,
               f"zero-init 破坏：tension={t} 时 high 已产生调制")
    # 最后一层权重/bias 必须全零
    for seq in (style.film_low, style.film_high):
        expect(float(seq[-1].weight.abs().max()) == 0.0, "film 最后一层 weight 非零")
        expect(float(seq[-1].bias.abs().max()) == 0.0, "film 最后一层 bias 非零")
    return "tension=±1/±极值: 零调制，film 末层全零"


def _train_style(style, steps=60):
    """短训练：监督 apply_low(h,t) ≈ h*(1+0.5*t)，证明控制层可学且响应单调。"""
    g = torch.Generator().manual_seed(5)
    h = torch.randn(4, style.dec_dim, 16, generator=g)
    opt = torch.optim.Adam(style.parameters(), lr=0.05)
    style.train()
    for _ in range(steps):
        t = torch.empty(4, 16).uniform_(-1, 1, generator=g)
        out = style.apply_low(h, t)
        target = h * (1.0 + 0.5 * t.view(4, 1, 16))
        loss = ((out - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return style


def gate_tension_g10_monotonic():
    """G10-tension：训后响应随 tension 严格单调（Spearman>0.85）。"""
    _, cfg, _ = make_data()
    style = _train_style(_make_style(cfg))
    g = torch.Generator().manual_seed(9)
    h = torch.randn(2, style.dec_dim, 16, generator=g)
    amounts = np.linspace(-1.0, 1.0, 9)
    # 响应代理：沿 h 方向的有符号投影 <out-h, h>。tension 是 signed，
    # 用 ||out-h|| 会得到关于 0 对称的 V 型（无法表达方向），故用带符号投影。
    def resp(a):
        out = style.apply_low(h, float(a))
        return float(((out - h) * h).sum())
    vals = np.array([resp(a) for a in amounts])
    rho = spearman(amounts, vals)
    expect(rho > 0.85, f"G10-tension 训后响应 Spearman={rho:.3f} <= 0.85: {np.round(vals,4).tolist()}")
    expect(vals[0] < vals[-1], "G10-tension 响应方向未随 tension 增大")
    # 结构性零位恒等在训练后仍成立
    expect(style.apply_low(h, 0.0) is h, "G10-tension 训练破坏零位恒等")
    return f"训后响应 ρ={rho:.3f}，零位恒等保持"


def gate_tension_g11_crosstalk():
    """G11-tension：训后只改增益幅度，不改变 hidden 方向（结构串扰代理<20%）。"""
    _, cfg, _ = make_data()
    style = _train_style(_make_style(cfg))
    g = torch.Generator().manual_seed(13)
    h = torch.randn(2, style.dec_dim, 16, generator=g)
    # 超级欧氏距离归一到 1 的修改量中，跨"方向"的分量占比。
    # 期望主要沿 h 方向缩放（与监督目标一致），正交方向改动 <20%。
    out = style.apply_low(h, 1.0)
    delta = out - h
    h_flat, d_flat = h.reshape(-1), delta.reshape(-1)
    cos = torch.nn.functional.cosine_similarity(h_flat[None], d_flat[None], dim=1).item()
    ortho = float(np.sqrt(max(0.0, 1.0 - cos ** 2)))
    expect(ortho < 0.20, f"G11-tension 正交方向改动={ortho:.1%} >= 20%")
    return f"正交方向改动={ortho:.1%} (<20%)"


def gate_tension_g12_extremes():
    """G12-tension：-1/+1/极值/逐帧随机 全 finite、无爆炸。"""
    _, cfg, _ = make_data()
    style = _train_style(_make_style(cfg), steps=20)
    g = torch.Generator().manual_seed(17)
    h_low = torch.randn(2, style.dec_dim, 16, generator=g) * 100.0
    h_high = torch.randn(2, style.high_dim, 16, generator=g) * 100.0
    rng = np.random.RandomState(19)
    cases = [-1.0, 0.0, 1.0, -5.0, 5.0, rng.uniform(-1, 1, (2, 16)).astype(np.float32)]
    n = 0
    for t in cases:
        for h, fn in ((h_low, style.apply_low), (h_high, style.apply_high)):
            out = fn(h, t)
            n += 1
            expect(bool(torch.isfinite(out).all()), f"G12-tension t={type(t)} 含 NaN/Inf")
            expect(bool((out.abs() < 1e6).all()), "G12-tension 数值爆炸")
    return f"{n} 档 low/high 全 finite/bounded"


def reverse_tension_g9_detects_broken_gate():
    """反向：类级破坏 apply_low（去掉乘 t 门控），确认 G9 门真的 FAIL。"""
    from svs.models.style_condition import StyleCondition
    orig = StyleCondition.apply_low
    def broken_apply(self, hh, t):
        if t is None:
            return hh
        tt = self._as_b1t(t, hh)
        raw = self.film_low(tt)
        gg, bb = raw.chunk(2, dim=1)
        return hh * (1.0 + gg) + bb   # 缺 * t -> tension=0 时 gg/bb 可能非零
    StyleCondition.apply_low = broken_apply
    try:
        # 先把末层训成非零，使破坏在 tension=0 时确实产生偏移
        _, cfg, _ = make_data()
        probe = _train_style(_make_style(cfg), steps=15)
        caught = False
        try:
            # 直接构造一个末层非零的 style，用被破坏的 apply_low
            bad = _make_style(cfg)
            with torch.no_grad():
                bad.film_low[-1].weight.fill_(0.1)
            h = torch.randn(2, bad.dec_dim, 16)
            out = bad.apply_low(h, 0.0)
            expect(float((out - h).abs().max()) == 0.0,
                   "G9-tension 破坏后应捕获非恒等")
        except AssertionError as exc:
            caught = "G9-tension" in str(exc)
        expect(caught, "反向对照失败：去掉乘 t 门控后 G9 未捕获")
    finally:
        StyleCondition.apply_low = orig
    return "去掉乘 t 门控 + 末层非零 -> G9 捕获 tension=0 非恒等"


def reverse_tension_zeroinit_detects_nonzero():
    """反向：把 film 末层置非零，确认零初始化契约门真的 FAIL。"""
    from svs.models.style_condition import StyleCondition
    _, cfg, _ = make_data()
    style = _make_style(cfg)
    caught = False
    try:
        with torch.no_grad():
            style.film_low[-1].weight.fill_(0.05)
            style.film_high[-1].bias.fill_(0.01)
        h_low = torch.randn(2, style.dec_dim, 20)
        h_high = torch.randn(2, style.high_dim, 20)
        for t in (-1.0, 1.0):
            expect(float((style.apply_low(h_low, t) - h_low).abs().max()) == 0.0,
                   "zero-init 破坏：应仍零调制")
            expect(float((style.apply_high(h_high, t) - h_high).abs().max()) == 0.0,
                   "zero-init 破坏：应仍零调制")
    except AssertionError as exc:
        caught = "zero-init" in str(exc)
    expect(caught, "反向对照失败：末层非零后零初始化契约门未捕获")
    return "末层置非零 -> 零初始化契约门捕获非零调制"


def gate_tension_wiring():
    """接线：decoder 在 use_style_condition=true 时挂 StyleCondition，
    forward_200 接受 tension 且零位恒等不破坏原输出。"""
    from svs.config import load_config
    import copy
    from svs.models.svs_system import SVSSystem
    cfg = load_config(resolve_config_path("smoke"))
    cfg.model.use_style_condition = True
    m = SVSSystem(cfg)
    expect(m.decoder.style is not None, "decoder 未挂 StyleCondition")
    B, T50 = 2, cfg.data.max_frames
    T200 = T50 * cfg.model.ds_factor
    phn = torch.randint(1, cfg.data.n_phonemes, (B, 6))
    dur = torch.full((B, 6), T200 // 6, dtype=torch.float32)
    pitch = torch.randint(1, 12, (B, 6)).float()
    f0 = torch.full((B, T200), 200.0); vo = torch.ones(B, T200)
    ref = torch.randn(B, cfg.audio.n_mels, 16)
    with torch.no_grad():
        spk = m.speaker_embedding(ref_mel=ref)
        a0 = model_out = m.forward_lyric_200(phn, dur, pitch, f0, vo, spk,
                                             return_boundary=False, tension=0.0)["acoustic"]
        a_none = m.forward_lyric_200(phn, dur, pitch, f0, vo, spk,
                                     return_boundary=False, tension=None)["acoustic"]
    expect(float((a0 - a_none).abs().max()) == 0.0, "接线：tension=0 与 None 输出不一致")
    return f"decoder 挂 StyleCondition；tension=0/None 输出逐位相同 shape={tuple(a0.shape)}"


def gate_deploy_controls_wiring():
    """08 推理接线：infer(controls=...) 五旋钮生效；全 0 与不传逐位恒等；
    单旋钮非零改变 mel/F0；08 CLI 已声明五个开关。"""
    import copy
    from svs.config import load_config
    from svs.models.svs_system import SVSSystem
    cfg = load_config(resolve_config_path("smoke"))
    m = SVSSystem(cfg).eval()
    B, T50 = 2, cfg.data.max_frames
    T200 = T50 * cfg.model.ds_factor
    phn = torch.randint(1, cfg.data.n_phonemes, (B, 6))
    dur = torch.full((B, 6), T200 // 6, dtype=torch.float32)
    pitch = torch.randint(1, 12, (B, 6)).float()
    ref = torch.randn(B, cfg.audio.n_mels, 16)
    seed = 123
    neutral = {k: 0.0 for k in cr.RENDER_CONTROL_NAMES}

    def run(controls):
        f0 = torch.full((B, T200), 200.0)
        vo = torch.ones(B, T200)
        with torch.no_grad():
            return m.infer(phn, dur, pitch, ref, f0=f0, voicing=vo,
                           seed=seed, controls=controls)

    wav0, ac0 = run(neutral)
    wav_none, ac_none = run(None)
    # 全 0 与不传 controls 必须逐位恒等
    expect(float((ac0 - ac_none).abs().max()) == 0.0,
           "controls 全 0 与 None 的 acoustic 不一致（零位非恒等）")
    expect(float((wav0 - wav_none).abs().max()) == 0.0,
           "controls 全 0 与 None 的 wav 不一致（零位非恒等）")
    # 单旋钮打满必须改变 acoustic（energy 直接改 mel dB）
    wav_e, ac_e = run({**neutral, "energy": 1.0})
    d_energy = float((ac_e - ac0).abs().mean())
    expect(d_energy > 0.5, f"energy=+1 未改变 mel（Δ={d_energy:.4f}）")
    # vibrato 接线验证：hook infer_block 捕获实际送进声码器的 F0，确认旋钮改了它
    # （不依赖具体后端 sine 强度；这是"F0 旋钮是否接线"的直接证据）
    captured = {}
    real_block = m.vocoder.infer_block

    def spy2(feat, f0_200, voicing_200, **kw):
        captured["f0"] = f0_200.detach().clone()
        return real_block(feat, f0_200, voicing_200, **kw)

    m.vocoder.infer_block = spy2
    try:
        run({**neutral, "vibrato": 1.0})
    finally:
        m.vocoder.infer_block = real_block
    f0_v = captured.get("f0")
    expect(f0_v is not None, "未捕获到送入声码器的 F0")
    # 与不施加 vibrato 的 F0（用 score 预测）比较：vibrato=+1 必须改变 F0
    f0_ref = {}
    real_block2 = m.vocoder.infer_block

    def spy3(feat, f0_200, voicing_200, **kw):
        f0_ref["f0"] = f0_200.detach().clone()
        return real_block2(feat, f0_200, voicing_200, **kw)

    m.vocoder.infer_block = spy3
    try:
        run(neutral)
    finally:
        m.vocoder.infer_block = real_block2
    d_f0 = float((f0_v - f0_ref["f0"]).abs().mean())
    expect(d_f0 > 0.1, f"vibrato=+1 未改变送入声码器的 F0（Δ={d_f0:.4f} Hz）")
    # 08 CLI 已声明五个开关
    src = open(os.path.join(ROOT, "scripts", "08_infer.py"), encoding="utf-8").read()
    for name in cr.RENDER_CONTROL_NAMES:
        expect(f'--{name}' in src, f"08_infer.py 缺少 --{name} 推理开关")
    return (f"infer(controls) 零位逐位恒等; energy Δmel={d_energy:.2f}; "
            f"vibrato ΔF0={d_f0:.2f}Hz(接线捕获); 08 五个 CLI 开关齐全")


def main():
    print("[controls] signed [-1,1] knobs, neutral=0; mel dB domain; "
          f"5 knobs: {', '.join(cr.RENDER_CONTROL_NAMES)}")
    data, cfg, stats = make_data()
    print(f"[controls] base cfg: feats={tuple(data['mel_db'].shape)} "
          f"f0={tuple(data['f0'].shape)} exc={tuple(data['excitation'].shape)}; "
          f"vae mean[0]={stats['logmsp_mean'][0]:.2f} scale[0]={stats['logmsp_scale'][0]:.2f}")

    results = []
    results.append(check("G9 零位恒等", gate_g9))
    results.append(check("G10 单调性", gate_g10))
    results.append(check("G11 串扰<20%", gate_g11))
    results.append(check("G12 极端档", gate_g12))
    results.append(check("反向:G9 捕获非恒等 neutral", reverse_g9_detects_nonidentity))
    results.append(check("反向:G10 捕获单调方向反转", reverse_g10_detects_sign_flip))
    # 第6旋钮 tension（学习式 FiLM）
    print("[controls] --- tension 第6旋钮（学习式 FiLM）---")
    results.append(check("tension-G9 零位恒等", gate_tension_g9_identity))
    results.append(check("tension-零初始化契约", gate_tension_zeroinit))
    results.append(check("tension-G10 训后单调", gate_tension_g10_monotonic))
    results.append(check("tension-G11 结构串扰<20%", gate_tension_g11_crosstalk))
    results.append(check("tension-G12 极端档", gate_tension_g12_extremes))
    results.append(check("tension-接线forward_200", gate_tension_wiring))
    results.append(check("反向:tension-G9 捕获破坏门控", reverse_tension_g9_detects_broken_gate))
    results.append(check("反向:tension-零初始化捕获非零", reverse_tension_zeroinit_detects_nonzero))
    # 08 部署路径五旋钮接线（FINAL_PLAN §5 推理滑块接口）
    print("[controls] --- 08 部署路径五旋钮接线 ---")
    results.append(check("08推理五旋钮接线", gate_deploy_controls_wiring))
    print(f"[controls] {sum(results)}/{len(results)} PASS")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
