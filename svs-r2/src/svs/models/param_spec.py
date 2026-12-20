"""控制参数契约骨架（第四轮专家建议 2026-12-17）。

设计原则：用户可调参数数量可以很多（40+），但真正由声学模型学习/消费的底层条件
必须少而明确；能用确定性 DSP/参数编译解决的（Gain、F0 曲线、颤音、音素时间、
Brightness 等）不交给神经网络。本表只定义参数语义/执行层/锁定/支持状态，
未通过训练与输出侧验收的参数一律 supported=False，不得对外宣称可用。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    unit: str
    minimum: float
    maximum: float
    neutral: float
    scope: tuple[str, ...] = ("phrase", "note", "frame")
    execution_layer: str = "L2"
    interpolation: str = "monotone"
    supported: bool = True
    requires_trained_adapter: bool = False
    affects_physical_f0: bool = False
    note: str = ""


PARAM_SPECS = {
    # ---- L5 波形后处理（不需要重跑声学模型） ----
    "gain_db": ParameterSpec(
        "gain_db", "dB", -60.0, 24.0, 0.0, ("project", "track", "phrase", "frame"),
        "L5_waveform", "linear", True, False, False,
        "纯输出音量；与 effort/tension 物理分离"),
    # ---- L3 mel 域确定性 DSP（当前已实现） ----
    "brightness": ParameterSpec(
        "brightness", "signed[-1,1]", -1.0, 1.0, 0.0, ("track", "phrase", "frame"),
        "L3_mel", "monotone", True, False, False, "平滑谱倾斜 + 能量守恒补偿"),
    "formant": ParameterSpec(
        "formant", "signed[-1,1]", -1.0, 1.0, 0.0, ("track", "phrase", "frame"),
        "L3_mel", "monotone", True, False, False, "平滑包络平移 + 帧均值守恒"),
    # ---- L1 确定性 F0 / 颤音 ----
    "vibrato": ParameterSpec(
        "vibrato", "signed[-1,1]", -1.0, 1.0, 0.0, ("phrase", "note", "frame"),
        "L1_f0", "monotone", True, False, True, "确定 cents 调制；不改变 average pitch"),
    "energy": ParameterSpec(
        "energy", "signed[-1,1]", -1.0, 1.0, 0.0, ("track", "phrase", "frame"),
        "L3_mel", "monotone", True, False, False,
        "旧 mel(dB) 能量旋钮兼容保留；新语义应拆为 gain_db + effort（effort 未验收）"),
    "pitch_deviation": ParameterSpec(
        "pitch_deviation", "cents", -1200.0, 1200.0, 0.0, ("note", "frame"),
        "L1_f0", "linear", False, False, True, "相对谱面音高曲线（CLI/曲线接口未实现，标为不可用）"),
    "portamento": ParameterSpec(
        "portamento", "ms", 0.0, 500.0, 0.0, ("note", "frame"),
        "L1_f0", "linear", False, False, True, "滑音时机/曲线（预留）"),
    # ---- L4 激励/声码器域 ----
    "breathiness": ParameterSpec(
        "breathiness", "signed[-1,1]", -1.0, 1.0, 0.0, ("track", "phrase", "frame"),
        "L4_excitation", "monotone", True, False, False,
        "等功率噪声混合；V1 仍非独立 aspiration/periodicity 分解"),
    # ---- L2 声学可控但需训练/输出侧验收 ----
    "tension": ParameterSpec(
        "tension", "signed[-1,1]", -1.0, 1.0, 0.0, ("track", "phrase", "frame"),
        "L2_acoustic", "monotone", False, True, False,
        "StyleCondition FiLM 已实现但默认关闭，输出侧尚未验收"),
    "effort": ParameterSpec(
        "effort", "signed[-1,1]", -1.0, 1.0, 0.0, ("track", "phrase", "frame"),
        "L2_acoustic", "monotone", False, True, False,
        "发声力度；需要声学条件/监督，替代旧 energy 语义"),
    "voicing": ParameterSpec(
        "voicing", "signed[-1,1]", -1.0, 1.0, 0.0, ("phrase", "frame"),
        "L4_excitation", "monotone", False, True, False,
        "周期发声保留量；需与 VUV 策略分离并验证冻结声码器响应"),
    "tone_shift": ParameterSpec(
        "tone_shift", "semitone", -6.0, 6.0, 0.0, ("track", "phrase", "note"),
        "L2_acoustic", "monotone", False, True, False,
        "声区倾向，不改变 physical F0；需双音高轨监督/校准"),
    "mouth_opening": ParameterSpec(
        "mouth_opening", "signed[-1,1]", -1.0, 1.0, 0.0, ("phrase", "frame"),
        "L2_acoustic", "monotone", False, True, False,
        "元音相关声道开口，不可用统一 formant shift 替代"),
    "articulation_strength": ParameterSpec(
        "articulation_strength", "signed[-1,1]", -1.0, 1.0, 0.0, ("note", "phoneme"),
        "L2_acoustic", "monotone", False, True, False, "音素执行强度"),
    "attack_strength": ParameterSpec(
        "attack_strength", "signed[-1,1]", -1.0, 1.0, 0.0, ("note", "event"),
        "L2_acoustic", "monotone", False, True, False, "起音/爆破事件强度"),
    "release_strength": ParameterSpec(
        "release_strength", "signed[-1,1]", -1.0, 1.0, 0.0, ("note", "event"),
        "L2_acoustic", "monotone", False, True, False, "尾音释放/收束强度"),
    "roughness": ParameterSpec(
        "roughness", "signed[-1,1]", -1.0, 1.0, 0.0, ("phrase", "frame"),
        "L4_excitation", "monotone", False, True, False, "粗糙度/次谐波（V2）"),
}

SUPPORTED_PARAMETERS = tuple(k for k, v in PARAM_SPECS.items() if v.supported)


def get_spec(name: str) -> ParameterSpec:
    if name not in PARAM_SPECS:
        raise KeyError(f"未知控制参数 {name!r}；可选 {sorted(PARAM_SPECS)}")
    return PARAM_SPECS[name]


def assert_supported(name: str):
    """训练/验收前保护：未验收参数不得作为可用控制对外宣称。"""
    spec = get_spec(name)
    if not spec.supported:
        raise ValueError(f"参数 {name!r} 尚未通过训练/输出侧验收（supported=False；"
                         f"requires_trained_adapter={spec.requires_trained_adapter}）")
    return spec
