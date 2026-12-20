"""SingerIdentityPipeline V2 核心包（方案 docs/exp_spk-encoder_plan.md）。

模块划分：
- ``config``          : speaker.route 配置解析、校验、权重 lock 与 checkpoint 身份契约；
- ``backend``         : 冻结预训练编码器（ERes2NetV2 / CAM++ / ECAPA）+ 16k Kaldi FBank；
- ``frontend``        : 参考音频读取与抗混叠重采样；
- ``projection``      : IdentityBridge（192→256 等距 + 零初始化低秩残差）；
- ``domain_adapter``  : SingingDomainAdapter（可选歌声域残差，默认关闭）；
- ``enrollment``      : 多参考聚合、候选窗选择、训练期参考池选择；
- ``cache``           : FP32 原始 embedding 缓存与版本契约。
"""
from .config import (
    CACHE_SCHEMA_VERSION,
    DOMAIN_ADAPTER_VERSION,
    FRONTEND_VERSION,
    IDENTITY_BRIDGE_VERSION,
    ROUTE_LEGACY,
    ROUTE_PRETRAINED,
    get_speaker_cfg,
    speaker_contract,
    validate_speaker_config,
    verify_weight_file,
)

__all__ = [
    "CACHE_SCHEMA_VERSION",
    "DOMAIN_ADAPTER_VERSION",
    "FRONTEND_VERSION",
    "IDENTITY_BRIDGE_VERSION",
    "ROUTE_LEGACY",
    "ROUTE_PRETRAINED",
    "get_speaker_cfg",
    "speaker_contract",
    "validate_speaker_config",
    "verify_weight_file",
]
