# VAE-SiFiGAN（vendored 副本）

本项目 vendored 的 VAE-SiFiGAN 声码器后端，源码原样来自上游仓库，未做改动。

- **来源**：https://github.com/zodiac-18/VAE-SiFiGAN
- **许可证**：MIT（见本目录 `LICENSE`；上游版权：Copyright (c) 2022 Reo YONEYAMA, Copyright (c) 2026 Kenichi OGITA）
- **作者**：Kenichi Ogita（Nagoya University）
- **上游 README**：见 `README.upstream.md`

## 用途

本副本作为本项目的**声码器后端**，将声学模型输出的 80 维 log-mel 频谱（dB）配合连续 F0 合成为波形。

- **输入**：80 维 log-mel（dB）+ 连续 F0
- **输出**：24 kHz 波形
- **模型规模**：20.68M 参数

## 文件布局

```
third_party/vaesifigan/
├── LICENSE               # MIT 许可证
├── README.md             # 本说明
├── README.upstream.md    # 上游 README 原样副本
└── vaesifigan/           # 上游 Python 包（bin/ layers/ models/ utils/）
```

## 预训练权重

权重文件放置在 `pretrained/vaesifigan/vaesifigan.pkl`（约 80 MB，含 config + model 的 torch pkl，可用 `torch.load(..., weights_only=True)` 加载）。

该权重**不入库**，已由根目录 `.gitignore` 中的 `pretrained/vaesifigan/` 排除；本目录源码正常入库。

## 依赖

特征提取依赖 `librosa>=0.10`，已追加到根目录 `requirements.txt`。
