"""轻量 LoRA：对 Conv1d 注入低秩增量，合并后推理零额外开销。

- 仅训练 A/B 矩阵，base 权重冻结；forward 时 W x + (alpha/r) * B(A x)。
- merge() 把增量折进 base 权重，供部署端导出无 LoRA 的标准权重。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRAConv1d(nn.Module):
    """包装一个 nn.Conv1d，注入 LoRA 低秩分支。"""

    def __init__(self, conv: nn.Conv1d, rank: int = 8, alpha: float = 16.0, freeze_base: bool = True):
        super().__init__()
        self.base = conv
        self.rank = int(rank)
        self.scaling = float(alpha) / max(1, self.rank)
        in_ch, out_ch, k = conv.in_channels, conv.out_channels, conv.kernel_size[0]
        # A 必须与 base 用同样的 padding/dilation，否则 merge 时算出的 delta 无法
        # 还原膨胀卷积的等效权重（官方 filter block 有 dilation=3/5/7）。
        pad = conv.padding[0] if isinstance(conv.padding, tuple) else int(conv.padding)
        dil = conv.dilation[0] if isinstance(conv.dilation, tuple) else int(conv.dilation)
        self.lora_a = nn.Conv1d(in_ch, self.rank, k, padding=pad, dilation=dil, bias=False)
        self.lora_b = nn.Conv1d(self.rank, out_ch, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_b.weight)
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)

    def forward(self, x):
        base_out = self.base(x)
        lora_out = self.lora_b(self.lora_a(x)) * self.scaling
        return base_out + lora_out

    def merge(self):
        """把 LoRA 增量合并进 base；调用后 lora 分支输出置零。

        官方 SiFi-GAN 全 conv 带 weight_norm，base.weight 是只读 property，
        需把增量折回 weight_v / weight_g（令 g=||W||、v=W 即可精确还原 W）。
        """
        with torch.no_grad():
            a_w = self.lora_a.weight
            b_w = self.lora_b.weight
            k = self.base.kernel_size[0]
            # base.weight: [out, in, k]; LoRA: B[out, r, 1] @ A[r, in, k]
            delta = torch.einsum("or,rik->oik", b_w[:, :, 0], a_w) * self.scaling
            # A 与 base 同 padding/dilation，delta 可精确折叠进 base 权重
            delta = delta[:, :, :k]
            if hasattr(self.base, "weight_g") and hasattr(self.base, "weight_v"):
                new_w = self.base.weight.detach() + delta
                self.base.weight_v.copy_(new_w)
                self.base.weight_g.copy_(
                    torch.linalg.vector_norm(new_w.detach(), dim=tuple(range(1, new_w.dim())),
                                             keepdim=True)
                )
            else:
                self.base.weight.add_(delta)
        nn.init.zeros_(self.lora_b.weight)


def inject_lora_conv(module: nn.Module, targets: list[str], rank: int, alpha: float,
                     freeze_base: bool = True, log=print) -> int:
    """把 module 中名字含任一 target 子串的 Conv1d 替换为 LoRAConv1d。返回注入数量。

    freeze_base=False 用于"无预训练权重"场景：此时 base 也要参与训练，
    否则 base 随机初始化且永久冻结，等价于把该层锁死。
    """
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv1d) and any(t in name for t in targets):
            setattr(module, name, LoRAConv1d(child, rank, alpha, freeze_base=freeze_base))
            n += 1
        else:
            n += inject_lora_conv(child, targets, rank, alpha, freeze_base, log)
    return n


def inject_lora_by_path(module: nn.Module, patterns: list[str], rank: int, alpha: float,
                        freeze_base: bool = True) -> int:
    """按完整模块路径（正则 search）注入 LoRA，用于官方 `fn.blocks.N.convs1.K.1` 这类深层 conv。

    先快照目标再替换，避免把自己新建的 lora_a / lora_b 也当成目标。
    """
    import re
    targets = [
        (name, m) for name, m in list(module.named_modules())
        if isinstance(m, nn.Conv1d) and any(re.search(p, name) for p in patterns)
    ]
    n = 0
    for name, conv in targets:
        parent_path, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        setattr(parent, attr, LoRAConv1d(conv, rank, alpha, freeze_base=freeze_base))
        n += 1
    return n


def lora_key_aliases(state_keys) -> dict:
    """`x.base.weight_g/v` -> `x.weight_g/v`；把官方权重键名映射到 LoRA 包装后的模型。"""
    aliases = {}
    for k in state_keys:
        if ".base." in k:
            aliases[k.replace(".base.", ".")] = k
    return aliases


def lora_parameters(module: nn.Module):
    return [p for n, p in module.named_parameters() if ("lora_a" in n or "lora_b" in n)]


def merge_lora(module: nn.Module):
    cnt = 0
    for m in module.modules():
        if isinstance(m, LoRAConv1d):
            m.merge()
            cnt += 1
    return cnt
