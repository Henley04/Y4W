#!/usr/bin/env python3
"""Step 00b（离线）：为 48 kHz 高频补全准备真实源波形缓存。

输入 manifest（JSONL，每条含 audio_path）→ 用 torchaudio windowed-sinc 把音频
重采样到 48 kHz → 写 npz，增加 `wav_48k` 字段（[T48] float32，与 24k 主干 wav
按时间起点对齐）。若条目带 feature_path 且该 npz 已存在，就在原 npz 上**增加字段**；
否则在 --out/npz/ 下新建只含 wav_48k 的缓存，并写出 manifest_48k.jsonl 供下游检索。

真实 800h 流程：audio_path 应指向**源分离模型（如 Demucs / BS-RoFormer 等）输出的
独唱干声**，再由本脚本做 44.1 kHz → 48 kHz 的 sinc 重采样与落盘。本脚本只负责
采样率对齐和缓存写入，不内置源分离模型，以免引入新的重依赖；分离步骤请接你自己的
模型/服务（本脚本不伪造真实高频）。

--dry-run 只打印计划（不读音频、不写文件）；--smoke 用内存正弦波代替真实音频，
仅验证字段与写盘链路，绝不可当作训练监督。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

try:
    from torchaudio.functional import resample as _ta_resample
except Exception:                                    # 环境相关：缺 torchaudio 时走线性回退
    _ta_resample = None

BASE_SR = 24000                                      # 24k 主干（cfg.audio.sample_rate）
HF_SR = 48000


def resample_to_hf(wav_np, src_sr, dst_sr=HF_SR):
    """[T] float32 波形重采样到 48 kHz：sinc 抗混叠；失败退回线性并告警。"""
    wav = np.asarray(wav_np, dtype=np.float32).reshape(-1)
    if int(src_sr) == int(dst_sr):
        return wav.copy()
    # F.interpolate(mode="linear") 要求 3D [N,C,L]，2D [1,T] 会抛 NotImplementedError。
    x = torch.from_numpy(wav).reshape(1, 1, -1)
    if _ta_resample is not None:
        try:
            y = _ta_resample(x, int(src_sr), int(dst_sr), resampling_method="sinc_interp_hann")
            return y.reshape(-1).numpy().astype(np.float32)
        except Exception as exc:
            warnings.warn(f"[48k] torchaudio sinc 重采样失败({exc})；改用线性插值回退")
    n = max(1, int(round(x.shape[-1] * int(dst_sr) / float(src_sr))))
    y = F.interpolate(x, size=n, mode="linear", align_corners=False)
    return y.reshape(-1).numpy().astype(np.float32)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=None, help="输入音频清单 JSONL（每条含 audio_path）")
    p.add_argument("--out", default="outputs/features_48k", help="输出目录")
    p.add_argument("--target-sr", type=int, default=HF_SR, help="目标采样率（默认 48000）")
    p.add_argument("--dry-run", action="store_true", help="只打印计划，不读音频、不写文件")
    p.add_argument("--smoke", action="store_true", help="用内存正弦波代替真实音频，仅验证写盘链路")
    p.add_argument("--n-items", type=int, default=2, help="--smoke 的样本数")
    p.add_argument("--no-align", action="store_true", help="不把 wav_48k 裁到与 wav 对齐的长度")
    args = p.parse_args()

    if args.smoke:
        items = [
            {"id": f"smoke_{i:05d}", "audio_path": "<memory>", "singer_id": 0}
            for i in range(args.n_items)
        ]
    else:
        if not args.manifest:
            p.error("真实模式需要 --manifest（JSONL，每条含 audio_path）")
        items = read_jsonl(args.manifest)
        if not items:
            p.error(f"清单为空: {args.manifest}")

    feat_dir = os.path.join(args.out, "npz")
    out_items = []
    for i, it in enumerate(items):
        audio_path = it.get("audio_path")
        if not audio_path and not args.smoke:
            print(f"[48k][warn] 第 {i} 条缺 audio_path，跳过")
            continue
        item_id = str(it.get("id") or f"item_{i:05d}").replace("/", "_")
        feature_path = it.get("feature_path")
        if args.smoke:
            feature_path = None                      # smoke 绝不覆盖真实特征 npz
        if feature_path and os.path.exists(feature_path):
            target = feature_path                    # 已有特征 npz：增加 wav_48k 字段
            mode = "augment"
        else:
            target = os.path.join(feat_dir, f"{item_id}.npz")
            mode = "new"
        if args.dry_run:
            print(f"[48k][dry-run] {item_id}: {audio_path} -> {target} ({mode})")
            continue
        try:
            if args.smoke:
                n = int(0.2 * 44100)
                tt = np.arange(n) / 44100.0
                wav = (0.2 * np.sin(2 * np.pi * 220.0 * tt)).astype(np.float32)
                src_sr = 44100                       # 故意用非 24k 源验证 sinc 路径
            else:
                wav, src_sr = sf.read(audio_path, dtype="float32", always_2d=True)
                if wav.ndim == 2:
                    wav = wav.mean(1)

            # 第七轮 Q8：长曲分段后，48k 监督必须与 24k 主干 wav 同源同段。
            # 若 feature npz 已带 24k wav 与 start_sample，则以该 wav 为基准直接
            # 上采样到 48k（最稳，零起点歧义）；否则回退按 start_sample 从源曲截取。
            d = {}
            if feature_path and os.path.exists(feature_path):
                with np.load(feature_path, allow_pickle=False) as z:
                    d = {k: z[k] for k in z.files}
            if args.smoke:
                wav48 = resample_to_hf(wav, src_sr, args.target_sr)
            elif "wav" in d:
                # 第八轮 F1（P1）：24k 主干 wav 在 12 kHz 以上能量恒为 0（重采样时
                # 已抗混叠滤掉），直接把它上采样到 48k 得到的是「零高频」监督 ——
                # 11 的零初始化生成器 loss=0、无梯度，学到「不补高频」，而 08 仍
                # 报告 highfreq_trained=true（静默能力虚报）。
                # 修：源采样率高于 24k 且有分段起点时，从原始源音频按同一时间段
                # 截取并重采样到 48k，保留真实 12–24 kHz 分量；仅当源本身是 24k
                # （无高频可提供）或缺起点元数据时，才退回 24k 上采样。
                start24 = int(it.get("start_sample", d.get("start_sample", -1)))
                seg24 = int(it.get("seg_samples", d.get("seg_samples", 0)))
                use_src = (src_sr > BASE_SR and start24 >= 0
                           and audio_path and os.path.exists(audio_path))
                if use_src:
                    start_src = int(round(start24 * float(src_sr) / BASE_SR))
                    n_src = (int(round(seg24 * float(src_sr) / BASE_SR)) if seg24 > 0
                             else max(1, len(wav) - start_src))
                    seg_src = wav[start_src:start_src + n_src]
                    if seg_src.size == 0:
                        seg_src = wav[start_src:]
                    wav48 = resample_to_hf(seg_src, src_sr, args.target_sr)
                    # 频谱门（告警级）：若源声称高于 24k 却几乎没有 12k+ 能量，
                    # 说明源音频本身高频为空，48k 旁路无监督价值，需人工确认。
                    try:
                        _pw = np.abs(np.fft.rfft(wav48.astype(np.float64))) ** 2
                        _fr = np.fft.rfftfreq(wav48.size, 1.0 / int(args.target_sr))
                        _tot = float(_pw.sum())
                        hf_frac = float(_pw[_fr >= 12000].sum() / _tot) if _tot > 0 else 0.0
                        if hf_frac < 1e-4:
                            print(f"[48k][WARN] {item_id} 源 {src_sr}Hz 但 12k+ 能量占比 "
                                  f"{hf_frac:.2e}（源高频可能为空，48k 旁路监督无效）",
                                  file=sys.stderr)
                    except Exception:
                        pass
                else:
                    # 源本身就是 24k（无高频可提供）或缺起点：退回同源上采样。
                    wav24 = np.asarray(d["wav"], dtype=np.float32).reshape(-1)
                    wav48 = resample_to_hf(wav24, BASE_SR, args.target_sr)
            elif "start_sample" in it or "start_sample" in d:
                # 只有元数据、无 24k wav：把源曲重采样到 24k 后按起点截取。
                start = int(it.get("start_sample", d.get("start_sample", 0)))
                wav24_full = resample_to_hf(wav, src_sr, BASE_SR)
                seg_n = int(it.get("seg_samples", d.get("seg_samples", 0)))
                if seg_n <= 0:
                    seg_n = max(1, wav24_full.size - start)
                wav24 = wav24_full[start:start + seg_n]
                wav48 = resample_to_hf(wav24, BASE_SR, args.target_sr)
            else:
                # 旧清单无分段信息：保持旧行为（整曲头对齐，仅首段正确）。
                if "start_sample" not in it:
                    print(f"[48k][warn] {item_id} 无 start_sample：长曲分段可能有起点错位",
                          file=sys.stderr)
                wav48 = resample_to_hf(wav, src_sr, args.target_sr)
            if not args.no_align and "wav" in d:
                # 24k 主干 wav 已按 max_frames 裁剪；48k 应为其 target_sr/BASE_SR 倍
                n24 = int(np.asarray(d["wav"]).reshape(-1).shape[0])
                want = int(round(n24 * args.target_sr / float(BASE_SR)))
                if wav48.size < want:
                    wav48 = np.pad(wav48, (0, want - wav48.size))
                else:
                    wav48 = wav48[:want]
            d["wav_48k"] = wav48.astype(np.float32)
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            np.savez_compressed(target, **d)
            out_items.append({
                "id": item_id,
                "audio_path": audio_path,
                "singer_id": it.get("singer_id", 0),
                "feature_path": target,
                "wav_48k_sr": int(args.target_sr),
            })
            print(f"[48k] {item_id}: {audio_path} -> {target} "
                  f"({src_sr}->{args.target_sr} Hz, {wav48.size} samples, {mode})")
        except Exception as exc:
            raise SystemExit(f"[48k] 处理失败 {audio_path}: {exc}") from exc

    if args.dry_run:
        print(f"[48k][dry-run] 共 {len(items)} 条，未写任何文件")
        return
    out_manifest = os.path.join(args.out, "manifest_48k.jsonl")
    os.makedirs(args.out, exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8") as fh:
        for it in out_items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[48k] 写出 {len(out_items)} 条 -> {out_manifest}")


if __name__ == "__main__":
    main()
