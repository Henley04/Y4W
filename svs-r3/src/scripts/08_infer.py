#!/usr/bin/env python3
"""部署推理：实时学生路径（无 SSL 编码器 / 无入口判别器 / 无不确定度头 / 无扩散）。

同时报告 CPU 端到端 RTF 与上线模块清单；分块实时 MIDI 使用 infer_block + 左右前缀上下文 + 全局相位 + 直接拼接。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

from scripts_common import add_common_args, build, default_out
from svs.utils.audio import save_wav
from svs.utils.cache import RenderCache


def high_content_ratio(x, sr: int, cutoff: float = 12000.0) -> float:
    """粗略估计 cutoff 以上能量占比，用于判断输出是否真有高频内容。"""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, 1.0 / sr)
    total = float(power.sum())
    return float(power[freqs >= cutoff].sum() / total) if total > 0 else 0.0


# 部署批次的唯一白名单：严禁加入 f0/voicing（它们是训练/合成 GT，不是谱面）。
# 抽成函数供 smoke 门直接测行为，避免只靠源码文本匹配守护此契约。
INFER_KEYS = ("phn_id", "phn_dur", "note_pitch", "ref_mel")


def build_infer_batch(item):
    """从 dataset 样本构造部署批次；刻意不传 f0/voicing，保证 F0 来源受控。"""
    return {k: torch.as_tensor(item[k])[None] for k in INFER_KEYS}


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    p.add_argument("--chunk", type=int, default=0,
                   help=">0 时按该 mel 帧块长演示分块渲染（左右前缀上下文 + 全局相位 + 直接拼接）")
    p.add_argument("--phrase-mode", action="store_true",
                   help="乐句级确定性渲染（第四轮 Production 模式）：按谱面静音分句、逐句独立渲染并缓存；"
                        "不与整句模式逐位等价；需 highfreq 关闭")
    p.add_argument("--src-48k", default=None,
                   help="可选：源音频 wav 路径，启用高频旁路的有源模式（自动重采样到 48 kHz）")
    p.add_argument("--tension", type=float, default=0.0,
                   help="第6旋钮 tension（signed [-1,1]，默认 0 恒等）；需 use_style_condition=true 才生效")
    p.add_argument("--strict-pitch", action="store_true",
                   help="严格模式：音高严格等于谱面 note_pitch（忽略学到的 ±2 半音 F0 偏移）；"
                        "颤音/滑音仍可由 --vibrato 在推理期施加")
    p.add_argument("--f0-mode", choices=["strict", "assisted", "natural"], default=None,
                   help="F0 残差权限三档（专家建议 2026-12-16）：strict=0 / assisted=±25c / natural=±50c；缺省用 cfg.model.f0_mode")
    p.add_argument("--gain-db", type=float, default=0.0,
                   help="波形域精确增益（dB，Gain 与 Vocal Effort 分离；default 0 恒等）")
    p.add_argument("--use-pred-dur", action="store_true",
                   help="自动模式：用模型预测的时长代替外部 phn_dur 展开（时长预测头默认建议，方案§6）")
    p.add_argument("--ref-audio", default=None,
                   help="speaker.route=pretrained_external 部署：参考音频路径（任意受支持采样率）；"
                        "导入时运行冻结身份编码器一次并缓存 Singer Profile")
    p.add_argument("--ref-embedding", default=None,
                   help="speaker.route=pretrained_external 部署：预提取的 192 维原始身份向量 .npy"
                        "（已有 speaker cache 时跳过编码器）")
    # 五个确定性 DSP 旋钮（signed [-1,1]，默认 0 恒等）——推理滑块接口（FINAL_PLAN §5）
    p.add_argument("--energy", type=float, default=0.0, help="能量旋钮 signed [-1,1]，作用于 80维 mel(dB)")
    p.add_argument("--brightness", type=float, default=0.0, help="亮度旋钮 signed [-1,1]，mel 谱倾斜")
    p.add_argument("--formant", type=float, default=0.0, help="共振峰旋钮 signed [-1,1]，mel 轴平移")
    p.add_argument("--vibrato", type=float, default=0.0, help="颤音旋钮 signed [-1,1]，F0 cents 调制")
    p.add_argument("--breathiness", type=float, default=0.0,
                   help="气声旋钮 signed [-1,1]，VAE 声码器激励 sine/noise 调制；其它后端忽略")
    args = p.parse_args()
    if args.phrase_mode and (args.chunk > 0 or args.src_48k):
        p.error("--phrase-mode 暂不支持 --chunk 或 --src-48k（48k 旁路）；请使用整句模式")
    # 部署路径：vae_sifigan 拿不到 VAE 统计量时 build() 硬失败（H2），
    # 绝不静默回退 0/1（那会让 normalized(≈0) 被当 dB → 满量程噪声，静默错音频）。
    cfg, dataset, loader, model = build(args, deploy=True)  # build() 内已按 --ckpt 加载，勿重复加载
    speaker_route = str(getattr(model, "speaker_route", "legacy"))
    # 与 SVSSystem._infer_impl 同口径的 duration 门：strict_render_uses_input_duration
    # 或 auto_duration=false 时屏蔽 --use-pred-dur；整句、分块与报告统一用生效值。
    tr_cfg = getattr(cfg, "train", None)
    strict_dur = bool(getattr(tr_cfg, "strict_render_uses_input_duration", False))
    auto_dur = bool(getattr(tr_cfg, "auto_duration", True))
    effective_pred_dur = bool(args.use_pred_dur) and (not strict_dur) and auto_dur
    if args.use_pred_dur and not effective_pred_dur:
        print(f"[infer] --use-pred-dur 被 duration 门屏蔽（strict_render_uses_input_duration={strict_dur}, "
              f"auto_duration={auto_dur}），使用输入时长")
    # --seed 由 add_common_args 提供，build() 已将其写入 cfg.train.seed；
    # 这里取生效值作为声码器噪声种子（未传 --seed 时即 cfg.train.seed 的配置值）。
    noise_seed = int(cfg.train.seed)
    out = default_out(args, "infer")
    os.makedirs(out, exist_ok=True)

    enhancer = getattr(model, "highfreq", None)
    sr_out = 48000 if enhancer is not None else int(cfg.audio.sample_rate)
    src_48k, src_sr = None, None
    if args.src_48k:
        if enhancer is None:
            print("[warn] 当前 highfreq.enabled=false，--src-48k 将被忽略（输出仍为 24 kHz）")
        else:
            data, sr_file = sf.read(args.src_48k, dtype="float32", always_2d=True)
            mono = np.mean(data, axis=1, keepdims=True).T   # [1,1,T]
            src_48k = torch.as_tensor(mono.copy()).float()
            src_sr = int(sr_file)
            cfg.highfreq.src_sample_rate = src_sr          # 44.1k/24k 源由旁路重采样
            print(f"[infer] 源音频 {args.src_48k}: sr={sr_file}, T={src_48k.shape[-1]}")

    # 第八轮 F8（P2）：推理/评测视图必须禁用训练期增广，否则用户谱面被抖动/移调。
    eval_ds = dataset.clone_without_augment() if hasattr(dataset, "clone_without_augment") else dataset
    item = eval_ds[0]
    # 审查 P0（第五轮）：部署 F0 绝不能注入 dataset GT。SVSSystem.infer 的
    # `f0`/`voicing` 参数是「显式覆盖」入口：一旦传入，strict_pitch 分支被
    # bypass，sample.wav 音高 = 合成/训练 GT 而非谱面，--strict-pitch 静默失效
    # （实测：传 GT 时 strict on/off 波形逐位相同；移除后二者不同）。
    # 严格遵循核心目标要求：严格模式音高=谱面、自动模式音高=score.f0_pred。
    batch = build_infer_batch(item)
    # V2 身份路线：部署不从 24k ref_mel 推身份；参考经 16k 前端 + 冻结编码器注册为
    # ref_spk_raw [1,192]（或直接读缓存 .npy）。缺失参考即硬失败，绝不静默回退。
    if speaker_route == "pretrained_external":
        batch.pop("ref_mel", None)
        raw = None
        if args.ref_embedding:
            raw = np.load(args.ref_embedding, allow_pickle=False).astype(np.float32).reshape(-1)
            if raw.shape[0] != 192:
                raise SystemExit(f"[infer][FATAL] --ref-embedding 维度 {raw.shape[0]} != 192")
            ref_source = f"embedding:{args.ref_embedding}"
        elif args.ref_audio:
            from svs.speaker.backend import load_encoder_from_cfg
            from svs.speaker.enrollment import enroll_reference_file
            enc = load_encoder_from_cfg(cfg, device="cpu")
            res = enroll_reference_file(args.ref_audio, enc, cfg.speaker.enrollment)
            raw = res["embedding"].detach().cpu().numpy().astype(np.float32)
            ref_source = (f"audio:{args.ref_audio} (chunks={res['num_chunks']}, "
                          f"span={[(round(a, 2), round(b, 2)) for a, b in res['chunks']]})")
        else:
            raise SystemExit(
                "[infer][FATAL] speaker.route=pretrained_external 需要 --ref-audio <wav> 或 "
                "--ref-embedding <npy>；禁止回退 dataset 的 24k ref_mel")
        if not np.isfinite(raw).all() or float(np.linalg.norm(raw)) < 1e-6:
            raise SystemExit("[infer][FATAL] 注册得到的参考身份向量非法（NaN/Inf/零向量）")
        raw = raw / max(1e-8, float(np.linalg.norm(raw)))
        batch["ref_spk_raw"] = torch.as_tensor(raw, dtype=torch.float32)[None]
        print(f"[infer] 参考身份来源: {ref_source} → ref_spk_raw[1,192]")
    else:
        ref_source = "ref_mel(legacy)"

    controls = {
        "energy": args.energy, "brightness": args.brightness, "formant": args.formant,
        "vibrato": args.vibrato, "breathiness": args.breathiness,
        "gain_db": args.gain_db,
    }
    phrase_info = None
    phrase_cache = RenderCache(max_entries=64) if args.phrase_mode else None
    with torch.inference_mode():
        t0 = time.perf_counter()
        if args.phrase_mode:
            wav, acoustic, phrase_info = model.infer_phrased(
                **batch, seed=noise_seed, tension=args.tension, controls=controls,
                strict_pitch=args.strict_pitch, use_pred_dur=effective_pred_dur,
                f0_mode=args.f0_mode, cache=phrase_cache, return_info=True)
        else:
            wav, acoustic = model.infer(**batch, src_48k=src_48k, src_sample_rate=src_sr,
                                        seed=noise_seed, tension=args.tension, controls=controls,
                                        strict_pitch=args.strict_pitch,
                                        use_pred_dur=effective_pred_dur,
                                        f0_mode=args.f0_mode)
        dt = time.perf_counter() - t0
    audio_sec = wav.shape[-1] / sr_out
    rtf = dt / max(audio_sec, 1e-8)

    # 报告与真实生效模式一致：有源时借源高频；无源且未训练则实际不补高频
    hf_trained = bool(getattr(enhancer, "hf_trained", False))
    hf_mode = enhancer.resolve_mode(src_48k) if enhancer is not None else "disabled"

    def hf_source(mode: str) -> str:
        if enhancer is None or mode == "disabled":
            return "none"
        if mode == "source":
            return "src"
        return "generator" if hf_trained else "none"

    if hf_mode in ("generator", "generator_fallback") and not hf_trained:
        print("[warn] 无源高频生成器未训练，当前不补高频（输出为 24k 上采样）")

    save_wav(os.path.join(out, "sample.wav"), wav[0, 0], sr_out)
    np.save(os.path.join(out, "acoustic.npy"), acoustic[0].detach().cpu().numpy())
    report = {
        "audio_seconds": round(audio_sec, 4),
        "elapsed_seconds": round(dt, 4),
        "RTF": round(rtf, 4),
        "noise_seed": noise_seed,
        "render_mode": "phrase_deterministic" if args.phrase_mode else "strict_full",
        "tension": args.tension,
        "strict_pitch": bool(args.strict_pitch),
        "f0_mode": ("strict" if args.strict_pitch else (args.f0_mode or getattr(cfg.model, "f0_mode", "assisted"))),
        "use_pred_dur": bool(effective_pred_dur),
        "use_pred_dur_requested": bool(args.use_pred_dur),
        # 第五轮 P0：显式报告 F0 来源，杜绝「传了 GT 却声称严格模式」的假象。
        "f0_source": ("score.pitch_frames (谱面严格)"
                      if (args.strict_pitch or args.f0_mode == "strict")
                      else (f"score.f0_pred (钳制 ±{ {'assisted':25,'natural':50}.get(args.f0_mode or getattr(cfg.model,'f0_mode','assisted'),25)} cents)"
                            if (args.f0_mode or getattr(cfg.model, "f0_mode", None)) in ("assisted", "natural")
                            else "score.f0_pred (学习式)")),
        "gain_db": args.gain_db,
        "controls": controls,
        "style_condition_enabled": bool(getattr(model.decoder, "use_style_condition", False)),
        "output_sample_rate": sr_out,
        "highfreq_mode": hf_mode,
        "highfreq_trained": hf_trained,
        "highfreq_source": hf_source(hf_mode),
        "highfreq_high_content": round(
            high_content_ratio(wav[0, 0].detach().cpu().numpy(), sr_out), 6),
        # 第七轮 Q15：由实际张量形状与配置生成，不再写死 80 维 VAE-SiFiGAN
        # （smoke 用 8 维 + sifigan，旧报告与 acoustic.npy 形状自相矛盾）。
        "feature_domain": f"log-mel {int(acoustic.shape[1])}-dim "
                          f"({'VAE-SiFiGAN' if str(getattr(cfg.vocoder, 'arch', '')) == 'vae_sifigan' else getattr(cfg.vocoder, 'arch', 'sifigan')}, dB)",
        "vocoder_arch": getattr(cfg.vocoder, "arch", "sifigan"),
        "speaker_route": speaker_route,
        "ref_source": ref_source,
        "identity_backend": (str(cfg.speaker.backend)
                             if speaker_route == "pretrained_external" else "legacy_self_supervised"),
        "deploy_modules": [type(m).__name__ for m in model.deploy_modules()],
        "excluded": ["AudioEntry", "EntryDiscriminator", "VocoderDiscriminator", "uncertainty_head", "residual_diffusion"],
        "note": "CPU 冒烟数值，不是 GPU 验收跑分",
    }
    if phrase_info is not None:
        report["phrase_render"] = phrase_info
        report["phrase_cache"] = "ephemeral_process_local（跨进程复用需编辑器侧持有 RenderCache）"
    if args.chunk > 0:
        # 分块实时渲染：前缀上下文生成 + 全局相位 + 直接拼接，严格时长守恒。
        # 不做任何跨块互相关对齐（那会把不同时间段的波形错位并抹掉瞬态，见 FINAL_PLAN §9）。
        # 第七轮审查 Q9（P1）：SVSSystem.infer 结束时 self.train(was_training) 恢复了训练态，
        # 而 chunk 分支再次 forward_200 —— 若 dropout>0，分块 F0/voicing 与主 acoustic
        # 来自不同随机前向（inference_mode 不关 Dropout）。08 是纯推理入口，全程 eval。
        model.eval()
        with torch.inference_mode():
            # 全量200Hz：score 直接用 forward_200，f0/voicing 已在 200Hz。
            score = model.score_encoder.forward_200(
                batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
                use_pred_dur=effective_pred_dur,
            )
            # 插值仅作长度保护：确保与声学帧数严格一致（正常路径两者已相等）。
            # 子代理审查 P1：分块路径必须与主路径一致地 honoring strict_pitch，
            # 否则 --strict-pitch --chunk 静默失效（实测 f0 差 3.57Hz）。
            from svs.models.score_encoder import F0_MODE_CENTS, limit_f0_residual
            if args.strict_pitch or args.f0_mode == "strict":
                pf = score["pitch_frames"]
                f0_src = torch.where(pf > 0, 440.0 * 2.0 ** ((pf - 69.0) / 12.0),
                                     torch.zeros_like(pf))
            else:
                f0_src = score["f0_pred"]
                if args.f0_mode in F0_MODE_CENTS:
                    f0_src, _ = limit_f0_residual(f0_src, score["pitch_frames"],
                                                  F0_MODE_CENTS[args.f0_mode])
            f0_200 = torch.nn.functional.interpolate(
                f0_src.unsqueeze(1), size=acoustic.shape[-1], mode="linear", align_corners=False
            ).squeeze(1)
            vo_200 = torch.nn.functional.interpolate(
                score["voicing_pred"].unsqueeze(1), size=acoustic.shape[-1], mode="linear", align_corners=False
            ).squeeze(1)

            # 审查 P2-2：分块路径此前只重算 f0_src，丢掉 vibrato/breathiness 两个旋钮
            # （energy/brightness/formant/tension 已在 post-control acoustic 里保留）。
            # 与主路径 SVSSystem.infer 同口径：vibrato 作用于 f0、breathiness 走
            # 声码器 sine/noise scale 钩子。保持分块与主路径控制语义一致。
            from svs.models.control_render import apply_controls
            cd = apply_controls(f0=f0_200, voicing=vo_200,
                                frame_rate=float(getattr(cfg.model, "high_rate", 200)),
                                **{k: controls[k] for k in ("vibrato", "breathiness")})
            f0_200 = cd["f0"]
            ch_sine, ch_noise = cd["sine_scale"], cd["noise_scale"]

            hop = cfg.audio.hop_length
            ctx = 32                        # 膨胀卷积感受野（帧），左右都加，仅作上下文不进输出
            T = acoustic.shape[-1]
            two_pi = 2.0 * math.pi
            # 全局相位从全局 f0 精确累积，绝不由上一块的 new_phase 传递。
            # inc[j] 是第 j 个采样要累加的相位；段首相位 phase_at(j)=cumsum(inc.double())[j-1] % 2π。
            # 审查 P1-1：wrapper _sine_excitation 用的是 continuous_f0(f0,voicing)
            # （清音帧线性插值、相位持续推进），旧分块代码却用原始 f0（休止帧=0 →
            # 相位停摆），两者在气口/休止后的块边界相位可差数百 rad → 可闻咔哒。
            # 必须与 wrapper 同口径：先 continuous_f0 再累积。
            from svs.models.vae_vocoder import continuous_f0
            cf0_200 = continuous_f0(f0_200, vo_200)
            inc = two_pi * cf0_200.repeat_interleave(hop, dim=-1) / float(cfg.audio.sample_rate)
            phase_cum = inc.double().cumsum(dim=-1)

            def phase_at(j: int):
                if j <= 0:
                    return torch.zeros(f0_200.shape[0], device=f0_200.device, dtype=f0_200.dtype)
                return torch.remainder(phase_cum[:, j - 1], two_pi).to(f0_200.dtype)

            # 噪声流按采样点生成并按 gen 范围切片，与 SineSource 的音频采样率输入一致。
            gen = torch.Generator(device=acoustic.device).manual_seed(cfg.train.seed)
            noise_stream = torch.randn(acoustic.shape[0], T * hop, generator=gen, device=acoustic.device)
            # 审查 P2-2：breathiness 钩子仅 VAE 后端有；legacy 后端签名探测兼容。
            import inspect as _inspect
            _block_params = _inspect.signature(model.vocoder.infer_block).parameters
            _chunk_has_sine = "sine_scale" in _block_params
            _chunk_has_breath = "breathiness" in _block_params

            chunks = []
            for s in range(0, T, args.chunk):
                # 非因果膨胀卷积需要右侧上下文：生成范围左右各扩 ctx 帧，但只有中间
                # [s, min(s+chunk, T)) 帧对应的样本进输出；末块右侧上下文不足也不影响保留长度。
                gen_start = max(0, s - ctx)
                gen_end = min(T, s + args.chunk + ctx)
                if gen_end <= s:
                    continue
                discard_left = (s - gen_start) * hop   # 左侧上下文样本数，只丢它
                keep = min(args.chunk, T - s) * hop   # 本块必须保留的真实样本数（时长守恒）
                a = acoustic[:, :, gen_start:gen_end]
                f = f0_200[:, gen_start:gen_end]
                v = vo_200[:, gen_start:gen_end]
                noise = noise_stream[:, gen_start * hop:gen_end * hop]
                # 与 SVSSystem.infer 同口径：签名探测保证 legacy SiFiGAN 后端
                # （infer_block 无 sine_scale 钩子）不被传参破坏（smoke 走该后端）。
                if _chunk_has_breath:
                    w, _ = model.vocoder.infer_block(
                        a, f, v, phase_state=phase_at(gen_start * hop), noise=noise,
                        sine_scale=1.0, noise_scale=1.0,
                        breathiness=controls.get("breathiness", 0.0))
                elif _chunk_has_sine:
                    w, _ = model.vocoder.infer_block(
                        a, f, v, phase_state=phase_at(gen_start * hop), noise=noise,
                        sine_scale=ch_sine, noise_scale=ch_noise)
                else:
                    w, _ = model.vocoder.infer_block(
                        a, f, v, phase_state=phase_at(gen_start * hop), noise=noise)
                chunks.append(w[0, 0, discard_left:discard_left + keep].detach().cpu().numpy())

            stitched = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            report["chunk_method"] = "prefix_context+global_phase+direct_concat"
            report["chunk_context_frames"] = ctx
            report["chunk_frames"] = args.chunk
            report["chunk_expected_samples"] = int(T * hop)
            report["chunk_stitched_samples"] = int(stitched.shape[0])
            report["chunk_duration_error"] = abs(stitched.shape[0] - T * hop) / max(1, T * hop)

            # 分块结果先在 24 kHz 拼接，再整体过旁路升到 48 k（避免逐块频域拼接的边界伪影）
            src_chunk = None
            if enhancer is not None:
                if src_48k is not None and src_sr is not None:
                    # 时长守恒后 stitched 与整句等长，按 24 kHz 时间轴取源前缀即可自然对齐。
                    # 保持源原始采样率，交给 enhancer 按 src_sample_rate 重采样到 48 k。
                    need = int(round(stitched.shape[0] * src_sr / float(cfg.audio.sample_rate)))
                    if need > src_48k.shape[-1]:
                        print(f"[warn] 源音频短于分块输出，补零 {need - src_48k.shape[-1]} 个源样本")
                        src_chunk = torch.nn.functional.pad(src_48k, (0, need - src_48k.shape[-1]))
                    else:
                        src_chunk = src_48k[..., :need]
                stitched = enhancer(
                    torch.as_tensor(stitched[None, None], dtype=wav.dtype, device=wav.device),
                    src_chunk, src_sample_rate=src_sr,
                )[0, 0].detach().cpu().numpy()
            if args.gain_db != 0.0:
                stitched = stitched * (10.0 ** (args.gain_db / 20.0))
        if enhancer is None:
            report["chunk_highfreq"] = "disabled"
            report["highfreq_mode_chunk"] = "disabled_in_chunk"
        else:
            report["chunk_highfreq"] = "enhanced_with_source" if src_chunk is not None \
                else "enhanced_without_source"
            report["highfreq_mode_chunk"] = report["chunk_highfreq"]
            # 分块实际生效模式可能与非分块路径不同（源切片缺失时退化为生成器）
            hf_mode = enhancer.resolve_mode(src_chunk)
            report["highfreq_mode"] = hf_mode
            report["highfreq_source"] = hf_source(hf_mode)
        save_wav(os.path.join(out, "sample_chunked.wav"), stitched, sr_out)
    with open(os.path.join(out, "infer_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("[infer]", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
