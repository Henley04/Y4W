# `scripts/hpc_bw/` — SCNet BW-1 加速卡部署脚本

本目录是 **HPC 部署与运维脚本**，不属于训练主链（主链仍是 `scripts/00-19`）。
完整背景、环境配方、结果见 `docs/HPC_BW_20261219.md`。

## 脚本

| 文件 | 用途 |
|---|---|
| `pull_bw_image.py` | 用 Harbor 匿名 API 拉 `hcu/admin/base/pytorch:2.7.1-ubuntu22.04-dtk26.04-py3.10` 的 26 层 blob 并解包成 rootfs（podman rootless 在 NFS 上失败时的替代） |
| `pip_deps2.sh` | 向 rootfs 安装 soundfile/librosa/mido/Cython/pyworld（**全程不带 rootfs glibc 进环境变量**） |
| `bw_verify5.sh` | 验证配方：镜像 DTK 26.04 用户态 + 宿主 `/opt/hyhal` → torch 是否看到 “BW” 卡、bf16/fp32 matmul、autograd |
| `split_shards.py` | 按 `track_id` 做 LPT 分片（整曲不跨片，避免破坏 train/val 分组） |
| `run_sharded.sh` | 16 路并行跑 `01_extract_features.py` + 并行合并（`NS` 控制片数，账户 CPU 上限 16 核） |
| `finalize_merge_par.py` | 16 进程精确合并：读 part npz → 全局 `fit_control_normalizer` → 归一化 `controls` 回写 → 重算 mcep/bap/acoustic 统计 → 写 `manifest.jsonl` / `stats.json`（与单进程版逐行等价，幂等） |
| `run_train_bw.sh` | BW 单卡训练：5 步 smoke → 30000 步正式（含 batch 加速 overrides、AMP bf16） |

## 关键约束（踩过的坑）

1. **不要在宿主 shell 设 `LD_LIBRARY_PATH` 指向 rootfs 的 glibc** —— 宿主 `tail/grep/uname/pip` 会
   `stack smashing detected` 崩溃。只在单命令前缀或 `ld-linux --library-path` 上给。
2. **必须 `unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES`** —— 否则
   `hy-smi` 报 `device may be quarantined`，torch 枚举不到卡。
3. **`librocm_smi64.so.2` 在 `<dtk>/.hyhal/rocm_smi/lib/`** —— 不在常规 `lib` 下，漏了会
   `ImportError: librocm_smi64.so.2`。
4. **CPU 组限额 16 核**（`AssocGrpCpuLimit`），`nprocs`/`NS` 不要超过 16。
5. 计算节点无外网：依赖、镜像、数据都要在**登录节点**准备并放到 `/work1`（共享盘）。

## 典型用法

```bash
# 0) 一次性：拉镜像 + 装依赖 + 验证（登录节点）
python3 scripts/hpc_bw/pull_bw_image.py
bash    scripts/hpc_bw/pip_deps2.sh
# 计算节点作业里：
bash    scripts/hpc_bw/bw_verify5.sh

# 1) 特征提取（16 路并行 + 合并）
NS=16 bash scripts/hpc_bw/run_sharded.sh

# 2) 训练（smoke + 正式）
bash scripts/hpc_bw/run_train_bw.sh
```

## 续训

```bash
--ckpt <out>/step_XXXX.pt --steps <总步数> \
  --overrides ... train.early_stop_patience=0
```
`--steps` 是总步数；`Trainer` 从 ckpt 的 `step` 继续，并恢复 optimizer/scheduler 相位。
