# -*- coding: utf-8 -*-
"""
FFT vs SVD 频域/空域分解对比实验
================================
4 种策略, 都用 d=15 的 "预算", 比较重建质量:

实验1: 纯 FFT
  - 2D FFT → 可视化频谱
  - 保留幅度最大的 top-15 频率分量 → IFFT 重建

实验2: 纯 SVD(15) → IFFT 重建
  - 空域 SVD 保留 15 个奇异值 → 重建 → 计算误差

实验3: SVD(15) 先行 → 残差 FFT+SVD(15)
  - SVD(15) 重建 → 残差 = 原图 - SVD_recon
  - 对残差做 2D FFT → 在频域做 SVD(15) → IFFT 回来
  - 总重建 = SVD_recon + 残差_recon

实验4: FFT(15) 先行 → 残差 SVD(15)
  - 2D FFT → 保留 top-15 频率 → IFFT 重建
  - 残差 = 原图 - FFT_recon
  - 对残差做 SVD(15)
  - 总重建 = FFT_recon + 残差_SVD_recon

对每种策略计算:
  - MSE, MAE, PSNR, SSIM
  - 能量保留率 (% energy retained)
  - 可视化: 原图 / 重建 / 残差
"""

import sys, os, time, gc
sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import h5py
import pandas as pd
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ============================================================
# 路径
# ============================================================
SEVIR_DIR   = r"C:\Users\97290\Desktop\datasets\sevir"
CATALOG_CSV = os.path.join(SEVIR_DIR, "CATALOG.csv")
DATA_DIR    = os.path.join(SEVIR_DIR, "data")

TRAIN_START = datetime(2017, 6, 13)
TRAIN_END   = datetime(2017, 8, 15)


# ============================================================
# 加载一批 train VIL 帧
# ============================================================
def load_sample_frames(n_events=50, seed=42):
    cat = pd.read_csv(CATALOG_CSV)
    vil = cat[cat['img_type'] == 'vil'].copy()
    vil['time_utc'] = pd.to_datetime(vil['time_utc'])
    train = vil[(vil['time_utc'] >= TRAIN_START) & (vil['time_utc'] < TRAIN_END)]

    rows = train.sample(n=min(n_events, len(train)), random_state=seed)
    frames = []
    for _, row in rows.iterrows():
        h5_path = os.path.join(DATA_DIR, row['file_name'])
        if not os.path.exists(h5_path):
            continue
        with h5py.File(h5_path, 'r') as f:
            raw = f['vil'][int(row['file_index'])]  # (384, 384, 49)
        # 取 3 帧 (不同时刻)
        raw = raw.astype(np.float32) * (47.0 / 255.0)
        for t in [0, 12, 24]:
            frames.append(raw[:, :, t])
        if len(frames) >= 200:
            break

    frames = np.stack(frames)
    print(f"加载 {frames.shape[0]} 帧, shape={frames.shape}")
    return frames


# ============================================================
# 工具函数
# ============================================================
def calc_metrics(orig, recon):
    """计算 MSE, MAE, PSNR, 能量保留率"""
    mse = np.mean((orig - recon) ** 2)
    mae = np.mean(np.abs(orig - recon))
    # PSNR (以 VIL 最大值 47 kg/m² 为参考)
    psnr = 10 * np.log10(47.0**2 / (mse + 1e-10))
    # 能量保留率
    energy_orig = np.sum(orig ** 2)
    energy_err = np.sum((orig - recon) ** 2)
    energy_pct = (1 - energy_err / (energy_orig + 1e-10)) * 100
    return {'mse': mse, 'mae': mae, 'psnr': psnr, 'energy_pct': energy_pct}


def top_k_fft_2d(frame, k):
    """
    2D FFT → 保留幅度最大的 top-k 频率分量 → IFFT 重建
    返回 (recon, fft_full, mask)
    """
    F = np.fft.fft2(frame)
    magnitudes = np.abs(F)
    # 找 top-k 最大幅度的位置
    flat = magnitudes.flatten()
    threshold = np.partition(flat, -k)[-k]
    mask = magnitudes >= threshold
    # 只保留 top-k
    F_filtered = F * mask
    recon = np.fft.ifft2(F_filtered).real
    return recon, F, mask


def svd_reconstruct(frame, d):
    """
    SVD 重建: (384, 384) → U[:,:d] @ diag(S[:d]) @ Vt[:d,:] → 重建
    """
    U, S, Vt = np.linalg.svd(frame, full_matrices=False)
    recon = U[:, :d] @ np.diag(S[:d]) @ Vt[:d, :]
    return recon


def svd_reconstruct_batch(frames, d):
    """对一批帧做 SVD 重建, 返回公共基底方式 (用全局 SVD)"""
    # 这里用逐帧 SVD, 每帧独立 d 个奇异值
    recons = []
    for f in frames:
        recons.append(svd_reconstruct(f, d))
    return np.stack(recons)


# ============================================================
# 实验
# ============================================================
def run_experiments(frames, d=15):
    """
    frames: (N, 384, 384) float32, VIL in kg/m²
    d: 保留的分量数 (统一预算)
    """
    N, H, W = frames.shape
    results = {}

    # ---- 实验1: 纯 FFT top-d ----
    print(f"\n=== 实验1: 纯 FFT top-{d} 重建 ===")
    t0 = time.time()
    fft_recons = []
    for i in range(N):
        recon, _, _ = top_k_fft_2d(frames[i], d)
        fft_recons.append(recon)
    fft_recons = np.stack(fft_recons)
    m = calc_metrics(frames, fft_recons)
    results['fft_only'] = m
    print(f"  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}  PSNR={m['psnr']:.2f}dB  "
          f"能量={m['energy_pct']:.2f}%  ({time.time()-t0:.1f}s)")

    # ---- 实验2: 纯 SVD(d) ----
    print(f"\n=== 实验2: 纯 SVD(d={d}) 重建 ===")
    t0 = time.time()
    svd_recons = svd_reconstruct_batch(frames, d)
    m = calc_metrics(frames, svd_recons)
    results['svd_only'] = m
    print(f"  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}  PSNR={m['psnr']:.2f}dB  "
          f"能量={m['energy_pct']:.2f}%  ({time.time()-t0:.1f}s)")

    # ---- 实验3: SVD(d) → 残差 FFT+SVD(d) ----
    print(f"\n=== 实验3: SVD({d}) + 残差 FFT→SVD({d})→IFFT ===")
    t0 = time.time()
    residual_svd = frames - svd_recons  # SVD 残差
    # 对残差: FFT → 在频域对实部/虚部分别 SVD → IFFT
    combo3_recons = []
    for i in range(N):
        res = residual_svd[i]
        F_res = np.fft.fft2(res)
        # 对频域的实部和虚部分别做 SVD(d) 压缩
        real_recon = svd_reconstruct(F_res.real, d)
        imag_recon = svd_reconstruct(F_res.imag, d)
        F_recon = real_recon + 1j * imag_recon
        res_recon = np.fft.ifft2(F_recon).real
        combo3_recons.append(svd_recons[i] + res_recon)
    combo3_recons = np.stack(combo3_recons)
    m = calc_metrics(frames, combo3_recons)
    results['svd_then_fftsvd'] = m
    print(f"  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}  PSNR={m['psnr']:.2f}dB  "
          f"能量={m['energy_pct']:.2f}%  ({time.time()-t0:.1f}s)")

    # ---- 实验4: FFT(d) → 残差 SVD(d) ----
    print(f"\n=== 实验4: FFT({d}) + 残差 SVD({d}) ===")
    t0 = time.time()
    residual_fft = frames - fft_recons  # FFT 残差
    # 对残差做空域 SVD(d)
    residual_fft_svd = svd_reconstruct_batch(residual_fft, d)
    combo4_recons = fft_recons + residual_fft_svd
    m = calc_metrics(frames, combo4_recons)
    results['fft_then_svd'] = m
    print(f"  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}  PSNR={m['psnr']:.2f}dB  "
          f"能量={m['energy_pct']:.2f}%  ({time.time()-t0:.1f}s)")

    return results, {
        'fft_recons': fft_recons,
        'svd_recons': svd_recons,
        'combo3_recons': combo3_recons,
        'combo4_recons': combo4_recons,
    }


# ============================================================
# 可视化
# ============================================================
def plot_results(frames, recons_dict, results, d=15):
    """生成对比图"""
    # 选 4 个代表性帧 (有信号的)
    energies = np.sum(frames**2, axis=(1, 2))
    sorted_idx = np.argsort(energies)[::-1]
    # 取高/中/低信号帧
    sample_idx = [sorted_idx[0], sorted_idx[len(sorted_idx)//4],
                  sorted_idx[len(sorted_idx)//2], sorted_idx[3*len(sorted_idx)//4]]

    labels = {
        'fft_recons': f'FFT top-{d}',
        'svd_recons': f'SVD(d={d})',
        'combo3_recons': f'SVD({d})+残差FFT→SVD({d})',
        'combo4_recons': f'FFT({d})+残差SVD({d})',
    }

    # ---- Fig1: 4策略对比 (选1帧) ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    idx = sample_idx[0]
    vmax = frames[idx].max()
    vmin = 0

    axes[0, 0].imshow(frames[idx], cmap='turbo', vmin=vmin, vmax=vmax)
    axes[0, 0].set_title('Original', fontsize=14)
    axes[0, 0].axis('off')

    for j, (key, label) in enumerate(labels.items()):
        r = j + 1
        ax = axes[r // 3, r % 3] if r < 5 else None
        if r == 1:
            ax = axes[0, 1]
        elif r == 2:
            ax = axes[0, 2]
        elif r == 3:
            ax = axes[1, 0]
        elif r == 4:
            ax = axes[1, 1]
        recon = recons_dict[key][idx]
        m = calc_metrics(frames[idx:idx+1], recon[np.newaxis])
        ax.imshow(recon, cmap='turbo', vmin=vmin, vmax=vmax)
        ax.set_title(f'{label}\nE={m["energy_pct"]:.1f}% PSNR={m["psnr"]:.1f}dB', fontsize=11)
        ax.axis('off')

    # 频谱可视化
    ax_spec = axes[1, 2]
    F = np.fft.fftshift(np.fft.fft2(frames[idx]))
    spec = np.log10(np.abs(F) + 1)
    ax_spec.imshow(spec, cmap='inferno')
    ax_spec.set_title('FFT 频谱 (log)', fontsize=14)
    ax_spec.axis('off')

    plt.suptitle(f'FFT vs SVD 分解对比 (d={d})', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig('fft_svd_compare.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  保存: fft_svd_compare.png")

    # ---- Fig2: 残差对比 (4帧 × 4策略) ----
    fig, axes = plt.subplots(4, 5, figsize=(25, 20))
    keys = list(labels.keys())

    for row, si in enumerate(sample_idx):
        vmax_r = max(frames[si].max(), 1.0)
        axes[row, 0].imshow(frames[si], cmap='turbo', vmin=0, vmax=vmax_r)
        axes[row, 0].set_title('Original' if row == 0 else '', fontsize=11)
        axes[row, 0].set_ylabel(f'Frame {si}\nE={energies[si]:.0f}', fontsize=10)
        axes[row, 0].set_xticks([]); axes[row, 0].set_yticks([])

        for col, key in enumerate(keys):
            recon = recons_dict[key][si]
            residual = frames[si] - recon
            m = calc_metrics(frames[si:si+1], recon[np.newaxis])
            rmax = max(np.abs(residual).max(), 0.1)
            axes[row, col+1].imshow(residual, cmap='RdBu_r', vmin=-rmax, vmax=rmax)
            t = labels[key] if row == 0 else ''
            axes[row, col+1].set_title(f'{t}\nE={m["energy_pct"]:.1f}%' if row == 0
                                       else f'E={m["energy_pct"]:.1f}%', fontsize=10)
            axes[row, col+1].set_xticks([]); axes[row, col+1].set_yticks([])

    plt.suptitle(f'残差对比 (d={d}): 蓝=低估 红=高估', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig('fft_svd_residuals.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  保存: fft_svd_residuals.png")

    # ---- Fig3: 汇总柱状图 ----
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    names = [labels[k] for k in keys]
    for ax_i, metric, ylabel in [
        (0, 'energy_pct', '能量保留率 (%)'),
        (1, 'psnr', 'PSNR (dB)'),
        (2, 'mse', 'MSE'),
        (3, 'mae', 'MAE'),
    ]:
        vals = [results[list(results.keys())[i]][metric] for i in range(4)]
        colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']
        bars = axes[ax_i].bar(range(4), vals, color=colors)
        axes[ax_i].set_xticks(range(4))
        axes[ax_i].set_xticklabels(names, rotation=25, ha='right', fontsize=9)
        axes[ax_i].set_ylabel(ylabel, fontsize=12)
        for bar, v in zip(bars, vals):
            axes[ax_i].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                           f'{v:.2f}', ha='center', va='bottom', fontsize=10)

    plt.suptitle(f'4 种分解策略指标汇总 (d={d})', fontsize=14)
    plt.tight_layout()
    plt.savefig('fft_svd_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  保存: fft_svd_summary.png")


# ============================================================
# 扫描不同 d 值
# ============================================================
def sweep_d_values(frames, d_list=[5, 10, 15, 20, 30, 40, 50]):
    """对每个 d 值跑 4 种策略, 画能量-d 曲线"""
    print(f"\n{'='*60}")
    print(f"  扫描 d 值: {d_list}")
    print(f"{'='*60}")

    all_results = {d: {} for d in d_list}
    for d in d_list:
        print(f"\n--- d={d} ---")
        results, _ = run_experiments(frames, d=d)
        all_results[d] = results

    # 画能量-d 曲线
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    strategy_keys = ['fft_only', 'svd_only', 'svd_then_fftsvd', 'fft_then_svd']
    strategy_names = ['FFT only', 'SVD only', 'SVD+残差FFT→SVD', 'FFT+残差SVD']
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']

    for i, (key, name, c) in enumerate(zip(strategy_keys, strategy_names, colors)):
        energies = [all_results[d][key]['energy_pct'] for d in d_list]
        psnrs = [all_results[d][key]['psnr'] for d in d_list]
        axes[0].plot(d_list, energies, 'o-', label=name, color=c, linewidth=2, markersize=6)
        axes[1].plot(d_list, psnrs, 'o-', label=name, color=c, linewidth=2, markersize=6)

    axes[0].set_xlabel('d (保留分量数)', fontsize=12)
    axes[0].set_ylabel('能量保留率 (%)', fontsize=12)
    axes[0].set_title('能量 vs d', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('d (保留分量数)', fontsize=12)
    axes[1].set_ylabel('PSNR (dB)', fontsize=12)
    axes[1].set_title('PSNR vs d', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fft_svd_sweep.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  保存: fft_svd_sweep.png")

    return all_results


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("  FFT vs SVD 频域/空域分解对比实验")
    print("=" * 60)

    # 加载数据
    frames = load_sample_frames(n_events=50, seed=42)

    # 1. d=15 详细分析
    d = 15
    results, recons = run_experiments(frames, d=d)

    # 汇总表
    print(f"\n{'='*70}")
    print(f"  d={d} 汇总")
    print(f"{'='*70}")
    print(f"  {'策略':<30} {'能量%':>8} {'PSNR':>8} {'MSE':>10} {'MAE':>10}")
    print(f"  {'-'*66}")
    names = {
        'fft_only': f'纯 FFT top-{d}',
        'svd_only': f'纯 SVD(d={d})',
        'svd_then_fftsvd': f'SVD({d})+残差FFT→SVD({d})',
        'fft_then_svd': f'FFT({d})+残差SVD({d})',
    }
    for key, name in names.items():
        m = results[key]
        print(f"  {name:<30} {m['energy_pct']:>7.2f}% {m['psnr']:>7.2f}dB "
              f"{m['mse']:>10.4f} {m['mae']:>10.4f}")

    # 可视化
    print("\n=== 生成可视化 ===")
    plot_results(frames, recons, results, d=d)

    # 2. 扫描 d 值
    sweep_results = sweep_d_values(frames, d_list=[5, 10, 15, 20, 30, 40, 50])

    # 保存所有数值结果
    import json
    save_data = {}
    for d_val, res in sweep_results.items():
        save_data[str(d_val)] = {k: {mk: round(float(mv), 4) for mk, mv in v.items()}
                                  for k, v in res.items()}
    with open('fft_svd_results.json', 'w', encoding='utf-8') as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print("\n  保存: fft_svd_results.json")
    print("\n  实验完成！")


if __name__ == '__main__':
    main()
