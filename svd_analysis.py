"""
SEVIR + 重庆 VIL — SVD 能量分布 & 残差 MSE 分析
GPU 加速 (PyTorch CUDA)
"""

import numpy as np
import h5py, os, glob, time
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)

SAVE_DIR = r'C:\Users\97290\Desktop\测试SEVIR回波的UM和气象'

# ============================================================
# 数据加载 (复用)
# ============================================================

def load_sevir(data_dir, year='2017', stride_t=5, min_mean=0.5, max_frames=1500):
    files = sorted(glob.glob(os.path.join(data_dir, year, '*.h5')))
    frames = []
    for fp in files:
        with h5py.File(fp, 'r') as f:
            vil = f['vil']
            ne, H, W, T = vil.shape
            for i in range(ne):
                for t in range(0, T, stride_t):
                    fr = vil[i,:,:,t].astype(np.float32) * (47.0/255.0)
                    if np.mean(fr) > min_mean:
                        frames.append(fr)
                        if len(frames) >= max_frames:
                            return frames
    return frames


def load_chongqing(data_dir, exclude_2024=True, max_frames=2000, stride=2):
    files = sorted(glob.glob(os.path.join(data_dir, 'day_simple_*.npy')))
    if exclude_2024:
        files = [f for f in files if '2024' not in os.path.basename(f)]
    print(f"  找到 {len(files)} 天数据 (排除2024={exclude_2024})", flush=True)
    frames = []
    for fp in files:
        data = np.load(fp)
        for t in range(0, data.shape[0], stride):
            fr = data[t]
            if np.mean(fr > 0.002) > 0.05:
                frames.append(fr)
                if len(frames) >= max_frames:
                    return frames
    return frames


# ============================================================
# SVD 分析核心
# ============================================================

def svd_analysis_gpu(frames, label, batch_size=32, max_rank=384):
    """
    对每帧做 SVD，统计:
      - 平均奇异值谱 sigma(i)
      - 平均累积能量比 E(d) = sum(sigma[:d]^2) / sum(sigma^2)
      - 平均重构 MSE(d) = ||A - A_d||_F^2 / (H*W)
    全部在 GPU 上完成。
    """
    n = len(frames)
    H, W = frames[0].shape
    rank = min(H, W, max_rank)  # 384

    # 累加器
    sigma_sum = torch.zeros(rank, device=DEVICE, dtype=torch.float64)
    energy_cum_sum = torch.zeros(rank, device=DEVICE, dtype=torch.float64)
    mse_sum = torch.zeros(rank, device=DEVICE, dtype=torch.float64)

    print(f"\n{'='*50}", flush=True)
    print(f"  SVD 分析: {label} ({n} 帧, {H}x{W})", flush=True)
    print(f"{'='*50}", flush=True)
    t0 = time.time()

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        batch = np.stack(frames[s:e])  # (B, H, W)
        bt = torch.tensor(batch, device=DEVICE, dtype=torch.float32)
        B = bt.shape[0]

        # 全 SVD: bt = U @ diag(S) @ Vh
        U, S, Vh = torch.linalg.svd(bt, full_matrices=False)  # S: (B, rank)

        # 奇异值累加
        sigma_sum += S.double().sum(dim=0)

        # 能量: sigma^2
        S2 = (S.double()) ** 2       # (B, rank)
        total_e = S2.sum(dim=1, keepdim=True)  # (B, 1)

        # 累积能量比: cumsum(S^2) / total
        cum_e = S2.cumsum(dim=1) / total_e.clamp(min=1e-30)  # (B, rank)
        energy_cum_sum += cum_e.sum(dim=0)

        # MSE(d) = sum(sigma[d:]^2) / (H*W) = (total - cumsum(sigma[:d]^2)) / (H*W)
        residual = (total_e - S2.cumsum(dim=1)) / (H * W)  # (B, rank)
        mse_sum += residual.sum(dim=0)

        if (s // batch_size) % 5 == 0:
            print(f"  进度: {e}/{n}", flush=True)

    # 平均
    sigma_avg = (sigma_sum / n).cpu().numpy()
    energy_avg = (energy_cum_sum / n).cpu().numpy()
    mse_avg = (mse_sum / n).cpu().numpy()
    d_vals = np.arange(1, rank + 1)

    dt = time.time() - t0
    print(f"  → 完成, 耗时 {dt:.1f}s", flush=True)

    # 关键指标
    for thresh in [0.90, 0.95, 0.99, 0.999]:
        idx = np.searchsorted(energy_avg, thresh)
        idx = min(idx + 1, rank)
        print(f"    累积能量 ≥ {thresh*100:.1f}%  →  d = {idx}", flush=True)

    print(f"    MSE(d=1)  = {mse_avg[0]:.6f}", flush=True)
    print(f"    MSE(d=10) = {mse_avg[9]:.6f}", flush=True)
    print(f"    MSE(d=50) = {mse_avg[49]:.6f}", flush=True)

    return dict(label=label, d=d_vals, sigma=sigma_avg,
                energy=energy_avg, mse=mse_avg, n_frames=n)


# ============================================================
# 绘图
# ============================================================

def plot_all(results, save_dir):
    colors = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#ff7f0e'}

    # ---- 图1: 奇异值谱 (log scale) ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for name, r in results.items():
        ax.semilogy(r['d'], r['sigma'], label=name, color=colors[name], lw=1.5)
    ax.set_xlabel('奇异值序号 $i$')
    ax.set_ylabel('$\\sigma_i$  (对数尺度)')
    ax.set_title('(a) 平均奇异值谱')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for name, r in results.items():
        s = r['sigma']
        ax.plot(r['d'], s / s[0], label=name, color=colors[name], lw=1.5)
    ax.set_xlabel('奇异值序号 $i$')
    ax.set_ylabel('$\\sigma_i / \\sigma_1$')
    ax.set_title('(b) 归一化奇异值衰减')
    ax.set_xlim(0, 100)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'svd_fig1_sigma.png'), dpi=200)
    plt.close()
    print("  ✓ svd_fig1_sigma.png", flush=True)

    # ---- 图2: 累积能量 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for name, r in results.items():
        ax.plot(r['d'], r['energy'] * 100, label=name, color=colors[name], lw=1.5)
    ax.axhline(y=90, ls='--', color='gray', lw=0.8, label='90%')
    ax.axhline(y=95, ls='--', color='red', lw=0.8, alpha=0.6, label='95%')
    ax.axhline(y=99, ls='--', color='green', lw=0.8, alpha=0.6, label='99%')
    ax.set_xlabel('秩 $d$')
    ax.set_ylabel('累积能量 (%)')
    ax.set_title('(a) 累积能量 vs 秩')
    ax.set_xlim(0, 200)
    ax.set_ylim(80, 100.5)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for name, r in results.items():
        ax.plot(r['d'][:50], r['energy'][:50] * 100, label=name, color=colors[name], lw=2)
    ax.axhline(y=90, ls='--', color='gray', lw=0.8)
    ax.axhline(y=95, ls='--', color='red', lw=0.8, alpha=0.6)
    ax.set_xlabel('秩 $d$')
    ax.set_ylabel('累积能量 (%)')
    ax.set_title('(b) 前50阶放大')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'svd_fig2_energy.png'), dpi=200)
    plt.close()
    print("  ✓ svd_fig2_energy.png", flush=True)

    # ---- 图3: MSE vs d ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for name, r in results.items():
        ax.semilogy(r['d'], r['mse'], label=name, color=colors[name], lw=1.5)
    ax.set_xlabel('秩 $d$')
    ax.set_ylabel('重构 MSE (对数尺度)')
    ax.set_title('(a) 重构 MSE vs 秩 (全范围)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for name, r in results.items():
        ax.plot(r['d'][:80], r['mse'][:80], label=name, color=colors[name], lw=2)
    ax.set_xlabel('秩 $d$')
    ax.set_ylabel('重构 MSE')
    ax.set_title('(b) 前80阶 MSE 衰减')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'svd_fig3_mse.png'), dpi=200)
    plt.close()
    print("  ✓ svd_fig3_mse.png", flush=True)

    # ---- 图4: 综合面板 ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('VIL 雷达回波 — SVD 分解分析', fontsize=16, fontweight='bold')

    # (a) 奇异值谱
    ax = axes[0, 0]
    for name, r in results.items():
        ax.semilogy(r['d'], r['sigma'], label=name, color=colors[name], lw=1.5)
    ax.set_xlabel('$i$'); ax.set_ylabel('$\\sigma_i$')
    ax.set_title('(a) 奇异值谱'); ax.legend(); ax.grid(True, alpha=0.3)

    # (b) 归一化衰减 (前100阶)
    ax = axes[0, 1]
    for name, r in results.items():
        s = r['sigma']
        ax.plot(r['d'][:100], s[:100] / s[0], label=name, color=colors[name], lw=1.5)
    ax.set_xlabel('$i$'); ax.set_ylabel('$\\sigma_i / \\sigma_1$')
    ax.set_title('(b) 归一化衰减 (前100阶)'); ax.legend(); ax.grid(True, alpha=0.3)

    # (c) 累积能量
    ax = axes[0, 2]
    for name, r in results.items():
        ax.plot(r['d'][:100], r['energy'][:100] * 100, label=name, color=colors[name], lw=2)
    ax.axhline(y=90, ls='--', color='gray', lw=0.8)
    ax.axhline(y=95, ls='--', color='red', lw=0.8, alpha=0.6)
    ax.axhline(y=99, ls='--', color='green', lw=0.8, alpha=0.6)
    ax.set_xlabel('秩 $d$'); ax.set_ylabel('累积能量 (%)')
    ax.set_title('(c) 累积能量 vs 秩'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # (d) MSE (log)
    ax = axes[1, 0]
    for name, r in results.items():
        ax.semilogy(r['d'], r['mse'], label=name, color=colors[name], lw=1.5)
    ax.set_xlabel('秩 $d$'); ax.set_ylabel('MSE')
    ax.set_title('(d) 重构 MSE (对数)'); ax.legend(); ax.grid(True, alpha=0.3)

    # (e) MSE 前50阶
    ax = axes[1, 1]
    for name, r in results.items():
        ax.plot(r['d'][:50], r['mse'][:50], label=name, color=colors[name], lw=2)
    ax.set_xlabel('秩 $d$'); ax.set_ylabel('MSE')
    ax.set_title('(e) 前50阶 MSE 衰减'); ax.legend(); ax.grid(True, alpha=0.3)

    # (f) 数值总结表
    ax = axes[1, 2]
    ax.axis('off')
    lines = ['— SVD 分解关键指标 —\n']
    for name, r in results.items():
        lines.append(f'▸ {name} ({r["n_frames"]} 帧)')
        for th in [0.90, 0.95, 0.99]:
            idx = np.searchsorted(r['energy'], th) + 1
            idx = min(idx, len(r['energy']))
            lines.append(f'    能量 ≥ {th*100:.0f}%: d = {idx}')
        lines.append(f'    MSE(d=10): {r["mse"][9]:.6f}')
        lines.append(f'    MSE(d=50): {r["mse"][49]:.6f}')
        lines.append(f'    σ₁/σ₁₀: {r["sigma"][0]/r["sigma"][9]:.1f}')
        lines.append(f'    σ₁/σ₅₀: {r["sigma"][0]/r["sigma"][49]:.1f}')
        lines.append('')
    ax.text(0.05, 0.95, '\n'.join(lines), transform=ax.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'svd_fig4_comprehensive.png'), dpi=200)
    plt.close()
    print("  ✓ svd_fig4_comprehensive.png", flush=True)


# ============================================================
# 主程序
# ============================================================

if __name__ == '__main__':
    t_total = time.time()

    # 加载数据
    print("\n加载 SEVIR VIL ...", flush=True)
    sevir_frames = load_sevir(r'C:\Users\97290\Desktop\datasets\sevir\data\vil', max_frames=1500)
    print(f"  SEVIR: {len(sevir_frames)} 帧", flush=True)

    print("\n加载 重庆 VIL ...", flush=True)
    cq_frames = load_chongqing(r'C:\Users\97290\Desktop\datasets\2026chongqing\vil_gpu_daily_240_simple', max_frames=2000)
    print(f"  重庆: {len(cq_frames)} 帧", flush=True)

    # SVD 分析
    results = {}
    results['SEVIR VIL'] = svd_analysis_gpu(sevir_frames, 'SEVIR VIL', batch_size=16)
    results['重庆 VIL'] = svd_analysis_gpu(cq_frames, '重庆 VIL', batch_size=16)

    # 保存数值结果
    for name, r in results.items():
        tag = 'SEVIR' if 'SEVIR' in name else '重庆'
        np.savez(os.path.join(SAVE_DIR, f'svd_{tag}.npz'),
                 d=r['d'], sigma=r['sigma'], energy=r['energy'],
                 mse=r['mse'], n_frames=r['n_frames'])

    # 绘图
    print("\n绘图...", flush=True)
    plot_all(results, SAVE_DIR)

    dt = time.time() - t_total
    print(f"\n总耗时: {dt:.1f}s", flush=True)
