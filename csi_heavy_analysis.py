# -*- coding: utf-8 -*-
"""
SEVIR VIL — 标准重降水阈值 SVD 重构 CSI 分析
==============================================
使用 SEVIR 标准 byte 阈值 [16, 74, 133, 160, 181, 219]
对比 SVD 不同秩 d 的重构 CSI 与 DiffCast / PreDiff 预报 CSI
"""

import numpy as np
import h5py, os, glob, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
matplotlib.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("使用 NumPy CPU 计算 (避免与训练进程冲突)", flush=True)

SAVE_DIR = r'C:\Users\97290\Desktop\测试SEVIR回波的UM和气象'

# ============================================================
# 标准 SEVIR 阈值 (byte 值) 及物理单位转换
# VIL 物理值 = byte * 47.0 / 255.0  kg/m²
# ============================================================
THRESHOLD_BYTES  = [16,    74,    133,   160,   181,   219]
THRESHOLD_LABELS = ['16\n(轻度降水)', '74\n(中等)', '133\n(强)',
                    '160\n(很强)', '181\n(极强)', '219\n(强对流)']
THRESHOLD_LABELS_SHORT = ['16', '74', '133', '160', '181', '219']
# 物理阈值 (数据加载时已转换为 kg/m²)
THRESHOLD_PHYSICAL = [b * 47.0 / 255.0 for b in THRESHOLD_BYTES]

# DiffCast / PreDiff 参照值 (128² 分辨率, 来自论文)
DIFFCAST_CSI         = [0.3506, 0.2694, 0.1550, 0.1158, 0.0825, 0.0209]
PREDIFF_UNALIGNED_CSI = [0.7193, 0.6118, 0.3244, 0.2474, 0.2018, 0.0884]
PREDIFF_ALIGNED_CSI   = [0.5486, 0.5173, 0.2960, 0.2146, 0.1818, 0.0718]

# 所有要计算的 SVD 秩
RANKS = np.array([1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200])

# NOAA 配色
SEVIR_BOUNDS = np.array([0, 16, 74, 133, 160, 181, 219, 255]) / 255.0
SEVIR_COLORS = ['#FFFFFF', '#00ECEC', '#01A0F6', '#00FF00',
                '#FFFF00', '#FF9000', '#FF0000']


# ============================================================
# 数据加载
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
                    fr = vil[i, :, :, t].astype(np.float32) * (47.0 / 255.0)
                    if np.mean(fr) > min_mean:
                        frames.append(fr)
                        if len(frames) >= max_frames:
                            return frames
    return frames


# ============================================================
# CSI 计算 (NumPy CPU)
# ============================================================
def compute_csi_metrics(orig, recon, threshold):
    o_bin = (orig >= threshold)
    r_bin = (recon >= threshold)
    hits = np.sum(o_bin & r_bin)
    misses = np.sum(o_bin & ~r_bin)
    false_alarms = np.sum(~o_bin & r_bin)
    return float(hits), float(misses), float(false_alarms)


def csi_analysis_cpu(frames, thresholds, ranks):
    n = len(frames)
    H, W = frames[0].shape
    n_th = len(thresholds)
    n_d = len(ranks)

    # 累加器 [n_thresholds, n_ranks, 3] (hits, misses, fa)
    acc = np.zeros((n_th, n_d, 3), dtype=np.float64)

    print(f"\n{'=' * 60}", flush=True)
    print(f"  重降水 CSI 分析 (CPU): {n} 帧, {H}x{W}", flush=True)
    print(f"  秩: {ranks[0]}~{ranks[-1]} ({n_d} 个)", flush=True)
    byte_str = ', '.join([f'{b}({th:.1f}kg/m²)' for b, th in zip(THRESHOLD_BYTES, thresholds)])
    print(f"  阈值: {byte_str}", flush=True)
    print(f"{'=' * 60}", flush=True)
    t0 = time.time()

    for fi, frame in enumerate(frames):
        # 单帧 SVD
        U, S_vals, Vh = np.linalg.svd(frame, full_matrices=False)

        for id_, d in enumerate(ranks):
            recon = (U[:, :d] * S_vals[:d]) @ Vh[:d, :]
            recon = np.clip(recon, 0, None)
            for it, th in enumerate(thresholds):
                h, m, fa = compute_csi_metrics(frame, recon, th)
                acc[it, id_, 0] += h
                acc[it, id_, 1] += m
                acc[it, id_, 2] += fa

        if (fi + 1) % 100 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (fi + 1) * (n - fi - 1)
            print(f"  进度: {fi+1}/{n}  耗时 {elapsed:.0f}s  预计剩余 {eta:.0f}s", flush=True)

    hits = acc[:, :, 0]
    misses = acc[:, :, 1]
    fa = acc[:, :, 2]
    denom = hits + misses + fa
    CSI = np.where(denom > 0, hits / denom, 0.0)

    denom_pod = hits + misses
    POD = np.where(denom_pod > 0, hits / denom_pod, 0.0)
    denom_far = hits + fa
    FAR = np.where(denom_far > 0, fa / denom_far, 0.0)

    dt = time.time() - t0
    print(f"  → 完成, 耗时 {dt:.1f}s", flush=True)

    # 打印关键结果
    for target_d in [15, 40, 50, 100]:
        d_idx = np.searchsorted(ranks, target_d)
        if d_idx < n_d and ranks[d_idx] == target_d:
            vals = [f'{CSI[it, d_idx]:.4f}' for it in range(n_th)]
            print(f"  d={target_d}: CSI = [{', '.join(vals)}]", flush=True)

    return dict(thresholds=thresholds, ranks=ranks,
                CSI=CSI, POD=POD, FAR=FAR, n_frames=n)


# ============================================================
# 绘图
# ============================================================

def plot_comparison_bar(r, save_dir):
    """图1: 柱状图对比 SVD@d vs DiffCast/PreDiff"""
    n_th = len(THRESHOLD_BYTES)
    d_key = [15, 40]  # 重点对比的 SVD 秩
    ranks = r['ranks']

    methods = []
    csi_data = []

    for d in d_key:
        d_idx = np.searchsorted(ranks, d)
        if d_idx < len(ranks) and ranks[d_idx] == d:
            methods.append(f'SVD recon (d={d})')
            csi_data.append(r['CSI'][:, d_idx])

    methods += ['DiffCast (128²)', 'PreDiff Unaligned (128²)', 'PreDiff Aligned (128²)']
    csi_data += [DIFFCAST_CSI, PREDIFF_UNALIGNED_CSI, PREDIFF_ALIGNED_CSI]

    n_methods = len(methods)
    x = np.arange(n_th)
    width = 0.8 / n_methods

    colors = ['#2196F3', '#4CAF50',   # SVD d=15, d=40
              '#FF5722', '#9C27B0', '#FF9800']  # DiffCast, PreDiff-U, PreDiff-A

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (method, csi_vals) in enumerate(zip(methods, csi_data)):
        offset = (i - n_methods / 2 + 0.5) * width
        bars = ax.bar(x + offset, csi_vals, width * 0.9, label=method,
                      color=colors[i], edgecolor='white', linewidth=0.5)
        # 在柱顶标注数值
        for bar, val in zip(bars, csi_vals):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=6.5,
                        fontweight='bold', rotation=45)

    ax.set_xlabel('VIL 阈值 (byte 值)', fontsize=12)
    ax.set_ylabel('CSI', fontsize=12)
    ax.set_title('SVD 重构 CSI vs 预报模型 CSI — 标准 SEVIR 阈值', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(THRESHOLD_LABELS, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    # 添加注释
    ax.text(0.01, 0.97,
            'SVD recon = SVD 低秩近似重构上界 (不含预报误差)\n'
            'DiffCast / PreDiff = 实际预报模型 CSI (含预报误差)',
            transform=ax.transAxes, fontsize=8, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'csi_heavy_fig1_bar.png'), dpi=200)
    plt.close()
    print("  ✓ csi_heavy_fig1_bar.png", flush=True)


def plot_csi_vs_rank(r, save_dir):
    """图2: CSI vs SVD 秩 d, 每个阈值一条曲线, 叠加模型参照线"""
    ranks = r['ranks']
    n_th = len(THRESHOLD_BYTES)

    cmap_vals = plt.cm.RdYlGn_r(np.linspace(0.15, 0.95, n_th))

    fig, ax = plt.subplots(figsize=(12, 7))

    # SVD CSI 曲线
    for it in range(n_th):
        ax.plot(ranks, r['CSI'][it, :], color=cmap_vals[it], lw=2.5, marker='o',
                markersize=4, label=f'Byte={THRESHOLD_BYTES[it]}', zorder=3)

    # DiffCast / PreDiff 参照水平线
    ref_data = [
        ('DiffCast', DIFFCAST_CSI, '--', '#FF5722', 1.0),
        ('PreDiff-U', PREDIFF_UNALIGNED_CSI, ':', '#9C27B0', 1.2),
        ('PreDiff-A', PREDIFF_ALIGNED_CSI, '-.', '#FF9800', 1.0),
    ]
    for model_name, csi_vals, ls, color, lw in ref_data:
        for it, csi_val in enumerate(csi_vals):
            ax.axhline(y=csi_val, ls=ls, color=cmap_vals[it], lw=lw, alpha=0.3)
        # 只在图例中显示一次
        ax.plot([], [], ls=ls, color=color, lw=1.5, label=f'{model_name} (参照)')

    ax.set_xlabel('SVD 秩 $d$', fontsize=12)
    ax.set_ylabel('CSI', fontsize=12)
    ax.set_title('SVD 重构 CSI vs 秩 $d$ — 各强度阈值', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 210)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=2, loc='lower right')
    ax.grid(True, alpha=0.3)

    # 标注 d=15 和 d=40
    for d_mark in [15, 40]:
        ax.axvline(x=d_mark, ls='--', color='gray', lw=0.8, alpha=0.5)
        ax.text(d_mark, 1.02, f'd={d_mark}', ha='center', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'csi_heavy_fig2_vs_rank.png'), dpi=200)
    plt.close()
    print("  ✓ csi_heavy_fig2_vs_rank.png", flush=True)


def plot_heavy_focus(r, save_dir):
    """图3: 聚焦强降水 (byte>=133) 的 CSI vs d, 带 DiffCast/PreDiff 标注"""
    ranks = r['ranks']
    heavy_indices = [2, 3, 4, 5]  # 133, 160, 181, 219
    colors_heavy = ['#4CAF50', '#FF9800', '#FF5722', '#D32F2F']

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # (a) CSI vs rank for heavy thresholds
    ax = axes[0]
    for i, idx in enumerate(heavy_indices):
        byte_val = THRESHOLD_BYTES[idx]
        ax.plot(ranks, r['CSI'][idx, :], color=colors_heavy[i], lw=2.5,
                marker='o', markersize=4, label=f'Byte={byte_val}')
        # DiffCast 参照
        ax.axhline(y=DIFFCAST_CSI[idx], ls='--', color=colors_heavy[i], lw=1, alpha=0.4)
        # PreDiff-U 参照
        ax.axhline(y=PREDIFF_UNALIGNED_CSI[idx], ls=':', color=colors_heavy[i], lw=1, alpha=0.4)

    ax.axvline(x=15, ls='--', color='blue', lw=1.5, alpha=0.6, label='d=15')
    ax.axvline(x=40, ls='--', color='green', lw=1.5, alpha=0.6, label='d=40')
    ax.set_xlabel('SVD 秩 $d$', fontsize=12)
    ax.set_ylabel('CSI', fontsize=12)
    ax.set_title('(a) 强降水 CSI vs 秩 (≥133 byte)', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (b) avg_CSI (6 阈值平均) vs rank + 模型对比
    ax = axes[1]
    avg_csi_svd = r['CSI'].mean(axis=0)  # (n_d,)
    avg_diffcast = np.mean(DIFFCAST_CSI)
    avg_prediff_u = np.mean(PREDIFF_UNALIGNED_CSI)
    avg_prediff_a = np.mean(PREDIFF_ALIGNED_CSI)

    ax.plot(ranks, avg_csi_svd, 'b-o', lw=2.5, markersize=5, label='SVD recon avg_CSI')
    ax.axhline(y=avg_diffcast, ls='--', color='#FF5722', lw=2, label=f'DiffCast ({avg_diffcast:.4f})')
    ax.axhline(y=avg_prediff_u, ls=':', color='#9C27B0', lw=2, label=f'PreDiff-U ({avg_prediff_u:.4f})')
    ax.axhline(y=avg_prediff_a, ls='-.', color='#FF9800', lw=2, label=f'PreDiff-A ({avg_prediff_a:.4f})')

    ax.axvline(x=15, ls='--', color='gray', lw=1, alpha=0.5)
    ax.axvline(x=40, ls='--', color='gray', lw=1, alpha=0.5)
    ax.text(15, avg_csi_svd[np.searchsorted(ranks, 15)] + 0.03, f'd=15', ha='center', fontsize=9)
    ax.text(40, avg_csi_svd[np.searchsorted(ranks, 40)] + 0.03, f'd=40', ha='center', fontsize=9)

    ax.set_xlabel('SVD 秩 $d$', fontsize=12)
    ax.set_ylabel('avg_CSI (6 阈值平均)', fontsize=12)
    ax.set_title('(b) 平均 CSI vs 秩 — 对比预报模型', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'csi_heavy_fig3_focus.png'), dpi=200)
    plt.close()
    print("  ✓ csi_heavy_fig3_focus.png", flush=True)


def plot_comprehensive(r, save_dir):
    """图4: 综合面板 — 4 子图"""
    ranks = r['ranks']
    n_th = len(THRESHOLD_BYTES)

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle('SEVIR VIL — SVD 重构 vs 预报模型 CSI (标准阈值)', fontsize=16, fontweight='bold')
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # (a) CSI 热力图
    ax = fig.add_subplot(gs[0, 0])
    csi_map = r['CSI']  # (n_th, n_d)
    im = ax.imshow(csi_map, aspect='auto', origin='lower', cmap='RdYlGn',
                   vmin=0, vmax=1.0,
                   extent=[ranks[0], ranks[-1], -0.5, n_th - 0.5])
    ax.set_xlabel('SVD 秩 $d$')
    ax.set_ylabel('阈值 (byte)')
    ax.set_title('(a) CSI 热力图 (阈值 × 秩)')
    ax.set_yticks(range(n_th))
    ax.set_yticklabels(THRESHOLD_LABELS_SHORT)
    plt.colorbar(im, ax=ax, label='CSI')
    # 标注 d=15, d=40
    for d_mark in [15, 40]:
        ax.axvline(x=d_mark, ls='--', color='white', lw=1.5, alpha=0.8)

    # (b) POD vs rank (强降水阈值)
    ax = fig.add_subplot(gs[0, 1])
    heavy_idx = [2, 3, 4, 5]
    colors_h = ['#4CAF50', '#FF9800', '#FF5722', '#D32F2F']
    for i, idx in enumerate(heavy_idx):
        ax.plot(ranks, r['POD'][idx, :], color=colors_h[i], lw=2,
                label=f'POD byte={THRESHOLD_BYTES[idx]}')
        ax.plot(ranks, r['FAR'][idx, :], color=colors_h[i], lw=1.5, ls=':',
                label=f'FAR byte={THRESHOLD_BYTES[idx]}')
    ax.set_xlabel('SVD 秩 $d$')
    ax.set_ylabel('POD / FAR')
    ax.set_title('(b) 强降水 POD & FAR vs 秩')
    ax.set_xlim(0, 110)
    ax.legend(fontsize=6, ncol=2)
    ax.grid(True, alpha=0.3)

    # (c) 柱状图对比
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(n_th)
    width = 0.15
    d15_idx = np.searchsorted(ranks, 15)
    d40_idx = np.searchsorted(ranks, 40)
    bars_data = [
        ('SVD d=15', r['CSI'][:, d15_idx], '#2196F3'),
        ('SVD d=40', r['CSI'][:, d40_idx], '#4CAF50'),
        ('DiffCast', DIFFCAST_CSI, '#FF5722'),
        ('PreDiff-U', PREDIFF_UNALIGNED_CSI, '#9C27B0'),
        ('PreDiff-A', PREDIFF_ALIGNED_CSI, '#FF9800'),
    ]
    for i, (label, vals, color) in enumerate(bars_data):
        offset = (i - 2) * width
        ax.bar(x + offset, vals, width * 0.9, label=label, color=color,
               edgecolor='white', linewidth=0.5)
    ax.set_xlabel('阈值 (byte)')
    ax.set_ylabel('CSI')
    ax.set_title('(c) 各方法 CSI 分阈值对比')
    ax.set_xticks(x)
    ax.set_xticklabels(THRESHOLD_LABELS_SHORT)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis='y', alpha=0.3)

    # (d) 数值总结表
    ax = fig.add_subplot(gs[1, 1])
    ax.axis('off')
    lines = ['── CSI 数值对照表 ──\n']
    lines.append(f'{"阈值":>6s}  {"SVD d=15":>9s}  {"SVD d=40":>9s}  '
                 f'{"DiffCast":>9s}  {"PreDiff-U":>10s}  {"PreDiff-A":>10s}')
    lines.append('─' * 62)
    for it in range(n_th):
        lines.append(
            f'{THRESHOLD_BYTES[it]:>6d}  '
            f'{r["CSI"][it, d15_idx]:>9.4f}  '
            f'{r["CSI"][it, d40_idx]:>9.4f}  '
            f'{DIFFCAST_CSI[it]:>9.4f}  '
            f'{PREDIFF_UNALIGNED_CSI[it]:>10.4f}  '
            f'{PREDIFF_ALIGNED_CSI[it]:>10.4f}'
        )
    lines.append('─' * 62)
    # avg_CSI
    avg_d15 = np.mean(r['CSI'][:, d15_idx])
    avg_d40 = np.mean(r['CSI'][:, d40_idx])
    avg_dc = np.mean(DIFFCAST_CSI)
    avg_pu = np.mean(PREDIFF_UNALIGNED_CSI)
    avg_pa = np.mean(PREDIFF_ALIGNED_CSI)
    lines.append(f'{"avg":>6s}  {avg_d15:>9.4f}  {avg_d40:>9.4f}  '
                 f'{avg_dc:>9.4f}  {avg_pu:>10.4f}  {avg_pa:>10.4f}')
    lines.append('')
    lines.append('注: SVD recon CSI 为重构上界 (无预报误差)')
    lines.append('    DiffCast/PreDiff 为实际预报 CSI (128²)')

    ax.text(0.02, 0.98, '\n'.join(lines), transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.savefig(os.path.join(save_dir, 'csi_heavy_fig4_comprehensive.png'), dpi=200)
    plt.close()
    print("  ✓ csi_heavy_fig4_comprehensive.png", flush=True)


def print_summary_table(r):
    """打印对照表到终端"""
    ranks = r['ranks']
    n_th = len(THRESHOLD_BYTES)
    d_list = [5, 10, 15, 20, 30, 40, 50, 80, 100]

    print(f"\n{'='*90}")
    print("  SVD 重构 CSI — 标准 SEVIR 阈值")
    print(f"{'='*90}")
    header = f"{'d':>5s}"
    for b in THRESHOLD_BYTES:
        header += f"  {b:>6d}"
    header += f"  {'avg':>7s}"
    print(header)
    print('─' * 90)

    for d in d_list:
        d_idx = np.searchsorted(ranks, d)
        if d_idx >= len(ranks) or ranks[d_idx] != d:
            continue
        row = f"{d:>5d}"
        vals = []
        for it in range(n_th):
            v = r['CSI'][it, d_idx]
            row += f"  {v:>6.4f}"
            vals.append(v)
        row += f"  {np.mean(vals):>7.4f}"
        print(row)

    print('─' * 90)
    # 模型参照
    for name, csi_vals in [('DC(128²)', DIFFCAST_CSI),
                           ('PD-U(128²)', PREDIFF_UNALIGNED_CSI),
                           ('PD-A(128²)', PREDIFF_ALIGNED_CSI)]:
        row = f"{name:>11s}"
        for v in csi_vals:
            row += f"  {v:>6.4f}"
        row += f"  {np.mean(csi_vals):>7.4f}"
        print(row)
    print(f"{'='*90}\n")


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    t_total = time.time()

    print("\n加载 SEVIR VIL ...", flush=True)
    sevir_frames = load_sevir(r'C:\Users\97290\Desktop\datasets\sevir\data\vil', max_frames=1500)
    print(f"  SEVIR: {len(sevir_frames)} 帧", flush=True)

    # CSI 分析
    result = csi_analysis_cpu(sevir_frames, THRESHOLD_PHYSICAL, RANKS)

    # 打印结果
    print_summary_table(result)

    # 保存数值
    np.savez(os.path.join(SAVE_DIR, 'csi_heavy_SEVIR.npz'),
             CSI=result['CSI'], POD=result['POD'], FAR=result['FAR'],
             thresholds_byte=THRESHOLD_BYTES,
             thresholds_physical=THRESHOLD_PHYSICAL,
             ranks=result['ranks'])

    # 绘图
    print("\n绘图...", flush=True)
    plot_comparison_bar(result, SAVE_DIR)
    plot_csi_vs_rank(result, SAVE_DIR)
    plot_heavy_focus(result, SAVE_DIR)
    plot_comprehensive(result, SAVE_DIR)

    dt = time.time() - t_total
    print(f"\n总耗时: {dt:.1f}s", flush=True)
