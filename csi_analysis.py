"""
SEVIR + 重庆 VIL — SVD 重构 CSI 分析
按不同阈值 (强度等级)、不同空间区域、不同秩 d 计算 CSI/POD/FAR
GPU 加速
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
# 区域定义
# ============================================================

def get_regions(H, W):
    """
    返回区域字典 {名称: (row_slice, col_slice)}
    384x384 → 全图 + 4 象限 + 中心128x128
    """
    cy, cx = H // 2, W // 2
    q = H // 2  # 192
    c = 64      # 中心 ±64 → 128x128
    return {
        '全图':     (slice(0, H),      slice(0, W)),
        '左上':     (slice(0, q),      slice(0, q)),
        '右上':     (slice(0, q),      slice(q, W)),
        '左下':     (slice(q, H),      slice(0, q)),
        '右下':     (slice(q, H),      slice(q, W)),
        '中心128':  (slice(cy-c, cy+c), slice(cx-c, cx+c)),
    }


# ============================================================
# CSI 计算引擎 (GPU)
# ============================================================

def compute_csi_metrics(orig, recon, threshold):
    """
    orig, recon: (B, H, W) tensor on GPU
    返回: hits, misses, false_alarms, correct_negatives (标量)
    """
    o_bin = (orig >= threshold).float()
    r_bin = (recon >= threshold).float()
    hits = (o_bin * r_bin).sum()
    misses = (o_bin * (1 - r_bin)).sum()
    false_alarms = ((1 - o_bin) * r_bin).sum()
    correct_neg = ((1 - o_bin) * (1 - r_bin)).sum()
    return hits.item(), misses.item(), false_alarms.item(), correct_neg.item()


def svd_reconstruct_batch(U, S, Vh, d):
    """秩-d 重构: U[:, :, :d] @ diag(S[:, :d]) @ Vh[:, :d, :]"""
    return torch.bmm(U[:, :, :d] * S[:, :d].unsqueeze(1), Vh[:, :d, :])


def csi_analysis_gpu(frames, label, thresholds, ranks, batch_size=16):
    """
    对每帧做 SVD，在不同秩 d 和不同阈值下计算 CSI 指标。
    按区域统计。
    """
    n = len(frames)
    H, W = frames[0].shape
    regions = get_regions(H, W)
    n_th = len(thresholds)
    n_d = len(ranks)
    n_reg = len(regions)
    reg_names = list(regions.keys())

    # 累加器: [n_regions, n_thresholds, n_ranks, 4]  (hits, misses, fa, cn)
    acc = np.zeros((n_reg, n_th, n_d, 4), dtype=np.float64)

    print(f"\n{'='*60}", flush=True)
    print(f"  CSI 分析: {label} ({n} 帧, {H}x{W})", flush=True)
    print(f"  秩: {ranks[0]}~{ranks[-1]} ({n_d} 个), 阈值: {n_th} 个", flush=True)
    print(f"  区域: {reg_names}", flush=True)
    print(f"{'='*60}", flush=True)
    t0 = time.time()

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        batch = np.stack(frames[s:e])
        bt = torch.tensor(batch, device=DEVICE, dtype=torch.float32)
        B = bt.shape[0]

        # 全 SVD
        U, S_vals, Vh = torch.linalg.svd(bt, full_matrices=False)

        # 对每个秩 d
        for id_, d in enumerate(ranks):
            recon = svd_reconstruct_batch(U, S_vals, Vh, d)
            recon = recon.clamp(min=0)  # VIL 非负

            # 对每个区域
            for ir, rname in enumerate(reg_names):
                rs, cs = regions[rname]
                o_reg = bt[:, rs, cs]
                r_reg = recon[:, rs, cs]

                # 对每个阈值
                for it, th in enumerate(thresholds):
                    h, m, fa, cn = compute_csi_metrics(o_reg, r_reg, th)
                    acc[ir, it, id_, 0] += h
                    acc[ir, it, id_, 1] += m
                    acc[ir, it, id_, 2] += fa
                    acc[ir, it, id_, 3] += cn

        if (s // batch_size) % 10 == 0:
            print(f"  进度: {e}/{n}", flush=True)

    # 计算指标
    hits = acc[:, :, :, 0]
    misses = acc[:, :, :, 1]
    fa = acc[:, :, :, 2]

    denom_csi = hits + misses + fa
    CSI = np.where(denom_csi > 0, hits / denom_csi, 0.0)

    denom_pod = hits + misses
    POD = np.where(denom_pod > 0, hits / denom_pod, 0.0)

    denom_far = hits + fa
    FAR = np.where(denom_far > 0, fa / denom_far, 0.0)

    # BIAS = (hits + fa) / (hits + misses)
    BIAS = np.where(denom_pod > 0, (hits + fa) / denom_pod, 0.0)

    dt = time.time() - t0
    print(f"  → 完成, 耗时 {dt:.1f}s", flush=True)

    # 打印关键信息
    full_idx = reg_names.index('全图')
    for it, th in enumerate(thresholds):
        best_d_90 = None
        for id_, d in enumerate(ranks):
            if CSI[full_idx, it, id_] >= 0.9:
                best_d_90 = d
                break
        csi_d10 = CSI[full_idx, it, min(np.searchsorted(ranks, 10), n_d-1)]
        csi_d50 = CSI[full_idx, it, min(np.searchsorted(ranks, 50), n_d-1)]
        print(f"  阈值={th:.4f}: CSI(d=10)={csi_d10:.4f}, CSI(d=50)={csi_d50:.4f}, "
              f"CSI≥0.9需d={'≥'+str(best_d_90) if best_d_90 else '>'+str(ranks[-1])}", flush=True)

    return dict(
        label=label, n_frames=n, H=H, W=W,
        thresholds=thresholds, ranks=ranks,
        reg_names=reg_names,
        CSI=CSI, POD=POD, FAR=FAR, BIAS=BIAS,
        acc=acc
    )


# ============================================================
# 绘图
# ============================================================

def plot_csi_results(results_dict, save_dir):
    colors_ds = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#ff7f0e'}
    ls_ds = {'SEVIR VIL': '-', '重庆 VIL': '--'}

    # 取第一个结果获取公共配置
    r0 = list(results_dict.values())[0]
    ranks = r0['ranks']
    reg_names = r0['reg_names']
    thresholds = r0['thresholds']
    n_th = len(thresholds)

    # ===== 图1: 全图 CSI vs d (每个阈值一条线) =====
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for idx, (name, r) in enumerate(results_dict.items()):
        ax = axes[idx]
        full_i = r['reg_names'].index('全图')
        cmap = plt.cm.viridis(np.linspace(0.1, 0.9, n_th))
        for it, th in enumerate(r['thresholds']):
            ax.plot(r['ranks'], r['CSI'][full_i, it, :],
                    color=cmap[it], lw=1.5, label=f'阈值={th:.4f}')
        ax.axhline(y=0.9, ls=':', color='red', lw=0.8, alpha=0.6)
        ax.set_xlabel('SVD 秩 $d$')
        ax.set_ylabel('CSI')
        ax.set_title(f'{name} — 全图 CSI vs 秩')
        ax.set_xlim(0, min(ranks[-1], 100))
        ax.set_ylim(0.5, 1.02)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'csi_fig1_csi_vs_d.png'), dpi=200)
    plt.close()
    print("  ✓ csi_fig1_csi_vs_d.png", flush=True)

    # ===== 图2: 不同区域 CSI 对比 (选中间阈值) =====
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    mid_th = n_th // 2  # 中间阈值
    region_colors = plt.cm.Set2(np.linspace(0, 1, len(reg_names)))
    for idx, (name, r) in enumerate(results_dict.items()):
        ax = axes[idx]
        for ir, rn in enumerate(r['reg_names']):
            ax.plot(r['ranks'], r['CSI'][ir, mid_th, :],
                    color=region_colors[ir], lw=1.5, label=rn)
        ax.axhline(y=0.9, ls=':', color='red', lw=0.8, alpha=0.6)
        ax.set_xlabel('SVD 秩 $d$')
        ax.set_ylabel('CSI')
        th_val = r['thresholds'][mid_th]
        ax.set_title(f'{name} — 区域对比 (阈值={th_val:.4f})')
        ax.set_xlim(0, min(ranks[-1], 80))
        ax.set_ylim(0.5, 1.02)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'csi_fig2_regions.png'), dpi=200)
    plt.close()
    print("  ✓ csi_fig2_regions.png", flush=True)

    # ===== 图3: POD / FAR / BIAS vs d (全图, 中间阈值) =====
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = ['POD', 'FAR', 'BIAS']
    ylabels = ['POD (命中率)', 'FAR (虚警率)', 'BIAS (频率偏差)']
    for mi, (metric, ylabel) in enumerate(zip(metrics, ylabels)):
        ax = axes[mi]
        for name, r in results_dict.items():
            full_i = r['reg_names'].index('全图')
            data = r[metric][full_i, mid_th, :]
            ax.plot(r['ranks'], data, color=colors_ds[name],
                    ls=ls_ds[name], lw=2, label=name)
        if metric == 'BIAS':
            ax.axhline(y=1.0, ls=':', color='gray', lw=0.8)
        ax.set_xlabel('SVD 秩 $d$')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} vs 秩 (阈值={thresholds[mid_th]:.4f})')
        ax.set_xlim(0, min(ranks[-1], 80))
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'csi_fig3_pod_far_bias.png'), dpi=200)
    plt.close()
    print("  ✓ csi_fig3_pod_far_bias.png", flush=True)

    # ===== 图4: CSI 热力图 (阈值 vs 秩 d) =====
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for idx, (name, r) in enumerate(results_dict.items()):
        ax = axes[idx]
        full_i = r['reg_names'].index('全图')
        csi_map = r['CSI'][full_i, :, :]  # (n_th, n_d)
        # 只显示前80阶
        d_max = min(np.searchsorted(r['ranks'], 80) + 1, len(r['ranks']))
        im = ax.imshow(csi_map[:, :d_max], aspect='auto', origin='lower',
                       cmap='RdYlGn', vmin=0.5, vmax=1.0,
                       extent=[r['ranks'][0], r['ranks'][d_max-1],
                               0, n_th])
        ax.set_xlabel('SVD 秩 $d$')
        ax.set_ylabel('阈值序号')
        ax.set_title(f'{name} — CSI 热力图')
        # y轴标注实际阈值
        yticks = np.arange(0, n_th, max(1, n_th//6)) + 0.5
        yticklabels = [f'{r["thresholds"][int(y)]:.4f}' for y in yticks - 0.5 if int(y) < n_th]
        ax.set_yticks(yticks[:len(yticklabels)])
        ax.set_yticklabels(yticklabels, fontsize=8)
        plt.colorbar(im, ax=ax, label='CSI')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'csi_fig4_heatmap.png'), dpi=200)
    plt.close()
    print("  ✓ csi_fig4_heatmap.png", flush=True)

    # ===== 图5: 综合面板 =====
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle('VIL 雷达回波 — SVD 重构 CSI 分析', fontsize=16, fontweight='bold')
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

    # (a)(b) 两个数据集 CSI vs d
    for idx, (name, r) in enumerate(results_dict.items()):
        ax = fig.add_subplot(gs[0, idx])
        full_i = r['reg_names'].index('全图')
        cmap = plt.cm.viridis(np.linspace(0.1, 0.9, n_th))
        for it, th in enumerate(r['thresholds']):
            ax.plot(r['ranks'], r['CSI'][full_i, it, :],
                    color=cmap[it], lw=1.2, label=f'{th:.4f}')
        ax.axhline(y=0.9, ls=':', color='red', lw=0.8)
        ax.set_xlabel('秩 $d$'); ax.set_ylabel('CSI')
        ax.set_title(f'({chr(97+idx)}) {name}')
        ax.set_xlim(0, 80); ax.set_ylim(0.5, 1.02)
        ax.legend(fontsize=5, ncol=2, title='阈值')
        ax.grid(True, alpha=0.3)

    # (c) 两数据集对比 (中间阈值)
    ax = fig.add_subplot(gs[0, 2])
    for name, r in results_dict.items():
        full_i = r['reg_names'].index('全图')
        ax.plot(r['ranks'], r['CSI'][full_i, mid_th, :],
                color=colors_ds[name], lw=2, label=name)
    ax.axhline(y=0.9, ls=':', color='red', lw=0.8)
    ax.set_xlabel('秩 $d$'); ax.set_ylabel('CSI')
    ax.set_title(f'(c) 数据集对比 (阈值={thresholds[mid_th]:.4f})')
    ax.set_xlim(0, 80); ax.set_ylim(0.5, 1.02)
    ax.legend(); ax.grid(True, alpha=0.3)

    # (d)(e) 区域对比
    for idx, (name, r) in enumerate(results_dict.items()):
        ax = fig.add_subplot(gs[1, idx])
        for ir, rn in enumerate(r['reg_names']):
            ax.plot(r['ranks'], r['CSI'][ir, mid_th, :],
                    color=region_colors[ir], lw=1.5, label=rn)
        ax.axhline(y=0.9, ls=':', color='red', lw=0.8)
        ax.set_xlabel('秩 $d$'); ax.set_ylabel('CSI')
        ax.set_title(f'({chr(100+idx)}) {name} 区域对比')
        ax.set_xlim(0, 80); ax.set_ylim(0.5, 1.02)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # (f) POD 对比
    ax = fig.add_subplot(gs[1, 2])
    for name, r in results_dict.items():
        full_i = r['reg_names'].index('全图')
        ax.plot(r['ranks'], r['POD'][full_i, mid_th, :],
                color=colors_ds[name], lw=2, label=f'{name} POD')
        ax.plot(r['ranks'], r['FAR'][full_i, mid_th, :],
                color=colors_ds[name], lw=2, ls=':', label=f'{name} FAR')
    ax.set_xlabel('秩 $d$'); ax.set_ylabel('POD / FAR')
    ax.set_title(f'(f) POD & FAR')
    ax.set_xlim(0, 80)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # (g)(h) 热力图
    for idx, (name, r) in enumerate(results_dict.items()):
        ax = fig.add_subplot(gs[2, idx])
        full_i = r['reg_names'].index('全图')
        csi_map = r['CSI'][full_i, :, :]
        d_max = min(np.searchsorted(r['ranks'], 80) + 1, len(r['ranks']))
        im = ax.imshow(csi_map[:, :d_max], aspect='auto', origin='lower',
                       cmap='RdYlGn', vmin=0.5, vmax=1.0,
                       extent=[r['ranks'][0], r['ranks'][d_max-1], 0, n_th])
        ax.set_xlabel('秩 $d$'); ax.set_ylabel('阈值序号')
        ax.set_title(f'({chr(103+idx)}) {name} CSI 热力图')
        plt.colorbar(im, ax=ax, label='CSI')

    # (i) 数值总结
    ax = fig.add_subplot(gs[2, 2])
    ax.axis('off')
    lines = ['— CSI 达到 0.9 所需最小秩 d —\n']
    for name, r in results_dict.items():
        lines.append(f'▸ {name} ({r["n_frames"]} 帧)')
        full_i = r['reg_names'].index('全图')
        for it, th in enumerate(r['thresholds']):
            d_csi90 = None
            for id_, d in enumerate(r['ranks']):
                if r['CSI'][full_i, it, id_] >= 0.9:
                    d_csi90 = d
                    break
            d_str = str(d_csi90) if d_csi90 else f'>{r["ranks"][-1]}'
            lines.append(f'  阈值 {th:.4f}: d ≥ {d_str}')
        lines.append('')
    ax.text(0.05, 0.95, '\n'.join(lines), transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.savefig(os.path.join(save_dir, 'csi_fig5_comprehensive.png'), dpi=200)
    plt.close()
    print("  ✓ csi_fig5_comprehensive.png", flush=True)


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

    # SEVIR 阈值: 物理单位 kg/m², 范围 0~47*47/255 ≈ 8.7
    # 轻(0.5) / 弱(1.0) / 中(2.0) / 较强(4.0) / 强(6.0) / 极强(8.0)
    sevir_thresholds = np.array([0.5, 1.0, 2.0, 4.0, 6.0, 8.0])

    # 重庆阈值: 归一化 0~1
    # 等效分位选取
    cq_all = np.concatenate([f.ravel() for f in cq_frames[:50]])
    cq_nz = cq_all[cq_all > 0.001]
    cq_thresholds = np.quantile(cq_nz, [0.3, 0.5, 0.7, 0.85, 0.95, 0.99])
    cq_thresholds = np.round(cq_thresholds, 5)
    print(f"  重庆阈值 (分位数): {cq_thresholds}", flush=True)

    # SVD 秩
    ranks = np.array([1,2,3,4,5,6,7,8,10,12,15,20,25,30,40,50,60,80,100,120,150,200])

    # CSI 分析
    results = {}
    results['SEVIR VIL'] = csi_analysis_gpu(sevir_frames, 'SEVIR VIL', sevir_thresholds, ranks, batch_size=16)
    results['重庆 VIL'] = csi_analysis_gpu(cq_frames, '重庆 VIL', cq_thresholds, ranks, batch_size=16)

    # 保存数值
    for name, r in results.items():
        tag = 'SEVIR' if 'SEVIR' in name else 'CQ'
        np.savez(os.path.join(SAVE_DIR, f'csi_{tag}.npz'),
                 CSI=r['CSI'], POD=r['POD'], FAR=r['FAR'], BIAS=r['BIAS'],
                 thresholds=r['thresholds'], ranks=r['ranks'],
                 reg_names=r['reg_names'])

    # 绘图
    print("\n绘图...", flush=True)
    plot_csi_results(results, SAVE_DIR)

    dt = time.time() - t_total
    print(f"\n总耗时: {dt:.1f}s", flush=True)
