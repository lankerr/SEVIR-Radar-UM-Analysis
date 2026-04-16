"""
SVD 重构可视化 — 展示不同秩 d 下的重构质量
挑选有代表性的帧，展示原图 vs 重构图 vs 差异图
"""

import numpy as np
import h5py, os, glob, time
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
matplotlib.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}", flush=True)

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


def pick_representative_frames(frames, n=4):
    """挑选有代表性的帧: 按总能量排序, 取25/50/75/90分位"""
    energies = [np.sum(f**2) for f in frames]
    idx_sorted = np.argsort(energies)
    n_total = len(idx_sorted)
    percentiles = [25, 50, 75, 90]
    picks = []
    for p in percentiles[:n]:
        i = idx_sorted[int(n_total * p / 100)]
        picks.append(i)
    return picks


def svd_reconstruct_at_ranks(frame_np, ranks):
    """对单帧做 SVD, 返回各秩的重构"""
    t = torch.tensor(frame_np, device=DEVICE, dtype=torch.float32)
    U, S, Vh = torch.linalg.svd(t, full_matrices=False)
    
    # 能量
    S2 = S.double() ** 2
    total = S2.sum().item()
    cum = S2.cumsum(0).cpu().numpy()
    energy_ratio = cum / total
    
    recons = {}
    for d in ranks:
        rec = (U[:, :d] * S[:d].unsqueeze(0)) @ Vh[:d, :]
        rec = rec.clamp(min=0).cpu().numpy()
        recons[d] = rec
    
    return recons, energy_ratio, S.cpu().numpy()


# ============================================================
# 绘图函数
# ============================================================

def plot_single_frame_gallery(frame, recons, energy_ratio, ranks, title, vmax, cmap, save_path):
    """
    一帧的多秩重构画廊:
    行1: 原图 | d=r1 | d=r2 | d=r3 | d=r4
    行2: (空) | 差异  | 差异  | 差异  | 差异
    """
    n_ranks = len(ranks)
    fig, axes = plt.subplots(2, n_ranks + 1, figsize=(4*(n_ranks+1), 8))
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    norm = Normalize(vmin=0, vmax=vmax)
    
    # 原图
    ax = axes[0, 0]
    im = ax.imshow(frame, cmap=cmap, norm=norm)
    ax.set_title('原图', fontsize=11)
    ax.axis('off')
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im, cax=cax)
    
    # 差异行第一格: 显示奇异值衰减
    ax = axes[1, 0]
    ax.semilogy(np.arange(1, min(101, len(energy_ratio)+1)),
                1 - energy_ratio[:100], 'b-', lw=1.5)
    for d in ranks:
        e = energy_ratio[d-1] * 100
        ax.axvline(x=d, ls='--', color='red', alpha=0.5, lw=0.8)
        ax.text(d+1, 1-energy_ratio[d-1], f'd={d}\n{e:.1f}%', fontsize=7, color='red')
    ax.set_xlabel('秩 d', fontsize=9)
    ax.set_ylabel('残余能量 1-E(d)', fontsize=9)
    ax.set_title('能量曲线', fontsize=10)
    ax.set_xlim(0, 100)
    ax.grid(True, alpha=0.3)
    
    # 每个秩的重构和差异
    for j, d in enumerate(ranks):
        rec = recons[d]
        diff = np.abs(frame - rec)
        e_pct = energy_ratio[d-1] * 100
        mse = np.mean((frame - rec)**2)
        
        # 重构图
        ax = axes[0, j+1]
        im = ax.imshow(rec, cmap=cmap, norm=norm)
        ax.set_title(f'd = {d}  ({e_pct:.1f}%)\nMSE={mse:.4f}', fontsize=10)
        ax.axis('off')
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax)
        
        # 差异图
        ax = axes[1, j+1]
        diff_vmax = vmax * 0.3  # 差异 colorbar 缩放
        im = ax.imshow(diff, cmap='hot', vmin=0, vmax=diff_vmax)
        ax.set_title(f'|差异| (max={diff.max():.3f})', fontsize=9)
        ax.axis('off')
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {os.path.basename(save_path)}", flush=True)


def plot_multi_frame_comparison(frames_list, recons_list, energy_list, ranks, 
                                 labels, vmax, cmap, save_path):
    """
    多帧对比: 每行一帧, 列= 原图 | d=r1 | d=r2 | d=r3 | d=r4
    """
    n_frames = len(frames_list)
    n_cols = len(ranks) + 1
    fig, axes = plt.subplots(n_frames, n_cols, figsize=(3.5*n_cols, 3.2*n_frames))
    if n_frames == 1:
        axes = axes[np.newaxis, :]
    
    norm = Normalize(vmin=0, vmax=vmax)
    
    for row, (frame, recons, energy, label) in enumerate(zip(
            frames_list, recons_list, energy_list, labels)):
        # 原图
        ax = axes[row, 0]
        im = ax.imshow(frame, cmap=cmap, norm=norm)
        ax.set_ylabel(label, fontsize=9, rotation=0, labelpad=50, va='center')
        if row == 0:
            ax.set_title('原图', fontsize=10)
        ax.axis('off')
        
        # 重构
        for j, d in enumerate(ranks):
            ax = axes[row, j+1]
            rec = recons[d]
            e_pct = energy[d-1] * 100
            mse = np.mean((frame - rec)**2)
            im = ax.imshow(rec, cmap=cmap, norm=norm)
            if row == 0:
                ax.set_title(f'd={d}', fontsize=10)
            # 在图上标注
            ax.text(5, 15, f'{e_pct:.1f}%', color='white', fontsize=8,
                    fontweight='bold', bbox=dict(boxstyle='round,pad=0.2',
                    facecolor='black', alpha=0.6))
            ax.text(5, 370, f'MSE={mse:.4f}', color='white', fontsize=7,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6))
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {os.path.basename(save_path)}", flush=True)


def plot_diff_detail(frame, recons, ranks, vmax, cmap, save_path, title):
    """
    差异细节图: 原图 + 各秩差异热力图
    """
    n = len(ranks)
    fig, axes = plt.subplots(2, n, figsize=(4*n, 8))
    fig.suptitle(title, fontsize=13, fontweight='bold')
    
    norm = Normalize(vmin=0, vmax=vmax)
    
    for j, d in enumerate(ranks):
        rec = recons[d]
        diff = frame - rec  # 有正有负
        
        # 上行: 重构
        ax = axes[0, j]
        im = ax.imshow(rec, cmap=cmap, norm=norm)
        ax.set_title(f'd={d} 重构', fontsize=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # 下行: 差异 (正负)
        ax = axes[1, j]
        dmax = max(abs(diff.min()), abs(diff.max()), vmax*0.1)
        im = ax.imshow(diff, cmap='RdBu_r', vmin=-dmax, vmax=dmax)
        mse = np.mean(diff**2)
        ax.set_title(f'd={d} 差异 (MSE={mse:.4f})', fontsize=9)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {os.path.basename(save_path)}", flush=True)


# ============================================================
# 主程序
# ============================================================

if __name__ == '__main__':
    t0 = time.time()
    
    # 加载数据
    print("加载 SEVIR VIL ...", flush=True)
    sevir_frames = load_sevir(r'C:\Users\97290\Desktop\datasets\sevir\data\vil', max_frames=1500)
    print(f"  {len(sevir_frames)} 帧", flush=True)
    
    print("加载 重庆 VIL ...", flush=True)
    cq_frames = load_chongqing(r'C:\Users\97290\Desktop\datasets\2026chongqing\vil_gpu_daily_240_simple', max_frames=2000)
    print(f"  {len(cq_frames)} 帧", flush=True)
    
    # 选取代表帧
    sevir_picks = pick_representative_frames(sevir_frames, 4)
    cq_picks = pick_representative_frames(cq_frames, 4)
    print(f"SEVIR 选帧索引: {sevir_picks}", flush=True)
    print(f"重庆 选帧索引: {cq_picks}", flush=True)
    
    # SEVIR 秩: 对应 90%, 95%, 99% + 中间值
    sevir_ranks = [3, 7, 13, 36]   # ~80%, 90%, 95%, 99%
    cq_ranks = [5, 23, 41, 97]     # ~80%, 90%, 95%, 99%
    
    # ============ SEVIR 图 ============
    print("\n=== SEVIR VIL 重构可视化 ===", flush=True)
    
    # 逐帧详细图
    s_frames, s_recons, s_energies = [], [], []
    for idx, fi in enumerate(sevir_picks):
        frame = sevir_frames[fi]
        recons, energy, sigma = svd_reconstruct_at_ranks(frame, sevir_ranks)
        s_frames.append(frame)
        s_recons.append(recons)
        s_energies.append(energy)
        
        plot_single_frame_gallery(
            frame, recons, energy, sevir_ranks,
            f'SEVIR VIL 样本 #{idx+1} (帧 {fi}) — SVD 重构',
            vmax=10, cmap='jet',
            save_path=os.path.join(SAVE_DIR, f'recon_sevir_sample{idx+1}.png')
        )
    
    # 多帧对比总览
    plot_multi_frame_comparison(
        s_frames, s_recons, s_energies, sevir_ranks,
        [f'样本#{i+1}' for i in range(4)],
        vmax=10, cmap='jet',
        save_path=os.path.join(SAVE_DIR, 'recon_sevir_overview.png')
    )
    
    # 差异细节 (选能量最高的帧)
    best_i = 3  # 90分位(最强)
    plot_diff_detail(
        s_frames[best_i], s_recons[best_i], sevir_ranks,
        vmax=10, cmap='jet',
        save_path=os.path.join(SAVE_DIR, 'recon_sevir_diff.png'),
        title='SEVIR VIL 最强样本 — 重构差异'
    )
    
    # ============ 重庆 图 ============
    print("\n=== 重庆 VIL 重构可视化 ===", flush=True)
    
    c_frames, c_recons, c_energies = [], [], []
    for idx, fi in enumerate(cq_picks):
        frame = cq_frames[fi]
        recons, energy, sigma = svd_reconstruct_at_ranks(frame, cq_ranks)
        c_frames.append(frame)
        c_recons.append(recons)
        c_energies.append(energy)
        
        plot_single_frame_gallery(
            frame, recons, energy, cq_ranks,
            f'重庆 VIL 样本 #{idx+1} (帧 {fi}) — SVD 重构',
            vmax=0.01, cmap='jet',
            save_path=os.path.join(SAVE_DIR, f'recon_cq_sample{idx+1}.png')
        )
    
    plot_multi_frame_comparison(
        c_frames, c_recons, c_energies, cq_ranks,
        [f'样本#{i+1}' for i in range(4)],
        vmax=0.01, cmap='jet',
        save_path=os.path.join(SAVE_DIR, 'recon_cq_overview.png')
    )
    
    plot_diff_detail(
        c_frames[3], c_recons[3], cq_ranks,
        vmax=0.01, cmap='jet',
        save_path=os.path.join(SAVE_DIR, 'recon_cq_diff.png'),
        title='重庆 VIL 最强样本 — 重构差异'
    )
    
    # ============ 两数据集并排对比 (同一秩占比) ============
    print("\n=== 两数据集并排对比 ===", flush=True)
    # 对两个数据集都用 90%, 95%, 99% 对应的秩
    energy_labels = ['~80%', '90%', '95%', '99%']
    fig, axes = plt.subplots(4, 4, figsize=(18, 18))
    fig.suptitle('SVD 重构对比 — SEVIR vs 重庆 (按能量百分比)', fontsize=15, fontweight='bold')
    
    # 行: 原图 / 90% / 95% / 99%
    # 列: SEVIR原 | SEVIR重构 | 重庆原 | 重庆重构
    si = 3  # 选最强帧
    ci = 3
    
    row_labels = ['原图', f'~90%能量\nSEVIR d={sevir_ranks[1]}\n重庆 d={cq_ranks[1]}',
                  f'~95%能量\nSEVIR d={sevir_ranks[2]}\n重庆 d={cq_ranks[2]}',
                  f'~99%能量\nSEVIR d={sevir_ranks[3]}\n重庆 d={cq_ranks[3]}']
    
    for row in range(4):
        # SEVIR
        ax = axes[row, 0]
        if row == 0:
            data = s_frames[si]
        else:
            data = s_recons[si][sevir_ranks[row]]
        im = ax.imshow(data, cmap='jet', vmin=0, vmax=10)
        ax.axis('off')
        if row == 0:
            ax.set_title('SEVIR 原图', fontsize=11)
        else:
            e = s_energies[si][sevir_ranks[row]-1]*100
            mse = np.mean((s_frames[si] - data)**2)
            ax.set_title(f'SEVIR d={sevir_ranks[row]} ({e:.1f}%)\nMSE={mse:.3f}', fontsize=10)
        ax.set_ylabel(row_labels[row], fontsize=9, rotation=0, labelpad=80, va='center')
        
        # SEVIR 差异
        ax = axes[row, 1]
        if row == 0:
            ax.imshow(s_frames[si], cmap='jet', vmin=0, vmax=10)
            ax.set_title('SEVIR (参考)', fontsize=11)
        else:
            diff = np.abs(s_frames[si] - data)
            im = ax.imshow(diff, cmap='hot', vmin=0, vmax=3)
            ax.set_title(f'|差异|', fontsize=10)
        ax.axis('off')
        
        # 重庆
        ax = axes[row, 2]
        if row == 0:
            data_c = c_frames[ci]
        else:
            data_c = c_recons[ci][cq_ranks[row]]
        im = ax.imshow(data_c, cmap='jet', vmin=0, vmax=0.01)
        ax.axis('off')
        if row == 0:
            ax.set_title('重庆 原图', fontsize=11)
        else:
            e = c_energies[ci][cq_ranks[row]-1]*100
            mse = np.mean((c_frames[ci] - data_c)**2)
            ax.set_title(f'重庆 d={cq_ranks[row]} ({e:.1f}%)\nMSE={mse:.2e}', fontsize=10)
        
        # 重庆 差异
        ax = axes[row, 3]
        if row == 0:
            ax.imshow(c_frames[ci], cmap='jet', vmin=0, vmax=0.01)
            ax.set_title('重庆 (参考)', fontsize=11)
        else:
            diff_c = np.abs(c_frames[ci] - data_c)
            im = ax.imshow(diff_c, cmap='hot', vmin=0, vmax=0.003)
            ax.set_title(f'|差异|', fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'recon_comparison.png'), dpi=180, bbox_inches='tight')
    plt.close()
    print("  ✓ recon_comparison.png", flush=True)
    
    dt = time.time() - t0
    print(f"\n总耗时: {dt:.1f}s", flush=True)
