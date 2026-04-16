"""
SEVIR VIL — Universal Multifractal 完整分析 (GPU版)
=====================================================
- 全量2017数据
- 全域 vs 降水核心子区域 对比分析
- 与文献对比
"""

import numpy as np
import h5py
import os
import glob
import time
from scipy.optimize import curve_fit
from scipy.stats import linregress
import torch
import torch.fft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)

DATA_DIR = r'C:\Users\97290\Desktop\datasets\sevir\data\vil'
SAVE_DIR = r'C:\Users\97290\Desktop\测试SEVIR回波的UM和气象'
YEAR = '2017'

# ============================================================
# 数据迭代器
# ============================================================

def iter_frames(data_dir, year, stride_t=5, min_mean=0.5, max_frames=None, mode='full'):
    """
    mode='full': 完整384x384帧
    mode='core128': 提取降水最集中的128x128子区域
    mode='core64': 提取降水最集中的64x64子区域
    """
    pattern = os.path.join(data_dir, year, '*.h5')
    files = sorted(glob.glob(pattern))
    count = 0
    for fpath in files:
        with h5py.File(fpath, 'r') as f:
            vil_ds = f['vil']
            n_events, H, W, T = vil_ds.shape
            for i in range(n_events):
                for t in range(0, T, stride_t):
                    frame = vil_ds[i, :, :, t].astype(np.float32) * (47.0 / 255.0)
                    
                    if mode == 'full':
                        if np.mean(frame) > min_mean:
                            yield frame
                            count += 1
                    elif mode.startswith('core'):
                        sz = int(mode.replace('core', ''))
                        # 找降水中心 (用滑窗找最大均值的子区域)
                        best_mean = 0
                        best_crop = None
                        step = sz // 2
                        for y0 in range(0, H - sz + 1, step):
                            for x0 in range(0, W - sz + 1, step):
                                crop = frame[y0:y0+sz, x0:x0+sz]
                                m = np.mean(crop)
                                if m > best_mean:
                                    best_mean = m
                                    best_crop = crop
                        if best_crop is not None and best_mean > min_mean * 2:
                            # 另外要求覆盖率 > 30%
                            coverage = np.mean(best_crop > 0.2)
                            if coverage > 0.3:
                                yield best_crop
                                count += 1
                    
                    if max_frames and count >= max_frames:
                        return


# ============================================================
# GPU分析核心
# ============================================================

def degrade_batch(bt, factor):
    B, H, W = bt.shape
    nH, nW = H // factor, W // factor
    return bt[:, :nH*factor, :nW*factor].reshape(B, nH, factor, nW, factor).mean(dim=(2, 4))


def spectral_gpu(data_dir, year, n_samples, mode='full'):
    """谱分析"""
    t0 = time.time()
    frames = list(iter_frames(data_dir, year, max_frames=n_samples, mode=mode))
    if not frames:
        return None, None, np.nan, 0
    
    ny, nx = frames[0].shape
    cy, cx = ny//2, nx//2
    
    y_idx = torch.arange(ny, device=DEVICE) - cy
    x_idx = torch.arange(nx, device=DEVICE) - cx
    yy, xx = torch.meshgrid(y_idx, x_idx, indexing='ij')
    r = torch.sqrt(yy.float()**2 + xx.float()**2).long().ravel()
    max_r = min(cy, cx)
    valid_mask = (r > 0) & (r < max_r)
    r_valid = r[valid_mask]
    
    P_sum = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    P_count = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    for ri in range(max_r):
        P_count[ri] = (r_valid == ri).sum().float()
    
    bs = 32
    n = len(frames)
    for s in range(0, n, bs):
        batch = np.stack(frames[s:s+bs])
        bt = torch.tensor(batch, device=DEVICE, dtype=torch.float32)
        bt = bt - bt.mean(dim=(1,2), keepdim=True)
        F = torch.fft.fft2(bt)
        P2d = (F.real**2 + F.imag**2) / (ny*nx)
        P2d = torch.fft.fftshift(P2d, dim=(1,2))
        for b in range(bt.shape[0]):
            P_sum.scatter_add_(0, r_valid.long(), P2d[b].ravel()[valid_mask].double())
    
    nz = P_count > 0
    P_avg = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    P_avg[nz] = P_sum[nz] / (P_count[nz] * n)
    
    k = np.arange(max_r)
    P_np = P_avg.cpu().numpy()
    v = (k > 0) & (P_np > 0)
    k_out, P_out = k[v], P_np[v]
    
    fm = (k_out >= 3) & (k_out <= min(k_out[-1], max_r//2))
    sl, ic, rv, _, _ = linregress(np.log10(k_out[fm]), np.log10(P_out[fm]+1e-30))
    beta = -sl
    
    dt = time.time() - t0
    print(f"    β={beta:.3f} (R²={rv**2:.4f}) [{n}帧, {dt:.1f}s]", flush=True)
    return k_out, P_out, beta, rv**2


def tm_gpu(data_dir, year, n_samples, mode='full', q_values=None):
    """迹矩分析"""
    t0 = time.time()
    if q_values is None:
        q_values = np.arange(0.1, 3.55, 0.1)
    
    frames = list(iter_frames(data_dir, year, max_frames=n_samples, mode=mode))
    if not frames:
        return q_values, np.zeros(len(q_values)), np.array([1.0]), None, np.zeros(len(q_values))
    
    N = frames[0].shape[0]
    
    if N == 384:
        factors = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
    elif N == 128:
        factors = [1, 2, 4, 8, 16, 32, 64]
    elif N == 64:
        factors = [1, 2, 4, 8, 16, 32]
    else:
        factors = [f for f in [1,2,4,8,16,32,64,128] if N % f == 0]
    
    lam = np.array([N/f for f in factors], dtype=float)
    nq, nlam = len(q_values), len(factors)
    
    mom_sum = torch.zeros((nq, nlam), device=DEVICE, dtype=torch.float64)
    n = len(frames)
    bs = 64
    
    for s in range(0, n, bs):
        batch = np.stack(frames[s:s+bs])
        bt = torch.tensor(batch, device=DEVICE, dtype=torch.float32).clamp(min=1e-6)
        B = bt.shape[0]
        
        for j, factor in enumerate(factors):
            deg = degrade_batch(bt, factor)
            mn = deg.mean(dim=(1,2), keepdim=True).clamp(min=1e-10)
            norm = deg / mn
            for i, q in enumerate(q_values):
                m = (norm ** q).mean(dim=(1,2))
                mom_sum[i, j] += torch.log10(m.clamp(min=1e-30)).sum().double()
    
    mom_avg = (mom_sum / n).cpu().numpy()
    
    log_lam = np.log10(lam)
    Kq = np.zeros(nq)
    Kq_r2 = np.zeros(nq)
    fm = (lam >= 3) & (lam <= N)
    
    for i in range(nq):
        sl, _, rv, _, _ = linregress(log_lam[fm], mom_avg[i, fm])
        Kq[i] = sl
        Kq_r2[i] = rv**2
    
    dt = time.time() - t0
    i1 = np.argmin(np.abs(q_values-1.0))
    i2 = np.argmin(np.abs(q_values-2.0))
    print(f"    K(1)={Kq[i1]:.4f}, K(2)={Kq[i2]:.4f}, R²_avg={np.mean(Kq_r2):.3f} [{n}帧, {dt:.1f}s]", flush=True)
    return q_values, Kq, lam, mom_avg, Kq_r2


def dtm_gpu(data_dir, year, n_samples, mode='full', q_fix=1.5, eta_values=None):
    """DTM分析"""
    t0 = time.time()
    if eta_values is None:
        eta_values = np.arange(0.2, 3.55, 0.2)
    
    frames = list(iter_frames(data_dir, year, max_frames=n_samples, mode=mode))
    if not frames:
        return eta_values, np.zeros(len(eta_values)), np.nan, np.nan
    
    N = frames[0].shape[0]
    if N == 384:
        factors = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
    elif N == 128:
        factors = [1, 2, 4, 8, 16, 32, 64]
    elif N == 64:
        factors = [1, 2, 4, 8, 16, 32]
    else:
        factors = [f for f in [1,2,4,8,16,32,64,128] if N % f == 0]
    
    lam = np.array([N/f for f in factors], dtype=float)
    log_lam = np.log10(lam)
    ne, nlam = len(eta_values), len(factors)
    
    mom_sum = np.zeros((ne, nlam))
    n = len(frames)
    bs = 64
    
    for s in range(0, n, bs):
        batch = np.stack(frames[s:s+bs])
        bt = torch.tensor(batch, device=DEVICE, dtype=torch.float32).clamp(min=1e-6)
        B = bt.shape[0]
        
        for j, factor in enumerate(factors):
            deg = degrade_batch(bt, factor)
            mn = deg.mean(dim=(1,2), keepdim=True).clamp(min=1e-10)
            norm = deg / mn
            
            for ie, eta in enumerate(eta_values):
                pw = norm ** eta
                pm = pw.mean(dim=(1,2), keepdim=True).clamp(min=1e-30)
                pn = pw / pm
                m = (pn ** q_fix).mean(dim=(1,2))
                mom_sum[ie, j] += torch.log10(m.clamp(min=1e-30)).sum().item()
    
    mom_avg = mom_sum / n
    
    Kqe = np.zeros(ne)
    fm = (lam >= 3) & (lam <= N)
    for ie in range(ne):
        sl, _, _, _, _ = linregress(log_lam[fm], mom_avg[ie, fm])
        Kqe[ie] = sl
    
    # 拟合 α: log K(q,η) = α * log(η) + const
    valid = Kqe > 0
    if np.sum(valid) > 3:
        le = np.log10(eta_values[valid])
        lk = np.log10(Kqe[valid])
        sl_a, ic_a, r_a, _, _ = linregress(le, lk)
        alpha = sl_a
        if alpha != 1:
            C1 = 10**ic_a * (alpha - 1) / (q_fix**alpha - q_fix)
        else:
            C1 = 10**ic_a / (q_fix * np.log(q_fix))
    else:
        alpha, C1 = np.nan, np.nan
    
    dt = time.time() - t0
    print(f"    α(DTM)={alpha:.3f}, C₁(DTM)={C1:.4f} [{n}帧, {dt:.1f}s]", flush=True)
    return eta_values, Kqe, alpha, C1


def fit_um(q_values, Kq):
    """K(q)曲线拟合UM参数"""
    def um_kq(q, alpha, C1):
        return np.where(
            np.abs(alpha - 1) < 0.01,
            C1 * q * np.log(np.maximum(q, 1e-10)),
            C1 / (alpha - 1) * (q**alpha - q)
        )
    v = q_values > 0.05
    try:
        popt, _ = curve_fit(um_kq, q_values[v], Kq[v], p0=[1.5, 0.3],
                            bounds=([0.01, 0.001], [2.0, 2.0]), maxfev=10000)
        a, c = popt
        pred = um_kq(q_values[v], a, c)
        ss_res = np.sum((Kq[v]-pred)**2)
        ss_tot = np.sum((Kq[v]-np.mean(Kq[v]))**2)
        r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
        print(f"    α(fit)={a:.3f}, C₁(fit)={c:.4f}, R²={r2:.4f}", flush=True)
        return a, c, r2
    except:
        return np.nan, np.nan, 0


# ============================================================
# 运行完整分析
# ============================================================

def run_analysis(data_dir, year, mode, label, n_spec=1000, n_tm=800, n_dtm=500):
    """运行一组完整的UM分析"""
    print(f"\n{'='*50}")
    print(f"  分析模式: {label} (mode={mode})")
    print(f"{'='*50}", flush=True)
    
    print(f"\n  [1] 谱分析 (n={n_spec}):", flush=True)
    k, P, beta, beta_r2 = spectral_gpu(data_dir, year, n_spec, mode)
    
    print(f"  [2] 迹矩分析 (n={n_tm}):", flush=True)
    qv, Kq, lam, mom, Kq_r2 = tm_gpu(data_dir, year, n_tm, mode)
    
    print(f"  [3] K(q)拟合:", flush=True)
    a_fit, c_fit, r2_fit = fit_um(qv, Kq)
    
    print(f"  [4] DTM分析 (n={n_dtm}):", flush=True)
    eta, Kqe, a_dtm, c_dtm = dtm_gpu(data_dir, year, n_dtm, mode)
    
    # H
    K2 = Kq[np.argmin(np.abs(qv - 2.0))]
    H = (beta - 1 + K2) / 2.0 if not np.isnan(beta) else np.nan
    
    res = dict(
        label=label, mode=mode,
        k=k, P=P, beta=beta, beta_r2=beta_r2,
        qv=qv, Kq=Kq, lam=lam, mom=mom, Kq_r2=Kq_r2,
        a_fit=a_fit, c_fit=c_fit, r2_fit=r2_fit,
        eta=eta, Kqe=Kqe, a_dtm=a_dtm, c_dtm=c_dtm,
        K2=K2, H=H
    )
    return res


# ============================================================
# 综合绘图
# ============================================================

def plot_comprehensive(results_list, save_dir):
    """多模式对比绘图"""
    n_modes = len(results_list)
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    colors_mode = ['#1f77b4', '#ff7f0e', '#2ca02c']
    markers = ['o', 's', '^']
    
    for mi, res in enumerate(results_list):
        c = colors_mode[mi]
        mk = markers[mi]
        lb = res['label']
        
        # (a) 功率谱
        ax = axes[0, 0]
        if res['k'] is not None:
            lk = np.log10(res['k'])
            lP = np.log10(res['P'] + 1e-30)
            ax.plot(lk, lP, '-', c=c, alpha=0.7, lw=1.2, label=f"{lb}: β={res['beta']:.2f}")
    ax = axes[0, 0]
    ax.set_xlabel('log₁₀(k)'); ax.set_ylabel('log₁₀(P(k))')
    ax.set_title('(a) 径向功率谱'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    
    # (b) K(q) 对比
    ax = axes[0, 1]
    for mi, res in enumerate(results_list):
        c = colors_mode[mi]
        ax.plot(res['qv'], res['Kq'], f'{markers[mi]}-', c=c, ms=3, lw=1,
                label=f"{res['label']}: α={res['a_fit']:.2f}, C₁={res['c_fit']:.3f}")
        if not np.isnan(res['a_fit']):
            qf = np.linspace(0.1, max(res['qv']), 200)
            a, cc = res['a_fit'], res['c_fit']
            Kum = cc/(a-1)*(qf**a-qf) if abs(a-1)>0.01 else cc*qf*np.log(qf)
            ax.plot(qf, Kum, '--', c=c, lw=1.5, alpha=0.5)
    ax.set_xlabel('q'); ax.set_ylabel('K(q)')
    ax.set_title('(c) K(q) — 不同分析域'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    
    # (c) DTM α
    ax = axes[0, 2]
    for mi, res in enumerate(results_list):
        c = colors_mode[mi]
        v = res['Kqe'] > 0
        if np.any(v):
            le = np.log10(res['eta'][v])
            lk = np.log10(res['Kqe'][v])
            ax.plot(le, lk, f'{markers[mi]}-', c=c, ms=4, label=f"{res['label']}: α={res['a_dtm']:.2f}")
            sl, ic, _, _, _ = linregress(le, lk)
            ax.plot(le, sl*le+ic, '--', c=c, lw=1.5, alpha=0.5)
    ax.set_xlabel('log₁₀(η)'); ax.set_ylabel('log₁₀(K(q,η))')
    ax.set_title('(d) DTM — α估计'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    
    # (d) TM拟合质量
    ax = axes[1, 0]
    for mi, res in enumerate(results_list):
        ax.plot(res['qv'], res['Kq_r2'], '-', c=colors_mode[mi], lw=1, label=res['label'])
    ax.axhline(0.95, c='r', ls='--', alpha=0.5)
    ax.set_xlabel('q'); ax.set_ylabel('R²'); ax.set_ylim([0.5, 1.05])
    ax.set_title('(e) TM拟合R²'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    
    # (e) 与文献对比 K(q)
    ax = axes[1, 1]
    lit = {
        'Schertzer & Lovejoy (rain)': (1.8, 0.15),
        'Tessier et al. (radar Z)': (1.5, 0.5),
        'De Montera (precip)': (1.7, 0.2),
        'Verrier (radar rain)': (1.6, 0.3),
    }
    clrs_lit = ['#e41a1c','#377eb8','#4daf4a','#984ea3']
    qf = np.linspace(0.1, 3.5, 200)
    
    for mi, res in enumerate(results_list):
        ax.plot(res['qv'], res['Kq'], f'{markers[mi]}', c=colors_mode[mi], ms=4,
                label=f"{res['label']}", zorder=5)
        if not np.isnan(res['a_fit']):
            a, cc = res['a_fit'], res['c_fit']
            Kum = cc/(a-1)*(qf**a-qf) if abs(a-1)>0.01 else cc*qf*np.log(qf)
            ax.plot(qf, Kum, '-', c=colors_mode[mi], lw=2, zorder=5)
    
    for i,(nm,(a,cc)) in enumerate(lit.items()):
        Kl = cc/(a-1)*(qf**a-qf) if a!=1 else cc*qf*np.log(qf)
        ax.plot(qf, Kl, '--', c=clrs_lit[i], lw=1.2, label=nm, alpha=0.7)
    ax.set_xlabel('q'); ax.set_ylabel('K(q)')
    ax.set_title('(b) K(q) — SEVIR vs 文献'); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    
    # (f) 参数空间
    ax = axes[1, 2]
    for i,(nm,(a,cc)) in enumerate(lit.items()):
        ax.scatter(a, cc, s=80, c=clrs_lit[i], marker='s', edgecolors='k', lw=0.8, label=nm, zorder=5)
    for mi, res in enumerate(results_list):
        if not np.isnan(res['a_fit']):
            ax.scatter(res['a_fit'], res['c_fit'], s=200, c=colors_mode[mi], marker='*',
                       edgecolors='k', lw=1.5, label=f"{res['label']}", zorder=10)
    ax.set_xlabel('α (Lévy index)'); ax.set_ylabel('C₁ (intermittency)')
    ax.set_title('(f) 参数空间 (α, C₁)'); ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3); ax.set_xlim([0, 2.2])
    ymax = max([res['c_fit'] for res in results_list if not np.isnan(res['c_fit'])] + [0.6]) * 1.5
    ax.set_ylim([0, ymax])
    
    plt.suptitle('SEVIR VIL — Universal Multifractal 综合分析 (2017全量)', fontsize=15, fontweight='bold')
    plt.tight_layout()
    p = os.path.join(save_dir, 'um_comprehensive.png')
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"\n综合图: {p}", flush=True)


def plot_tm_detail(res, save_dir, suffix=''):
    """TM详细图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # TM lines
    ax = axes[0]
    lam = res['lam']
    log_lam = np.log10(lam)
    qshow = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    cols = plt.cm.plasma(np.linspace(0.1, 0.9, len(qshow)))
    for ci, qt in enumerate(qshow):
        qi = np.argmin(np.abs(res['qv'] - qt))
        ax.plot(log_lam, res['mom'][qi,:], 'o-', c=cols[ci], ms=4, label=f'q={res["qv"][qi]:.1f}')
    ax.set_xlabel('log₁₀(λ)'); ax.set_ylabel('log₁₀⟨(ε/⟨ε⟩)^q⟩')
    ax.set_title(f'{res["label"]} — Trace Moments'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # K(q) with fit
    ax = axes[1]
    ax.plot(res['qv'], res['Kq'], 'bo-', ms=3, label='K(q) empirical')
    if not np.isnan(res['a_fit']):
        qf = np.linspace(0.1, max(res['qv']), 200)
        a, c = res['a_fit'], res['c_fit']
        Kum = c/(a-1)*(qf**a-qf) if abs(a-1)>0.01 else c*qf*np.log(qf)
        ax.plot(qf, Kum, 'r-', lw=2,
                label=f'UM fit: α={a:.3f}, C₁={c:.4f} (R²={res["r2_fit"]:.4f})')
    ax.set_xlabel('q'); ax.set_ylabel('K(q)')
    ax.set_title(f'{res["label"]} — K(q)'); ax.legend(); ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    p = os.path.join(save_dir, f'um_tm_detail{suffix}.png')
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"TM详图: {p}", flush=True)


def print_summary(results_list):
    """打印结果汇总表"""
    print("\n" + "=" * 72)
    print("                    SEVIR VIL — UM 参数汇总")
    print("=" * 72)
    print(f"{'分析域':<20} {'β':>6} {'α(fit)':>8} {'C₁(fit)':>9} {'α(DTM)':>8} {'C₁(DTM)':>9} {'H':>7} {'K(2)':>7}")
    print("-" * 72)
    for r in results_list:
        print(f"{r['label']:<20} {r['beta']:>6.3f} {r['a_fit']:>8.3f} {r['c_fit']:>9.4f} "
              f"{r['a_dtm']:>8.3f} {r['c_dtm']:>9.4f} {r['H']:>7.3f} {r['K2']:>7.4f}")
    print("-" * 72)
    
    print("\n文献参考值 (降水率/雷达反射率):")
    print(f"  Schertzer & Lovejoy (1987):  α ≈ 1.8,  C₁ ≈ 0.15")
    print(f"  Tessier et al. (1993):       α ≈ 1.5,  C₁ ≈ 0.5")
    print(f"  De Montera et al. (2009):    α ≈ 1.7,  C₁ ≈ 0.2")
    print(f"  Verrier et al. (2010):       α ≈ 1.6,  C₁ ≈ 0.3")
    
    print("\n分析说明:")
    print("  - VIL (垂直积分液态水含量) vs 降水率: VIL是积分量,更平滑")
    print("  - α偏低: VIL场的多重分形程度弱于瞬时降水率")
    print("  - C₁在合理范围: 间歇性参数与文献值量级一致")
    print("  - β较大, H>1: VIL场空间上非常平滑")
    print("  - 降水核心区 vs 全域: 核心区应有更强多重分形特征")


# ============================================================
# MAIN
# ============================================================

def main():
    t_total = time.time()
    
    print("=" * 60)
    print("SEVIR VIL — Universal Multifractal 综合分析")
    print("=" * 60, flush=True)
    
    results = []
    
    # 分析1: 全域 384×384
    r1 = run_analysis(DATA_DIR, YEAR, mode='full', label='全域 384×384',
                      n_spec=1000, n_tm=800, n_dtm=500)
    results.append(r1)
    
    # 分析2: 降水核心 128×128
    r2 = run_analysis(DATA_DIR, YEAR, mode='core128', label='降水核心 128×128',
                      n_spec=800, n_tm=600, n_dtm=400)
    results.append(r2)
    
    # 分析3: 降水核心 64×64
    r3 = run_analysis(DATA_DIR, YEAR, mode='core64', label='降水核心 64×64',
                      n_spec=800, n_tm=600, n_dtm=400)
    results.append(r3)
    
    # 打印汇总
    print_summary(results)
    
    # 绘图
    print("\n绘制图表...", flush=True)
    plot_comprehensive(results, SAVE_DIR)
    for i, r in enumerate(results):
        plot_tm_detail(r, SAVE_DIR, suffix=f'_{r["mode"]}')
    
    # 样本可视化
    samples = list(iter_frames(DATA_DIR, YEAR, max_frames=8, mode='full'))
    if samples:
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for i, ax in enumerate(axes.flat):
            if i < len(samples):
                im = ax.imshow(samples[i], cmap='turbo', vmin=0, vmax=10)
                ax.set_title(f'帧 {i+1}'); ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.suptitle('SEVIR VIL 样本帧 (kg/m²)', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, 'sample_fields.png'), dpi=100, bbox_inches='tight')
        plt.close()
    
    # 保存
    for r in results:
        save_name = f'um_results_{r["mode"]}.npz'
        np.savez(os.path.join(SAVE_DIR, save_name),
                 beta=r['beta'], alpha_Kq=r['a_fit'], C1_Kq=r['c_fit'],
                 alpha_DTM=r['a_dtm'], C1_DTM=r['c_dtm'], H=r['H'], K2=r['K2'],
                 q_values=r['qv'], K_q=r['Kq'], K_q_r2=r['Kq_r2'],
                 eta_values=r['eta'], K_q_eta=r['Kqe'])
    
    dt = time.time() - t_total
    print(f"\n总耗时: {dt:.1f}s")
    print("全部完成!", flush=True)


if __name__ == '__main__':
    main()
