"""
SEVIR + 重庆 VIL — Universal Multifractal 综合分析 + MD报告生成
GPU加速 (PyTorch CUDA)
排除2024年重庆数据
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

SAVE_DIR = r'C:\Users\97290\Desktop\测试SEVIR回波的UM和气象'

# ============================================================
# 通用分析引擎
# ============================================================

def degrade_batch(bt, factor):
    B, H, W = bt.shape
    nH, nW = H // factor, W // factor
    return bt[:, :nH*factor, :nW*factor].reshape(B, nH, factor, nW, factor).mean(dim=(2, 4))


def spectral_gpu(frames_list, label=''):
    if not frames_list:
        return None, None, np.nan, 0
    ny, nx = frames_list[0].shape
    cy, cx = ny//2, nx//2
    y_idx = torch.arange(ny, device=DEVICE) - cy
    x_idx = torch.arange(nx, device=DEVICE) - cx
    yy, xx = torch.meshgrid(y_idx, x_idx, indexing='ij')
    r = torch.sqrt(yy.float()**2 + xx.float()**2).long().ravel()
    max_r = min(cy, cx)
    vm = (r > 0) & (r < max_r)
    rv = r[vm]
    P_sum = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    P_cnt = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    for ri in range(max_r):
        P_cnt[ri] = (rv == ri).sum().float()
    n = len(frames_list)
    bs = 32
    for s in range(0, n, bs):
        b = np.stack(frames_list[s:s+bs])
        bt = torch.tensor(b, device=DEVICE, dtype=torch.float32)
        bt = bt - bt.mean(dim=(1,2), keepdim=True)
        F = torch.fft.fft2(bt)
        P2d = (F.real**2 + F.imag**2) / (ny*nx)
        P2d = torch.fft.fftshift(P2d, dim=(1,2))
        for i in range(bt.shape[0]):
            P_sum.scatter_add_(0, rv.long(), P2d[i].ravel()[vm].double())
    nz = P_cnt > 0
    P_avg = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    P_avg[nz] = P_sum[nz] / (P_cnt[nz] * n)
    k = np.arange(max_r)
    Pn = P_avg.cpu().numpy()
    v = (k > 0) & (Pn > 0)
    ko, Po = k[v], Pn[v]
    fm = (ko >= 3) & (ko <= min(ko[-1], max_r//2))
    sl, ic, rv2, _, _ = linregress(np.log10(ko[fm]), np.log10(Po[fm]+1e-30))
    beta = -sl
    return ko, Po, beta, rv2**2


def tm_gpu(frames_list, q_values=None):
    if not frames_list:
        return None, None, None, None, None
    if q_values is None:
        q_values = np.arange(0.1, 3.55, 0.1)
    N = frames_list[0].shape[0]
    factors = [f for f in [1,2,3,4,6,8,12,16,24,32,48,64,96,128,192] if N % f == 0]
    lam = np.array([N/f for f in factors], dtype=float)
    nq, nlam = len(q_values), len(factors)
    mom = torch.zeros((nq, nlam), device=DEVICE, dtype=torch.float64)
    n = len(frames_list)
    bs = 64
    for s in range(0, n, bs):
        b = np.stack(frames_list[s:s+bs])
        bt = torch.tensor(b, device=DEVICE, dtype=torch.float32).clamp(min=1e-6)
        for j, factor in enumerate(factors):
            deg = degrade_batch(bt, factor)
            mn = deg.mean(dim=(1,2), keepdim=True).clamp(min=1e-10)
            norm = deg / mn
            for i, q in enumerate(q_values):
                m = (norm ** q).mean(dim=(1,2))
                mom[i, j] += torch.log10(m.clamp(min=1e-30)).sum().double()
    ma = (mom / n).cpu().numpy()
    ll = np.log10(lam)
    Kq = np.zeros(nq)
    Kr2 = np.zeros(nq)
    fm = (lam >= 3) & (lam <= N)
    for i in range(nq):
        sl, _, rv, _, _ = linregress(ll[fm], ma[i, fm])
        Kq[i] = sl
        Kr2[i] = rv**2
    return q_values, Kq, lam, ma, Kr2


def dtm_gpu(frames_list, q_fix=1.5, eta_values=None):
    if not frames_list:
        return None, None, np.nan, np.nan
    if eta_values is None:
        eta_values = np.arange(0.2, 3.55, 0.2)
    N = frames_list[0].shape[0]
    factors = [f for f in [1,2,3,4,6,8,12,16,24,32,48,64,96,128,192] if N % f == 0]
    lam = np.array([N/f for f in factors], dtype=float)
    ll = np.log10(lam)
    ne, nlam = len(eta_values), len(factors)
    ms = np.zeros((ne, nlam))
    n = len(frames_list)
    bs = 64
    for s in range(0, n, bs):
        b = np.stack(frames_list[s:s+bs])
        bt = torch.tensor(b, device=DEVICE, dtype=torch.float32).clamp(min=1e-6)
        for j, factor in enumerate(factors):
            deg = degrade_batch(bt, factor)
            mn = deg.mean(dim=(1,2), keepdim=True).clamp(min=1e-10)
            norm = deg / mn
            for ie, eta in enumerate(eta_values):
                pw = norm ** eta
                pm = pw.mean(dim=(1,2), keepdim=True).clamp(min=1e-30)
                pn = pw / pm
                m = (pn ** q_fix).mean(dim=(1,2))
                ms[ie, j] += torch.log10(m.clamp(min=1e-30)).sum().item()
    ma = ms / n
    Kqe = np.zeros(ne)
    fm = (lam >= 3) & (lam <= N)
    for ie in range(ne):
        sl, _, _, _, _ = linregress(ll[fm], ma[ie, fm])
        Kqe[ie] = sl
    valid = Kqe > 0
    if np.sum(valid) > 3:
        le = np.log10(eta_values[valid])
        lk = np.log10(Kqe[valid])
        sl_a, ic_a, _, _, _ = linregress(le, lk)
        alpha = sl_a
        C1 = 10**ic_a * (alpha - 1) / (q_fix**alpha - q_fix) if abs(alpha-1)>0.01 else 10**ic_a / (q_fix * np.log(q_fix))
    else:
        alpha, C1 = np.nan, np.nan
    return eta_values, Kqe, alpha, C1


def fit_um(qv, Kq):
    def um_kq(q, alpha, C1):
        return np.where(np.abs(alpha-1)<0.01, C1*q*np.log(np.maximum(q,1e-10)),
                        C1/(alpha-1)*(q**alpha - q))
    v = qv > 0.05
    try:
        po, _ = curve_fit(um_kq, qv[v], Kq[v], p0=[1.5, 0.3],
                          bounds=([0.01,0.001],[2.0,2.0]), maxfev=10000)
        a, c = po
        pred = um_kq(qv[v], a, c)
        sr = np.sum((Kq[v]-pred)**2)
        st = np.sum((Kq[v]-np.mean(Kq[v]))**2)
        r2 = 1 - sr/st if st > 0 else 0
        return a, c, r2
    except:
        return np.nan, np.nan, 0


def full_analysis(frames, label):
    """完整UM分析流水线"""
    print(f"\n{'='*50}", flush=True)
    print(f"  {label} ({len(frames)} 帧)", flush=True)
    print(f"{'='*50}", flush=True)
    t0 = time.time()
    
    print("  谱分析...", end='', flush=True)
    k, P, beta, beta_r2 = spectral_gpu(frames)
    print(f" β={beta:.3f} (R²={beta_r2:.4f})", flush=True)
    
    print("  TM分析...", end='', flush=True)
    qv, Kq, lam, mom, Kr2 = tm_gpu(frames)
    i2 = np.argmin(np.abs(qv-2.0))
    print(f" K(2)={Kq[i2]:.4f}", flush=True)
    
    print("  K(q)拟合...", end='', flush=True)
    af, cf, r2f = fit_um(qv, Kq)
    print(f" α={af:.3f}, C₁={cf:.4f} (R²={r2f:.4f})", flush=True)
    
    print("  DTM分析...", end='', flush=True)
    eta, Kqe, ad, cd = dtm_gpu(frames)
    print(f" α={ad:.3f}, C₁={cd:.4f}", flush=True)
    
    K2 = Kq[i2]
    H = (beta - 1 + K2) / 2.0 if not np.isnan(beta) else np.nan
    dt = time.time() - t0
    print(f"  → 耗时 {dt:.1f}s", flush=True)
    
    return dict(label=label, k=k, P=P, beta=beta, beta_r2=beta_r2,
                qv=qv, Kq=Kq, lam=lam, mom=mom, Kr2=Kr2,
                af=af, cf=cf, r2f=r2f, eta=eta, Kqe=Kqe, ad=ad, cd=cd,
                K2=K2, H=H, n_frames=len(frames))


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


def load_chongqing(data_dir, exclude_2024=True, min_mean=0.001, max_frames=2000, stride=2):
    """重庆data值域0~1 (归一化VIL), min_mean需要很小"""
    files = sorted(glob.glob(os.path.join(data_dir, 'day_simple_*.npy')))
    if exclude_2024:
        files = [f for f in files if '2024' not in os.path.basename(f)]
    print(f"  找到 {len(files)} 天数据 (排除2024={exclude_2024})", flush=True)
    frames = []
    for fp in files:
        data = np.load(fp)  # (240, 384, 384)
        for t in range(0, data.shape[0], stride):
            fr = data[t]
            # 有效帧: 有足够比例的非背景像素
            coverage = np.mean(fr > 0.002)
            if coverage > 0.05:  # >5%区域有回波
                frames.append(fr)
                if len(frames) >= max_frames:
                    return frames
    return frames


# ============================================================
# 绘图
# ============================================================

def plot_fig1_spectra(results_dict, save_path):
    """图1: 功率谱对比"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    colors = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#ff7f0e'}
    for name, r in results_dict.items():
        if r['k'] is not None:
            lk = np.log10(r['k'])
            lP = np.log10(r['P']+1e-30)
            ax.plot(lk, lP, '-', c=colors.get(name,'gray'), lw=1.5, alpha=0.8,
                    label=f"{name}: β={r['beta']:.2f}")
            # 拟合线
            fm = (r['k']>=3) & (r['k']<=r['k'][-1]//2)
            x0, x1 = np.log10(r['k'][fm][0]), np.log10(r['k'][fm][-1])
            y0 = np.log10(r['P'][fm][0]+1e-30)
            ax.plot([x0,x1], [y0, y0-r['beta']*(x1-x0)], '--', c=colors.get(name,'gray'), lw=2)
    ax.set_xlabel('$\\log_{10}(k)$', fontsize=13)
    ax.set_ylabel('$\\log_{10}(P(k))$', fontsize=13)
    ax.set_title('径向功率谱 $P(k) \\sim k^{-\\beta}$', fontsize=14)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()


def plot_fig2_tm(results_dict, save_path):
    """图2: TM迹矩线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#ff7f0e'}
    
    for idx, (name, r) in enumerate(results_dict.items()):
        ax = axes[idx]
        lam = r['lam']
        ll = np.log10(lam)
        qtargets = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        cols = plt.cm.plasma(np.linspace(0.1, 0.9, len(qtargets)))
        for ci, qt in enumerate(qtargets):
            qi = np.argmin(np.abs(r['qv']-qt))
            ax.plot(ll, r['mom'][qi,:], 'o-', c=cols[ci], ms=4, lw=1.2,
                    label=f'q={r["qv"][qi]:.1f}')
        ax.set_xlabel('$\\log_{10}(\\lambda)$', fontsize=12)
        ax.set_ylabel('$\\log_{10}\\langle (\\varepsilon/\\langle\\varepsilon\\rangle)^q \\rangle$', fontsize=12)
        ax.set_title(f'{name} — Trace Moments', fontsize=13)
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()


def plot_fig3_kq(results_dict, save_path):
    """图3: K(q)对比 + 文献"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 文献参数
    lit = {
        'Schertzer & Lovejoy (rain)': (1.8, 0.15),
        'Tessier et al. (radar Z)': (1.5, 0.5),
        'De Montera (precip)': (1.7, 0.2),
        'Verrier (radar rain)': (1.6, 0.3),
    }
    clrs_lit = ['#e41a1c','#377eb8','#4daf4a','#984ea3']
    colors = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#ff7f0e'}
    markers = {'SEVIR VIL': 'o', '重庆 VIL': 's'}
    
    # (a) K(q) 曲线
    ax = axes[0]
    qf = np.linspace(0.1, 3.5, 200)
    for name, r in results_dict.items():
        ax.plot(r['qv'], r['Kq'], markers[name], c=colors[name], ms=4, label=name, zorder=5)
        if not np.isnan(r['af']):
            a, cc = r['af'], r['cf']
            K = cc/(a-1)*(qf**a-qf) if abs(a-1)>0.01 else cc*qf*np.log(qf)
            ax.plot(qf, K, '-', c=colors[name], lw=2, zorder=5)
    for i,(nm,(a,cc)) in enumerate(lit.items()):
        K = cc/(a-1)*(qf**a-qf) if a!=1 else cc*qf*np.log(qf)
        ax.plot(qf, K, '--', c=clrs_lit[i], lw=1.2, label=nm, alpha=0.6)
    ax.set_xlabel('$q$', fontsize=13); ax.set_ylabel('$K(q)$', fontsize=13)
    ax.set_title('$K(q)$ — 实测 vs 文献', fontsize=14)
    ax.legend(fontsize=7, loc='upper left'); ax.grid(True, alpha=0.3)
    
    # (b) 参数空间
    ax = axes[1]
    for i,(nm,(a,cc)) in enumerate(lit.items()):
        ax.scatter(a, cc, s=100, c=clrs_lit[i], marker='D', edgecolors='k', lw=0.8, label=nm, zorder=5)
    for name, r in results_dict.items():
        if not np.isnan(r['af']):
            ax.scatter(r['af'], r['cf'], s=250, c=colors[name], marker='*',
                       edgecolors='k', lw=1.5, label=f"{name}\nα={r['af']:.2f}, C₁={r['cf']:.3f}", zorder=10)
    ax.set_xlabel('$\\alpha$ (Lévy index)', fontsize=13)
    ax.set_ylabel('$C_1$ (intermittency)', fontsize=13)
    ax.set_title('$(\\alpha, C_1)$ 参数空间', fontsize=14)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 2.2])
    ymax = max([r['cf'] for r in results_dict.values() if not np.isnan(r['cf'])] + [0.6]) * 1.5
    ax.set_ylim([0, ymax])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()


def plot_fig4_dtm(results_dict, save_path):
    """图4: DTM对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#ff7f0e'}
    
    for idx, (name, r) in enumerate(results_dict.items()):
        ax = axes[idx]
        v = r['Kqe'] > 0
        if np.any(v):
            le = np.log10(r['eta'][v])
            lk = np.log10(r['Kqe'][v])
            ax.plot(le, lk, 'o-', c=colors[name], ms=5, lw=1.2, label='实测')
            sl, ic, _, _, _ = linregress(le, lk)
            ax.plot(le, sl*le+ic, 'r--', lw=2, label=f'拟合斜率 α={sl:.2f}')
        ax.set_xlabel('$\\log_{10}(\\eta)$', fontsize=12)
        ax.set_ylabel('$\\log_{10}(K(q,\\eta))$', fontsize=12)
        ax.set_title(f'{name} — DTM (α={r["ad"]:.2f})', fontsize=13)
        ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()


def plot_fig5_r2(results_dict, save_path):
    """图5: TM拟合质量"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    colors = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#ff7f0e'}
    for name, r in results_dict.items():
        ax.plot(r['qv'], r['Kr2'], '-', c=colors[name], lw=1.5, label=name)
    ax.axhline(0.95, c='r', ls='--', alpha=0.5, label='$R^2=0.95$')
    ax.set_xlabel('$q$', fontsize=13); ax.set_ylabel('$R^2$', fontsize=13)
    ax.set_title('Trace Moment 标度拟合质量', fontsize=14)
    ax.set_ylim([0.5, 1.05]); ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()


def plot_fig6_samples(sevir_frames, cq_frames, save_path):
    """图6: 样本帧"""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i in range(4):
        ax = axes[0, i]
        if i < len(sevir_frames):
            im = ax.imshow(sevir_frames[i], cmap='turbo', vmin=0, vmax=10)
            ax.set_title(f'SEVIR #{i+1}', fontsize=11); ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax = axes[1, i]
        if i < len(cq_frames):
            im = ax.imshow(cq_frames[i], cmap='turbo', vmin=0, vmax=np.percentile(cq_frames[i], 99))
            ax.set_title(f'重庆 #{i+1}', fontsize=11); ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle('VIL 样本帧对比', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight'); plt.close()


def plot_fig7_comprehensive(results_dict, save_path):
    """图7: 六合一综合图"""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    colors = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#ff7f0e'}
    markers = {'SEVIR VIL': 'o', '重庆 VIL': 's'}
    lit = {'Schertzer (rain)': (1.8,0.15), 'Tessier (radar)': (1.5,0.5),
           'De Montera (precip)': (1.7,0.2), 'Verrier (rain)': (1.6,0.3)}
    clrs_lit = ['#e41a1c','#377eb8','#4daf4a','#984ea3']
    qf = np.linspace(0.1,3.5,200)
    
    # (a) 功率谱
    ax = axes[0,0]
    for name, r in results_dict.items():
        if r['k'] is not None:
            ax.plot(np.log10(r['k']), np.log10(r['P']+1e-30), '-', c=colors[name], lw=1.2,
                    label=f"{name}: β={r['beta']:.2f}")
    ax.set_xlabel('$\\log_{10}(k)$'); ax.set_ylabel('$\\log_{10}(P(k))$')
    ax.set_title('(a) 功率谱 $P(k) \\sim k^{-\\beta}$'); ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
    
    # (b) K(q)
    ax = axes[0,1]
    for name, r in results_dict.items():
        ax.plot(r['qv'], r['Kq'], markers[name], c=colors[name], ms=3, label=name+' (实测)')
        if not np.isnan(r['af']):
            a, cc = r['af'], r['cf']
            K = cc/(a-1)*(qf**a-qf) if abs(a-1)>0.01 else cc*qf*np.log(qf)
            ax.plot(qf, K, '-', c=colors[name], lw=2)
    for i,(nm,(a,cc)) in enumerate(lit.items()):
        K=cc/(a-1)*(qf**a-qf)
        ax.plot(qf, K, '--', c=clrs_lit[i], lw=1, label=nm, alpha=0.5)
    ax.set_xlabel('$q$'); ax.set_ylabel('$K(q)$')
    ax.set_title('(b) $K(q)$ vs 文献'); ax.legend(fontsize=6,loc='upper left'); ax.grid(True,alpha=0.3)
    
    # (c) DTM
    ax = axes[0,2]
    for name, r in results_dict.items():
        v = r['Kqe'] > 0
        if np.any(v):
            le=np.log10(r['eta'][v]); lk=np.log10(r['Kqe'][v])
            ax.plot(le, lk, markers[name]+'-', c=colors[name], ms=4,
                    label=f"{name}: α={r['ad']:.2f}")
            sl,ic,_,_,_ = linregress(le,lk)
            ax.plot(le, sl*le+ic, '--', c=colors[name], lw=1.5, alpha=0.5)
    ax.set_xlabel('$\\log_{10}(\\eta)$'); ax.set_ylabel('$\\log_{10}(K(q,\\eta))$')
    ax.set_title('(c) DTM → α'); ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
    
    # (d) R²
    ax = axes[1,0]
    for name, r in results_dict.items():
        ax.plot(r['qv'], r['Kr2'], '-', c=colors[name], lw=1.2, label=name)
    ax.axhline(0.95, c='r', ls='--', alpha=0.5)
    ax.set_xlabel('$q$'); ax.set_ylabel('$R^2$'); ax.set_ylim([0.5,1.05])
    ax.set_title('(d) TM拟合质量'); ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
    
    # (e) 参数空间
    ax = axes[1,1]
    for i,(nm,(a,cc)) in enumerate(lit.items()):
        ax.scatter(a,cc,s=80,c=clrs_lit[i],marker='D',edgecolors='k',lw=0.8,label=nm,zorder=3)
    for name, r in results_dict.items():
        if not np.isnan(r['af']):
            ax.scatter(r['af'],r['cf'],s=250,c=colors[name],marker='*',edgecolors='k',lw=1.5,
                       label=f"{name}",zorder=10)
    ax.set_xlabel('$\\alpha$'); ax.set_ylabel('$C_1$')
    ax.set_title('(e) $(\\alpha, C_1)$ 参数空间'); ax.legend(fontsize=7); ax.grid(True,alpha=0.3)
    ax.set_xlim([0,2.2])
    
    # (f) 总结表
    ax = axes[1,2]; ax.axis('off')
    txt = "━━━ UM 参数汇总 ━━━\n\n"
    txt += f"{'数据集':<16} {'β':>5} {'α':>6} {'C₁':>7} {'H':>6} {'K(2)':>7}\n"
    txt += "─"*48 + "\n"
    for name, r in results_dict.items():
        short = name[:14]
        txt += f"{short:<16} {r['beta']:>5.2f} {r['af']:>6.3f} {r['cf']:>7.4f} {r['H']:>6.3f} {r['K2']:>7.4f}\n"
    txt += "─"*48 + "\n\n"
    txt += "━━━ 文献参考 ━━━\n"
    for nm,(a,c) in lit.items():
        txt += f"  {nm}: α={a}, C₁={c}\n"
    ax.text(0.05,0.95,txt,transform=ax.transAxes,fontsize=10,va='top',fontfamily='monospace',
            bbox=dict(boxstyle='round',facecolor='lightyellow',alpha=0.8))
    ax.set_title('(f) 参数总结')
    
    plt.suptitle('VIL 雷达回波 — Universal Multifractal 综合分析', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()


# ============================================================
# MAIN
# ============================================================

def main():
    t_total = time.time()
    
    # 加载 SEVIR
    print("\n加载 SEVIR VIL (2017)...", flush=True)
    sevir_frames = load_sevir(r'C:\Users\97290\Desktop\datasets\sevir\data\vil', '2017', max_frames=1500)
    print(f"  SEVIR: {len(sevir_frames)} 帧, shape={sevir_frames[0].shape}", flush=True)
    
    # 加载重庆
    print("加载 重庆 VIL (2021-2023, 排除2024)...", flush=True)
    cq_frames = load_chongqing(
        r'C:\Users\97290\Desktop\datasets\2026chongqing\vil_gpu_daily_240_simple',
        exclude_2024=True, max_frames=2000, stride=3
    )
    print(f"  重庆: {len(cq_frames)} 帧, shape={cq_frames[0].shape}", flush=True)
    
    # 分析
    res_sevir = full_analysis(sevir_frames, 'SEVIR VIL')
    res_cq = full_analysis(cq_frames, '重庆 VIL')
    
    results = {'SEVIR VIL': res_sevir, '重庆 VIL': res_cq}
    
    # 绘图
    print("\n生成图表...", flush=True)
    plot_fig1_spectra(results, os.path.join(SAVE_DIR, 'fig1_spectra.png'))
    plot_fig2_tm(results, os.path.join(SAVE_DIR, 'fig2_tm.png'))
    plot_fig3_kq(results, os.path.join(SAVE_DIR, 'fig3_kq_comparison.png'))
    plot_fig4_dtm(results, os.path.join(SAVE_DIR, 'fig4_dtm.png'))
    plot_fig5_r2(results, os.path.join(SAVE_DIR, 'fig5_r2.png'))
    plot_fig6_samples(sevir_frames[:4], cq_frames[:4], os.path.join(SAVE_DIR, 'fig6_samples.png'))
    plot_fig7_comprehensive(results, os.path.join(SAVE_DIR, 'fig7_comprehensive.png'))
    
    # 汇总
    print("\n" + "="*60)
    print("          UM 参数汇总表")
    print("="*60)
    print(f"{'数据集':<16} {'β':>6} {'α(fit)':>8} {'C₁(fit)':>9} {'α(DTM)':>8} {'C₁(DTM)':>9} {'H':>7}")
    print("-"*60)
    for name, r in results.items():
        print(f"{name:<16} {r['beta']:>6.3f} {r['af']:>8.3f} {r['cf']:>9.4f} {r['ad']:>8.3f} {r['cd']:>9.4f} {r['H']:>7.3f}")
    print("-"*60)
    
    # 保存数值
    for name, r in results.items():
        tag = name.replace(' ','_')
        np.savez(os.path.join(SAVE_DIR, f'um_{tag}.npz'),
                 beta=r['beta'], alpha=r['af'], C1=r['cf'], alpha_dtm=r['ad'], C1_dtm=r['cd'],
                 H=r['H'], K2=r['K2'], qv=r['qv'], Kq=r['Kq'], Kr2=r['Kr2'],
                 eta=r['eta'], Kqe=r['Kqe'], k=r['k'], P=r['P'])
    
    dt = time.time() - t_total
    print(f"\n总耗时: {dt:.1f}s")
    print("全部完成!", flush=True)
    
    return results


if __name__ == '__main__':
    results = main()
