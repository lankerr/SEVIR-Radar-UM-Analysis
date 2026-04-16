"""
Universal Multifractal (UM) Analysis of SEVIR VIL Radar Echo Data
================================================================
GPU加速版 (PyTorch CUDA) + h5py流式读取

UM 模型三参数:
  α (alpha): 多重分形指数 / Lévy 指数 (0 ≤ α ≤ 2)
  C1: 平均场的余维数 / 间歇性参数
  H: Hurst 指数 (非守恒度)

分析方法:
  1. 谱分析 (Spectral Analysis) → β (谱斜率)
  2. 迹矩分析 (Trace Moment, TM) → K(q) 标度函数
  3. 双迹矩分析 (Double Trace Moment, DTM) → α, C1
  4. 由 β = 1 + 2H - K(2) 估计 H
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
print(f"使用设备: {DEVICE}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

# ============================================================
# 数据迭代器 (流式读取, 不预加载全部)
# ============================================================

def iter_vil_frames(data_dir, year='2017', stride_t=5, min_mean=0.5, max_frames=None):
    """
    生成器: 逐帧从h5文件读取VIL数据
    stride_t: 时间步间隔
    min_mean: 过滤低于此均值的帧 (kg/m²)
    """
    pattern = os.path.join(data_dir, year, '*.h5')
    files = sorted(glob.glob(pattern))
    count = 0
    for fpath in files:
        with h5py.File(fpath, 'r') as f:
            vil_ds = f['vil']  # shape (N, 384, 384, 49)
            n_events, H, W, T = vil_ds.shape
            for i in range(n_events):
                for t in range(0, T, stride_t):
                    frame = vil_ds[i, :, :, t].astype(np.float32)
                    frame_phys = frame * (47.0 / 255.0)
                    if np.mean(frame_phys) > min_mean:
                        yield frame_phys
                        count += 1
                        if max_frames and count >= max_frames:
                            return


def count_valid_frames(data_dir, year='2017', stride_t=5, min_mean=0.5):
    """快速统计有效帧数"""
    pattern = os.path.join(data_dir, year, '*.h5')
    files = sorted(glob.glob(pattern))
    count = 0
    for fpath in files:
        print(f"  扫描 {os.path.basename(fpath)}...", end='', flush=True)
        with h5py.File(fpath, 'r') as f:
            vil_ds = f['vil']
            n_events, H, W, T = vil_ds.shape
            # 快速扫描: 只读均值判断
            for i in range(n_events):
                for t in range(0, T, stride_t):
                    frame = vil_ds[i, :, :, t]
                    if np.mean(frame) * (47.0 / 255.0) > min_mean:
                        count += 1
        print(f" 累计 {count} 帧", flush=True)
    return count


# ============================================================
# 1. 谱分析 (GPU加速)
# ============================================================

def spectral_analysis_gpu(data_dir, year='2017', n_samples=500):
    """GPU加速的谱分析"""
    print("\n  [谱分析] 开始...", flush=True)
    t0 = time.time()
    
    # 预计算径向距离模板
    ny, nx = 384, 384
    cy, cx = ny // 2, nx // 2
    y_idx = torch.arange(ny, device=DEVICE) - cy
    x_idx = torch.arange(nx, device=DEVICE) - cx
    yy, xx = torch.meshgrid(y_idx, x_idx, indexing='ij')
    r = torch.sqrt(yy.float()**2 + xx.float()**2).long().ravel()
    max_r = min(cy, cx)
    valid_mask = (r > 0) & (r < max_r)
    r_valid = r[valid_mask]
    
    P_sum = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    P_count = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    
    # 预计算每个bin的计数
    for ri in range(max_r):
        P_count[ri] = (r_valid == ri).sum().float()
    
    n_processed = 0
    batch_size = 32
    batch = []
    
    for frame in iter_vil_frames(data_dir, year, max_frames=n_samples):
        batch.append(frame)
        if len(batch) >= batch_size:
            # 批量处理
            batch_tensor = torch.tensor(np.stack(batch), device=DEVICE, dtype=torch.float32)
            batch_tensor = batch_tensor - batch_tensor.mean(dim=(1,2), keepdim=True)
            
            F = torch.fft.fft2(batch_tensor)
            P2d = (F.real**2 + F.imag**2) / (ny * nx)
            P2d = torch.fft.fftshift(P2d, dim=(1,2))
            
            # 对batch中每帧做径向平均
            for b in range(P2d.shape[0]):
                p_flat = P2d[b].ravel()[valid_mask].double()
                P_sum.scatter_add_(0, r_valid.long(), p_flat)
            
            n_processed += len(batch)
            batch = []
            if n_processed % 100 == 0:
                print(f"    谱分析已处理 {n_processed} 帧...", flush=True)
    
    # 处理剩余batch
    if batch:
        batch_tensor = torch.tensor(np.stack(batch), device=DEVICE, dtype=torch.float32)
        batch_tensor = batch_tensor - batch_tensor.mean(dim=(1,2), keepdim=True)
        F = torch.fft.fft2(batch_tensor)
        P2d = (F.real**2 + F.imag**2) / (ny * nx)
        P2d = torch.fft.fftshift(P2d, dim=(1,2))
        for b in range(P2d.shape[0]):
            p_flat = P2d[b].ravel()[valid_mask].double()
            P_sum.scatter_add_(0, r_valid.long(), p_flat)
        n_processed += len(batch)
    
    # 平均
    nonzero = P_count > 0
    P_avg = torch.zeros(max_r, device=DEVICE, dtype=torch.float64)
    P_avg[nonzero] = P_sum[nonzero] / (P_count[nonzero] * n_processed)
    
    k = np.arange(max_r)
    P_np = P_avg.cpu().numpy()
    valid = (k > 0) & (P_np > 0)
    k_out = k[valid]
    P_out = P_np[valid]
    
    # 拟合谱斜率
    log_k = np.log10(k_out)
    log_P = np.log10(P_out + 1e-30)
    fit_mask = (k_out >= 3) & (k_out <= 150)
    slope, intercept, r_value, _, _ = linregress(log_k[fit_mask], log_P[fit_mask])
    beta = -slope
    
    dt = time.time() - t0
    print(f"\n  === 谱分析结果 === ({dt:.1f}s, {n_processed}帧)")
    print(f"  谱斜率 β = {beta:.4f} (R² = {r_value**2:.4f})")
    
    return k_out, P_out, beta, r_value**2


# ============================================================
# 2. 迹矩分析 (GPU加速)
# ============================================================

def degrade_field_gpu(field_batch, factor):
    """GPU批量降分辨率 field_batch: (B, H, W)"""
    B, H, W = field_batch.shape
    new_H = H // factor
    new_W = W // factor
    reshaped = field_batch[:, :new_H*factor, :new_W*factor].reshape(
        B, new_H, factor, new_W, factor
    )
    return reshaped.mean(dim=(2, 4))


def trace_moment_gpu(data_dir, year='2017', n_samples=300, q_values=None):
    """GPU加速的迹矩分析"""
    print("\n  [迹矩分析] 开始...", flush=True)
    t0 = time.time()
    
    if q_values is None:
        q_values = np.arange(0.1, 3.55, 0.1)
    
    N = 384  # field size
    factors = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
    # λ = N/factor: finest resolution has largest λ
    lambda_values = np.array([N / f for f in factors], dtype=float)
    n_q = len(q_values)
    n_lam = len(factors)
    
    q_tensor = torch.tensor(q_values, device=DEVICE, dtype=torch.float32)
    
    # 累加 log-moments
    moments_sum = torch.zeros((n_q, n_lam), device=DEVICE, dtype=torch.float64)
    n_processed = 0
    batch_size = 64
    batch = []
    
    for frame in iter_vil_frames(data_dir, year, max_frames=n_samples):
        batch.append(frame)
        if len(batch) >= batch_size:
            bt = torch.tensor(np.stack(batch), device=DEVICE, dtype=torch.float32)
            bt = bt.clamp(min=1e-6)
            B = bt.shape[0]
            
            for j, factor in enumerate(factors):
                degraded = degrade_field_gpu(bt, factor)  # (B, h, w)
                mean_val = degraded.mean(dim=(1,2), keepdim=True).clamp(min=1e-10)
                normalized = degraded / mean_val  # (B, h, w)
                
                for i, q in enumerate(q_values):
                    moment = (normalized ** q).mean(dim=(1,2))  # (B,)
                    log_moment = torch.log10(moment.clamp(min=1e-30))
                    moments_sum[i, j] += log_moment.sum().double()
            
            n_processed += B
            batch = []
            if n_processed % 100 == 0:
                print(f"    TM已处理 {n_processed} 帧...", flush=True)
    
    if batch:
        bt = torch.tensor(np.stack(batch), device=DEVICE, dtype=torch.float32)
        bt = bt.clamp(min=1e-6)
        B = bt.shape[0]
        for j, factor in enumerate(factors):
            degraded = degrade_field_gpu(bt, factor)
            mean_val = degraded.mean(dim=(1,2), keepdim=True).clamp(min=1e-10)
            normalized = degraded / mean_val
            for i, q in enumerate(q_values):
                moment = (normalized ** q).mean(dim=(1,2))
                log_moment = torch.log10(moment.clamp(min=1e-30))
                moments_sum[i, j] += log_moment.sum().double()
        n_processed += B
    
    moments_avg = (moments_sum / n_processed).cpu().numpy()
    
    # 拟合 K(q): <ε_λ^q> ~ λ^{K(q)}
    log_lambda = np.log10(lambda_values)
    K_q = np.zeros(n_q)
    K_q_r2 = np.zeros(n_q)
    # 拟合范围: λ from 3 to 192 (exclude extreme scales)
    fit_mask = (lambda_values >= 3) & (lambda_values <= 192)
    
    for i in range(n_q):
        slope, intercept, r_val, _, _ = linregress(log_lambda[fit_mask], moments_avg[i, fit_mask])
        K_q[i] = slope
        K_q_r2[i] = r_val ** 2
    
    dt = time.time() - t0
    idx1 = np.argmin(np.abs(q_values - 1.0))
    idx2 = np.argmin(np.abs(q_values - 2.0))
    print(f"\n  === 迹矩分析结果 === ({dt:.1f}s, {n_processed}帧)")
    print(f"  K(1) = {K_q[idx1]:.4f} (应接近0)")
    print(f"  K(2) = {K_q[idx2]:.4f}")
    print(f"  平均 R² = {np.mean(K_q_r2):.4f}")
    
    return q_values, K_q, lambda_values, moments_avg, K_q_r2


# ============================================================
# 3. 双迹矩分析 (GPU加速)
# ============================================================

def dtm_gpu(data_dir, year='2017', n_samples=200, q_fixed=1.5, eta_values=None):
    """GPU加速的双迹矩分析"""
    print("\n  [DTM分析] 开始...", flush=True)
    t0 = time.time()
    
    if eta_values is None:
        eta_values = np.arange(0.2, 3.55, 0.2)
    
    N = 384
    factors = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
    lambda_values = np.array([N / f for f in factors], dtype=float)
    log_lambda = np.log10(lambda_values)
    n_eta = len(eta_values)
    n_lam = len(factors)
    
    moments_sum = np.zeros((n_eta, n_lam))
    n_processed = 0
    batch_size = 64
    batch = []
    
    for frame in iter_vil_frames(data_dir, year, max_frames=n_samples):
        batch.append(frame)
        if len(batch) >= batch_size:
            bt = torch.tensor(np.stack(batch), device=DEVICE, dtype=torch.float32)
            bt = bt.clamp(min=1e-6)
            B = bt.shape[0]
            
            for j, factor in enumerate(factors):
                degraded = degrade_field_gpu(bt, factor)
                mean_val = degraded.mean(dim=(1,2), keepdim=True).clamp(min=1e-10)
                normalized = degraded / mean_val
                
                for ie, eta in enumerate(eta_values):
                    powered = normalized ** eta
                    pm = powered.mean(dim=(1,2), keepdim=True).clamp(min=1e-30)
                    powered_norm = powered / pm
                    moment = (powered_norm ** q_fixed).mean(dim=(1,2))
                    log_m = torch.log10(moment.clamp(min=1e-30))
                    moments_sum[ie, j] += log_m.sum().item()
            
            n_processed += B
            batch = []
            if n_processed % 100 == 0:
                print(f"    DTM已处理 {n_processed} 帧...", flush=True)
    
    if batch:
        bt = torch.tensor(np.stack(batch), device=DEVICE, dtype=torch.float32)
        bt = bt.clamp(min=1e-6)
        B = bt.shape[0]
        for j, factor in enumerate(factors):
            degraded = degrade_field_gpu(bt, factor)
            mean_val = degraded.mean(dim=(1,2), keepdim=True).clamp(min=1e-10)
            normalized = degraded / mean_val
            for ie, eta in enumerate(eta_values):
                powered = normalized ** eta
                pm = powered.mean(dim=(1,2), keepdim=True).clamp(min=1e-30)
                powered_norm = powered / pm
                moment = (powered_norm ** q_fixed).mean(dim=(1,2))
                log_m = torch.log10(moment.clamp(min=1e-30))
                moments_sum[ie, j] += log_m.sum().item()
        n_processed += B
    
    moments_avg = moments_sum / n_processed
    
    # 对每个η拟合斜率
    K_q_eta = np.zeros(n_eta)
    fit_mask = (lambda_values >= 3) & (lambda_values <= 192)
    
    for ie in range(n_eta):
        slope, _, _, _, _ = linregress(log_lambda[fit_mask], moments_avg[ie, fit_mask])
        K_q_eta[ie] = slope
    
    # 拟合 α
    valid = K_q_eta > 0
    if np.sum(valid) > 3:
        log_eta = np.log10(eta_values[valid])
        log_K = np.log10(K_q_eta[valid])
        slope_a, intercept_a, r_a, _, _ = linregress(log_eta, log_K)
        alpha_dtm = slope_a
        if alpha_dtm != 1:
            C1_dtm = 10**intercept_a * (alpha_dtm - 1) / (q_fixed**alpha_dtm - q_fixed)
        else:
            C1_dtm = 10**intercept_a / (q_fixed * np.log(q_fixed))
    else:
        alpha_dtm, C1_dtm, r_a = np.nan, np.nan, np.nan
    
    dt = time.time() - t0
    print(f"\n  === DTM结果 === ({dt:.1f}s, {n_processed}帧)")
    print(f"  α(DTM) = {alpha_dtm:.4f}")
    print(f"  C₁(DTM) = {C1_dtm:.4f}")
    
    return eta_values, K_q_eta, alpha_dtm, C1_dtm


# ============================================================
# 4. UM参数拟合
# ============================================================

def fit_um_parameters(q_values, K_q):
    """从K(q)曲线拟合UM参数"""
    def um_kq(q, alpha, C1):
        if alpha == 1:
            return C1 * q * np.log(q + 1e-10)
        return C1 / (alpha - 1) * (q**alpha - q)
    
    valid = q_values > 0.05
    try:
        popt, _ = curve_fit(um_kq, q_values[valid], K_q[valid],
                            p0=[1.5, 0.3], bounds=([0.01, 0.001], [2.0, 2.0]), maxfev=10000)
        alpha_fit, C1_fit = popt
        K_pred = um_kq(q_values[valid], alpha_fit, C1_fit)
        ss_res = np.sum((K_q[valid] - K_pred)**2)
        ss_tot = np.sum((K_q[valid] - np.mean(K_q[valid]))**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        print(f"\n  === K(q)拟合 ===")
        print(f"  α(fit) = {alpha_fit:.4f},  C₁(fit) = {C1_fit:.4f},  R² = {r2:.4f}")
        return alpha_fit, C1_fit, r2
    except Exception as e:
        print(f"  K(q)拟合失败: {e}")
        return np.nan, np.nan, 0


# ============================================================
# 5. 绘图
# ============================================================

def plot_all_results(k_spec, P_spec, beta, beta_r2,
                     q_values, K_q, K_q_r2,
                     lambda_values, moments_matrix,
                     eta_values, K_q_eta, alpha_dtm, C1_dtm,
                     alpha_fit, C1_fit, H, save_dir='.'):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    
    # (a) 功率谱
    ax = axes[0, 0]
    log_k = np.log10(k_spec)
    log_P = np.log10(P_spec + 1e-30)
    ax.plot(log_k, log_P, 'b-', alpha=0.7, linewidth=1)
    fit_mask = (k_spec >= 3) & (k_spec <= 150)
    if np.any(fit_mask):
        x0 = log_k[fit_mask][0]; x1 = log_k[fit_mask][-1]
        y0 = log_P[fit_mask][0]; y1 = y0 - beta * (x1 - x0)
        ax.plot([x0, x1], [y0, y1], 'r--', lw=2, label=f'β={beta:.2f} (R²={beta_r2:.3f})')
    ax.set_xlabel('log₁₀(k)'); ax.set_ylabel('log₁₀(P(k))')
    ax.set_title('(a) 径向功率谱'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # (b) TM
    ax = axes[0, 1]
    log_lam = np.log10(lambda_values)
    q_show = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(q_show)))
    for ci, q_target in enumerate(q_show):
        qi = np.argmin(np.abs(q_values - q_target))
        ax.plot(log_lam, moments_matrix[qi,:], 'o-', c=colors[ci], ms=3, label=f'q={q_values[qi]:.1f}')
    ax.set_xlabel('log₁₀(λ)'); ax.set_ylabel('log₁₀⟨ε^q⟩')
    ax.set_title('(b) 迹矩分析 (TM)'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    
    # (c) K(q)
    ax = axes[0, 2]
    ax.plot(q_values, K_q, 'bo-', ms=3, label='实测 K(q)')
    if not np.isnan(alpha_fit):
        q_fine = np.linspace(0.1, max(q_values), 200)
        K_um = C1_fit/(alpha_fit-1)*(q_fine**alpha_fit - q_fine) if alpha_fit != 1 else C1_fit*q_fine*np.log(q_fine)
        ax.plot(q_fine, K_um, 'r-', lw=2, label=f'UM: α={alpha_fit:.2f}, C₁={C1_fit:.3f}')
    ax.set_xlabel('q'); ax.set_ylabel('K(q)')
    ax.set_title('(c) 标度矩函数 K(q)'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # (d) DTM
    ax = axes[1, 0]
    valid = K_q_eta > 0
    if np.any(valid):
        le = np.log10(eta_values[valid]); lk = np.log10(K_q_eta[valid])
        ax.plot(le, lk, 'go-', ms=4, label='实测')
        sl, ic, _, _, _ = linregress(le, lk)
        ax.plot(le, sl*le+ic, 'r--', lw=2, label=f'斜率 α={sl:.2f}')
    ax.set_xlabel('log₁₀(η)'); ax.set_ylabel('log₁₀(K(q,η))')
    ax.set_title('(d) 双迹矩分析 (DTM)'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # (e) R²
    ax = axes[1, 1]
    ax.plot(q_values, K_q_r2, 'k-', lw=1)
    ax.axhline(0.95, c='r', ls='--', alpha=0.5, label='R²=0.95')
    ax.set_xlabel('q'); ax.set_ylabel('R²'); ax.set_ylim([0.5, 1.05])
    ax.set_title('(e) TM拟合质量'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # (f) 总结
    ax = axes[1, 2]; ax.axis('off')
    K2 = K_q[np.argmin(np.abs(q_values - 2.0))]
    txt = (
        f"━━━ SEVIR VIL  UM 分析 ━━━\n\n"
        f"谱分析:  β = {beta:.3f}\n\n"
        f"K(q)拟合:\n"
        f"  α  = {alpha_fit:.3f}\n"
        f"  C₁ = {C1_fit:.4f}\n\n"
        f"DTM:\n"
        f"  α  = {alpha_dtm:.3f}\n"
        f"  C₁ = {C1_dtm:.4f}\n\n"
        f"H = {H:.3f}\n"
        f"验证: β={beta:.3f} ≈ 1+2H-K(2)={1+2*H-K2:.3f}\n\n"
        f"━━━ 文献参考 (降水) ━━━\n"
        f"α ≈ 1.5~1.8,  C₁ ≈ 0.1~0.5\n"
        f"H ≈ 0.0~0.5,  β ≈ 1.5~2.5"
    )
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=11,
            va='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax.set_title('(f) 参数总结')
    
    plt.suptitle('SEVIR VIL 雷达回波 — Universal Multifractal 分析', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(save_dir, 'um_analysis_results.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  主图已保存: {path}", flush=True)


def plot_comparison(q_values, K_q, alpha_fit, C1_fit, save_dir='.'):
    """与文献对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    lit = {
        'Schertzer & Lovejoy\n(rain rate)': (1.8, 0.15),
        'Tessier et al.\n(radar Z)': (1.5, 0.5),
        'De Montera et al.\n(precip)': (1.7, 0.2),
        'Verrier et al.\n(radar rain)': (1.6, 0.3),
    }
    q_fine = np.linspace(0.1, max(q_values), 200)
    clrs = ['#e41a1c','#377eb8','#4daf4a','#984ea3']
    
    ax = axes[0]
    ax.plot(q_values, K_q, 'ko', ms=4, label='SEVIR VIL', zorder=5)
    if not np.isnan(alpha_fit):
        K_s = C1_fit/(alpha_fit-1)*(q_fine**alpha_fit-q_fine) if alpha_fit!=1 else C1_fit*q_fine*np.log(q_fine)
        ax.plot(q_fine, K_s, 'k-', lw=2, zorder=5)
    for i,(nm,(a,c)) in enumerate(lit.items()):
        K_l = c/(a-1)*(q_fine**a-q_fine) if a!=1 else c*q_fine*np.log(q_fine)
        ax.plot(q_fine, K_l, '--', c=clrs[i], lw=1.5, label=nm)
    ax.set_xlabel('q'); ax.set_ylabel('K(q)')
    ax.set_title('K(q) — SEVIR vs 文献'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    for i,(nm,(a,c)) in enumerate(lit.items()):
        ax.scatter(a, c, s=100, c=clrs[i], marker='s', edgecolors='k', lw=1, label=nm, zorder=5)
    if not np.isnan(alpha_fit):
        ax.scatter(alpha_fit, C1_fit, s=200, c='black', marker='*', edgecolors='red',
                   lw=2, label=f'SEVIR VIL\nα={alpha_fit:.2f}, C₁={C1_fit:.3f}', zorder=10)
    ax.set_xlabel('α'); ax.set_ylabel('C₁')
    ax.set_title('参数空间 (α, C₁)'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 2.2]); ax.set_ylim([0, max(1.0, C1_fit*1.5 if not np.isnan(C1_fit) else 1.0)])
    
    plt.tight_layout()
    path = os.path.join(save_dir, 'um_comparison_literature.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  对比图已保存: {path}", flush=True)


def plot_samples(data_dir, year, save_dir):
    """样本可视化"""
    frames = []
    for f in iter_vil_frames(data_dir, year, max_frames=8):
        frames.append(f)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i, ax in enumerate(axes.flat):
        if i < len(frames):
            im = ax.imshow(frames[i], cmap='turbo', vmin=0, vmax=10)
            ax.set_title(f'帧 {i+1}'); ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle('SEVIR VIL 样本帧 (kg/m²)', fontsize=14)
    plt.tight_layout()
    path = os.path.join(save_dir, 'sample_fields.png')
    plt.savefig(path, dpi=100, bbox_inches='tight'); plt.close()
    print(f"  样本图已保存: {path}", flush=True)


# ============================================================
# MAIN
# ============================================================

def main():
    DATA_DIR = r'C:\Users\97290\Desktop\datasets\sevir\data\vil'
    SAVE_DIR = r'C:\Users\97290\Desktop\测试SEVIR回波的UM和气象'
    YEAR = '2017'
    
    print("=" * 60)
    print("SEVIR VIL — Universal Multifractal 分析 (GPU版)")
    print("=" * 60)
    
    total_t0 = time.time()
    
    # 样本可视化
    print("\n[1/5] 样本可视化...", flush=True)
    plot_samples(DATA_DIR, YEAR, SAVE_DIR)
    
    # 谱分析
    print("\n[2/5] 谱分析...", flush=True)
    k_spec, P_spec, beta, beta_r2 = spectral_analysis_gpu(DATA_DIR, YEAR, n_samples=500)
    
    # 迹矩分析
    print("\n[3/5] 迹矩分析...", flush=True)
    q_values, K_q, lam_vals, moments_mat, K_q_r2 = trace_moment_gpu(
        DATA_DIR, YEAR, n_samples=300
    )
    
    # K(q) 拟合
    print("\n[4/5] K(q) 拟合...", flush=True)
    alpha_fit, C1_fit, r2_fit = fit_um_parameters(q_values, K_q)
    
    # DTM
    print("\n[5/5] DTM分析...", flush=True)
    eta_vals, K_q_eta, alpha_dtm, C1_dtm = dtm_gpu(DATA_DIR, YEAR, n_samples=200)
    
    # H
    K2 = K_q[np.argmin(np.abs(q_values - 2.0))]
    H = (beta - 1 + K2) / 2.0
    
    total_dt = time.time() - total_t0
    
    print("\n" + "=" * 60)
    print(f"完成! 总耗时: {total_dt:.1f}s")
    print("=" * 60)
    print(f"\n  β       = {beta:.4f}")
    print(f"  α(fit)  = {alpha_fit:.4f}")
    print(f"  C₁(fit) = {C1_fit:.4f}")
    print(f"  α(DTM)  = {alpha_dtm:.4f}")
    print(f"  C₁(DTM) = {C1_dtm:.4f}")
    print(f"  H       = {H:.4f}")
    print(f"\n  验证: β={beta:.3f} ≈ 1+2H-K(2)={1+2*H-K2:.3f}")
    
    # 绘图
    print("\n生成图表...", flush=True)
    plot_all_results(k_spec, P_spec, beta, beta_r2,
                     q_values, K_q, K_q_r2,
                     lam_vals, moments_mat,
                     eta_vals, K_q_eta, alpha_dtm, C1_dtm,
                     alpha_fit, C1_fit, H, save_dir=SAVE_DIR)
    plot_comparison(q_values, K_q, alpha_fit, C1_fit, save_dir=SAVE_DIR)
    
    # 保存数值
    np.savez(os.path.join(SAVE_DIR, 'um_results.npz'),
             beta=beta, alpha_Kq=alpha_fit, C1_Kq=C1_fit,
             alpha_DTM=alpha_dtm, C1_DTM=C1_dtm, H=H, K2=K2,
             q_values=q_values, K_q=K_q, K_q_r2=K_q_r2,
             eta_values=eta_vals, K_q_eta=K_q_eta,
             k_spec=k_spec, P_spec=P_spec)
    print("  结果已保存: um_results.npz")
    print("\n全部完成!", flush=True)


if __name__ == '__main__':
    main()
