"""
Universal Multifractal (UM) Analysis of SEVIR VIL Radar Echo Data
================================================================

基于 Schertzer & Lovejoy 的 Universal Multifractal 框架，
对 SEVIR 数据集的 VIL (Vertically Integrated Liquid) 雷达回波进行多重分形分析。

UM 模型三参数:
  α (alpha): 多重分形指数 / Lévy 指数 (0 ≤ α ≤ 2)
  C1: 平均场的余维数 / 间歇性参数
  H: Hurst 指数 (非守恒度)

分析方法:
  1. 谱分析 (Spectral Analysis) → β (谱斜率)
  2. 迹矩分析 (Trace Moment, TM) → K(q) 标度函数
  3. 双迹矩分析 (Double Trace Moment, DTM) → α, C1
  4. 由 β = 1 + 2H - K(2) 估计 H

参考文献:
  [1] Schertzer & Lovejoy, "Multifractals and rain" (经典UM框架)
  [2] "Generating a missing half of multifractal fields with a blunt extension of discrete cascades"
"""

import numpy as np
import h5py
import os
import glob
from scipy.optimize import curve_fit
from scipy.stats import linregress
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. 数据加载
# ============================================================

def load_sevir_vil(data_dir, year='2017', max_events=None):
    """加载SEVIR VIL数据，返回物理量 VIL (kg/m²)"""
    pattern = os.path.join(data_dir, year, '*.h5')
    files = sorted(glob.glob(pattern))
    print(f"找到 {len(files)} 个HDF5文件:")
    for f in files:
        print(f"  {os.path.basename(f)}")
    
    all_frames = []
    for fpath in files:
        with h5py.File(fpath, 'r') as f:
            vil = f['vil'][:]  # (N, 384, 384, 49), uint8
            n_events = vil.shape[0]
            if max_events is not None:
                n_events = min(n_events, max_events)
            for i in range(n_events):
                # 取每个事件的多个时间步
                for t in range(0, vil.shape[3], 5):  # 每隔5步取一帧
                    frame = vil[i, :, :, t].astype(np.float64)
                    # 转换为物理量 VIL (kg/m²) = pixel * 47/255
                    frame_phys = frame * 47.0 / 255.0
                    if np.mean(frame_phys) > 0.5:  # 过滤几乎全零的帧
                        all_frames.append(frame_phys)
        if max_events is not None and len(all_frames) > max_events * 10:
            break
    
    print(f"共加载 {len(all_frames)} 帧有效数据")
    return all_frames


# ============================================================
# 2. 谱分析 (Spectral Analysis)
# ============================================================

def radial_power_spectrum(field):
    """计算2D场的径向平均功率谱"""
    ny, nx = field.shape
    # 去均值
    field_centered = field - np.mean(field)
    # 2D FFT
    F = np.fft.fft2(field_centered)
    P2d = np.abs(F) ** 2 / (ny * nx)
    P2d = np.fft.fftshift(P2d)
    
    # 径向平均
    cy, cx = ny // 2, nx // 2
    y, x = np.ogrid[-cy:ny-cy, -cx:nx-cx]
    r = np.sqrt(x**2 + y**2).astype(int)
    
    max_r = min(cy, cx)
    radial_prof = np.zeros(max_r)
    counts = np.zeros(max_r)
    
    for i in range(ny):
        for j in range(nx):
            ri = int(np.sqrt((i - cy)**2 + (j - cx)**2))
            if 0 < ri < max_r:
                radial_prof[ri] += P2d[i, j]
                counts[ri] += 1
    
    mask = counts > 0
    radial_prof[mask] /= counts[mask]
    
    # 波数 (k = 1, 2, ..., max_r-1)
    k = np.arange(max_r)
    valid = (k > 0) & mask
    return k[valid], radial_prof[valid]


def radial_power_spectrum_fast(field):
    """快速版本：使用numpy的bincount进行径向平均"""
    ny, nx = field.shape
    field_centered = field - np.mean(field)
    F = np.fft.fft2(field_centered)
    P2d = np.abs(F) ** 2 / (ny * nx)
    P2d = np.fft.fftshift(P2d)
    
    cy, cx = ny // 2, nx // 2
    y_idx = np.arange(ny) - cy
    x_idx = np.arange(nx) - cx
    yy, xx = np.meshgrid(y_idx, x_idx, indexing='ij')
    r = np.sqrt(yy**2 + xx**2).astype(int).ravel()
    
    max_r = min(cy, cx)
    valid_mask = (r > 0) & (r < max_r)
    r_valid = r[valid_mask]
    P_valid = P2d.ravel()[valid_mask]
    
    counts = np.bincount(r_valid, minlength=max_r)
    sums = np.bincount(r_valid, weights=P_valid, minlength=max_r)
    
    nonzero = counts > 0
    k = np.arange(max_r)
    valid = nonzero & (k > 0)
    
    radial_prof = np.zeros(max_r)
    radial_prof[nonzero] = sums[nonzero] / counts[nonzero]
    
    return k[valid], radial_prof[valid]


def spectral_analysis(frames, n_samples=None):
    """对多帧数据进行谱分析，返回平均谱和谱斜率 β"""
    if n_samples is not None:
        indices = np.random.choice(len(frames), min(n_samples, len(frames)), replace=False)
    else:
        indices = range(len(frames))
    
    all_k, all_P = None, None
    count = 0
    
    for idx in indices:
        k, P = radial_power_spectrum_fast(frames[idx])
        if all_P is None:
            all_k = k
            all_P = np.zeros_like(P, dtype=np.float64)
        if len(P) == len(all_P):
            all_P += P
            count += 1
    
    all_P /= count
    
    # 拟合谱斜率 β: P(k) ~ k^(-β)
    # 排除最低和最高频率部分
    log_k = np.log10(all_k)
    log_P = np.log10(all_P + 1e-30)
    
    # 选择拟合范围，排除边界
    fit_mask = (all_k >= 3) & (all_k <= min(all_k[-1], 150))
    
    slope, intercept, r_value, p_value, std_err = linregress(
        log_k[fit_mask], log_P[fit_mask]
    )
    beta = -slope  # P(k) ~ k^(-β), so slope = -β
    
    print(f"\n=== 谱分析结果 ===")
    print(f"谱斜率 β = {beta:.4f} (R² = {r_value**2:.4f})")
    print(f"  β < 1: 场近似守恒")
    print(f"  β > 1: 场非守恒, 需要提取守恒通量")
    
    return all_k, all_P, beta, r_value**2


# ============================================================
# 3. 迹矩分析 (Trace Moment Analysis)
# ============================================================

def degrade_field(field, factor):
    """将场降分辨率（通过块平均）
    
    factor: 每个块的边长（像素数），必须整除field的尺寸
    """
    ny, nx = field.shape
    new_ny = ny // factor
    new_nx = nx // factor
    # 使用reshape和mean进行块平均
    degraded = field[:new_ny*factor, :new_nx*factor].reshape(
        new_ny, factor, new_nx, factor
    ).mean(axis=(1, 3))
    return degraded


def trace_moment_analysis(frames, q_values=None, n_samples=None):
    """
    迹矩分析 (TM)
    
    对场在不同分辨率 λ 下计算 <ε_λ^q>
    K(q) 是 log<ε_λ^q> vs log(λ) 的斜率
    
    Parameters
    ----------
    frames : list of 2D arrays
    q_values : array of q values
    n_samples : 使用的帧数
    
    Returns
    -------
    q_values, K_q, lambda_values, moments_matrix
    """
    if q_values is None:
        q_values = np.arange(0.1, 3.5, 0.1)
    
    if n_samples is not None:
        indices = np.random.choice(len(frames), min(n_samples, len(frames)), replace=False)
    else:
        indices = range(len(frames))
    
    # 场大小为384，可整除的因子: 1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,384
    # 使用2的幂次: 1,2,4,8,16,32,64,128
    # 加上一些中间值: 3,6,12,24,48,96,192
    factors = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
    # λ = L / l = 384 / (384/factor) = factor
    # 但通常 λ = outer_scale / resolution = 384 / (384/factor) = factor
    # 即 factor=1 → λ=1 (最高分辨率), factor=192 → λ=192 (最低)
    
    lambda_values = np.array(factors, dtype=float)
    
    n_q = len(q_values)
    n_lam = len(lambda_values)
    
    # 存储所有帧的矩
    all_moments = np.zeros((n_q, n_lam))
    count = 0
    
    for idx in indices:
        field = frames[idx]
        # 添加小的正值避免零值问题
        field_pos = field.copy()
        field_pos[field_pos <= 0] = 1e-6
        
        for j, factor in enumerate(factors):
            degraded = degrade_field(field_pos, factor)
            # 归一化：除以全局均值使其成为无量纲通量
            mean_val = np.mean(degraded)
            if mean_val > 0:
                normalized = degraded / mean_val
            else:
                normalized = degraded
            
            for i, q in enumerate(q_values):
                moment = np.mean(normalized ** q)
                all_moments[i, j] += np.log10(moment + 1e-30)
        
        count += 1
        if count % 50 == 0:
            print(f"  TM分析: 已处理 {count}/{len(list(indices))} 帧")
    
    all_moments /= count
    
    # 对每个q，拟合 log<ε^q> vs log(λ) 得到 K(q)
    log_lambda = np.log10(lambda_values)
    K_q = np.zeros(n_q)
    K_q_r2 = np.zeros(n_q)
    
    # 选择拟合范围（排除最小和最大尺度）
    fit_mask = (lambda_values >= 2) & (lambda_values <= 128)
    
    for i in range(n_q):
        slope, intercept, r_value, _, _ = linregress(
            log_lambda[fit_mask], all_moments[i, fit_mask]
        )
        K_q[i] = slope
        K_q_r2[i] = r_value ** 2
    
    print(f"\n=== 迹矩分析结果 ===")
    print(f"K(1) = {K_q[np.argmin(np.abs(q_values-1))]:.4f} (应接近0)")
    print(f"K(2) = {K_q[np.argmin(np.abs(q_values-2))]:.4f}")
    print(f"平均 R² = {np.mean(K_q_r2):.4f}")
    
    return q_values, K_q, lambda_values, all_moments, K_q_r2


# ============================================================
# 4. 双迹矩分析 (Double Trace Moment, DTM)
# ============================================================

def double_trace_moment(frames, q_fixed=1.5, eta_values=None, n_samples=None):
    """
    双迹矩分析 (DTM)
    
    通过改变 η 来分离 α 和 C1:
    对场 ε 取 η 次方: ε^(η)_λ = ε_λ^η / <ε_λ^η>
    然后计算 <(ε^(η))^q> ~ λ^{K(q,η)}
    
    UM 理论预测: K(q,η) = C1/(α-1) * η^α * (q^α - q)
    因此: log K(q,η) = α * log(η) + const
    
    Parameters
    ----------
    frames : list of 2D arrays
    q_fixed : 固定的q值
    eta_values : η值数组
    n_samples : 使用的帧数
    
    Returns
    -------
    eta_values, K_q_eta, alpha_dtm, C1_dtm
    """
    if eta_values is None:
        eta_values = np.arange(0.2, 3.5, 0.2)
    
    if n_samples is not None:
        indices = np.random.choice(len(frames), min(n_samples, len(frames)), replace=False)
    else:
        indices = range(len(frames))
    
    factors = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
    lambda_values = np.array(factors, dtype=float)
    log_lambda = np.log10(lambda_values)
    
    n_eta = len(eta_values)
    n_lam = len(lambda_values)
    
    # 对每个 η 值，计算 K(q_fixed, η)
    K_q_eta = np.zeros(n_eta)
    
    for ie, eta in enumerate(eta_values):
        moments = np.zeros(n_lam)
        count = 0
        
        for idx in indices:
            field = frames[idx]
            field_pos = field.copy()
            field_pos[field_pos <= 0] = 1e-6
            
            for j, factor in enumerate(factors):
                degraded = degrade_field(field_pos, factor)
                mean_val = np.mean(degraded)
                if mean_val > 0:
                    normalized = degraded / mean_val
                else:
                    normalized = degraded
                
                # 取 η 次方并重新归一化
                powered = normalized ** eta
                powered_mean = np.mean(powered)
                if powered_mean > 0:
                    powered_norm = powered / powered_mean
                else:
                    powered_norm = powered
                
                moment = np.mean(powered_norm ** q_fixed)
                moments[j] += np.log10(moment + 1e-30)
            
            count += 1
        
        moments /= count
        
        # 拟合得到 K(q_fixed, η)
        fit_mask = (lambda_values >= 2) & (lambda_values <= 128)
        slope, _, _, _, _ = linregress(log_lambda[fit_mask], moments[fit_mask])
        K_q_eta[ie] = slope
        
        if (ie + 1) % 5 == 0:
            print(f"  DTM分析: η = {eta:.1f}, K({q_fixed:.1f}, {eta:.1f}) = {slope:.4f}")
    
    # 拟合 log K(q,η) vs log(η) 得到 α
    # 需要确保 K_q_eta > 0
    valid = K_q_eta > 0
    if np.sum(valid) > 3:
        log_eta = np.log10(eta_values[valid])
        log_K = np.log10(K_q_eta[valid])
        
        slope_alpha, intercept_alpha, r_alpha, _, _ = linregress(log_eta, log_K)
        alpha_dtm = slope_alpha
        
        # 从截距推导 C1
        # K(q,η) = C1/(α-1) * η^α * (q^α - q)
        # log K(q,η) = α*log(η) + log(C1/(α-1) * (q^α - q))
        # intercept = log10(C1/(α-1) * (q^α - q))
        if alpha_dtm != 1:
            C1_dtm = 10**intercept_alpha * (alpha_dtm - 1) / (q_fixed**alpha_dtm - q_fixed)
        else:
            C1_dtm = 10**intercept_alpha / (q_fixed * np.log(q_fixed))
    else:
        alpha_dtm = np.nan
        C1_dtm = np.nan
        r_alpha = np.nan
    
    print(f"\n=== 双迹矩分析结果 ===")
    print(f"UM参数 (DTM法):")
    print(f"  α = {alpha_dtm:.4f} (R² = {r_alpha**2 if not np.isnan(r_alpha) else 0:.4f})")
    print(f"  C1 = {C1_dtm:.4f}")
    
    return eta_values, K_q_eta, alpha_dtm, C1_dtm


# ============================================================
# 5. UM参数拟合 (从K(q)曲线拟合)
# ============================================================

def fit_um_parameters(q_values, K_q):
    """
    从 K(q) 曲线拟合 UM 参数 α 和 C1
    
    UM 理论: K(q) = C1/(α-1) * (q^α - q),  α ≠ 1
             K(q) = C1 * q * log(q),         α = 1
    """
    # 使用 α ≠ 1 的情况
    def um_kq(q, alpha, C1):
        if alpha == 1:
            return C1 * q * np.log(q + 1e-10)
        return C1 / (alpha - 1) * (q**alpha - q)
    
    # 排除 q ≤ 0 和 q 接近 0 的点
    valid = q_values > 0.05
    
    try:
        popt, pcov = curve_fit(
            um_kq, q_values[valid], K_q[valid],
            p0=[1.5, 0.3],
            bounds=([0.01, 0.001], [2.0, 2.0]),
            maxfev=10000
        )
        alpha_fit, C1_fit = popt
        
        # 计算拟合优度
        K_pred = um_kq(q_values[valid], alpha_fit, C1_fit)
        ss_res = np.sum((K_q[valid] - K_pred) ** 2)
        ss_tot = np.sum((K_q[valid] - np.mean(K_q[valid])) ** 2)
        r2_fit = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        print(f"\n=== K(q) 曲线拟合结果 ===")
        print(f"UM参数 (K(q)拟合法):")
        print(f"  α = {alpha_fit:.4f}")
        print(f"  C1 = {C1_fit:.4f}")
        print(f"  拟合 R² = {r2_fit:.4f}")
        
        return alpha_fit, C1_fit, r2_fit
    except Exception as e:
        print(f"K(q) 拟合失败: {e}")
        return np.nan, np.nan, 0


# ============================================================
# 6. 绘图函数
# ============================================================

def plot_all_results(k_spec, P_spec, beta, beta_r2,
                     q_values, K_q, K_q_r2,
                     lambda_values, moments_matrix,
                     eta_values, K_q_eta, alpha_dtm, C1_dtm,
                     alpha_fit, C1_fit, H,
                     save_dir='.'):
    """生成所有分析结果的图"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    
    # --- (a) 功率谱 ---
    ax = axes[0, 0]
    log_k = np.log10(k_spec)
    log_P = np.log10(P_spec + 1e-30)
    ax.plot(log_k, log_P, 'b-', alpha=0.7, linewidth=1)
    # 拟合线
    fit_mask = (k_spec >= 3) & (k_spec <= 150)
    fit_x = np.array([log_k[fit_mask][0], log_k[fit_mask][-1]])
    fit_y = -beta * fit_x + (log_P[fit_mask][0] + beta * log_k[fit_mask][0])
    ax.plot(fit_x, fit_y, 'r--', linewidth=2, label=f'β = {beta:.2f} (R²={beta_r2:.3f})')
    ax.set_xlabel('log₁₀(k)')
    ax.set_ylabel('log₁₀(P(k))')
    ax.set_title('(a) 径向功率谱')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # --- (b) 迹矩 log<ε^q> vs log(λ) ---
    ax = axes[0, 1]
    q_plot_indices = [4, 9, 14, 19, 24, 29]  # q ≈ 0.5, 1.0, 1.5, 2.0, 2.5, 3.0
    log_lam = np.log10(lambda_values)
    colors_tm = plt.cm.viridis(np.linspace(0, 1, len(q_plot_indices)))
    for ci, qi in enumerate(q_plot_indices):
        if qi < len(q_values):
            ax.plot(log_lam, moments_matrix[qi, :], 'o-', color=colors_tm[ci],
                    markersize=3, label=f'q={q_values[qi]:.1f}')
    ax.set_xlabel('log₁₀(λ)')
    ax.set_ylabel('log₁₀⟨ε_λ^q⟩')
    ax.set_title('(b) 迹矩分析 (TM)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # --- (c) K(q) 曲线及UM拟合 ---
    ax = axes[0, 2]
    ax.plot(q_values, K_q, 'bo-', markersize=3, label='实测 K(q)')
    # UM拟合曲线
    if not np.isnan(alpha_fit):
        q_fine = np.linspace(0.1, max(q_values), 200)
        if alpha_fit != 1:
            K_um = C1_fit / (alpha_fit - 1) * (q_fine**alpha_fit - q_fine)
        else:
            K_um = C1_fit * q_fine * np.log(q_fine)
        ax.plot(q_fine, K_um, 'r-', linewidth=2,
                label=f'UM拟合: α={alpha_fit:.2f}, C₁={C1_fit:.3f}')
    ax.set_xlabel('q')
    ax.set_ylabel('K(q)')
    ax.set_title('(c) 标度矩函数 K(q)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # --- (d) DTM: log K(q,η) vs log(η) ---
    ax = axes[1, 0]
    valid = K_q_eta > 0
    if np.any(valid):
        ax.plot(np.log10(eta_values[valid]), np.log10(K_q_eta[valid]),
                'go-', markersize=4, label='实测')
        # 拟合线
        log_eta = np.log10(eta_values[valid])
        slope, intercept, _, _, _ = linregress(log_eta, np.log10(K_q_eta[valid]))
        fit_line = slope * log_eta + intercept
        ax.plot(log_eta, fit_line, 'r--', linewidth=2,
                label=f'斜率 α = {slope:.2f}')
    ax.set_xlabel('log₁₀(η)')
    ax.set_ylabel('log₁₀(K(q,η))')
    ax.set_title('(d) 双迹矩分析 (DTM)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # --- (e) K(q) 的 R² ---
    ax = axes[1, 1]
    ax.plot(q_values, K_q_r2, 'k-', linewidth=1)
    ax.axhline(y=0.95, color='r', linestyle='--', alpha=0.5, label='R²=0.95')
    ax.set_xlabel('q')
    ax.set_ylabel('R²')
    ax.set_title('(e) TM 拟合质量 R²(q)')
    ax.set_ylim([0.5, 1.05])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # --- (f) 参数总结 ---
    ax = axes[1, 2]
    ax.axis('off')
    summary_text = (
        f"━━━ SEVIR VIL UM 分析结果 ━━━\n\n"
        f"谱分析:\n"
        f"  β = {beta:.3f}\n\n"
        f"UM 参数 (K(q)拟合):\n"
        f"  α = {alpha_fit:.3f}\n"
        f"  C₁ = {C1_fit:.4f}\n\n"
        f"UM 参数 (DTM):\n"
        f"  α = {alpha_dtm:.3f}\n"
        f"  C₁ = {C1_dtm:.4f}\n\n"
        f"非守恒指数:\n"
        f"  H = {H:.3f}\n"
        f"  (β = 1 + 2H - K(2))\n\n"
        f"━━━ 文献参考值 (降水) ━━━\n"
        f"Schertzer & Lovejoy:\n"
        f"  α ≈ 1.5 ~ 1.8\n"
        f"  C₁ ≈ 0.1 ~ 0.5\n"
        f"  H ≈ 0.0 ~ 0.5\n"
        f"  β ≈ 1.5 ~ 2.5"
    )
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax.set_title('(f) 参数总结')
    
    plt.suptitle('SEVIR VIL 雷达回波 — Universal Multifractal 分析', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'um_analysis_results.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n图已保存至: {save_path}")
    plt.close()


def plot_comparison_with_literature(q_values, K_q, alpha_fit, C1_fit, save_dir='.'):
    """
    与文献结果对比图
    
    参考文献中典型的降水UM参数:
    - Schertzer & Lovejoy (1987): α≈1.8, C1≈0.15 (降水率)
    - Tessier et al. (1993): α≈1.5, C1≈0.5 (雷达反射率)
    - De Montera et al. (2009): α≈1.7, C1≈0.2 (降水)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 文献参数集
    lit_params = {
        'Schertzer & Lovejoy\n(rain rate)': {'alpha': 1.8, 'C1': 0.15},
        'Tessier et al.\n(radar reflectivity)': {'alpha': 1.5, 'C1': 0.5},
        'De Montera et al.\n(precipitation)': {'alpha': 1.7, 'C1': 0.2},
        'Verrier et al.\n(radar rainfall)': {'alpha': 1.6, 'C1': 0.3},
    }
    
    q_fine = np.linspace(0.1, max(q_values), 200)
    
    # --- (a) K(q) 对比 ---
    ax = axes[0]
    ax.plot(q_values, K_q, 'ko', markersize=4, label='SEVIR VIL (本研究)', zorder=5)
    
    if not np.isnan(alpha_fit):
        if alpha_fit != 1:
            K_sevir = C1_fit / (alpha_fit - 1) * (q_fine**alpha_fit - q_fine)
        else:
            K_sevir = C1_fit * q_fine * np.log(q_fine)
        ax.plot(q_fine, K_sevir, 'k-', linewidth=2, zorder=5)
    
    colors_lit = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']
    for i, (name, params) in enumerate(lit_params.items()):
        a, c = params['alpha'], params['C1']
        if a != 1:
            K_lit = c / (a - 1) * (q_fine**a - q_fine)
        else:
            K_lit = c * q_fine * np.log(q_fine)
        ax.plot(q_fine, K_lit, '--', color=colors_lit[i], linewidth=1.5, label=name)
    
    ax.set_xlabel('q', fontsize=12)
    ax.set_ylabel('K(q)', fontsize=12)
    ax.set_title('K(q) — SEVIR vs 文献', fontsize=13)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, max(q_values)])
    
    # --- (b) 参数空间对比 ---
    ax = axes[1]
    # 文献数据点
    for i, (name, params) in enumerate(lit_params.items()):
        ax.scatter(params['alpha'], params['C1'], s=100, c=colors_lit[i],
                   marker='s', edgecolors='black', linewidth=1, label=name, zorder=5)
    
    # SEVIR
    if not np.isnan(alpha_fit):
        ax.scatter(alpha_fit, C1_fit, s=200, c='black', marker='*',
                   edgecolors='red', linewidth=2, label=f'SEVIR VIL\nα={alpha_fit:.2f}, C₁={C1_fit:.3f}',
                   zorder=10)
    
    ax.set_xlabel('α (multifractality index)', fontsize=12)
    ax.set_ylabel('C₁ (intermittency parameter)', fontsize=12)
    ax.set_title('参数空间对比 (α, C₁)', fontsize=13)
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 2.2])
    ax.set_ylim([0, max(1.0, C1_fit * 1.5 if not np.isnan(C1_fit) else 1.0)])
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'um_comparison_literature.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"对比图已保存至: {save_path}")
    plt.close()


def plot_sample_fields(frames, save_dir='.'):
    """绘制一些样本场"""
    n_show = min(8, len(frames))
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i, ax in enumerate(axes.flat):
        if i < n_show:
            im = ax.imshow(frames[i], cmap='turbo', vmin=0, vmax=10)
            ax.set_title(f'帧 {i+1}')
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle('SEVIR VIL 样本帧 (kg/m²)', fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'sample_fields.png')
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    print(f"样本图保存至: {save_path}")
    plt.close()


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 60)
    print("SEVIR VIL 雷达回波 — Universal Multifractal 分析")
    print("=" * 60)
    
    # 配置
    DATA_DIR = r'C:\Users\97290\Desktop\datasets\sevir\data\vil'
    SAVE_DIR = r'C:\Users\97290\Desktop\测试SEVIR回波的UM和气象'
    YEAR = '2017'
    MAX_EVENTS = None  # None = 全部2017年数据
    N_SPEC_SAMPLES = 500   # 谱分析使用的帧数
    N_TM_SAMPLES = 300     # TM分析使用的帧数
    N_DTM_SAMPLES = 200    # DTM分析使用的帧数
    
    # 1. 加载数据
    print("\n[1/6] 加载数据...")
    frames = load_sevir_vil(DATA_DIR, year=YEAR, max_events=MAX_EVENTS)
    
    if len(frames) == 0:
        print("错误: 没有加载到有效数据!")
        return
    
    print(f"\n数据统计:")
    sample = frames[0]
    print(f"  帧大小: {sample.shape}")
    all_means = [np.mean(f) for f in frames[:100]]
    print(f"  均值范围: {min(all_means):.2f} ~ {max(all_means):.2f} kg/m²")
    print(f"  总帧数: {len(frames)}")
    
    # 2. 样本可视化
    print("\n[2/6] 样本可视化...")
    plot_sample_fields(frames, save_dir=SAVE_DIR)
    
    # 3. 谱分析
    print("\n[3/6] 谱分析...")
    k_spec, P_spec, beta, beta_r2 = spectral_analysis(frames, n_samples=N_SPEC_SAMPLES)
    
    # 4. 迹矩分析
    print("\n[4/6] 迹矩分析 (TM)...")
    q_values, K_q, lambda_values, moments_matrix, K_q_r2 = trace_moment_analysis(
        frames, n_samples=N_TM_SAMPLES
    )
    
    # 5. K(q) 拟合 UM 参数
    print("\n[5/6] K(q) 拟合 UM 参数...")
    alpha_fit, C1_fit, r2_fit = fit_um_parameters(q_values, K_q)
    
    # 6. 双迹矩分析
    print("\n[6/6] 双迹矩分析 (DTM)...")
    eta_values, K_q_eta, alpha_dtm, C1_dtm = double_trace_moment(
        frames, q_fixed=1.5, n_samples=N_DTM_SAMPLES
    )
    
    # 计算 H
    K2_idx = np.argmin(np.abs(q_values - 2.0))
    K2 = K_q[K2_idx]
    H = (beta - 1 + K2) / 2.0
    
    print("\n" + "=" * 60)
    print("最终 UM 参数总结")
    print("=" * 60)
    print(f"\n谱斜率:     β  = {beta:.4f}")
    print(f"\nK(q)拟合:   α  = {alpha_fit:.4f}")
    print(f"            C₁ = {C1_fit:.4f}")
    print(f"\nDTM:        α  = {alpha_dtm:.4f}")
    print(f"            C₁ = {C1_dtm:.4f}")
    print(f"\nHurst指数:  H  = {H:.4f}")
    print(f"\n验证: β ≈ 1 + 2H - K(2)")
    print(f"  β = {beta:.4f}")
    print(f"  1 + 2H - K(2) = {1 + 2*H - K2:.4f}")
    
    # 生成图表
    print("\n生成结果图...")
    plot_all_results(
        k_spec, P_spec, beta, beta_r2,
        q_values, K_q, K_q_r2,
        lambda_values, moments_matrix,
        eta_values, K_q_eta, alpha_dtm, C1_dtm,
        alpha_fit, C1_fit, H,
        save_dir=SAVE_DIR
    )
    
    plot_comparison_with_literature(q_values, K_q, alpha_fit, C1_fit, save_dir=SAVE_DIR)
    
    # 保存数值结果
    results = {
        'beta': beta,
        'alpha_Kq': alpha_fit,
        'C1_Kq': C1_fit,
        'alpha_DTM': alpha_dtm,
        'C1_DTM': C1_dtm,
        'H': H,
        'K2': K2,
        'q_values': q_values,
        'K_q': K_q,
        'K_q_r2': K_q_r2,
        'eta_values': eta_values,
        'K_q_eta': K_q_eta,
        'k_spec': k_spec,
        'P_spec': P_spec,
    }
    np.savez(os.path.join(SAVE_DIR, 'um_results.npz'), **results)
    print(f"\n数值结果已保存至: um_results.npz")
    
    print("\n分析完成!")


if __name__ == '__main__':
    main()
