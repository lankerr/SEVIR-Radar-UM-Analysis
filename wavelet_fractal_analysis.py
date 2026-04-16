"""
子波变换 (Wavelet Transform) 分形分析
====================================
使用高斯函数及其各阶导数作为母小波，对 SEVIR 和重庆 VIL 雷达回波进行：
  1. 连续子波变换 (CWT) 多尺度分析
  2. 子波系数幅值 vs 尺度的幂律拟合 → 提取局部 Hurst 指数
  3. 子波能量谱 (Wavelet Energy Spectrum) → 标度指数 α
  4. 局域奇异性检测 → 找到信号中的"尖刺"
  5. 多重分形子波分析 (WTMM) → 广义 Hurst 指数 h(q) 和多重分形谱 τ(q)

母小波族：
  - Gauss (DOG-0): 高斯函数本身 ψ(x) = exp(-x²/2)
  - DOG-1 (Mexican hat 的前身): 高斯一阶导数  ψ(x) = -x·exp(-x²/2)
  - DOG-2 (Mexican Hat / Ricker): 高斯二阶导数  ψ(x) = (1-x²)·exp(-x²/2)
  - DOG-3: 高斯三阶导数  ψ(x) = x(3-x²)·exp(-x²/2)

参考文献：
  Muzy, Bacry, Arnéodo (1993) "Multifractal Formalism for fractal signals"
"""

import numpy as np
import h5py, os, glob, time, json
from scipy.signal import fftconvolve
from scipy.optimize import curve_fit
from scipy.stats import linregress
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
matplotlib.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings('ignore')

SAVE_DIR = r'C:\Users\97290\Desktop\测试SEVIR回波的UM和气象'

# ============================================================
# 1. 母小波定义：高斯函数及其各阶导数 (DOG family)
# ============================================================

def gaussian_wavelet(x, order=0):
    """
    高斯函数的第 n 阶导数 (Derivative of Gaussian, DOG-n)
      order=0: 高斯函数本身   exp(-x²/2)
      order=1: 一阶导数       -x·exp(-x²/2)
      order=2: 二阶导数 (Mexican Hat)  (x²-1)·exp(-x²/2)
      order=3: 三阶导数       x(3-x²)·exp(-x²/2) (取负号)
    """
    g = np.exp(-x**2 / 2)
    if order == 0:
        return g
    elif order == 1:
        return -x * g
    elif order == 2:
        return (x**2 - 1) * g
    elif order == 3:
        return (-x**3 + 3*x) * g
    elif order == 4:
        return (x**4 - 6*x**2 + 3) * g
    else:
        raise ValueError(f"order={order} 未实现")


def make_wavelet_kernel(scale, order=2, n_points=None):
    """
    生成指定尺度和阶数的子波核
    ψ_{a}(x) = (1/√a) · ψ(x/a)
    """
    if n_points is None:
        n_points = max(int(10 * scale), 64)
    # 确保奇数
    if n_points % 2 == 0:
        n_points += 1
    half = n_points // 2
    x = np.arange(-half, half + 1, dtype=np.float64) / scale
    psi = gaussian_wavelet(x, order=order)
    # L2 归一化
    psi = psi / (np.sqrt(scale) * np.sqrt(np.sum(psi**2)))
    return psi


# ============================================================
# 2. 1D 连续子波变换 (CWT)
# ============================================================

def cwt_1d(signal, scales, order=2):
    """
    对 1D 信号做连续子波变换
    返回: coeffs[i_scale, i_position]
    """
    n = len(signal)
    coeffs = np.zeros((len(scales), n), dtype=np.float64)
    for i, a in enumerate(scales):
        kernel = make_wavelet_kernel(a, order=order)
        conv = fftconvolve(signal, kernel, mode='same')
        coeffs[i, :] = conv
    return coeffs


# ============================================================
# 3. 2D 连续子波变换 (各向同性)
# ============================================================

def cwt_2d_isotropic(field, scales, order=2):
    """
    对 2D 场做各向同性子波变换
    使用径向对称的 2D 子波: ψ(r) = DOG_n(r)
    返回: coeffs[i_scale] = 2D array (同 field.shape)
    """
    ny, nx = field.shape
    coeffs = np.zeros((len(scales), ny, nx), dtype=np.float64)
    for i, a in enumerate(scales):
        ksize = max(int(8 * a), 16)
        if ksize % 2 == 0:
            ksize += 1
        half = ksize // 2
        y = np.arange(-half, half + 1, dtype=np.float64)
        x = np.arange(-half, half + 1, dtype=np.float64)
        xx, yy = np.meshgrid(x, y)
        r = np.sqrt(xx**2 + yy**2) / a
        psi2d = gaussian_wavelet(r, order=order)
        psi2d = psi2d / (a * np.sqrt(np.sum(psi2d**2)))
        conv = fftconvolve(field, psi2d, mode='same')
        coeffs[i, :, :] = conv
    return coeffs


# ============================================================
# 4. 数据加载 (复用已有模式)
# ============================================================

def load_sevir(data_dir, year='2017', stride_t=5, min_mean=0.5, max_frames=500):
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


def load_chongqing(data_dir, exclude_2024=True, max_frames=500, stride=2):
    files = sorted(glob.glob(os.path.join(data_dir, 'day_simple_*.npy')))
    if exclude_2024:
        files = [f for f in files if '2024' not in os.path.basename(f)]
    frames = []
    for fp in files:
        data = np.load(fp)
        for t in range(0, data.shape[0], stride):
            fr = data[t]
            if np.mean(fr > 0.002) > 0.05:
                frames.append(fr.astype(np.float32))
                if len(frames) >= max_frames:
                    return frames
    return frames


# ============================================================
# 5. 子波能量谱分析 → 提取标度指数 α
# ============================================================

def wavelet_energy_spectrum_1d(signal, scales, order=2):
    """
    E(a) = (1/N) Σ |W(a,b)|^2
    对自相似信号: E(a) ∝ a^(2α+1)，其中 α 是 Hurst 指数 H
    """
    coeffs = cwt_1d(signal, scales, order=order)
    energy = np.mean(coeffs**2, axis=1)
    return energy


def wavelet_energy_spectrum_2d(field, scales, order=2):
    """2D场的子波能量谱"""
    coeffs = cwt_2d_isotropic(field, scales, order=order)
    energy = np.array([np.mean(c**2) for c in coeffs])
    return energy


def fit_scaling_exponent(scales, energy):
    """
    拟合 log(E) = α·log(a) + const
    返回 α 和 R²
    """
    mask = energy > 0
    log_a = np.log2(scales[mask])
    log_e = np.log2(energy[mask])
    slope, intercept, r_value, p_value, std_err = linregress(log_a, log_e)
    return slope, r_value**2, intercept


# ============================================================
# 6. 多重分形子波分析 (WTMM): h(q), τ(q), D(h)
# ============================================================

def wtmm_analysis(signal, scales, q_values, order=2):
    """
    子波变换模极大值法 (Wavelet Transform Modulus Maxima)
    计算:
      Z(q, a) = Σ_b |W(a,b)|^q   (q阶结构函数 / 配分函数)
      τ(q): Z(q, a) ∝ a^{τ(q)}  → 由 log-log 拟合得到
      h(q) = dτ/dq              → 广义 Hurst 指数
      D(h) = q·h - τ + 1        → 多重分形谱 (Legendre 变换)
    """
    coeffs = cwt_1d(signal, scales, order=order)  # (n_scales, n_pos)
    abs_coeffs = np.abs(coeffs)

    tau_q = np.zeros(len(q_values))
    for iq, q in enumerate(q_values):
        if q == 0:
            # Z(0, a) = Σ log|W|, 需特殊处理
            zq = np.array([np.sum(np.log(c[c > 1e-15])) for c in abs_coeffs])
        else:
            zq = np.array([np.sum(c**q) for c in abs_coeffs])
        mask = zq > 0
        if np.sum(mask) > 3:
            log_a = np.log2(scales[mask])
            log_z = np.log2(zq[mask])
            sl, _, _, _, _ = linregress(log_a, log_z)
            tau_q[iq] = sl
        else:
            tau_q[iq] = np.nan

    # h(q) = dτ/dq (数值微分)
    dq = np.diff(q_values)
    h_q = np.diff(tau_q) / dq
    q_mid = 0.5 * (q_values[:-1] + q_values[1:])

    # D(h) = q*h - τ + 1 (在 q_mid 处插值 τ)
    tau_mid = 0.5 * (tau_q[:-1] + tau_q[1:])
    D_h = q_mid * h_q - tau_mid + 1

    return tau_q, q_values, h_q, q_mid, D_h


# ============================================================
# 7. 局域奇异性 (Hölder 指数) 检测
# ============================================================

def local_holder_exponent(signal, scales, order=2, window=5):
    """
    在每个位置 b 处，拟合 log|W(a,b)| vs log(a) 的斜率
    该斜率即为局部 Hölder 指数 α(b)
    """
    coeffs = cwt_1d(signal, scales, order=order)
    abs_c = np.abs(coeffs) + 1e-30
    n = signal.shape[0]
    holder = np.zeros(n)
    log_a = np.log2(scales)

    for b in range(n):
        log_c = np.log2(abs_c[:, b])
        sl, _, _, _, _ = linregress(log_a, log_c)
        holder[b] = sl

    return holder


# ============================================================
# 8. 主分析流程
# ============================================================

def extract_1d_profiles(frames, n_profiles=50):
    """从 2D 帧中提取 1D 剖面线 (取中间行和列)"""
    profiles = []
    for fr in frames[:n_profiles]:
        h, w = fr.shape
        # 中间行
        profiles.append(fr[h // 2, :].copy())
        # 中间列
        profiles.append(fr[:, w // 2].copy())
    return profiles


def analyze_dataset(frames, label, scales_1d, scales_2d, q_values, orders=[0, 1, 2, 3]):
    """对一个数据集完成全部子波分析"""
    print(f"\n{'=' * 60}")
    print(f"  子波变换分形分析: {label} ({len(frames)} 帧)")
    print(f"{'=' * 60}\n")

    results = {'label': label, 'n_frames': len(frames)}
    t0 = time.time()

    # ---- A. 1D 子波能量谱 (各阶 DOG) ----
    print("  [1/5] 1D 子波能量谱 (各阶高斯导数)...")
    profiles = extract_1d_profiles(frames, n_profiles=50)
    for order in orders:
        energies = []
        for p in profiles:
            e = wavelet_energy_spectrum_1d(p, scales_1d, order=order)
            energies.append(e)
        avg_energy = np.mean(energies, axis=0)
        alpha, r2, intercept = fit_scaling_exponent(scales_1d, avg_energy)
        H_est = (alpha - 1) / 2  # E(a) ∝ a^{2H+1}
        results[f'energy_1d_DOG{order}'] = avg_energy
        results[f'alpha_1d_DOG{order}'] = alpha
        results[f'H_1d_DOG{order}'] = H_est
        results[f'R2_1d_DOG{order}'] = r2
        print(f"    DOG-{order}: α = {alpha:.4f}, H = {H_est:.4f}, R² = {r2:.4f}")

    # ---- B. 2D 子波能量谱 (DOG-2 Mexican Hat) ----
    print("  [2/5] 2D 子波能量谱 (Mexican Hat)...")
    n_2d = min(30, len(frames))
    energies_2d = []
    for fr in frames[:n_2d]:
        e = wavelet_energy_spectrum_2d(fr, scales_2d, order=2)
        energies_2d.append(e)
    avg_energy_2d = np.mean(energies_2d, axis=0)
    alpha_2d, r2_2d, _ = fit_scaling_exponent(scales_2d, avg_energy_2d)
    H_2d = (alpha_2d - 2) / 2  # 2D: E(a) ∝ a^{2H+2}
    results['energy_2d'] = avg_energy_2d
    results['alpha_2d'] = alpha_2d
    results['H_2d'] = H_2d
    results['R2_2d'] = r2_2d
    print(f"    2D Mexican Hat: α = {alpha_2d:.4f}, H_2d = {H_2d:.4f}, R² = {r2_2d:.4f}")

    # ---- C. 多重分形分析 (WTMM) ----
    print("  [3/5] 多重分形 WTMM 分析...")
    all_tau = []
    all_hq = []
    all_Dh = []
    n_wtmm = min(30, len(profiles))
    for p in profiles[:n_wtmm]:
        tau_q, qs, h_q, q_mid, D_h = wtmm_analysis(p, scales_1d, q_values, order=2)
        all_tau.append(tau_q)
        all_hq.append(h_q)
        all_Dh.append(D_h)
    results['tau_q'] = np.nanmean(all_tau, axis=0)
    results['q_values'] = q_values
    results['h_q'] = np.nanmean(all_hq, axis=0)
    results['q_mid'] = 0.5 * (q_values[:-1] + q_values[1:])
    results['D_h'] = np.nanmean(all_Dh, axis=0)

    # 多重分形宽度 ΔH = h(q_min) - h(q_max)
    delta_H = results['h_q'][0] - results['h_q'][-1]
    results['delta_H'] = delta_H
    print(f"    多重分形宽度 ΔH = {delta_H:.4f}")
    print(f"    h(q=-3) = {results['h_q'][0]:.4f}")
    print(f"    h(q= 3) = {results['h_q'][-1]:.4f}")

    # ---- D. 局域 Hölder 指数 ----
    print("  [4/5] 局域 Hölder 指数分布...")
    holders = []
    for p in profiles[:30]:
        h_local = local_holder_exponent(p, scales_1d, order=2)
        holders.append(h_local)
    all_holders = np.concatenate(holders)
    results['holder_mean'] = np.mean(all_holders)
    results['holder_std'] = np.std(all_holders)
    results['holder_hist_vals'] = all_holders
    print(f"    Hölder 指数: 均值 = {results['holder_mean']:.4f}, "
          f"标准差 = {results['holder_std']:.4f}")

    # ---- E. 示例 CWT 热图 (用于可视化) ----
    print("  [5/5] 生成示例 CWT 热图...")
    sample_profile = profiles[0]
    sample_cwt = {}
    for order in [1, 2, 3]:
        sample_cwt[f'DOG{order}'] = cwt_1d(sample_profile, scales_1d, order=order)
    results['sample_profile'] = sample_profile
    results['sample_cwt'] = sample_cwt

    dt = time.time() - t0
    print(f"\n  → 完成，耗时 {dt:.1f}s")
    return results


# ============================================================
# 9. 绘图
# ============================================================

def plot_results(res_sevir, res_cq, scales_1d, scales_2d, save_dir):
    """生成全部分析图"""
    colors = {'SEVIR VIL': '#1f77b4', '重庆 VIL': '#e74c3c'}
    datasets = {'SEVIR VIL': res_sevir, '重庆 VIL': res_cq}

    # ================================================================
    # 图1: 1D 子波能量谱 (四阶高斯导数对比)
    # ================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('图1: 1D 子波能量谱 — 各阶高斯导数 (DOG) 对比', fontsize=14, fontweight='bold')
    order_names = {0: '高斯函数 (DOG-0)', 1: '一阶导数 (DOG-1)',
                   2: '二阶导数 / Mexican Hat (DOG-2)', 3: '三阶导数 (DOG-3)'}
    for idx, order in enumerate([0, 1, 2, 3]):
        ax = axes[idx // 2, idx % 2]
        for name, r in datasets.items():
            e = r[f'energy_1d_DOG{order}']
            ax.loglog(scales_1d, e, 'o-', label=name, color=colors[name], markersize=3, lw=1.5)
            # 拟合线
            alpha = r[f'alpha_1d_DOG{order}']
            H_est = r[f'H_1d_DOG{order}']
            R2 = r[f'R2_1d_DOG{order}']
            fit_line = 2**( alpha * np.log2(scales_1d) + np.log2(e[len(e)//2]) - alpha * np.log2(scales_1d[len(e)//2]) )
            ax.loglog(scales_1d, fit_line, '--', color=colors[name], alpha=0.6,
                      label=f'  α={alpha:.2f}, H={H_est:.2f}, R²={R2:.3f}')
        ax.set_xlabel('尺度 $a$')
        ax.set_ylabel('$E(a)$')
        ax.set_title(f'({chr(97+idx)}) {order_names[order]}')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'wavelet_fig1_energy_1d.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ wavelet_fig1_energy_1d.png")

    # ================================================================
    # 图2: 2D 子波能量谱
    # ================================================================
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, r in datasets.items():
        e = r['energy_2d']
        ax.loglog(scales_2d, e, 'o-', label=name, color=colors[name], markersize=4, lw=2)
        alpha = r['alpha_2d']
        H_est = r['H_2d']
        R2 = r['R2_2d']
        fit_line = 2**(alpha * np.log2(scales_2d) + np.log2(e[len(e)//2]) - alpha * np.log2(scales_2d[len(e)//2]))
        ax.loglog(scales_2d, fit_line, '--', color=colors[name], alpha=0.6,
                  label=f'  α={alpha:.2f}, H={H_est:.2f}, R²={R2:.3f}')
    ax.set_xlabel('尺度 $a$', fontsize=12)
    ax.set_ylabel('$E(a) = \\langle |W(a)|^2 \\rangle$', fontsize=12)
    ax.set_title('图2: 2D 子波能量谱 (Mexican Hat)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'wavelet_fig2_energy_2d.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ wavelet_fig2_energy_2d.png")

    # ================================================================
    # 图3: 多重分形谱 τ(q), h(q), D(h)
    # ================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('图3: 多重分形子波分析 (WTMM)', fontsize=14, fontweight='bold')

    # 3a: τ(q)
    ax = axes[0]
    for name, r in datasets.items():
        ax.plot(r['q_values'], r['tau_q'], 'o-', label=name, color=colors[name], markersize=4)
    ax.set_xlabel('$q$')
    ax.set_ylabel('$\\tau(q)$')
    ax.set_title('(a) 标度指数函数 $\\tau(q)$')
    ax.axhline(0, color='gray', ls=':', alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3b: h(q)
    ax = axes[1]
    for name, r in datasets.items():
        ax.plot(r['q_mid'], r['h_q'], 'o-', label=f"{name} (ΔH={r['delta_H']:.3f})",
                color=colors[name], markersize=4)
    ax.set_xlabel('$q$')
    ax.set_ylabel('$h(q)$')
    ax.set_title('(b) 广义 Hurst 指数 $h(q)$')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3c: D(h) — 多重分形谱
    ax = axes[2]
    for name, r in datasets.items():
        mask = np.isfinite(r['D_h']) & np.isfinite(r['h_q'])
        ax.plot(r['h_q'][mask], r['D_h'][mask], 'o-', label=name,
                color=colors[name], markersize=4)
    ax.set_xlabel('$h$  (奇异性强度)')
    ax.set_ylabel('$D(h)$  (分形维数)')
    ax.set_title('(c) 多重分形谱 $D(h)$')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'wavelet_fig3_multifractal.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ wavelet_fig3_multifractal.png")

    # ================================================================
    # 图4: Hölder 指数分布
    # ================================================================
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, r in datasets.items():
        vals = r['holder_hist_vals']
        ax.hist(vals, bins=80, density=True, alpha=0.5, label=name, color=colors[name])
        ax.axvline(r['holder_mean'], color=colors[name], ls='--', lw=2,
                   label=f'  均值={r["holder_mean"]:.3f}±{r["holder_std"]:.3f}')
    ax.set_xlabel('局部 Hölder 指数 $\\alpha(x)$', fontsize=12)
    ax.set_ylabel('概率密度', fontsize=12)
    ax.set_title('图4: 局域 Hölder 指数 (奇异性强度) 分布', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'wavelet_fig4_holder.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ wavelet_fig4_holder.png")

    # ================================================================
    # 图5: CWT 热图示例 (DOG-1, DOG-2, DOG-3)
    # ================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle('图5: 子波变换 scalogram 示例 — SEVIR vs 重庆', fontsize=14, fontweight='bold')
    for col, (name, r) in enumerate([(list(datasets.keys())[0], res_sevir)]):
        pass  # 只画 SEVIR 和重庆各一行

    for row, (name, r) in enumerate(datasets.items()):
        for col, dog_order in enumerate([1, 2, 3]):
            ax = axes[row, col]
            cwt_map = r['sample_cwt'][f'DOG{dog_order}']
            extent = [0, cwt_map.shape[1], scales_1d[-1], scales_1d[0]]
            im = ax.imshow(np.abs(cwt_map), aspect='auto', cmap='hot',
                           extent=extent, interpolation='bilinear')
            if row == 0:
                ax.set_title(f'DOG-{dog_order}', fontsize=11)
            if col == 0:
                ax.set_ylabel(f'{name}\n尺度 $a$')
            if row == 1:
                ax.set_xlabel('位置 $b$')
            plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'wavelet_fig5_scalogram.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ wavelet_fig5_scalogram.png")

    # ================================================================
    # 图6: 综合对比面板 — 母小波形态
    # ================================================================
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    fig.suptitle('图6: 高斯函数及其导数 — 母小波族形态', fontsize=13, fontweight='bold')
    x = np.linspace(-5, 5, 500)
    titles = ['DOG-0: $e^{-x^2/2}$',
              'DOG-1: $-x\\,e^{-x^2/2}$',
              'DOG-2: $(x^2-1)\\,e^{-x^2/2}$',
              'DOG-3: $(-x^3+3x)\\,e^{-x^2/2}$']
    for i, order in enumerate([0, 1, 2, 3]):
        ax = axes[i]
        psi = gaussian_wavelet(x, order=order)
        ax.plot(x, psi, 'b-', lw=2)
        ax.fill_between(x, psi, alpha=0.15, color='blue')
        ax.axhline(0, color='gray', lw=0.5)
        ax.set_title(titles[i], fontsize=10)
        ax.set_xlabel('$x$')
        if i == 0:
            ax.set_ylabel('$\\psi(x)$')
        ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'wavelet_fig6_wavelets.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ wavelet_fig6_wavelets.png")


# ============================================================
# 10. 主程序
# ============================================================

if __name__ == '__main__':
    t_total = time.time()

    # 尺度参数
    scales_1d = 2 ** np.linspace(0, 7, 30)  # 1 ~ 128
    scales_2d = 2 ** np.linspace(0, 5, 20)  # 1 ~ 32 (2D 更耗时)
    q_values = np.linspace(-3, 3, 25)

    # 加载数据
    print("加载 SEVIR VIL ...")
    sevir_frames = load_sevir(r'C:\Users\97290\Desktop\datasets\sevir\data\vil', max_frames=200)
    print(f"  SEVIR: {len(sevir_frames)} 帧")

    print("\n加载 重庆 VIL ...")
    cq_frames = load_chongqing(r'C:\Users\97290\Desktop\datasets\2026chongqing\vil_gpu_daily_240_simple', max_frames=200)
    print(f"  重庆: {len(cq_frames)} 帧")

    # 分析
    res_sevir = analyze_dataset(sevir_frames, 'SEVIR VIL', scales_1d, scales_2d, q_values)
    res_cq = analyze_dataset(cq_frames, '重庆 VIL', scales_1d, scales_2d, q_values)

    # 绘图
    print("\n绘图...")
    plot_results(res_sevir, res_cq, scales_1d, scales_2d, SAVE_DIR)

    # 保存数值结果
    summary = {}
    for name, r in [('SEVIR', res_sevir), ('CQ', res_cq)]:
        s = {}
        for order in [0, 1, 2, 3]:
            s[f'alpha_1d_DOG{order}'] = float(r[f'alpha_1d_DOG{order}'])
            s[f'H_1d_DOG{order}'] = float(r[f'H_1d_DOG{order}'])
            s[f'R2_1d_DOG{order}'] = float(r[f'R2_1d_DOG{order}'])
        s['alpha_2d'] = float(r['alpha_2d'])
        s['H_2d'] = float(r['H_2d'])
        s['R2_2d'] = float(r['R2_2d'])
        s['delta_H_multifractal'] = float(r['delta_H'])
        s['holder_mean'] = float(r['holder_mean'])
        s['holder_std'] = float(r['holder_std'])
        s['n_frames'] = int(r['n_frames'])
        summary[name] = s

    with open(os.path.join(SAVE_DIR, 'wavelet_results.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("  ✓ wavelet_results.json")

    dt = time.time() - t_total
    print(f"\n总耗时: {dt:.1f}s")
    print("完成！")
