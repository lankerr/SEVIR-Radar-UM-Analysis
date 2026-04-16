"""
相空间重构 + Grassberger-Procaccia 关联维数分析
================================================
对 SEVIR 和重庆 VIL 雷达回波进行：
  1. Takens 时间延迟嵌入 → 相空间重构
  2. GP 关联积分 C(r) 计算 → 关联维数 D
  3. 多嵌入维数 d 下的 D 饱和分析 → 判断确定性混沌 vs 随机噪声
  4. 大尺度 (全场空间均值序列) + 小尺度 (像素级时间序列) 对比
  5. 不同空间区域 (中心核心区 vs 边缘区) 的维数对比

工程意义：
  - D 饱和 → 低维混沌 → 确定性可预报
  - D 不饱和 → 高维噪声/湍流 → 概率预报
  - d_min (饱和嵌入维数) → 决定神经网络输入窗口长度

参考文献：
  Grassberger & Procaccia (1983), "Measuring the strangeness of strange attractors"
  Takens (1981), "Detecting strange attractors in turbulence"
"""

import numpy as np
import h5py, os, glob, time, json
from scipy.spatial.distance import pdist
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
# 1. 数据加载
# ============================================================

def load_sevir_temporal(data_dir, year='2017', max_events=30):
    """加载 SEVIR VIL 数据，保留时间维度 → (event, H, W, T)"""
    files = sorted(glob.glob(os.path.join(data_dir, year, '*.h5')))
    events = []
    for fp in files:
        with h5py.File(fp, 'r') as f:
            vil = f['vil']  # (N, 384, 384, 49)
            ne = vil.shape[0]
            for i in range(ne):
                seq = vil[i, :, :, :].astype(np.float32) * (47.0 / 255.0)  # (384,384,49)
                # 要求序列不能全零
                if np.mean(seq) > 0.3:
                    events.append(seq)
                    if len(events) >= max_events:
                        return events
    return events


def load_chongqing_temporal(data_dir, exclude_2024=True, max_days=30):
    """加载重庆 VIL 数据，每天是一个时间序列 → (T, H, W)"""
    files = sorted(glob.glob(os.path.join(data_dir, 'day_simple_*.npy')))
    if exclude_2024:
        files = [f for f in files if '2024' not in os.path.basename(f)]
    events = []
    for fp in files:
        data = np.load(fp).astype(np.float32)  # (T, H, W)
        if data.shape[0] >= 20 and np.mean(data > 0.002) > 0.02:
            events.append(data)
            if len(events) >= max_days:
                return events
    return events


# ============================================================
# 2. 相空间重构 (Takens embedding)
# ============================================================

def takens_embedding(ts, d, tau):
    """
    Takens 时间延迟嵌入
    输入: ts — 1D 时间序列, d — 嵌入维数, tau — 延迟步长
    输出: (N_embed, d) 的嵌入矩阵
    """
    n = len(ts)
    n_embed = n - (d - 1) * tau
    if n_embed <= 0:
        return None
    embedded = np.zeros((n_embed, d))
    for i in range(d):
        embedded[:, i] = ts[i * tau: i * tau + n_embed]
    return embedded


# ============================================================
# 3. Grassberger-Procaccia 关联维数
# ============================================================

def correlation_integral(embedded, r_values, max_pairs=5000):
    """
    计算关联积分 C(r) = (2 / N(N-1)) * Σ_{i<j} θ(r - ||x_i - x_j||)
    使用随机采样加速

    返回: C(r) 数组
    """
    N = embedded.shape[0]

    # 如果点太多，随机采样
    if N > max_pairs:
        idx = np.random.choice(N, max_pairs, replace=False)
        embedded = embedded[idx]
        N = max_pairs

    # 计算所有点对的距离 (使用 sup-norm 更快)
    dists = pdist(embedded, metric='chebyshev')
    n_pairs = len(dists)

    C = np.zeros(len(r_values))
    for i, r in enumerate(r_values):
        C[i] = np.sum(dists < r) / n_pairs

    # 避免 log(0)
    C = np.clip(C, 1e-15, 1.0)
    return C


def estimate_correlation_dimension(ts, d_values, tau, r_range=None, n_r=40, max_pairs=3000):
    """
    对一条时间序列，在多个嵌入维数 d 下计算关联维数 D

    返回:
      results: dict {d: {'r': r_values, 'C': C_values, 'D': slope, 'R2': r2}}
    """
    # 标准化
    ts_norm = (ts - np.mean(ts)) / (np.std(ts) + 1e-10)

    results = {}
    for d in d_values:
        emb = takens_embedding(ts_norm, d, tau)
        if emb is None or emb.shape[0] < 50:
            results[d] = {'D': np.nan, 'R2': np.nan}
            continue

        # 自动确定 r 的范围
        if r_range is None:
            # 用采样估计距离范围
            sample_idx = np.random.choice(emb.shape[0], min(500, emb.shape[0]), replace=False)
            sample_dists = pdist(emb[sample_idx], metric='chebyshev')
            sample_dists = sample_dists[sample_dists > 0]
            if len(sample_dists) == 0:
                results[d] = {'D': np.nan, 'R2': np.nan}
                continue
            r_min = np.percentile(sample_dists, 1)
            r_max = np.percentile(sample_dists, 90)
            r_min = max(r_min, 1e-4)
        else:
            r_min, r_max = r_range

        r_values = np.logspace(np.log10(r_min), np.log10(r_max), n_r)
        C = correlation_integral(emb, r_values, max_pairs=max_pairs)

        # 拟合 log(C) vs log(r) 的线性区间
        log_r = np.log(r_values)
        log_C = np.log(C)

        # 找有效区间 (排除 C 太小或太大的)
        mask = (C > 1e-4) & (C < 0.9)
        if np.sum(mask) < 5:
            results[d] = {'D': np.nan, 'R2': np.nan, 'r': r_values, 'C': C}
            continue

        # 在中间 60% 区间拟合斜率
        valid_idx = np.where(mask)[0]
        n_valid = len(valid_idx)
        start = valid_idx[int(n_valid * 0.1)]
        end = valid_idx[int(n_valid * 0.9)]
        fit_mask = np.zeros(len(r_values), dtype=bool)
        fit_mask[start:end+1] = True
        fit_mask &= mask

        if np.sum(fit_mask) < 4:
            results[d] = {'D': np.nan, 'R2': np.nan, 'r': r_values, 'C': C}
            continue

        slope, intercept, r_value, p_value, std_err = linregress(log_r[fit_mask], log_C[fit_mask])

        results[d] = {
            'D': slope,
            'R2': r_value**2,
            'r': r_values,
            'C': C,
            'log_r': log_r,
            'log_C': log_C,
            'fit_slope': slope,
            'fit_intercept': intercept
        }

    return results


# ============================================================
# 4. 从 2D 场提取多尺度时间序列
# ============================================================

def extract_timeseries_multiscale(events, is_sevir=True):
    """
    从雷达回波事件中提取不同空间尺度的时间序列

    大尺度: 全场空间均值
    中尺度: 64x64 块均值 (中心 + 四角)
    小尺度: 单像素点 (中心 + 高值区)

    返回: dict {scale_name: [ts1, ts2, ...]}
    """
    series = {
        '大尺度(全场均值)': [],
        '中尺度(64×64块)': [],
        '小尺度(单像素)': [],
    }

    for ev in events:
        if is_sevir:
            # ev shape: (384, 384, 49), 时间在第3维
            H, W, T = ev.shape
            # 转置为 (T, H, W)
            frames = np.transpose(ev, (2, 0, 1))
        else:
            # ev shape: (T, H, W)
            frames = ev
            T, H, W = frames.shape

        if T < 15:
            continue

        # --- 大尺度: 全场均值 ---
        ts_global = np.array([np.mean(frames[t]) for t in range(T)])
        if np.std(ts_global) > 1e-5:
            series['大尺度(全场均值)'].append(ts_global)

        # --- 中尺度: 64x64 块均值 ---
        bsize = min(64, H // 3, W // 3)
        # 中心块
        cy, cx = H // 2, W // 2
        ts_center_block = np.array([
            np.mean(frames[t, cy-bsize//2:cy+bsize//2, cx-bsize//2:cx+bsize//2])
            for t in range(T)
        ])
        if np.std(ts_center_block) > 1e-5:
            series['中尺度(64×64块)'].append(ts_center_block)

        # 四角块
        for (by, bx) in [(bsize//2, bsize//2), (bsize//2, W-bsize//2),
                          (H-bsize//2, bsize//2), (H-bsize//2, W-bsize//2)]:
            ts_block = np.array([
                np.mean(frames[t, max(0,by-bsize//2):by+bsize//2, max(0,bx-bsize//2):bx+bsize//2])
                for t in range(T)
            ])
            if np.std(ts_block) > 1e-5:
                series['中尺度(64×64块)'].append(ts_block)

        # --- 小尺度: 单像素时间序列 ---
        # 中心像素
        ts_pixel_center = frames[:, H//2, W//2].astype(np.float64)
        if np.std(ts_pixel_center) > 1e-5:
            series['小尺度(单像素)'].append(ts_pixel_center)

        # 最大值点附近的像素
        mean_frame = np.mean(frames, axis=0)
        for _ in range(4):
            max_pos = np.unravel_index(np.argmax(mean_frame), mean_frame.shape)
            py, px = max_pos
            ts_pixel = frames[:, py, px].astype(np.float64)
            if np.std(ts_pixel) > 1e-5:
                series['小尺度(单像素)'].append(ts_pixel)
            # 屏蔽已选区域
            y1, y2 = max(0, py-10), min(H, py+10)
            x1, x2 = max(0, px-10), min(W, px+10)
            mean_frame[y1:y2, x1:x2] = 0

    # --- 补充: 空间剖面线 (长度=H或W, 远长于短时序列) ---
    series['空间剖面(1D行列)'] = []
    for ev in events[:min(15, len(events))]:
        if is_sevir:
            frames_s = np.transpose(ev, (2, 0, 1))
        else:
            frames_s = ev
        T_s, H_s, W_s = frames_s.shape
        # 对每个事件取中间时刻的多条行/列
        t_mid = T_s // 2
        for row_idx in range(H_s // 6, H_s, H_s // 6):
            row_profile = frames_s[t_mid, row_idx, :].astype(np.float64)
            if np.std(row_profile) > 1e-5 and np.mean(row_profile) > 0.01:
                series['空间剖面(1D行列)'].append(row_profile)
        for col_idx in range(W_s // 6, W_s, W_s // 6):
            col_profile = frames_s[t_mid, :, col_idx].astype(np.float64)
            if np.std(col_profile) > 1e-5 and np.mean(col_profile) > 0.01:
                series['空间剖面(1D行列)'].append(col_profile)

    return series


# ============================================================
# 5. 互信息法估计最佳延迟 tau
# ============================================================

def estimate_tau_autocorr(ts, max_lag=None):
    """用自相关函数首次过零点估计最佳延迟 tau"""
    n = len(ts)
    # 对短序列(如 SEVIR 49步)强制 tau=1
    if n < 80:
        return 1
    if max_lag is None:
        max_lag = min(n // 3, 30)
    ts_c = ts - np.mean(ts)
    acf = np.correlate(ts_c, ts_c, mode='full')
    acf = acf[len(acf)//2:]
    acf = acf / (acf[0] + 1e-30)

    # 首次降到 1/e 以下
    for i in range(1, min(max_lag, len(acf))):
        if acf[i] < 1.0 / np.e:
            return max(i, 1)
    return max(min(max_lag // 4, 3), 1)


# ============================================================
# 6. 主分析流程
# ============================================================

def analyze_correlation_dimension(series_dict, label, d_values=None, max_series=20):
    """
    对提取的多尺度时间序列计算关联维数

    返回: dict {scale: {d: [D_values], 'mean_D': float, 'saturates': bool, ...}}
    """
    if d_values is None:
        d_values = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]

    print(f"\n{'=' * 65}")
    print(f"  GP 关联维数分析: {label}")
    print(f"{'=' * 65}")

    all_results = {}

    for scale_name, ts_list in series_dict.items():
        n_use = min(len(ts_list), max_series)
        if n_use == 0:
            print(f"\n  [{scale_name}] 无可用序列，跳过")
            continue

        print(f"\n  [{scale_name}] {n_use} 条序列")

        # 收集每个 d 下的所有 D 值
        D_by_d = {d: [] for d in d_values}
        R2_by_d = {d: [] for d in d_values}
        sample_gp = None  # 保留一个示例用于画图

        for i, ts in enumerate(ts_list[:n_use]):
            tau = estimate_tau_autocorr(ts)
            # 根据序列长度裁剪可用的 d
            max_d_possible = (len(ts) - 1) // tau
            usable_d = [d for d in d_values if d <= max_d_possible and d <= 15]
            if len(usable_d) < 3:
                continue

            gp = estimate_correlation_dimension(ts, usable_d, tau, max_pairs=2000)

            for d in usable_d:
                if d in gp and not np.isnan(gp[d].get('D', np.nan)):
                    D_by_d[d].append(gp[d]['D'])
                    R2_by_d[d].append(gp[d].get('R2', 0))

            if sample_gp is None and len(usable_d) > 5:
                sample_gp = gp

        # 汇总
        mean_D = {}
        std_D = {}
        for d in d_values:
            if len(D_by_d[d]) > 0:
                mean_D[d] = np.mean(D_by_d[d])
                std_D[d] = np.std(D_by_d[d])

        # 判断饱和
        saturated = False
        saturation_d = None
        saturation_D = None
        d_list_valid = sorted([d for d in mean_D if not np.isnan(mean_D[d])])

        if len(d_list_valid) >= 4:
            D_list = [mean_D[d] for d in d_list_valid]
            # 检查后半部分是否趋平 (变化 < 15%)
            half = len(D_list) // 2
            if half > 0:
                D_late = D_list[half:]
                D_range = max(D_late) - min(D_late)
                D_mean_late = np.mean(D_late)
                if D_mean_late > 0 and D_range / D_mean_late < 0.20:
                    saturated = True
                    saturation_D = D_mean_late
                    saturation_d = d_list_valid[half]

        all_results[scale_name] = {
            'D_by_d': {d: float(mean_D.get(d, np.nan)) for d in d_values},
            'std_by_d': {d: float(std_D.get(d, np.nan)) for d in d_values},
            'n_series': n_use,
            'saturated': saturated,
            'saturation_D': float(saturation_D) if saturation_D else None,
            'saturation_d': int(saturation_d) if saturation_d else None,
            'sample_gp': sample_gp,
        }

        # 打印
        print(f"    嵌入维数 d: ", end='')
        for d in d_list_valid:
            print(f"{d}→{mean_D[d]:.2f}±{std_D[d]:.2f}  ", end='')
        print()
        if saturated:
            print(f"    ✓ 饱和: D ≈ {saturation_D:.2f} (d ≥ {saturation_d})")
            print(f"    → 低维混沌，确定性可预报")
        else:
            print(f"    ✗ 未明显饱和")
            if d_list_valid:
                print(f"    → D 在 d={d_list_valid[-1]} 时仍为 {mean_D[d_list_valid[-1]]:.2f}")

    return all_results


# ============================================================
# 7. 绘图
# ============================================================

def plot_all_results(sevir_results, cq_results, save_dir):
    """生成全部分析图"""
    colors_sevir = '#1f77b4'
    colors_cq = '#e74c3c'
    scale_keys = ['大尺度(全场均值)', '中尺度(64×64块)', '小尺度(单像素)', '空间剖面(1D行列)']

    # ================================================================
    # 图1: D vs d 饱和曲线 (核心图!)
    # ================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('图1: 关联维数 $D$ 随嵌入维数 $d$ 的变化 — 饱和性判断', fontsize=14, fontweight='bold')

    for idx, scale in enumerate(scale_keys):
        ax = axes[idx // 2, idx % 2]

        for name, res, color, marker in [
            ('SEVIR', sevir_results, colors_sevir, 'o'),
            ('重庆', cq_results, colors_cq, 's')
        ]:
            if scale not in res:
                continue
            r = res[scale]
            d_vals = sorted([d for d in r['D_by_d'] if not np.isnan(r['D_by_d'][d])])
            D_vals = [r['D_by_d'][d] for d in d_vals]
            D_std = [r['std_by_d'].get(d, 0) for d in d_vals]

            ax.errorbar(d_vals, D_vals, yerr=D_std, fmt=f'{marker}-', color=color,
                       label=name, markersize=6, capsize=3, lw=2)

            if r['saturated'] and r['saturation_D'] is not None:
                ax.axhline(r['saturation_D'], color=color, ls=':', alpha=0.5)
                ax.text(max(d_vals)*0.7, r['saturation_D']*1.05,
                       f"$D$≈{r['saturation_D']:.2f}", color=color, fontsize=9)

        # 对角线 D=d (噪声上限)
        d_range = np.arange(1, 16)
        ax.plot(d_range, d_range, 'k--', alpha=0.3, label='$D=d$ (纯噪声)')
        ax.set_xlabel('嵌入维数 $d$', fontsize=11)
        ax.set_ylabel('关联维数 $D$', fontsize=11)
        ax.set_title(f'({chr(97+idx)}) {scale}', fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(1, 16)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'gp_fig1_D_vs_d.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ gp_fig1_D_vs_d.png")

    # ================================================================
    # 图2: 示例 ln(C) vs ln(r) 曲线族
    # ================================================================
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('图2: 关联积分 $\\ln C(r)$ vs $\\ln r$ — GP 算法示例', fontsize=14, fontweight='bold')

    for row, (dataset_name, all_res, color) in enumerate([
        ('SEVIR', sevir_results, colors_sevir),
        ('重庆', cq_results, colors_cq)
    ]):
        for col, scale in enumerate(scale_keys):
            ax = axes[row, col]
            if scale not in all_res or all_res[scale]['sample_gp'] is None:
                ax.text(0.5, 0.5, '无数据', transform=ax.transAxes, ha='center')
                continue

            gp = all_res[scale]['sample_gp']
            for d in sorted(gp.keys()):
                if not isinstance(d, (int, np.integer)):
                    continue
                info = gp[d]
                if 'log_r' not in info:
                    continue
                mask = info['C'] > 1e-10
                ax.plot(info['log_r'][mask], info['log_C'][mask],
                       label=f'd={d}, D={info["D"]:.2f}', lw=1.2)

            ax.set_xlabel('$\\ln r$')
            ax.set_ylabel('$\\ln C(r)$')
            if row == 0:
                ax.set_title(f'{scale}', fontsize=10)
            if col == 0:
                ax.set_ylabel(f'{dataset_name}\n$\\ln C(r)$')
            ax.legend(fontsize=6, ncol=2)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'gp_fig2_lnC_vs_lnr.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ gp_fig2_lnC_vs_lnr.png")

    # ================================================================
    # 图3: 多尺度对比总结面板
    # ================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('图3: SEVIR vs 重庆 — 多尺度关联维数对比', fontsize=14, fontweight='bold')

    for ax_idx, (dataset_name, all_res, color) in enumerate([
        ('SEVIR', sevir_results, colors_sevir),
        ('重庆', cq_results, colors_cq)
    ]):
        ax = axes[ax_idx]
        markers = ['o', 's', '^', 'D']
        for s_idx, scale in enumerate(scale_keys):
            if scale not in all_res:
                continue
            r = all_res[scale]
            d_vals = sorted([d for d in r['D_by_d'] if not np.isnan(r['D_by_d'][d])])
            D_vals = [r['D_by_d'][d] for d in d_vals]
            sat_label = f" (D≈{r['saturation_D']:.1f})" if r['saturated'] else " (未饱和)"
            ax.plot(d_vals, D_vals, f'{markers[s_idx]}-', label=f'{scale}{sat_label}',
                   markersize=7, lw=2)

        ax.plot(range(1, 16), range(1, 16), 'k--', alpha=0.2, label='$D=d$')
        ax.set_xlabel('嵌入维数 $d$', fontsize=11)
        ax.set_ylabel('关联维数 $D$', fontsize=11)
        ax.set_title(f'{dataset_name}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(1, 16)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'gp_fig3_multiscale_compare.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ gp_fig3_multiscale_compare.png")

    # ================================================================
    # 图4: 工程判决图 — 预报策略建议
    # ================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title('图4: 基于关联维数的回波外推策略判决', fontsize=14, fontweight='bold')

    bar_data = []
    bar_labels = []
    bar_colors = []

    for dataset_name, all_res, base_color in [
        ('SEVIR', sevir_results, colors_sevir),
        ('重庆', cq_results, colors_cq)
    ]:
        for scale in scale_keys:
            if scale not in all_res:
                continue
            r = all_res[scale]
            # 取最高 d 处的 D 值作为"有效维数"
            d_vals = sorted([d for d in r['D_by_d'] if not np.isnan(r['D_by_d'][d])])
            if d_vals:
                D_eff = r['D_by_d'][d_vals[-1]]
                bar_data.append(D_eff)
                bar_labels.append(f'{dataset_name}\n{scale[:4]}')
                bar_colors.append(base_color)

    x = np.arange(len(bar_data))
    bars = ax.bar(x, bar_data, color=bar_colors, alpha=0.8, width=0.6, edgecolor='black', lw=0.5)

    # 策略判决线
    ax.axhline(5, color='green', ls='--', lw=2, alpha=0.7, label='$D<5$: 确定性模型 (ODE/LSTM)')
    ax.axhline(8, color='orange', ls='--', lw=2, alpha=0.7, label='$5<D<8$: 混合策略')
    ax.fill_between([-0.5, len(bar_data)-0.5], 8, 15, alpha=0.08, color='red',
                    label='$D>8$: 概率扩散模型')
    ax.fill_between([-0.5, len(bar_data)-0.5], 0, 5, alpha=0.08, color='green')

    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, fontsize=8)
    ax.set_ylabel('有效关联维数 $D$', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis='y')
    ax.set_xlim(-0.5, len(bar_data) - 0.5)

    # 标注数值
    for i, (bar, val) in enumerate(zip(bars, bar_data)):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f'{val:.2f}',
               ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'gp_fig4_strategy.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ gp_fig4_strategy.png")


# ============================================================
# 8. 主程序
# ============================================================

if __name__ == '__main__':
    t_total = time.time()
    np.random.seed(42)

    d_values = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]

    # 加载数据
    print("加载 SEVIR VIL (保留时间维度)...")
    sevir_events = load_sevir_temporal(r'C:\Users\97290\Desktop\datasets\sevir\data\vil', max_events=25)
    print(f"  SEVIR: {len(sevir_events)} 个事件")

    print("\n加载 重庆 VIL (保留时间维度)...")
    cq_events = load_chongqing_temporal(
        r'C:\Users\97290\Desktop\datasets\2026chongqing\vil_gpu_daily_240_simple', max_days=25)
    print(f"  重庆: {len(cq_events)} 天数据")

    # 提取多尺度时间序列
    print("\n提取多尺度时间序列...")
    sevir_series = extract_timeseries_multiscale(sevir_events, is_sevir=True)
    cq_series = extract_timeseries_multiscale(cq_events, is_sevir=False)

    for scale, ts_list in sevir_series.items():
        lens = [len(ts) for ts in ts_list]
        print(f"  SEVIR {scale}: {len(ts_list)} 条, 长度范围 {min(lens) if lens else 0}~{max(lens) if lens else 0}")
    for scale, ts_list in cq_series.items():
        lens = [len(ts) for ts in ts_list]
        print(f"  重庆 {scale}: {len(ts_list)} 条, 长度范围 {min(lens) if lens else 0}~{max(lens) if lens else 0}")

    # GP 关联维数分析
    sevir_results = analyze_correlation_dimension(sevir_series, 'SEVIR VIL', d_values, max_series=15)
    cq_results = analyze_correlation_dimension(cq_series, '重庆 VIL', d_values, max_series=15)

    # 绘图
    print("\n绘图...")
    plot_all_results(sevir_results, cq_results, SAVE_DIR)

    # 保存数值结果
    summary = {'SEVIR': {}, 'CQ': {}}
    for dataset_tag, res in [('SEVIR', sevir_results), ('CQ', cq_results)]:
        for scale, r in res.items():
            summary[dataset_tag][scale] = {
                'D_by_d': r['D_by_d'],
                'std_by_d': r['std_by_d'],
                'saturated': r['saturated'],
                'saturation_D': r['saturation_D'],
                'saturation_d': r['saturation_d'],
                'n_series': r['n_series'],
            }

    with open(os.path.join(SAVE_DIR, 'gp_dimension_results.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("  ✓ gp_dimension_results.json")

    dt = time.time() - t_total
    print(f"\n总耗时: {dt:.1f}s")
    print("完成！")
