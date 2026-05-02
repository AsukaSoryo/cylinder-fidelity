"""Module 4: B1 质心 MSD（straightness / 弯曲度）。

逐柱计算相邻切片质心位移平方的均值 MSD_j，归一化为 T_j = MSD_j / R0_j^2。
可选扣除整体倾斜（对 c_x(z), c_y(z) 做线性回归后减去），给出 corrected 版本。
"""
import numpy as np


def _fit_linear_trend(z_valid, c_valid):
    """对 (z_valid, c_valid[:, 0/1]) 分别线性拟合，返回 (coeff_x, coeff_y)。
    少于 2 个点时返回 None。
    """
    if len(z_valid) < 2:
        return None
    coeff_x = np.polyfit(z_valid, c_valid[:, 0], deg=1)
    coeff_y = np.polyfit(z_valid, c_valid[:, 1], deg=1)
    return coeff_x, coeff_y


def _msd_from_centroids(c, valid):
    """相邻有效切片质心位移平方的均值。
    c: (n, 2), valid: (n,) bool。
    返回 (MSD, n_pairs)。无成对有效时返回 (nan, 0)。
    """
    if len(c) < 2:
        return np.nan, 0
    dc = np.diff(c, axis=0)
    d2 = np.sum(dc * dc, axis=1)
    both_valid = valid[:-1] & valid[1:]
    if not both_valid.any():
        return np.nan, 0
    return float(d2[both_valid].mean()), int(both_valid.sum())


def compute_straightness(slice_data, Lz, n_slices):
    """计算归一化扭曲度 T = MSD / R0^2。

    输入:
        slice_data: Module 2 输出
        Lz: float, z 轴总跨度（与 extract_slice_data 中传入的一致）
        n_slices: int

    输出 dict:
        'T_mean', 'T_std'                    归一化扭曲度，柱间均值/标准差
        'T_mean_corr', 'T_std_corr'          扣除倾斜后
        'MSD_mean', 'MSD_std'                未归一化 MSD，柱间均值/标准差
        'MSD_mean_corr', 'MSD_std_corr'      扣除倾斜后
        'T_per_cylinder'       (N_cyl,)      每柱 T，不可计算则 nan
        'T_per_cylinder_corr'  (N_cyl,)
        'MSD_per_cylinder'     (N_cyl,)      每柱未归一化 MSD
        'MSD_per_cylinder_corr'(N_cyl,)
        'R0_per_cylinder'      (N_cyl,)      等效半径 sqrt(<A>/π)
        'n_pairs_per_cylinder' (N_cyl,)      参与 MSD 平均的相邻对数
        'cyl_ids'              (N_cyl,)
    """
    cyl_ids = sorted(slice_data.keys())
    N_cyl = len(cyl_ids)

    out_shape = (N_cyl,)
    T        = np.full(out_shape, np.nan)
    T_corr   = np.full(out_shape, np.nan)
    MSD      = np.full(out_shape, np.nan)
    MSD_corr = np.full(out_shape, np.nan)
    R0       = np.full(out_shape, np.nan)
    n_pairs  = np.zeros(out_shape, dtype=int)

    # slice_geometry 的约定：z0 = -Lz/2，dz = Lz/n_slices
    dz = Lz / n_slices
    z_centers = -Lz / 2 + (np.arange(n_slices) + 0.5) * dz

    for i, j in enumerate(cyl_ids):
        d = slice_data[j]
        c = np.asarray(d['centroids'], dtype=float)      # (n, 2)
        valid = np.asarray(d['valid'], dtype=bool)        # (n,)
        areas = np.asarray(d['areas'], dtype=float)       # (n,)

        # 等效半径：用柱内有效切片的平均面积
        if valid.any():
            R0_j = float(np.sqrt(areas[valid].mean() / np.pi))
            R0[i] = R0_j
        else:
            continue  # 整柱无有效切片，T/MSD 均留 nan

        # 原始 MSD
        MSD_j, k_pairs = _msd_from_centroids(c, valid)
        MSD[i] = MSD_j
        n_pairs[i] = k_pairs
        if np.isfinite(MSD_j) and R0_j > 0:
            T[i] = MSD_j / (R0_j ** 2)

        # 扣除倾斜后的 MSD
        fit = _fit_linear_trend(z_centers[valid], c[valid])
        if fit is None:
            continue
        coeff_x, coeff_y = fit
        c_fit = np.column_stack([
            np.polyval(coeff_x, z_centers),
            np.polyval(coeff_y, z_centers),
        ])
        delta_c = c - c_fit
        MSD_c, _ = _msd_from_centroids(delta_c, valid)
        MSD_corr[i] = MSD_c
        if np.isfinite(MSD_c) and R0_j > 0:
            T_corr[i] = MSD_c / (R0_j ** 2)

    def _mean_std(arr):
        m = np.isfinite(arr)
        if not m.any():
            return float('nan'), float('nan')
        return float(arr[m].mean()), float(arr[m].std())

    T_mean, T_std = _mean_std(T)
    T_mean_c, T_std_c = _mean_std(T_corr)
    MSD_mean, MSD_std = _mean_std(MSD)
    MSD_mean_c, MSD_std_c = _mean_std(MSD_corr)

    return {
        'T_mean': T_mean,
        'T_std': T_std,
        'T_mean_corr': T_mean_c,
        'T_std_corr': T_std_c,
        'MSD_mean': MSD_mean,
        'MSD_std': MSD_std,
        'MSD_mean_corr': MSD_mean_c,
        'MSD_std_corr': MSD_std_c,
        'T_per_cylinder': T,
        'T_per_cylinder_corr': T_corr,
        'MSD_per_cylinder': MSD,
        'MSD_per_cylinder_corr': MSD_corr,
        'R0_per_cylinder': R0,
        'n_pairs_per_cylinder': n_pairs,
        'cyl_ids': np.asarray(cyl_ids, dtype=int),
    }
