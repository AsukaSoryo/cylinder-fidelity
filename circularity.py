"""Module 3: A1 等周比（circularity）。

逐切片计算 Q_k = 4π A_k / P_k^2，理想圆 Q = 1；
柱内对有效切片求均值得到 Q_bar_j，再对所有柱子做系综平均。
"""
import numpy as np


def compute_circularity(slice_data):
    """计算等周比。

    输入:
        slice_data: dict, 键为柱编号 j, 值为 dict 含
            'areas': (n_slices,)
            'perimeters': (n_slices,)
            'valid': (n_slices,) bool

    输出:
        result: dict, 含
            'Q_mean': float              系综平均
            'Q_std': float               柱间标准差
            'Q_per_cylinder': (N_cyl,)   每根柱的平均 Q（柱内无有效切片 -> nan）
            'Q_sigma_per_cylinder': (N_cyl,)  每根柱内 Q 的标准差（同上）
            'Q_matrix': (N_cyl, n_slices) 逐切片 Q，无效切片为 nan
            'cyl_ids': (N_cyl,) int      与上面行一一对应的柱编号
    """
    cyl_ids = sorted(slice_data.keys())
    N_cyl = len(cyl_ids)
    if N_cyl == 0:
        return {
            'Q_mean': np.nan,
            'Q_std': np.nan,
            'Q_per_cylinder': np.empty(0),
            'Q_sigma_per_cylinder': np.empty(0),
            'Q_matrix': np.empty((0, 0)),
            'cyl_ids': np.empty(0, dtype=int),
        }

    n_slices = len(slice_data[cyl_ids[0]]['areas'])
    Q_matrix = np.full((N_cyl, n_slices), np.nan)
    Q_bar = np.full(N_cyl, np.nan)
    Q_sigma = np.full(N_cyl, np.nan)

    for i, j in enumerate(cyl_ids):
        d = slice_data[j]
        A = np.asarray(d['areas'], dtype=float)
        P = np.asarray(d['perimeters'], dtype=float)
        valid = np.asarray(d['valid'], dtype=bool) & (P > 0)

        Q = np.full(n_slices, np.nan)
        Q[valid] = 4.0 * np.pi * A[valid] / (P[valid] ** 2)
        Q_matrix[i] = Q

        if valid.any():
            Q_bar[i] = np.nanmean(Q)
            Q_sigma[i] = np.nanstd(Q)

    finite = np.isfinite(Q_bar)
    Q_mean = float(np.mean(Q_bar[finite])) if finite.any() else float('nan')
    Q_std = float(np.std(Q_bar[finite])) if finite.any() else float('nan')

    return {
        'Q_mean': Q_mean,
        'Q_std': Q_std,
        'Q_per_cylinder': Q_bar,
        'Q_sigma_per_cylinder': Q_sigma,
        'Q_matrix': Q_matrix,
        'cyl_ids': np.asarray(cyl_ids, dtype=int),
    }
