"""Module 5: 单样本诊断可视化。

包含两个入口：
- plot_cluster_check(pos_A, labels, ...): DBSCAN 聚类检查散点图
- plot_diagnostics(slice_data, circ, strt, pos_A, labels, Lz, n_slices, ...): 四面板诊断图
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.spatial import ConvexHull, QhullError


# 模块级中文字体设置（Windows 常见字体作 fallback）
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'DejaVu Sans']
mpl.rcParams['axes.unicode_minus'] = False


# ---------- 工具 ----------

def _pick_representative_cyls(cyl_ids, n=5):
    """从 cyl_ids 中均匀抽 n 根柱子用于展示。"""
    cyl_ids = np.asarray(cyl_ids)
    if len(cyl_ids) <= n:
        return cyl_ids.tolist()
    idx = np.linspace(0, len(cyl_ids) - 1, n).round().astype(int)
    return cyl_ids[np.unique(idx)].tolist()


def _slice_points(pos_A, labels, cyl_id, k, Lz, n_slices):
    """重构某柱某切片内的 A 珠 xy。与 slice_geometry 的切片约定一致。"""
    dz = Lz / n_slices
    z0 = -Lz / 2
    mask = labels == cyl_id
    pts = pos_A[mask]
    z = pts[:, 2]
    z_lo = z0 + k * dz
    z_hi = z0 + (k + 1) * dz
    return pts[(z >= z_lo) & (z < z_hi), :2]


# ---------- 聚类检查 ----------

def plot_cluster_check(pos_A, labels, save_path=None, ax=None, s=2, noise_alpha=0.2):
    """A 珠 xy 散点图，按 DBSCAN label 着色，噪声 (-1) 为灰色。"""
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(7, 7))

    labels = np.asarray(labels)
    is_noise = labels == -1
    ax.scatter(pos_A[is_noise, 0], pos_A[is_noise, 1],
               c='gray', s=s, alpha=noise_alpha, label=f'noise ({is_noise.sum()})')

    real = labels[~is_noise]
    if real.size > 0:
        cmap = mpl.colormaps['tab20']
        n_unique = int(real.max()) + 1
        colors = cmap(np.arange(n_unique) % cmap.N)
        ax.scatter(pos_A[~is_noise, 0], pos_A[~is_noise, 1],
                   c='green', s=s)

    ax.set_aspect('equal')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_title(f'DBSCAN 聚类检查 (N_cyl = {int(labels.max()) + 1 if (labels >= 0).any() else 0})')

    if save_path and created_fig:
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    elif created_fig and save_path is None:
        plt.show()


# ---------- 四面板诊断 ----------

def _plot_alpha_boundary(ax, points_xy, alpha, label='AlphaShape'):
    """在 ax 上画 alpha shape 外边界。成功返回 True，失败（无库/空形状）返回 False。"""
    try:
        import alphashape
    except ImportError:
        return False

    shape = alphashape.alphashape(points_xy, alpha)
    if shape is None or shape.is_empty:
        return False

    geoms = getattr(shape, 'geoms', None)
    polygons = list(geoms) if geoms is not None else [shape]

    first = True
    for poly in polygons:
        exterior = getattr(poly, 'exterior', None)
        if exterior is None:
            continue
        xs, ys = exterior.xy
        ax.plot(xs, ys, 'm-', lw=1.2, label=label if first else None)
        first = False
        for interior in getattr(poly, 'interiors', []):
            xi, yi = interior.xy
            ax.plot(xi, yi, 'm:', lw=1.0)
    return True


def _panel_cross_section(ax, points_xy, area, centroid, cyl_id, k,
                         method='convex', alpha=0.5):
    """左上：截面点集 + 边界（convex/alpha）+ 等面积拟合圆。"""
    if points_xy.shape[0] < 3:
        ax.set_title(f'柱 {cyl_id} 切片 {k}: 点数不足 ({points_xy.shape[0]})')
        ax.set_aspect('equal'); return

    ax.scatter(points_xy[:, 0], points_xy[:, 1], s=8, color='steelblue', label='A 珠')

    boundary_label = None
    if method == 'alpha':
        if _plot_alpha_boundary(ax, points_xy, alpha,
                                label=f'AlphaShape (α={alpha})'):
            boundary_label = 'alpha'
        else:
            method = 'convex'  # 回退

    if method == 'convex':
        try:
            hull = ConvexHull(points_xy)
            poly = points_xy[hull.vertices]
            poly = np.vstack([poly, poly[:1]])
            ax.plot(poly[:, 0], poly[:, 1], 'r-', lw=1.2, label='ConvexHull')
            boundary_label = boundary_label or 'convex'
        except QhullError:
            pass

    # 等面积圆：半径 = sqrt(A/π)，圆心为质心
    if area > 0:
        R = np.sqrt(area / np.pi)
        theta = np.linspace(0, 2 * np.pi, 100)
        ax.plot(centroid[0] + R * np.cos(theta),
                centroid[1] + R * np.sin(theta),
                'g--', lw=1.2, label=f'等面积圆 R={R:.2f}')
        ax.plot(centroid[0], centroid[1], 'g+', ms=10)

    ax.set_aspect('equal')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    suffix = f' [{boundary_label}]' if boundary_label else ''
    ax.set_title(f'截面示例: 柱 {cyl_id} 切片 {k}{suffix}')
    ax.legend(fontsize=8, loc='best')


def _panel_Q_vs_z(ax, Q_matrix, cyl_ids_all, repr_ids, Lz, n_slices):
    """右上：Q_k 沿 z 的曲线（选定几根柱子）。"""
    dz = Lz / n_slices
    z_centers = -Lz / 2 + (np.arange(n_slices) + 0.5) * dz
    cyl_ids_all = np.asarray(cyl_ids_all)

    for cyl_id in repr_ids:
        row = np.where(cyl_ids_all == cyl_id)[0]
        if len(row) == 0:
            continue
        Q = Q_matrix[row[0]]
        ax.plot(z_centers, Q, marker='o', ms=4, lw=1.2, label=f'柱 {cyl_id}')

    ax.axhline(1.0, color='k', ls=':', lw=0.8, alpha=0.5)
    ax.set_xlabel('z'); ax.set_ylabel('Q(z) = 4πA/P²')
    ax.set_title('Q 沿 z 方向')
    ax.legend(fontsize=8, loc='lower center', ncol=2)
    ax.set_ylim(None, 1.05)


def _panel_centroid_trace(ax, slice_data, repr_ids, zoom_cyl_id=None, R0=None):
    """左下：代表柱的质心 xy 折线图，中间嵌入 zoom_cyl_id 的放大轨迹。"""
    cmap = mpl.colormaps['tab10']
    zoom_data = None  # (cv, color)
    for i, cyl_id in enumerate(repr_ids):
        if cyl_id not in slice_data:
            continue
        d = slice_data[cyl_id]
        c = np.asarray(d['centroids']); valid = np.asarray(d['valid'])
        if not valid.any():
            continue
        cv = c[valid]
        color = cmap(i % cmap.N)
        ax.plot(cv[:, 0], cv[:, 1], '-o', ms=4, lw=1.2, color=color, label=f'柱 {cyl_id}')
        ax.plot(cv[0, 0], cv[0, 1], marker='s', ms=7, color=color, mfc='none')
        if cyl_id == zoom_cyl_id:
            zoom_data = (cv, color)

    # zoom_cyl_id 不在 repr_ids 但在 slice_data 里：也单独取一份
    if zoom_data is None and zoom_cyl_id is not None and zoom_cyl_id in slice_data:
        d = slice_data[zoom_cyl_id]
        c = np.asarray(d['centroids']); valid = np.asarray(d['valid'])
        if valid.any():
            zoom_data = (c[valid], 'tab:purple')

    ax.set_aspect('equal')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_title('质心轨迹 c(z) (□=起点)')
    ax.legend(fontsize=8, loc='best')

    if zoom_data is not None:
        cv, color = zoom_data
        center = cv.mean(axis=0)
        span = float(np.max(np.ptp(cv, axis=0)))
        half = max(span * 0.6, 0.5 * (R0 if R0 else 1.0), 0.2)

        inset = ax.inset_axes([0.35, 0.35, 0.3, 0.3])
        inset.plot(cv[:, 0], cv[:, 1], '-', lw=1.0, color=color, alpha=0.6)
        inset.scatter(cv[:, 0], cv[:, 1], color='k', s=20, zorder=3)
        inset.plot(cv[0, 0], cv[0, 1], marker='s', ms=8, mfc='none', mec='k', lw=1.2)
        inset.plot(cv[-1, 0], cv[-1, 1], marker='*', ms=10, color='k')

        if R0:
            theta = np.linspace(0, 2 * np.pi, 60)
            inset.plot(center[0] + R0 * np.cos(theta),
                       center[1] + R0 * np.sin(theta),
                       'k:', lw=0.8, alpha=0.5)

        inset.set_xlim(center[0] - half, center[0] + half)
        inset.set_ylim(center[1] - half, center[1] + half)
        inset.set_aspect('equal')
        inset.set_title(f'柱 {zoom_cyl_id} 放大 (■=起,★=终)', fontsize=8)
        inset.tick_params(labelsize=7)


def _panel_histograms(ax, Q_per_cyl, second_per_cyl, second_name='T'):
    """右下：Q 和第二指标（T 或 MSD）的柱间分布（双轴直方图）。"""
    ax.set_title(f'Q / {second_name} 柱间分布')

    Qs = Q_per_cyl[np.isfinite(Q_per_cyl)]
    Ss = second_per_cyl[np.isfinite(second_per_cyl)]

    ax.hist(Qs, bins=20, color='tab:blue', alpha=0.55, label=f'Q (n={len(Qs)})')
    ax.set_xlabel('Q'); ax.set_ylabel('柱数')

    ax2 = ax.twiny()
    ax2.hist(Ss, bins=20, color='tab:red', alpha=0.45,
             histtype='step', lw=1.5, label=f'{second_name} (n={len(Ss)})')
    ax2.set_xlabel(second_name, color='tab:red')
    ax2.tick_params(axis='x', colors='tab:red')

    if Qs.size:
        ax.axvline(float(np.mean(Qs)), color='tab:blue', ls='--', lw=1)
    if Ss.size:
        ax2.axvline(float(np.mean(Ss)), color='tab:red', ls='--', lw=1, alpha=0.7)

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=8, loc='upper left')


def plot_diagnostics(slice_data, circ, strt, pos_A, labels, Lz, n_slices,
                     demo_cyl_id=None, demo_slice_k=None,
                     repr_cyl_ids=None, n_repr=5,
                     method='convex', alpha=0.5,
                     hist_metric='T', save_path=None):
    """四面板诊断图：截面示例 / Q(z) / 质心轨迹 / Q-(T|MSD) 分布。

    输入:
        slice_data: Module 2 输出
        circ: Module 3 输出 dict
        strt: Module 4 输出 dict
        pos_A, labels: 用来重构演示切片的原始点
        Lz, n_slices: 切片约定
        demo_cyl_id: 左上展示哪根柱；None 则取 cyl_ids 的中间一根
        demo_slice_k: 左上展示哪个切片；None 则取中间切片
        repr_cyl_ids: 右上/左下显示哪几根柱；None 则均匀抽 n_repr 根
        method: 'convex' 或 'alpha'，左上面板用哪种边界绘制（应与 extract_slice_data 一致）
        alpha: method='alpha' 时传给 alphashape 的参数
        hist_metric: 右下直方图第二指标，'T' 或 'MSD'
    """
    if hist_metric not in ('T', 'MSD'):
        raise ValueError(f"hist_metric 必须是 'T' 或 'MSD'，收到 {hist_metric!r}")
    cyl_ids = circ['cyl_ids']
    if len(cyl_ids) == 0:
        raise ValueError("circ['cyl_ids'] 为空，无可视化内容")

    if demo_cyl_id is None:
        demo_cyl_id = int(cyl_ids[len(cyl_ids) // 2])
    if demo_slice_k is None:
        demo_slice_k = n_slices // 2
    if repr_cyl_ids is None:
        repr_cyl_ids = _pick_representative_cyls(cyl_ids, n=n_repr)

    pts = _slice_points(pos_A, labels, demo_cyl_id, demo_slice_k, Lz, n_slices)
    d = slice_data.get(demo_cyl_id, {})
    areas = d.get('areas', np.zeros(n_slices))
    cents = d.get('centroids', np.zeros((n_slices, 2)))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    _panel_cross_section(axes[0, 0], pts, areas[demo_slice_k], cents[demo_slice_k],
                         demo_cyl_id, demo_slice_k, method=method, alpha=alpha)
    _panel_Q_vs_z(axes[0, 1], circ['Q_matrix'], cyl_ids, repr_cyl_ids, Lz, n_slices)
    R0_arr = strt.get('R0_per_cylinder')
    R0_zoom = None
    if R0_arr is not None:
        idx = np.where(np.asarray(cyl_ids) == demo_cyl_id)[0]
        if idx.size and np.isfinite(R0_arr[idx[0]]):
            R0_zoom = float(R0_arr[idx[0]])
    _panel_centroid_trace(axes[1, 0], slice_data, repr_cyl_ids,
                          zoom_cyl_id=demo_cyl_id, R0=R0_zoom)
    second_per_cyl = strt[f'{hist_metric}_per_cylinder']
    _panel_histograms(axes[1, 1], circ['Q_per_cylinder'], second_per_cyl,
                      second_name=hist_metric)

    fig.suptitle(f"诊断图 | N_cyl={len(cyl_ids)}, n_slices={n_slices}, Lz={Lz:.2f}",
                 y=1.00, fontsize=13)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()
