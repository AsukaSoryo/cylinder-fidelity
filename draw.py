"""只画诊断图中的左上（截面）+ 左下放大（质心轨迹 zoom）两个面板，并排放在一张图上。

用法与 visualize.plot_diagnostics 的参数一致，复用其 `_panel_cross_section`
和 `_slice_points` 辅助。
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from io_xml import read_particles_xml, particles_to_density
from labeling import label_cylinders
from slice_geometry import extract_slice_data
from density_field import (
    label_cylinders_density,
    extract_slice_data_density,
    particle_labels_from_map,
)
from circularity import compute_circularity
from straightness import compute_straightness
from visualize import _panel_cross_section, _slice_points


def _panel_centroid_zoom(ax, slice_data, cyl_id, R0=None, color='tab:purple'):
    """画单根柱的质心轨迹放大图（相当于原 _panel_centroid_trace 里的 inset 部分）。"""
    if cyl_id not in slice_data:
        ax.set_title(f'柱 {cyl_id} 不存在')
        ax.set_aspect('equal')
        return

    d = slice_data[cyl_id]
    c = np.asarray(d['centroids'])
    valid = np.asarray(d['valid'])
    if not valid.any():
        ax.set_title(f'柱 {cyl_id} 无有效切片')
        ax.set_aspect('equal')
        return

    cv = c[valid]
    center = cv.mean(axis=0)
    span = float(np.max(np.ptp(cv, axis=0)))
    half = max(span * 0.6, 0.5 * (R0 if R0 else 1.0), 0.2)

    ax.plot(cv[:, 0], cv[:, 1], '-', lw=1.0, color=color, alpha=0.6)
    ax.scatter(cv[:, 0], cv[:, 1], color='k', s=25, zorder=3)
    ax.plot(cv[0, 0], cv[0, 1], marker='s', ms=10, mfc='none', mec='k', lw=1.3,
            label='起点')
    ax.plot(cv[-1, 0], cv[-1, 1], marker='*', ms=12, color='k', label='终点')

    if R0:
        theta = np.linspace(0, 2 * np.pi, 120)
        ax.plot(center[0] + R0 * np.cos(theta),
                center[1] + R0 * np.sin(theta),
                'k:', lw=0.9, alpha=0.5, label=f'R0={R0:.2f}')

    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_aspect('equal')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_title(f'柱 {cyl_id} 质心轨迹放大')
    ax.legend(fontsize=8, loc='best')


def plot_cross_section_and_zoom(slice_data, circ, strt, pos_A, labels,
                                 Lz, n_slices,
                                 demo_cyl_id=None, demo_slice_k=None,
                                 method='convex', alpha=0.5,
                                 figsize=(12, 6),
                                 save_path=None):
    """一张图并排画两个面板：左=截面点+边界+等面积圆，右=质心轨迹放大。

    输入与 visualize.plot_diagnostics 同名参数含义一致。
        slice_data, circ, strt: 下游三模块输出
        pos_A, labels: 复构截面散点用的粒子及其柱号
        Lz, n_slices: 切片约定
        demo_cyl_id: 演示哪根柱；None 取中间一根
        demo_slice_k: 截面取哪个切片；None 取中间
        method, alpha: 左图边界绘制方式（'convex' / 'alpha'）
        save_path: 保存路径；None 则 plt.show()
    """
    cyl_ids = circ['cyl_ids']
    if len(cyl_ids) == 0:
        raise ValueError("circ['cyl_ids'] 为空，无可视化内容")

    if demo_cyl_id is None:
        demo_cyl_id = int(cyl_ids[len(cyl_ids) // 2])
    if demo_slice_k is None:
        demo_slice_k = n_slices // 2

    # R0 用于放大图中的参考圆
    R0_arr = strt.get('R0_per_cylinder')
    R0 = None
    if R0_arr is not None:
        idx = np.where(np.asarray(cyl_ids) == demo_cyl_id)[0]
        if idx.size and np.isfinite(R0_arr[idx[0]]):
            R0 = float(R0_arr[idx[0]])

    # 截面面板要的数据
    pts = _slice_points(pos_A, labels, demo_cyl_id, demo_slice_k, Lz, n_slices)
    d = slice_data.get(demo_cyl_id, {})
    areas = d.get('areas', np.zeros(n_slices))
    cents = d.get('centroids', np.zeros((n_slices, 2)))

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    _panel_cross_section(axes[0], pts, areas[demo_slice_k], cents[demo_slice_k],
                         demo_cyl_id, demo_slice_k, method=method, alpha=alpha)
    _panel_centroid_zoom(axes[1], slice_data, demo_cyl_id, R0=R0)

    fig.suptitle(f"柱 {demo_cyl_id} 截面示例 + 质心轨迹放大"
                 f"  (n_slices={n_slices}, Lz={Lz:.2f})",
                 y=1.02, fontsize=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=600, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def _boundary_polygon(points_xy, method='convex', alpha=0.5):
    """返回闭合边界多边形的顶点 (K, 2)；失败返回空数组。"""
    if points_xy.shape[0] < 3:
        return np.empty((0, 2))

    if method == 'alpha':
        try:
            import alphashape
            shape = alphashape.alphashape(points_xy, alpha)
        except Exception:
            shape = None
        if shape is not None and not shape.is_empty:
            geoms = getattr(shape, 'geoms', None)
            polygons = list(geoms) if geoms is not None else [shape]
            for poly in polygons:
                ext = getattr(poly, 'exterior', None)
                if ext is not None:
                    xs, ys = ext.xy
                    return np.column_stack([np.asarray(xs), np.asarray(ys)])
        # 回退 convex

    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(points_xy)
        poly = points_xy[hull.vertices]
        return np.vstack([poly, poly[:1]])
    except Exception:
        return np.empty((0, 2))


def extract_panel_data(slice_data, circ, strt, pos_A, labels, Lz, n_slices,
                        demo_cyl_id=None, demo_slice_k=None,
                        method='convex', alpha=0.5):
    """返回 `plot_cross_section_and_zoom` 两个面板的原始绘图数据。

    输出 dict:
        'meta': {cyl_id, slice_k, n_slices, Lz, method, alpha}
        'cross_section':
            'points_xy' (M,2)      — 截面散点
            'boundary'  (K,2)      — convex/alpha 闭合边界（首尾同点）
            'area', 'perimeter'    — float, 物理单位
            'centroid'  (2,)
            'R_equal_area', 'Q'    — float
            'equal_area_circle'    — dict(center, radius, xy=(N,2))
        'centroid_trace':
            'centroids_all' (n_slices,2), 'valid' (n_slices,) bool
            'centroids_valid' (n_valid,2)
            'start' (2,), 'end' (2,), 'center' (2,)
            'R0', 'MSD', 'T'       — float
            'reference_circle'     — dict(center, radius=R0, xy=(N,2)) 或 None
    """
    cyl_ids = np.asarray(circ['cyl_ids'])
    if cyl_ids.size == 0:
        raise ValueError("circ['cyl_ids'] 为空，无数据")

    if demo_cyl_id is None:
        demo_cyl_id = int(cyl_ids[len(cyl_ids) // 2])
    if demo_slice_k is None:
        demo_slice_k = n_slices // 2

    idx = int(np.where(cyl_ids == demo_cyl_id)[0][0]) \
        if (cyl_ids == demo_cyl_id).any() else None

    # ---- 截面面板 ----
    pts = _slice_points(pos_A, labels, demo_cyl_id, demo_slice_k, Lz, n_slices)
    d = slice_data.get(demo_cyl_id, {})
    areas = np.asarray(d.get('areas', np.zeros(n_slices)), dtype=float)
    perimeters = np.asarray(d.get('perimeters', np.zeros(n_slices)), dtype=float)
    cents = np.asarray(d.get('centroids', np.zeros((n_slices, 2))), dtype=float)
    valid = np.asarray(d.get('valid', np.zeros(n_slices, dtype=bool)), dtype=bool)

    A_k = float(areas[demo_slice_k])
    P_k = float(perimeters[demo_slice_k])
    c_k = cents[demo_slice_k].copy()
    R_eq = float(np.sqrt(A_k / np.pi)) if A_k > 0 else float('nan')
    Q_k = float(4.0 * np.pi * A_k / (P_k ** 2)) if P_k > 0 else float('nan')
    theta = np.linspace(0.0, 2.0 * np.pi, 120)
    equal_area_xy = np.column_stack([
        c_k[0] + (R_eq if np.isfinite(R_eq) else 0.0) * np.cos(theta),
        c_k[1] + (R_eq if np.isfinite(R_eq) else 0.0) * np.sin(theta),
    ]) if np.isfinite(R_eq) else np.empty((0, 2))

    boundary = _boundary_polygon(pts, method=method, alpha=alpha)

    # ---- 轨迹面板 ----
    cv = cents[valid]
    center = cv.mean(axis=0) if cv.size else np.array([np.nan, np.nan])
    start = cv[0].copy() if cv.size else np.array([np.nan, np.nan])
    end = cv[-1].copy() if cv.size else np.array([np.nan, np.nan])

    R0 = float(strt['R0_per_cylinder'][idx]) if idx is not None else float('nan')
    MSD = float(strt['MSD_per_cylinder'][idx]) if idx is not None else float('nan')
    T_val = float(strt['T_per_cylinder'][idx]) if idx is not None else float('nan')

    if np.isfinite(R0) and cv.size:
        ref_xy = np.column_stack([
            center[0] + R0 * np.cos(theta),
            center[1] + R0 * np.sin(theta),
        ])
        reference_circle = {'center': center, 'radius': R0, 'xy': ref_xy}
    else:
        reference_circle = None

    return {
        'meta': {
            'cyl_id': int(demo_cyl_id),
            'slice_k': int(demo_slice_k),
            'n_slices': int(n_slices),
            'Lz': float(Lz),
            'method': method,
            'alpha': float(alpha),
        },
        'cross_section': {
            'points_xy': pts,
            'boundary': boundary,
            'area': A_k,
            'perimeter': P_k,
            'centroid': c_k,
            'R_equal_area': R_eq,
            'Q': Q_k,
            'equal_area_circle': {
                'center': c_k,
                'radius': R_eq,
                'xy': equal_area_xy,
            },
        },
        'centroid_trace': {
            'centroids_all': cents,
            'valid': valid,
            'centroids_valid': cv,
            'start': start,
            'end': end,
            'center': center,
            'R0': R0,
            'MSD': MSD,
            'T': T_val,
            'reference_circle': reference_circle,
        },
    }


def save_panel_data(panel_data, save_path):
    """把 `extract_panel_data` 的输出全部写进一个 CSV 文件。

    采用 long 格式，4 列 ``series, i, x, y``：
        - 标量（area, Q, R0 等）：一行，i=0，x=值，y 留空
        - 2D 点（centroid, start, end, center, circle.center）：一行，x、y 都填
        - N×2 数组（points_xy, boundary, centroids_all, circle.xy 等）：N 行
        - valid 掩码：一行一个索引，x=0/1
        - 字符串（method）：一行，x=字符串

    读取示例（pandas）:
        df = pd.read_csv('panel_data_density.csv')
        pts = df[df.series == 'cross_section.points_xy'][['x','y']].to_numpy()
        Q   = float(df[df.series == 'cross_section.Q']['x'].iloc[0])
    """
    import csv

    save_path = Path(save_path).with_suffix('.csv')
    m = panel_data['meta']
    cs = panel_data['cross_section']
    tr = panel_data['centroid_trace']

    rows = [('series', 'i', 'x', 'y')]

    # ---- meta ----
    for k in ('cyl_id', 'slice_k', 'n_slices', 'Lz', 'method', 'alpha'):
        rows.append((f'meta.{k}', 0, m[k], ''))

    # ---- cross_section 标量 ----
    for k in ('area', 'perimeter', 'R_equal_area', 'Q'):
        rows.append((f'cross_section.{k}', 0, cs[k], ''))
    rows.append(('cross_section.centroid', 0, cs['centroid'][0], cs['centroid'][1]))
    rows.append(('cross_section.equal_area_circle.center', 0,
                 cs['equal_area_circle']['center'][0],
                 cs['equal_area_circle']['center'][1]))
    rows.append(('cross_section.equal_area_circle.radius', 0,
                 cs['equal_area_circle']['radius'], ''))

    # ---- cross_section 数组 ----
    for i, (x, y) in enumerate(cs['points_xy']):
        rows.append(('cross_section.points_xy', i, x, y))
    for i, (x, y) in enumerate(cs['boundary']):
        rows.append(('cross_section.boundary', i, x, y))
    for i, (x, y) in enumerate(cs['equal_area_circle']['xy']):
        rows.append(('cross_section.equal_area_circle.xy', i, x, y))

    # ---- centroid_trace 标量 ----
    for k in ('R0', 'MSD', 'T'):
        rows.append((f'centroid_trace.{k}', 0, tr[k], ''))
    rows.append(('centroid_trace.center', 0, tr['center'][0], tr['center'][1]))
    rows.append(('centroid_trace.start', 0, tr['start'][0], tr['start'][1]))
    rows.append(('centroid_trace.end', 0, tr['end'][0], tr['end'][1]))

    # ---- centroid_trace 数组 ----
    for i, (x, y) in enumerate(tr['centroids_all']):
        rows.append(('centroid_trace.centroids_all', i, x, y))
    for i, v in enumerate(tr['valid']):
        rows.append(('centroid_trace.valid', i, int(bool(v)), ''))
    for i, (x, y) in enumerate(tr['centroids_valid']):
        rows.append(('centroid_trace.centroids_valid', i, x, y))

    if tr['reference_circle'] is not None:
        rc = tr['reference_circle']
        rows.append(('centroid_trace.reference_circle.center', 0,
                     rc['center'][0], rc['center'][1]))
        rows.append(('centroid_trace.reference_circle.radius', 0,
                     rc['radius'], ''))
        for i, (x, y) in enumerate(rc['xy']):
            rows.append(('centroid_trace.reference_circle.xy', i, x, y))

    with open(save_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        for row in rows:
            writer.writerow(row)

    return save_path

def lookup_cylinder_by_xy(slice_data, target_xy, top_n=5, n_cyl=None):
    """根据 (x, y) 找最接近的柱子。柱"中心"按所有有效切片质心 xy 的均值算。

    输入:
        slice_data: extract_slice_data / extract_slice_data_density 的输出
        target_xy:  (x, y) 已知的柱质心坐标
        top_n:      打印前 N 个最近的
        n_cyl:      仅用于打印总柱数；可为 None
    输出:
        最近柱的 ID（slice_data 全空时返回 None）
    """
    target = np.asarray(target_xy, dtype=float)
    rows = []
    for cid, d in slice_data.items():
        cents = np.asarray(d['centroids'], dtype=float)
        valid = np.asarray(d['valid'], dtype=bool)
        if not valid.any():
            continue
        cmean = cents[valid].mean(axis=0)  # (2,)
        dist = float(np.linalg.norm(cmean - target))
        rows.append((dist, int(cid), cmean))

    rows.sort(key=lambda r: r[0])
    n_cyl_str = f'  /  共 {n_cyl} 根柱子' if n_cyl is not None else ''
    print(f'查询点 (x, y) = ({target[0]:.4f}, {target[1]:.4f}){n_cyl_str}')
    print(f'距离 / 柱 ID / 柱平均质心 (x, y)')
    for dist, cid, cmean in rows[:top_n]:
        print(f'  {dist:7.4f}  cyl={cid:>4d}  ({cmean[0]:+.4f}, {cmean[1]:+.4f})')
    return rows[0][1] if rows else None

def main():
    xml_path = Path(__file__).parent / "samples" / "testh" / "particles.0010000000.xml"



    pos_A, box = read_particles_xml(str(xml_path))
    print(f"盒子尺寸 (lx, ly, lz): {box}")
    print(f"A 珠子数: {len(pos_A)}")

    # ====== 分析模式：'particle' 或 'density' ======
    mode = 'particle'
    n_slices = int(5)
    Lz = box[2]

    if mode == 'particle':
        labels, n_cyl = label_cylinders(pos_A, eps=1.2, min_samples=70)
        method, alpha = 'alpha', 0.5
        data = extract_slice_data(pos_A, labels, Lz, n_slices, min_points=25,
                                  method=method, alpha=alpha)
    elif mode == 'density':
        dx, sigma, threshold = 0.5, 1.0, 0.5
        rho, _ = particles_to_density(pos_A, box, dx=dx, sigma=sigma)
        label_map, n_cyl = label_cylinders_density(rho, threshold=threshold)
        labels = particle_labels_from_map(pos_A, box, dx, label_map)
        method, alpha = 'convex', 0.5  # 仅用于 visualize 演示面板的兜底绘制
        data = extract_slice_data_density(rho, label_map, box, n_slices,
                                          dx=dx, threshold=threshold)
        print(f"密度场网格: {rho.shape}, dx={dx}, sigma={sigma}, threshold={threshold}")
    else:
        raise ValueError(f"未知 mode: {mode!r}")

    # ====== 反查柱 ID（可选）：给定 (x, y) 打印最近柱后退出 ======
    LOOKUP_XY = None    # 例如 (70, -30)；设为 None 走正常流程
    # LOOKUP_XY =(-37, 25)
    LOOKUP_TOP_N = 5
    if LOOKUP_XY is not None:
        lookup_cylinder_by_xy(data, LOOKUP_XY, top_n=LOOKUP_TOP_N, n_cyl=n_cyl)
        raise SystemExit(0)

    print(f"识别到柱子数 ({mode}): {n_cyl}")
    print(f"噪声/背景点数: {(labels == -1).sum()}")

    for cid in sorted(int(c) for c in np.unique(labels) if c >= 0):
        n = (labels == cid).sum()
        print(f"  柱 {cid}: {n} 个 A 珠")

    total_slices = n_cyl * n_slices
    valid_total = sum(d['valid'].sum() for d in data.values())
    print(f"切片: 共 {total_slices}, 有效 {valid_total}, 无效 {total_slices - valid_total}")

    circ = compute_circularity(data)
    print(f"\n===== A1 等周比 =====")
    print(f"<Q> = {circ['Q_mean']:.4f} ± {circ['Q_std']:.4f}  (柱间)")
    Q_per = circ['Q_per_cylinder']
    finite = np.isfinite(Q_per)
    print(f"参与平均的柱数: {finite.sum()}/{n_cyl}")
    if finite.any():
        print(f"Q 柱间范围: [{np.nanmin(Q_per):.4f}, {np.nanmax(Q_per):.4f}]")

    strt = compute_straightness(data, Lz, n_slices)
    print(f"\n===== B1 质心 MSD / 归一化扭曲度 =====")
    print(f"<MSD>      = {strt['MSD_mean']:.6f} ± {strt['MSD_std']:.6f}  (柱间)")
    # print(f"<MSD> corr = {strt['MSD_mean_corr']:.6f} ± {strt['MSD_std_corr']:.6f}  (扣除倾斜)")
    print(f"<T>        = {strt['T_mean']:.6f} ± {strt['T_std']:.6f}  (柱间)")
    # print(f"<T> corr   = {strt['T_mean_corr']:.6f} ± {strt['T_std_corr']:.6f}  (扣除倾斜)")
    R0_arr = strt['R0_per_cylinder']
    R0_ok = np.isfinite(R0_arr)
    if R0_ok.any():
        print(f"R0 柱间均值 = {R0_arr[R0_ok].mean():.3f}  (范围 [{np.nanmin(R0_arr):.3f}, {np.nanmax(R0_arr):.3f}])")
    print(f"平均参与 MSD 的相邻对数: {strt['n_pairs_per_cylinder'].mean():.2f} / {n_slices-1}")

    out_dir = xml_path.parent
    print(f'output in {out_dir}')

    demo_cyl_id = 126     # None = 取中间一根柱
    demo_slice_k = 3    # None = 取中间切片

    # 打印所选柱的切片质心坐标
    if demo_cyl_id in data:
        d_demo = data[demo_cyl_id]
        cents_xy = np.asarray(d_demo['centroids'], dtype=float)
        valid_demo = np.asarray(d_demo['valid'], dtype=bool)
        dz = Lz / n_slices
        z_centers = -Lz / 2 + (np.arange(n_slices) + 0.5) * dz
        cyl_ids_arr = np.asarray(strt['cyl_ids'])
        idx_demo = np.where(cyl_ids_arr == demo_cyl_id)[0]
        R0_demo = float(R0_arr[idx_demo[0]]) if idx_demo.size else float('nan')
        print(f'\n===== 柱 #{demo_cyl_id} 切片质心 =====')
        print(f'柱 #{demo_cyl_id}  /  共 {n_cyl} 根  /  R0 = {R0_demo:.4f}')
        print('切片质心坐标 (k, valid, x, y, z):')
        for k, (c, v, z) in enumerate(zip(cents_xy, valid_demo, z_centers)):
            flag = ' ' if v else 'x'
            print(f'  k={k}  [{flag}]  ({c[0]:+.4f}, {c[1]:+.4f}, {z:+.4f})')
    else:
        print(f'警告：柱 #{demo_cyl_id} 不在 slice_data 中（共 {n_cyl} 根）')

    # 画图
    fig_path = out_dir / f'cross_section_and_zoom_{mode}.png'
    plot_cross_section_and_zoom(data, circ, strt, pos_A, labels, Lz, n_slices,
                                demo_cyl_id=demo_cyl_id,
                                demo_slice_k=demo_slice_k,
                                method=method, alpha=alpha,
                                save_path=str(fig_path))

    # 导出绘图数据（long 格式 CSV，列：series, i, x, y）
    panel_data = extract_panel_data(data, circ, strt, pos_A, labels, Lz, n_slices,
                                     demo_cyl_id=demo_cyl_id,
                                     demo_slice_k=demo_slice_k,
                                     method=method, alpha=alpha)
    csv_path = save_panel_data(panel_data, out_dir / f'panel_data_{mode}')

    print(f"图已保存: {fig_path.name}")
    print(f"数据已保存: {csv_path.name}")
    # 读取示例:
    # import pandas as pd
    # df = pd.read_csv('panel_data_density.csv')
    # pts = df[df.series=='cross_section.points_xy'][['x','y']].to_numpy()
    # Q   = float(df[df.series=='cross_section.Q']['x'].iloc[0])
if __name__ == "__main__":
    main()

