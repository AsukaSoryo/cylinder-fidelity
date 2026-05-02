"""真实柱子单图扭曲度示意图。

复用 main.py 的 particle (DBSCAN) 流程提取真实柱子坐标，按 build_fig_straightness
的单面板风格绘制：3D 散点 + 切片质心连线 + 理想直轴 + 半透明圆柱壳包络。
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from io_xml import read_particles_xml
from labeling import label_cylinders
from slice_geometry import extract_slice_data

mpl.rcParams['axes.unicode_minus'] = False


# ============================================================
#  用户参数
# ============================================================
TARGET_CYL_ID = 37 # 要绘制的柱子编号（main.py particle 流程中识别出的 ID）

# 反查模式：给定 (x, y)，打印距离最近的若干根柱子的 ID 后退出，不绘图。
# 设为 None 走正常绘图流程；设为 (x, y) tuple 启用查询。
# LOOKUP_XY =(-18, -44)        # 例如 (-4.7, -16.4)
LOOKUP_XY = None
LOOKUP_TOP_N = 5         # 打印前 N 个最近的

# 数据流参数（与 main.py particle 模式保持一致）
XML_PATH    = Path(__file__).parent / "samples" / "testl" / "particles.0020000000.xml"
N_SLICES    = 5
EPS         = 1.2
MIN_SAMPLES = 70
METHOD      = 'alpha'
ALPHA       = 0.5
MIN_POINTS  = 25

OUT_DIR  = XML_PATH.parent
OUT_PATH = OUT_DIR / f'tortuosity_cyl{TARGET_CYL_ID}.png'


# ============================================================
#  绘图工具
# ============================================================

def set_3d_transparent(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor('none')
        axis.line.set_color('none')
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(''); ax.set_ylabel(''); ax.set_zlabel('')


def draw_particle_spheres(ax, pts3d, radius=0.4, color='red', alpha=1.0,
                          n_phi=8, n_theta=12):
    """每个粒子画一个真实 3D 小球（plot_surface + shade=True 启用光照）。"""
    phi = np.linspace(0, np.pi, n_phi)
    theta = np.linspace(0, 2 * np.pi, n_theta)
    Phi, Theta = np.meshgrid(phi, theta)
    sx = radius * np.sin(Phi) * np.cos(Theta)
    sy = radius * np.sin(Phi) * np.sin(Theta)
    sz = radius * np.cos(Phi)
    for p in pts3d:
        ax.plot_surface(sx + p[0], sy + p[1], sz + p[2],
                        color=color, alpha=alpha,
                        linewidth=0, edgecolor='none',
                        shade=True, antialiased=True)


def panel_straightness(ax, pts3d, cents3d_all, valid, R):
    """单面板：复刻 algorithm_illustration 原版风格，但用真实坐标。

    pts3d:       (N, 3) 该柱所有 A 珠
    cents3d_all: (n_slices, 3) 全部切片的 (cx, cy, z_center)
    valid:       (n_slices,) bool 掩码
    R:           等效半径，用于 T = MSD / R²
    """
    cv = cents3d_all[valid]

    # 半透明圆柱壳：沿质心轨迹加密插值，增加立体感
    n_theta = 48
    theta = np.linspace(0, 2 * np.pi, n_theta)
    ct, st = np.cos(theta), np.sin(theta)
    if cv.shape[0] >= 4:
        from scipy.interpolate import interp1d
        z_dense = np.linspace(cv[:, 2].min(), cv[:, 2].max(), 80)
        cx_dense = interp1d(cv[:, 2], cv[:, 0], kind='cubic')(z_dense)
        cy_dense = interp1d(cv[:, 2], cv[:, 1], kind='cubic')(z_dense)
    else:
        z_dense = cv[:, 2]
        cx_dense = cv[:, 0]
        cy_dense = cv[:, 1]
    X_env = cx_dense[:, None] + R * ct[None, :]
    Y_env = cy_dense[:, None] + R * st[None, :]
    Z_env = np.broadcast_to(z_dense[:, None], X_env.shape)
    ax.plot_surface(X_env, Y_env, Z_env,
                    color='lightcoral', alpha=0.18,
                    linewidth=0, edgecolor='none',
                    shade=True, antialiased=True)

    cz = pts3d[:, 2]
    draw_particle_spheres(ax, pts3d, radius=0.1, color='red', alpha=1.0)

    ax.plot(cv[:, 0], cv[:, 1], cv[:, 2],
            'D-', color='green', ms=10, lw=1.8)

    both_valid = valid[:-1] & valid[1:]

    # MSD：与 straightness.py 的口径一致，仅统计相邻都有效的对
    diffs = cents3d_all[1:, :2] - cents3d_all[:-1, :2]
    d2 = np.sum(diffs ** 2, axis=1)
    if both_valid.any():
        MSD = float(d2[both_valid].mean())
        T = MSD / (R ** 2) if R > 0 else float('nan')
    else:
        MSD = float('nan')
        T = float('nan')

    # 理想直轴：穿过有效质心的均值位置
    axis_x = float(cv[:, 0].mean())
    axis_y = float(cv[:, 1].mean())
    z0, z1 = cz.min(), cz.max()
    ax.plot([axis_x, axis_x], [axis_y, axis_y], [z0, z1],
            'k:', lw=1, alpha=0.5)

    # 动态轴范围：以柱轴为中心，覆盖所有点
    half_x = float(np.max(np.abs(pts3d[:, 0] - axis_x))) * 1.05
    half_y = float(np.max(np.abs(pts3d[:, 1] - axis_y))) * 1.05
    half = max(half_x, half_y, R * 1.5)

    ax.set_title(f'MSD={MSD:.3f},  T=MSD/R²={T:.3f}', fontsize=11)
    ax.set_xlim(axis_x - half, axis_x + half)
    ax.set_ylim(axis_y - half, axis_y + half)
    ax.set_zlim(z0, z1)

    z_range = z1 - z0
    xy_range = 2 * half
    ratio = max(1.0, min(3.0, z_range / max(xy_range, 1e-6)))
    ax.set_box_aspect([1, 1, ratio])
    ax.view_init(elev=18, azim=-90)

    set_3d_transparent(ax)


# ============================================================
#  数据提取（复用 main.py 的 density 流程）
# ============================================================

def extract_real_cylinder(xml_path, target_cyl_id, n_slices,
                          eps, min_samples, method, alpha, min_points):
    pos_A, box = read_particles_xml(str(xml_path))
    Lz = float(box[2])

    labels, n_cyl = label_cylinders(pos_A, eps=eps, min_samples=min_samples)
    slice_data = extract_slice_data(pos_A, labels, Lz, n_slices,
                                    min_points=min_points,
                                    method=method, alpha=alpha)

    available_ids = sorted(int(j) for j in slice_data.keys())
    if target_cyl_id not in slice_data:
        raise ValueError(
            f"TARGET_CYL_ID={target_cyl_id} 不在识别出的柱子中 "
            f"(共 {n_cyl} 根, 可用 ID = {available_ids})"
        )

    pts3d = pos_A[labels == target_cyl_id]
    if pts3d.shape[0] == 0:
        raise ValueError(f"柱 {target_cyl_id} 没有粒子")

    d = slice_data[target_cyl_id]
    cents_xy = np.asarray(d['centroids'], dtype=float)
    valid    = np.asarray(d['valid'], dtype=bool)
    areas    = np.asarray(d['areas'], dtype=float)

    if valid.sum() < 2:
        raise ValueError(f"柱 {target_cyl_id} 有效切片数 < 2，无法计算 MSD")

    dz = Lz / n_slices
    z_centers = -Lz / 2 + (np.arange(n_slices) + 0.5) * dz
    cents3d_all = np.column_stack([cents_xy, z_centers])  # (n_slices, 3)

    R0 = float(np.sqrt(areas[valid].mean() / np.pi))
    return pts3d, cents3d_all, valid, R0, n_cyl


def build_fig_real_cylinder(target_cyl_id):
    pts3d, cents3d_all, valid, R0, n_cyl = extract_real_cylinder(
        XML_PATH, target_cyl_id, N_SLICES,
        eps=EPS, min_samples=MIN_SAMPLES,
        method=METHOD, alpha=ALPHA, min_points=MIN_POINTS,
    )

    fig = plt.figure(figsize=(6.5, 6.5))
    fig.patch.set_alpha(0)
    ax = fig.add_subplot(1, 1, 1, projection='3d')

    panel_straightness(
        ax, pts3d, cents3d_all, valid, R0
    )

    # fig.suptitle(
    #     'Tortuosity Metric  MSD = mean(|c_{k+1} - c_k|²)  (closer to 0 is straighter)',
    #     fontsize=12, y=0.98)
    fig.tight_layout()
    return fig


# ============================================================
#  Main
# ============================================================

def lookup_cylinder_by_xy(target_xy, top_n=5):
    """根据 (x, y) 找最接近的柱子。柱"中心"按所有有效切片质心 xy 的均值算。"""
    pos_A, box = read_particles_xml(str(XML_PATH))
    Lz = float(box[2])
    labels, n_cyl = label_cylinders(pos_A, eps=EPS, min_samples=MIN_SAMPLES)
    slice_data = extract_slice_data(pos_A, labels, Lz, N_SLICES,
                                    min_points=MIN_POINTS,
                                    method=METHOD, alpha=ALPHA)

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
    print(f'查询点 (x, y) = ({target[0]:.4f}, {target[1]:.4f})  /  共 {n_cyl} 根柱子')
    print(f'距离 / 柱 ID / 柱平均质心 (x, y)')
    for dist, cid, cmean in rows[:top_n]:
        print(f'  {dist:7.4f}  cyl={cid:>4d}  ({cmean[0]:+.4f}, {cmean[1]:+.4f})')
    return rows[0][1] if rows else None


if __name__ == '__main__':
    if LOOKUP_XY is not None:
        lookup_cylinder_by_xy(LOOKUP_XY, top_n=LOOKUP_TOP_N)
        raise SystemExit(0)

    pts3d, cents3d_all, valid, R0, n_cyl = extract_real_cylinder(
        XML_PATH, TARGET_CYL_ID, N_SLICES,
        eps=EPS, min_samples=MIN_SAMPLES,
        method=METHOD, alpha=ALPHA, min_points=MIN_POINTS,
    )
    print(f'柱 #{TARGET_CYL_ID}  /  共 {n_cyl} 根  /  R0 = {R0:.4f}')
    print(f'切片质心坐标 (k, valid, x, y, z):')
    for k, (c, v) in enumerate(zip(cents3d_all, valid)):
        flag = ' ' if v else '×'
        print(f'  k={k}  [{flag}]  ({c[0]:+.4f}, {c[1]:+.4f}, {c[2]:+.4f})')

    fig = build_fig_real_cylinder(TARGET_CYL_ID)
    fig.savefig(str(OUT_PATH), dpi=600, bbox_inches='tight', transparent=True)
    print(f'saved: {OUT_PATH}')
