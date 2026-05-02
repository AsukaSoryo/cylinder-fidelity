"""Module 0b: 密度场版的柱识别与切片几何提取。

与粒子法（labeling.py + slice_geometry.py）平行，输出同格式的 slice_data，
下游 circularity / straightness / visualize 不需改动。

用法：
    rho, _ = particles_to_density(pos, box, dx, sigma)   # io_xml 里
    label_map, n_cyl = label_cylinders_density(rho, threshold)
    data = extract_slice_data_density(rho, label_map, box, n_slices, dx, threshold)
"""
import numpy as np


def label_cylinders_density(rho, threshold: float = 0.5):
    """XY 投影 + 2D 连通域 → 柱编号映射。

    步骤：
        1. ``rho̅(x,y) = mean_z ρ``
        2. 归一化到 [0, 1]
        3. ``mask = rho̅ > threshold``
        4. ``scipy.ndimage.label`` 连通域标记（4-邻接）

    输入:
        rho: (nx, ny, nz) 归一化密度场
        threshold: 作用在归一化后 rho̅ 上
    输出:
        label_map: (nx, ny) int, -1=背景, 0..n_cyl-1=柱
        n_cyl: int
    """
    from scipy.ndimage import label

    rho_xy = rho.mean(axis=2)
    m = float(rho_xy.max())
    rho_xy_norm = rho_xy / m if m > 0 else rho_xy
    mask = rho_xy_norm > threshold

    lm, n_cyl = label(mask)
    # scipy: 0=背景, 1..n_cyl=柱；平移到 -1 / 0..n_cyl-1
    label_map = lm.astype(int) - 1
    return label_map, int(n_cyl)


def particle_labels_from_map(pos, box, dx: float, label_map):
    """把每个粒子查到它 (x,y) 所在格子的柱编号。

    便于后续复用 `visualize.plot_cluster_check` 和 `plot_diagnostics` 里对
    `pos_A, labels` 的消费。落在背景或格外的粒子标为 -1。
    """
    pos = np.asarray(pos)
    origin = -np.asarray(box, dtype=float) / 2.0
    ix = np.floor((pos[:, 0] - origin[0]) / dx).astype(int)
    iy = np.floor((pos[:, 1] - origin[1]) / dx).astype(int)
    nx, ny = label_map.shape
    oob = (ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny)
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)
    labels = label_map[ix, iy].copy()
    labels[oob] = -1
    return labels


def _polygon_area_perimeter(contour):
    """Shoelace + 欧氏周长。contour: (N, 2) 已首尾相连或不相连皆可。"""
    x = contour[:, 0]
    y = contour[:, 1]
    # Shoelace（自动处理未闭合情况，roll 做相邻配对）
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    area = 0.5 * float(np.abs(np.sum(x * y_next - x_next * y)))
    # 周长（闭合）
    dx = np.diff(np.concatenate([x, x[:1]]))
    dy = np.diff(np.concatenate([y, y[:1]]))
    perim = float(np.sum(np.sqrt(dx * dx + dy * dy)))
    return area, perim


def extract_slice_data_density(rho, label_map, box, n_slices: int, dx: float,
                                threshold: float = 0.5):
    """每柱每切片：在柱的 xy 区域内对 ρ(x,y,z_k) 取等值线，得面积 / 周长 / 质心。

    输入:
        rho: (nx, ny, nz) 归一化密度场
        label_map: (nx, ny) 柱编号映射（`label_cylinders_density` 输出）
        box: (Lx, Ly, Lz) 物理盒子尺寸
        n_slices: z 方向切片数
        dx: 网格间距（物理单位）
        threshold: 等值线阈值（归一化 ρ 坐标；与 `label_cylinders_density` 同一值）
    输出:
        dict[j] = {
            'areas': (n_slices,)       物理单位
            'perimeters': (n_slices,)  物理单位
            'centroids': (n_slices, 2) 物理单位
            'valid': (n_slices,) bool
        }
    """
    from skimage.measure import find_contours

    rho = np.asarray(rho, dtype=float)
    nx, ny, nz = rho.shape
    origin = -np.asarray(box, dtype=float) / 2.0

    cyl_ids = sorted(int(j) for j in np.unique(label_map) if j >= 0)
    data = {}

    # z 方向按网格下标等分切片
    z_edges = np.linspace(0, nz, n_slices + 1)
    ix_grid = np.arange(nx)[:, None]
    iy_grid = np.arange(ny)[None, :]

    for j in cyl_ids:
        cyl_mask = (label_map == j)

        areas = np.zeros(n_slices)
        perimeters = np.zeros(n_slices)
        centroids = np.zeros((n_slices, 2))
        valid = np.zeros(n_slices, dtype=bool)

        for k in range(n_slices):
            z_lo = int(round(z_edges[k]))
            z_hi = int(round(z_edges[k + 1]))
            if z_hi <= z_lo:
                continue
            rho_2d = rho[:, :, z_lo:z_hi].mean(axis=2)
            rho_2d_masked = np.where(cyl_mask, rho_2d, 0.0)

            contours = find_contours(rho_2d_masked, level=threshold)
            if not contours:
                continue

            # 取面积最大的等值线（排除小碎片）
            best_A = 0.0
            best_P = 0.0
            for c in contours:
                if c.shape[0] < 3:
                    continue
                A_vox, P_vox = _polygon_area_perimeter(c)
                if A_vox > best_A:
                    best_A = A_vox
                    best_P = P_vox
            if best_A <= 0 or best_P <= 0:
                continue

            A_phys = best_A * dx * dx
            P_phys = best_P * dx

            total = rho_2d_masked.sum()
            if total <= 0:
                continue
            cx_vox = float((rho_2d_masked * ix_grid).sum() / total)
            cy_vox = float((rho_2d_masked * iy_grid).sum() / total)

            areas[k] = A_phys
            perimeters[k] = P_phys
            centroids[k] = [origin[0] + cx_vox * dx, origin[1] + cy_vox * dx]
            valid[k] = True

        data[j] = {
            'areas': areas,
            'perimeters': perimeters,
            'centroids': centroids,
            'valid': valid,
        }

    return data
