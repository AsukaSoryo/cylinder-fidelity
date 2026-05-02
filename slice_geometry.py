import numpy as np
from scipy.spatial import ConvexHull, QhullError


def _convex_area_perimeter(points_xy):
    """方案 a：ConvexHull。返回 (area, perimeter, ok)。"""
    try:
        hull = ConvexHull(points_xy)
        return hull.volume, hull.area, True
    except QhullError:
        return 0.0, 0.0, False


def _alpha_area_perimeter(points_xy, alpha):
    """方案 b：Alpha Shape。返回 (area, perimeter, ok)。"""
    try:
        import alphashape
    except ImportError as e:
        raise ImportError(
            "method='alpha' 需要 alphashape 库，请 `pip install alphashape`"
        ) from e

    shape = alphashape.alphashape(points_xy, alpha)
    if shape is None or shape.is_empty:
        return 0.0, 0.0, False
    # Polygon: .area/.length; MultiPolygon: 也有 .area/.length（求和）
    area = float(shape.area)
    perim = float(shape.length)
    if area <= 0 or perim <= 0:
        return 0.0, 0.0, False
    return area, perim, True


def extract_slice_data(pos_A, labels, Lz, n_slices,
                       min_points=10, method='convex', alpha=0.5):
    """
    输入:
        pos_A: (N, 3)
        labels: (N,) 柱子编号
        Lz: float
        n_slices: int
        min_points: 切片有效所需的最小珠子数
        method: 'convex' 用 ConvexHull；'alpha' 用 Alpha Shape（截面有凹陷时更准）
        alpha: method='alpha' 时传给 alphashape 的参数
    输出:
        dict, 键为柱子编号 j, 值为 dict:
            'areas': (n_slices,)
            'perimeters': (n_slices,)
            'centroids': (n_slices, 2)
            'valid': (n_slices,) bool
    """
    if method not in ('convex', 'alpha'):
        raise ValueError(f"method 必须是 'convex' 或 'alpha'，收到 {method!r}")

    dz = Lz / n_slices
    data = {}

    cyl_ids = [j for j in np.unique(labels) if j != -1]

    for j in cyl_ids:
        mask = (labels == j)
        pts_j = pos_A[mask]
        z_j = pts_j[:, 2]
        z0 = -Lz/2
        areas = np.zeros(n_slices)
        perimeters = np.zeros(n_slices)
        centroids = np.zeros((n_slices, 2))
        valid = np.zeros(n_slices, dtype=bool)

        for k in range(n_slices):
            z_lo = z0 + k * dz
            z_hi = z0 +(k + 1) * dz
            in_slice = (z_j >= z_lo) & (z_j < z_hi)
            points_xy = pts_j[in_slice, :2]
            m = len(points_xy)

            if m < min_points:
                continue

            centroids[k] = points_xy.mean(axis=0)

            if method == 'convex':
                A_k, P_k, ok = _convex_area_perimeter(points_xy)
            else:
                A_k, P_k, ok = _alpha_area_perimeter(points_xy, alpha)

            if ok:
                areas[k] = A_k
                perimeters[k] = P_k
                valid[k] = True

        data[j] = {
            'areas': areas,
            'perimeters': perimeters,
            'centroids': centroids,
            'valid': valid,
        }

    return data
