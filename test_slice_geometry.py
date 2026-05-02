"""slice_geometry.extract_slice_data 的正确性测试。

用法：python test_slice_geometry.py
"""
from pathlib import Path
import numpy as np

from io_xml import read_particles_xml
from labeling import label_cylinders
from slice_geometry import extract_slice_data


def test_synthetic_two_cylinders():
    """合成 2 根完美圆柱，验证面积/周长/质心。"""
    rng = np.random.default_rng(0)
    R = 2.0
    Lz = 20.0
    n_per_slice = 200
    n_slices_gen = 40  # 每根柱子生成 40 个 z 层
    dz_gen = Lz / n_slices_gen

    def make_cyl(cx, cy):
        pts = []
        for k in range(n_slices_gen):
            # 均匀填充圆盘
            theta = rng.uniform(0, 2 * np.pi, n_per_slice)
            r = R * np.sqrt(rng.uniform(0, 1, n_per_slice))
            x = cx + r * np.cos(theta)
            y = cy + r * np.sin(theta)
            z = rng.uniform(k * dz_gen, (k + 1) * dz_gen, n_per_slice)
            pts.append(np.column_stack([x, y, z]))
        return np.vstack(pts)

    cyl0 = make_cyl(0.0, 0.0)
    cyl1 = make_cyl(10.0, 0.0)
    pos_A = np.vstack([cyl0, cyl1])
    labels = np.concatenate([np.zeros(len(cyl0), dtype=int),
                             np.ones(len(cyl1), dtype=int)])

    n_slices = 20
    data = extract_slice_data(pos_A, labels, Lz, n_slices, min_points=10)

    # 结构检查
    assert set(data.keys()) == {0, 1}, f"柱子数不对: {data.keys()}"
    for j in (0, 1):
        d = data[j]
        assert d['areas'].shape == (n_slices,)
        assert d['perimeters'].shape == (n_slices,)
        assert d['centroids'].shape == (n_slices, 2)
        assert d['valid'].shape == (n_slices,)
        assert d['valid'].all(), f"柱 {j} 有无效切片"

    # 数值检查（ConvexHull 略低估圆面积/周长，给宽松容差）
    expect_A = np.pi * R**2
    expect_P = 2 * np.pi * R

    for j, (cx, cy) in enumerate([(0.0, 0.0), (10.0, 0.0)]):
        d = data[j]
        A_mean = d['areas'].mean()
        P_mean = d['perimeters'].mean()
        c_mean = d['centroids'].mean(axis=0)

        assert abs(A_mean - expect_A) / expect_A < 0.05, \
            f"柱 {j} 面积 {A_mean:.3f} 偏离预期 {expect_A:.3f}"
        assert abs(P_mean - expect_P) / expect_P < 0.05, \
            f"柱 {j} 周长 {P_mean:.3f} 偏离预期 {expect_P:.3f}"
        assert np.linalg.norm(c_mean - np.array([cx, cy])) < 0.1, \
            f"柱 {j} 质心 {c_mean} 偏离 ({cx},{cy})"

        Q = 4 * np.pi * A_mean / P_mean**2
        assert Q > 0.95, f"柱 {j} 等周比 Q={Q:.3f} 偏离 1"
        print(f"  柱 {j}: A={A_mean:.3f} P={P_mean:.3f} "
              f"c={c_mean} Q={Q:.4f}")

    print("[OK] 合成 2 圆柱测试通过")


def test_invalid_slice_marking():
    """珠子数 < min_points 的切片应标 invalid。"""
    # 柱 0: 只在 z ∈ [0, 5) 有 100 个点；其他切片应为 invalid
    rng = np.random.default_rng(1)
    pts = np.column_stack([
        rng.uniform(-1, 1, 100),
        rng.uniform(-1, 1, 100),
        rng.uniform(0, 5, 100),
    ])
    labels = np.zeros(len(pts), dtype=int)
    Lz = 20.0
    n_slices = 4  # 切成 [0,5) [5,10) [10,15) [15,20)
    data = extract_slice_data(pts, labels, Lz, n_slices, min_points=10)

    valid = data[0]['valid']
    assert valid[0] and not valid[1:].any(), f"invalid 标记错误: {valid}"
    print("[OK] 空切片标记测试通过")


def test_ignores_noise_label():
    """labels == -1 的噪声点不应生成柱子。"""
    rng = np.random.default_rng(2)
    pts = rng.uniform(-5, 5, (50, 3))
    labels = np.full(50, -1, dtype=int)
    data = extract_slice_data(pts, labels, 10.0, 5)
    assert data == {}, f"噪声被当柱子了: {data.keys()}"
    print("[OK] 噪声过滤测试通过")


def test_on_real_sample():
    """跑一遍真实样本，检查数量级。"""
    xml_path = Path(__file__).parent / "samples" / "particles.0010000000.xml"
    if not xml_path.exists():
        print("[SKIP] 样本文件不存在")
        return

    pos_A, box = read_particles_xml(str(xml_path))
    labels, n_cyl = label_cylinders(pos_A, eps=1.2, min_samples=66)

    Lz = box[2] if box[2] > 0 else pos_A[:, 2].max() - pos_A[:, 2].min()
    data = extract_slice_data(pos_A, labels, Lz, n_slices=30)

    assert len(data) == n_cyl, f"柱数不一致 {len(data)} vs {n_cyl}"
    total_valid = sum(d['valid'].sum() for d in data.values())
    print(f"  {n_cyl} 根柱，共 {total_valid} 个有效切片")

    # 至少一半柱子的有效切片数 >= 半数
    half_ok = sum(d['valid'].sum() >= 15 for d in data.values())
    assert half_ok >= n_cyl // 2, \
        f"有效切片太少：只有 {half_ok}/{n_cyl} 根柱子 ≥ 15 切片"
    print("[OK] 真实样本冒烟测试通过")


if __name__ == "__main__":
    test_synthetic_two_cylinders()
    test_invalid_slice_marking()
    test_ignores_noise_label()
    test_on_real_sample()
    print("\n全部通过 ✓")
