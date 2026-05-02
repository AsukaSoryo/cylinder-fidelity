from pathlib import Path
import numpy as np

from io_xml import read_particles_xml, particles_to_density
from labeling import label_cylinders
from slice_geometry import _convex_area_perimeter, _alpha_area_perimeter, extract_slice_data
from density_field import (
    label_cylinders_density,
    extract_slice_data_density,
    particle_labels_from_map,
)
from circularity import compute_circularity
from straightness import compute_straightness
from visualize import plot_cluster_check, plot_diagnostics




def main():
    # xml_path = Path(__file__).parent / "samples" / "lowtemp" / "particles.0010000000.xml"
    xml_path = Path(__file__).parent / "samples" / "lowtemp" / "particles.0020000000.xml"
    pos_A, box = read_particles_xml(str(xml_path))
    print(f"盒子尺寸 (lx, ly, lz): {box}")
    print(f"A 珠子数: {len(pos_A)}")

    # ====== 分析模式：'particle' 或 'density' ======
    mode = 'particle'
    n_slices = int(5)
    Lz = box[2]

    if mode == 'particle':
        labels, n_cyl = label_cylinders(pos_A, eps=1.2, min_samples=70)
        method, alpha = 'alpha', 0.3
        data = extract_slice_data(pos_A, labels, Lz, n_slices, min_points=20,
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
    plot_cluster_check(pos_A, labels, save_path=str(out_dir / f'cluster_check_{mode}.png'))
    hist_metric = 'MSD'   # 'T' 或 'MSD'
    plot_diagnostics(data, circ, strt, pos_A, labels, Lz, n_slices,
                     demo_cyl_id=None,
                     method=method, alpha=alpha,
                     hist_metric=hist_metric,
                     save_path=str(out_dir / f'diagnostics_{mode}.png'))
    print(f"图已保存: cluster_check_{mode}.png, diagnostics_{mode}.png")


if __name__ == "__main__":
    main()
