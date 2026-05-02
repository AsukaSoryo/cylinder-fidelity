"""诊断：为何切片大面积 invalid。"""
import sys
from pathlib import Path
import numpy as np

from labeling import parse_galamost_xml, label_cylinders
from slice_geometry import extract_slice_data

sys.stdout.reconfigure(encoding="utf-8")

xml_path = Path(__file__).parent / "samples" / "particles.0010000000.xml"
pos, types, box = parse_galamost_xml(str(xml_path))
pos_A = pos[np.asarray(types) == "A"]
labels, n_cyl = label_cylinders(pos_A, eps=1.2, min_samples=66)

print(f"box = {tuple(box)}")
print(f"pos_A z range = [{pos_A[:,2].min():.3f}, {pos_A[:,2].max():.3f}]")
print(f"n_cyl = {n_cyl}")

Lz = box[2]
n_slices = 5
dz = Lz / n_slices
print(f"\n当前切片边界（从 z=0 开始）:")
for k in range(n_slices):
    print(f"  k={k}: [{k*dz:.3f}, {(k+1)*dz:.3f})")

# 每根柱子有几个 A 珠落在 z>=0 的切片里
print(f"\n每柱 z 范围 & 落入当前切片的点数：")
bad = 0
for j in range(n_cyl):
    mask = labels == j
    zs = pos_A[mask, 2]
    in_range = ((zs >= 0) & (zs < Lz)).sum()
    print(f"  柱 {j:3d}: z∈[{zs.min():7.3f}, {zs.max():7.3f}]  共{mask.sum():4d}  落在[0,Lz)={in_range}")
    if in_range == 0:
        bad += 1
    if j >= 10:
        print(f"  ... (只打印前 11 根)")
        break

# 实际跑一遍，统计 valid 比例
data = extract_slice_data(pos_A, labels, Lz, n_slices,
                          min_points=30, method='convex', alpha=0.5)
total = n_cyl * n_slices
valid_total = sum(d['valid'].sum() for d in data.values())
print(f"\n总切片数 = {total}  有效 = {valid_total}  无效 = {total - valid_total}")

# 修正建议：以 pos_A.z 的最小值为起点
z_min = pos_A[:, 2].min()
print(f"\n若以 z_min = {z_min:.3f} 为起点：")
for k in range(n_slices):
    lo, hi = z_min + k*dz, z_min + (k+1)*dz
    cnt = ((pos_A[:,2] >= lo) & (pos_A[:,2] < hi)).sum()
    print(f"  k={k}: [{lo:.3f}, {hi:.3f})  共 {cnt} 个 A 珠")
