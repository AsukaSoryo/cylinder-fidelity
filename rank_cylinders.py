"""按 Q（等周比）和 MSD（扭曲度）给柱子排名，打印坐标 + 指标。

复用 main.py 的全部计算流程（particle / density 两套都支持），
柱子"坐标"取所有有效切片质心 xy 的均值，与 draw.py 的 lookup_cylinder_by_xy 同口径。
"""
from pathlib import Path
import numpy as np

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


# ============================================================
#  用户参数
# ============================================================
XML_PATH = Path(__file__).parent / "samples" / "testl" / "particles.0020000000.xml"

MODE     = 'particle'   # 'particle' 或 'density'
N_SLICES = 5
TOP_N    = None          # 每张排名表的行数；None 表示打印全部

# particle 模式参数（DBSCAN）
EPS         = 1.2
MIN_SAMPLES = 70
METHOD      = 'alpha'
ALPHA       = 0.5
MIN_POINTS  = 25

# density 模式参数
DX        = 0.5
SIGMA     = 1.0
THRESHOLD = 0.5


# ============================================================
#  数据流
# ============================================================

def run_pipeline():
    pos_A, box = read_particles_xml(str(XML_PATH))
    Lz = float(box[2])
    print(f'盒子尺寸 (lx, ly, lz): {box}')
    print(f'A 珠子数: {len(pos_A)}')

    if MODE == 'particle':
        labels, n_cyl = label_cylinders(pos_A, eps=EPS, min_samples=MIN_SAMPLES)
        slice_data = extract_slice_data(pos_A, labels, Lz, N_SLICES,
                                        min_points=MIN_POINTS,
                                        method=METHOD, alpha=ALPHA)
    elif MODE == 'density':
        rho, _ = particles_to_density(pos_A, box, dx=DX, sigma=SIGMA)
        label_map, n_cyl = label_cylinders_density(rho, threshold=THRESHOLD)
        labels = particle_labels_from_map(pos_A, box, DX, label_map)
        slice_data = extract_slice_data_density(rho, label_map, box, N_SLICES,
                                                dx=DX, threshold=THRESHOLD)
    else:
        raise ValueError(f'未知 MODE: {MODE!r}')

    print(f'识别到柱子数 ({MODE}): {n_cyl}')

    circ = compute_circularity(slice_data)
    strt = compute_straightness(slice_data, Lz, N_SLICES)
    return slice_data, circ, strt, n_cyl


# ============================================================
#  排名打印
# ============================================================

def _mean_centroid_xy(d):
    """单根柱所有有效切片质心 xy 的均值；无有效切片返回 (nan, nan)。"""
    cents = np.asarray(d['centroids'], dtype=float)
    valid = np.asarray(d['valid'], dtype=bool)
    if not valid.any():
        return np.array([np.nan, np.nan])
    return cents[valid].mean(axis=0)


def build_records(slice_data, circ, strt):
    """每根柱一个 dict: {cyl_id, x, y, Q, MSD, T, R0, n_pairs}。"""
    cyl_ids = np.asarray(circ['cyl_ids'])
    Q_per   = np.asarray(circ['Q_per_cylinder'], dtype=float)
    MSD_per = np.asarray(strt['MSD_per_cylinder'], dtype=float)
    T_per   = np.asarray(strt['T_per_cylinder'], dtype=float)
    R0_per  = np.asarray(strt['R0_per_cylinder'], dtype=float)
    npairs  = np.asarray(strt['n_pairs_per_cylinder'], dtype=int)

    records = []
    for i, cid in enumerate(cyl_ids):
        cid = int(cid)
        if cid not in slice_data:
            continue
        cxy = _mean_centroid_xy(slice_data[cid])
        records.append({
            'cyl_id':  cid,
            'x':       float(cxy[0]),
            'y':       float(cxy[1]),
            'Q':       float(Q_per[i]),
            'MSD':     float(MSD_per[i]),
            'T':       float(T_per[i]),
            'R0':      float(R0_per[i]),
            'n_pairs': int(npairs[i]),
        })
    return records


def print_table(records, sort_key, ascending, title, top_n=None):
    finite = [r for r in records if np.isfinite(r[sort_key])]
    finite.sort(key=lambda r: r[sort_key], reverse=not ascending)
    if top_n is not None:
        finite = finite[:top_n]

    direction = '升序' if ascending else '降序'
    print(f'\n===== {title}（按 {sort_key} {direction}，共显示 {len(finite)} 行）=====')
    header = f'{"rank":>4}  {"cyl":>4}  {"x":>10}  {"y":>10}  {"Q":>7}  {"MSD":>9}  {"T":>9}  {"R0":>6}  {"npairs":>6}'
    print(header)
    print('-' * len(header))
    for k, r in enumerate(finite, 1):
        print(f'{k:>4d}  {r["cyl_id"]:>4d}  {r["x"]:>+10.4f}  {r["y"]:>+10.4f}  '
              f'{r["Q"]:>7.4f}  {r["MSD"]:>9.4f}  {r["T"]:>9.4f}  '
              f'{r["R0"]:>6.3f}  {r["n_pairs"]:>6d}')


def main():
    slice_data, circ, strt, n_cyl = run_pipeline()
    records = build_records(slice_data, circ, strt)
    print(f'参与排名的柱数: {len(records)} / {n_cyl}')

    # Q 越接近 1 越圆；升序 → 最不圆的在最上面（更值得检查）
    print_table(records, sort_key='Q', ascending=True,
                title='Q 排名：最不圆 → 最圆',  top_n=TOP_N)

    # MSD 越大越弯；降序 → 最弯的在最上面
    print_table(records, sort_key='MSD', ascending=False,
                title='MSD 排名：最弯 → 最直', top_n=TOP_N)


if __name__ == '__main__':
    main()
