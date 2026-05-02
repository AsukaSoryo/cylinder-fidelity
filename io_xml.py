"""Module 0: Galamost 轨迹 XML 读取与批量发现。"""
import glob
import os
import re
import xml.etree.ElementTree as ET
import numpy as np


def parse_galamost_xml(xml_path: str):
    """底层解析：返回所有珠子的坐标、类型、盒子尺寸。

    输入:
        xml_path: str
    输出:
        pos: ndarray(N, 3)
        types: list[str]  长度 N
        box: ndarray(3,)  [lx, ly, lz]，缺失为零
    失败时返回空数组、空列表、零 box。
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    pos_elem = root.find(".//position")
    type_elem = root.find(".//type")
    box_elem = root.find(".//box")

    box = np.zeros(3, dtype=float)
    if box_elem is not None:
        box[:] = [float(box_elem.get(k, 0.0)) for k in ("lx", "ly", "lz")]

    if pos_elem is None or type_elem is None or not pos_elem.text or not type_elem.text:
        return np.empty((0, 3), dtype=float), [], box

    pos = np.fromstring(pos_elem.text, sep=" ", dtype=float)
    if pos.size % 3 != 0:
        # 极端格式兜底
        pos = np.array(
            [list(map(float, line.split())) for line in pos_elem.text.splitlines() if line.strip()],
            dtype=float,
        )
    else:
        pos = pos.reshape(-1, 3)

    types = [t for t in type_elem.text.split() if t]
    return pos, types, box


def read_particles_xml(filepath: str, target_type: str = "A"):
    """读取一帧 particles.*.xml，返回目标类型珠子坐标和盒子尺寸。

    输入:
        filepath: str，如 'particles.05000.xml'
        target_type: 要筛选的类型，默认 'A'
    输出:
        pos_A: ndarray(N_A, 3) — 指定类型珠子坐标
        box: tuple (Lx, Ly, Lz)
    """
    pos, types, box = parse_galamost_xml(filepath)
    if len(types) == 0:
        return np.empty((0, 3), dtype=float), tuple(box.tolist())

    types_arr = np.asarray(types)
    pos_A = pos[types_arr == target_type]
    return pos_A, tuple(box.tolist())


_STEP_RE = re.compile(r"(\d+)")


def _step_from_filename(path: str) -> int:
    """从文件名里抽出最后一个数字作为 step。没有则返回 -1。"""
    name = os.path.basename(path)
    matches = _STEP_RE.findall(name)
    return int(matches[-1]) if matches else -1


def particles_to_density(pos, box, dx: float = 0.5, sigma: float = 1.0):
    """粒子 → 3D 高斯 KDE 密度场（非周期）。

    实现：3D 直方图 + `scipy.ndimage.gaussian_filter`（等价于逐粒子加高斯球，但快）。
    非周期边界用 ``mode='constant', cval=0``，盒子外贡献视为 0。

    输入:
        pos: (N, 3) 粒子坐标
        box: (Lx, Ly, Lz) 盒子尺寸，盒子以原点为中心
        dx: 网格间距（物理单位），三个方向相同
        sigma: 高斯宽度（物理单位）
    输出:
        rho: (nx, ny, nz) 归一化密度场，``rho.max() == 1``（若全零则保持全零）
        origin: (3,) 网格左下前角的物理坐标 = -box/2
    """
    from scipy.ndimage import gaussian_filter

    pos = np.asarray(pos, dtype=float)
    box = np.asarray(box, dtype=float)
    if np.any(box <= 0):
        raise ValueError(f"box 必须全部 > 0, 收到 {box}")
    if dx <= 0 or sigma <= 0:
        raise ValueError(f"dx 与 sigma 必须 > 0, 收到 dx={dx}, sigma={sigma}")

    nx, ny, nz = np.ceil(box / dx).astype(int)
    origin = -box / 2.0

    edges = [
        origin[0] + np.arange(nx + 1) * dx,
        origin[1] + np.arange(ny + 1) * dx,
        origin[2] + np.arange(nz + 1) * dx,
    ]

    if pos.size == 0:
        H = np.zeros((nx, ny, nz), dtype=float)
    else:
        H, _ = np.histogramdd(pos, bins=edges)

    rho = gaussian_filter(H, sigma=sigma / dx, mode='constant', cval=0.0)

    m = float(rho.max())
    if m > 0:
        rho /= m
    return rho, origin


def find_xml_files(directory: str, pattern: str = "particles.*.xml"):
    """扫描目录，返回按 step 升序排列的 xml 路径列表。

    输入:
        directory: str
        pattern: str, 默认 'particles.*.xml'
    输出:
        list[str] — 绝对/相对路径按文件名中数字排序
    """
    files = glob.glob(os.path.join(directory, pattern))
    return sorted(files, key=_step_from_filename)
