# 柱状相形状保真度 — A1 & B1 编码 Plan (v5)

> **v2**：去掉密度场，直接基于粒子坐标，DBSCAN 聚类。
>
> **v3**：可视化只保留单样本诊断图；新增批量处理 `particles.*.xml`。
>
> **v4**：去掉 argparse，main.py 中直接写两个函数 `run_single` 和 `run_batch`，在脚本底部调用。
>
> **v5**：把密度场作为**可选模式**重新加回来。`main.py` 里 `mode = 'particle' | 'density'` 切换。两条管线产出同格式的 `slice_data`，下游 `circularity` / `straightness` / `visualize` 共用，无需改动。

## 前置假设

- 输入：GALAMOST 的 `particles.*.xml` 格式轨迹文件，每个珠子有类型标签（A/B）和 (x, y, z) 坐标
- 柱子大致沿 z 方向
- 体系有三角形限域边界
- 文件命名格式：`particles.00000.xml`, `particles.01000.xml`, ... 或类似带编号的序列

---

## 文件结构

```
cylinder_fidelity/
├── io_xml.py           # Module 0:  读取 particles.*.xml + 粒子→密度场转换
├── labeling.py         # Module 1:  DBSCAN 柱识别（粒子法）
├── slice_geometry.py   # Module 2:  逐切片几何量（粒子法）
├── density_field.py    # Module 0b: 密度场版柱识别 + 切片几何（等值线法）
├── circularity.py      # Module 3:  A1 等周比（两种模式共用）
├── straightness.py     # Module 4:  B1 质心 MSD（两种模式共用）
├── visualize.py        # Module 5:  单样本诊断图（两种模式共用）
├── batch.py            # Module 6:  批量处理（规划中）
└── main.py             # 入口，mode 开关选择 particle / density
```

## 依赖

numpy, scipy, scikit-learn（DBSCAN）, scikit-image（等值线，密度场模式必需）, matplotlib

可选：alphashape（粒子法的非凸截面）

---

## Module 0：XML 读取 (`io_xml.py`)

### 0.1 单帧读取

```python
def read_particles_xml(filepath):
    """
    解析一个 particles.XXXXX.xml 文件。

    输入:
        filepath: str, 如 'particles.05000.xml'
    输出:
        pos_A: np.ndarray, shape (N_A, 3) — A 类型珠子坐标
        box: tuple (Lx, Ly, Lz)
    """
```

- 用 `xml.etree.ElementTree` 解析
- 从 `<box>` 节点读取盒子尺寸
- 从 `<position>` 和 `<type>` 节点读取坐标和类型
- 筛选 type == 'A' 的珠子，返回坐标数组

### 0.2 批量发现

```python
def find_xml_files(directory, pattern='particles.*.xml'):
    """
    扫描目录，返回按时间步排序的 xml 文件路径列表。
    """
```

- 用 `glob.glob` 匹配，按文件名中的数字编号排序

### 0.3 粒子 → 密度场（密度场模式用）

```python
def particles_to_density(pos, box, dx=0.5, sigma=1.0):
    """
    3D 高斯 KDE 密度场（非周期）。
    实现：3D 直方图 + scipy.ndimage.gaussian_filter（等价于逐粒子叠高斯球，快）。
    返回:
        rho: (nx, ny, nz), 已归一化到 rho.max() == 1
        origin: (3,) 网格左下前角物理坐标 = -box/2
    """
```

- `dx`：网格间距；`sigma`：高斯宽度（物理单位）
- 边界条件：`mode='constant', cval=0`，不做周期 wrap（穿边柱会被切）
- 归一化使阈值 0.5 对应“半高”等值线，物理直觉清晰

---

## Module 0b：密度场版柱识别与切片 (`density_field.py`)

和粒子法（Module 1 + Module 2）平行的一条管线，输出 `slice_data` 格式完全相同。

### 0b.1 柱识别

```python
def label_cylinders_density(rho, threshold=0.5):
    """
    z 投影 → 归一化 → 阈值 → 2D 连通域（scipy.ndimage.label）
    输出:
        label_map: (nx, ny), -1=背景, 0..n_cyl-1=柱
        n_cyl: int
    """
```

### 0b.2 粒子反查柱号

```python
def particle_labels_from_map(pos, box, dx, label_map):
    """每个粒子按 (x,y) 落格查 label_map，便于复用 visualize 的散点图。"""
```

### 0b.3 逐切片几何量

```python
def extract_slice_data_density(rho, label_map, box, n_slices, dx, threshold=0.5):
    """
    对每根柱的 xy mask 内 ρ(x,y,z_k) 做等值线（skimage.measure.find_contours）。
    取面积最大的等值线 → shoelace 面积 + 欧氏周长（物理单位）。
    质心 = mask 内密度加权质心。
    输出格式与 slice_geometry.extract_slice_data 一致。
    """
```

- `threshold` 与 `label_cylinders_density` 用同一值，语义一致
- 切片边界沿网格 z 下标等分，与粒子法的 `dz = Lz/n_slices` 等效

---

## Module 1：柱识别与标记 (`labeling.py`)

### 1.1 思路

柱子沿 z 延伸，不同柱子在 xy 平面上彼此分离。只需对 A 珠子的 (x, y) 坐标做聚类。

### 1.2 实现

```python
from sklearn.cluster import DBSCAN

def label_cylinders(pos_A, eps, min_samples=10):
    """
    输入:
        pos_A: (N, 3)
        eps: DBSCAN 邻域半径，建议 ~ 1.0-2.0 r_c
        min_samples: 最小核心点数
    输出:
        labels: (N,) 每个珠子所属柱子编号，-1 = 噪声
        N_cyl: int 柱子总数
    """
    xy = pos_A[:, :2]
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(xy)
    labels = db.labels_
    N_cyl = labels.max() + 1
    return labels, N_cyl
```

### 1.3 注意事项

- `eps`：大于柱内珠子间距（~ 0.5–1.0 r_c），小于相邻柱中心距（~ L₀）
- 噪声点（label = -1）丢弃
- 珠子数过少的 cluster（< 预期的 30%）丢弃

---

## Module 2：逐切片几何量提取 (`slice_geometry.py`)

### 2.1 切片方式

z 轴等分为 n 个 bin，宽度 `dz = Lz / n`。建议 `n ≈ Lz / (2 * R0)` 或先取 20–50 试跑。

### 2.2 主函数

```python
def extract_slice_data(pos_A, labels, Lz, n_slices, min_points=10):
    """
    输出:
        data: dict, 键为柱子编号 j, 值为 dict:
            'areas':      (n_slices,) float
            'perimeters': (n_slices,) float
            'centroids':  (n_slices, 2) float
            'valid':      (n_slices,) bool
    """
```

### 2.3 逐切片计算

#### 质心

```python
centroid_k = points_xy.mean(axis=0)
```

#### 面积与周长

**方案 a — ConvexHull（先用这个跑通）**

```python
from scipy.spatial import ConvexHull
hull = ConvexHull(points_xy)
A_k = hull.volume       # 2D 下 = 面积
P_k = hull.area          # 2D 下 = 周长
```

**方案 b — Alpha Shape（截面非凸时切换）**

```python
import alphashape
alpha = alphashape.alphashape(points_xy, alpha=某值)
A_k = alpha.area
P_k = alpha.length
```

#### 有效性

珠子数 < `min_points` → `valid = False`

---

## Module 3：A1 等周比 (`circularity.py`)

```python
def compute_circularity(slice_data, N_cyl):
    # 逐切片: Q_k = 4π A_k / P_k²
    # 柱内平均: Q_bar_j = mean(Q_valid)
    # 系综平均: Q_mean = mean(Q_bar_all)
    return Q_mean, Q_std, Q_matrix
```

---

## Module 4：B1 质心 MSD (`straightness.py`)

```python
def compute_straightness(slice_data, N_cyl, Lz, n_slices):
    # 相邻质心位移: d_k = ||c_{k+1} - c_k||
    # MSD_j = mean(d_k²)
    # 扣除倾斜: 线性回归 c_fit(z), 用残差重算
    # 归一化: T_j = MSD_j / R0_j²
    return T_mean, T_std, T_mean_corr, T_std_corr
```

---

## Module 5：可视化 (`visualize.py`)

### 5.1 聚类检查图

- A 珠子 xy 散点图，按 label 着色

### 5.2 四面板诊断图

| 位置 | 内容 |
|------|------|
| 左上 | 截面点集 + ConvexHull 边界 + 等面积拟合圆 |
| 右上 | Q_k 沿 z 的曲线（几根典型柱子） |
| 左下 | 质心轨迹 c_k 在 xy 平面的折线图 |
| 右下 | Q 和 T 的柱间直方图 / 箱线图 |

---

## Module 6：批量处理 (`batch.py`)

```python
def batch_process(directory, eps, min_samples=10, n_slices=30,
                  min_points=10, save_plots=False, output_csv='results.csv'):
    """
    扫描目录下所有 particles.*.xml，逐帧计算 A1 和 B1，写入 CSV。
    """
    files = find_xml_files(directory)
    results = []

    for filepath in files:
        step = parse_step_from_filename(filepath)
        pos_A, box = read_particles_xml(filepath)
        labels, N_cyl = label_cylinders(pos_A, eps, min_samples)
        slice_data = extract_slice_data(pos_A, labels, box[2], n_slices)
        Q_mean, Q_std, _ = compute_circularity(slice_data, N_cyl)
        T_mean, T_std, T_corr, T_std_corr = compute_straightness(
            slice_data, N_cyl, box[2], n_slices)

        results.append({
            'step': step, 'file': filepath, 'N_cyl': N_cyl,
            'Q_mean': Q_mean, 'Q_std': Q_std,
            'T_mean': T_mean, 'T_std': T_std,
            'T_mean_corr': T_corr, 'T_std_corr': T_std_corr,
        })

        if save_plots:
            plot_diagnostics(..., save_path=f'diag_{step}.png')

    write_csv(results, output_csv)
    return results
```

### CSV 输出格式

```
step,file,N_cyl,Q_mean,Q_std,T_mean,T_std,T_mean_corr,T_std_corr
0,particles.00000.xml,12,0.9231,0.0345,0.001234,0.000456,0.000891,0.000312
1000,particles.01000.xml,12,0.9387,0.0298,...
```

---

## 入口 (`main.py`)

当前 `main.py` 是一个直接跑单帧的脚本，顶部用 `mode` 开关选择分析管线。两种模式在 `n_cyl`、`data` 上格式一致，下游共用。

```python
mode = 'density'    # 'particle' 或 'density'
n_slices = 3
Lz = box[2]

if mode == 'particle':
    labels, n_cyl = label_cylinders(pos_A, eps=1.0, min_samples=45)
    method, alpha = 'alpha', 0.5
    data = extract_slice_data(pos_A, labels, Lz, n_slices, min_points=25,
                              method=method, alpha=alpha)

elif mode == 'density':
    dx, sigma, threshold = 0.5, 1.0, 0.3
    rho, _ = particles_to_density(pos_A, box, dx=dx, sigma=sigma)
    label_map, n_cyl = label_cylinders_density(rho, threshold=threshold)
    labels = particle_labels_from_map(pos_A, box, dx, label_map)  # 给可视化用
    method, alpha = 'convex', 0.5   # 仅用于 visualize 演示面板兜底
    data = extract_slice_data_density(rho, label_map, box, n_slices,
                                      dx=dx, threshold=threshold)

# 下游两种模式完全共用
circ = compute_circularity(data)
strt = compute_straightness(data, Lz, n_slices)
plot_cluster_check(pos_A, labels, save_path=f'cluster_check_{mode}.png')
plot_diagnostics(data, circ, strt, pos_A, labels, Lz, n_slices,
                 method=method, alpha=alpha,
                 save_path=f'diagnostics_{mode}.png')
```

### 两种模式的差别

同一样本 210 根柱，典型结果：

| 模式 | ⟨Q⟩ | R₀ | ⟨MSD⟩ |
|------|------|------|--------|
| particle (alpha) | ~ 0.86 | ~ 2.3 | ~ 0.5 |
| density (iso=0.5) | ~ 0.94 | ~ 1.4 | ~ 0.04 |
| density (iso=0.3) | 介于两者之间 | 介于两者之间 | 介于两者之间 |

- 粒子法的 alpha shape 一直画到最外层粒子；密度法的等值线是“半高/某高度”等值面，天生更圆、更瘦
- 降 `threshold` 会让密度法的 R₀ 接近粒子法
- 如果关心体积分数一致性，可用 `threshold` 反推使 `{rho > threshold}` 体积占比 ≈ f（暂未在代码中提供，手动二分即可）

---

## 通用注意事项

1. **DBSCAN eps 选取**（粒子法）：大于柱内珠子间距（~ 0.5–1.0 r_c），小于相邻柱中心距（~ L₀）。先用聚类检查图确认
2. **ConvexHull vs Alpha Shape**（粒子法）：先用 ConvexHull 跑通，Q 系统性偏高时切换 alpha shape
3. **密度场 dx 与 σ**：常用 `dx ≤ σ`，典型 `dx=0.5, sigma=1.0`；σ 太小会放大离散噪声，σ 太大切片边界糊
4. **密度场 threshold**：作用在 `rho / rho.max()` 上，默认 0.5 是“半高”等值线；降阈值 R₀ 更大、更接近粒子法
5. **切片厚度 dz**：太薄珠子太少 ConvexHull 退化，太厚 z 方向信息被平均掉，建议 dz ≈ 1–2 r_c
6. **空切片**：珠子数 < min_points 标记 invalid，跳过
7. **倾斜扣除**：线性回归扣除柱子整体倾斜，报告扣除前后两个版本的 MSD
8. **三角形限域分区**：后续可按柱到边界距离分内层/外层分别统计
9. **时间平均**：批量模式跑完后，对平衡帧取均值降低噪声
10. **周期性**：两种管线目前都**不做周期 wrap**，穿越 xy 边界的柱会被切成两根
11. **结果对比**：密度场模式的 R₀ 与粒子法 R₀ 不直接可比（定义阈值不同），但同模式内跨样本 / 跨参数对比是一致的