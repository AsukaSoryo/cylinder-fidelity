"""Module 1: DBSCAN 柱识别。"""
import numpy as np
from sklearn.cluster import DBSCAN


def label_cylinders(pos_A, eps, min_samples=10):
    """
    输入:
        pos_A: (N, 3) A 珠子的 xyz 坐标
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
