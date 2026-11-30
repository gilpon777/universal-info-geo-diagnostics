"""主系列の色軌跡（副作用のない共通モジュール）。

値は dr4_m1m2_table.py の LOCUS_G / LOCUS_C をそのまま移したもの。
生成表のモジュールは import 時に計算全体が走るため、色だけを使う
監査コードは本モジュールから読む（ChatGPT 第29回の依存関係の指摘）。
"""
import numpy as np

LOCUS_G = np.array([0.2, 2.0, 3.0, 4.0, 4.8, 5.35, 6.0, 7.0, 8.4])
LOCUS_C = np.array([0.02, 0.28, 0.45, 0.62, 0.74, 0.85, 0.97, 1.18, 1.50])


def ms_colour(mg):
    return float(np.interp(mg, LOCUS_G, LOCUS_C))
