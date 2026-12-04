# -*- coding: utf-8 -*-
"""
保留率指标的可复用内核（品质 Q(r) 的一阶 Arrhenius 积分 + 玻璃化保护）
=====================================================================
`code/quality.py` 里有一份**等价的内联实现**（那份脚本是一次性后处理，整段写在模块
顶层、不便 import）。本模块把其中三个**纯函数**抽出来供其他脚本复用
（`code/optimize_constrained.py` 的约束优化要用它们对每个候选温度程序算 Q̄）。

物理模型（与 `reports/QUALITY.md` §1 完全一致，改动必须同步）
    k(T,C) = k_ref · exp[ −(Ea/R)·(1/T − 1/T_ref) ] · g(C)
    Q(r)   = exp[ −∫₀^{t_dry} k(T(r,t), C(r,t)) dt ]
    Q̄      = ∫ Q·r dr / ∫ r dr            （圆柱横截面积平均）
    g(C)   = g_gl + (1−g_gl)/(1+exp[−(C−C_g)/w])   （玻璃态保护因子，前期工作的状态图）

单位约定（易错，见 QUALITY.md §1 注）：`k_ref` 的单位是 **1/h**，积分时间必须换算成
小时；`T_ref` 用 **K**。
"""
from __future__ import annotations

import numpy as np

R_GAS = 8.314
T_REF = 323.15           # 参考温度 50 °C（题目恒温段）
C_G = 0.32               # 玻璃化转变含水率（前期工作的 Gordon–Taylor 状态图）
G_GL = 0.20              # 玻璃态降解速率相对橡胶态的倍率（1 = 无保护）
W_GL = 0.05              # 玻璃化过渡的含水率宽度

# Ea 锚点（kJ/mol）：(值, 标签) —— 出处见 reports/QUALITY.md §1 的 DOI 表
EA_ANCHORS = [
    (31.90, '当归 31.9'),
    (46.64, '西洋参 46.6'),
    (54.30, '枸杞 54.3'),
    (66.60, '类胡萝卜素 66.6'),
    (79.50, '类胡萝卜素 79.5'),
]


def glass_factor(C, g_gl=G_GL, cg=C_G, width=W_GL):
    """玻璃化保护因子 g(C)：含水率高（橡胶态）→ 1；含水率低（玻璃态）→ g_gl。"""
    z = np.clip((C - cg) / width, -60.0, 60.0)
    return g_gl + (1.0 - g_gl) / (1.0 + np.exp(-z))


def quality_field(ts, T_C, C, t_dry, Ea, k_ref, glass=False, g_gl=G_GL):
    """返回 (Q[t,r], lnQ[t,r])，时间轴只积到 t_dry（步内线性插值到穿越点）。

    ts  : (nt,) 录制时刻 [s]       T_C : (nt, nr) 温度 [°C]      C : (nt, nr) 干基含水率
    """
    ts = np.asarray(ts, float)
    T_C = np.asarray(T_C, float)
    C = np.asarray(C, float)
    nt = len(ts)
    i = int(np.searchsorted(ts, t_dry))
    if 0 < i < nt:
        f = (t_dry - ts[i - 1]) / (ts[i] - ts[i - 1])
        Te = ((1 - f) * T_C[i - 1] + f * T_C[i])[None, :]
        Ce = ((1 - f) * C[i - 1] + f * C[i])[None, :]
        T_C = np.vstack([T_C[:i], Te])
        Cc = np.vstack([C[:i], Ce])
        tss = np.concatenate([ts[:i], [t_dry]])
    else:
        T_C, Cc, tss = T_C[:max(i, 1)], C[:max(i, 1)], ts[:max(i, 1)]
    k = k_ref * np.exp(-(Ea * 1000.0 / R_GAS) * (1.0 / (T_C + 273.15) - 1.0 / T_REF))
    if glass:
        k = k * glass_factor(Cc, g_gl=g_gl)
    dt_h = np.diff(tss) / 3600.0          # k_ref 单位 1/h → 时间必须换 h
    dk = 0.5 * (k[1:] + k[:-1]) * dt_h[:, None]
    csum = np.vstack([np.zeros((1, k.shape[1])), np.cumsum(dk, axis=0)])
    return np.exp(-csum), csum


def volavg(Q, r):
    """圆柱横截面积平均：∫Q·r dr / ∫r dr（梯形）"""
    return float(np.trapezoid(Q * r, r) / np.trapezoid(r, r))


def retention(ts, T_C, C, r, t_dry, Ea, k_ref, glass=True, g_gl=G_GL):
    """便捷封装：返回标量指标字典（Q̄ 体积平均、Q 中心、Q 表面、最差节点）。"""
    Q, _ = quality_field(ts, T_C, C, t_dry, Ea, k_ref, glass=glass, g_gl=g_gl)
    qe = Q[-1]
    return {'Qbar': volavg(qe, r), 'Qcen': float(qe[0]), 'Qsurf': float(qe[-1]),
            'Qmin': float(qe.min())}
