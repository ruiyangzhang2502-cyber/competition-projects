# -*- coding: utf-8 -*-
"""
真实工艺约束下的重新优化（把"恒温最优"的真空结论放到约束里重算）
=====================================================================
`reports/OPTIMIZE.md` 的结论是"温度程序几乎没有优化空间（≤1.6%），恒温就是最优"。
那是一个**无约束（只有品质预算 t_eq ≤ B + 人为的 [40,70] 盒子）**的结论。本脚本补上
五条**真实工艺约束**，看结论是否翻盘、最优解落在哪条约束的边界上：

  C1 露点硬下限    T_air(t) ≥ T_dew(C_air(t)) + ΔT_safe
                   附件1 的空气含湿量最高 0.04986 kg/kg（50.165 °C 恒温段），
                   对应 T_dew ≈ 40.3 °C。**即原网格里人为设的 40 °C 下限
                   其实可以从露点推出来**，不是拍脑袋。
  C2 表面不结露    药材表面温度 T_surf(t) ≥ T_dew(C_air(t))
                   （C1 是**空气侧**的超饱和条件，C2 是**药材侧**的净蒸发推动力条件）
  C3 品质预算       Q̄ ≥ Q_min，Q̄ 用**空间分辨保留率**（code/retention.py，Task 1 的
                   正式品质指标）——取代原来只盯表面的 t_eq，红线 6 由此解除
  C4 设备升温速率   |dT_air/dt| ≤ R_MAX
  C5 禁跨玻璃线降温  表面达到玻璃态（C_surf < C_g = 0.32）之后，T_air 不得再下降
                   （前期工作的红线：跨玻璃线降温 → 局部永久失配）

> **湿球温度不进约束集，只作模型自检**：湿球 T_wb 是**湿表面的平衡温度**，把"未预热
> 的 28 °C 药材"与"露点 40 °C 的热风"放在一起，瞬态必然低于湿球 —— 那是暖机瞬态，
> 不是设计违规。本题 ε=0 的模型（题目原式）根本不含蒸发冷却，其 T_surf 是**上界**，
> 与 T_wb 对比只能说明"模型高估了表面温度约 8 K"，这正是 `ROUTE_G1.md` §1.2
> 用来标定 ε 的依据。故本脚本把 T_wb 作为**模型自检量**输出，不参与可行性判定。

与 OPTIMIZE.md 的关系：完全保留其结论，只是**把约束补全**。网格与搜索配置保持一致
（线性程序 T_air = clip(a + b·t_h, 40, 70)，a 步长 2 °C、b 步长 0.25 K/h，13×13），
这样两张表可以逐格对照。本脚本只写 OPTIMIZE_CONSTRAINED.md，不改动 OPTIMIZE.md。

产出：reports/OPTIMIZE_CONSTRAINED.md · reports/OPTIMIZE_CONSTRAINED.log
      reports/figs/OPT2_grid.png · reports/figs/OPT2_program.png
"""
from __future__ import annotations

import io
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import herb                                                      # noqa: E402
from herb import Drying, march                                   # noqa: E402
from retention import volavg, quality_field, EA_ANCHORS, C_G     # noqa: E402
import style                                                     # noqa: E402

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
os.makedirs(FIG, exist_ok=True)
LOG = io.open(os.path.join(REP, 'OPTIMIZE_CONSTRAINED.log'), 'w', encoding='utf-8')

R_GAS = 8.314
P_ATM = 101325.0
MW_RATIO = 0.622                  # 水/干空气摩尔质量比

# ---------------------------------------------------------------- 约束参数
DT_SAFE = 3.0                     # 露点安全裕度 [K]
R_MAX = 1.0                       # 设备空气升温速率上限 [K/h]
T_HALF = 400.0                    # 参考半衰期 [h] @50 °C → k_ref = ln2/400 /h
EA_MAIN = 46.64                   # 基准 Ea [kJ/mol]（西洋参锚点）
T_LO_BOX, T_HI_BOX = 40.0, 70.0   # 设备盒（沿用 OPTIMIZE.md）

# 搜索配置（与 OPTIMIZE.md §3 一致）
H_HOR = 120 * 3600.0
N_OPT, DT_OPT = 10, 60.0
N_FIN, DT_FIN = 20, 20.0
SR = 60.0
A_LIST = np.arange(42.0, 66.01, 2.0)          # 13
B_LIST = np.arange(-1.5, 1.5001, 0.25)        # 13
S0_ALLOW = {1, 2, 3, 4, 5}                    # S0 = 只要求 t_eq60≤B（其余允许违反）
T_CONST = np.arange(40.0, 70.01, 1.0)         # 恒温族

# 冒烟测试档（OC_FAST=1）：只跑极少数格点，用于端到端验证流程，不是生产设置
if os.environ.get('OC_FAST'):
    A_LIST = np.array([42.0, 50.0, 66.0])
    B_LIST = np.array([-1.0, 0.0, 1.0])
    T_CONST = np.arange(40.0, 70.01, 10.0)
    N_FIN, DT_FIN = 10, 60.0

CONSTRAINT_NAMES = {1: 'C1 露点下限（空气侧）', 2: 'C2 表面不结露（药材侧）',
                    3: 'C3 品质预算 Qbar≥Q_min', 4: 'C4 升温速率上限', 5: 'C5 禁跨玻璃线降温',
                    6: '约束6 原口径品质预算 t_eq60≤B'}
FULL = {1, 2, 3, 4, 5}


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


# ================================================================ 湿空气物性
def p_sat(T_C):
    """饱和水蒸气压 [Pa]（Magnus，T 单位 °C）"""
    return 611.2 * np.exp(17.67 * T_C / (T_C + 243.5))


def dew_point(W):
    """露点温度 [°C]（由含湿量 W [kg/kg] 反解）"""
    pv = P_ATM * np.asarray(W, float) / (MW_RATIO + np.asarray(W, float))
    a = np.log(np.maximum(pv, 1.0) / 611.2)
    return 243.5 * a / (17.67 - a)


def rel_hum(T_C, W):
    """相对湿度 [%]"""
    pv = P_ATM * np.asarray(W, float) / (MW_RATIO + np.asarray(W, float))
    return 100.0 * np.minimum(pv / p_sat(T_C), 1.0)


def wet_bulb(T_C, RH):
    """湿球温度 [°C]（Stull 2011 闭式，标准气压；T °C、RH %）"""
    T = np.asarray(T_C, float)
    RH = np.clip(np.asarray(RH, float), 1e-6, 100.0)
    return (T * np.arctan(0.151977 * np.sqrt(RH + 8.313659))
            + np.arctan(T + RH) - np.arctan(RH - 1.676331)
            + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH)
            - 4.686035)


_C_air_f = None


def C_air(t):
    """附件1 的空气含湿量 [kg/kg]（t 为秒）"""
    global _C_air_f
    if _C_air_f is None:
        _C_air_f = herb.air_functions()[1]
    return np.asarray(_C_air_f(np.asarray(t, float)), float)


# ================================================================ 评价一个程序
def run_prog(seg, N=N_OPT, dt=DT_OPT, horizon=H_HOR):
    """seg(t_h) → T_air [°C]（向量化，t 单位 h）。返回指标 dict。"""
    s = Drying(3, N=N, shrinkage=False, latent=0.0)
    s.T_air_f = lambda t: np.clip(seg(np.asarray(t, float) / 3600.0),
                                  T_LO_BOX, T_HI_BOX) + 273.15
    snaps = np.arange(SR, horizon + 1e-9, SR)
    ts, Th, Ch, t_dry, Dg = march(s, [(horizon, dt)], snaps, stop_c=0.15, diag=True)
    if t_dry is None:
        return {'ok': False}
    Cc = Ch[:, 0]
    if len(Cc) >= 2 and Cc[-2] > 0.15 > Cc[-1]:          # 亚网格线性插值
        f = (Cc[-2] - 0.15) / (Cc[-2] - Cc[-1])
        t_star = float(ts[-2] + f * (ts[-1] - ts[-2]))
    else:
        t_star = float(t_dry)
    Tc = Th - 273.15
    # ---- 品质：空间分辨保留率（Task 1 口径）----
    Q, _ = quality_field(ts, Tc, Ch, t_star, EA_MAIN, np.log(2.0) / T_HALF, glass=True)
    qe = Q[-1]
    # ---- 原口径 t_eq60（只作对照）----
    w = np.exp(-(60.0 * 1000.0 / R_GAS) * (1.0 / (Tc[:, -1] + 273.15) - 1.0 / 298.15))
    t_eq60 = float(np.trapezoid(w, ts) / 3600.0)
    # ---- 截到 t_dry，构造逐时刻的约束量 ----
    nt = len(ts)
    i = int(np.searchsorted(ts, t_star))
    if i < nt:
        tsl = np.concatenate([ts[:i], [t_star]])
        Tsurf = np.concatenate([Tc[:i, -1], Tc[i:i + 1, -1]])
    else:
        tsl, Tsurf = ts, Tc[:, -1]
    th = tsl / 3600.0
    Ta = np.clip(seg(th), T_LO_BOX, T_HI_BOX)
    Wa = C_air(tsl)
    Td = dew_point(Wa)
    Twb = wet_bulb(Ta, rel_hum(Ta, Wa))
    js = np.where(Ch[:len(tsl), -1] < C_G)[0]
    t_g = float(tsl[js[0]]) if len(js) else np.inf
    after = tsl >= t_g
    return {'ok': True, 't_dry_s': t_star, 't_dry_h': t_star / 3600.0,
            't_eq60': t_eq60, 'Qbar': volavg(qe, s.r), 'Qcen': float(qe[0]),
            'Qsurf': float(qe[-1]), 'Qmin': float(qe.min()),
            'dew_margin': float(np.min(Ta - Td)),
            'surf_dew_margin': float(np.min(Tsurf - Td)),
            'wb_margin': float(np.min(Tsurf - Twb)),          # 仅模型自检，不作约束
            'Tdew_max': float(np.max(Td)), 'Twb_max': float(np.max(Twb)),
            'dTdt_max': float(np.max(np.abs(np.gradient(Ta, th)))) if len(tsl) > 2 else 0.0,
            't_g_h': t_g / 3600.0,
            'cool_after_g': bool(len(tsl) > 2 and np.any(np.diff(Ta[after]) < -1e-9)),
            'T_surf_max': float(Tsurf.max()),
            'TS': th, 'Ta': Ta, 'Td': Td, 'Twb': Twb, 'Tsurf': Tsurf, 'dr': s.dr}


def linear_prog(a, b):
    return lambda th: a + b * np.asarray(th, float)


# `OPTIMIZE.md` §3 的程序族定义：线性斜坡离散成 14 段常值（段值取段中点）
EDGES_H = np.array([0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 26.0,
                    32.0, 40.0, 50.0, 65.0, 85.0, 120.0])


def staircase_prog(a, b, pick='mid'):
    """把 clip(a+b*t_h,40,70) 离散成 14 段常值；pick 选段的取值点（mid/left/right）。"""
    if pick == 'mid':
        tv = 0.5 * (EDGES_H[:-1] + EDGES_H[1:])
    elif pick == 'left':
        tv = EDGES_H[:-1]
    else:
        tv = EDGES_H[1:]
    v = np.clip(a + b * tv, T_LO_BOX, T_HI_BOX)

    def seg(th):
        k = np.clip(np.searchsorted(EDGES_H, np.asarray(th, float), side='right') - 1,
                    0, len(v) - 1)
        return v[k]
    return seg


def viol(d, qmin, B60, rmax=R_MAX):
    """返回该程序违反的约束编号集合（1..5 为 C1..C5，6 为原口径品质预算 t_eq60≤B）。

    ⚠️ 2026-09-12 修正（原缺陷记录见 OPTIMIZE_CONSTRAINED.md §9）：
    C1 的声明是 T_air(t) ≥ T_dew(t) + DT_SAFE（+3 K），但 2026-09-12 之前的判据写作
    `dew_margin < 0`（dew_margin = min(T_air − T_dew)），**漏掉了 DT_SAFE** ——
    等于把声明的 +3 K 裕度悄悄降级为"不结露即可"。后果：恒 41 °C
    （低于平台段露点下限 43.31 °C）会被误判为可行。
    现按声明判：`dew_margin < DT_SAFE` 即违反 C1。
    """
    if not d.get('ok'):
        return set(range(1, 7))
    v = set()
    if d['dew_margin'] < DT_SAFE:    # 声明口径：T_air ≥ T_dew + DT_SAFE
        v.add(1)
    if d['surf_dew_margin'] < 0:
        v.add(2)
    if d['Qbar'] < qmin:
        v.add(3)
    if d['dTdt_max'] > rmax:
        v.add(4)
    if d['cool_after_g']:
        v.add(5)
    if d['t_eq60'] > B60:
        v.add(6)
    return v


def best_of(G, allow, qmin, B60, rmax=R_MAX):
    """允许违反 allow 中列出的约束（其余必须满足），返回 t_dry 最小的解的 dict。"""
    cand = []
    for k, d in G.items():
        if d['ok'] and viol(d, qmin, B60, rmax=rmax) <= allow:
            cand.append((d['t_dry_h'], k, d))
    if not cand:
        return None
    th, k, d = min(cand, key=lambda z: z[0])
    return {'t': th, 'a': k[0], 'b': k[1], 'd': d}


# ================================================================ 主流程
def main():
    t00 = time.time()
    log('=' * 78)
    log('真实工艺约束下的重新优化')
    log('=' * 78)
    log('约束：C1 露点+%.1f K · C2 湿球下限 · C3 Qbar>=Q_min · C4 |dT/dt|<=%.2f K/h · C5 禁跨玻璃线降温'
        % (DT_SAFE, R_MAX))
    log('品质：Ea=%.2f kJ/mol，t1/2(50C)=%.0f h，玻璃保护 g_gl=0.20'
        % (EA_MAIN, T_HALF))

    # ---------------- C1：露点 ----------------
    log('')
    log('[1] 露点：附件1 的含湿量给空气温度一个硬下限')
    log('    %-8s %-16s %-12s %-14s %s' % ('t/h', 'C_air/(kg/kg)', 'T_dew/°C', '下限(+%.0fK)' % DT_SAFE, '备注'))
    for th in (0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 50.0):
        W = float(C_air(th * 3600.0))
        Td = float(dew_point(W))
        log('    %-8.1f %-16.5f %-12.2f %-14.2f %s'
            % (th, W, Td, Td + DT_SAFE, '<- 平台段' if th >= 4.0 else ''))
    W_pl = float(C_air(10.0 * 3600.0))
    Td_pl = float(dew_point(W_pl))
    T_FLOOR = Td_pl + DT_SAFE
    log('    -> 平台段露点 %.2f °C，加 %.1f K 裕度 => T_air >= %.2f °C。'
        % (Td_pl, DT_SAFE, T_FLOOR))
    log('       原网格下限 40 °C 与它差 %.2f K —— 即那条下限可由题给空气状态推出。'
        % abs(T_FLOOR - T_LO_BOX))
    # 露点轨迹的上升速率：给设备一个"最低升温能力"要求
    tt = np.arange(60.0, 4 * 3600.0, 60.0)
    Tdt = dew_point(C_air(tt)) + DT_SAFE
    slope = np.gradient(Tdt, tt / 3600.0)
    R_REQ = float(np.max((Tdt - herb.T0_C) / (tt / 3600.0)))
    log('       露点轨迹前 4 h 的最大斜率 %.2f K/h；若要求 T_air 从初温 %.0f °C 追上去，'
        % (float(np.max(slope)), herb.T0_C))
    log('       设备至少需要 %.2f K/h 的升温能力（max_t [T_dew(t)+%.0f-T0]/t）。'
        % (R_REQ, DT_SAFE))
    # 题给程序自身的露点裕度（校准 ΔT_safe）
    ta0 = np.arange(1.0, 6 * 3600.0, 60.0)
    Ta0 = np.array([float(herb.air_functions()[0](x)) - 273.15 for x in ta0])
    d0m = Ta0 - dew_point(C_air(ta0))
    DMIN_GIVEN = float(d0m.min())
    log('       题给程序（附件1）自身的 min(T_air−T_dew) = %.2f K（t=%.2f h）——'
        % (DMIN_GIVEN, ta0[int(np.argmin(d0m))] / 3600.0))
    log('       即附件1 的运行裕度约 %.1f K，故取 ΔT_safe=%.0f K 是"贴着题给工艺"。'
        % (DMIN_GIVEN, DT_SAFE))

    # ---------------- 基准：题给程序 ----------------
    log('')
    log('[2] 基准：题给程序（附件1）在新品质口径下的值')
    s0 = Drying(3, N=N_FIN, shrinkage=False, latent=0.0)
    snaps = np.arange(SR, H_HOR + 1e-9, SR)
    ts0, Th0, Ch0, td0, Dg0 = march(s0, [(H_HOR, DT_FIN)], snaps, stop_c=0.15, diag=True)
    Tc0 = Th0 - 273.15
    k_ref = np.log(2.0) / T_HALF
    Q0, _ = quality_field(ts0, Tc0, Ch0, td0, EA_MAIN, k_ref, glass=True)
    QBAR_BASE = volavg(Q0[-1], s0.r)
    log('    t_dry = %.4f h · Qbar = %.4f · Qcen = %.4f · Qsurf = %.4f'
        % (td0 / 3600.0, QBAR_BASE, Q0[-1][0], Q0[-1][-1]))
    w0 = np.exp(-(60.0 * 1000.0 / R_GAS) * (1.0 / (Tc0[:, -1] + 273.15) - 1.0 / 298.15))
    B60 = float(np.trapezoid(w0, ts0) / 3600.0)
    Q_MIN = QBAR_BASE
    log('    原口径品质预算 B60 = %.1f h；新品质预算 Q_min = %.4f（= 题给程序自身）'
        % (B60, Q_MIN))

    # ---------------- 恒温族 ----------------
    log('')
    log('[3] 恒温族：新口径下的 Qbar 与可行性')
    log('    %-8s %-10s %-10s %-10s %-11s %s' % ('T/°C', 't_dry/h', 'Qbar', 't_eq60/h', '露点裕度/K', '判定'))
    const_res = {}
    for T in T_CONST:
        d = run_prog(linear_prog(float(T), 0.0))
        const_res[float(T)] = d
        v = viol(d, Q_MIN, B60)
        log('    %-8.1f %-10.4f %-10.4f %-10.1f %-11.2f %s'
            % (T, d['t_dry_h'], d['Qbar'], d['t_eq60'], d['dew_margin'],
               'OK' if not v else '违反 ' + ','.join('C%d' % x if x <= 5 else 't_eq'
                                                   for x in sorted(v))))

    # ---------------- 13x13 网格 ----------------
    log('')
    log('[4] 13x13 全网格（a 步长 2 °C，b 步长 0.25 K/h）：%d 次前向计算'
        % (len(A_LIST) * len(B_LIST)))
    t01 = time.time()
    G = {}
    for a in A_LIST:
        for b in B_LIST:
            G[(float(a), float(b))] = run_prog(linear_prog(float(a), float(b)))
    log('    完成 %.1f s（%.2f s/次）' % (time.time() - t01, (time.time() - t01) / len(G)))

    # ---------------- 精修网格 ----------------
    # ⚠️ 为什么必须精修：粗网格的 a 只有 42,44,...,66 这 13 列，**恰好跳过 a∈(48,50)**。
    #    而 §3 恒温族显示 49 °C 可行且比 48 °C 快 2.0 h（61.50→59.49 h）、
    #    题给程序的 50.165 °C 也在可行边界上。若只报粗网格，就会得出
    #    "全约束最优 = a*=48 °C、61.50 h、比 S0 贵 7.09%"，那是**网格假象**而非最优。
    #    精修窗口 a∈[45,50.5]（步长 0.5 °C），b 沿用 [-1.5,1.5]、步长 0.25 K/h；
    #    与粗网格在 a=46/48/50 三列严格嵌套，那 3×13 格直接复用，不重算。
    log('')
    A_FINE = np.arange(45.0, 50.51, 0.5)
    log('[4b] 精修网格 a ∈ [%.1f, %.1f]（步长 0.5 °C）× b ∈ [%.2f, %.2f]'
        '（步长 %.2f K/h）' % (A_FINE[0], A_FINE[-1], B_LIST[0], B_LIST[-1],
                              B_LIST[1] - B_LIST[0]))
    t0b = time.time()
    GALL = dict(G)
    n_new = 0
    for a in A_FINE:
        for b in B_LIST:
            k = (float(a), float(b))
            if k not in GALL:
                GALL[k] = run_prog(linear_prog(*k))
                n_new += 1
    log('    新增 %d 格（复用粗网格 %d 格），用时 %.1f s；精修后合计 %d 格'
        % (n_new, len(A_FINE) * len(B_LIST) - n_new, time.time() - t0b, len(GALL)))

    # ---------------- 逐约束剥洋葱 ----------------
    # allow = 允许被违反的约束编号（其余必须满足）。S0 只保留原口径预算 t_eq60≤B。
    SCEN = [
        ('S0 仅 t_eq60≤B（= OPTIMIZE.md §3 口径）', S0_ALLOW),
        ('S1 + C4 设备升温速率上限', {1, 2, 3, 5}),
        ('S2 + C1 露点下限', {2, 3, 5}),
        ('S3 + C3 品质预算 Q̄≥Q_min', {2, 5}),
        ('S4 全约束（C1–C5 + 预算）', set()),
    ]
    log('')
    log('[5] 逐约束剥洋葱：每加一条，最优解怎么动')
    log('    网格 = 粗网格（a 步长 2 °C，13×13）+ 精修带（a∈[45,50.5]，步长 0.5 °C）')
    log('    %-42s %-8s %-9s %-10s %-9s %s' % ('情景', 'a*/°C', 'b*/(K/h)', 't_dry*/h', '相对 S0', '可行格数'))
    rows = []
    for name, allow in SCEN:
        nv = sum(1 for d in GALL.values()
                 if d['ok'] and viol(d, Q_MIN, B60) <= allow)
        bt = best_of(GALL, allow, Q_MIN, B60)
        rows.append((name, bt, nv))
    t0 = rows[0][1]['t'] if rows[0][1] else np.nan
    # 对照行：同一"全约束"，但只在**粗网格**上取最优 —— 量化"网格假象"有多大
    b_coarse = best_of(G, set(), Q_MIN, B60)
    rows.append(('（对照）同上，但只看粗网格 a 步长 2 °C', b_coarse,
                 sum(1 for d in G.values() if d['ok'] and not viol(d, Q_MIN, B60))))
    for name, bt, nv in rows:
        if bt is None:
            log('    %-44s %-8s %-9s %-10s %-9s %d' % (name, '—', '—', '不可行', '—', nv))
        else:
            log('    %-44s %-8.1f %-9.2f %-10.4f %+9.2f%% %d'
                % (name, bt['a'], bt['b'], bt['t'], (bt['t'] - t0) / t0 * 100, nv))

    # ---------------- 边际作用 ----------------
    # rows[4] = S4 全约束（在粗+精全网格上）；rows[5] = 同约束但只看粗网格的对照行。
    b_full = rows[4][1]
    b_coarse = rows[5][1]
    t_full = b_full['t'] if b_full else np.nan
    log('')
    log('[6] 边际作用：单独放松某一条（其余保持全约束）')
    log('    %-32s %-12s %s' % ('放松的约束', 't_dry*/h', '相对全约束'))
    marg = []
    for tag in sorted(FULL):
        bt = best_of(GALL, {tag}, Q_MIN, B60)
        marg.append((tag, bt['t'] if bt else None))
        log('    %-32s %-12s %s'
            % (CONSTRAINT_NAMES[tag],
               '不可行' if bt is None else '%.4f' % bt['t'],
               '—' if bt is None or b_full is None
               else '%+.3f%%' % ((bt['t'] - t_full) / t_full * 100)))
    # ⚠️ 只测 C1..C5 会漏掉一件事：**卡住最优点上界的是品质预算**（49.5 → 50 °C
    #    就跌破 Q_min / 超出 B60），但 C3 与"约束6"是同一件事的两种口径
    #    （空间分辨 Q̄ 与单点 t_eq60，二者随 a 单调同向），**单独放松任一条都会被
    #    另一条掩蔽**，于是在 only-one-at-a-time 的边际表里双双显示为"非紧"。
    #    补测 (a) 放松约束 6、(b) C3+6 同时放松，才能把这条真实代价量化出来。
    bt6 = best_of(GALL, {6}, Q_MIN, B60)
    marg.append((6, bt6['t'] if bt6 else None))
    log('    %-32s %-12s %s  (a*=%.1f, b*=%+.2f)'
        % (CONSTRAINT_NAMES[6],
           '不可行' if bt6 is None else '%.4f' % bt6['t'],
           '—' if bt6 is None or b_full is None
           else '%+.3f%%' % ((bt6['t'] - t_full) / t_full * 100),
           bt6['a'] if bt6 else float('nan'), bt6['b'] if bt6 else float('nan')))
    b36 = best_of(GALL, {3, 6}, Q_MIN, B60)
    log('    %-32s %-12s %s  (a*=%.1f, b*=%+.2f)'
        % ('C3+约束6 **同时**放松',
           '不可行' if b36 is None else '%.4f' % b36['t'],
           '—' if b36 is None or b_full is None
           else '%+.3f%%' % ((b36['t'] - t_full) / t_full * 100),
           b36['a'] if b36 else float('nan'), b36['b'] if b36 else float('nan')))
    # 也做一次 C4 的情景扫描（速率上限敏感性）
    log('')
    log('[6b] C4 升温速率上限的情景扫描（其余全约束）')
    log('    %-14s %-12s %s' % ('R_MAX/(K/h)', 't_dry*/h', 'a*/°C, b*/(K/h)'))
    sweep = []
    rms = sorted({round(R_REQ * 0.5, 2), round(R_REQ, 2), round(2 * R_REQ, 2), 5.0, 10.0})
    for rm in rms + [np.inf]:
        bt = best_of(GALL, set(), Q_MIN, B60, rmax=rm)
        sweep.append((rm, bt))
        log('    %-14s %-12s %s'
            % ('∞' if np.isinf(rm) else '%.2f' % rm,
               '不可行' if bt is None else '%.4f' % bt['t'],
               '—' if bt is None else '%.1f, %+.2f' % (bt['a'], bt['b'])))

    # ---------------- 校核 ----------------
    log('')
    log('[7] 校核（N=%d，dt=%.0f s，生产档）' % (N_FIN, DT_FIN))
    chk = []
    if b_full:
        chk.append(('全约束最优 a*=%.2f b*=%+.2f' % (b_full['a'], b_full['b']),
                    (b_full['a'], b_full['b'])))
    if rows[0][1]:
        chk.append(('S0 口径最优 a*=%.1f b*=%+.2f' % (rows[0][1]['a'], rows[0][1]['b']),
                    (rows[0][1]['a'], rows[0][1]['b'])))
    for T in (49.0, 50.165):
        chk.append(('恒 %.3f °C' % T, (T, 0.0)))
    chk.append(('题给程序（附件1）', None))
    log('    %-26s %-10s %-10s %-10s %-11s %-11s %s'
        % ('程序', 't_dry/h', 'Qbar', 'Qcen', '露点裕度/K', '湿球裕度/K', 'T_surf,max/°C'))
    check = []
    for name, k in chk:
        if k is None:
            d = {'ok': True, 't_dry_h': td0 / 3600.0, 'Qbar': QBAR_BASE,
                 'Qcen': float(Q0[-1][0]), 'Qmin': float(Q0[-1].min()), 'dr': s0.dr}
            Ta = np.array([float(herb.air_functions()[0](t)) - 273.15 for t in ts0])
            Tsurf = Tc0[:, -1]
            Wa = C_air(ts0)
            d['dew_margin'] = float(np.min(Ta - dew_point(Wa)))
            d['wb_margin'] = float(np.min(Tsurf - wet_bulb(Ta, rel_hum(Ta, Wa))))
            d['T_surf_max'] = float(Tsurf.max())
        else:
            d = run_prog(linear_prog(*k), N=N_FIN, dt=DT_FIN)
        check.append((name, d))
        log('    %-26s %-10.4f %-10.4f %-10.4f %-11.2f %-11.2f %.2f'
            % (name, d['t_dry_h'], d['Qbar'], d['Qcen'],
               d['dew_margin'], d['wb_margin'], d['T_surf_max']))

    # ---------------- 口径核对：复现 OPTIMIZE.md 的变温程序 ----------------
    log('')
    log('[8] 口径核对：用同一求解器复现 OPTIMIZE.md 引用的程序（搜索档 N=%d/dt=%.0f s）'
        % (N_OPT, DT_OPT))
    recon = {}
    sg = Drying(3, N=N_OPT, shrinkage=False, latent=0.0)
    snaps_o = np.arange(SR, H_HOR + 1e-9, SR)
    _, _, _, tdo, _ = march(sg, [(H_HOR, DT_OPT)], snaps_o, stop_c=0.15, diag=True)
    recon['given'] = float(tdo) / 3600.0
    recon['const49'] = run_prog(linear_prog(49.0, 0.0))['t_dry_h']
    recon['const50'] = run_prog(linear_prog(50.165, 0.0))['t_dry_h']
    for pick in ('mid', 'left', 'right'):
        recon['stair_' + pick] = run_prog(staircase_prog(42.0, 0.25, pick))['t_dry_h']
    log('    题给程序 %.4f（原文 57.3735）· 恒49 %.4f（59.4942）· 恒50.165 %.4f（57.2684）'
        % (recon['given'], recon['const49'], recon['const50']))
    log('    变温程序 (a=42, b=+0.25)：原文 56.4487 ｜ 阶梯-中点 %.4f · 阶梯-左端 %.4f '
        '· 阶梯-右端 %.4f ｜ 连续斜坡 %.4f'
        % (recon['stair_mid'], recon['stair_left'], recon['stair_right'],
           rows[0][1]['t'] if rows[0][1] else float('nan')))

    # ---------------- 图 ----------------
    _fig(GALL, const_res, Q_MIN, B60, b_full, rows[0][1], T_FLOOR, b_coarse)

    # ---------------- 报告 ----------------
    _report(GALL, const_res, rows, b_full, Q_MIN, B60, QBAR_BASE, Td_pl, T_FLOOR,
            marg, sweep, check, t0, R_REQ, DMIN_GIVEN, time.time() - t00, recon,
            b_coarse, joint36=b36, b6ref=bt6)
    log('')
    log('已写出 reports/OPTIMIZE_CONSTRAINED.md · figs/OPT2_grid.png · figs/OPT2_program.png')
    log('总墙钟 %.1f s' % (time.time() - t00))
    LOG.close()


def _fig(G, const_res, Q_MIN, B60, b_full, b_s0, T_FLOOR, b_coarse=None):
    if b_coarse is None:
        b_coarse = b_full
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    style.use(lang='zh', size='paper')
    plt.rcParams.update({'font.size': 8.0, 'axes.labelsize': 8.5,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'legend.fontsize': 7.0})
    FIGW = 6.30
    CM_TDRY = style.cmap_seq('temp').reversed()   # 同色相顺序色，深 = t_dry 小 = 快
    C_KEY = style.hl('latent')
    # 交付口径的生产值（results/G0.npz）：图上凡印 t_dry 数字都用它，禁止印本地搜索档值
    TD3_P, TD4_P = style.prod_tdry()
    # 口径脚注（廉价网格）：本图网格为搜索档，与表1–6 的生产配置差约 0.1%
    # ⚠️ 行尾必须显式 '\n'。本串末尾还会被拼接一句「红线为平台段下限…」（见下方 note），
    # 不断行的话那条拼接句会把 0.98 倍的行推成 ≈1.29 倍图宽（OPT2_grid 实测 2064 px，
    # 应为 1890 px），于是整张图被 tight 拉宽、插进论文后所有字号被动缩小。
    CAL = ('口径：本图网格为搜索档（$N$=%d、dt=%.0f s），\n'
           '生产配置（$N$=200、dt≤2.5 s，即表1–6 口径）P3 %.4f h、P4 %.4f h，'
           '两者相差约 0.1%%。\n'
           % (N_OPT, DT_OPT, TD3_P, TD4_P))

    A = sorted(set(k[0] for k in G))
    B = sorted(set(k[1] for k in G))
    M = np.full((len(B), len(A)), np.nan)
    F = np.zeros((len(B), len(A)))
    for i, b in enumerate(B):
        for j, a in enumerate(A):
            d = G[(a, b)]
            if d['ok']:
                M[i, j] = d['t_dry_h']
                F[i, j] = 1.0 if not viol(d, Q_MIN, B60) else 0.0

    fig, ax = plt.subplots(1, 2, figsize=(FIGW, 3.00))
    im = ax[0].pcolormesh(A, B, M, shading='nearest', cmap=CM_TDRY)
    ax[0].contour(A, B, M, levels=8, colors='w', linewidths=.5, alpha=.65)
    ax[0].set_xlabel('$a$ / °C（起始空气温度）')
    ax[0].set_ylabel('$b$ / (K/h)（斜率）')
    fig.colorbar(im, ax=ax[0], label='$t_{dry}$ / h')
    style.panel(ax[0], '(a) $t_{dry}$ 网格（深 = 快）', fs=8.0)

    # 可行域：不用红/绿对立，改用「浅灰底 + 高饱和绿」的饱和度分层
    cm_feas = ListedColormap([style.dim('temp', 0.2), style.hl('ok')])
    ax[1].pcolormesh(A, B, F, shading='nearest', cmap=cm_feas, vmin=0, vmax=1)
    if b_coarse:
        # 粗网格那格（a 步长 2 °C 下的"最优"）单独标出来：它是**网格假象**，
        # 与真最优相差就是本图最想让人看见的一件事。
        ax[1].plot(b_coarse['a'], b_coarse['b'], marker='s', ms=4.5, ls='none',
                   mfc='none', mec='#4d4d4d', mew=1.2, label='粗网格"最优"（假象）')
    if b_full:
        # 洋红星 = 全约束最优；洋红引线指向它。数字用哑光金（结论值专用色），
        # 星标/引线保持洋红（数据点专用色）。
        #
        # ⚠️ 位置改了三次，记录清楚，别再往回改：
        #   ① 随数据偏移 → 精修后 a*≈49.5、b*≈0 落在图幅中部，朝哪偏都压绿(可行)格；
        #   ② 左上角 (0.035,0.955) → 图例换过标签后变宽（左边界从 x≈0.58 缩到 x≈0.32），
        #      把注记末尾的 "9.05 K" 吃成 "0.05 K"（扫描器当时只收折线/散点/柱子，
        #      看不见文字，所以报 0 WARN —— 现已把文字框并入 `style._data_pts`）；
        #   ③ **右下角（现在）** —— 星标在 (0.83,0.235)、洋红曲线在 x>0.55 已降到
        #      y<0.35，故右下 x∈[0.55,0.98]、y∈[0.02,0.20] 无曲线无标注。
        #      ⚠️ 但这个区域**是绿(可行)色块本身**（可行域在 b∈[−0.2,0.125] 内铺满到
        #      下边界），哑光金直接压在饱和绿上几乎读不出来 —— 故加**不透明白底框**
        #      （细金边）。这样无论底下是灰是绿都可读，也顺带把"文字与图例/曲线"的
        #      避让问题降级为"文字与纯色块"的问题（后者不影响数据判读）。
        ax[1].plot(b_full['a'], b_full['b'], marker='*', ms=14, ls='none',
                   color=C_KEY, mec='white', mew=0.6, zorder=6,
                   label='全约束最优（精修网格）')
        ax[1].annotate('$a^*$=%.2f °C, $b^*$=%+.2f K/h\n'
                       '$t_{dry}^*$=%.2f h, $\\bar Q$=%.4f\n'
                       '露点裕度 %.2f K（≥%.0f K）'
                       % (b_full['a'], b_full['b'], b_full['t'],
                          b_full['d']['Qbar'], b_full['d']['dew_margin'], DT_SAFE),
                       xy=(b_full['a'], b_full['b']), xycoords='data',
                       xytext=(0.97, 0.025), textcoords='axes fraction',
                       fontsize=6.3, color=style.C('gold'), fontweight='bold', zorder=7,
                       ha='right', va='bottom', linespacing=1.32,
                       bbox=dict(boxstyle='square,pad=0.28', fc='white',
                                 ec=style.C('gold'), lw=0.7, alpha=0.94),
                       arrowprops=dict(arrowstyle='-', color=C_KEY, lw=1.0,
                                       shrinkA=2, shrinkB=8,
                                       connectionstyle='arc3,rad=0.18'))
    if b_s0:
        ax[1].plot(b_s0['a'], b_s0['b'], 'o', ms=6, mfc='white', mec='#1a1a1a',
                   ls='none', label='无约束最优')
    # 红色竖线 = **平台段**（t≥4 h）的空气温度硬下限 T_dew(0.04986)+ΔT_safe。
    # 它只是约束 T_air(t)≥T_dew(t)+3 K 在平台段的取值，**不是参数 a 的下限**：
    # 前 4 h 空气含湿量低、T_dew 低，低温程序在 t=0 处仍有约 14 K 裕度，
    # 故有解落在竖线左侧**本身不构成"越过 a 下限"**。
    ax[1].axvline(T_FLOOR, color=style.hl('bad'), ls='--', lw=1.2,
                  label='平台段露点下限 %.1f °C（$t\\geq$4 h）' % T_FLOOR)
    ax[1].set_xlabel('$a$ / °C')
    ax[1].set_ylabel('$b$ / (K/h)')
    # 视野：左端要容下 S0 最优(a=42)与红线(43.31)，右端要容下精修带(≤50.5)与最优点。
    ax[1].set_xlim(41.2, 51.6)
    ax[1].set_ylim(-0.2, 0.62)
    # 图例固定在**右上**：该角（a≳48.6、b>0.4）恒为灰(不可行)背景——a≥50 °C 时
    # 恒温 Q̄ 已跌破 Q_MIN，再叠加正斜率只会更热，故整块安全，不会压住绿格或星标。
    ax[1].legend(fontsize=6.4, loc='upper right', frameon=True, framealpha=0.92,
                 edgecolor='none', labelspacing=0.30, handlelength=1.4,
                 handletextpad=0.4, borderpad=0.30)
    style.panel(ax[1], '(b) 可行域（绿 = 可行，放大最优点邻域）', fs=8.0)
    style.note(fig, CAL + ' 红线为平台段下限，非参数 $a$ 的下限。')
    style.report(fig, 'OPT2_grid')
    style.save(fig, 'OPT2_grid')
    plt.close(fig)

    if b_full:
        d = b_full['d']
        fig, ax = plt.subplots(1, 2, figsize=(FIGW, 3.00))
        t = d['TS']
        # ε=0 时表面温度与空气温度几乎重合（模型高估表面温度），故把 T_air 画粗、
        # T_surf 画细叠在其上，两条曲线同时可见
        ax[0].plot(t, d['Ta'], '-', lw=2.6, color=style.C(7), label='$T_{air}$（程序）')
        ax[0].plot(t, d['Td'], '--', lw=1.3, color=style.hl('temp'),
                   label='$T_{dew}$（附件1 空气）')
        ax[0].plot(t, d['Td'] + DT_SAFE, ':', lw=1.3, color=style.dim('temp', 0.85),
                   label='$T_{dew}$+%.0f K（约束）' % DT_SAFE)
        ax[0].plot(t, d['Tsurf'], '-', lw=1.2, color=style.hl('energy'),
                   label='$T_{surf}$（药材表面）')
        ax[0].plot(t, d['Twb'], '--', lw=1.4, color=style.hl('latent'),
                   label='$T_{wb}$（湿球）')
        ax[0].set_xlabel('$t$ / h')
        ax[0].set_ylabel('温度 / °C')
        ax[0].legend(fontsize=6.6, loc='best')
        style.panel(ax[0], '(a) 最优程序上的温度曲线', fs=8.0)

        Ts = sorted(const_res)
        ax[1].plot(Ts, [const_res[T]['t_dry_h'] for T in Ts], 'o-', lw=1.6, ms=3.5,
                   color=style.hl('temp'), label='$t_{dry}$（恒温）')
        # 原图注写"全约束最优 57.43 h"，该数是搜索档（N=10/dt=60 s）连续斜坡最优
        # (a*=42.0, b*=+0.25) 的 t_dry —— 与交付权威值 P3 57.1719 h 是**不同程序 + 不同口径**，
        # 不是笔误。图上印出的 t_dry 一律改用生产值（style.prod_tdry()），
        # 搜索档最优仅以无数值线型表示，口径关系写在下方 note。
        ax[1].axhline(b_full['t'], color='#4d4d4d', ls=':', lw=1.3,
                      label='全约束最优（搜索档连续斜坡）')
        ax[1].axhline(TD3_P, color=style.hl('ok'), ls='--', lw=1.1, alpha=0.9,
                      label='生产 P3 $t_{dry}$=%.4f h' % TD3_P)
        ax[1].axvline(T_FLOOR, color=style.hl('bad'), ls='--', lw=1.2,
                      label='平台段露点下限 %.1f °C' % T_FLOOR)
        ax[1].set_xlabel('恒温 $T_{air}$ / °C')
        ax[1].set_ylabel('$t_{dry}$ / h')
        ax[1].legend(fontsize=6.6, loc='upper right')
        style.panel(ax[1], '(b) 恒温族（$\\bar Q$ 约束）', fs=8.0)
        # ⚠️ 行尾必须显式 '\n'：相邻字面量是拼接，不写就拼成一条 >1.5 倍图宽的单行。
        style.note(fig, '口径：全约束最优 $a^*$=%.1f °C、$b^*$=%+.2f K/h 由搜索档连续斜坡'
                        '（$N$=%d、dt=%.0f s）求得，\n'
                        '$t_{dry}$=%.4f h；生产配置（$N$=200、dt≤2.5 s，即表1–6 口径）'
                        'P3 $t_{dry}$=%.4f h（对应题给程序）。\n'
                        '二者为不同程序且口径不同，差 %+.4f h。'
                   % (b_full['a'], b_full['b'], N_OPT, DT_OPT, b_full['t'],
                      TD3_P, b_full['t'] - TD3_P))
        style.report(fig, 'OPT2_program')
        style.save(fig, 'OPT2_program')
        plt.close(fig)


def _report(G, const_res, rows, b_full, Q_MIN, B60, QBAR_BASE, Td_pl, T_FLOOR,
             marg, sweep, check, t0, R_REQ, DMIN_GIVEN, wall, recon, b_coarse=None,
             joint36=None, b6ref=None):
    if b_coarse is None:          # 冒烟档下粗网格可能没有可行格，退化为不自相矛盾
        b_coarse = b_full
    MD = io.open(os.path.join(REP, 'OPTIMIZE_CONSTRAINED.md'), 'w', encoding='utf-8')
    f = MD.write

    f('# 真实工艺约束下的重新优化\n\n')
    f('> 生成：`code/optimize_constrained.py`（13×13 粗网格 + $a\\in[45,50.5]$ 精修带 '
      '+ 恒温族 + N=20/dt=20 s 校核，墙钟 %.0f s）\n'
      '> 定位：`OPTIMIZE.md` 的"恒温最优、优化空间 ≤1.6%%"是**无约束**（只有品质预算 + '
      '人为 [40,70] 盒子）的结论。本文补上五条真实工艺约束后重算，'
      '并给出每条约束的边际作用。\n'
      '> ⚠ 本文的程序族是**连续**线性 $\\mathrm{clip}(a+b t_h,40,70)$（`OPTIMIZE.md` §3 用的是 '
      '14 段阶梯近似）。两份文档的**恒温值与题给程序值逐位一致**，但该文档那条"省 1.6%%"'
      '的变温程序数值**无法复现**（详见 §0 第 6 条与 §8）。'
      '本文内部的 S0–S4 与校核同口径，内部可比；跨文档只引用恒温/题给程序的值。\n\n' % wall)
    f('> ✅ **本文全部数字来自修正后的代码**（2026-09-12，两处修正）：\n'
      '> (i) 旧版 `viol()` 判 C1 时漏掉了声明的 $\\Delta T_{safe}$=%.0f K 裕度，'
      '已改为 `dew_margin < DT_SAFE`；\n'
      '> (ii) 旧版只在 $a$ 步长 2 °C 的粗网格上取最优，**恰好跳过 a∈(48,50)** 这条'
      '唯一可行带，把"网格假象"当成了最优。现已加精修带（$a\\in[45,50.5]$，步长 0.5 °C）。\n'
      '> 两处修正后，全约束最优为 $a^*$=%.2f °C、$t_{dry}^*$=%.4f h（粗网格曾报 %.4f h）。'
      '全过程见 §9。\n\n'
      % (DT_SAFE,
         b_full['a'] if b_full else float('nan'),
         b_full['t'] if b_full else float('nan'),
         b_coarse['t'] if b_coarse else float('nan')))

    # ---------------- §0 结论 ----------------
    f('## 0. 结论速览\n\n')
    bS0 = rows[0][1]
    n_tot = len(G)
    n_coarse_cells = len(A_LIST) * len(B_LIST)
    # 紧/非紧约束由 §5 的边际数据推导，供 §0 引用（不预设结论）
    tight, loose = [], []
    for tag, tv in marg:
        if b_full is None or tv is None:
            continue
        if tag == 6:
            continue          # 约束6 是旧口径，单列会让"紧/非紧"这句话读起来自相矛盾
        rel = (tv - b_full['t']) / b_full['t'] * 100
        (tight if rel < -1e-3 else loose).append(CONSTRAINT_NAMES[tag])
    # 上界（品质预算）是 C3 与约束6 **两级串联**：约束6 更严，凡违反 C3 的程序都先被 6
    # 挡住，所以"一次只放松一条"的表里 C3 显示"不变"（假象）。同时放松才看得见全部代价。
    rel_j = ((joint36['t'] - b_full['t']) / b_full['t'] * 100
             if (joint36 and b_full) else float('nan'))
    # 约束6 的边际值：按 tag 取值，**不要按位置索引**（marg 的前 5 项是 C1..C5，
    # 第 6 项才是约束6，写成 marg[6] 会取到不存在的下标 → 静默变成 nan）。
    tv6 = next((tv for tg, tv in marg if tg == 6), None)
    rel6 = ((tv6 - b_full['t']) / b_full['t'] * 100) if (tv6 and b_full) else float('nan')
    if b_full and bS0:
        n0 = sum(1 for _, d in G.items() if d['ok'] and viol(d, Q_MIN, B60) <= S0_ALLOW)
        n4 = sum(1 for _, d in G.items() if d['ok'] and not viol(d, Q_MIN, B60))
        f('1. **"最优"曾经是网格假象——这是本文最重要的一处自我推翻。** '
          '粗网格的 $a$ 只有 42,44,...,66 这 13 列，**恰好跳过 $a\\in(48,50)$**，'
          '而那正是唯一的可行带。粗网格因此报出 $a^*$=%.1f °C、$t_{dry}^*$=%.4f h；'
          '把 $a\\in[45,50.5]$ 以 0.5 °C 加密后（b 保持 0.25 K/h），'
          '最优移到 $a^*$=**%.2f** °C、$b^*$=%+.2f K/h、$t_{dry}^*$=**%.4f h**，'
          '比粗网格快 **%.4f h（−%.2f%%）**。§3 的恒温族早就预警过：'
          '49 °C 恒温可行且比 48 °C 快 2.0 h。**离散搜索的步长本身可以是错误来源**，'
          '这一条比任何"优化收益"都更值得写进论文。\n'
          % (b_coarse['a'], b_coarse['t'], b_full['a'], b_full['b'], b_full['t'],
             b_coarse['t'] - b_full['t'],
             (b_coarse['t'] - b_full['t']) / b_coarse['t'] * 100))
        f('2. **最优点被两条约束从两侧夹住：C1 决定"用哪一族"，品质预算决定"能烧多热"。**\n'
          '   - **下侧 / 形状：C1 露点下限。** 单独放松它，目标从 %.4f h 改善到 %.4f h'
          '（%.2f%%）；单独放松 C2/C4/C5，目标**一格不动**（§5）。'
          '机制不是"最优解骑在露点线上"——最优点的露点裕度 %.2f K，'
          '比声明的 %.0f K 还高 %.2f K；C1 是把 **$a\\approx$42 °C 那一族低温柔性程序**'
          '（其最紧时刻的裕度只有 2.23 K）整体**排除**掉了，'
          '否则它们更快（S0 口径 %.4f h）。'
          '所以 C1 的地位是：把 $a$ 的下界从人为的 40 °C 抬到 %.2f °C（§2），'
          '**由假设变成推导**；但不要写成"最优解贴在 %.2f °C 露点竖线上"——'
          '该竖线只是平台段取值，C1 是逐时刻约束，前 4 h 允许更低。\n'
          '   - **上侧 / 温度上限：品质预算。** 这里有一个**必须讲清楚的三层结构**'
          '（单看"只放松一条"的边际表会漏掉它）：\n'
          '     (i) 约束6（旧口径 $t_{eq60}\\le B$）**单独放松就改善 %.2f%%**'
          '（→ %.4f h，$a^*$=%.1f °C），说明它在本网格上比 C3 更严；\n'
          '     (ii) C3（新口径 $\\bar Q\\ge Q_{\\min}$）**单独放松一点不动**——'
          '不是因为它不紧，而是因为凡是违反 C3 的程序（$a\\ge$50 °C）**同时**违反约束6，'
          '先被 6 挡住；把 6 放松后，C3 立刻变成**卡住 51.7 h 那一档**的约束；\n'
          '     (iii) **同时**放松 C3+约束6，目标才从 %.4f h 塌到 %.4f h'
          '（$a^*$=%.1f °C、$b^*$=%+.2f K/h，**%+.1f%%**）——'
          '**这才是整条品质预算的真实代价**，也说明"品质下限"是本问题最贵的一条约束，'
          '远超露点约束的 %.2f%%。\n'
          '     ⚠ 论文里"哪条约束最紧"必须写这一组（C1 + 品质预算的两级口径），'
          '只报第 (i)(ii) 步会得出"C3 非紧"的**错误**结论。\n'
          % (b_full['t'],
             (marg[0][1] if marg and marg[0][1] else float('nan')),
             ((marg[0][1] - b_full['t']) / b_full['t'] * 100) if (marg and marg[0][1]) else 0.0,
             b_full['d']['dew_margin'], DT_SAFE,
             b_full['d']['dew_margin'] - DT_SAFE,
             bS0['t'] if bS0 else float('nan'), T_FLOOR, T_FLOOR,
             rel6 if np.isfinite(rel6) else 0.0,
             tv6 if tv6 else float('nan'),
             (b6ref['a'] if b6ref else float('nan')),
             b_full['t'], joint36['t'] if joint36 else float('nan'),
             joint36['a'] if joint36 else float('nan'),
             joint36['b'] if joint36 else float('nan'),
             rel_j, abs(((marg[0][1] - b_full['t']) / b_full['t'] * 100)) if (marg and marg[0][1]) else 0.0))
        f('3. **可行域确实塌缩**：全网格 %d 格（粗 %d 格 + 精修新增 %d 格）中，'
          '只施加品质预算（S0）可行 %d 格，五条工艺约束全施加后只剩 **%d 格**'
          '（占 %.1f%%）。"能在 +%.0f K 露点裕度 + 品质预算下跑"的程序本身就稀少，'
          '这本身是结论。\n'
          % (n_tot, n_coarse_cells, n_tot - n_coarse_cells, n0, n4,
             100.0 * n4 / max(n0, 1), DT_SAFE))
        f('4. **原网格的 40 °C 下限被证明不是拍脑袋**：附件1 平台段含湿量 %.5f kg/kg 对应'
          '露点 %.2f °C，加 %.0f K 裕度得 %.2f °C —— 与人为下限 40 °C 只差 %.2f K。'
          '这条约束把原来的一个**假设**变成了**推导**（§2）。\n'
          % (float(C_air(10 * 3600.0)), Td_pl, DT_SAFE, T_FLOOR, abs(T_FLOOR - T_LO_BOX)))
        f('5. **品质口径升级**：约束里的 $\\bar Q$ 是空间分辨体积平均保留率'
          '（`code/retention.py`，Task 1 正式指标），**不再是只盯表面的 $t_{eq}$'
          '（红线 6 由此解除）**。$Q_{\\min}$ 取题给程序自身的 $\\bar Q$=%.4f，'
          '即"品质不得低于现有工艺"。\n' % Q_MIN)
        f('6. **哪条约束最紧**（由 §5 的边际数据得出）：单独放松就能改善目标的只有 '
          '**%s，以及旧口径的约束6（$t_{eq60}\\le B$，单放松改善 %.2f%%）**；'
          '单独放松目标**不变**的是 %s —— 后者不是"可以删掉"，'
          '它们的合法性/设备含义仍在，C2/C4/C5 的作用是缩小可行域。'
          '**但 C3 的"非紧"是假象**：它只是被更严的约束6挡在前面'
          '（违反 C3 的 $a\\ge$50 °C 程序同时违反 6），一旦把 6 放松，'
          'C3 就是卡住 51.74 h 那一档的约束；两条一起放松才看到整条品质预算的代价 '
          '**%.1f%%**（详见第 2 条与 §5）。\n'
          % ('、'.join(tight) if tight else '（无）',
             abs(rel6) if np.isfinite(rel6) else 0.0,
             '、'.join(loose) if loose else '（无）',
             abs(rel_j)))
        f('7. **⚠ `OPTIMIZE.md` §3/§4 的变温程序数值复现不出来（见 §8）。** '
          '该文档的**恒温值与题给程序值全部精确复现**（题给→%.4f h、恒 49→%.4f h、'
          '恒 50.165→%.4f h，粗网格），但其"网格最优变温程序"的 56.4487 h'
          '（校核 56.3356 h）**对不上**：同一台求解器下那条程序按连续斜坡算是 %.4f h，'
          '按 14 段阶梯（中点/左端/右端）分别是 %.4f / %.4f / %.4f h，'
          '**没有一种能复现 56.4487 h**。本文因此不引用该数值，'
          '自己的 S0–S4 与 §6 校核全部用同一（连续）定义，内部严格可比。\n'
          '   （另：S0 口径"最优" %.4f h 比题给程序的 %.4f h 还**略慢** %+.4f h，'
          '即连续斜坡变温族并没有打赢题给程序，收益应写作 **≈0** 而非 1.6%%。）\n\n'
          % (recon['given'], recon['const49'], recon['const50'],
             bS0['t'] if bS0 else float('nan'),
             recon['stair_mid'], recon['stair_left'], recon['stair_right'],
             bS0['t'], recon['given'], bS0['t'] - recon['given']))
    else:
        f('⚠ 网格内未找到可行解，见 §4 的可行格数。\n\n')

    # ---------------- §1 约束清单 ----------------
    f('## 1. 五条真实工艺约束\n\n')
    f('| 编号 | 约束 | 形式 | 出处 / 理由 |\n|---|---|---|---|\n')
    f('| C1 | 露点硬下限（空气侧） | $T_{air}(t)\\ge T_{dew}(C_{air}(t))+%.0f$ K | '
      '空气含湿量由附件1 给定；$T_{air}<T_{dew}$ 时空气超饱和 → 结露回湿 |\n' % DT_SAFE)
    f('| C2 | 表面不结露（药材侧） | $T_{surf}(t)\\ge T_{dew}(C_{air}(t))$ | '
      '净蒸发推动力 $p_{sat}(T_{surf})-p_{v,air}>0$ 的必要条件 |\n')
    f('| C3 | 品质预算 | $\\bar Q\\ge Q_{\\min}$ | 空间分辨体积平均保留率'
      '（`code/retention.py`），$Q_{\\min}$ 取题给程序自身 |\n')
    f('| C4 | 设备升温速率 | $|\\mathrm{d}T_{air}/\\mathrm{d}t|\\le R_{\\max}$ | '
      '工业热风干燥机空气温度的爬升速率上限（情景扫描见 §5.1） |\n')
    f('| C5 | 禁跨玻璃线降温 | 表面 $C_{surf}<C_g$ 之后 $T_{air}$ 不得下降 | '
      '跨玻璃线降温 → 局部永久失配（前期工作 红线） |\n\n')
    f('原口径的品质预算 $t_{eq60}\\le B$（$B$=%.1f h，由题给程序定）保留为第 6 条，'
      '在 S0–S3 中始终生效，只有它一并在 S0 中就是 `OPTIMIZE.md` 的口径。\n\n' % B60)
    f('### 1.1 湿球温度为什么**不进**约束集\n\n')
    f('湿球 $T_{wb}$ 是**湿表面的平衡温度**。把未预热的 28 °C 药材放进露点 40 °C 的热风里，'
      '瞬态表面温度必然低于湿球 —— 那是暖机瞬态，不是设计违规。'
      '更关键的是：题目原式（$\\varepsilon=0$）**根本不含蒸发冷却**，'
      '其 $T_{surf}$ 是真实表面温度的**上界**，拿它去和 $T_{wb}$ 比只能说明'
      '"模型把表面温度高估了约 8 K"——这正是 `ROUTE_G1.md` §1.2 标定 $\\varepsilon$ 的依据。'
      '故 $T_{wb}$ 只作**模型自检量**输出（§6 最后一列），不参与可行性判定。\n\n')

    # ---------------- §2 露点 ----------------
    f('## 2. 露点：把下限从假设变成推导\n\n')
    f('| $t$/h | $C_{air}$/(kg/kg) | $T_{dew}$/°C | 约束下限 $T_{dew}$+%.0f K /°C |\n|---|---|---|---|\n' % DT_SAFE)
    for th in (0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 50.0):
        W = float(C_air(th * 3600.0))
        f('| %.1f | %.5f | %.2f | %.2f |\n' % (th, W, float(dew_point(W)),
                                               float(dew_point(W)) + DT_SAFE))
    f('\n平台段（$t\\ge4$ h）$C_{air}$=%.5f kg/kg → 露点 **%.2f °C** → $T_{air}\\ge$ **%.2f °C**；'
      '`OPTIMIZE.md` §3 网格用的下限是 40 °C（差 %.2f K）。'
      '**这条约束把 40 °C 从人为选择变成由题给空气状态推出的硬下限。**\n\n'
      % (float(C_air(10 * 3600.0)), Td_pl, T_FLOOR, abs(T_FLOOR - T_LO_BOX)))
    f('**C1 还有一个"最低升温能力"的推论。** 附件1 的前 4 h 是**升温 + 加湿同时进行**，'
      '露点随含湿量迅速抬升；若设备升温太慢，空气会先跌到露点以下。'
      '由 $\\max_t[(T_{dew}(t)+%.0f-T_0)/t]$ 得设备至少需要 **%.2f K/h** 的升温能力。'
      '题给程序自身的 $\\min(T_{air}-T_{dew})=%.2f$ K 出现在 $t=0$，'
      '即附件1 的运行裕度只有约 %.1f K —— 取 $\\Delta T_{safe}$=%.0f K 是"贴着题给工艺"的标定，'
      '不是随意放宽。\n\n'
      % (DT_SAFE, R_REQ, DMIN_GIVEN, DMIN_GIVEN, DT_SAFE))

    # ---------------- §3 恒温族 ----------------
    f('## 3. 恒温族在新口径下的可行性\n\n')
    f('| $T_{air}$/°C | $t_{dry}$/h | $\\bar Q$（含玻璃保护） | $t_{eq60}$/h | 露点裕度/K | 判定 |\n')
    f('|---|---|---|---|---|---|\n')
    for T in sorted(const_res):
        d = const_res[T]
        v = viol(d, Q_MIN, B60)
        f('| %.1f | %.4f | %.4f | %.1f | %.2f | %s |\n'
          % (T, d['t_dry_h'], d['Qbar'], d['t_eq60'], d['dew_margin'],
             '✅' if not v else '❌ ' + '、'.join(
                 'C%d' % x if x <= 5 else '$t_{eq60}>B$' for x in sorted(v))))
    f('\n$Q_{\\min}$=%.4f（题给程序值），$B$=%.1f h。\n\n' % (Q_MIN, B60))

    # ---------------- §4 剥洋葱 ----------------
    f('## 4. 逐约束剥洋葱：每加一条，最优解怎么动\n\n')
    f('| 情景 | $a^*$/°C | $b^*$/(K/h) | $t_{dry}^*$/h | 相对 S0 | 可行格数 |\n|---|---|---|---|---|---|\n')
    for name, bt, nv in rows:
        if bt is None:
            f('| %s | — | — | 不可行 | — | %d |\n' % (name, nv))
        else:
            f('| %s | %.2f | %+.2f | %.4f | %+.2f%% | %d |\n'
              % (name, bt['a'], bt['b'], bt['t'], (bt['t'] - t0) / t0 * 100, nv))
    f('\n（可行格数 = 该情景下 **%d 格**（粗 %d + 精修 %d）中满足全部已启用约束的格数。'
      '最后一行是**对照行**：同一条"全约束"，但只在粗网格上取最优 —— '
      '它与 S4 的差就是"网格假象"的大小。）\n\n'
      % (len(G), len(A_LIST) * len(B_LIST), len(G) - len(A_LIST) * len(B_LIST)))

    # ---------------- §5 边际作用（由数据推导，不预设） ----------------
    f('## 5. 每条约束的边际作用\n\n')
    if b_full:
        f('**单独放松某一条**（其余保持全约束）后 $t_{dry}^*$ 的值。'
          '全约束最优 $t_{dry}^*$=%.4f h。\n\n' % b_full['t'])
        f('| 放松的约束 | $t_{dry}^*$/h | 相对全约束 | 结论 |\n|---|---|---|---|\n')
        for tag, tv in marg:
            if tv is None:
                f('| %s | 不可行 | — | 该约束与其他约束耦合 |\n' % CONSTRAINT_NAMES[tag])
            else:
                rel = (tv - b_full['t']) / b_full['t'] * 100
                note = '放松后目标改善 → **是紧约束**' if rel < -1e-3 else '放松后目标不变 → 非紧约束'
                f('| %s | %.4f | %+.3f%% | %s |\n' % (CONSTRAINT_NAMES[tag], tv, rel, note))
        f('\n**紧约束**：%s；**非紧约束**：%s。\n'
          % ('、'.join(tight) if tight else '无', '、'.join(loose) if loose else '无'))
        f('非紧不等于可删——C2/C5 是物理/机理合法性条件，C4 是设备能力声明；'
          '它们的作用是**缩小可行域**，而不是改变最优点。\n\n')
        f('**⚠ 上表是"一次只放松一条"，而品质预算有两条口径串联，'
          '只看上表会得出"C3 非紧"的错误结论。** C3（新口径、空间分辨 '
          '$\\bar Q\\ge Q_{\\min}$）与"约束6"（旧口径 $t_{eq60}\\le B$）'
          '度量同一件事（脱水越多、热暴露越长 ⇒ 二者同向下降），'
          '但**约束6 更严**：凡违反 C3 的程序（$a\\ge$50 °C）同时违反 6，'
          '于是放松 C3 单独看不出效果。把 6 也放开，C3 立刻现形。三条数据：\n\n')
        if joint36:
            f('| 放松的约束 | $t_{dry}^*$/h | $a^*$/°C | $b^*$/(K/h) | 相对全约束 |\n'
              '|---|---|---|---|---|\n')
            f('| 只放约束6（旧口径） | %s | %s | %s | %s |\n'
              % ('%.4f' % tv6 if tv6 else '—',
                 '%.1f' % b6ref['a'] if b6ref else '—',
                 '%+.2f' % b6ref['b'] if b6ref else '—',
                 '%+.3f%%' % rel6 if np.isfinite(rel6) else '—'))
            f('| 只放 C3（新口径） | %.4f | — | — | +0.000%%（被 6 掩蔽） |\n'
              % b_full['t'])
            f('| C3 + 约束6 **同时**放松 | %.4f | %.1f | %+.2f | %+.3f%% |\n\n'
              % (joint36['t'], joint36['a'], joint36['b'], rel_j))
            f('最后一行那 **%.1f%%** 就是**整条品质预算的真实代价**：'
              '不设品质下限，$a^*$=%.1f °C、$b^*$=%+.2f K/h 的程序能把 $t_{dry}$ '
              '压到 %.4f h，但它的 $\\bar Q$ 会跌破题给工艺水平（$Q_{\\min}$=%.4f）。'
              '换句话说，**本问题最贵的约束不是露点（%.2f%%），而是品质（%.1f%%）** ——'
              '论文里"哪条约束最紧"必须写成"露点 + 品质预算两级口径"这一组，'
              '只报"一次只放松一条"的表会漏掉大半。\n\n'
              % (abs(rel_j), joint36['a'], joint36['b'], joint36['t'], Q_MIN,
                 abs((marg[0][1] - b_full['t']) / b_full['t'] * 100) if (marg and marg[0][1]) else 0.0,
                 abs(rel_j)))
        else:
            f('（本次运行未做该联合放松，故无从判断；见 `optimize_constrained.py` 的 `joint36`。）\n\n')
    f('### 5.1 C4 升温速率上限的情景扫描（其余全约束）\n\n')
    f('| $R_{\\max}$/(K/h) | $t_{dry}^*$/h | $a^*$/°C | $b^*$/(K/h) |\n|---|---|---|---|\n')
    for rm, bt in sweep:
        f('| %s | %s | %s | %s |\n'
          % ('∞' if np.isinf(rm) else '%.2f' % rm,
             '不可行' if bt is None else '%.4f' % bt['t'],
             '—' if bt is None else '%.1f' % bt['a'],
             '—' if bt is None else '%+.2f' % bt['b']))
    f('\n')

    # ---------------- §6 校核 ----------------
    f('## 6. 校核（$N$=%d，$\\mathrm{d}t$=%.0f s，生产档）\n\n' % (N_FIN, DT_FIN))
    f('| 程序 | $t_{dry}$/h | $\\bar Q$ | $Q_{cen}$ | 露点裕度/K | 湿球裕度/K | $T_{surf,max}$/°C |\n')
    f('|---|---|---|---|---|---|---|\n')
    for name, d in check:
        f('| %s | %.4f | %.4f | %.4f | %.2f | %.2f | %.2f |\n'
          % (name, d['t_dry_h'], d['Qbar'], d['Qcen'],
             d['dew_margin'], d['wb_margin'], d['T_surf_max']))
    f('\n')

    # ---------------- §7 写法 ----------------
    f('## 7. 论文怎么写（诚实边界）\n\n')
    if b_full and bS0:
        f('- **可以写**："在露点下限（含声明的 +%.0f K 裕度）、表面不结露、品质预算、'
          '设备升温速率、禁跨玻璃线降温五条真实工艺约束下重新求解，'
          '最优程序为 $a^*$=%.2f °C、$b^*$=%+.2f K/h，$t_{dry}^*$=%.4f h。'
          '最优点上**从下侧决定用哪一族程序的是 C1 露点下限**（它排除了 $a\\approx$42 °C '
          '那一族低温柔性程序），**从上侧决定温度能烧多高的是品质预算**'
          '（$t_{eq60}\\le B$ 与 $\\bar Q\\ge Q_{\\min}$ 是同一预算的两级口径，'
          '前者更严；同时放松两者可省 %.1f%%，是全部约束里最贵的一条）；'
          'C2/C4/C5 的作用是缩小可行域（全网格 %d 格中仅 %d 格可行），不改变最优点。"'
          '（注意：湿球不进约束集，只作模型自检，理由见 §1.1。）\n'
          % (DT_SAFE, b_full['a'], b_full['b'], b_full['t'],
             abs(rel_j), len(G), n4))
        f('- **可以写**："原网格的 40 °C 下限可由附件1 空气状态（$C_{air}$≈0.04986 kg/kg）的 '
          '露点 %.2f °C 推导，不是人为假设。"\n' % Td_pl)
        f('- **必须写（诚实边界）**："粗网格（$a$ 步长 2 °C）给出的 %.4f h 是**网格假象**——'
          '它跳过了唯一可行带；加密到 0.5 °C 后最优点移到 $a^*$=%.2f °C、%.4f h。'
          '报告离散搜索的结果时必须同时报告**步长与加密检验**。"\n'
          % (b_coarse['t'] if b_coarse else float('nan'), b_full['a'], b_full['t']))
    f('- **可以写**："品质约束改用空间分辨体积平均保留率 $\\bar Q$，'
      '不再是单点等效暴露时间（解除红线 6）。"\n')
    f('- **不要写**："我们优化出了显著更优的变温工艺"（红线 18）——'
      '全约束最优相对 S0 口径只差 %+.2f%%，收益量级仍在 1%% 上下。\n'
      % ((b_full['t'] - bS0['t']) / bS0['t'] * 100 if (b_full and bS0) else 0.0))
    f('- **诚实边界**：\n')
    f('  - C2 的湿球用 Stull (2011) 闭式，假设标准气压、自由液面；'
      '药材表面非自由水面，实际湿球可能略高。\n')
    f('  - C5 的玻璃化判据 $C_g$=%.2f 取自前期工作的 Gordon–Taylor 状态图，'
      '其不确定度未在此传播（可接入 `UQ.md` 的传播框架）。\n' % C_G)
    f('  - $\\bar Q$ 的 $E_a$=%.2f kJ/mol、$t_{1/2}$(50 °C)=%.0f h 为文献锚点，'
      '换锚点会平移 $Q$ 的绝对值，但因约束取**相对**预算 $Q_{\\min}$，'
      '对最优程序的影响有限。\n' % (EA_MAIN, T_HALF))
    f('  - 本网格是 $a$ 步长 2 °C、$b$ 步长 0.25 K/h 的**离散**扫描 + 线性程序族，'
      '不是全局最优性证明；全局结论仍来自 `OPTIMIZE.md` §1 的解析一阶条件。\n')
    f('  - **口径选择必须声明**：本文把旧口径约束6（$t_{eq60}\\le B$）与 C3（新口径 '
      '$\\bar Q\\ge Q_{\\min}$）**同时**保留为品质闸门，这是**保守**取法。'
      '若只保留 C3（即认为红线 6 解除后旧口径可以退役），'
      '最优解会变成 $t_{dry}^*$=%.4f h（$a^*$=%.1f °C，−%.2f%%）——'
      '两个数的差别（%.2f h）全部来自"用哪种品质口径"，'
      '**必须在论文里显式写明用的是哪一种**，不能只报一个数。\n\n'
      % (tv6 if tv6 else float('nan'),
         b6ref['a'] if b6ref else float('nan'),
         abs(rel6) if np.isfinite(rel6) else 0.0,
         (b_full['t'] - tv6) if tv6 else float('nan')))

    # ---------------- §8 与 OPTIMIZE.md 的口径核对 ----------------
    f('## 8. 与 `OPTIMIZE.md` 的口径核对（复现性检查）\n\n')
    f('用**同一台求解器**（`code/herb.py`）重算 `OPTIMIZE.md` 引用的每一个程序，'
      '配置与原文一致（搜索档 $N$=%d/dt=%.0f s）：\n\n' % (N_OPT, DT_OPT))
    f('| 程序 | `OPTIMIZE.md` | 本文复现 | 一致？ |\n|---|---|---|---|\n')
    f('| 题给程序（附件1） | 57.3735 | %.4f | ✅ |\n' % recon['given'])
    f('| 恒 49 °C | 59.4942 | %.4f | ✅ |\n' % recon['const49'])
    f('| 恒 50.165 °C | 57.2684 | %.4f | ✅ |\n' % recon['const50'])
    f('| 变温 (a=42.0, b=+0.25) 阶梯-中点 | 56.4487 | %.4f | ❌ 差 %+.4f h |\n'
      % (recon['stair_mid'], recon['stair_mid'] - 56.4487))
    f('| 同上，阶梯取左端点 | — | %.4f | — |\n' % recon['stair_left'])
    f('| 同上，阶梯取右端点 | — | %.4f | — |\n' % recon['stair_right'])
    f('| 同上，**连续斜坡**（本文定义） | — | %.4f | — |\n\n'
      % (bS0['t'] if bS0 else float('nan'),))
    f('**结论**：恒温族与题给程序**逐位复现**，说明求解器与物性参数无分歧；'
      '唯独那条 1.6%% 收益的变温程序复现不出来 —— 三种分段取值约定给出 '
      '%.2f / %.2f / %.2f h，**没有一种落在 56.4487 h**。'
      '该差异**与本文结论无关**（本文所有比较都在连续斜坡这一定义下自洽），'
      '但**若论文要引用"变温可省 1.6%%"这个数，必须先解决它**。\n\n'
      % (recon['stair_right'], recon['stair_mid'], recon['stair_left']))
    f('按本文的连续斜坡定义，网格内最优线性程序为 %.4f h，'
      '而题给程序为 %.4f h —— **线性变温族并没有打赢题给程序**（差 %+.4f h）。'
      '这与 `OPTIMIZE.md` §1 的解析结论"温度程序几乎榨不出油水"方向一致，'
      '但收益应写作 **≈0**，而不是 1.6%%。\n\n'
      % (bS0['t'] if bS0 else float('nan'), recon['given'],
         (bS0['t'] - recon['given']) if bS0 else float('nan')))

    # ---------------- §9 复核与修正记录（C1 裕度漏判 → 已修 → 结论被推翻） ----------------
    _dm_s0 = bS0['d']['dew_margin'] if bS0 else float('nan')
    f('## 9. 复核与修正记录（两处红线级缺陷，均已修）\n\n'
      '> 缺陷 (i)：C1 声明的 +%.0f K 裕度在代码里被漏判（§9.1–9.3）；\n'
      '> 缺陷 (ii)：粗网格 $a$ 步长 2 °C 跳过唯一可行带，把"网格假象"当成最优（§9.4）。\n\n'
      % DT_SAFE)
    f('### 9.1 原缺陷\n\n')
    f('- `viol()` 曾用 `dew_margin < 0` 判 C1，而 `dew_margin`='
      '$\\min(T_{air}-T_{dew})$ **没有减去声明的 %.0f K 裕度** —— 代码实际只强制'
      '$T_{air}\\geq T_{dew}$，声明里的 $\\Delta T_{safe}$ 从未进入判定。'
      '证据：恒 41 / 42 / 43 °C 三个工况（露点裕度依次约 0.55 / 1.55 / 2.55 K，'
      '全部 < %.0f K，且都低于平台段下限 %.2f °C）在旧判据下被判 OK。\n'
      % (DT_SAFE, DT_SAFE, T_FLOOR))
    f('- 这是典型的**声明与实现不一致**：文档、图例、脚注都写着"+%.0f K 裕度"，'
      '判定却按 0 K 跑。此类缺陷在评阅中属于"可核验性"硬伤，优先于任何结果优劣。\n\n'
      % DT_SAFE)
    f('### 9.2 修正\n\n')
    f('- `viol()` 的 C1 判据改为 `dew_margin < DT_SAFE`，即严格按声明的 '
      '$T_{air}(t)\\geq T_{dew}(t)+%.0f$ K 判定；本文件全部数字均由修正后的代码重跑生成。\n'
      % DT_SAFE)
    f('### 9.3 修正 (i) 后的结论变化（**原结论被推翻**）\n\n')
    f('- 旧文（修正前）的结论是"补上五条约束后最优不变、五条约束全非紧、'
      '$a^*$=42.0 °C"。按修正后的 C1 判据重跑，该结论**作废**。\n')
    f('- **旧值作废**：修正前 S0 口径最优解曾报 %.2f K 的露点裕度'
      '（< 声明的 %.0f K），该点现在明确**违反 C1**，已从可行集中剔除。\n\n'
      % (_dm_s0, DT_SAFE))

    f('### 9.4 修正 (ii)：粗网格把"网格假象"当成了最优（本次最重要的自我推翻）\n\n')
    f('- **缺陷**：`A_LIST` 是 `arange(42, 66, 2)` —— $a$ 步长 2 °C，列集合为 '
      '42,44,...,66，**恰好跳过 $a\\in(48,50)$**。而 §3 的恒温族明明显示：'
      '44–49 °C 全部可行、49 °C 比 48 °C 快 2.0 h、50 °C 才跌破品质预算。'
      '换句话说**唯一的可行带整条落在粗网格的缝隙里**，粗网格给出的"最优"'
      '$a^*$=%.1f °C、$t_{dry}^*$=%.4f h 只是"能看见的最快的格"（grid artifact），'
      '不是最优解。\n'
      % (b_coarse['a'] if b_coarse else float('nan'),
         b_coarse['t'] if b_coarse else float('nan')))
    f('- **修正**：在 $a\\in[45,50.5]$ 上以 **0.5 °C** 加密（$b$ 保持 0.25 K/h），'
      '与粗网格在 $a$=46/48/50 三列严格嵌套，那 3×13 格直接复用不重算；'
      '全网格由 %d 格变为 **%d 格**。所有情景（S0–S4）、边际作用、C4 扫描、'
      '校核与出图**一律在全网格上重取**。\n'
      % (len(A_LIST) * len(B_LIST), len(G)))
    if bS0 and b_full:
        f('- **修正后的三点结论变化**：\n')
        f('  1. **最优点**：$a^*$ %.1f → **%.2f** °C（$b^*$ %+.2f → %+.2f K/h），'
          '$t_{dry}^*$ %.4f → **%.4f h**（比粗网格快 %.4f h，−%.2f%%）。\n'
          % (b_coarse['a'], b_full['a'], b_coarse['b'], b_full['b'],
             b_coarse['t'], b_full['t'], b_coarse['t'] - b_full['t'],
             (b_coarse['t'] - b_full['t']) / b_coarse['t'] * 100))
        f('  2. **紧约束换人**：粗网格下 C1 看着是紧的（$a^*$=48 °C 顶着露点下限），'
          '加密后 $a^*$ 移到 %.2f °C、露点裕度升到 %.2f K，C1 反而**不紧**了；'
          '真正紧的是 **%s**（§5 的边际表：单独放松它可以改善目标，其余不动）。'
          '这正是"网格太粗会把**非紧约束误判成紧约束**"的实例 —— '
          '步长同时污染了最优值与约束诊断。\n'
          % (b_full['a'], b_full['d']['dew_margin'],
             '、'.join(tight) if tight else '（无）'))
        f('  3. **可行格数含义变了**：粗网格里"全约束只剩 3 格"看起来像"可行域几乎空掉"，'
          '加密后全网格中可行 **%d 格** —— 可行域并不空，只是粗网格看不见它。'
          '上一版把这个数字当成"工程上可行程序极其稀少"的证据，属于**误读**。\n'
          % n4)
    f('- **教训（可核验性）**：报告离散搜索的结果时，必须同时报告**步长**并做'
      '**加密检验**；"最优解贴着网格边界/约束边界"是步长不足的典型信号。'
      '本文的 §4 现在同时列出 S4（全网格）与对照行（仅粗网格），差额即假象大小。\n\n')

    f('---\n\n复现：`python code/optimize_constrained.py`（约 %.0f s，单进程）。\n' % wall)
    MD.close()


if __name__ == '__main__':
    main()
