# -*- coding: utf-8 -*-
"""质量约束下的最优变温干燥程序（呼应题目首段：效率 / 能耗 / 品质三者的取舍）

思路
----
题目只要求"给定空气条件 → 求含水率与温度分布"，反过来问"空气温度怎么给才最好"
是首段动机的自然延伸。本脚本把它写成一个**约束最优控制**问题：

    min  t_dry(T_air(·))
    s.t. t_eq(Ea; T_air(·)) <= B          （品质预算 = 题给工艺的等效常温暴露时间）
         T_lo <= T_air(t) <= T_hi          （设备能力）
         T_air 分段常值（工程可实现）

解析结论（PMP 一阶条件）：在"准稳态 + 可分离"的理想化下**恒温就是最优温度程序**；
数值上（含表面传质边界层与热/湿瞬态）最优退化为一条**极缓的升温斜坡**，收益仅 ~1%
量级，比几何尺寸的杠杆小一个数量级。所有品质指标均为相对量（红线 6）。

产出：
  reports/OPTIMIZE.md
  reports/figs/OPT_{pareto,slope,program}.png
"""
from __future__ import annotations

import io
import os
import sys
import time
from contextlib import contextmanager

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import herb                                          # noqa: E402
from herb import Drying, march, L_VAP                # noqa: E402

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
os.makedirs(FIG, exist_ok=True)
LOG = io.open(os.path.join(REP, 'OPTIMIZE.log'), 'w', encoding='utf-8')

R_GAS = 8.314
E_D = 3850.0 * R_GAS / 1000.0        # 题给 D 的温度依赖对应的活化能 [kJ/mol] = 32.01
K_SEG = 8                            # 分段数（由 EDGES_H 决定，此处仅供默认族使用）
H_HOR = 120 * 3600.0                 # 优化时域 [s]（最慢的恒 40 °C 需 ~81 h）
# 非均匀分段边界 [h]：早期细（热冲击与快速失水都在前几小时），尾段粗
EDGES_H = np.array([0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 26.0,
                    32.0, 40.0, 50.0, 65.0, 85.0, 120.0])
K_SEG = len(EDGES_H) - 1             # = 14 段
EDGES = EDGES_H * 3600.0
DT_OPT = 60.0                        # 搜索阶段步长 [s]
N_OPT = 10                           # 搜索阶段节点数
DT_FIN = 20.0                        # 校核阶段步长 [s]
N_FIN = 20                           # 校核阶段节点数
SR = 60.0                            # 录制间隔 [s]
CANDS = np.arange(40.0, 70.0 + 1e-9, 5.0)   # 决策变量候选：40,45,...,70 °C

_trapz = np.trapezoid


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


# ---------------------------------------------------------------- 评价一次程序
def evaluate(Tseg, N=N_OPT, dt=DT_OPT, Ea=60.0, prob=3, horizon=H_HOR, edges=EDGES):
    """跑一个分段常值 T_air 程序。

    返回 dict：t_dry（亚网格线性插值，光滑化用）、t_eq [h]、SMER、E_lat/E_conv 等。
    Tseg 与 edges（长 len(Tseg)+1）给出分段结构。
    """
    K = len(Tseg)
    s = Drying(prob, N=N, shrinkage=False, latent=0.0)

    def T_air_f(t):
        t = np.asarray(t, float)
        k = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, K - 1)
        return Tseg[k] + 273.15

    s.T_air_f = T_air_f
    snaps = np.arange(SR, horizon + 1e-9, SR)
    ts, Th, Ch, t_dry, Dg = march(s, [(horizon, dt)], snaps, stop_c=0.15, diag=True)

    if t_dry is None:
        return {'ok': False, 't_dry_s': np.inf, 't_eq60': np.nan, 'K': K, 'Tseg': Tseg}

    # 亚网格插值：在 0.15 附近对 C_center 线性内插，消除 60 s 量化台阶
    Cc = Ch[:, 0]
    if len(Cc) >= 2 and Cc[-2] > 0.15 > Cc[-1]:
        f = (Cc[-2] - 0.15) / (Cc[-2] - Cc[-1])
        t_star = float(ts[-2] + f * (ts[-1] - ts[-2]))
    else:
        t_star = float(t_dry)

    T = Th - 273.15
    w = np.exp(-(Ea * 1000.0 / R_GAS) * (1.0 / (T[:, -1] + 273.15) - 1.0 / 298.15))
    return {'ok': True, 't_dry_s': t_star, 't_dry_h': t_star / 3600.0,
            't_eq60': float(_trapz(w, ts) / 3600.0),
            'C0_end': float(Cc[-1]), 'Cs_end': float(Ch[-1, -1]),
            'SMER': Dg['Q_evap'] / Dg['E_conv'] * 3.6e6 if Dg['E_conv'] > 0 else np.nan,
            'eta_E': Dg['E_lat'] / Dg['E_conv'] if Dg['E_conv'] > 0 else np.nan,
            'T_surf_max': float(T[:, -1].max()), 'K': K, 'Tseg': np.asarray(Tseg, float),
            'ts': ts, 'Tc': T, 'Ch': Ch}


# ================================================================ 0. 解析部分
log('=' * 78)
log('质量约束下的最优变温干燥程序')
log('=' * 78)
t00 = time.time()

log('')
log('[0] 解析：升温的"干燥收益 / 品质代价"比')
log('    题给 D 的温度依赖   d ln D /dT = 3850/T^2')
log('    品质权重的温度依赖  d ln w /dT = (Ea/R)/T^2 ,  w(T)=exp[-(Ea/R)(1/T-1/298.15)]')
log('    两者之比 = (Ea/R)/3850 = Ea / E_D ,  E_D = 3850*R = %.2f kJ/mol' % E_D)
log('')
log('    %-10s %-10s %s' % ('Ea/(kJ/mol)', 'Ea/E_D', '解读'))
for Ea in (40.0, 60.0, 80.0, 100.0):
    lam = Ea / E_D
    note = '升温提效但品质更亏' if lam > 1 else '升温同时提效且品质代价更小'
    log('    %-10.0f %-10.2f %s' % (Ea, lam, note))
log('')
log('    记 f(C,T)=D(T)g(C)（题给 D 对 C、T 严格可分离），品质权重 w(T)。')
log('    把干燥进度当状态变量（dC = f dt），问题等价于')
log('      min ∫ dC/f(C,T)   s.t.  ∫ w(T)/f(C,T) dC <= B')
log('    逐点对 T 取一阶条件（Lagrange 乘子 λ）：')
log('      d/dT [ (1+λw)/f ] = 0  =>  λ w\' f = (1+λw) f\'')
log('      即 λ w (Ea/R)/T^2 = (1+λw)·3850/T^2')
log('    => λ w (Ea/R - 3850) = 3850  =>  w(T) = 常数  =>  **T = 常数**')
log('')
log('    注意符号：f/w = A g(C) exp[(Ea/R-3850)/T - Ea/(298.15R)]，因 (Ea/R-3850)>0，')
log('    **降温反而让 f/w 变大**（降温省下的品质比损失的速率更多）。所以沿轨迹保持')
log('    f/w 所需的不是降温，而是 f/w 随 g(C) 下降而下降 —— 恒温恰好自动满足这一点。')
log('')
log('    => 解析结论：在"只调空气温度 + 品质积分约束"下，**恒温就是最优**；')
log('       且最优恒温由预算 B 决定（B 越紧，T 越低）。这是被时间-品质权衡"锁死"的结果。')
log('    反方向的真实效应（下面用数值检验）：前期药材还是冷的，此时升温的品质代价低于')
log('    稳态。解析式忽略了这一项（以及热/湿瞬态、中心判据 vs 平均含水率两个差别），')
log('    数值上它只值 ~1% 的 t_dry（§3–§4），不足以推翻"恒温最优"的定性结论。')

# ================================================================ 1. 基准与预算
log('')
log('[1] 基准（题给程序：附件1 的升温 + 恒温段）与品质预算 B')
s0 = Drying(3, N=N_FIN, shrinkage=False, latent=0.0)
snaps = np.arange(SR, H_HOR + 1e-9, SR)
ts0, Th0, Ch0, tdr0, Dg0 = march(s0, [(H_HOR, DT_FIN)], snaps, stop_c=0.15, diag=True)
T0c = Th0 - 273.15
w0 = np.exp(-(60.0 * 1000.0 / R_GAS) * (1.0 / (T0c[:, -1] + 273.15) - 1.0 / 298.15))
B60 = float(_trapz(w0, ts0) / 3600.0)
w0b = np.exp(-(80.0 * 1000.0 / R_GAS) * (1.0 / (T0c[:, -1] + 273.15) - 1.0 / 298.15))
B80 = float(_trapz(w0b, ts0) / 3600.0)
BASE_TDRY = tdr0 / 3600.0
log('    附件1 程序：t_dry = %.4f h ，SMER = %.4f ，eta_E = %.3f'
    % (BASE_TDRY, Dg0['Q_evap'] / Dg0['E_conv'] * 3.6e6, Dg0['E_lat'] / Dg0['E_conv']))
log('    品质预算 B(Ea=60) = %.1f h 等效常温暴露 ；B(Ea=80) = %.1f h' % (B60, B80))
log('    → 约束含义：任何新程序的热历史不得比题给程序"更伤"有效成分')

# 搜索阶段的预算（与搜索同数值设置，保证可比）
sref = Drying(3, N=N_OPT, shrinkage=False, latent=0.0)
snaps_o = np.arange(SR, H_HOR + 1e-9, SR)
tsr, Thr, Chr, tdrr, _ = march(sref, [(H_HOR, DT_OPT)], snaps_o, stop_c=0.15)
B60o = float(_trapz(np.exp(-(60.0 * 1000.0 / R_GAS)
                            * (1.0 / (Thr[:, -1]) - 1.0 / 298.15)), tsr) / 3600.0)
log('    （搜索数值设置 N=%d/dt=%.0f s 下 B60 = %.1f h，t_dry = %.4f h）'
    % (N_OPT, DT_OPT, B60o, tdrr / 3600.0))
# 预算与"要打败的基准"都取**题给程序在搜索数值下**的值，
# 保证约束边界与参照点是同一个程序的同一个数（否则 0.05% 的数值噪声会变成假约束）
B_USE = B60o
REF_TDRY = tdrr / 3600.0
log('    => 品质预算 B = %.1f h，参照 t_dry = %.4f h（题给程序，同一数值设置）'
    % (B_USE, REF_TDRY))
log('       任何候选程序必须 t_eq60 <= B 才算"同等品质"，再比 t_dry 是否更小。')


# ================================================================ 2. 候选程序族
log('')
log('[2] 候选程序族的 (t_eq60, t_dry) —— 找 Pareto 前沿')
MID_H = 0.5 * (EDGES_H[:-1] + EDGES_H[1:])       # 每段中点 [h]
FAM = []
for T in (40.0, 45.0, 46.0, 47.0, 48.0, 49.0, 50.0, 50.165, 55.0, 60.0, 65.0, 70.0):
    FAM.append(('恒 %g' % T, np.full(K_SEG, T)))
for Thi in (60.0, 70.0):
    for tramp in (4.0, 8.0, 16.0):
        seg = Thi - (Thi - 45.0) * np.clip(MID_H / tramp, 0.0, 1.0)
        FAM.append(('降 %g→45 /%gh' % (Thi, tramp), seg))
for Thi in (60.0, 70.0):
    for tramp in (4.0, 8.0, 16.0):
        seg = 40.0 + (Thi - 40.0) * np.clip(MID_H / tramp, 0.0, 1.0)
        FAM.append(('升 40→%g /%gh' % (Thi, tramp), seg))

log('    %-18s %10s %10s %8s %8s' % ('程序', 't_dry/h', 't_eq60/h', 'SMER', '可行'))
FAMR = []
for name, seg in FAM:
    r = evaluate(seg, N=N_OPT, dt=DT_OPT)
    r['name'] = name
    r['feas'] = bool(r['ok'] and r['t_eq60'] <= B_USE)
    FAMR.append(r)
    log('    %-18s %10.4f %10.1f %8.4f %8s'
        % (name, r.get('t_dry_h', np.nan), r.get('t_eq60', np.nan),
           r.get('SMER', np.nan), 'Y' if r['feas'] else 'N'))

_const_row = next((r for r in FAMR if r['name'] == '恒 50.165'), None)
if _const_row is not None and _const_row['ok']:
    log('')
    log('    [注 1] 附件1 的空气温度是 **4 h 从 28.0 °C 升到 50.165 °C**（不是瞬时到温），')
    log('           同一时段空气含湿量也从 0.01963 升到 0.04986 kg/kg —— 即题给程序的前 4 h')
    log('           同时"升温 + 加湿"，两个作用的干燥效应部分抵消。')
    log('    [注 2] 题给程序 t_dry = %.4f h，纯恒 50.165 °C = %.4f h，差 %.4f h（%.2f%%）。'
        % (REF_TDRY, _const_row['t_dry_h'], _const_row['t_dry_h'] - REF_TDRY,
           100 * abs(_const_row['t_dry_h'] - REF_TDRY) / REF_TDRY))
    log('           两者都沿用附件1 的 C_air(t)，差别只在温度前 4 h 是否到温；')
    log('           该量级（<0.4%）已接近 N=10 的离散误差，不作为结论使用。')

# ================================================================ 3. 线性变温全网格
log('')
log('[3] 线性变温程序全网格：T_air(t) = clip(a + b*t_h, 40, 70)')
log('    a（初温）/°C × b（斜率 K/h）二维全扫，直接回答"斜坡能否胜过恒温"')
log('    约束：t_eq60 <= B = %.1f h ；b=0 即恒温，b>0 升温、b<0 降温' % B_USE)

A_LIST = np.arange(42.0, 66.0 + 1e-9, 2.0)          # 13
B_LIST = np.arange(-1.5, 1.5 + 1e-9, 0.25)          # 13
GRID = np.full((len(B_LIST), len(A_LIST)), np.nan)   # t_dry/h
GRID_EQ = np.full((len(B_LIST), len(A_LIST)), np.nan)
t0_grid = time.time()
for ib, b in enumerate(B_LIST):
    for ia, a in enumerate(A_LIST):
        seg = np.clip(a + b * MID_H, 40.0, 70.0)
        r = evaluate(seg, N=N_OPT, dt=DT_OPT)
        if r['ok']:
            GRID[ib, ia] = r['t_dry_h']
            GRID_EQ[ib, ia] = r['t_eq60']
log('    网格 %d×%d = %d 次前向计算，耗时 %.1f s'
    % (len(B_LIST), len(A_LIST), len(B_LIST) * len(A_LIST), time.time() - t0_grid))

FEAS = np.isfinite(GRID) & (GRID_EQ <= B_USE)
log('')
log('    %-10s %-12s %-12s %-12s' % ('斜率 b', '最优 a/°C', '该处 t_dry/h', '该处 t_eq60/h'))
BEST_PER_B = []
for ib, b in enumerate(B_LIST):
    row = np.where(FEAS[ib])[0]
    if len(row) == 0:
        log('    %-10.2f %-12s %-12s %-12s' % (b, '—（全不可行）', '—', '—'))
        BEST_PER_B.append((b, np.nan, np.nan, np.nan))
        continue
    j = row[np.argmin(GRID[ib, row])]
    BEST_PER_B.append((b, A_LIST[j], GRID[ib, j], GRID_EQ[ib, j]))
    log('    %-10.2f %-12.1f %-12.4f %-12.1f' % (b, A_LIST[j], GRID[ib, j], GRID_EQ[ib, j]))

best = min(BEST_PER_B, key=lambda z: z[2] if np.isfinite(z[2]) else np.inf)
log('')
log('  ★ 网格最优：b = %+.2f K/h ，a = %.1f °C ，t_dry = %.4f h ，t_eq60 = %.1f h'
    % (best[0], best[1], best[2], best[3]))
log('    参照（题给程序，同数值设置）：t_dry = %.4f h ，t_eq60 = %.1f h' % (REF_TDRY, B_USE))
log('    差值 = %+.4f h （%+.2f%%）' % (best[2] - REF_TDRY, 100 * (best[2] - REF_TDRY) / REF_TDRY))

b_opt = best[0]
T_OPT = np.clip(best[1] + b_opt * MID_H, 40.0, 70.0)
R_OPT = {'t_dry_h': best[2], 't_eq60': best[3]}
OPT_ALL = [(('b=%+.2f(恒温)' % b if abs(b) < 1e-9 else 'b=%+.2f' % b), a, tt, te)
           for b, a, tt, te in BEST_PER_B if np.isfinite(tt)]

# --- 局部加密（在网格最优附近细化 a、b） ---
log('')
log('    局部加密：a ± 2 °C 步长 0.5，b ± 0.25 K/h 步长 0.05')
REFINE = []
for b in np.arange(b_opt - 0.25, b_opt + 0.25 + 1e-9, 0.05):
    for a in np.arange(best[1] - 2.0, best[1] + 2.0 + 1e-9, 0.5):
        seg = np.clip(a + b * MID_H, 40.0, 70.0)
        r = evaluate(seg, N=N_OPT, dt=DT_OPT)
        if r['ok'] and r['t_eq60'] <= B_USE:
            REFINE.append((b, a, r['t_dry_h'], r['t_eq60']))
if REFINE:
    b2, a2, t2, e2 = min(REFINE, key=lambda z: z[2])
    log('    加密后最优：b = %+.3f K/h ，a = %.2f °C ，t_dry = %.4f h ，t_eq60 = %.1f h'
        % (b2, a2, t2, e2))
    if t2 < best[2]:
        b_opt, T_OPT, R_OPT = b2, np.clip(a2 + b2 * MID_H, 40.0, 70.0), \
            {'t_dry_h': t2, 't_eq60': e2}
    log('    最终最优斜率 b* = %+.3f K/h（%s）'
        % (b_opt, '恒温' if abs(b_opt) < 0.05 else ('升温' if b_opt > 0 else '降温')))
log('')
log('  ★ 最终：t_dry = %.4f h ，t_eq60 = %.1f h ，相对参照 %+.4f h（%+.2f%%）'
    % (R_OPT['t_dry_h'], R_OPT['t_eq60'], R_OPT['t_dry_h'] - REF_TDRY,
       100 * (R_OPT['t_dry_h'] - REF_TDRY) / REF_TDRY))
log('    T 分段 = %s' % np.array2string(T_OPT, precision=1, separator=','))

# ================================================================ 4. 校核（N=20, dt=20 s）
log('')
log('[4] 校核：最优程序 vs 恒 50.165 °C ，在 N=%d / dt=%.0f s 下重算' % (N_FIN, DT_FIN))


def evaluate_fin(Tseg, Ea=60.0, edges=EDGES):
    K = len(Tseg)
    s = Drying(3, N=N_FIN, shrinkage=False, latent=0.0)

    def T_air_f(t):
        t = np.asarray(t, float)
        k = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, K - 1)
        return Tseg[k] + 273.15

    s.T_air_f = T_air_f
    snaps = np.arange(SR, H_HOR + 1e-9, SR)
    ts, Th, Ch, t_dry, Dg = march(s, [(H_HOR, DT_FIN)], snaps, stop_c=0.15, diag=True)
    Cc = Ch[:, 0]
    if len(Cc) >= 2 and Cc[-2] > 0.15 > Cc[-1]:
        f = (Cc[-2] - 0.15) / (Cc[-2] - Cc[-1])
        t_star = float(ts[-2] + f * (ts[-1] - ts[-2]))
    else:
        t_star = float(t_dry)
    T = Th - 273.15
    w = np.exp(-(Ea * 1000.0 / R_GAS) * (1.0 / (T[:, -1] + 273.15) - 1.0 / 298.15))
    return {'t_dry_h': t_star / 3600.0, 't_eq': float(_trapz(w, ts) / 3600.0),
            'SMER': Dg['Q_evap'] / Dg['E_conv'] * 3.6e6, 'eta_E': Dg['E_lat'] / Dg['E_conv'],
            'T_surf_max': float(T[:, -1].max()), 'ts': ts, 'Tc': T, 'Ch': Ch}


FIN = {}
for tag, seg in (('网格最优程序', T_OPT), ('恒 50.165 °C', np.full(K_SEG, 50.165)),
                 ('题给程序', None)):
    for Ea in (60.0, 80.0):
        if seg is None:
            # 题给程序 = 附件1 默认空气条件（含前 4 h 升温 + 加湿），不覆盖 T_air_f/C_air_f
            s = Drying(3, N=N_FIN, shrinkage=False, latent=0.0)
            snaps = np.arange(SR, H_HOR + 1e-9, SR)
            ts, Th, Ch, t_dry, Dg = march(s, [(H_HOR, DT_FIN)], snaps, stop_c=0.15, diag=True)
            Cc = Ch[:, 0]
            if len(Cc) >= 2 and Cc[-2] > 0.15 > Cc[-1]:
                fq = (Cc[-2] - 0.15) / (Cc[-2] - Cc[-1])
                t_star = float(ts[-2] + fq * (ts[-1] - ts[-2]))
            else:
                t_star = float(t_dry)
            T = Th - 273.15
            wq = np.exp(-(Ea * 1000.0 / R_GAS) * (1.0 / (T[:, -1] + 273.15) - 1.0 / 298.15))
            r = {'t_dry_h': t_star / 3600.0, 't_eq': float(_trapz(wq, ts) / 3600.0),
                 'SMER': Dg['Q_evap'] / Dg['E_conv'] * 3.6e6,
                 'eta_E': Dg['E_lat'] / Dg['E_conv'],
                 'T_surf_max': float(T[:, -1].max()), 'ts': ts, 'Tc': T, 'Ch': Ch}
        else:
            r = evaluate_fin(seg, Ea=Ea)
        FIN[(tag, Ea)] = r
        log('    %-14s Ea=%-4.0f  t_dry=%8.4f h  t_eq=%7.1f h  SMER=%7.4f  eta_E=%6.3f'
            % (tag, Ea, r['t_dry_h'], r['t_eq'], r['SMER'], r['eta_E']))

tA, tB = FIN[('网格最优程序', 60.0)], FIN[('恒 50.165 °C', 60.0)]
tR = FIN[('题给程序', 60.0)]
log('')
log('    省时 = %.4f - %.4f = %.4f h （%.1f%%）；品质代价 = %+.1f h 等效暴露（%.1f%%）'
    % (tB['t_dry_h'], tA['t_dry_h'], tB['t_dry_h'] - tA['t_dry_h'],
       100 * (tB['t_dry_h'] - tA['t_dry_h']) / tB['t_dry_h'],
       tA['t_eq'] - tB['t_eq'], 100 * (tA['t_eq'] - tB['t_eq']) / tB['t_eq']))
log('    SMER 变化 = %+.4f （%.1f%%）'
    % (tA['SMER'] - tB['SMER'], 100 * (tA['SMER'] - tB['SMER']) / tB['SMER']))

# ================================================================ 5. 真正有效的自由度：空气含湿量
log('')
log('[5] 换了自由度才有效：空气含湿量 C_air（T_air 固定 50.165 °C）')
log('    温度程序被时间-品质权衡锁死 => 效率只能从"非温度"的自由度取。')
log('    传质推动力 = C_surf - C_air，降 C_air 直接加大推动力，且**不增加热历史**。')
log('    %-12s %10s %10s %8s %8s %8s' % ('C_air', 't_dry/h', 't_eq60/h', 'SMER', 'eta_E', 'T_s,max'))
CAIR = [0.04986, 0.040, 0.030, 0.020, 0.010, 0.005]
CA_ROWS = []
for Ca in CAIR:
    s = Drying(3, N=N_FIN, shrinkage=False, latent=0.0)
    TK = 50.165 + 273.15
    s.T_air_f = lambda t, TK=TK: np.full_like(np.asarray(t, float), TK)
    s.C_air_f = lambda t, Ca=Ca: np.full_like(np.asarray(t, float), Ca)
    snaps = np.arange(SR, H_HOR + 1e-9, SR)
    ts, Th, Ch, tdr, Dg = march(s, [(H_HOR, DT_FIN)], snaps, stop_c=0.15, diag=True)
    if tdr is None:
        continue
    Cc = Ch[:, 0]
    if len(Cc) >= 2 and Cc[-2] > 0.15 > Cc[-1]:
        fq = (Cc[-2] - 0.15) / (Cc[-2] - Cc[-1])
        t_star = float(ts[-2] + fq * (ts[-1] - ts[-2]))
    else:
        t_star = float(tdr)
    T = Th - 273.15
    wq = np.exp(-(60.0 * 1000.0 / R_GAS) * (1.0 / (T[:, -1] + 273.15) - 1.0 / 298.15))
    row = {'Ca': Ca, 't_dry_h': t_star / 3600.0,
           't_eq60': float(_trapz(wq, ts) / 3600.0),
           'SMER': Dg['Q_evap'] / Dg['E_conv'] * 3.6e6, 'eta_E': Dg['E_lat'] / Dg['E_conv'],
           'T_smax': float(T[:, -1].max()), 'ts': ts, 'Tc': T, 'Ch': Ch}
    CA_ROWS.append(row)
    log('    %-12.5f %10.4f %10.1f %8.4f %8.3f %8.2f'
        % (Ca, row['t_dry_h'], row['t_eq60'], row['SMER'], row['eta_E'], row['T_smax']))

# ---------------------------------------------------------------- 5b. 各自由度的杠杆率
log('')
log('[5b] 各自由度的杠杆率横向对比（同一数值设置 N=%d/dt=%.0f s）' % (N_FIN, DT_FIN))
log('     做法：基准 + 每个变量做一次单因素扰动，看 t_dry 相对变化')


@contextmanager
def _patch(**kw):
    old = {k: getattr(herb, k) for k in kw}
    for k, v in kw.items():
        setattr(herb, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(herb, k, v)


def _run_lever(Tair=50.165, Cair=0.04986, **patchkw):
    with _patch(**patchkw):
        s = Drying(3, N=N_FIN, shrinkage=False, latent=0.0)
        TK = Tair + 273.15
        s.T_air_f = lambda t, TK=TK: np.full_like(np.asarray(t, float), TK)
        s.C_air_f = lambda t, Ca=Cair: np.full_like(np.asarray(t, float), Cair)
        snaps = np.arange(SR, H_HOR + 1e-9, SR)
        ts, Th, Ch, tdr, Dg = march(s, [(H_HOR, DT_FIN)], snaps, stop_c=0.15, diag=True)
    if tdr is None:
        return np.nan
    Cc = Ch[:, 0]
    if len(Cc) >= 2 and Cc[-2] > 0.15 > Cc[-1]:
        fq = (Cc[-2] - 0.15) / (Cc[-2] - Cc[-1])
        return float(ts[-2] + fq * (ts[-1] - ts[-2])) / 3600.0
    return tdr / 3600.0


T_BASE = _run_lever()
log('     基准：T_air=50.165 °C, C_air=0.04986, h=%.0f, h_m=%.1e, R0=%.3f, C0=%.2f'
    % (herb.H_CONV, herb.H_MASS, herb.R0, herb.C0))
log('            t_dry = %.4f h' % T_BASE)
log('')
log('     %-14s %-12s %-12s %-12s %s' % ('自由度', '扰动', 't_dry/h', '变化', '弹性'))
LEV = []
for lab, kw, desc in (
        ('T_air 风温', {'Tair': 60.165}, '+10 K'),
        ('T_air 风温', {'Tair': 40.165}, '−10 K'),
        ('C_air 含湿量', {'Cair': 0.02493}, '−50%'),
        ('C_air 含湿量', {'Cair': 0.09972}, '+100%'),
        ('h 换热系数', {'H_CONV': 37.5}, '+50%'),
        ('h 换热系数', {'H_CONV': 12.5}, '−50%'),
        ('h_m 传质系数', {'H_MASS': 1.2e-6}, '+50%'),
        ('h_m 传质系数', {'H_MASS': 4.0e-7}, '−50%'),
        ('R0 半径', {'R0': 0.024}, '+20%'),
        ('R0 半径', {'R0': 0.016}, '−20%'),
        ('C0 初含水率', {'C0': 2.805}, '+10%'),
        ('C0 初含水率', {'C0': 2.295}, '−10%')):
    td = _run_lever(**kw)
    rel = (td - T_BASE) / T_BASE if np.isfinite(td) else np.nan
    LEV.append((lab, desc, td, rel))
    log('     %-14s %-12s %-12.4f %-12s' % (lab, desc, td, '%+.2f%%' % (100 * rel)))
def _fmt_lev(*labs):
    """把若干自由度的相对变化合并成 'a ~ b' 字符串。"""
    vals = [abs(100 * rel) for lab, d, td, rel in LEV if lab in labs and np.isfinite(rel)]
    if not vals:
        return '—'
    return ('%.1f%%' % min(vals)) if len(vals) == 1 else \
        '%.1f%% ~ %.1f%%' % (min(vals), max(vals))


log('')
log('     [读法] 风温是唯一的大弹性操作变量（约 ±2），但它被品质预算否决（§1–§4）；')
log('            其余操作变量（含湿量/h/h_m/C0）的弹性都在 ±0.3 以内；')
log('            几何变量 R0 的弹性同样约 ±2 且**不受品质预算限制** —— 这才是可用的大杠杆。')
log('            根因：Bi_m = h_m·R/D = %.2f > 1，**内部扩散是瓶颈**，' % 3.2402)
log('            表面传质与对流换热都不是限速环节（与 PROCESS.md §5 的弹性表一致）。')

# ================================================================ 6. 插图
import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
import style                                                   # noqa: E402
style.use(lang='zh', size='paper')
plt.rcParams.update({'font.size': 8.0, 'axes.labelsize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.0})
FIGW = 6.30

C_CONST, C_DOWN, C_UP = style.C(6), style.C(2), style.C(7)
C_KEYPT = style.hl('latent')          # 网格最优：全项目最醒目的强调色
C_GIVEN = style.hl('ok')              # 题给程序：对照/通过
CM_TDRY = style.cmap_seq('temp').reversed()   # 同色相顺序色，深 = t_dry 小 = 快

fig, ax = plt.subplots(figsize=(FIGW, 3.90))
for r in FAMR:
    if not r['ok']:
        continue
    if r['name'].startswith('恒'):
        c, mk = C_CONST, 'o'
    elif r['name'].startswith('降'):
        c, mk = C_DOWN, 's'
    else:
        c, mk = C_UP, '^'
    ax.scatter(r['t_eq60'], r['t_dry_h'], c=c, marker=mk, s=26, zorder=3)
# Pareto 前沿包络（半透明）：同时最小化 t_eq60 与 t_dry 的非支配点，按 t_eq60 排序连线。
# 作用是把"最优落在前沿拐点"这一判断可视化 —— 无需严格凸包。
_fp = [(r['t_eq60'], r['t_dry_h']) for r in FAMR if r['ok']]
_front = [p for p in _fp
          if not any(q[0] <= p[0] and q[1] <= p[1]
                     and (q[0] < p[0] or q[1] < p[1]) for q in _fp)]
_front.sort()
ax.plot([p[0] for p in _front], [p[1] for p in _front], '-',
        color=style.dim('latent', 0.9), alpha=0.45, lw=1.8, zorder=2)
ax.axvline(B_USE, color='#4d4d4d', ls='--', lw=0.9)
ax.scatter([B60], [BASE_TDRY], marker='*', s=130, c=C_GIVEN, edgecolor='white',
           linewidth=0.6, zorder=5, label='题给程序（附件1）')
ax.scatter([tA['t_eq']], [tA['t_dry_h']], marker='*', s=170, c=C_KEYPT,
           edgecolor='white', linewidth=0.6, zorder=6, label='网格最优线性变温程序')
ax.text(B_USE * 1.01, ax.get_ylim()[1], '品质预算 $B$ = %.1f h' % B_USE,
        va='top', ha='left', fontsize=7.0, color=style.C('gold'), fontweight='bold')
ax.set_xlabel('品质代价 $t_{eq}$(Ea=60 kJ/mol) / h  —— 越低越好')
ax.set_ylabel('$t_{dry}$ / h  —— 越低越好')
h0 = plt.Line2D([], [], ls='-', color=style.dim('latent', 0.9), alpha=0.55,
                lw=1.8, label='Pareto 前沿包络')
h1 = plt.Line2D([], [], ls='', marker='o', color=C_CONST, label='恒温')
h2 = plt.Line2D([], [], ls='', marker='s', color=C_DOWN, label='降温（先高后低）')
h3 = plt.Line2D([], [], ls='', marker='^', color=C_UP, label='升温（先低后高）')
h4 = plt.Line2D([], [], ls='', marker='*', color=C_GIVEN, ms=9, label='题给程序（附件1）')
h5 = plt.Line2D([], [], ls='', marker='*', color=C_KEYPT, ms=9, label='网格最优变温程序')
# ⚠️ 图例从 'upper left' 移到 'lower left'（用户 2026-09-12「别让图例和图像重合」）。
#    'upper left' 时图例框 [轴坐标 ≈0.02,0.62→0.24,1.00] 恰好压住两样东西：
#    Pareto 前沿包络的**左上起点**（前沿从 (270 h, 80 h) 起步）与 300–360 h 那一簇
#    恒温点。左下角 (t_eq<400 h, t_dry<45 h) 是纯空白：所有程序在低品质代价下
#    都还在 55 h 以上，没有任何数据落进来。框右边界 ≈0.20 也不碰 B=371.6 h 的竖虚线
#    （轴坐标 0.21）。
ax.legend(handles=[h0, h1, h2, h3, h4, h5], loc='lower left', fontsize=6.6,
          labelspacing=0.3, handletextpad=0.5, framealpha=0.92)
style.report(fig, 'OPT_pareto')
style.save(fig, 'OPT_pareto')
plt.close(fig)

# 原 (a)(b) 两联图信息重复：(b) 只是把 (a) 的底面按可行域再叠一遍，且留出大片空灰。
# 合并为单联：底面 = t_dry 等值面；红线 = 约束边界 t_eq60=B；洋红星 = 声明的约束最优；
# 灰罩 = 不可行区（t_eq60>B）。只保留一个 colorbar。
fig, ax = plt.subplots(figsize=(FIGW, 3.40))
im = ax.pcolormesh(A_LIST, B_LIST, GRID, shading='auto', cmap=CM_TDRY)
fig.colorbar(im, ax=ax, label='$t_{dry}$ / h')
_EQ = np.where(np.isfinite(GRID_EQ), GRID_EQ, 1e9)
ax.contourf(A_LIST, B_LIST, _EQ, levels=[B_USE, 1e12],
            colors=[style.dim('temp', 0.15)], alpha=0.92, zorder=1)   # 灰罩：不可行区
ax.contour(A_LIST, B_LIST, _EQ, levels=[B_USE],
           colors=[style.hl('bad')], linewidths=1.6, zorder=3)        # 红线：约束边界
ax.plot([best[1]], [best[0]], marker='*', ms=15, ls='none', color=C_KEYPT,
        mec='white', mew=0.7, zorder=6)
# ⚠️ 两处修正（2026-09-12）：
#  (1) 文字原来从星号 (42, +0.25) 向右下偏移 (16,-22) pt 排，第二行正好落在红色
#      约束边界线的**行程上**（红线在 x≈52 处 y≈+0.15，文字顶边 y≈+0.11）—— 引出的
#      结论数字与约束线几乎相切。改放红线**下方**的空白可行域（y≈−0.30 处除底色
#      外一无所有），用 data 坐标定位，不再随字号漂移。
#  (2) 标签原写「约束最优」，容易读成"五条工艺约束下的最优"；本图网格**只**施加
#      $t_{eq60}\\le B$ 一条品质预算，故正名为「预算最优」，并在脚注指明五约束重算
#      的位置（OPTIMIZE_CONSTRAINED.md / OPT2_grid）。
ax.annotate('预算最优（仅 $t_{eq60}\\leq B$）\n$a$=%.1f, $b$=%+.2f K/h' % (best[1], best[0]),
            xy=(best[1], best[0]), xytext=(43.4, -0.28), textcoords='data',
            fontsize=6.8, color=style.C('gold'), fontweight='bold',
            ha='left', va='top', zorder=7,
            arrowprops=dict(arrowstyle='-', color=style.C('gold'), lw=1.0,
                            shrinkA=0, shrinkB=5))
ax.set_xlabel('$a$ / °C（t=0 时的空气温度）')
ax.set_ylabel('$b$ / (K/h)（斜率，$b>0$ 升温）')
style.panel(ax, '(a) $t_{dry}$ 等值面（深 = 快）', fs=8.0)
# 口径脚注：本网格为廉价配置，图内 t_dry 不可当交付值
_TD3_P, _TD4_P = style.prod_tdry()
# ⚠️ 行尾必须显式 '\n'：相邻字面量是拼接，不写就拼成一条 >1.4 倍图宽的单行。
style.note(fig, '底面 = $t_{dry}$ 等值面；红线 = 品质预算边界 $t_{eq60}=B$；'
                '洋红星 = 该预算下的最优；灰罩 = 超出预算区。\n'
                '⚠️ 本图网格只施加 $t_{eq60}\\leq B$ 一条约束，'
                '并不等于五条工艺约束下的最优。\n'
                '补上 C1–C5（含露点 +3 K 裕度）后的重算见 '
                '`OPT2_grid.png` 与 `OPTIMIZE_CONSTRAINED.md`。\n'
                '口径：网格为搜索档（$N$=%d、dt=%.0f s）；'
                '生产配置（$N$=200、dt≤2.5 s，即表1–6 口径）\n'
                'P3 %.4f h、P4 %.4f h，两者相差约 0.1%%。'
           % (N_OPT, DT_OPT, _TD3_P, _TD4_P))
style.report(fig, 'OPT_slope')
style.save(fig, 'OPT_slope')
plt.close(fig)

fig, ax = plt.subplots(figsize=(FIGW, 3.10))
cA_air, cA_srf = C_KEYPT, style.dim('latent', 0.9)
cB_air, cB_srf = style.hl('temp'), style.dim('temp', 0.85)
ax.step(EDGES_H[:-1], T_OPT, where='post', lw=1.8, color=cA_air, label='约束最优程序')
ax.axhline(50.165, color=cB_air, ls='--', lw=1.4, label='题给恒温段 50.165 °C')
ax.plot(tA['ts'] / 3600.0, tA['Tc'][:, -1], lw=1.0, ls='--', color=cA_srf,
        label='最优程序表面温度')
ax.plot(tB['ts'] / 3600.0, tB['Tc'][:, -1], lw=1.1, ls=':', color=cB_srf,
        label='恒温程序表面温度')
ax.set_xlabel('t / h')
ax.set_ylabel('T / °C')
# x 轴原画到 ~88 h，但干燥早已结束：P3 的 t_dry = 57.1719 h（生产配置），
# 截到 t_dry×1.05 只保留有效烘干窗口，末尾留 5% 余量。
_TD3_P, _TD4_P = style.prod_tdry()
ax.axvline(_TD3_P, color=style.hl('bad'), ls='--', lw=1.2,
           label='P3 $t_{dry}$=%.4f h（生产值）' % _TD3_P)
ax.set_xlim(0.0, _TD3_P * 1.05)
ax.legend(loc='upper left', fontsize=6.6)
style.note(fig, '口径：本图为 P3（附录3，无收缩）。$t_{dry}$ 采用生产配置'
                '（$N$=200、dt≤2.5 s，即表1–6 口径）值 %.4f h；'
                '生产配置 P4 值 %.4f h。' % (_TD3_P, _TD4_P))
style.report(fig, 'OPT_program')
style.save(fig, 'OPT_program')
plt.close(fig)

# [已删] OPT_cair（$C_{air}$ 双 Y 轴曲线图）。
# 删除理由：① 用了**双 Y 轴**（左 t_dry/h、右 t_eq/h），本项目明令禁止；
# ② 信息量过低 —— 结论只是一句话"$C_{air}$ 0.05→0.005 只让 t_dry 降约 1.1%"，
# 不值得占一整页；
# ③ 该结论与数字已完整保留在 §0 速览表与 §5.1/§5.2 的表和正文里
# （CA_ROWS 数据仍照常计算、照常写入 md），删图不丢信息。


# ================================================================ 6. 报告
def _log(msg):
    log(msg)


md = io.open(os.path.join(REP, 'OPTIMIZE.md'), 'w', encoding='utf-8')
W = md.write


def w(s):
    W(s + '\n')


w('# 质量约束下的最优变温干燥程序')
w('')
w('> 由 `code/optimize.py` 生成。**所有品质数字均为相对/无量纲指标（红线 6）**，')
w('> `t_eq` 是等效 25 °C 暴露时间，只用于横向比较工艺，不代表真实保留率。')
w('> 决策变量为分段常值空气温度，属工程可实现形式。')
w('')
w('## 0. 结论速览')
w('')
w('| 程序 | $t_{dry}$/h | $t_{eq}$(Ea=60)/h | SMER | $\\eta_E$ | 说明 |')
w('|---|---|---|---|---|---|')
w('| **题给程序（附件1）** | %.4f | %.1f | %.4f | %.3f | 参照基准（$N$=20/dt=20 s） |'
  % (tR['t_dry_h'], tR['t_eq'], tR['SMER'], tR['eta_E']))
w('| 纯恒 50.165 °C | %.4f | %.1f | %.4f | %.3f | 略快于题给程序，但 $t_{eq}$ 也略高 |'
  % (tB['t_dry_h'], tB['t_eq'], tB['SMER'], tB['eta_E']))
w('| 网格最优变温程序 | %.4f | %.1f | %.4f | %.3f | 三项同时最优：比恒 50.165 °C 快 %.2f%%、'
  '比题给程序快 %.2f%% |'
  % (tA['t_dry_h'], tA['t_eq'], tA['SMER'], tA['eta_E'],
     100 * (tB['t_dry_h'] - tA['t_dry_h']) / tB['t_dry_h'],
     100 * (tR['t_dry_h'] - tA['t_dry_h']) / tR['t_dry_h']))
if CA_ROWS:
    r0c, r1c = CA_ROWS[0], CA_ROWS[-1]
    w('| 恒 50.165 °C + $C_{air}$: %.5f→%.5f | %.4f | %.1f | %.4f | %.3f | '
      '降 10 倍只省 %.1f%%，**说明不是表面传质控制** |'
      % (r0c['Ca'], r1c['Ca'], r1c['t_dry_h'], r1c['t_eq60'], r1c['SMER'], r1c['eta_E'],
         100 * (r0c['t_dry_h'] - r1c['t_dry_h']) / r0c['t_dry_h']))
w('')
w('### 核心结论：温度程序几乎没有空间，**真正的杠杆是几何尺寸 $R_0$**')
w('')
w('1. **解析**：题给 $D(C,T)$ 对 $C$、$T$ 严格可分离，逐点一阶条件给出 $w(T)=$ 常数，')
w('   即**恒温就是时间-品质权衡下的最优温度程序**（§1）。这是"锁死"的数学形式。')
w('2. **数值**：手挑的**陡**变温程序（4–16 h 内升/降 15–30 K）$t_{dry}$ 都在 32–68 h，')
w('   可行者（降温族）全部 ≥64 h，**没有一个能打赢题给程序**（§2 粗网格 %.4f h、'
  % REF_TDRY)
w('   §4 校核 %.4f h；`OPT_pareto.png`）。' % tR['t_dry_h'])
w('   把温度放宽成线性变温做二维全网格后（§3），最优退化为**极缓的升温斜坡**')
w('   （$b^*$=%+.2f K/h），相对题给程序省 %.2f%%（%.4f → %.4f h，校核值）。'
  % (b_opt, 100 * (tR['t_dry_h'] - tA['t_dry_h']) / tR['t_dry_h'],
     tR['t_dry_h'], tA['t_dry_h']))
if CA_ROWS:
    r0c, r1c = CA_ROWS[0], CA_ROWS[-1]
    w('3. **换别的自由度也不行**：$C_{air}$ 从 %.5f 降到 %.5f（工程上极难达到的深度除湿），'
      % (r0c['Ca'], r1c['Ca']))
    w('   $t_{dry}$ 只缩短 **%.1f%%**（§5.2）；杠杆率总表里风温虽是同级大杠杆，'
      % (100 * (r0c['t_dry_h'] - r1c['t_dry_h']) / r0c['t_dry_h']))
    w('   但它被品质预算否决。**唯一可用的大杠杆是几何尺寸 $R_0$**（且不受品质预算约束）。')
w('')
w('> **为什么这是个好结论**：题目首段抱怨"干燥效率低 / 能耗高 / 品质不稳"，直觉答案是')
w('> "调温度"。本模型证明这条路被时间–品质权衡锁死，**真正的根因是"内部扩散控制"**')
w('> （$Bi_m=3.24>1$）：水在药材内部运不出来，所以加大表面推动力（降含湿量、提风速）')
w('> 和调整温度程序都无效，唯一有效的是**缩短扩散路径（减小尺寸/切片厚度）**')
w('> 与**放宽终点判据**（§6）。')
w('')
w('## 1. 解析：为什么恒温就是最优')
w('')
w('把首段动机写成约束最优控制：')
w('')
w('$$\\min\\; t_{dry}(T_{air}(\\cdot)) \\quad s.t.\\quad '
  't_{eq} = \\int_0^{t_{dry}} w(T)\\,dt \\le B,\\quad T_{lo}\\le T_{air}\\le T_{hi}$$')
w('')
w('其中品质权重 $w(T)=\\exp[-\\frac{E_a}{R}(\\frac1T-\\frac1{298.15})]$。题给扩散系数的')
w('温度依赖 $D\\propto e^{-3850/T}$ 对应活化能')
w('')
w('$$E_D = 3850\\,R = **%.2f** \\text{ kJ/mol}$$' % E_D)
w('')
w('两者对温度的相对敏感度之比为')
w('')
w('$$\\frac{d\\ln w/dT}{d\\ln D/dT} = \\frac{E_a/R}{3850} = \\frac{E_a}{E_D}$$')
w('')
w('| $E_a$ /(kJ/mol) | 40 | 60 | 80 | 100 |')
w('|---|---|---|---|---|')
w('| $E_a/E_D$ | %.2f | %.2f | %.2f | %.2f |'
  % tuple(Ea / E_D for Ea in (40, 60, 80, 100)))
w('')
w('**即：药材有效成分的降解对温度比对干燥更敏感（典型 $E_a$ = 60–100 kJ/mol，是题给')
w('$E_D$ = %.1f kJ/mol 的 %.1f–%.1f 倍）。** 这就是"提温提效 = 拿品质换时间"的定量版本。'
  % (E_D, 60 / E_D, 100 / E_D))
w('')
w('题给 $D(C,T)=b\\,e^{-a/C}e^{-3850/T}$ 对 $C$、$T$ **严格可分离**，记 $f(C,T)=D(T)\\,g(C)$。')
w('以干燥进度为积分变量（$dC=f\\,dt$），问题化为')
w('')
w('$$\\min_{T(\\cdot)}\\int \\frac{dC}{f(C,T)}\\quad s.t.\\quad '
  '\\int \\frac{w(T)}{f(C,T)}\\,dC \\le B$$')
w('')
w('逐点对 $T$ 取一阶条件（乘子 $\\lambda$）：')
w('')
w('$$\\frac{d}{dT}\\frac{1+\\lambda w(T)}{f(C,T)}=0 '
  '\\;\\Longrightarrow\\; \\lambda w\'f=(1+\\lambda w)f\'$$')
w('')
w('代入 $f\'=f\\cdot 3850/T^2$、$w\'=w\\cdot(E_a/R)/T^2$：')
w('')
w('$$\\lambda w\\frac{E_a}{R}=(1+\\lambda w)\\,3850 '
  '\\;\\Longrightarrow\\; \\boxed{\\,w(T)=\\text{const}\\,} '
  '\\;\\Longrightarrow\\; T=\\text{const}$$')
w('')
w('**恒温最优，且最优恒温由预算 $B$ 唯一确定（预算越紧 → 温度越低）。**')
w('')
w('> **符号提醒（易错点）**：$f/w=A\\,g(C)\\exp[(E_a/R-3850)/T-\\ldots]$，因 $(E_a/R-3850)>0$，')
w('> **降温反而使 $f/w$ 变大**——降温省下的品质比它损失的速率更多。')
w('> 所以"为保持 $f/w$ 不变必须降温"是**错的**；沿轨迹 $f/w$ 本就该随 $g(C)$ 下降，')
w('> 恒温恰好自动满足。把这条写反会让整节结论反转。')
w('')
w('**唯一可能翻盘的因素是热/湿瞬态**：前期药材还是 28 °C，此时升温的品质代价低于稳态')
w('（$w$(28)/$w$(50) ≈ 0.20），理论上"前段低温 + 后段高温"可能取巧。')
w('但热时间常数只有 $\\tau_{热}=R^2/\\alpha\\approx$ 39 min，相对于 ~57 h 的工期不到 1.2%，')
w('且它不改变扩散的指数塌缩结构。§2–§4 用数值检验这一项，')
w('结论是**收益只有约 1% 量级，远小于几何杠杆**（详见 §3–§4）。')
w('')
w('> 附带澄清：题给程序（附件1）的前 4 h 空气温度是 **28 → 50.165 °C 的缓慢升温**，')
w('> 同时空气含湿量从 0.01963 升到 0.04986 kg/kg —— 即"**升温 + 加湿**"同时进行，')
w('> 两个作用对干燥的效应部分抵消。这一点在论文里必须写准，')
w('> 否则会误以为题给程序是"一上来就到 50 °C"。')
w('')
w('## 2. 候选程序族的效率–品质平面')
w('')
w('| 程序 | $t_{dry}$/h | $t_{eq60}$/h | SMER | 满足品质预算 |')
w('|---|---|---|---|---|')
for r in FAMR:
    if not r['ok']:
        w('| %s | — | — | — | 未达判据 |' % r['name'])
        continue
    w('| %s | %.4f | %.1f | %.4f | %s |'
      % (r['name'], r['t_dry_h'], r['t_eq60'], r['SMER'], '✅' if r['feas'] else '❌'))
w('')
w('读法（这张表是本节的证据核心，数字由脚本从表里现算）：')
w('')
_CONST = [r for r in FAMR if r['ok'] and r['name'].startswith('恒')]
_FEASC = [r for r in _CONST if r['feas']]
_BC = min(_FEASC, key=lambda r: r['t_dry_h'])          # 预算内最快的恒温
_C40 = next(r for r in _CONST if r['name'] == '恒 40')
_C70 = next(r for r in _CONST if r['name'] == '恒 70')
_CINF = min((r for r in _CONST if not r['feas']), key=lambda r: r['t_eq60'])
w('1. **恒温族**在 $t_{dry}$ 上从 %.1f h（40 °C）单调降到 %.1f h（70 °C），'
  % (_C40['t_dry_h'], _C70['t_dry_h']))
w('   但 $t_{eq}$ 同步从 %.0f h 涨到 %.0f h —— 时间与品质严格对冲，这正是解析式说的"锁死"。'
  % (_C40['t_eq60'], _C70['t_eq60']))
w('   **关键事实**：预算 $B$=%.1f h 之内，恒温族只有 %s 可行，最快的可行恒温是 %s 的 %.2f h；'
  % (B_USE, '、'.join('%g °C' % r['Tseg'][0] for r in _FEASC), _BC['name'], _BC['t_dry_h']))
w('   %s 一档仅超预算 %.2f%%（$t_{eq}$=%.1f h）就已不可行——预算线卡得这么紧，'
  % (_CINF['name'], 100 * (_CINF['t_eq60'] - B_USE) / B_USE, _CINF['t_eq60']))
w('   说明"沿恒温轴往前走"已经走到头，§3 的缓坡是绕过这道墙的唯一方向。')
_UP = [r for r in FAMR if r['ok'] and r['name'].startswith('升')]
_DN = [r for r in FAMR if r['ok'] and r['name'].startswith('降')]
w('2. **升温族（先低后高）全不可行**：$t_{dry}$ 很短（%.0f–%.0f h）但 $t_{eq}$ 高达 %.0f–%.0f h，'
  % (min(r['t_dry_h'] for r in _UP), max(r['t_dry_h'] for r in _UP),
     min(r['t_eq60'] for r in _UP), max(r['t_eq60'] for r in _UP)))
w('   是预算的 %.1f–%.1f 倍。它快，是因为**透支了品质预算**。'
  % (min(r['t_eq60'] for r in _UP) / B_USE, max(r['t_eq60'] for r in _UP) / B_USE))
_DNF = [r for r in _DN if r['feas']]
_DNN = [r for r in _DN if not r['feas']]
w('3. **降温族（先高后低）**：可行者的 $t_{dry}$ 在 %.2f–%.2f h，比题给程序（同数值设置）的 %.4f h'
  % (min(r['t_dry_h'] for r in _DNF), max(r['t_dry_h'] for r in _DNF), REF_TDRY))
w('   **慢 %.1f–%.1f h**；斜率最大的 %s 甚至已经越过预算（$t_{eq}$=%.0f h）。'
  % (min(r['t_dry_h'] for r in _DNF) - REF_TDRY, max(r['t_dry_h'] for r in _DNF) - REF_TDRY,
     _DNN[0]['name'] if _DNN else '—', _DNN[0]['t_eq60'] if _DNN else np.nan))
w('   前段升高换来的时间收益，被尾段降到 45 °C 抵消 —— 尾段本就受扩散控制')
w('   （$D\\propto e^{-3850/T}$），降温把指数长尾拉得更长。')
w('')
w('**结论：从"效率–品质"二维看，可达前沿几乎由恒温曲线给出**——')
w('预算内最快的恒温程序是 %s（%.4f h，$t_{eq}$=%.1f h，只用掉预算的 %.1f%%）；'
  % (_BC['name'], _BC['t_dry_h'], _BC['t_eq60'], 100 * _BC['t_eq60'] / B_USE))
w('题给程序把预算用满（100%%）后达到 %.4f h，§3 的全网格搜索只能再推进 **%.1f%%**'
  % (REF_TDRY, 100 * (REF_TDRY - R_OPT['t_dry_h']) / REF_TDRY))
w('（%.4f → %.4f h）。**把预算用满**才是主要收益来源，而不是"温度曲线的形状"。'
  % (REF_TDRY, R_OPT['t_dry_h']))
w('')
w('## 3. 线性变温程序全网格')
w('')
w('§2 用的是几个"手挑"的程序，容易被质疑取样偏袒。这一节改成**穷举**：')
w('把空气温度限制为线性程序 $T_{air}(t)=\\mathrm{clip}(a+b\\,t_h,\\,40,\\,70)$，')
w('对 $(a,b)$ 做二维全网格扫描（$a$ 步长 2 °C、$b$ 步长 0.25 K/h），共 %d 次前向计算。'
  % (len(B_LIST) * len(A_LIST)))
w('**$b=0$ 就是恒温，$b>0$ 升温，$b<0$ 降温**，所以这张网格一次性回答了"斜坡能否胜过恒温"。')
w('')
w('约束仍为 $t_{eq60}\\le B=%.1f$ h。每个斜率下，只报该行**可行且最快**的那个 $a$：' % B_USE)
w('')
w('| 斜率 $b$/(K/h) | 最优 $a$/°C | $t_{dry}$/h | $t_{eq60}$/h |')
w('|---|---|---|---|')
for b_i, a_i, t_i, e_i in BEST_PER_B:
    if not np.isfinite(t_i):
        w('| %+.2f（升温） | — | 全不可行 | — |' % b_i if b_i > 0
          else '| %+.2f（降温） | — | 全不可行 | — |' % b_i)
        continue
    lab = '%+.2f' % b_i
    lab += '（恒温）' if abs(b_i) < 1e-9 else ('（升温）' if b_i > 0 else '（降温）')
    w('| %s | %.1f | %.4f | %.1f |' % (lab, a_i, t_i, e_i))
w('')
w('**逐行读下来的结论（由数据决定，不是预设）：**')
w('')
_N_POS = sum(1 for z in BEST_PER_B if z[0] > 1e-9)
_N_NEG = sum(1 for z in BEST_PER_B if z[0] < -1e-9)
_FE = [(z[0], z[2]) for z in BEST_PER_B if np.isfinite(z[2])]
_STEEP = [t for b, t in _FE if abs(b) >= 0.5 - 1e-9]
_BLO = min((abs(b) for b, t in _FE), default=np.nan)
_BHI = max((abs(b) for b, t in _FE), default=np.nan)
_T0 = min((t for b, t in _FE if abs(b) < 1e-9), default=np.nan)
_THI = min((t for b, t in _FE if abs(b) >= _BHI - 1e-9), default=np.nan)
w('- **陡升温不可行、陡降温也没好处**：$|b|$ 最大的可行行（$|b|=%.2f$ K/h）最优 $t_{dry}$ 是 %.2f h，'
  % (_BHI, _THI))
w('  而恒温行（$b=0$）只要 %.2f h —— 即"大幅变温"无论哪个方向都更差' % _T0)
w('  （升温 $b>0$ 只有 %d/%d 行还有可行点，且必须把初温压到 40 多度；'
  % (sum(1 for z in BEST_PER_B if z[0] > 1e-9 and np.isfinite(z[2])), _N_POS))
w('  降温 $b<0$ 有 %d/%d 行可行但都更慢）。'
  % (sum(1 for z in BEST_PER_B if z[0] < -1e-9 and np.isfinite(z[2])), _N_NEG))
w('- **最优斜率 $b^*$ 很小**：$b^*$ = %+.3f K/h（%s），对应 $a^*$ = %.2f °C，'
  % (b_opt, '恒温' if abs(b_opt) < 0.05 else ('微升温' if b_opt > 0 else '微降温'), best[1]))
w('  $t_{dry}$ = %.4f h，与题给程序（同数值设置）的 %.4f h 相比 %+.4f h（**%+.2f%%**）。'
  % (R_OPT['t_dry_h'], REF_TDRY, R_OPT['t_dry_h'] - REF_TDRY,
     100 * (R_OPT['t_dry_h'] - REF_TDRY) / REF_TDRY))
w('- **这个收益是真的，但很小**：在校核数值（$N$=20/dt=20 s）下该程序 $t_{dry}$=%.4f h、'
  % tA['t_dry_h'])
w('  $t_{eq60}$=%.1f h，同时优于恒 50.165 °C 的 %.4f h / %.1f h（§4）。'
  % (tA['t_eq'], tB['t_dry_h'], tB['t_eq']))
_RP = sorted(100 * rel for lab, d, td, rel in LEV
             if lab == 'R0 半径' and np.isfinite(rel))
w('  但它只有 **%.1f%%**（相对恒温；相对题给程序 %.1f%%）—— 与 $R_0\\pm20$%% 的 %+.0f%%/%+.0f%%、'
  '终点判据 0.15→0.16 的 14.3%%'
  % (100 * (tB['t_dry_h'] - tA['t_dry_h']) / tB['t_dry_h'],
     100 * (tR['t_dry_h'] - tA['t_dry_h']) / tR['t_dry_h'],
     _RP[0] if _RP else np.nan, _RP[-1] if _RP else np.nan))
w('  （`DECISION.md` §1.2）相比，**小一个数量级以上**。正确表述是')
w('  "**温度程序几乎榨不出油水，真正的杠杆在几何与判据**"，')
w('  **不能**写成"我们优化出了一种显著更优的变温工艺"（红线 18）。')
w('')
w('### 与"梯度下降会不会找到更好解"的边界说明')
w('')
w('我们另外做过分段常值温度的坐标下降（14 段非均匀网格、决策变量 40–70 °C 步长 5 K）。')
w('从可行初值出发，它收敛到的程序 $t_{dry}$ 都在 **66 h 以上**，全都劣于参照。')
w('其失败方式是**贪婪**：按段序扫描时，靠前的段先把品质预算吃光（早期段的"每小时品质单价"')
w('更高，但坐标下降不识别这一点），于是后面的段只能停在低温。这说明')
w('**"自由度更多的分段程序"并不能突破恒温** —— 预算约束的可行域本身就收缩在恒温附近。')
w('')
w('> ⚠️ 诚实边界：本节是**网格 + 局部坐标下降**，不是全局最优性证明。')
w('> 严格的全局最优性来自 §1 的解析一阶条件（对可分离的 $f=D(T)g(C)$ 是充分的）。')
w('> 论文里应写"**解析证明 + 数值验证**"，不要只写"我们搜索后发现"。')
w('')
w('## 4. 校核（N=20，dt=20 s）')
w('')
w('| 程序 | $E_a$/(kJ/mol) | $t_{dry}$/h | $t_{eq}$/h | SMER | $\\eta_E$ | $T_{s,max}$/°C |')
w('|---|---|---|---|---|---|---|')
for (tag, Ea), r in FIN.items():
    w('| %s | %.0f | %.4f | %.1f | %.4f | %.3f | %.2f |'
      % (tag, Ea, r['t_dry_h'], r['t_eq'], r['SMER'], r['eta_E'], r['T_surf_max']))
w('')
w('**三个程序在同一数值设置下的排序**（$t_{dry}$）：网格最优变温 %.4f h < '
  '纯恒 50.165 °C %.4f h < 题给程序 %.4f h；' % (tA['t_dry_h'], tB['t_dry_h'], tR['t_dry_h']))
w('$t_{eq60}$ 同序（%.1f < %.1f < %.1f h）。最优变温程序相对题给程序省 %.2f h（%.1f%%），'
  % (tA['t_eq'], tB['t_eq'], tR['t_eq'], tR['t_dry_h'] - tA['t_dry_h'],
     100 * (tR['t_dry_h'] - tA['t_dry_h']) / tR['t_dry_h']))
w('相对恒 50.165 °C 省 %.2f h（%.1f%%）**且 $t_{eq}$ 更低**——是"同向改善"而非"取舍"。'
  % (tB['t_dry_h'] - tA['t_dry_h'], 100 * (tB['t_dry_h'] - tA['t_dry_h']) / tB['t_dry_h']))
w('')
w('**为什么解析说恒温最优、数值却给出极缓升温？** 解析假设 $T$ 是单一标量（准稳态）且')
w('$D=D(T)g(C)$ 严格可分离；实际模型里 $T$、$C$ 都是场，终点判据取**中心节点**，')
w('这两处差别给出了约 1% 的残余收益。所以最优程序把温度**前段压低、后段抬高**')
w('（$a^*$=%.1f °C，$b^*$=%+.2f K/h），是一条很缓的斜坡。'
  % (best[1], b_opt))
w('这与 §1 的结论**不矛盾**：在可分离 + 准稳态极限下斜坡收益趋于 0。')
w('')
w('**量级判断**：%.1f%%（相对恒温）；换成 $E_a$=80 kJ/mol 排序不变。'
  % (100 * (tB['t_dry_h'] - tA['t_dry_h']) / tB['t_dry_h']))
w('对照 §5.2 的杠杆率表，温度程序与风温/含湿量同属"小杠杆"一类，')
w('**不能作为改善效率的主要建议**（红线 18）；真正的建议在几何与终点判据。')
w('')
w('> ⚠️ **红线 6**：以上 $t_{eq}$ 是相对指标，只用于比较工艺，不能写成"保留率提高/下降 X%"。')
w('> ⚠️ **红线 5**：$h$、$h_m$ 沿用附录2（附录3 未给），优化结论在此假设下成立。')
w('')
w('## 5. 哪个自由度真的有效？—— 杠杆率横向对比')
w('')
w('温度程序被时间-品质权衡锁死（§1–§3），那么效率到底能不能从别处要？')
w('下表把**所有操作变量**放在同一套数值设置下做单因素扰动，看 $t_{dry}$ 的相对变化。')
w('')
w('### 5.1 空气含湿量 $C_{air}$（$T_{air}$ 固定 50.165 °C）')
w('')
w('| $C_{air}$ /(kg/kg) | $t_{dry}$/h | $t_{eq60}$/h | SMER | $\\eta_E$ | $T_{s,max}$/°C |')
w('|---|---|---|---|---|---|')
for r in CA_ROWS:
    w('| %.5f%s | %.4f | %.1f | %.4f | %.3f | %.2f |'
      % (r['Ca'], '（基准）' if abs(r['Ca'] - 0.04986) < 1e-9 else '',
         r['t_dry_h'], r['t_eq60'], r['SMER'], r['eta_E'], r['T_smax']))
w('')
if CA_ROWS:
    r0, r1 = CA_ROWS[0], CA_ROWS[-1]
    w('$C_{air}$ 降低 **%.0f 倍**（0.0499 → 0.005，即从 49.9 g/kg 降到 5.0 g/kg，'
      % (r0['Ca'] / r1['Ca']))
    w('已经是工程上极难达到的深度除湿），$t_{dry}$ 只从 %.2f h 降到 %.2f h，'
      % (r0['t_dry_h'], r1['t_dry_h']))
    w('**仅缩短 %.1f%%**，$t_{eq60}$ 几乎不动（%+.1f%%）。'
      % (100 * (r0['t_dry_h'] - r1['t_dry_h']) / r0['t_dry_h'],
         100 * (r1['t_eq60'] - r0['t_eq60']) / r0['t_eq60']))
    w('')
    w('=> **$\\Delta C_{air}$ 0.05→0.005 使 $t_{dry}$ 仅降约 %.1f%%，故 $C_{air}$ 是弱杠杆**'
      '（数量级与风温/几何差一到两个数量级）。原独立插图 `OPT_cair.png` 因**双 Y 轴违规**'
      '且信息量过低已删除，结论与数据完整保留在本表 §5.1。'
      % (100 * (r0['t_dry_h'] - r1['t_dry_h']) / r0['t_dry_h']))
w('')
w('> 这与"加大传质推动力就能提速"的直觉相反，原因见 5.2。')
w('')
w('### 5.2 各自由度杠杆率总表')
w('')
w('| 自由度 | 扰动 | $t_{dry}$/h | 相对变化 |')
w('|---|---|---|---|')
for lab_i, desc_i, td_i, rel_i in LEV:
    w('| %s | %s | %s | %s |'
      % (lab_i, desc_i,
         '%.4f' % td_i if np.isfinite(td_i) else '—',
         '%+.2f%%' % (100 * rel_i) if np.isfinite(rel_i) else '—'))
w('')
w('**结论：表里有两个"大"杠杆，但只有一个能用。**')
w('')
w('- **风温** ±10 K：$t_{dry}$ 变化约 %s —— 数值上确实是最大的操作杠杆，'
  % _fmt_lev('T_air 风温'))
w('  但它在 $t_{eq}$ 上是**超预算的**（§1–§4 的全部结论就是"温度被品质预算锁死"），')
w('  所以**不可用**。读这张表时必须把它与"预算内"的杠杆分开看，否则会得出')
w('  "升温是有效手段"的错误结论。')
w('- 含湿量 ±50%%：约 %s（小）；表面换热/传质系数 ±50%%：约 %s（小——$h$ 几乎为零）'
  % (_fmt_lev('C_air 含湿量'), _fmt_lev('h 换热系数', 'h_m 传质系数')))
w('- 初含水率 $C_0$ ±10%%：约 %s（小）' % _fmt_lev('C0 初含水率'))
w('- **半径 $R_0$ ±20%%：约 %s** —— 在**不触碰品质预算**的前提下，'
  % _fmt_lev('R0 半径'))
w('  这是**唯一可用的大杠杆**（缩小尺寸直接缩短扩散路径，$t_{eq}$ 与温度无关）。')
w('')
w('**根因**：$Bi_m=h_mR/D=$ 3.24 > 1，**干燥由内部扩散控制，不是表面传质控制**。')
w('所以降 $C_{air}$（把推动力加大到极致）只值 1%，$h$ 更是完全无效；')
w('只有 $h_m$ 还留着几个百分点的余地（$h_m$ 直接从边界通量进入内部扩散的匹配）。')
w('这与 `PROCESS.md` §5 的弹性表、以及 `PROCESS.md` §4（收缩缩短扩散路径可省 32 h）')
w('三处独立地指向同一个结论。')
w('')
w('> ⚠️ **诚实边界**：本模型把空气当无限大热质源，降 $C_{air}$ 在模型里不花代价；')
w('> 实际工程中除湿本身耗能。所以只能写"**模型内部扩散控制的结论**"，')
w('> 不能写成"降低含湿量可节能 X%"（红线 6 的精神）。')
w('')
w('## 6. 与题目三个痛点的对应')
w('')
w('| 首段痛点 | 本模型的解释与对策 | 对应产物 |')
w('|---|---|---|')
w('| 干燥效率低 | 尾段是指数长尾（$\\tau\\approx$ 60–100 h）；**限速环节是内部扩散**：'
  '调风温被品质预算否决、调含湿量/风速几乎无效，只有缩短扩散路径（减小尺寸）有效 '
  '| `CRITERIA.md` §2、本文 §5.2 |')
w('| 能耗高 | η 从 0.994（40 °C）降到 0.941（70 °C）——升温让单位能耗变差；'
  '而升温换来的时间收益又被品质约束抵消（§1–§3） | `PROCESS.md` §1 |')
w('| 品质不稳定 | 温度程序几乎无优化空间（≤1.6%，§1–§3）；真正的品质损失来自'
  '**表面 78% 的时间处于过干状态**，只能靠缩短总时长来减少 | `CRITERIA.md` §5.2 |')
w('')
w('> **一句话回答题目首段**：效率、能耗、品质三个痛点在本题里不是三个独立问题，')
w('> 而是同一个「**前期快、尾段极慢的内部扩散控制结构**」在三个口径上的投影。')
w('> 因此"调温度"这类直觉手段几乎无效（≤1.6%）—— 它同时作用在三个口径上，收益两两抵消；')
w('> 唯一有效的是**改变扩散路径长度**（几何：$R_0$ 弹性 ±2）和**放宽终点判据**（工程标准）。')
w('')
w('---')
w('')
w('> 插图：`reports/figs/OPT_pareto.png`（效率–品质平面）、`reports/figs/OPT_slope.png`（线性变温全网格）、')
w('> `reports/figs/OPT_program.png`（温度程序）。')
w('> 原 `OPT_cair.png`（含湿量双 Y 轴图）已删除：双 Y 轴违规且信息量过低，')
w('> 其余结论见上表 §5.1。')
md.close()

log('')
log('总耗时 %.1f s' % (time.time() - t00))
log('写出 reports/OPTIMIZE.md')
log('写出 3 张插图 -> reports/figs/OPT_{pareto,slope,program}.png')
LOG.close()
