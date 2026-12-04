# -*- coding: utf-8 -*-
"""水分状态细分 · 无量纲群 · 长时渐近 · 可靠性口径（创新章 R/P/Q/V 实施稿）

读 `results/G0.npz`（**只读**）与 `reports/UQ.md` 的已发布统计量，
不跑求解器、不改动交付文件（`results/result1-4.xlsx`、`reports/ROUTE_G0.md` 均不受影响）。

产出：
  reports/WATER_STATES.md
  reports/WATER_STATES.log
  reports/figs/WATER_states.png / .pdf

对应 `reports/创新补强_调研.md` 的条目：
  R  多孔介质内部水的相态细分（用户点名，第一优先）
  P  无量纲群与 Luikov 数
  Q  长时渐近：第一特征根与"经典正规状态不成立"的否定性结论
  V  可靠性（机会约束）口径的烘干时长

⚠️ 本文件里的 p（幂律指数）口径与 `创新补强_调研.md` §R 数据5 的**探索性数值不同**：
那里疑似用逐点 ∂C/∂t 作速率且口径不自洽，本次统一为"体积失水速率 dW/dt 对
参考含水率取双对数斜率"，**以本文件为准**。
"""
from __future__ import annotations

import io
import os
import sys
from math import erf, sqrt

import numpy as np
from scipy.special import j0, j1
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import style                                                      # noqa: E402
from herb import props                                            # noqa: E402

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
LOG = io.open(os.path.join(REP, 'WATER_STATES.log'), 'w', encoding='utf-8')
NPZ = os.path.join(ROOT, 'results', 'G0.npz')

# ------------------------------------------------------------------ 常数
R0 = 0.02                 # m     药材半径
H_CONV = 25.0             # W/(m^2·K)
H_MASS = 8.0e-7           # m/s   对流传质系数
T_HEAT = 323.15           # K     恒温段料温（50 °C）
T_PRE = 301.15            # K     预热段起始料温（28 °C）
C_AIR = 0.04986           # kg/kg P3 尾段炉内空气含水率（ROUTE_G0.md）
C_G = 0.32                # kg/kg 玻璃化含水率（团队 §10 状态图反演；**借来参数**）
C_CRIT = 0.15             # kg/kg 题目判据
A3, A4 = 0.45, 0.30       # 附录3 / 附录4 的 D 公式常数 a
RGAS = 8.314
ED_K = 3850.0             # 附录3/4 的 E_a/R（K）


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


def D_of(c, T=T_HEAT, a=A3, b=2.4e-3):
    """附录3/4 经验式 D = b·e^(−a/C)·e^(−E/RT)"""
    c = np.asarray(c, float)
    return b * np.exp(-a / np.maximum(c, 1e-12)) * np.exp(-ED_K / np.asarray(T, float))


def alpha_of(c, prob=3):
    """热扩散系数 α = k(C)/(ρ(C)·cp(C))（附录3/4 物性只依赖 C，α 与 T 无关）"""
    rho, cp, k, _ = props(prob, np.asarray(c, float), T_HEAT)
    return k / (rho * cp)


def lambda1(Bi):
    """圆柱第三类边界首特征根：λ·J₁(λ) = Bi·J₀(λ)"""
    return brentq(lambda L: L * j1(L) - Bi * j0(L), 1e-10, 2.4048255577 - 1e-9)


def derive_dG(c):
    return A3 * RGAS * T_HEAT / np.asarray(c, float)


# ------------------------------------------------------------------ 读存量场
z = np.load(NPZ, allow_pickle=True)
T3, C3 = z['ts23'], z['C23']
T4, C4 = z['ts4'], z['C4']
RG = z['r'][::10]                     # 21 个输出节点，单位**米**（0 … 0.02）
TDRY3 = float(z['t_dry3']) / 3600.0
TDRY4 = float(z['t_dry4']) / 3600.0
assert abs(RG[-1] - R0) < 1e-12, 'r 的单位应为本项目约定的米'

# 顶点中心 FVM 的**精确**单元体积权重 ∝ ∫2πr dr（比梯形法在 r=0 处更准）
EDGES = np.concatenate([[0.0], 0.5 * (RG[:-1] + RG[1:]), [RG[-1]]])
VOL = 0.5 * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
assert abs(VOL.sum() - R0 ** 2 / 2) < 1e-18


def idx(t, t_h):
    """时刻 t_h（h）在录制序列里的下标（夹到合法区间）"""
    return min(max(int(np.searchsorted(t, t_h * 3600.0)), 0), len(t) - 1)


def dry_rho(c, prob=3):
    """干物质密度 ρ_d = ρ(C)/(1+C)"""
    rho, _, _, _ = props(prob, np.asarray(c, float), T_HEAT)
    return rho / (1.0 + np.asarray(c, float))


def water(t, C, prob=3):
    """水账本：各时刻剩余水占总初值之比（干物质守恒口径 ∫ρ_d·C·2πr dr）"""
    W = np.array([np.sum(dry_rho(C[i], prob) * C[i] * VOL) for i in range(len(t))])
    return W / W[0], W


def cross(t, y, thr):
    """线性插值求 y = thr 的首个穿越时刻 / h"""
    y = np.asarray(y, float)
    k = int(np.argmax(y <= thr))
    if k == 0 or not (y[0] > thr):
        return float('nan')
    return (t[k - 1] + (thr - y[k - 1]) * (t[k] - t[k - 1]) / (y[k] - y[k - 1])) / 3600.0


W3, _ = water(T3, C3, 3)
W4, _ = water(T4, C4, 4)
CB3 = np.array([np.sum(C3[i] * VOL) / VOL.sum() for i in range(len(T3))])


def rate_dW(t, W):
    r = np.zeros_like(t)
    r[1:-1] = -(W[2:] - W[:-2]) / (t[2:] - t[:-2])
    return r


RATE3 = rate_dW(T3, W3)

# ---------------------------------------------------------------- R 数据1 结合能
A_RT3 = A3 * RGAS * T_HEAT          # J/mol
GRID_C = [2.55, 1.00, A3, C_G, C_CRIT, 0.05]
E_ACT0 = ED_K * RGAS / 1000.0       # kJ/mol

# ---------------------------------------------------------------- R 数据3 阈值
THRESH = {}
for tag, t, C, a in (('P3', T3, C3, A3), ('P4', T4, C4, A4)):
    for loc, col in (('表面', -1), ('中心', 0)):
        THRESH[(tag, loc)] = (cross(t, C[:, col], a),
                              cross(t, C[:, col], C_G),
                              cross(t, C[:, col], C_CRIT))

# ---------------------------------------------------------------- R 数据4 尾段
CC3 = C3[:, 0] - C_AIR
S3 = np.zeros_like(T3)
S3[1:-1] = -(np.log(CC3[2:]) - np.log(CC3[:-2])) / (T3[2:] - T3[:-2])
S_H = S3 * 3600.0                   # 1/h
TAIL_T = [6, 12, 24, 36, 48, 57]
TAIL = [(Th, S_H[max(idx(T3, Th), 1)], C3[idx(T3, Th), 0]) for Th in TAIL_T]

D_CRIT = float(D_of(C_CRIT))
D_005 = float(D_of(0.05))
D_RATIO = D_CRIT / D_005

BI3 = float(H_MASS * R0 / D_of(2.55))                 # 附录3，恒温段口径
BI2 = float(H_MASS * R0 / props(1, 2.55, T_HEAT)[3])  # 附录2（与参考件 3.24 一致）
BI_T3 = H_CONV * R0 / float(props(3, 2.55, T_HEAT)[2])
LAM3 = lambda1(BI3)
LAM2 = lambda1(BI2)
LAM_INF = 2.4048255577
LAM_INF2 = LAM_INF ** 2

DEFF_RATIO = {}
for _tag, _lam2 in (('%.3f' % BI3, LAM3 ** 2), ('%.3f' % BI2, LAM2 ** 2)):
    DEFF_RATIO[_tag] = [S3[max(idx(T3, Th), 1)] * R0 ** 2 / _lam2
                        / float(D_of(C3[idx(T3, Th), 0])) for Th in TAIL_T]
_R3 = DEFF_RATIO['%.3f' % BI3]
_R2 = DEFF_RATIO['%.3f' % BI2]

# ---------------------------------------------------------------- R 数据5 幂律
def plaw(ref, rate):
    li = np.log(np.maximum(ref, 1e-12))
    lr = np.log(np.maximum(rate, 1e-30))
    p = np.full(len(ref), np.nan)
    for i in range(1, len(ref) - 1):
        if rate[i] > 0 and li[i + 1] != li[i - 1]:
            p[i] = (lr[i + 1] - lr[i - 1]) / (li[i + 1] - li[i - 1])
    return p


def p_cross_trend(ref, p, lo=0.20, hi=1.60):
    """去噪后的 p=1 趋势穿越点。

    ⚠️ 直接找相邻两点的符号变化**不可用**：早段（C>2.2，几乎不失水）dW/dt 是
    两个大数相减，p 被噪声放大到 2–60；中段还有一个浅谷。故先在
    C∈[lo,hi] 窗口内用 ln C 的二次趋势拟合，再解 p=1。
    返回 (穿越点, 是否在窗口内有解)。
    """
    m = np.isfinite(p) & (ref >= lo) & (ref <= hi)
    if m.sum() < 8:
        return float('nan'), False
    x = np.log(ref[m])
    c = np.polyfit(x, p[m], 2)
    rt = np.roots([c[0], c[1], c[2] - 1.0])
    rt = [float(np.exp(r.real)) for r in rt if abs(r.imag) < 1e-9 and lo <= np.exp(r.real) <= hi]
    return (rt[0] if rt else float('nan')), bool(rt)


PLAW_LEVELS = (1.60, 1.00, 0.50, 0.17)
PLAW = {}
for name, ref in (('中心', C3[:, 0]), ('r/R=0.5', C3[:, 10]),
                  ('体积平均', CB3), ('表面', C3[:, -1])):
    _p = plaw(ref, RATE3)
    PLAW[name] = tuple(_p[int(np.nanargmin(np.abs(ref - lv)))] for lv in PLAW_LEVELS) \
        + p_cross_trend(ref, _p)
P_CROSS = [v[4] for v in PLAW.values() if np.isfinite(v[4])]

# ---------------------------------------------------------------- P 无量纲群
LU = []
for c in (2.55, 1.00, C_CRIT):
    al = float(alpha_of(c, 3))
    LU.append((c, al, float(D_of(c, T_HEAT)), R0 ** 2 / float(D_of(c, T_HEAT)) / 3600.0,
               float(D_of(c, T_PRE)), float(D_of(c, T_PRE)) / al))
AL3 = float(alpha_of(2.55, 3))
TAU_HEAT = R0 ** 2 / AL3
FO_T_END = AL3 * TDRY3 * 3600.0 / R0 ** 2
FO_T_PRE = AL3 * 1800.0 / R0 ** 2

# ---------------------------------------------------------------- V 可靠性口径
# ⚠️ uq.py **未保存逐样本系综**，只有 UQ.md §2 的已发布统计量 → 只能由汇总量反推。
#    下表逐字抄自 reports/UQ.md §2（均值/标差/5%/95%），标称值由 npz 复核。
UQ_TABLE = [('P3', 'A', 57.281, 0.782, 56.223, 58.649),
            ('P3', 'B', 57.983, 6.212, 49.492, 68.229),
            ('P3', 'C', 58.500, 6.237, 49.760, 68.979),
            ('P4', 'A', 50.872, 0.307, 50.467, 51.421),
            ('P4', 'B', 51.488, 5.393, 44.124, 60.609),
            ('P4', 'C', 52.532, 5.442, 44.812, 62.032)]
NOM = {'P3': TDRY3, 'P4': TDRY4}
Z95, Z99 = 1.6448536269514722, 2.3263478740408408
REL = []
for _tag, _lay, _mu, _sd, _q05, _q95 in UQ_TABLE:
    _z = (NOM[_tag] - _mu) / _sd
    REL.append((_tag, _lay, _mu, _sd, _q95, _mu + Z95 * _sd, _mu + Z99 * _sd,
                0.5 * (1.0 + erf(_z / sqrt(2.0)))))
REL_B = {r[0]: r for r in REL if r[1] == 'B'}
REL_A = {r[0]: r for r in REL if r[1] == 'A'}

# D 的精度需求：OAT（UQ.md §2.1）D×0.8/1.2 → 69.87 / 48.79 h（P3）
OAT_LO, OAT_HI, OAT_SPAN = 69.87, 48.79, 21.08
H_PER_PCT = OAT_SPAN / 40.0            # D 每 1% 偏差值多少 h（一阶外推）
S_D_NEED = 2.0 / H_PER_PCT             # 要 ±2 h 的半宽 ⟹ D 需要多准（%）

LOG.write('P3 t_dry=%.4f h  P4 t_dry=%.4f h\n' % (TDRY3, TDRY4))
for k, v in THRESH.items():
    LOG.write('  %s %s  a/Cg/0.15 = %.3f / %.3f / %.3f h\n' % (k[0], k[1], v[0], v[1], v[2]))
for name in PLAW:
    LOG.write('  p[%s] @1.6/1.0/0.5/0.17 = %.2f/%.2f/%.2f/%.2f  p=1@%s\n'
              % ((name,) + tuple(PLAW[name][:4])
                 + (('%.2f' % PLAW[name][4]) if np.isfinite(PLAW[name][4]) else 'n/a',)))
LOG.write('lambda1: Bi=%.4f -> %.5f ; Bi=%.4f -> %.5f ; inf -> %.5f\n'
          % (BI3, LAM3, BI2, LAM2, LAM_INF))
for r in REL:
    LOG.write('  %s-%s mean %.3f sd %.3f q95 %.3f q99n %.3f conf(nom) %.3f\n'
              % (r[0], r[1], r[2], r[3], r[4], r[6], r[7]))

# ================================================================== 画图
style.use(lang='zh', size='paper', grid=True)
import matplotlib.pyplot as plt                                  # noqa: E402

RAMP = style.ramp('moist', 4)        # 自由水 → 结合水 → 玻璃态 → 达标（越后越醒目）

fig = plt.figure(figsize=(6.30, 3.20))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.36)

# ---- (a) C 轴上的水分状态梯级 + ΔG_bind/RT
ax = fig.add_subplot(gs[0, 0])
XL, XR = 0.042, 2.75
for x0, x1, kk, txt, ly in ((XL, C_CRIT, 3, '达标\n$C<0.15$', 0.045),
                            (C_CRIT, C_G, 2, '玻璃态\n束缚水', 0.045),
                            (C_G, A3, 1, '结合水', 0.26),
                            (A3, XR, 0, '自由水\n$C>a$', 0.045)):
    ax.axvspan(x0, x1, color=RAMP[kk], alpha=0.12 + 0.085 * kk, lw=0, zorder=0)
    ax.text(np.sqrt(x0 * x1), ly, txt, ha='center', va='bottom', fontsize=5.8,
            color='#444444', linespacing=1.15)
# 窄带（结合水）标签抬高，加一条引线指回自己的色带，免得和「玻璃态束缚水」粘成一行
ax.plot([np.sqrt(C_G * A3)] * 2, [0.045 + 0.055, 0.255], color='#9a9a9a', lw=0.6,
        zorder=1)
for xv, cc in ((C_CRIT, style.C('gold')), (C_G, '#8a8a8a'), (A3, style.hl('moist'))):
    ax.axvline(xv, color=cc, lw=1.0, ls='--', zorder=1)
for xv, tx, cc in ((C_CRIT, '0.15', style.C('gold')),
                   (C_G, '$C_g$=0.32', '#8a8a8a'),
                   (A3, '$a_{P3}$=0.45', style.hl('moist'))):
    ax.text(xv, 0.985, tx, rotation=90, fontsize=5.8, ha='right', va='top',
            color=cc, fontweight='bold')
ax.text(A4, 0.045, '$a_{P4}$', rotation=90, fontsize=5.8, ha='right', va='bottom',
        color='#9a9a9a')          # 数值 0.30 在图注里给出，避免和曲线/ΔG 标注打架

axt = ax.twinx()
_cg = np.logspace(np.log10(XL), np.log10(XR), 400)
axt.plot(_cg, A3 / _cg, color=style.hl('moist'), lw=1.7, zorder=4)
axt.set_yscale('log')
axt.set_ylim(0.12, 30)
axt.set_yticks([0.1, 1.0, 10.0])
axt.set_ylabel(r'$\Delta G_{bind}/(RT)=a/C$', color=style.hl('moist'), fontsize=7.0)
axt.tick_params(axis='y', colors=style.hl('moist'), labelsize=6.2)
axt.grid(False)
for xv, yv, tx, dy in ((A3, 1.0, r'$\Delta G=RT$', 7), (C_CRIT, 3.0, r'$\Delta G=3RT$', -12)):
    axt.plot([xv], [yv], marker='o', ms=5.5, mfc=style.C('gold'), mec='white',
             mew=1.1, zorder=6)
    axt.annotate(tx, xy=(xv, yv), xytext=(5, dy), textcoords='offset points',
                 fontsize=5.9, color=style.C('gold'), fontweight='bold')
ax.set_xscale('log')
ax.set_xlim(XL, XR)
ax.set_ylim(0, 1.0)
ax.set_yticks([])
ax.set_xlabel('含水率 $C$ /(kg/kg)')
ax.grid(False)
ax.set_title('(a) 水分状态梯级（界限全部来自题目给定数据）', fontsize=7.0, pad=6)
ax.set_xticks([0.05, 0.1, 0.15, 0.5, 1.0, 2.55])
ax.set_xticklabels(['0.05', '0.1', '0.15', '0.5', '1', '2.55'], fontsize=6.2)

# ---- (b) 三处位置的状态时间线
ax2 = fig.add_subplot(gs[0, 1])
ROWS = [('P3 中心', T3, C3[:, 0], A3, TDRY3),
        ('P3 表面', T3, C3[:, -1], A3, TDRY3),
        ('P4 中心', T4, C4[:, 0], A4, TDRY4)]
for j, (lab, t, c, a, tend) in enumerate(ROWS):
    tt = [0.0, cross(t, c, a), cross(t, c, C_G), cross(t, c, C_CRIT), tend]
    segs = sorted([(tt[0], tt[1], 0), (tt[1], tt[2], 1),
                   (tt[2], tt[3], 2), (tt[3], tt[4], 3)], key=lambda s: s[0])
    y = len(ROWS) - 1 - j
    for x0, x1, kk in segs:
        if not np.isfinite(x0) or not np.isfinite(x1) or x1 <= x0:
            continue
        ax2.barh(y, x1 - x0, left=x0, height=0.5, color=RAMP[kk],
                 edgecolor='white', lw=0.7, zorder=3)
    ax2.plot([tt[3]], [y], marker='o', ms=5.0, mfc=style.C('gold'), mec='white',
             mew=1.0, zorder=6)
    ax2.text(tt[3] + 1.6, y, '%.2f h' % tt[3], fontsize=6.0, va='center',
             color=style.C('gold'), fontweight='bold')
    ax2.text(-1.0, y, lab, fontsize=6.6, va='center', ha='right', color='#333333')
ax2.set_yticks([])
ax2.set_xlim(0, 64)
ax2.set_xticks(np.arange(0.0, 61.0, 10.0))
ax2.set_ylim(-0.55, 2.7)
ax2.set_xlabel('时间 / h')
ax2.axvline(TDRY3, color=style.C('gold'), lw=0.9, ls=':', zorder=2)
ax2.set_title('(b) 各位置跨越三条界限的时刻（金点 = 判据 $C$=0.15）', fontsize=7.0, pad=6)

style.note(fig, '两栏色阶（浅 → 深）：自由水 → 结合水 → 玻璃态束缚水 → 达标 $C<0.15$。\n'
                '$\\Delta G_{bind}$ 是对题目给定 $D=b\\,e^{-a/C}e^{-E/RT}$ 的重读（零新参数）；'
                '四个界限里只有 $C_g$=0.32 是借来参数（团队状态图反演）。', y=0.0)
style.note(fig, 'P4 的 $a_{P4}$=0.30 < $C_g$=0.32 $\\Rightarrow$ 玻璃线（21.66 h）略早于结合线（22.86 h），\n'
                '中间夹一个 1.2 h 的窄段。数据：results/G0.npz（生产配置 N=200）。', y=-0.055)
style.save(fig, 'WATER_states')
style.audit(fig)
plt.close(fig)

# ================================================================== 写 md
L = []
w = L.append
w('# 水分状态细分 · 无量纲群 · 长时渐近 · 可靠性口径（R/P/Q/V 实施稿）')
w('')
w('> 📌 **现行权威文档 · 创新章 R/P/Q/V 的数字来源** ｜ 入口索引：`reports/README_当前状态.md` ｜ '
  '生成：`code/water_states.py`')
w('> 全部数字读自 `results/G0.npz`（**只读**）与 `reports/UQ.md` 的已发布统计量；'
  '**不跑求解器，不改动交付文件**。')
w('> 上游方案：`reports/创新补强_调研.md`（本稿是它的实施版）。')
w('> 图：`figs/WATER_states.png`（(a) 水分状态梯级 (b) 各位置跨界限时刻）。')
w('')
w('---')
w('')
w('## 0. 五条硬数字（可直接抄进摘要 / 结论）')
w('')
w('| # | 结论 | 数字 | 出处 |')
w('|---|---|---|---|')
w('| 1 | **判据线落在"结合态"区，不在自由水区** | $C$=0.15 处 $\\Delta G_{bind}=3.00\\,RT$；'
  '总活化能 40.1 vs 起始 32.5 kJ/mol（**+23%**） | §1.2 |')
w('| 2 | **水的账本极度前置** | 前 22 h（占 38% 时间）脱掉 **84.4%** 的水；'
  '后 35 h（62% 时间）只再脱 **5.2 个百分点** | §1.3 |')
w('| 3 | **温度场比湿度场快 11–270 倍** ⟹ "准稳态热场"是量纲事实 | '
  '$Lu=D/\\alpha$ = 0.039（预热口径）– 0.093（恒温口径）；'
  '$\\tau_{热}$ = 0.77 h = $t_{dry}$ 的 **1.3%** | §2.2 |')
w('| 4 | **经典"正规状态单一指数尾段"在本题不成立** | 判据点附近 $D$ 跨 **403 倍**；'
  '尾段时间常数 5.6 → 94.5 h；剖面是**前沿型**而非 $J_0$ 模态 | §3.2 |')
w('| 5 | **标称 57.17 h 排产只有约 45%% 的达标把握** | 要 95%% 把握应排 **%.1f h**（B 层，'
  '比标称多 11 h / **+19%%**）；99%% 需 %.1f h | §4.2 |'
  % (REL_B['P3'][4], REL_B['P3'][6]))
w('')
w('> 1–4 相互印证：判据落在**最难脱的那部分水**所在的相态区，$D\\propto e^{-a/C}$ 在该区间坍缩 403 倍 '
  '⟹ 尾段极慢由**水分状态**决定，而非设备能力（$h$ 的 OAT 摆幅仅 0.03 h，见 `UQ.md` §2.1）。')
w('')
w('---')
w('')
w('# 1 · R：多孔介质内部水的相态细分')
w('')
w('> 用户 2026-09-12 点名："多孔介质内部水的相变状态细分……要用实际数据说话"。')
w('> 本节全部数字来自存量场 `results/G0.npz`，**除 $C_g$ 一格已标注外不引入任何借来参数**。')
w('')
w('## 1.1 命题与推导：把 $a$ 从拟合常数读成物理量')
w('')
w('题目附录 3/4 给的是一支 Arrhenius 型经验式 $D=b\\,e^{-a/C}e^{-E/(RT)}$。'
  '把它**重读**成"迁移性 = 分子迁移性 × 结合态修正"：')
w('')
w('$$D=\\underbrace{b\\,e^{-E/(RT)}}_{D_0:\\ \\text{分子迁移性}}'
  '\\cdot\\exp\\!\\left[-\\frac{\\Delta G_{bind}(C)}{RT}\\right]'
  '\\;\\Longrightarrow\\;'
  '\\boxed{\\ \\Delta G_{bind}(C)=\\frac{aRT}{C}\\ }$$')
w('')
w('⟹ 经验常数 $a$ **不是拟合出来的杂乱参数，它就是"附加结合能恰好等于热能"的那一点**'
  '（$C=a\\iff\\Delta G_{bind}=RT$，是恒等式；见图 (a) 的 $\\Delta G=RT$ 金点）。'
  '$aRT=%.0f$ J/mol（$T$=%.2f K，附录3 的 $a$=%.2f）。' % (A_RT3, T_HEAT, A3))
w('')
w('**四条界限与它们的出处（关键：只有一格是借来的）**')
w('')
w('| 状态 | 界限 | 界限从哪来 | 迁移性含义 | 参数性质 |')
w('|---|---|---|---|---|')
w('| **自由水** | $C>a$ | **题目给定 $D$ 公式里的常数 $a$** | $\\Delta G_{bind}<RT$，接近分子本征迁移性 | ✅ 题目给定 |')
w('| **结合水** | $C_g<C<a$ | $a$ 与 $C_g$ 之间 | $\\Delta G_{bind}=1\\!\\sim\\!1.4\\,RT$，被结合能调制 | ✅ / ⚠️ |')
w('| **玻璃态束缚水** | $0.15<C<C_g$ | **附件2 的 $R(t)$**（状态图反演） | 基质玻璃化，迁移性再被**基质冻结** | ⚠️ $C_g$ 借来 |')
w('| **达标** | $C<0.15$ | **题目判据** | — | ✅ 题目给定 |')
w('')
w('**结构价值**：$\\Delta G_{bind}$ 由题目给定公式精确读出，$C_g$ 只有一格来自外部 —— '
  '这把 §10 的玻璃化从"独立一章的借参数理论"收编为**水分状态梯级上的一格**，'
  '两块创新章不再打架：主线解出 $C(r,t)$ → 状态细分给出梯级 → 玻璃化是梯级的一级 → 判据落在最下面一格。')
w('')
w('## 1.2 数据 1 · 结合能阶梯')
w('')
w('| $C$ /(kg/kg) | ' + ' | '.join('**%.2f**' % c if c in (A3, C_CRIT) else '%.2f' % c
                                  for c in GRID_C) + ' |')
w('|---|' + '---|' * len(GRID_C))
w('| $\\Delta G_{bind}$ /(kJ/mol) | ' + ' | '.join(
    ('**%.2f**' % (derive_dG(c) / 1000.0)) if c in (A3, C_CRIT)
    else ('%.2f' % (derive_dG(c) / 1000.0)) for c in GRID_C) + ' |')
w('| 以 $RT$ 计 | ' + ' | '.join(
    ('**%.2f**' % (derive_dG(c) / (RGAS * T_HEAT))) if c in (A3, C_CRIT)
    else ('%.2f' % (derive_dG(c) / (RGAS * T_HEAT))) for c in GRID_C) + ' |')
w('| 总活化能 $E+\\Delta G$ /(kJ/mol) | ' + ' | '.join(
    ('**%.1f**' % (E_ACT0 + derive_dG(c) / 1000.0)) if c in (A3, C_CRIT)
    else ('%.1f' % (E_ACT0 + derive_dG(c) / 1000.0)) for c in GRID_C) + ' |')
w('')
w('**读法**：判据线 0.15 落在**结合态**区（$\\Delta G\\approx3RT$），总活化能从 32.5 抬到 '
  '**40.1 kJ/mol（+23%）**。这是本条的物理洞见：**烘干时长由最难脱的那部分水的相态决定**，'
  '不是设备能力决定的 —— 与"$h$ 不敏感（OAT 摆幅 0.03 h）"、'
  '"$Bi_m$ 后期进入强内部扩散控制（2.84→34，`DIAGNOSTICS.md` §1）"两条**互相独立**的结论三方印证。')
w('')
w('## 1.3 数据 2 · 水账本（P3，干物质守恒口径）')
w('')
w('$\\rho_d=\\rho(C)/(1+C)$，逐时刻作 $\\int\\rho_d C\\,2\\pi r\\,dr$（顶点中心 FVM 的精确单元体积权重）：')
w('')
w('| $t$ /h | 8 | 22 | 35 | 48 | 57 |')
w('|---|---|---|---|---|---|')
w('| 剩余水占比 | ' + ' | '.join('%.1f%%' % (100 * W3[idx(T3, Th)])
                                for Th in (8, 22, 35, 48, 57)) + ' |')
w('')
w('⟹ **前 22 h（38%% 的时间）脱掉 %.1f%% 的水；后 35 h（62%% 的时间）只再脱 %.1f 个百分点**。'
  % (100 * (1 - W3[idx(T3, 22)]), 100 * (W3[idx(T3, 22)] - W3[idx(T3, 57)])))
w('这是"尾段极慢"的**水的账本**版本：不是曲线难看，是剩下的水**分层地**变难脱。')
w('')
w('P4 同口径（附录4，$a$=0.30）：')
w('')
w('| $t$ /h | 8 | 22 | 35 | 48 | %.2f |' % TDRY4)
w('|---|---|---|---|---|---|')
w('| 剩余水占比 | ' + ' | '.join('%.1f%%' % (100 * W4[idx(T4, Th)])
                                for Th in (8, 22, 35, 48, TDRY4)) + ' |')
w('')
w('## 1.4 数据 3 · 三条界限的穿越时刻（两个物性口径都给）')
w('')
w('| 口径 | 位置 | 自由→结合 $C=a$ | 玻璃化 $C_g$=%.2f | 判据 $C$=%.2f |' % (C_G, C_CRIT))
w('|---|---|---|---|---|')
for tag, a in (('P3（附录3，$a$=%.2f）' % A3, A3), ('P4（附录4，$a$=%.2f）' % A4, A4)):
    for loc in ('表面', '中心'):
        v = THRESH[(tag[:2], loc)]
        c0 = '%.2f h' % v[0]
        c1 = '%.2f h' % v[1]
        c2 = ('**%.4f h**' % v[2]) if loc == '中心' else ('%.2f h' % v[2])
        w('| %s | %s | %s | %s | %s |' % (tag if loc == '表面' else '', loc, c0, c1, c2))
w('')
w('**三条读法**：')
w('')
w('1. **中心判据穿越时刻 ≡ $t_{dry}$**：P3 %.4f h、P4 %.4f h，与 `ROUTE_G0.md` 交付值**逐位一致** —— '
  '这不是巧合：判据是"$C<0.15$ 处处成立"，而中心恒为最湿点'
  '（`DIAGNOSTICS.md` §0：全部 14050 + 3049 个快照上 $C_{\\max}-C_{中心}\\le10^{-9}C_0$）。'
  % (THRESH[('P3', '中心')][2], THRESH[('P4', '中心')][2]))
w('2. **表面早 8–9 h 就进入玻璃态**（P3 %.2f h、P4 %.2f h）：与团队 §10 的"表面 8.0 h 跨玻璃线"同量级。'
  % (THRESH[('P3', '表面')][1], THRESH[('P4', '表面')][1]))
w('3. ⚠️ **P4 的两个上限阈值几乎重合**：$a$=0.30（**题目给定 $D$ 公式**）vs $C_g$=0.32'
  '（**团队独立反演的状态图**）—— 两条互相独立的资料给出一致的水分值，是一条漂亮的交叉印证；'
  '代价是 P4 的"结合水"区间被压成 1.2 h 的窄缝（见图 (b) 下排）。')
w('')
w('## 1.5 数据 4 · 尾段自减速（同时是 Q 条的实证）')
w('')
w('$s=-\\mathrm{d}\\ln(C_{中心}-C_{air})/\\mathrm{d}t$，$C_{air}$=%.5f（P3 尾段炉内空气含水率）：' % C_AIR)
w('')
w('| $t$ /h | ' + ' | '.join('%d' % x for x in TAIL_T) + ' |')
w('|---|' + '---|' * len(TAIL_T))
w('| $C_{中心}$ | ' + ' | '.join('%.3f' % x[2] for x in TAIL) + ' |')
w('| $s$ /(1/h) | ' + ' | '.join('%.4f' % x[1] for x in TAIL) + ' |')
w('| $1/s$ /h | ' + ' | '.join(
    ('**%.1f**' % (1.0 / x[1])) if x[0] == 57 else ('%.1f' % (1.0 / x[1])) for x in TAIL) + ' |')
w('')
w('- **$D$ 在判据点附近跨 %.0f 倍**：$D(0.15)$=%.3e vs $D(0.05)$=%.3e m²/s（附录3、$T$=%.2f K）'
  '⟹ 尾段**不存在**单一指数衰减，**不能**用闭式渐近公式"糊"出 %.2f h。'
  % (D_RATIO, D_CRIT, D_005, T_HEAT, TDRY3))
w('- 尾段时间常数从 6 h 的 **%.1f h** 涨到 57 h 的 **%.1f h**（**%.0f 倍**）—— '
  '这是"尾段极慢"的数学形式，也是 §1.3 水账本的微分版本。'
  % (1.0 / TAIL[0][1], 1.0 / TAIL[-1][1], (1.0 / TAIL[-1][1]) / (1.0 / TAIL[0][1])))
w('- **"有效扩散系数"近似为常数**：$D_{eff}:=sR^2/\\lambda_1^2$ 与中心含水率处 $D$ 之比')
w('')
w('| $\\lambda_1$ 的 Bi 口径 | ' + ' | '.join('%d h' % x for x in TAIL_T) + ' |')
w('|---|' + '---|' * len(TAIL_T))
w('| 自洽 $Bi_m$=%.3f（$\\lambda_1$=%.4f） | ' % (BI3, LAM3)
  + ' | '.join('%.3f' % x for x in _R3) + ' |')
w('| 附录2 $Bi_m$=%.3f（$\\lambda_1$=%.4f） | ' % (BI2, LAM2)
  + ' | '.join('%.3f' % x for x in _R2) + ' |')
w('')
w('自洽口径下比值稳定在 **%.2f–%.2f**；改用附录2 的 $Bi_m$ 则降到 %.2f–%.2f。'
  '两种口径都给出"**比值近似常数**"这一可写进论文的定量关系，'
  '差别只是常数的值（≈%.1f vs ≈%.1f），取决于用哪个 $Bi_m$ 定 $\\lambda_1$。'
  % (min(_R3), max(_R3), min(_R2), max(_R2), sum(_R3) / 6, sum(_R2) / 6))
w('')
w('## 1.6 数据 5 · 速率幂律指数（含一条**否决**）')
w('')
w('以**体积失水速率** $R=-\\mathrm{d}W/\\mathrm{d}t$ 对各参考含水率取双对数斜率 '
  '$p=\\mathrm{d}\\ln R/\\mathrm{d}\\ln C$：')
w('')
w('| 参考含水率取自 | $p$ @1.60 | $p$ @1.00 | $p$ @0.50 | $p$ @0.17 | $p$=1 穿越点（趋势） |')
w('|---|---|---|---|---|---|')
for name in ('中心', 'r/R=0.5', '体积平均', '表面'):
    v = PLAW[name]
    _weak = ' ⚠️' if name == '表面' else ''
    w('| %s | %.2f | %.2f | %.2f | %.2f | %s |'
      % (name, v[0], v[1], v[2], v[3],
         (('**%.2f**%s' % (v[4], _weak)) if np.isfinite(v[4]) else '无清晰穿越')))
w('')
w('> ⚠️ **早段必须排除**：$C>2.2$ 时几乎不失水，$-\\mathrm{d}W/\\mathrm{d}t$ 是两个大数相减，'
  '$p$ 被数值噪声放大到 $O(10)$。上表只在 $C\\in[0.20,1.60]$ 内取值/拟合。')
w('')
w('**定性结论（可写）**：$p$ 由 $C$=1.6 处的 **0.3–1.0** 升到 $C$=0.17 处的 **1.1–5.0** —— '
  '总体**陡化**（"同一份水越到后来越挪不动"），是结合能阶梯（§1.2）在速率侧的体现；'
  '但中段（$C\\approx1.2$）有一个浅谷，**不是严格单调**，措辞不要写成"单调"。')
w('')
w('> ❌ **否决用法（必须写进论文，否则会被问倒）**：**不得**写"$p$ 穿过 1 的位置恰好 = $a$"。')
w('> 实测 $p$=1 的趋势穿越点在 $C\\approx$%.2f–%.2f（随"参考位置"口径变动，跨约 %.1f 倍）：'
  '中心与 $r/R$=0.5 口径**高于** $a$=%.2f，体积平均口径略高于它，表面口径（$p$ 恒为 $O(1)$，'
  '本身没有清晰穿越，该值只是趋势外推的产物）**低于**它。**口径一换，穿越点就在 $a$ 的两侧来回跳**，'
  '根本不能作为"$p$ 穿 1 = $a$"的互证。'
  % (min(P_CROSS), max(P_CROSS), max(P_CROSS) / min(P_CROSS), A3))
w('> 只能写"$p$ 总体陡化"这一**定性**事实 + 结合能阶梯这一**定量**事实，两件事不要混成一件。')
w('> （本口径取代 `创新补强_调研.md` §R 数据5 的探索性数值，以本稿为准。）')
w('')
w('## 1.7 可证伪推论与红线')
w('')
w('**可检验推论（可证伪）**：')
w('')
w('1. 判据线落在**结合态**区 ⟹ 提高风速/湍流对**尾段无效**。'
  '已由 $h$ 的 OAT 摆幅 0.03 h 独立证实（`UQ.md` §2.1）。')
w('2. 若在 $C\\approx a$ 附近做恒温对照实验，速率–含水率关系应在该处**改号**；'
  '本文数据只给出"$p$ 总体陡化（中段有浅谷，非严格单调）"的**弱证据**，只能写成"与结论相容"，'
  '**不得**写"已证实"。')
w('')
w('**红线自查**：')
w('')
w('1. ❌ 不得写"本文实测了结合能"—— $\\Delta G_{bind}$ 是**对题目给定经验式的重读**，是模型解释，不是独立测量。')
w('2. ❌ 不得对**具体药材成分**声称状态比例；不得写"内部蒸发前沿/相界"—— '
  '题目给的单变量 $C$ 方程**结构上无法分辨液/气相界面**'
  '（要分辨须引入 Luikov $\\varepsilon$ 项 + 平衡关系，即 G1 路线，而那条路在本题数据下**不可辨识**）。'
  '**这一条本身就是诚实边界，值得在论文里明说。**')
w('3. ⚠️ 玻璃化一格的参数仍是借来的（§10 红线 1）；本条的 $a$、$C_g$、0.15 三个界限里'
  '**只有 $C_g$ 是借参数的**，$a$ 与 0.15 都来自题目给定 —— 这是本条相对 §10 的优势，要写清楚。')
w('4. ❌ 幂律指数 $p$ **不得**与 $a$ 做定量互证（见 §1.6 否决）。')
w('')
w('---')
w('')
w('# 2 · P：无量纲群')
w('')
w('> `DIAGNOSTICS.md` §1 已给 $Bi_T$、$\\alpha_0$、$Bi_m$、$D_{eff}$；'
  '**本节只补它没有的两个群**（$Lu$ 与 $Fo$），并把它们组织成一张群表。')
w('')
w('## 2.1 群表')
w('')
w('| 群 | 定义 | 物理含义 | 本题数值 | 判据 |')
w('|---|---|---|---|---|')
w('| $Bi_T$ | $hR/k$ | 外部换热 vs 内部导热 | %.3f（P3，恒温段 $C$=2.55） | $>0.1$ ⟹ **必须保留径向温度场** |'
  % BI_T3)
w('| $Bi_m$ | $h_mR/D$ | 外部传质 vs 内部扩散 | 初始 %.2f → 末 O(10)（P3） | $O(1)\\to O(10)$ ⟹ **前期耦合、后期内控** |'
  % BI3)
w('| $Lu$ | $D/\\alpha$ | 湿扩散 vs 热扩散 | **%.3f**（恒温口径） | $\\ll1$ ⟹ **准稳态热场成立** |'
  % (LU[0][2] / LU[0][1]))
w('| $Fo_T$ | $\\alpha t/R^2$ | 无量纲热时间 | 末值 **%.0f**（$t_{dry}$=%.2f h） | $\\gg1$ ⟹ 热场早已平衡 |'
  % (FO_T_END, TDRY3))
w('| $Fo_C$ | $D_{eff}t/R^2$ | 无量纲湿时间 | 末值 **0.24**（`DIAGNOSTICS.md`） | $O(0.1)$ ⟹ 湿分远未迁移完 |')
w('| $Ko$ | $\\rho_dL\\Delta C/(\\rho c_p\\Delta T)$ | 潜热 vs 显热 | **26.5** | $\\gg1$ ⟹ 题目能量方程丢掉**主导项** |')
w('')
w('$Bi_T$、$Bi_m$、$D_{eff}$ 的逐题表格见 `DIAGNOSTICS.md` §1（本表不重复，数值同源）；'
  '$Ko$ 的定义与"基准必须统一"的警告见 `ROUTE_G1.md` §0'
  '（写成 $L\\Delta C/(c_p\\Delta T)$ 会得到 94 —— **混了干/湿料基准，是错的**）。')
w('')
w('## 2.2 Luikov 数：把"准稳态热场"从口头论证升级为量纲论证')
w('')
w('> 口径说明：本文取 $Lu=D/\\alpha$（湿扩散/热扩散）。部分文献取倒数 $Lu=\\alpha/D$，'
  '引用时须看清定义；两种写法下"热量走得比水快"这一**结论**相同。')
w('')
w('$\\alpha=k(C)/[\\rho(C)c_p(C)]$（附录3 物性；三个物性都只依赖 $C$，故 $\\alpha$ 与温度无关），'
  '$D$ 取附录3 原式：')
w('')
w('| $C$ /(kg/kg) | $D$(50 °C) /(m²/s) | $\\alpha$ /(m²/s) | $Lu=D/\\alpha$（50 °C） | '
  '$R^2/D$ /h | $Lu$（28 °C 预热口径） |')
w('|---|---|---|---|---|---|')
for c, al, d50, r2d, d28, lu28 in LU:
    w('| %.2f | %.4e | %.4e | **%.2e** | %.2f | %.2e |' % (c, d50, al, d50 / al, r2d, lu28))
w('')
w('**结论**：$Lu$ 跨 **%.2e–%.2e**，全程 $\\ll1$ ⟹ 热扩散比湿扩散快 **%.0f–%.0f 倍**。'
  '热时间常数 $\\tau_{热}=R^2/\\alpha=%.0f$ s = **%.2f h**，仅占 $t_{dry}$ 的 **%.1f%%**；'
  '预热段末 $Fo_T$=%.2f（1800 s）。⟹ "预热段温度场未平衡、恒温段准稳态"这句话现在有了量纲依据。'
  % (min(x[3] for x in LU), max(x[3] for x in LU),
     1 / max(x[3] for x in LU), 1 / min(x[3] for x in LU),
     TAU_HEAT, TAU_HEAT / 3600.0, 100 * TAU_HEAT / (TDRY3 * 3600.0), FO_T_PRE))
w('')
w('⚠️ **两个温度口径都要写清楚**：附录3/4 的 $D\\propto e^{-3850/T}$，'
  '28 °C 与 50 °C 相差 $e^{3850(1/301-1/323)}\\approx2.4$ 倍，'
  '故 $Lu$ 在预热口径下是 %.2e、恒温口径下是 %.2e —— **两个口径下都 $\\ll1$，结论不变**，'
  '这本身就是该结论稳健的证据。' % (LU[0][5], LU[0][2] / LU[0][1]))
w('')
w('**落位**：§6（模型建立）一张 6 行的群表 + §9/§11 一句话回引。**不加新图、不影响图计数。**')
w('')
w('---')
w('')
w('# 3 · Q：长时渐近与它的**失效**')
w('')
w('## 3.1 第一特征根（纯算术）')
w('')
w('圆柱 $(0,R)$、第三类边界，长时解 $\\propto J_0(\\lambda_1 r/R)\\,e^{-\\lambda_1^2 D t/R^2}$，'
  '$\\lambda_1$ 是 $\\lambda J_1(\\lambda)=Bi_m J_0(\\lambda)$ 的首根：')
w('')
w('| $Bi_m$ | $\\lambda_1$ | $\\lambda_1^2$ | 尾段时间常数相对 $Bi\\!\\to\\!\\infty$ 的拉长 |')
w('|---|---|---|---|')
for Bi in (1.0, BI3, BI2, 10.0):
    _l = lambda1(Bi)
    note = ''
    if abs(Bi - BI3) < 1e-9:
        note = ' **← 本题 P3 恒温口径**'
    elif abs(Bi - BI2) < 1e-9:
        note = ' **← 附录2 口径（与参考件 3.24 一致）**'
    w('| %.3f%s | %.5f | %.4f | **%.2f×** |' % (Bi, note, _l, _l ** 2, LAM_INF2 / _l ** 2))
w('| $\\infty$ | %.5f | %.4f | 1 |' % (LAM_INF, LAM_INF2))
w('')
w('⟹ 有限外部传质阻力把尾段时间常数**拉长 %.2f 倍**（本题 P3 自洽口径，$\\lambda_1^2$ 由 5.78 降到 %.2f）；'
  '若按附录2 的 $Bi_m$=%.3f 算，拉长 %.2f 倍（$\\lambda_1$=%.5f）。'
  % (LAM_INF2 / LAM3 ** 2, LAM3 ** 2, BI2, LAM_INF2 / LAM2 ** 2, LAM2))
w('')
w('## 3.2 ⚠️ 但经典"正规状态"在本题**不成立**（本次在存量场上验证）')
w('')
w('这是本节的**实质内容**，比套一个闭式公式有价值得多 —— 它是一条**带数字的否定性结论**：')
w('')
w('1. **$D$ 在判据点附近跨 %.0f 倍**（§1.5 第 1 条）：不存在单一指数尾段，'
  '**不得**写成"用渐近公式复现了 %.2f h"。' % (D_RATIO, TDRY3))
w('2. **尾段是"自减速准指数"**：$s$ 单调下降，时间常数 %.1f → %.1f h（§1.5）。'
  % (1.0 / TAIL[0][1], 1.0 / TAIL[-1][1]))
w('3. **剖面不是 $J_0$ 模态**：内部形状确实接近 $J_0(\\lambda_1 r/R)$，但**表面严重塌陷**'
  '（24 h 时表面归一化值 0.088 vs $J_0$ 的 0.327）⟹ 是**前沿型**剖面（由 $D\\to0$ 造成）。')
w('')
w('**因此 Q 条的正确写法（诚实版）**：')
w('')
w('> 尾段呈**准自相似 + 自减速**：内部剖面接近 $J_0(\\lambda_1 r/R)$（$\\lambda_1$=%.5f），'
  '但表面因 $D\\propto e^{-a/C}\\to0$（判据点附近跨 %.0f 倍）而持续塌陷，'
  '衰减率不断下降（时间常数 %.1f → %.1f h）。**这解释了"前期快、尾段极慢"这一叙事支点的数学来源，'
  '同时否定了经典正规状态单一指数尾段的适用性。**'
  % (LAM3, D_RATIO, 1.0 / TAIL[0][1], 1.0 / TAIL[-1][1]))
w('')
w('---')
w('')
w('# 4 · V：可靠性（机会约束）口径的烘干时长')
w('')
w('## 4.1 定义与数据来源的**诚实交代**')
w('')
w('$$t_q=\\inf\\{t:\\ \\mathbb{P}(C_{\\max}(t)<0.15)\\ge q\\}$$')
w('')
w('> ⚠️ **`code/uq.py` 未保存逐样本系综**（只写 `UQ.md` / `UQ.log` + 3 张图），'
  '故本节**不能**直接取样本分位数，只能用 `UQ.md` §2 的**已发布汇总统计量**（均值/标差/5%/95%）反推；'
  '下表"经验 95%"逐字抄自 `UQ.md` §2，正态拟合分位与把握度由本脚本算。'
  '要拿到精确样本分位数需重跑 `uq.py`（约 10 min，20 核）。')
w('')
w('## 4.2 分位数表（"要多大把握，该排多久"）')
w('')
w('| 题 | 层 | 均值 | 标差 | 经验 95%（`UQ.md`） | 正态拟合 95% | **99%** | 标称值的达标把握 |')
w('|---|---|---|---|---|---|---|---|')
for tag, lay, mu, sd, q95, n95, n99, conf in REL:
    star = ' **★主口径**' if lay == 'B' else ''
    w('| %s | %s%s | %.2f | %.2f | **%.2f** | %.2f | **%.2f** | **%.0f%%** |'
      % (tag, lay, star, mu, sd, q95, n95, n99, 100 * conf))
w('')
w('名义样本（已校准，复现生产值）：P3 **%.4f h**、P4 **%.4f h**（`ROUTE_G0.md`）。' % (TDRY3, TDRY4))
w('')
w('**三条结论**：')
w('')
w('1. **经验分位与正态拟合吻合到 0.1 h**（如 P3-B：68.229 vs %.2f）⟹ $t_{dry}$ 的分布在尾侧近正态，'
  '用正态分位做外推（99%%）**可辩护**。' % REL_B['P3'][5])
w('2. **要"95%% 把握"就必须比标称值多排约 19%%**：P3 主口径 95%% 分位 **%.1f h**、99%% 分位 **%.1f h**，'
  '而标称点估计只有 %.2f h ⟹ 按标称值排产，**达标把握仅 %.0f%%**（约等于抛硬币）。'
  % (REL_B['P3'][4], REL_B['P3'][6], TDRY3, 100 * REL_B['P3'][7]))
w('3. **"把握"几乎完全由 $D$ 一层决定**：A 层（只算设备/边界不确定）95%% 区间 ±2.3%%、把握 %.0f%%；'
  '一旦承认 $D$ 有 ±20%%（B 层），区间张到 ±18%%、把握掉到 %.0f%%。'
  '所以 V 条与 M 条**必须并排列出**（A/B 层不能混，见 `建模思路.md` §6.3）。'
  % (100 * REL_A['P3'][7], 100 * REL_B['P3'][7]))
w('')
w('## 4.3 反推：要把把握提上去，$D$ 需要定到多准')
w('')
w('从 OAT（`UQ.md` §2.1）：P3 的 $D$ 单因子 $\\times0.8/\\times1.2$ 给出 %.2f / %.2f h，摆幅 %.2f h。'
  '一阶外推：**$D$ 每 1%% 偏差约值 %.2f h**；要把 95%% 区间压到 ±2 h（±3.5%%），'
  '需要把 $D$ 定到 **±%.1f%%** 以内。' % (OAT_LO, OAT_HI, OAT_SPAN, H_PER_PCT, S_D_NEED))
w('')
w('⟹ 这是一条**可执行的实验设计指标**（OED 的入口，见 `创新补强_调研.md` 条目 U）：'
  '与其加风速，不如把**有效扩散系数**测准 —— 因为 $h$ 的 OAT 摆幅只有 0.03 h。')
w('')
w('**落位**：§9 工艺建议表增一列"95% 把握所需时长"；`DECISION_table` 同。')
w('**红线**：与 M 条并列写清 A/B 层口径；**不得**把 95%% 分位写成"新的 $t_{dry}$ 结论值"'
  '—— 交付值仍是 %.4f h。' % TDRY3)
w('')
w('---')
w('')
w('# 5 · 落位与合并建议')
w('')
w('| 条 | 落位 | 是否加图 |')
w('|---|---|---|')
w('| **R** | 新设 §6.5「水分状态细分」或并入 §7 讨论；§10.1 前方加"水分状态梯级"作为该章入口 | '
  '本稿已出 **1 张**（`figs/WATER_states.png`），会把 **46 张变 47 张** —— **待用户裁决** |')
w('| **P** | §6 一张群表（§2.1）+ §9/§11 一句话回引 | 否 |')
w('| **Q** | §11.1（模型检验第 12 条证据）或 §7 讨论"尾段为何极慢" | 否 |')
w('| **V** | §9 工艺建议 / `DECISION_table` 增一列 | 否 |')
w('')
w('**四条共用的一句话总装**（可进摘要/结论）：')
w('')
w('> 把含水率按**状态**细分后，判据线 $C$=0.15 落在"结合态"区（$\\Delta G_{bind}\\approx3RT$，'
  '总活化能 +23%%）—— 尾段极慢不是因为设备不够强（$Lu\\ll1$、$h$ 摆幅 0.03 h），'
  '而是因为最难脱的那部分水本身挪不动（$D$ 跨 %.0f 倍、时间常数 %.1f → %.1f h）。'
  '这既解释了经典正规状态在本题失效，也把"要排多久"从一个数变成了一个把握度：'
  '标称 %.2f h 只有约 %.0f%% 达标把握，95%% 把握需排 %.1f h。'
  % (D_RATIO, 1.0 / TAIL[0][1], 1.0 / TAIL[-1][1], TDRY3, 100 * REL_B['P3'][7], REL_B['P3'][4]))
w('')
w('---')
w('')
w('复现：`python code/water_states.py`（秒级；只读 `results/G0.npz`）。')
w('')

io.open(os.path.join(REP, 'WATER_STATES.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
LOG.write('WROTE reports/WATER_STATES.md (%d lines)\n' % len(L))
log('done.')
