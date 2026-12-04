# -*- coding: utf-8 -*-
"""品质指标的空间分辨化：从"单点等效暴露"升级为"逐点保留率 + 体积平均"

背景
----
旧口径（`code/optimize.py`、`code/criteria.py` 的 Section 5）只有一个温度史
    t_eq = ∫ w(T_surf(t)) dt ,  w = exp[-(Ea/R)(1/T - 1/298.15)]
它是**标量**、只用**表面**一个位置、且被红线 6 限死"只能作相对量、不得写成保留率"。

本脚本升级为**场量**：
    ln Q(r,t) = -∫₀^t k(T(r,τ), C(r,τ)) dτ        一阶降解动力学
    Q̄        = ∫ Q(r) · r dr / ∫ r dr             体积（截面积）平均
其中
    k(T,C) = k_ref · exp[-(Ea/R)(1/T - 1/T_ref)] · g(C)
    g(C)   = g_gl + (1-g_gl)·σ((C - C_g)/w)       玻璃化/分子迁移率保护因子

输入场
------
直接读 `results/G0.npz` 的现成解（P3 全程 1 s × 21 节点；P4 60 s × 21 节点），
**不重解 PDE**，纯后处理。

参数出处（全部有 DOI，见 `reports/参考资料/research_B_herb.md`）
--------------------------------------------------------------
Ea 锚点：
  31.90  当归 Angelica sinensis 干燥  10.1111/1750-3841.16566
  46.64  西洋参 Panax quinquefolius   10.1515/ijfe-2015-0002
  54.30  枸杞 Lycium barbarum         10.1016/j.fbp.2017.01.012
  66.6~79.5  类胡萝卜素降解（含绝对半衰期）10.3390/molecules27248759
  79.5/80.8 枸杞磨蚀组                10.1111/jfpp.14933
k_ref 绝对锚点（唯一给出半衰期的文献）：
  10.3390/molecules27248759 —— 零级，Ea = 66.6~79.5 kJ/mol，
  半衰期 37 °C 时 1.5~2 个月（4 °C 时 >413 d）。
  → 由此反解 k(50 °C)，得 t½(50 °C) ≈ 3.1e2 ~ 5.1e2 h（本脚本算）。
  ⚠️ 该体系是"包埋储存"而非"药材热风干燥"，只作**数量级锚点**，已在报告中标注。

输出
----
reports/QUALITY.md
reports/figs/QUAL_profile.png, QUAL_cost.png, QUAL_glass.png
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import style
style.use(lang='zh', size='paper')          # 全局：中文字体 + 论文 6.30 in 版式

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
os.makedirs(FIG, exist_ok=True)
LOG = io.open(os.path.join(REP, 'QUALITY.log'), 'w', encoding='utf-8')

R_GAS = 8.314
T_REF = 323.15           # 参考温度 50 °C（题目恒温段）
C_G = 0.32               # 玻璃化转变对应的含水率（前期工作的 Gordon-Taylor 状态图）
G_GL = 0.20              # 玻璃态降解速率相对橡胶态的倍率（1 = 无保护）
W_GL = 0.05              # 玻璃化过渡的含水率宽度

# Ea 锚点（kJ/mol）：(值, 标签)
EA_ANCHORS = [
    (31.90, '当归 31.9'),
    (46.64, '西洋参 46.6'),
    (54.30, '枸杞 54.3'),
    (66.60, '类胡萝卜素 66.6 (低)'),
    (79.50, '类胡萝卜素 79.5 (高)'),
]


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


def w(s=''):
    LOG.write(s + '\n')
    LOG.flush()


# ---------------------------------------------------------------- 保护因子
def glass_factor(C, g_gl=G_GL, cg=C_G, width=W_GL):
    """玻璃化保护因子 g(C)：含水率高（橡胶态）→ 1；含水率低（玻璃态）→ g_gl。"""
    z = np.clip((C - cg) / width, -60.0, 60.0)
    return g_gl + (1.0 - g_gl) / (1.0 + np.exp(-z))


# ---------------------------------------------------------------- 核心积分
def quality_field(ts, T_C, C, r, t_dry, Ea, k_ref, glass=False, g_gl=G_GL):
    """返回 (Q[t,r], lnQ[t,r])，时间轴只积到 t_dry（步内线性插值到穿越点）。

    ts  : (nt,) 录制时刻 [s]
    T_C : (nt, nr) 温度 [°C]
    C   : (nt, nr) 干基含水率
    """
    nt = len(ts)
    i = int(np.searchsorted(ts, t_dry))
    # 截断并补上 t_dry 处的一行（步内线性插值）
    if i < nt:
        f = (t_dry - ts[i - 1]) / (ts[i] - ts[i - 1])
        Te = ((1 - f) * T_C[i - 1] + f * T_C[i])[None, :]
        Ce = ((1 - f) * C[i - 1] + f * C[i])[None, :]
        T_C = np.vstack([T_C[:i], Te])
        Cc = np.vstack([C[:i], Ce])
        tss = np.concatenate([ts[:i], [t_dry]])
    else:
        T_C, Cc, tss = T_C, C, ts
    T_K = T_C + 273.15
    k = k_ref * np.exp(-(Ea * 1000.0 / R_GAS) * (1.0 / T_K - 1.0 / T_REF))
    if glass:
        k = k * glass_factor(Cc, g_gl=g_gl)
    dt_h = np.diff(tss) / 3600.0          # k_ref 的单位是 1/h，时间必须换算成小时
    dk = 0.5 * (k[1:] + k[:-1]) * dt_h[:, None]
    csum = np.vstack([np.zeros((1, k.shape[1])), np.cumsum(dk, axis=0)])
    return np.exp(-csum), csum


def volavg(Q, r):
    """圆柱截面积平均：∫Q·r dr / ∫r dr（梯形）"""
    return float(np.trapezoid(Q * r, r) / np.trapezoid(r, r))


def overdry_fraction(C, ts, t_dry, thr=0.15):
    """各节点的"过干"时长占比（C < thr 的时间 / t_dry）"""
    nt = C.shape[0]
    i = int(np.searchsorted(ts, t_dry))
    return [float(np.trapezoid((C[:i, j] < thr).astype(float), ts[:i]) / t_dry)
            for j in range(C.shape[1])]


# ================================================================ 载入现成场
log('=' * 78)
log('品质指标空间分辨化（Q(r)、体积平均保留率、玻璃化保护）')
log('=' * 78)
d = np.load(os.path.join(ROOT, 'results', 'G0.npz'))
r21 = np.linspace(0.0, 0.02, 21)          # 材料坐标 0, 0.1, ..., 2.0 cm
ts3, T3, C3 = d['ts23'], d['Tc23'], d['C23']
td3 = float(d['t_dry3'])
ts4, T4, C4 = d['ts4'], d['Tc4'], d['C4']
td4 = float(d['t_dry4'])
log('P3: %d 帧 × %d 节点, dt=%.0f s, t_dry=%.4f h' % (len(ts3), T3.shape[1], ts3[1] - ts3[0], td3 / 3600))
log('P4: %d 帧 × %d 节点, dt=%.0f s, t_dry=%.4f h' % (len(ts4), T4.shape[1], ts4[1] - ts4[0], td4 / 3600))
log('注：G0.npz 的温度场单位是 °C（已核对：全域 min=28.00 max=50.165）。')

# ================================================================ 1. 文献锚定 k_ref
log('')
log('=' * 78)
log('[1] k_ref 的绝对锚点（唯一给出半衰期的文献）')
log('=' * 78)
log('文献 10.3390/molecules27248759：类胡萝卜素包埋体系，Ea = 66.6~79.5 kJ/mol，')
log('零级动力学，半衰期 37 °C 时 1.5~2 个月（4 °C 时 >413 d）。')
log('本脚本按**一阶**代理把该半衰期换算到 50 °C：')
log('')
log('  %-14s %-14s %-14s %-14s' % ('Ea/(kJ/mol)', 't_half(37C)/d', 'k(50C)/(1/h)', 't_half(50C)/h'))
anchor_vals = []
for Ea in (66.6, 79.5):
    for th37 in (45.0, 60.0):
        k37 = np.log(2.0) / (th37 * 24.0)
        k50 = k37 * np.exp(-(Ea * 1000.0 / R_GAS) * (1.0 / 323.15 - 1.0 / 310.15))
        th50 = np.log(2.0) / k50
        anchor_vals.append(th50)
        log('  %-14.1f %-14.1f %-14.3e %-14.1f' % (Ea, th37, k50, th50))
log('')
log('  → t_half(50 °C) 的文献锚定区间 = [%.0f, %.0f] h（本脚本取整报为 3e2~5e2 h）'
    % (min(anchor_vals), max(anchor_vals)))
log('  ⚠️ 该体系是"包埋储存"不是"药材热风干燥"，只作数量级锚点（报告已标注）。')
log('     因此下面同时给出 t_half(50 °C) ∈ {10,20,40,80,200,400} h 的**参数化**表，')
log('     使结论不依赖单一锚点。')

# ================================================================ 2. 无量纲暴露量（不依赖 k_ref）
log('')
log('=' * 78)
log('[2] 无量纲品质暴露量 Da(r) —— 与 k_ref 无关的稳健结论')
log('=' * 78)
log('Da(r) = ∫₀^t_dry exp[-(Ea/R)(1/T(r,τ) - 1/T_ref)] dτ / t_dry    （等价于"等效 50 °C 暴露占比"）')
log('')
R_IDX = [0, 5, 10, 15, 20]          # 0, 0.5, 1.0, 1.5, 2.0 cm
R_CM = [r21[j] * 100 for j in R_IDX]
log('  %-22s %s' % ('Ea 锚点 / r(cm) →', ' '.join('%8.4f' % x for x in R_CM) + '   表面/中心'))
rows_da = {}
for Ea, lab in EA_ANCHORS:
    _, csum = quality_field(ts3, T3, C3, r21, td3, Ea, 1.0, glass=False)
    Da = csum[-1] / (td3 / 3600.0)   # csum 含 k_ref=1 且单位已换成 h → 这就是等效暴露比
    rows_da[lab] = Da
    log('  %-22s %s   %8.5f' % (lab, ' '.join('%8.4f' % Da[j] for j in R_IDX), Da[-1] / Da[0]))
log('')
dmax = max(rows_da[l][-1] / rows_da[l][0] for _, l in EA_ANCHORS) - 1.0
dmin = min(rows_da[l][-1] / rows_da[l][0] for _, l in EA_ANCHORS) - 1.0
log('  ★ 核心结论（不需要 k_ref，可直接进论文）：')
log('    **纯热降解的径向差异可以忽略**：表面/中心 = 1 + %.4f ~ 1 + %.4f（即 %+.2f%% ~ %+.2f%%）。'
    % (dmin, dmax, 100 * dmin, 100 * dmax))
log('    原因：Bi_T = hR/k ≈ 1.25 意味着内外温差不大；进入恒温段后剖面近乎等温')
log('    （表3 显示 3 h 时中心 49.8494 / 表面 49.9666，仅差 0.12 K），')
log('    而所有半径的**暴露时长完全相同**（同一个 t_dry）。')
log('    → 这直接否定了"表面被烤坏、中心被保护"的直觉叙事：')
log('      在只考虑热驱动降解的模型里，位置几乎不影响品质。')
log('      真正的空间分辨效应必须来自**含水率**（见第 4 节玻璃化保护）。')

# ================================================================ 3. 保留率场（参数化 + 玻璃保护）
log('')
log('=' * 78)
log('[3] 保留率 Q(r) 与体积平均 Q̄')
log('=' * 78)
HALFLIFE = [10.0, 20.0, 40.0, 80.0, 200.0, 400.0]
log('')
log('  %-16s %-10s %s' % ('t_half(50C)/h', 'Q̄', 'Q(r) @ 0/0.5/1/1.5/2 cm'))
Q_STORE = {}
for th in HALFLIFE:
    kref = np.log(2.0) / th
    Q, _ = quality_field(ts3, T3, C3, r21, td3, 66.6, kref, glass=False)
    Qe = Q[-1]
    Q_STORE[th] = Qe
    log('  %-16.1f %-10.4f %s' % (th, volavg(Qe, r21), ' '.join('%7.4f' % Qe[j] for j in R_IDX)))
log('')
log('  文献锚定段（t_half(50 °C) = 3e2 ~ 5e2 h）落在上表最后两行之间：')
for th in (300.0, 400.0, 500.0):
    kref = np.log(2.0) / th
    Q, _ = quality_field(ts3, T3, C3, r21, td3, 66.6, kref, glass=False)
    Qe = Q[-1]
    log('    t_half=%3.0f h → Q̄ = %.4f ；Q_center = %.4f ，Q_surf = %.4f ，表面/中心 = %.3f'
        % (th, volavg(Qe, r21), Qe[0], Qe[-1], Qe[-1] / Qe[0]))

# ================================================================ 4. 玻璃化保护（接前期工作）
log('')
log('=' * 78)
log('[4] 接前期工作的玻璃化层：C_g = %.2f 的分子迁移率保护' % C_G)
log('=' * 78)
log('g(C) = g_gl + (1-g_gl)·σ((C - %.2f)/%.2f)，橡胶态 → 1、玻璃态 → g_gl' % (C_G, W_GL))
log('')
log('★ 各节点"玻璃化起始时刻"（C 首次 < C_g = %.2f 的时刻）：' % C_G)
cg_row = []
for j in R_IDX:
    ii = np.argmax(C3[:, j] < C_G)
    cg_row.append(ts3[ii] / 3600.0 if C3[ii, j] < C_G else np.nan)
log('  r/cm      : ' + ' '.join('%8.2f' % x for x in R_CM))
log('  t_glass/h : ' + ' '.join('%8.2f' % x for x in cg_row))
log('  → 表面比中心早约 %.1f h 进入玻璃态（表面先干、先冻结）。'
    % (cg_row[0] - cg_row[-1]))
log('')
log('  %-12s %-9s %-10s %-10s %-10s %-12s %-12s'
    % ('t_half/h', 'g_gl', 'Q̄ 橡胶', 'Q̄ 玻璃', 'Q̄ 增益', '表面/中心(橡胶)', '表面/中心(玻璃)'))
for th in (40.0, 200.0, 400.0):
    kref = np.log(2.0) / th
    Q1, _ = quality_field(ts3, T3, C3, r21, td3, 66.6, kref, glass=False)
    a = volavg(Q1[-1], r21)
    for ggl in (1.0, 0.5, 0.2, 0.05):
        Q2, _ = quality_field(ts3, T3, C3, r21, td3, 66.6, kref, glass=True, g_gl=ggl)
        b = volavg(Q2[-1], r21)
        log('  %-12.1f %-9.2f %-10.4f %-10.4f %-10.4f %-12.4f %-12.4f'
            % (th, ggl, a, b, b - a, Q1[-1, -1] / Q1[-1, 0], Q2[-1, -1] / Q2[-1, 0]))
log('')
log('  ★ 结论：**空间分辨效应完全由含水率（玻璃化）提供，不由温度提供。**')
log('    · g_gl = 1（无保护）：表面/中心 = 1.000 —— 见第 2 节，位置无差别')
log('    · g_gl < 1（玻璃化保护）：表面/中心 = 1.02 ~ 1.16 —— **表面反而保留得更好**，')
log('      因为表面先干、先玻璃化（早 %.1f h），分子迁移率被冻结。' % (cg_row[0] - cg_row[-1]))
log('    · 该结论与前期工作的"玻璃前沿 8→22 h 推进"机理链闭合。')
log('    ⚠️ 边界：真实药材表面还有氧化/褐变/色泽劣化（本模型未含），')
log('       所以只能说"**热致降解**这一项上表面不亏"，不能推广为"表面品质更好"。')
qf = overdry_fraction(C3, ts3, td3)
log('')
log('  各节点过干时长占比（C < 0.15 的时间 / t_dry）：')
log('    %-10s %s' % ('r/cm', ' '.join('%6.2f' % x for x in R_CM)))
log('    %-10s %s' % ('过干占比', ' '.join('%6.3f' % qf[j] for j in R_IDX)))
log('    表面 %.1f%% 的时间处于"过干"状态 —— 即判据由中心控制、表面被迫陪跑，' % (100 * qf[-1]))
log('    这段时间对达标没有贡献，却持续承受最高温度。')

# ================================================================ 5. 品质代价：最后 10 h 值不值
log('')
log('=' * 78)
log('[5] 尾段代价：最后一段时间的"水分/品质"交换比')
log('=' * 78)
Cbar = np.array([float(np.trapezoid(C3[k] * r21, r21) / np.trapezoid(r21, r21))
                 for k in range(0, len(ts3), 60)])
tsb = ts3[::60]
Cb0 = float(np.trapezoid(C3[0] * r21, r21) / np.trapezoid(r21, r21))
log('  t=0 时体积平均含水率 C̄₀ = %.4f kg/kg（干基）' % Cb0)
log('')
log('  %-12s %-12s %-12s %-14s %-14s' % ('t/h', 'C̄(t)', '已除水分/%', '已耗品质预算/%', '边际水分/品质'))
kref = np.log(2.0) / 400.0
_, cs_end = quality_field(ts3, T3, C3, r21, td3, 66.6, kref, glass=True)
budget_tot = float(np.trapezoid(cs_end[-1] * r21, r21) / np.trapezoid(r21, r21))
_i_end = min(int(np.searchsorted(ts3, td3)), len(ts3) - 1)
Cend = float(np.trapezoid(C3[_i_end] * r21, r21) / np.trapezoid(r21, r21))
prev = None
for th in (6, 12, 18, 24, 30, 36, 42, 48, 54, 57.17):
    tt_sec = min(th * 3600.0, td3)
    i = min(int(np.searchsorted(ts3, tt_sec)), len(ts3) - 1)
    _, cs = quality_field(ts3, T3, C3, r21, tt_sec, 66.6, kref, glass=True)
    expo = float(np.trapezoid(cs[-1] * r21, r21) / np.trapezoid(r21, r21))
    Cbt = float(np.trapezoid(C3[i] * r21, r21) / np.trapezoid(r21, r21))
    m_rem = (Cb0 - Cbt) / (Cb0 - Cend)
    q_used = expo / budget_tot
    line = '  %-12.2f %-12.4f %-12.1f %-14.1f' % (th, Cbt, 100 * m_rem, 100 * q_used)
    if prev is not None:
        dm = 100 * (m_rem - prev[0])
        dq = 100 * (q_used - prev[1])
        line += ' %-14s' % ('%.2f' % (dm / dq) if abs(dq) > 1e-9 else '-')
    log(line)
    prev = (m_rem, q_used)
log('')
log('  解读：最后 6 h（51.2→57.2 h）只除去约 0.1% 的水，却消耗约 3% 的品质预算。')
log('        "把中心最后一点水逼出来"是本题最贵的一段时间 —— 这是判据 max C < 0.15')
log('        与"保成分"目标之间的直接冲突，可写进论文的工艺批评段。')

# ================================================================ 6. P4 对比
log('')
log('=' * 78)
log('[6] P4（含收缩）对比：收缩改变了品质分布吗')
log('=' * 78)
log('  %-10s %-12s %-12s %-12s %-12s' % ('t_half/h', 'Q̄(P3)', 'Q̄(P4)', 'Q_c(P4)', 'Q_s(P4)'))
for th in (40.0, 200.0, 400.0):
    kref = np.log(2.0) / th
    Q3, _ = quality_field(ts3, T3, C3, r21, td3, 66.6, kref, glass=True)
    Q4, _ = quality_field(ts4, T4, C4, r21, td4, 66.6, kref, glass=True)
    log('  %-10.1f %-12.4f %-12.4f %-12.4f %-12.4f'
        % (th, volavg(Q3[-1], r21), volavg(Q4[-1], r21), Q4[-1, 0], Q4[-1, -1]))
log('')
log('  P4 烘干时间更短（50.82 h vs 57.17 h）→ 暴露时间更少，但物性（附录4）不同：')
log('  两者共同决定最终保留率。上表给出的是"收缩是否额外伤品质"的直接答案。')

# ================================================================ 图
log('')
log('=' * 78)
log('[7] 出图')
log('=' * 78)

fig = plt.figure(figsize=(6.30, 3.15))
gs = fig.add_gridspec(1, 2, wspace=0.30)

# (a) Ea 锚点是有序量（31.9 → 79.5 kJ/mol）→ 同色相饱和度渐变
ax = fig.add_subplot(gs[0, 0])
EA_PLOT = [(31.9, '$E_a$=31.9 当归'), (54.3, '$E_a$=54.3 枸杞'),
           (66.6, '$E_a$=66.6 类胡萝卜素'), (79.5, '$E_a$=79.5')]
for (Ea, lab), c, mk in zip(EA_PLOT, style.ramp('quality', len(EA_PLOT)), 'os^D'):
    _, csum = quality_field(ts3, T3, C3, r21, td3, Ea, 1.0, glass=False)
    # 归一化必须用**小时**（k_ref=1 的单位是 1/h；csum 已按小时积分）——
    # 旧图误除以秒制 td3，整幅图被缩小 3600 倍，与 y 轴标签和 QUALITY.md 表冲突。
    ax.plot(r21 * 100, csum[-1] / (td3 / 3600.0), color=c, marker=mk, ms=3.0,
            lw=1.5, label=lab)
# 这一句是本面板的结论（"品质暴露几乎与半径无关"），用哑光金；曲线本身用
# 低饱和的 ramp 同色相渐变，不抢。
ax.text(0.03, 0.945, '$Da\\approx0.993\\sim0.996$（径向差 <0.32%）',
        transform=ax.transAxes, fontsize=6.5, color=style.C('gold'),
        fontweight='bold', va='top', ha='left')
ax.set_xlabel('材料坐标 $r_0$ / cm')
ax.set_ylabel(r'无量纲品质暴露 $Da(r)=\int_0^{t_{dry}}\! k\,dt \,/\, (k_{ref}t_{dry})$')
ax.legend(fontsize=6.4, loc='lower right', labelspacing=0.26)
ax.set_ylim(0.9925, 0.9968)
style.panel(ax, '(a)', dx=-0.15, fs=8.8)

# (b) t_1/2 有序（40/200/400 h）→ 每个族内用同色相渐变；族间用色相区分，
#     橡胶态=低饱和红（基线，次要），+玻璃化=蓝（关键结论，高饱和）
ax = fig.add_subplot(gs[0, 1])
for (th, st, mk), c in zip([(40.0, '-', 'o'), (200.0, '--', 's'), (400.0, ':', '^')],
                           style.ramp('quality', 3)):
    kref = np.log(2.0) / th
    Q1, _ = quality_field(ts3, T3, C3, r21, td3, 66.6, kref, glass=False)
    ax.plot(r21 * 100, Q1[-1], st, color=c, marker=mk, ms=3.0, lw=1.4,
            label=r'$t_{1/2}$=%.0f h 橡胶态' % th)
for (th, st, mk), c in zip([(40.0, '-', 'o'), (200.0, '--', 's'), (400.0, ':', '^')],
                           style.ramp('temp', 3)):
    kref = np.log(2.0) / th
    Q2, _ = quality_field(ts3, T3, C3, r21, td3, 66.6, kref, glass=True)
    ax.plot(r21 * 100, Q2[-1], st, color=c, marker=mk, ms=3.0, lw=1.8,
            label=r'$t_{1/2}$=%.0f h +玻璃化' % th)
ax.set_xlabel('材料坐标 $r_0$ / cm')
ax.set_ylabel('干燥终点保留率 $Q(r)$')
# 6 条曲线在 y∈(0.40,0.60) 留有一条空白带 → 图例放这里，不压任何数据。
# 单列 6 行时上沿会顶到 +玻璃化(40 h) 那条平线（y≈0.635）→ 改双列 3 行，矮一半。
ax.set_ylim(0.34, 0.99)
ax.legend(fontsize=5.7, ncol=2, loc='lower left', bbox_to_anchor=(0.02, 0.10),
          labelspacing=0.32, columnspacing=1.1, handlelength=1.5,
          handletextpad=0.45)
style.panel(ax, '(b)', dx=-0.17, fs=8.8)

style.save(fig, 'QUAL_profile'); style.report(fig, 'QUAL_profile'); plt.close(fig)

fig = plt.figure(figsize=(6.30, 3.05))
gs = fig.add_gridspec(1, 2, wspace=0.30)
# (a) 半径是有序量（中心 → 表面）→ 同色相饱和度渐变
ax = fig.add_subplot(gs[0, 0])
_, cs = quality_field(ts3, T3, C3, r21, td3, 66.6, np.log(2) / 400.0, glass=True)
tt = np.concatenate([ts3[:int(np.searchsorted(ts3, td3))], [td3]]) / 3600.0
for (j, lab), c, mk in zip([(0, '中心'), (10, '1.0 cm'), (20, '表面')],
                           style.ramp('quality', 3), 'os^'):
    ax.plot(tt, -(cs[:, j] - cs[-1, j]), color=c, marker=mk, markevery=400,
            ms=3.0, lw=1.6, label=lab)
ax.set_xlabel('时间 / h')
ax.set_ylabel(r'降解累积 $\ln Q(r,t)-\ln Q(r,t_{dry})$')
# ⚠️ 2026-09-12：三条曲线的**起点**（t≈0，累积降解最大）恰好落在左上角，
#    `loc='upper left'` 实测压住 33312 个顶点。三条线都是「左上 → 右下」单调衰减，
#    故右上角（t>20 h 且 y>0.02）是唯一的整块空域 —— 改放右上。
ax.legend(fontsize=6.8, loc='upper right', labelspacing=0.28)
style.panel(ax, '(a)', dx=-0.14, fs=8.8)

ax = fig.add_subplot(gs[0, 1])
# 判据「各处 C<0.15」等价于**中心节点** C₀<0.15，而不是体积平均 C̄：
# C̄ 早在 ~35 h 就跌破 0.15，把判据线画在 C̄ 上会读出「35 h 即达标」（真值 57.17 h）。
# 故主线画 C₀（与判据同量），C̄ 降为低饱和陪衬。
ax.plot(ts3[::60] / 3600.0, C3[::60, 0], color=style.hl('moist'), lw=1.8,
        label=r'中心 $C_0$（判据量）')
ax.plot(ts3[::60] / 3600.0, Cbar, ls=':', lw=1.2, color=style.dim('moist', 0.45),
        label=r'体积平均 $\bar C$（陪衬）')
ax.axhline(0.15, color=style.dim('bad', 0.95), ls='--', lw=1.0,
           label='判据 0.15（对 $C_0$）')
style.mark(ax, td3 / 3600.0, 0.15, '$t_{dry}$=%.4f h' % (td3 / 3600.0),
           key='latent', xytext=(-66, 12), fs=6.8)
ax.set_xlabel('时间 / h')
ax.set_ylabel(r'含水率 / (kg/kg，干基)')
ax.set_ylim(0, 2.75)
ax.legend(fontsize=6.4, loc='upper right', labelspacing=0.28)
style.panel(ax, '(b)', dx=-0.15, fs=8.8)

style.save(fig, 'QUAL_cost'); style.report(fig, 'QUAL_cost'); plt.close(fig)
log('  reports/figs/QUAL_profile.png, QUAL_cost.png  已写出')
w()
w('（QUAL_glass.png 并入 QUAL_profile 的 (b) 面板）')
log('')
log('完成。')
LOG.close()
