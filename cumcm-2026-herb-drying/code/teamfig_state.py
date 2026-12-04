# -*- coding: utf-8 -*-
"""团队图重画（第一批 fig1–fig5）—— 纯 restyle，数值零改动
====================================================================
对应原脚本：交接资料/_unified_delivery_20260912/02_代码/figs_state.py
输出：reports/figs/team/fig{1..5}_*.png + .pdf（文件名与原图完全一致）

数值口径
--------
figs_state.py 里的 **数值计算部分（runA 有限差分 + 附件 xlsx 读数 + 各派生量）
逐行照搬**，只改绘图部分。已用 `results` 之外的 npz 交叉验证：
`state4_data.npz` 的 ts/R/Cbar/Cc/Cs/Tc/Ts 及 C、T 全场的复算最大偏差为 0.0
（见本次工作的核对记录），说明并未重算任何物理量。

路径修正（原脚本已失效）
------------------------
原脚本 `ATT = BASE/'..'/'附件'`（= _unified_delivery_20260912/附件）**不存在**。
本脚本按 交接资料/06_题目与附件/附件 → 原题文件夹/A题/附件 的顺序自动定位，
只读，不写入 交接资料/ 下任何文件。

样式（code/style.py）
---------------------
· 最终版面尺寸出图（A4 正文宽 160 mm = 6.30 in），不做二次缩放，字号 6.5–7 pt；
· 图内不放标题；多面板才打 style.panel() 面板号（与 code/process.py 等单面板图一致）；
· 有序量（阶段 I/II/III、阈值 t90/t95/t99）→ style.ramp() 同色相浅→艳；
· 分类量（两种标度、表面 vs 中心路径）→ 参考调色板 + 线型/marker 冗余编码；
· 关键点（玻璃化判据穿越点 Cg）→ style.hl() 高饱和强调。
"""
import os
import sys

import numpy as np
from openpyxl import load_workbook
from scipy.linalg import solve_banded
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style                                                         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGW = 6.30                       # A4 正文宽 160 mm
NEUT = style.hl('ref', 0.0)       # 中性灰：参考线 / 基线（不抢数据）


def _att_dir():
    """定位附件目录（原脚本路径已失效；按优先级回退，全部只读）。"""
    cands = [
        os.path.join(ROOT, '交接资料', '_unified_delivery_20260912',
                     '06_题目与附件', '附件'),
        os.path.join(ROOT, '原题文件夹（请勿删改内容）', 'A题', '附件'),
    ]
    for c in cands:
        if os.path.exists(os.path.join(c, '附件1.xlsx')):
            return c
    raise FileNotFoundError('找不到 附件1.xlsx；已尝试: %s' % cands)


ATT = _att_dir()

# ==========================================================================
# 数值部分：照搬 figs_state.py（未做任何修改）
# ==========================================================================
wb = load_workbook(os.path.join(ATT, '附件1.xlsx'), data_only=True)
rows = list(wb.active.iter_rows(min_row=2, values_only=True))
t_bc = np.array([r[0] for r in rows], float)
T_air = np.array([r[1] for r in rows], float)
C_air = np.array([r[2] for r in rows], float)
T_SW, C_SW = float(T_air[-1]), float(C_air[-1])
wb2 = load_workbook(os.path.join(ATT, '附件2.xlsx'), data_only=True)
rows2 = list(wb2.active.iter_rows(min_row=2, values_only=True))
t_R = np.array([r[0] for r in rows2], float)
R_cm = np.array([r[1] for r in rows2], float)
R_m = R_cm * 0.01
R_spl = PchipInterpolator(t_R, R_m)
C0 = 2.55


def bc(t):
    if t <= t_bc[-1]:
        return float(np.interp(t, t_bc, T_air)), float(np.interp(t, t_bc, C_air))
    return T_SW, C_SW


def props_app4(C, T):
    D = 4.2e-4 * np.exp(-0.30 / np.maximum(C, 1e-9)) * np.exp(-3850.0 / (T + 273.15))
    return 760 + 90 * C, 1850 + 2150 * C / (C + 1), 0.12 + 0.20 * C / (C + 1), D


H, HM = 25.0, 8e-7


def step(u, K, s, coef, ubc, dt, dr, r, R):
    n = len(u)
    a = np.zeros(n); b = np.zeros(n); c = np.zeros(n); d = np.zeros(n)
    Km = 0.5 * (K[:-1] + K[1:])
    b[0] = s[0] / dt + 4 * Km[0] / dr ** 2
    c[0] = -4 * Km[0] / dr ** 2
    d[0] = s[0] * u[0] / dt
    rl = (np.arange(1, n - 1) - 0.5) * dr
    rr = (np.arange(1, n - 1) + 0.5) * dr
    A = rl * Km[:-1] / (r[1:-1] * dr ** 2)
    Cc = rr * Km[1:] / (r[1:-1] * dr ** 2)
    a[1:-1] = -A; b[1:-1] = s[1:-1] / dt + A + Cc; c[1:-1] = -Cc
    d[1:-1] = s[1:-1] * u[1:-1] / dt
    rlN = (n - 1 - 0.5) * dr
    V = R ** 2 - rlN ** 2
    AN = 2 * rlN * 0.5 * (K[-2] + K[-1]) / (dr * V)
    BN = 2 * R * coef / V
    a[n - 1] = -AN; b[n - 1] = s[n - 1] / dt + AN + BN
    d[n - 1] = s[n - 1] * u[n - 1] / dt + BN * ubc
    ab = np.zeros((3, n))
    ab[0, 1:] = c[:-1]; ab[1] = b; ab[2, :-1] = a[1:]
    return solve_banded((1, 1), ab, d)


def runA(dt=5.0, t_end=259200.0, snap=900.0):
    nN = 160
    dxi = 1.0 / nN
    xi = np.linspace(0, 1, nN + 1)
    w = np.empty(nN + 1)
    w[0] = (dxi / 2) ** 2
    w[1:-1] = 2 * xi[1:-1] * dxi
    w[-1] = 1 - (1 - dxi / 2) ** 2
    T = np.full(nN + 1, 28.0); C = np.full(nN + 1, 2.55)
    t = 0.0
    nst = int(t_end / dt)
    every = int(round(snap / dt))
    S = []
    for k in range(1, nst + 1):
        Tb, Cb = bc(t)
        R = float(R_spl(t)); dr = dxi * R; r = xi * R
        rho, cp, kk, D = props_app4(C, T)
        T = step(T, kk, rho * cp, H, Tb, dt, dr, r, R)
        C = step(C, D, np.ones_like(C), HM, Cb, dt, dr, r, R)
        t = k * dt
        if k % every == 0:
            S.append((t, R, C.copy(), T.copy(), float(np.sum(w * C))))
    return S, w, xi


print('running runA ...')
S, w, xi = runA()
S.insert(0, (0.0, 0.02, np.full(len(S[0][2]), 2.55),
             np.full(len(S[0][2]), 28.0), 2.55))
ts = np.array([s[0] / 3600 for s in S])
Rs = np.array([s[1] for s in S])
Cb = np.array([s[4] for s in S])
Cc = np.array([s[2][0] for s in S])
Cs = np.array([s[2][-1] for s in S])
Tc = np.array([s[3][0] for s in S])
Ts = np.array([s[3][-1] for s in S])

style.use(lang='zh', size='paper')
plt.rcParams['savefig.pad_inches'] = 0.02
TE = 6.8                                  # 图内小字统一字号

# ==========================================================================
# fig1 收缩三阶段
# ==========================================================================
th = t_R / 3600.0
dRdt = np.gradient(R_cm, th)

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(FIGW, 4.20))
# 原图是**双 Y 轴**（左 R/cm、右 |dR/dt|）——两套量纲共框、刻度各说各话，
# 且色盲读者无法把曲线与轴配对。改为上下两子图共享 x：
#   (a) R(t)         (b) |dR/dt|(t)
# 阶段带 I/II/III 与 t90/t95/t99 竖线**同时铺在两个子图**上，读者可直接对齐。
ax, ax2 = axes[0], axes[1]
# 阶段带：I/II/III 是**有序**阶段 → 同色相浅→艳（style.ramp）
pc = style.ramp('shrink', 3, lo=(0.06, 0.98), hi=(0.38, 0.87))
tlines = list(zip((10.0, 13.5, 22.0), style.ramp('time', 3)))
for a in (ax, ax2):
    a.axvspan(0, 6, color=pc[0], alpha=0.55, lw=0)
    a.axvspan(6, 22, color=pc[1], alpha=0.55, lw=0)
    a.axvspan(22, 72, color=pc[2], alpha=0.55, lw=0)
    for x, c in tlines:
        a.axvline(x, color=c, ls=':', lw=0.9, zorder=2)

ax.plot(th, R_cm, 'o-', ms=2.6, lw=1.1, color=style.hl('shrink'),
        zorder=4, label='实测 $R(t)$')
ax2.plot(th, -dRdt, 's--', ms=2.6, lw=1.0, color=style.hl('time'),
         zorder=3, label=r'收缩速率 $|\mathrm{d}R/\mathrm{d}t|$')

ax.text(10.0, 1.245, '$t_{90}$', ha='right', va='center', fontsize=TE, color='#1a1a1a')
ax.text(13.5, 1.245, '$t_{95}$', ha='left', va='center', fontsize=TE, color='#1a1a1a')
ax.text(22.0, 1.245, '$t_{99}$', ha='center', va='center', fontsize=TE, color='#1a1a1a')
ax.text(4.0, 1.905, 'I 塌缩', ha='center', va='bottom', fontsize=TE)
ax.text(14.0, 1.905, 'II 准理想收缩', ha='center', va='bottom', fontsize=TE)
ax.text(37.0, 1.905, 'III 玻璃化锁定 + 成孔', ha='center', va='bottom', fontsize=TE)
ax.set_ylim(1.16, 2.08)
ax.set_ylabel('半径 $R$ / cm')
ax2.set_ylim(0, float((-dRdt).max()) * 1.12)
ax2.set_xlim(0, 72)
ax2.set_xlabel('烘干时间 / h')
ax2.set_ylabel(r'$|\mathrm{d}R/\mathrm{d}t|$ / (cm/h)')
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=TE,
          labelspacing=0.32, handlelength=1.5, handletextpad=0.5)
style.panel(ax, '(a)', dx=-0.13)
style.panel(ax2, '(b)', dx=-0.13)
style.save(fig, os.path.join('team', 'fig1_shrinkage_phases'))
style.report(fig, 'team_fig1')
plt.close(fig)

# ==========================================================================
# fig2 β_implied 漂移 / 冻结后成孔
# ==========================================================================
q2 = (R_m / R_m[0]) ** 2
q3 = (R_m / R_m[0]) ** 3
CbA = np.array([np.interp(th, ts, Cb)])[0]
imp3 = (q3 * C0 - CbA) / (1 - q3)
imp2 = (q2 * C0 - CbA) / (1 - q2)
beta = 0.667

fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.00))
# ---- (a) β_implied 漂移：两种标度 = 分类量 → 蓝/橙 + 实心圆 / 空心方 ----
ax = axes[0]
c3, c2 = style.hl('time'), style.hl('energy')
ax.plot(th, imp3, '-', color=c3, lw=1.5, marker='o', markevery=10, ms=2.4,
        label='体积标度 $(R/R_0)^3$')
ax.plot(th, imp2, '--', color=c2, lw=1.5, marker='s', markevery=10, ms=2.3,
        mfc='none', label='面积标度 $(R/R_0)^2$')
ax.axhline(0.667, color=NEUT, ls=':', lw=1.0)
ax.text(71, 0.678, r'附录隐含 $\beta\approx0.67$', ha='right', va='bottom',
        fontsize=TE, color='#4d4d4d')
ax.axhline(0.57, color=style.hl('latent'), ls='-.', lw=1.1)
ax.text(71, 0.543, r'后期渐近 $\approx0.57$', ha='right', va='top',
        fontsize=TE, color=style.hl('latent'))
ax.axhline(0, color='#8a8a8a', lw=0.7)
ax.set_xlim(0, 72)
ax.set_xlabel('烘干时间 / h')
ax.set_ylabel(r'$\beta_{implied}$')
ax.legend(fontsize=TE, loc='lower right', labelspacing=0.3, handlelength=1.6)
style.panel(ax, '(a)', dx=-0.20)

# ---- (b) 相 III 成孔：观测体积比 vs 可加模型 ----
ax = axes[1]
i22 = int(np.argmin(np.abs(th - 22.0)))
Vr = q3 / q3[i22]
Wr = (beta + CbA) / (beta + CbA[i22])
ax.plot(th, Vr, '-', color=style.hl('time'), lw=1.5,
        label='实测 $V(t)/V(22\\,\\mathrm{h})$')
ax.plot(th, Wr, '--', color=style.hl('latent'), lw=1.5,
        label=r'可加模型 $(\beta+\bar C)/(\beta+\bar C_{22\mathrm{h}})$')
ax.fill_between(th, Wr, Vr, where=(Vr > Wr),
                color=style.dim('latent', 1.0), alpha=0.40, lw=0)
phif = 1 - Wr[-1] / Vr[-1]
yv = np.interp(46.0, th, Vr); yw = np.interp(46.0, th, Wr)
ax.annotate('体积已冻结、水分继续迁出\n故孔洞占终体积 $\\phi_f\\approx%.0f\\%%$'
            % (phif * 100),
            xy=(46.0, 0.5 * (yv + yw)), xytext=(19.5, 0.842), fontsize=TE,
            arrowprops=dict(arrowstyle='->', lw=0.8, color='#4d4d4d'))
ax.set_xlim(18, 72); ax.set_ylim(0.80, 1.035)
ax.set_xlabel('烘干时间 / h'); ax.set_ylabel('体积比（相对 22 h）')
ax.legend(fontsize=TE, loc='upper right', labelspacing=0.3, handlelength=1.6)
style.panel(ax, '(b)', dx=-0.20)
style.save(fig, os.path.join('team', 'fig2_beta_phi'))
style.report(fig, 'team_fig2')
plt.close(fig)

# ==========================================================================
# fig3 状态图 (C, T)：干燥路径穿过玻璃化转变
# ==========================================================================
TgW = -135.0
Tgs, kk_ = 65.0, 4.0


def tg(C):
    w1 = C / (1 + C)
    return (w1 * TgW + kk_ * (1 - w1) * Tgs) / (w1 + kk_ * (1 - w1))


Cg = 0.3205
fig, ax = plt.subplots(figsize=(FIGW, 3.60))
Cgrd = np.linspace(1e-3, 2.7, 400)
# 两个状态区：分类量 → 两个可辨色相的低饱和底 + 区内文字标签（冗余编码）
ax.fill_between(Cgrd, 0, tg(Cgrd), color=style.dim('shrink', 0.8), alpha=0.34, lw=0)
ax.fill_between(Cgrd, tg(Cgrd), 90, color=style.dim('temp', 0.8), alpha=0.30, lw=0)
ax.plot(Cgrd, tg(Cgrd), '-', color=style.hl('latent'), lw=1.8, zorder=5,
        label='$T_g(C)$（Gordon–Taylor，$T_{gs}$=65 °C, $k$=4）')
ax.text(0.70, 83, '橡胶态（$T>T_g$）', fontsize=TE + 0.2, color=style.hl('temp'))
ax.text(0.62, 11.0, '玻璃态（$T<T_g$）', ha='center', fontsize=TE + 0.2,
        color=style.hl('latent'))

ax.axhline(50.165, color=NEUT, lw=1.2, ls='--')
ax.text(2.66, 52.0, '炉温 $T$ = 50.2 °C', fontsize=TE, color='#4d4d4d', ha='right')

# 关键点：两条路径与 T_g(C) 的穿越点 → 高饱和强调
ax.plot(Cs, Ts, '-', color=style.hl('time'), lw=1.6, marker='o', markevery=6,
        ms=2.2, label='表面路径 $(C_s,T_s)$', zorder=6)
ax.plot(Cc, Tc, '--', color=style.hl('energy'), lw=1.6, marker='s', markevery=6,
        ms=2.2, mfc='none', label='中心路径 $(C_c,T_c)$', zorder=6)
style.mark(ax, Cg, tg(Cg), '', key='latent', xytext=(0, 0), arrow=False)
ax.annotate(r'$C_g\approx0.32$（数据标定）', xy=(Cg, tg(Cg)), xytext=(0.50, 61.5),
            fontsize=TE, arrowprops=dict(arrowstyle='->', lw=0.8, color='#4d4d4d'))
ax.annotate('起点\n(2.55, 28 °C)', xy=(2.55, 28), xytext=(2.16, 13.0),
            fontsize=TE, arrowprops=dict(arrowstyle='->', lw=0.8, color='#4d4d4d'))
ax.annotate('表面：$\\approx$8 h 玻璃化', xy=(0.318, 50.2), xytext=(0.90, 31.0),
            fontsize=TE, color=style.hl('time'),
            arrowprops=dict(arrowstyle='->', lw=0.8, color=style.hl('time')))
ax.annotate('中心：$\\approx$22 h 玻璃化', xy=(0.314, 50.2), xytext=(1.02, 68.5),
            fontsize=TE, color=style.hl('energy'),
            arrowprops=dict(arrowstyle='->', lw=0.8, color=style.hl('energy')))
ax.set_xlim(0, 2.7); ax.set_ylim(0, 90)
ax.set_xlabel('含水率 $C$ / (kg/kg d.b.)'); ax.set_ylabel('温度 / °C')
ax.legend(fontsize=TE, loc='upper right', labelspacing=0.3, handlelength=1.6)
style.save(fig, os.path.join('team', 'fig3_state_diagram'))
style.report(fig, 'team_fig3')
plt.close(fig)

# ==========================================================================
# fig4 双移动边界：收缩前沿 R(t) + 玻璃化前沿 r_g(t)
# ==========================================================================
rg = []
for (t, R, C, T, cbar) in S:
    w1 = C / (1 + C)
    TgC = (w1 * TgW + kk_ * (1 - w1) * Tgs) / (w1 + kk_ * (1 - w1))
    glassy = TgC > T
    i = len(glassy) - 1
    while i >= 0 and glassy[i]:
        i -= 1
    rg.append(0.0 if i < 0 else (i + 1) / len(glassy) * R)
rg = np.array(rg)

fig, ax = plt.subplots(figsize=(FIGW, 3.00))
cR = style.hl('time')
crg = style.hl('latent')
ax.plot(ts, Rs * 100, '-', color=cR, lw=1.8, label='外半径 $R(t)$')
ax.plot(ts, rg * 100, '-', color=crg, lw=1.8, label='玻璃化前沿 $r_g(t)$')
ax.fill_between(ts, rg * 100, Rs * 100, color=style.dim('latent', 1.0),
                alpha=0.35, lw=0, label='玻璃态壳层')
# 原图的这两处标注锚点被放大了 100 倍（锚在 y≈131/121，而曲线只有 1.31/1.21 cm），
# 因而在成图里**完全不可见**。此处仅把锚点改回曲线真实值，文字内容与时刻不变。
ax.annotate('壳层出现\n$t\\approx$8 h', xy=(8.0, float(np.interp(8.0, ts, Rs * 100))),
            xytext=(16.0, 1.62), fontsize=TE, color='#1a1a1a',
            arrowprops=dict(arrowstyle='->', lw=0.8, color=crg))
ax.annotate('整体玻璃化\n$t\\approx$22 h = $t_{99}$',
            xy=(22.0, float(np.interp(22.0, ts, Rs * 100))),
            xytext=(31.0, 1.36), fontsize=TE, color='#1a1a1a',
            arrowprops=dict(arrowstyle='->', lw=0.8, color=crg))
ax.set_xlim(0, 72); ax.set_ylim(0, 2.15)
ax.set_xlabel('烘干时间 / h'); ax.set_ylabel('半径 / cm')
ax.legend(fontsize=TE, loc='upper right', labelspacing=0.3, handlelength=1.6)
style.save(fig, os.path.join('team', 'fig4_front'))
style.report(fig, 'team_fig4')
plt.close(fig)

# ==========================================================================
# fig5 差异收缩（应力代理）与早期危险窗口
# ==========================================================================
alpha_L = 1.0 / (3.0 * (0.667 + C0))
eps = alpha_L * (Cc - Cs) * 100

fig, ax = plt.subplots(figsize=(FIGW, 2.80))
# 原图是「纯绿主曲线 + 红色风险窗口/红字」的红绿并置（色盲不友好）。
# 改：主曲线走 C('temp') 蓝；风险窗口底色走低饱和橙 dim('energy')；
# 强调文字走 #E95351（style.C('bad')）。
# 注：style.hl('stress') 的色相取自 ROLE['stress']=PALETTE[4]=#4EA660，是**绿**不是红，
# 与任务书括注的 #E95351 不符 —— 故此处直接用 C('bad') 取到那个红，
# 若写成 hl('stress') 反而会重新引入绿色。
C_RISK = style.C('bad')
ax.fill_between(ts, 0, eps, where=(ts <= 6), color=style.dim('energy', 0.9),
                alpha=0.35, lw=0)
ax.plot(ts, eps, '-', color=style.C('temp'), lw=1.6)
ax.axvline(4, color=NEUT, ls=':', lw=0.9)
ax.text(4.25, eps.max() * 0.93, '预热结束', fontsize=TE, color='#4d4d4d')
ax.text(1.7, eps.max() * 0.50, '开裂风险窗口\n（最初数小时）', fontsize=TE,
        color=C_RISK)
ax.set_ylim(0, eps.max() * 1.10)
ax.set_xlim(0, 72)
ax.set_xlabel('烘干时间 / h')
ax.set_ylabel(r'差异收缩 $\varepsilon_{diff}=\alpha_L(C_c-C_s)$ / %')
style.save(fig, os.path.join('team', 'fig5_stress'))
style.report(fig, 'team_fig5')
plt.close(fig)

# ==========================================================================
print('--- 数值核对（应与原图完全一致）---')
print('fig1  t90/t95/t99 标注线 = 10 / 13.5 / 22 h（原脚本硬编码）')
print('fig2  phif = %.6f  -> %.0f%%' % (phif, phif * 100))
print('fig3  tg(Cg=%.4f) = %.4f °C ; 炉温 50.165 °C' % (Cg, tg(Cg)))
print('fig4  R(8h)=%.4f cm  R(22h)=%.4f cm  rg(8h)=%.4f cm'
      % (np.interp(8, ts, Rs * 100), np.interp(22, ts, Rs * 100),
         np.interp(8, ts, rg * 100)))
print('fig5  eps.max = %.4f %% @ t = %.2f h' % (eps.max(), ts[np.argmax(eps)]))
print('written ->', os.path.join(ROOT, 'reports', 'figs', 'team'))
