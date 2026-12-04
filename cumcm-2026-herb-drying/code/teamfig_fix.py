# -*- coding: utf-8 -*-
"""修正版 fig6 / fig9（团队图重绘，数值全部取自可复算的 npz）

修正的两处硬伤（均落在 42 °C **截断点**上）：
  1. figs_state.py:253-254 的 loss70/loss90 为**硬编码**，其中 42 °C 项错误：
     0.700 → 真值 **0.673**（Ea=70）；0.586 → 真值 **0.564**（Ea=90）。
     其余 5 个温度逐位吻合（本次由 state4_sweep.npz 复算确认）。
  2. 42 °C 的 t_dry=72.00 h 是**仿真上限截断值**（72 h 内未达标）→
     图中改用空心标记 + 虚线 + 「≥72 h」标注，不得按等值点读。

数据源：results/team_state4_ea90/state4_sweep.npz
        （由 code/team_state4_ea90.py 生成；Ea=90 一路为本项目增补，可复现）
输出：reports/figs/team/fig6_schedules.png、reports/figs/team/fig9_sweep.png

样式（2026-09-12 重排）：统一走 code/style.py。
  · 按**最终版面尺寸**出图（A4 正文宽 160 mm = 6.30 in），字号 7–9 pt；
  · 图内不放标题，面板号统一 style.panel()；
  · 有序量用同色相饱和度分层：能耗 → cmap_seq('energy')；
    炉温 42/45/50.2/55/60/65 °C → ramp('temp', 6)；
  · 分类量（Ea=70 vs 90）用色盲安全的红/蓝对，并附实线-圆点 / 虚线-方点冗余编码。
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style                                                         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ = os.path.join(ROOT, 'results', 'team_state4_ea90', 'state4_sweep.npz')
FIG = os.path.join(ROOT, 'reports', 'figs', 'team')
os.makedirs(FIG, exist_ok=True)
MPa = 1e6

D = np.load(NPZ, allow_pickle=True)
Th, td, en = D['Th'], D['td'], D['en']
los, los90 = D['los'], D['los90']
sgmax, tgl, degl = D['sgmax'], D['tgl'], D['degl']

time_h = td.copy()
loss70 = los / los[2]
loss90 = los90 / los90[2]
TRUNC = 0                                                  # 42 °C 为截断点
names = ['42', '45', '50.2', '55', '60', '65']

style.use(size='paper')
plt.rcParams['savefig.pad_inches'] = 0.02

# ================= fig6：时间-品质-能耗 Pareto =================
fig, axes = plt.subplots(1, 2, figsize=(6.30, 2.80))
ax = axes[0]
m = np.ones(len(Th), bool); m[TRUNC] = False
sc = ax.scatter(time_h[m], loss70[m], c=en[m], s=34,
                cmap=style.cmap_seq('energy'),
                edgecolor='white', linewidth=0.5, zorder=3)
ax.scatter(time_h[TRUNC], loss70[TRUNC], s=34, facecolor='none',
           edgecolor=style.hl('bad'), lw=1.4, zorder=4)
ax.annotate('', xy=(74.5, loss70[TRUNC]), xytext=(time_h[TRUNC], loss70[TRUNC]),
            arrowprops=dict(arrowstyle='->', color=style.hl('bad'), lw=1.2))
for n, x, y in zip(names, time_h, loss70):
    off = (2, -12) if n == '42' else (5, 3)
    ax.annotate(n + '°C', (x, y), textcoords='offset points', xytext=off,
                fontsize=6.8, color='#1a1a1a')
ax.annotate('42 °C 截断：72 h\n上限内未达标（≥72 h）',
            xy=(time_h[TRUNC], loss70[TRUNC]), xytext=(69.0, 0.66),
            ha='right', va='bottom', fontsize=6.8, color=style.hl('bad'),
            arrowprops=dict(arrowstyle='->', lw=.8, color=style.hl('bad')))
ax.set_xlim(34, 82)
ax.set_ylim(0.58, 2.02)
ax.set_xticks([40, 50, 60, 70, 80])
ax.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
ax.set_xlabel('烘干时间 / h')
ax.set_ylabel('相对品质损失（$E_a$=70 kJ/mol）')
cb = plt.colorbar(sc, ax=ax, shrink=.86)
cb.set_label('能耗 / (kJ/m)', fontsize=7.5)
cb.ax.tick_params(labelsize=6.8)
style.panel(ax, '(a)', dx=-0.24)

ax = axes[1]
c70, c90 = style.hl('quality'), style.hl('time')
ax.plot(time_h[m], loss70[m], 'o-', color=c70, label='$E_a^{deg}$=70 kJ/mol')
ax.plot(time_h[m], loss90[m], 's--', color=c90, label='$E_a^{deg}$=90 kJ/mol')
ax.plot(time_h[TRUNC], loss70[TRUNC], 'o', mfc='none', mec=c70, mew=1.5)
ax.plot(time_h[TRUNC], loss90[TRUNC], 's', mfc='none', mec=c90, mew=1.5)
ax.axvline(57.09, color=style.dim('time', 0.9), ls=':', lw=.9)
ax.text(57.6, 1.52, '基线 50.2 °C', fontsize=6.8, color='#4d4d4d')
ax.annotate('42 °C：≥72 h（截断）', xy=(time_h[TRUNC], loss90[TRUNC]),
            xytext=(49.0, 0.12), fontsize=6.8, color='#4d4d4d',
            arrowprops=dict(arrowstyle='->', lw=.8, color='#8a8a8a'))
ax.set_xlim(33, 78); ax.set_ylim(0, 2.9)
ax.set_xticks([40, 50, 60, 70])
ax.set_xlabel('烘干时间 / h')
ax.set_ylabel('相对品质损失')
ax.legend(fontsize=6.8, loc='upper right')
style.panel(ax, '(b)', dx=-0.18)
style.save(fig, os.path.join('team', 'fig6_schedules'))
style.report(fig, 'team_fig6')
plt.close(fig)
print('fig6 ok  loss70[42]=%.3f (was 0.700)  loss90[42]=%.3f (was 0.586)'
      % (loss70[0], loss90[0]))

# ================= fig9：炉温扫描 =================
# 原 (a) 是**双 Y 轴**（左 max σθθ/MPa 绿、右 t_dry/h 蓝）：两套量纲共框，
# 刻度各说各话，且色盲读者无法把曲线与轴配对。现拆成上下两子图、共享 x：
#   (a) max σθθ(炉温)      (b) t_dry(炉温)
# 后面两个面板相应顺延为 (c)(d)。
fig = plt.figure(figsize=(6.30, 6.55))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.88, 1.05],
                      hspace=0.40, wspace=0.30)

# ---- (a) 炉温 -> max σθθ(R) ----
ax = fig.add_subplot(gs[0, :])
cs = style.hl('stress')
ax.plot(Th, sgmax, 'o-', color=cs, lw=1.5)
for x, y in zip(Th, sgmax):
    ax.annotate('%.0f' % y, (x, y), textcoords='offset points', xytext=(4, 4),
                fontsize=6.8, color=cs)
ax.axvline(50.165, color=style.dim('time', 0.9), ls=':', lw=.9)
ax.set_ylabel(r'max $\sigma_{\theta\theta}(R)$ / MPa', color=cs)
ax.tick_params(axis='y', labelcolor=cs)
ax.set_xlim(40, 68)
ax.set_ylim(0, 280)
style.panel(ax, '(a)', dx=-0.10)

# ---- (b) 炉温 -> 烘干时间（原 (a) 的右 Y 轴，现独立成图） ----
ax2 = fig.add_subplot(gs[1, :], sharex=ax)
mm = np.ones(len(Th), bool); mm[TRUNC] = False
ct = style.hl('time')
ax2.plot(Th[mm], td[mm], 's--', color=ct, lw=1.4)
ax2.plot(Th[TRUNC], td[TRUNC], 's', mfc='none', mec=ct, mew=1.5)
# 红线：42 °C 的 72.00 h 是 72 h 仿真上限的**截断值**，不得按等值点读，必须写「≥72 h」
ax2.annotate('42 °C：≥72 h\n（截断）', xy=(Th[TRUNC], td[TRUNC]),
             xytext=(53.6, 71.5), fontsize=6.8, color=ct,
             arrowprops=dict(arrowstyle='->', lw=.8, color=ct))
ax2.set_ylim(30, 78)
ax2.set_xlabel('炉温 / °C')
ax2.set_ylabel('烘干时间 / h', color=ct)
ax2.tick_params(axis='y', labelcolor=ct)
style.panel(ax2, '(b)', dx=-0.10)

# ---- (c) 表面应力历程（锁定口径），6 档炉温 = 有序量 ----
ax = fig.add_subplot(gs[2, 0])
for c, T0 in zip(style.ramp('temp', len(Th)), Th):
    tk = D['t_%s' % T0]; sk = D['sgl_%s' % T0]
    ax.plot(tk, sk / MPa, lw=1.3, color=c, label='%.0f °C' % T0)
style.band(ax, 8, 22, 'energy', alpha=0.12)
ax.axhline(0, color='#8a8a8a', lw=.7)
ax.set_xlim(0, 75)
ax.set_xlabel('时间 / h')
ax.set_ylabel(r'$\sigma_{\theta\theta}(R)$ / MPa')
ax.legend(fontsize=6.5, ncol=3, loc='upper right', labelspacing=0.3,
          columnspacing=0.8, handlelength=1.2)
style.panel(ax, '(c)', dx=-0.26)

# ---- (d) 玻璃化起始时刻 vs 冻结错配 ----
ax = fig.add_subplot(gs[2, 1])
cc = style.hl('latent')
ax.plot(tgl, degl, 'o-', color=cc, lw=1.5)
for x, y, n in zip(tgl, degl, ['42', '45', '50.2', '55', '60']):
    off = (4, 2) if n == '60' else (3, -9)
    ax.annotate(n + '°C', (x, y), textcoords='offset points', xytext=off,
                fontsize=6.8, color='#1a1a1a')
ax.set_xlim(5, 19)
ax.text(15.0, 4.2, '65 °C：全程未玻璃化\n（$\\sigma_{max}$ 塌缩到 2.4 MPa）',
        fontsize=6.8, color='#4d4d4d', ha='center')
ax.set_xlabel(r'玻璃化起始时刻 $t_{gl}$ / h')
ax.set_ylabel(r'冻结错配 $\Delta\varepsilon^*(t_{gl})$ / %')
style.panel(ax, '(d)', dx=-0.26)
_TD3_P, _TD4_P = style.prod_tdry()
# ⚠️ 相邻字符串字面量是**拼接**不是换行：不写 '\n' 就会拼成一条 190 字单行，
# 冲出 756 pt 的正文字栏（实测溢出 423 pt）。每行末尾必须显式换行。
style.note(fig, '口径：本图为前期炉温扫描（附录3、ε=0、固定 R 口径），\n'
                '50.165 °C 恒温的 t_dry = %.4f h；生产配置（N=200、附录3）\n'
                't_dry = %.4f h，两者相差 %.2f%%。\n'
                '(b) 的 42 °C 点是 72 h 仿真上限的截断值（真实值 ≥72 h），'
                '不得当作 72.00 h 的等值点引用。'
                % (td[2], _TD3_P, 100.0 * (td[2] - _TD3_P) / _TD3_P))
style.save(fig, os.path.join('team', 'fig9_sweep'))
style.report(fig, 'team_fig9')
plt.close(fig)
print('fig9 ok')
print('written ->', FIG)
