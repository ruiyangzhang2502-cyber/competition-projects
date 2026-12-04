# -*- coding: utf-8 -*-
"""总装层主图：最终工艺认证卡（CERT_main.png）

内容全部为**已落盘结果的搬运**，不产生任何新数值：
  · P1–P4 点估计 + A/B 层不确定区间（来源 reports/UQ.md、ROUTE_G0.md）
  · 验证覆盖矩阵（来源 reports/AUDIT.md A1–A12、VERIFY.log、UQ.md）
输出：reports/figs/CERT_main.png / .pdf

设计要点（2026-09-12 重画）：
  · 按**最终版面尺寸**出图（A4 正文宽 160 mm = 6.30 in），字号取 7–9 pt，
    不做二次缩放 —— 图内文字在论文里就是 7–9 pt。
  · 面板编号统一 (a)/(b)，图内不放大标题（标题交论文 caption）。
  · (a) 用「同色相饱和度分层」：B 层（主口径）高饱和、A 层低饱和；
    题面 "2–3 天" 区间用低饱和绿带标出，不抢数据。
  · (b) **转置为「检查项为行、问题为列」**——中文检查名横排可读；
    "不适用"（A6b 冻结-λ 仅对含收缩的 P4 适用）**必须画成浅灰 N/A，不能画成红色**，
    否则主图看起来像"有 3 项审计失败"。
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style

REP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reports')
FIG = os.path.join(REP, 'figs')
os.makedirs(FIG, exist_ok=True)

style.use(size='paper')

# ---- 数据（只搬运，不新算）----
TD = {
    '问题3（不含收缩）': dict(pt=57.1719, A=(56.17, 58.76), B=(48.98, 69.76)),
    '问题4（含收缩）':   dict(pt=50.8229, A=(50.45, 51.46), B=(43.74, 61.63)),
}
CHECKS = ['A2  公式核对', 'A4  时间步无关', 'A5  网格无关', 'A6  独立数值法',
          'A7  离散守恒', 'A8  物理界', 'A9  Picard 收敛', 'A6b 冻结-λ 对照']
PROBS = ['问题1', '问题2', '问题3', '问题4']
COVER = np.array([
    [1, 1, 1, 0],   # A2
    [1, 1, 1, 1],   # A4
    [1, 1, 1, 1],   # A5
    [1, 0, 1, 0],   # A6
    [1, 1, 1, 1],   # A7
    [1, 1, 1, 1],   # A8
    [1, 1, 1, 1],   # A9
    [0, 0, 0, 1],   # A6b  ← 仅 P4 适用，其余为"不适用"
], float)

fig = plt.figure(figsize=(6.30, 3.30))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.06], wspace=0.30)

# =================== (a) t_dry 点估计 + 不确定区间 ===================
ax = fig.add_subplot(gs[0, 0])
ys = np.arange(len(TD))[::-1]

# 题面 "2–3 天" = 48–72 h 可行带（低饱和背景，不抢数据）
ax.axvspan(48, 72, color=style.dim('ok', 0.9), alpha=0.35, lw=0, zorder=0)
ax.text(60, -0.66, '题面「2–3 天」= 48–72 h', fontsize=6.8,
        ha='center', va='center', color='#4e7a55')

# 嵌套区间：B 层（主口径）粗浅条在下，A 层细深条叠其上；点估计为高饱和实心点
cA, cB = style.hl('temp'), style.dim('temp', 0.75)
for y, (name, d) in zip(ys, TD.items()):
    ax.plot([d['B'][0], d['B'][1]], [y] * 2, color=cB, lw=7.0,
            solid_capstyle='butt', zorder=3)
    ax.plot([d['A'][0], d['A'][1]], [y] * 2, color=cA, lw=3.4,
            solid_capstyle='butt', zorder=4)
    # 端帽：A/B 两层端点各画一小段竖线。A 层最窄处（问题4）只有 1.01 h，
    # 在 6.30 in 版面上不足 6 pt，只有靠端帽才能把它和「一条细线」区分开。
    for _xx, _cc, _hh in ((d['B'][0], cB, 0.15), (d['B'][1], cB, 0.15),
                          (d['A'][0], cA, 0.12), (d['A'][1], cA, 0.12)):
        ax.plot([_xx, _xx], [y - _hh, y + _hh], color=_cc, lw=1.1,
                solid_capstyle='butt', zorder=5)
    ax.plot([d['pt']], [y], 'o', color=style.hl('latent'), ms=7.0,
            mec='white', mew=1.3, zorder=6)
    ax.text(d['pt'] + 0.9, y + 0.085, '%.4f h' % d['pt'], va='bottom',
            fontsize=8.2, fontweight='bold', color=style.hl('latent'))
    # A 层区间端点数值直接印出（读者不必拿尺去量那 1 h 的宽度）
    ax.text(d['A'][0] - 0.7, y - 0.22, 'A: %.2f – %.2f h' % (d['A'][0], d['A'][1]),
            ha='right', va='top', fontsize=6.5, color=cA)

# 图例放在**数据区上方空带**内（行只在 y=0/1，y≥1.3 是纯空白），不压任何数据
hB = plt.Line2D([], [], color=cB, lw=7.0, solid_capstyle='butt')
hA = plt.Line2D([], [], color=cA, lw=3.4, solid_capstyle='butt')
hP = plt.Line2D([], [], color=style.hl('latent'), marker='o', ls='none', ms=6.5,
                mec='white', mew=1.1)
ax.legend([hP, hB, hA],
          ['点估计', 'B 层（主口径，含 $D$）', 'A 层（仅 $h,h_m$）'],
          loc='upper left', fontsize=6.9, handletextpad=0.5, labelspacing=0.35)

ax.set_yticks(ys)
ax.set_yticklabels(list(TD.keys()), fontsize=8.4)
ax.set_ylim(-0.80, 2.05)
ax.set_xlim(41, 76)
ax.set_xlabel('烘干达标时刻 $t_{dry}$ / h', fontsize=8.6)
ax.set_xticks([45, 55, 65, 75])
style.panel(ax, '(a)', dx=-0.32)

# =================== (b) 审计覆盖矩阵 ===================
ax = fig.add_subplot(gs[0, 1])
# 通过格用参考调色板的绿 C('ok')=#4EA660（原用 style.hl('ok')，即同色相满饱和，
# 在成图里偏艳、跳出色板）；N/A 用中性灰 #D9D9D9，绝不用红色（红线：N/A ≠ 失败）。
cOk, cNa = style.C('ok'), '#D9D9D9'
for i in range(COVER.shape[0]):
    for j in range(COVER.shape[1]):
        ok = COVER[i, j] > 0
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1,
                               fc=cOk if ok else cNa, ec='white', lw=1.2))
        ax.text(j, i, '√' if ok else 'N/A', ha='center', va='center',   # √ 用 U+221A：微软雅黑有该字形，U+2713 无
                fontsize=7.6 if ok else 6.0,
                color='white' if ok else '#8a8a8a',
                fontweight='bold' if ok else 'normal')
ax.set_xlim(-0.5, len(PROBS) - 0.5)
ax.set_ylim(len(CHECKS) - 0.5, -0.5)
ax.set_xticks(range(len(PROBS)))
ax.set_xticklabels(PROBS, fontsize=7.0)
ax.set_yticks(range(len(CHECKS)))
ax.set_yticklabels(CHECKS, fontsize=7.0)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
# 计数口径必须与网格严格一致：网格是「检查项 × 问题」的矩阵，而非 12 条清单。
# 原写「12/12 项通过」对不上任何可数对象（8 行/32 格/26 有效格都不是 12），
# 现由 COVER 动态计数，行列数与格子数永远与图上画的一致。
N_ROW, N_COL = COVER.shape
N_OK = int(COVER.sum())
N_NA = int(COVER.size - N_OK)
# ⚠️ 这行脚注**必须放在 figure 层**（原来是 ax.text(0.5, -0.19, transform=ax.transAxes)）。
# 那写法让 constrained_layout 把这条 ~85 字的横排长文算进 (b) 的紧致包围盒，
# 结果**两个子图都被压塌**：实测 AX0 宽 42.3 pt、AX1 宽 35.8 pt，并抛出
# 「constrained_layout not applied because axes sizes collapsed to zero」，
# 于是 (a) 的刻度 45/50/55… 叠字、(b) 的列头 问题1/问题2 叠字、N/A 溢出格子。
# 放到 fig 层后轴框恢复正常宽度。
style.note(fig, '%d 项检查 × %d 个问题，共 %d 格：%d 格有效、全部通过。\n'
                '%d 格灰色 N/A = 该检查对本题型不适用（非失败）。'
                % (N_ROW, N_COL, int(COVER.size), N_OK, N_NA), y=-0.012)
style.panel(ax, '(b)', dx=-0.30)

fig.savefig(os.path.join(FIG, 'CERT_main.png'), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(FIG, 'CERT_main.pdf'), bbox_inches='tight')
style.report(fig, 'CERT_main')
plt.close(fig)
print('written', os.path.join(FIG, 'CERT_main.png'))
