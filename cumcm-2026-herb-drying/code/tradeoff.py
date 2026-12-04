# -*- coding: utf-8 -*-
"""多目标口径对照与三维权衡图（TRADEOFF_main.png）

**只搬运已落盘的数字，不重解任何 PDE。**
数据源：
  · results/team_state4_ea90/state4_sweep.npz（团队 state_theory4 炉温扫描，本项目已复算）
      Th   炉温 °C
      td   达标时长 h（42 °C 为 72 h 仿真上限的**截断值**）
      en   能耗 kJ/m
      sgmax max σ_θθ(R) MPa（理想口径，Q3 统一固定 R）
      los / los90  ∫exp(−Ea/RT)dt，Ea = 70 / 90 kJ/mol
  · reports/PROCESS.md §1（本文 ε=1 恒温族 SMER，用于"能耗口径"旁证）
  · reports/QUALITY.md §3.2（保留率绝对刻度锚点）
输出：reports/figs/TRADEOFF_main.png / .pdf

设计要点（2026-09-12 重画）
--------------------------
* **炉温是有序量** ⟹ 全图温度一律用 `style.ramp('temp', 6)` 同色相饱和度渐变，
  由浅到艳表示 42 → 65 °C；不再用 rainbow / 分类色，也不再让颜色去编码别的量。
* **饱和度对比**：Ea=70（主）高饱和、Ea=90（次）同色相低饱和——一眼分主次。
* 版面按 A4 正文宽 6.30 in 出图，字号 6.5–9 pt，**不做二次缩放**。
* 关键点用高饱和品红强调：50.165 °C 基准点、65 °C 口径失效点、42 °C 截断点。
"""
import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
import herb                                                     # 只取 L_VAP 常数，不跑求解器

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ = os.path.join(ROOT, 'results', 'team_state4_ea90', 'state4_sweep.npz')
PMD = os.path.join(ROOT, 'reports', 'PROCESS.md')
FIG = os.path.join(ROOT, 'reports', 'figs')
os.makedirs(FIG, exist_ok=True)

style.use(size='paper')


def smer_eta_rows(path):
    """从 reports/PROCESS.md 的恒温扫描表读附录3、ε=1 的 (T_air, SMER, η)。

    为什么不 import code/process.py 复用它的 sweep()：process.py 是**无 __main__
    保护的顶层脚本**，import 它会立刻把 8 温度 × 2 附录 × 2 口径 × 400 h 全部重解一遍
    （上千次 PDE）。而 PROCESS.md 正是 process.py 自己写出来的表，属同源产物，
    读取成本为零、口径一致。
    ε=1（含相变潜热）是唯一有物理意义的能耗口径：ε=0 行省略潜热项，
    其 SMER/η 会超过理论上限数十倍（见 PROCESS.md 的「读表须知」）。
    """
    out = []
    with io.open(path, encoding='utf-8') as f:
        for line in f:
            if not line.startswith('|'):
                continue
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            if len(c) != 10:
                continue
            try:
                ta, prob, eps = float(c[0]), int(c[1]), int(c[2])
                smer, eta = float(c[6]), float(c[7])
            except ValueError:            # 表头 / 分隔行 / '附件1' 行
                continue
            if prob == 3 and eps == 1:
                out.append((ta, smer, eta))
    out.sort()
    return out


_SE = smer_eta_rows(PMD)
if len(_SE) < 4:
    raise RuntimeError('未能从 %s 解析出附录3/ε=1 的 SMER-η 扫描行（仅 %d 条）'
                       % (PMD, len(_SE)))
Te = np.array([r[0] for r in _SE])
smer = np.array([r[1] for r in _SE])
eta = np.array([r[2] for r in _SE])
LIM_SMER = 3.6e6 / herb.L_VAP                  # SMER 的理论上限 1/L [kg/kWh]

D = np.load(NPZ, allow_pickle=True)
Th, td, en = D['Th'], D['td'], D['en']
los, los90, sg = D['los'], D['los90'], D['sgmax']
TGL = D['tgl']                       # 首次玻璃化时刻 h（65 °C 为 nan）
TRUNC = 0                            # 42 °C 是截断点
REF = 2                              # 50.165 °C 为归一化参考
N = len(Th)

L70 = los / los[REF]                 # 相对品质损失（Ea=70，主口径）
L90 = los90 / los90[REF]             # 相对品质损失（Ea=90，次口径）
t_rel = td / td[REF]
e_rel = en / en[REF]
s_rel = sg / sg[REF]

m = np.ones(N, bool); m[TRUNC] = False
NAMES = ['42', '45', '50.2', '55', '60', '65']

# 温度 → 同色相饱和度渐变（有序！）；越热越艳，视线自然被高温端吸走
TC = style.ramp('temp', N)                      # 6 档，浅 → 浓
TCM = {i: TC[i] for i in range(N)}
HL = style.hl('latent')                         # 高饱和强调色（关键点）


# constrained_layout 会把 gridspec 的 hspace 放大成大片留白 → 本图手动排版
fig = plt.figure(figsize=(6.30, 4.90), layout=None)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.94], hspace=0.20, wspace=0.34)

# ============== (a) 四个目标归一化 vs 炉温：温度是唯一单旋钮 ==============
ax = fig.add_subplot(gs[0, :])
cT = style.hl('temp')          # 时间
cE = style.C('energy')         # 能耗
cS = style.hl('stress')        # 应力
cQ1 = style.hl('quality')      # 品质 Ea=70（主，高饱和）
cQ2 = style.dim('quality', 0.85)   # 品质 Ea=90（次，同色相低饱和）

ax.axhline(1.0, color='#9a9a9a', ls=':', lw=0.9, zorder=1)
ax.plot(Th[m], t_rel[m], '-o', color=cT, lw=1.8, ms=4.0, label='$t_{dry}$（时间）', zorder=5)
ax.plot(Th[m], e_rel[m], '-^', color=cE, lw=1.8, ms=4.2, label='能耗', zorder=4)
ax.plot(Th[m], s_rel[m], '-D', color=cS, lw=1.8, ms=3.8, label=r'max $\sigma_{\theta\theta}(R)$（应力）',
        zorder=4)
ax.plot(Th[m], L70[m], '-s', color=cQ1, lw=1.9, ms=4.0,
        label=r'品质损失 $E_a$=70 kJ/mol', zorder=5)
ax.plot(Th[m], L90[m], '--s', color=cQ2, lw=1.4, ms=3.2,
        label=r'品质损失 $E_a$=90（次口径）', zorder=3)

# 基准竖线 + 42 °C 截断空心点
ax.axvline(Th[REF], color='#9a9a9a', ls=':', lw=0.9, zorder=1)
ax.scatter([Th[TRUNC]], [t_rel[TRUNC]], s=46, facecolor='white', edgecolor=cT, lw=1.6, zorder=6)
ax.scatter([Th[TRUNC]], [L70[TRUNC]], s=46, facecolor='white', edgecolor=cQ1, lw=1.6, zorder=6)
ax.annotate('42 °C 是 72 h 仿真上限的截断值（真实值 ≥72 h）',
            xy=(Th[TRUNC], t_rel[TRUNC]), xytext=(46.2, 0.44), fontsize=6.4,
            color=style.hl('temp'), zorder=7, ha='left',
            # 白色描边：该注记横跨 (a) 的多条曲线，无描边时曲线会从字缝里穿过去
            path_effects=[pe.withStroke(linewidth=2.2, foreground='white')],
            arrowprops=dict(arrowstyle='->', lw=0.8, color=style.hl('temp'),
                            shrinkA=2, shrinkB=4))
ax.text(Th[REF] + 0.45, 1.04, '基准 50.165 °C', fontsize=6.4, rotation=90,
        va='bottom', color='#7a7a7a')

ax.set_xlabel('恒温炉温 / °C', fontsize=8.4)
ax.set_ylabel('相对 50.165 °C 的值', fontsize=8.4)
ax.set_ylim(0.30, 2.70)
ax.set_xlim(40.6, 66.6)
ax.set_xticks(Th)
ax.set_xticklabels(NAMES)
# 图例移出坐标区、横排置于面板上方：原来 5 条挤在左上角单栏、6.5 pt，
# 与折线端部和基准竖线抢空间。坐标区外排两行，字号提到 6.8 pt。
ax.legend(fontsize=6.8, ncol=3, loc='lower left', bbox_to_anchor=(0.0, 1.005),
          columnspacing=1.0, labelspacing=0.30, handletextpad=0.5,
          handlelength=1.6, borderaxespad=0.0)
style.panel(ax, '(a)', dx=-0.055)

# ============== (b) 时间–品质 Pareto，点色 = 炉温 ==============
ax = fig.add_subplot(gs[1, 0])
bnd = np.concatenate([[Th[0] - 2], (Th[:-1] + Th[1:]) / 2, [Th[-1] + 2]])
norm = BoundaryNorm(bnd, ncolors=256)
ax.plot(td[m], L70[m], '-', color='#c9c9c9', lw=1.2, zorder=2)
sc = ax.scatter(td, L70, c=Th, cmap=style.cmap_seq('temp'), norm=norm,
                s=42, edgecolor='white', linewidth=0.7, zorder=4)
# 截断点：空心 + 右向箭头，表示真实值在更右侧
ax.scatter([td[TRUNC]], [L70[TRUNC]], s=42, facecolor='white',
           edgecolor=HL, lw=1.6, zorder=6)
ax.annotate('', xy=(76, L70[TRUNC]), xytext=(td[TRUNC], L70[TRUNC]),
            arrowprops=dict(arrowstyle='->', color=HL, lw=1.1))
# ⚠️ 截断说明原来是 ha='left' 从 (td[0],·) 起向右排，而 td[0]≈72 h、xlim 右端 80：
#    短短 4 个汉字 + 括号必须挤到 x>80 之外，被 tight bbox 吃成**截断的「（截断）」**，
#    读者正好看不到「截断」二字 —— 这是把「诚实标注」变成了误导。改为 ha='right'
#    从箭头尖端向左排，并把 xlim 收到 77（原 80 是纯死区，只为了放下这行字）。
ax.annotate('42 °C（截断）', (76, L70[TRUNC]), textcoords='offset points',
            xytext=(0, -13), fontsize=6.3, color=HL, ha='right')
# 基准点高饱和强调
ax.scatter([td[REF]], [L70[REF]], s=90, facecolor='none', edgecolor=HL, lw=1.5, zorder=7)
ax.annotate('基准 50.165 °C', (td[REF], L70[REF]), textcoords='offset points',
            xytext=(6, 8), fontsize=6.4, color=HL, fontweight='bold')
for i, n in enumerate(NAMES):
    if i in (TRUNC, REF):
        continue
    ax.annotate(n + ' °C', (td[i], L70[i]), textcoords='offset points',
                xytext=(4, 4), fontsize=6.3, color=TCM[i])
ax.set_xlim(36, 77); ax.set_ylim(0.58, 2.02)
ax.set_xlabel('达标时长 $t_{dry}$ / h', fontsize=8.0)
ax.set_ylabel(r'相对品质损失（$E_a$=70）', fontsize=8.0)
cb = fig.colorbar(sc, ax=ax, ticks=Th, pad=0.03, fraction=0.055)
cb.set_label('炉温 / °C', fontsize=7.0)
cb.ax.tick_params(labelsize=6.6)
cb.ax.set_yticklabels(NAMES)
style.panel(ax, '(b)', dx=-0.20)

# ============== (c) 能耗口径：SMER / 热效率 η 随炉温 ==============
# 原 (c) 画的是 σθθ–炉温，与 DECISION_table 的 (a)/(b) 是同一数据的又一次重复；
# 改画能耗口径，与 (a) 的时间-品质轴正交，补上"升温省时但单位能耗变差"的一维。
# 口径：**只用 ε=1（含相变潜热）行**。ε=0 行省略潜热，SMER/η 超过理论上限
#      数十倍，没有物理意义，本文不引用（PROCESS.md「读表须知」）。
# 注：η 与 SMER/(1/L) 由定义恒等（η = E_lat/E_conv = SMER·L/3.6e6），
#     故 (c) 只画一条曲线、用 η 作纵标，SMER 的绝对值以文字直读给出；
#     若画成两条会完全重合，反而让读者以为丢了一条。
ax = fig.add_subplot(gs[1, 1])
cEta = style.C('energy')
# ⚠️ 这里原来把 η>1 涂成红带、写「物理硬界 η≤1」，并说 ε=0 的 21–39 是「超硬界数十倍」。
# 这与本项目自己的 reports/PROCESS.md §1「能量闭合自检」**直接冲突**，是错的：
#   离散恒等式 E_conv − E_lat = ΔE_sto（逐行残差 ≤28.3‰）；
#   料块降温（ΔE_sto<0）时其显热释放补贴蒸发，故 E_conv<E_lat、η = 1+|ΔE_sto|/E_conv > 1，
#   这是**物理**，不是数值残差 —— PROCESS.md 记的 ε=1 十八行 η ∈ [0.941, 1.007]，确有 >1 的行。
#   真正的界是 η ≤ 1+|ΔE_sto|/E_conv；「η≤1」只在「唯一热源是对流且料块不降温」时成立。
#   而 ε=0 的 21–39 根本不是"越界"：该口径省略潜热项，E_conv 只含显热，比值已不是效率。
# 故删掉红色禁区带，只留一条中性参考线，把机理由脚注讲清。
ax.axhline(1.0, color='#8a8a8a', ls='--', lw=1.1, zorder=3)
ax.plot(Te, eta, '-o', color=cEta, lw=1.8, ms=4.0, zorder=4)
# η=1 参考线的说明**改为只在脚注给出**（原来画在右端 y=1.0018）。原因：本面板只有
# 1.6 in 宽，上边条是读值框唯一能落脚的空白，参考线文字与之必然打架；而脚注本来
# 就要解释这条线的物理含义，写在那里信息不丢。
# 两端直读：合并为一个读值框放进**右上方唯一的大片空白**（曲线自左上单调降到右下，
# x≳52 且 y 在曲线之上、η=1 线之下全是空的）。
# ⚠️ 原来两条标注各自贴着端点、偏移只有几 pt，结果 60/65 °C 的圆点正好打在
#    「1.5?4」「kWh」字样上（读者会把 SMER 读成 1.5?4），且 70 °C 那行落在 x≈55 处，
#    会被读成在标注 55–60 °C 段 —— 这是让数字读错，不是美观问题。
#    框打白底（alpha=0.92）是第二道保险：即使以后坐标微调让框边擦到曲线，
#    也不会有线从字上穿过。
ax.text(53.0, 0.9985,
        '40 °C：$\\eta$=%.3f\n'
        '70 °C：$\\eta$=%.3f\n'
        'SMER %.3f$\\rightarrow$%.3f' % (eta[0], eta[-1], smer[0], smer[-1]),
        fontsize=6.0, color=cEta, ha='left', va='top', linespacing=1.32,
        zorder=6, bbox=dict(boxstyle='square,pad=0.25', fc='white',
                            ec='none', alpha=0.92))
# ⚠️ 面板内原有一块 3 行小字说明，现已**整体移到脚注**。原因：本面板只有 1.6 in 宽、
# 0.078 的高度量程，曲线自左上单调降到右下，左下方那块"空白"其实只够 3 行 5.8 pt
# 文字，而第 2 行末端（x≈65）必然撞上 65 °C 的数据点 —— 实测圆点正好压在「（物理）」
# 三字上。脚注属于同一张图、就在图下方，信息不丢，面板内则彻底干净。
ax.set_xlim(38.5, 71.5); ax.set_ylim(0.930, 1.008)
ax.set_xticks([40, 45, 50, 55, 60, 65, 70])
ax.set_xlabel('恒温炉温 / °C', fontsize=8.0)
# ⚠️ ylabel 原来写成完整的 '热效率 η=E_lat/E_conv（≡ SMER / 1.593）'，长约 116 pt，
#    已超过本面板 ~105 pt 的高度：竖排文字上下都顶出坐标区，上端正好被 style.panel
#    打在图外左上角的 '(c)' 标签**压穿**（标签落在 ylabel 的字符上）。恒等关系在脚注
#    里已写明，ylabel 只需标出量名与恒等符号。
ax.set_ylabel(r'热效率 $\eta$（$\equiv$ SMER / %.3f）' % LIM_SMER, fontsize=8.0)
style.panel(ax, '(c)', dx=-0.26)

# 口径脚注：本图**只搬运已落盘数字**，不重解 PDE；单位与恒等关系写在这里，
# 因为 (c) 面板只有 1.6 in 宽，放不下这些说明（放进去就会与曲线/读值框打架）。
# ⚠️ 两条硬约束，缺一条就会出超宽成品（`audit` 的 [note] 检查就是为此加的）：
#    (1) 行尾必须显式 '\n' —— 相邻字符串字面量是**拼接**不是换行；
#    (2) 单行**不超过约 55 个汉字**（note 是 5.8 pt，图宽 6.30 in = 453.6 pt）。
#        第一版 4 行里有 3 行写到 90+ 汉字，被判定溢出 107 pt（≈1.14 倍图宽）。
style.note(fig,
           '口径：本图只搬运已落盘数字（炉温扫描 state4_sweep.npz + PROCESS.md §1 的 ε=1 恒温族），不重解 PDE。\n'
           '(a) 纵轴一律为「相对 50.165 °C 基准」的比值；42 °C 是 72 h 仿真上限的截断值（真实值 ≥72 h），不进入任何结论。\n'
           '(c) 仅取 PROB=3 的 ε=1 行；SMER 单位 kg/kWh，上界 = 1/$L_{vap}$ = %.3f，'
           '$\\eta$ 与 SMER 由定义恒等，故只画一条曲线而非两条重合线。\n'
           '(c) 灰虚线 = $\\eta$=1：仅当唯一热源是对流且料块不降温时才成立；'
           '料块降温释放显热补贴蒸发，故 $\\eta$ 可 >1（物理）。\n'
           'ε=0 行的 21–39 亦非越界：该口径省略潜热项后，该比值已不是效率（详见 PROCESS.md §1）。'
           % LIM_SMER)

fig.savefig(os.path.join(FIG, 'TRADEOFF_main.png'), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(FIG, 'TRADEOFF_main.pdf'), bbox_inches='tight')
style.report(fig, 'TRADEOFF_main')
plt.close(fig)

# ---------------- 打印可引用的表 ----------------
Q0 = 0.90          # QUALITY.md §3.2 文献锚定段（0.88–0.93）取中值
print('T/°C   t_dry/h   max_sig/MPa   E_rel   loss70_rel   loss90_rel   Qbar(Q0=%.2f)' % Q0)
for i, T in enumerate(Th):
    tag = '  >=72(trunc)' if i == TRUNC else ''
    print('%5.1f  %7.2f%s  %10.1f  %6.3f  %10.3f  %11.3f  %8.4f'
          % (T, td[i], tag, sg[i], e_rel[i], L70[i], L90[i], Q0 ** L70[i]))
print()
print('Qbar caliber: ln Q is proportional to the thermal-exposure integral, so')
print('  Qbar(T) = Qbar(50.165)^[los(T)/los(50.165)]  (identity for 1st-order kinetics')
print('  with a single Ea; here Ea=70 kJ/mol, NOT the 66.6 of QUALITY.md)')
print('written ->', os.path.join(FIG, 'TRADEOFF_main.png'))
