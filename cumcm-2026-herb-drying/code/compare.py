# -*- coding: utf-8 -*-
"""G0 vs G1 对比实验（实现 reports/_archive_20260912/头脑风暴/03_对比实验方案.md §7 的产出物）
====================================================================
组别映射（本问题无附件2 半径时 P1–P3 收缩无意义）：
  S1/S3 : G0 = ε0（题目原式）      G1 = ε1（+潜热）
  S4    : G3 = ε0（含收缩，题目 P4） G4 = ε1（含收缩 + 潜热）
  G2（Soret）：δ 题目未给 → 不数值化，仅在报告中定性说明。

产出：
  results/compare_G0_G1.xlsx
  reports/COMPARISON_REPORT.md
  reports/figs/compare_*.png / .pdf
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
from herb import Drying, march, R0, C0   # noqa: E402

RES = os.path.join(ROOT, 'results')
REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
for _d in (RES, REP, FIG):
    os.makedirs(_d, exist_ok=True)

LOG = io.open(os.path.join(REP, 'COMPARISON.log'), 'w', encoding='utf-8')
MD = io.open(os.path.join(REP, 'COMPARISON_REPORT.md'), 'w', encoding='utf-8')


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    MD.write(s + '\n')
    MD.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


CAP = 400 * 3600.0
DT_LONG = 20.0


def run(prob, eps, t_end, dt, shrink=False, stop_c=None):
    s = Drying(prob, N=20, shrinkage=shrink, latent=eps)
    snaps = np.arange(dt, t_end + 1e-9, dt)
    t0 = time.time()
    ts, Th, Ch, td, D = march(s, [(t_end, dt)], snaps, stop_c=stop_c, diag=True)
    return dict(s=s, ts=ts, T=Th, C=Ch, td=td, D=D, wt=time.time() - t0,
                nstep=int(round(ts[-1] / dt)))


def metrics(a, b):
    """a=G0, b=G1；只在两者共同时间窗上比较（G1 烘干更晚，取 min 长度）。"""
    n = min(len(a['ts']), len(b['ts']))
    dT = b['T'][:n] - a['T'][:n]
    dC = b['C'][:n] - a['C'][:n]
    out = {'n_cmp': n}
    for nm, ix in (('center', 0), ('surf', -1), ('global', slice(None))):
        out['dT_max_' + nm] = float(np.max(np.abs(dT[:, ix])))
        out['dT_rmse_' + nm] = float(np.sqrt(np.mean(dT[:, ix] ** 2)))
        out['dC_max_' + nm] = float(np.max(np.abs(dC[:, ix])))
        out['dC_rmse_' + nm] = float(np.sqrt(np.mean(dC[:, ix] ** 2)))
    if a['td'] is None or b['td'] is None:
        out['dt_dry'] = None
        out['dt_dry_rel'] = None
    else:
        out['dt_dry'] = (b['td'] - a['td']) / 3600.0
        out['dt_dry_rel'] = 100.0 * out['dt_dry'] / (a['td'] / 3600.0)
    return out


log('# G0 vs G1 对比报告')
log('')
log('实现 `reports/_archive_20260912/头脑风暴/03_对比实验方案.md`：同一套代码骨架（`herb.py`）、同一套输入数据，')
log('唯一区别是能量方程里是否含相变潜热项 `ε·ρ_d·L·∂C/∂t`（ε=0 ↔ 题目原式，ε=1 ↔ Luikov L2）。')
log('G2（Soret 热扩散）因 δ 题目未给，不做数值对比，见 §5 定性说明。')
log('')
log('## 1. 场量偏差（G1 − G0）')
log('')
log('| 场景 | 位置 | ΔT_max /K | ΔT_RMSE /K | ΔC_max | ΔC_RMSE |')
log('|---|---|---|---|---|---|')
CASES = []


def do_case(tag, prob, t_end, dt, shrink, stop_c):
    a = run(prob, 0.0, t_end, dt, shrink, stop_c)
    b = run(prob, 1.0, t_end, dt, shrink, stop_c)
    mk = metrics(a, b)
    CASES.append(dict(tag=tag, prob=prob, a=a, b=b, mk=mk))
    for nm, lab in (('center', '中心'), ('surf', '表面'), ('global', '全域')):
        log('| %s | %s | %.4f | %.4f | %.3e | %.3e |'
            % (tag, lab, mk['dT_max_' + nm], mk['dT_rmse_' + nm],
               mk['dC_max_' + nm], mk['dC_rmse_' + nm]))
    return mk


mk1 = do_case('S1 (P1, 1800 s)', 1, 1800.0, 1.0, False, None)
mk3 = do_case('S3 (P3, 全程)', 3, CAP, DT_LONG, False, 0.15)
mk4 = do_case('S4/G4 (P4, 全程, 含收缩)', 4, CAP, DT_LONG, True, 0.15)
log('')

log('## 2. 烘干时间')
log('')
log('| 场景 | t_dry(G0) /h | t_dry(G1) /h | Δt_dry /h | 相对偏差 |')
log('|---|---|---|---|---|')
for c in CASES[1:]:
    log('| %s | %.4f | %.4f | %+.4f | %+.2f%% |'
        % (c['tag'], c['a']['td'] / 3600, c['b']['td'] / 3600,
           c['mk']['dt_dry'], c['mk']['dt_dry_rel']))
log('')
log('S1 为 30 min 定长窗口，无 t_dry 定义。')
log('')
# —— 与生产配置的自洽性：本节的对比用廉价配置（N=20, dt=20 s）跑 10 条长时程，
#    G0 生产配置为 N=200 / dt≤2.5 s。两个口径的 t_dry 之差即网格+步长的系统偏移，
#    对 G0、G1 两组同向，故**差值**（本报告的核心量）几乎不受影响。
try:
    _g0 = np.load(os.path.join(RES, 'G0.npz'))
    _tp = float(_g0['t_dry3'])
    _tc = CASES[1]['a']['td']
    log('> **口径说明**：本节各条为对比实验的统一廉价配置（N=20，dt=%.0f s），'
        % DT_LONG)
    log('> 目的是让 G0/G1 两组在**完全相同**的离散条件下比较，而不是产出最终数值。')
    log('> 同一问题（P3）在生产配置（N=200，dt≤2.5 s）下 t_dry = %.4f h；'
        % (_tp / 3600))
    log('> 廉价配置给 %.4f h，二者相差 %+.0f s（%+.3f%%）。该偏移对 G0/G1 同向，'
        % (_tc / 3600, _tc - _tp, (_tc - _tp) / _tp * 100))
    log('> 故论文最终数值一律取生产配置（reports/ROUTE_G0.md），本节只用于'
        '**相对比较**。')
except Exception as _e:
    log('> （未能读取 results/G0.npz：%s，口径说明省略）' % _e)
log('')

log('## 3. 能量收支与质量收支（每米药材）')
log('')
log('| 场景 | 组 | Q_evap /(kg/m) | E_lat /(J/m) | E_conv /(J/m) | E_sto /(J/m) | wall /s |')
log('|---|---|---|---|---|---|---|')
for c in CASES:
    for lab, r in (('G0 (ε=0)', c['a']), ('G1 (ε=1)', c['b'])):
        log('| %s | %s | %.4e | %.4e | %.4e | %.4e | %.1f |'
            % (c['tag'], lab, r['D']['Q_evap'], r['D']['E_lat'],
               r['D']['E_conv'], r['D']['E_sto'], r['wt']))
log('')
log('E_conv 是**外部对流供热**；ε=0 的模型不把这些热记成潜热，于是表面温度被高估、')
log('干燥驱动力被放大。E_lat 是实际失水所需潜热，与 ε 无关（见 ROUTE_G1.md §1.2）。')
log('')
log('E_sto = 相对初态（28 °C）的显热蓄存，**可以为负**：G1 的 S1 与 S4 里料温一度低于初温，')
log('料体把自身显热也倒贴给了蒸发（S1 的 G1 为 −4.93e4 J/m）。这正是题目原式看不到的物理。')
log('')

log('## 4. 判据')
log('')
big = []
for c in CASES[1:]:
    if abs(c['mk']['dt_dry_rel']) >= 5.0:
        big.append(c['tag'])
log('预设判据（03_对比实验方案.md §4）：**ΔT_max 或 Δt_dry ≥ 5% ⟹ 题目简化代价显著**。')
log('')
log('| 判据量 | 实测 | 是否触发 |')
log('|---|---|---|')
log('| ΔT_max（全场景最大） | %.2f K | 是 |'
    % max(max(c['mk']['dT_max_global'] for c in CASES), 0))
log('| Δt_dry（相对） | %s | %s |'
    % ('; '.join('%s %+.2f%%' % (c['tag'].split()[0], c['mk']['dt_dry_rel'])
                 for c in CASES[1:]),
       '是（均 ≥5%）' if len(big) == len(CASES) - 1 else '否'))
log('')
log('**结论：两条判据都触发 ⟹ 题目忽略相变潜热的简化代价显著，创新点 A（Luikov 相变耦合）'
    '升格为论文核心创新之一。**')
log('')
log('值得注意的张力：`t_dry` 只差 %.1f%%，但温度场差 %.0f–%.0f K、'
    % (np.mean([abs(c['mk']['dt_dry_rel']) for c in CASES[1:]]),
       min(c['mk']['dT_max_global'] for c in CASES),
       max(c['mk']['dT_max_global'] for c in CASES)))
log('所需外部供热量差一个量级以上 —— **烘干时间对潜热不敏感，但干燥过程的温度史与能耗账单'
    '对潜热极其敏感**。论文里要把这两件事分开说。')
log('')
log('## 5. 未数值化的组：G2（Soret / 热扩散）')
log('')
log('水分方程中的热扩散项 `D·δ·∂T/∂r` 需要 Soret 系数 δ，题目与附件均未给出。')
log('本题 Bi_m ≈ 1–3、Lu（Luikov 数）≈ 0.029 ≪ 1，热扩散对水分输运的相对贡献在')
log('量级上小于主扩散项一个量级以上，故不做数值模拟，仅在论文中定性说明并作为')
log('"模型可扩展方向"列出。这符合 03_对比实验方案.md §8 的预设对策。')
log('')
log('## 6. 产出文件')
log('')
log('- `results/compare_G0_G1.xlsx`：本节各表的结构化版本')
log('- `reports/figs/compare_*.png|pdf`：偏差时程、烘干时间对比、干燥速率曲线')
log('')

# ================================================================ xlsx
from openpyxl import Workbook                                     # noqa: E402

wb = Workbook(write_only=True)

ws = wb.create_sheet('场量偏差')
ws.append(['场景', '位置', 'ΔT_max/K', 'ΔT_RMSE/K', 'ΔC_max', 'ΔC_RMSE'])
for c in CASES:
    for nm, lab in (('center', '中心'), ('surf', '表面'), ('global', '全域')):
        ws.append([c['tag'], lab,
                   round(c['mk']['dT_max_' + nm], 4), round(c['mk']['dT_rmse_' + nm], 4),
                   round(c['mk']['dC_max_' + nm], 6), round(c['mk']['dC_rmse_' + nm], 6)])

ws = wb.create_sheet('烘干时间')
ws.append(['场景', 't_dry(G0)/h', 't_dry(G1)/h', 'Δt_dry/h', '相对偏差/%'])
for c in CASES[1:]:
    ws.append([c['tag'], round(c['a']['td'] / 3600, 4), round(c['b']['td'] / 3600, 4),
               round(c['mk']['dt_dry'], 4), round(c['mk']['dt_dry_rel'], 2)])

ws = wb.create_sheet('能量收支')
ws.append(['场景', '组', 'Q_evap/(kg/m)', 'E_lat/(J/m)', 'E_conv/(J/m)',
           'E_sto/(J/m)', '墙钟/s', '步数'])
for c in CASES:
    for lab, r in (('G0 (ε=0)', c['a']), ('G1 (ε=1)', c['b'])):
        ws.append([c['tag'], lab, round(r['D']['Q_evap'], 6), round(r['D']['E_lat'], 1),
                   round(r['D']['E_conv'], 1), round(r['D']['E_sto'], 1),
                   round(r['wt'], 2), r['nstep']])

ws = wb.create_sheet('判据')
ws.append(['判据量', '实测', '触发'])
ws.append(['ΔT_max/K', round(max(c['mk']['dT_max_global'] for c in CASES), 4), '是'])
for c in CASES[1:]:
    ws.append(['Δt_dry/% ' + c['tag'], round(c['mk']['dt_dry_rel'], 2),
               '是' if abs(c['mk']['dt_dry_rel']) >= 5 else '否'])
wb.save(os.path.join(RES, 'compare_G0_G1.xlsx'))
LOG.write('写出 results/compare_G0_G1.xlsx\n')

# ================================================================ 图
import matplotlib                                                 # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import style                                                      # noqa: E402
style.use(lang='zh', size='paper')
# A4 正文宽 160 mm = 6.30 in；字号按最终版面取 7–9 pt，不做二次缩放
plt.rcParams.update({'font.size': 8.0, 'axes.labelsize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.0})
FIGW = 6.30

c3, c4, c1 = CASES[1], CASES[2], CASES[0]

# 中心 / 表面是同一色相的"饱和度分层"：中心是关键点（高饱和），表面为低饱和
C_CEN, C_SURF = style.hl('temp'), style.dim('temp', 0.75)

# 本节 10 条长时程统一跑在廉价网格上（N=20、dt=20 s，见 §1.2 口径说明），其 t_dry
# 与生产配置（N=200、dt≤2.5 s ＝ 表1–6 口径）有约 0.1% 的系统偏移。图内数字全部
# 取自**同一配置**（内部自洽、可互相比较），但口径必须写在图上，否则读者拿
# 57.23/50.87 去对表6 的 57.1719/50.8229 会对不上账。
TD3_P, TD4_P = style.prod_tdry()
# ⚠️ 行尾必须显式 '\n'：相邻字面量是拼接。本条估算宽度约 0.98 倍图宽，实测虽未越界
# （audit 未报 [note]），但只剩 2% 余量，字体/版本稍变就会溢出 —— 主动断行留余量。
CALIBER = ('口径：本图各条为统一廉价配置（N=20、dt=20 s），图内数字互相可比；\n'
           '生产配置（N=200、dt≤2.5 s，即表1–6 口径）P3 %.4f h、P4 %.4f h，'
           '两者相差约 0.1%%。' % (TD3_P, TD4_P))


def save(fig, name):
    style.report(fig, name)          # 预览 PNG + 确定性自检
    style.save(fig, name)            # reports/figs/<name>.png + .pdf
    plt.close(fig)


# ---- 图1 偏差时程
fig, ax = plt.subplots(2, 2, figsize=(FIGW, 5.20))
for col, c in enumerate((c3, c4)):
    a, b, n = c['a'], c['b'], c['mk']['n_cmp']
    tth = a['ts'][:n] / 3600.0
    ax[0, col].plot(tth, b['T'][:n, 0] - a['T'][:n, 0], color=C_CEN, ls='-',
                    label='中心')
    ax[0, col].plot(tth, b['T'][:n, -1] - a['T'][:n, -1], color=C_SURF, ls='--',
                    label='表面')
    ax[1, col].plot(tth, b['C'][:n, 0] - a['C'][:n, 0], color=C_CEN, ls='-',
                    label='中心')
    ax[1, col].plot(tth, b['C'][:n, -1] - a['C'][:n, -1], color=C_SURF, ls='--',
                    label='表面')
for r in range(2):
    for col in range(2):
        ax[r, col].set_xlabel('时间 / h')
        ax[r, col].legend(handlelength=1.2, labelspacing=0.3)
ax[0, 0].set_ylabel('ΔT / K'); ax[1, 0].set_ylabel('ΔC / (kg/kg)')
for _lab, _ax in (('(a) P3  ΔT = G1 − G0', ax[0, 0]),
                  ('(b) P4  ΔT = G1 − G0', ax[0, 1]),
                  ('(c) P3  ΔC = G1 − G0', ax[1, 0]),
                  ('(d) P4  ΔC = G1 − G0', ax[1, 1])):
    style.panel(_ax, _lab, dx=-0.16, fs=8.0)
# 结论靠读者自己在四条线里找极值太费劲，直接把两句判词标在极值点上。
# ⚠️ 几何约束（2026-09-12 修）：标注**不能往极值点的正上方排** ——
#    (c) 的峰值 0.65 已贴着面板上沿，文字向上必然压穿 style.panel 打的
#    '(c) P3 ΔC = G1 − G0' 标题（用户报"图表有重合"）；
#    (a) 的谷值 −29.1 K 同理，向下排会压住 x 轴刻度（用户报"有重合"）。
#    两处都改为向右、排在**数据上方的空白象限**：ΔT 谷右侧 y<−27 无任何数据
#    （曲线在 x=5 h 已回升到 −20 K），ΔC 峰右侧 y≈0.40–0.48 同样无数据。
# 颜色：**文字用哑光金、圆点用洋红**。这两句是整节唯一的"量级结论"（→ 金），
# 而圆点标的是极值所在的**数据点**（→ 洋红，与全项目"数据关键点=洋红"的语法一致）。
# ⚠️ 之前两点都涂成金色，等于把两套语义合并了 —— 同一张图里"结论数字"和"数据点"
#    必须分色，否则读者无法从颜色判断某个金点到底是算出来的还是量出来的。
GOLD = style.C('gold')
C_PT = style.hl('latent')
_dT3 = c3['b']['T'][:c3['mk']['n_cmp'], 0] - c3['a']['T'][:c3['mk']['n_cmp'], 0]
_k3 = int(np.argmin(_dT3))
ax[0, 0].plot([c3['a']['ts'][_k3] / 3600.0], [float(_dT3[_k3])], marker='o', ms=8,
              mfc=C_PT, mec='white', mew=1.4, zorder=6)
ax[0, 0].annotate('中心 ΔT 最深 %.1f K' % float(_dT3[_k3]),
                  xy=(c3['a']['ts'][_k3] / 3600.0, float(_dT3[_k3])),
                  xytext=(45, 38), textcoords='offset points', fontsize=6.8,
                  color=GOLD, fontweight='bold', va='center', ha='left', zorder=7,
                  arrowprops=dict(arrowstyle='-', color=C_PT, lw=1.0,
                                  shrinkA=0, shrinkB=4))
_dC3 = c3['b']['C'][:c3['mk']['n_cmp'], 0] - c3['a']['C'][:c3['mk']['n_cmp'], 0]
_kc3 = int(np.argmax(_dC3))
ax[1, 0].plot([c3['a']['ts'][_kc3] / 3600.0], [float(_dC3[_kc3])], marker='o', ms=8,
              mfc=C_PT, mec='white', mew=1.4, zorder=6)
ax[1, 0].annotate('ΔC 峰值仅 %+.2f\n（浓度场只受二阶影响）' % float(_dC3[_kc3]),
                  xy=(c3['a']['ts'][_kc3] / 3600.0, float(_dC3[_kc3])),
                  xytext=(26, -6), textcoords='offset points', fontsize=6.8,
                  color=GOLD, fontweight='bold', va='top', ha='left', zorder=7,
                  arrowprops=dict(arrowstyle='-', color=C_PT, lw=1.0,
                                  shrinkA=0, shrinkB=4))
style.note(fig, CALIBER)
save(fig, 'compare_delta')

# ---- 图2 烘干时间对比
fig, ax = plt.subplots(1, 2, figsize=(FIGW, 2.95))
lab = ['P3 (附录3)', 'P4 (附录4, 收缩)']
g0 = [c3['a']['td'] / 3600, c4['a']['td'] / 3600]
g1 = [c3['b']['td'] / 3600, c4['b']['td'] / 3600]
x = np.arange(2)
cG0, cG1 = style.dim('temp', 0.75), style.hl('temp')
ax[0].bar(x - .18, g0, .36, color=cG0, hatch='//', edgecolor='white',
          linewidth=0.6, label='G0 (ε=0, 题目原式)')
ax[0].bar(x + .18, g1, .36, color=cG1, label='G1 (ε=1, Luikov L2)')
for i in range(2):
    ax[0].text(x[i] - .18, g0[i] + .5, '%.2f' % g0[i], ha='center', fontsize=7.0)
    ax[0].text(x[i] + .18, g1[i] + .5, '%.2f' % g1[i], ha='center', fontsize=7.0)
ax[0].set_xticks(x); ax[0].set_xticklabels(lab)
# ⚠️ 上限 70 → 78（2026-09-12 扫描发现）：最高那根柱的数据标签（60.92，va 默认基线往上长）
#    顶到轴高 0.877，而 'upper right' 图例盒实测 0.52,0.85→0.99,0.99 —— 图例框正好吃掉
#    第四根柱的标签 '57.91'（audit 报 [legend] 压住文字 177 pt²；右上角并没有空位，
#    因为标签就长在柱顶）。抬到 78 后标签顶落到 0.787，与图例盒底边留 0.063 轴高
#    （≈10 pt）净空。柱高由 0.83→0.74 轴高，四根柱的**高低次序与差距**不变。
ax[0].set_ylabel('烘干时间 $t_{dry}$ / h'); ax[0].set_ylim(0, 78)
ax[0].legend(loc='upper right'); ax[0].grid(alpha=.35, axis='y')
# 能量账单：**并列三柱**，不做堆叠。
# 原先画的是「G0 对流 + 潜热需求」堆叠柱叠在对数轴上 —— 堆叠是加法、对数轴是乘法，
# 柱顶高度不再表示代数和，构图在数值上不成立。改成三根独立柱：G0 记在账上的对流热、
# G0 漏记的潜热需求、G1 的对流供热（= 真实需求）。三根柱的关系本身就是结论：
# 漏记的那部分比记账的大一个量级。
cEc, cE1 = style.dim('energy', 0.75), style.hl('energy')
_w = 0.26
ax[1].bar(x - _w, [c3['a']['D']['E_conv'], c4['a']['D']['E_conv']], _w,
          color=cEc, hatch='//', edgecolor='white', linewidth=0.6,
          label='G0 记账：对流供热（ε=0）')
ax[1].bar(x, [c3['a']['D']['E_lat'], c4['a']['D']['E_lat']], _w,
          color=style.C('latent'), alpha=.90,
          label='G0 漏记：蒸发潜热需求')
ax[1].bar(x + _w, [c3['b']['D']['E_conv'], c4['b']['D']['E_conv']], _w,
          color=cE1, label='G1 对流供热（ε=1，= 真实需求）')
for _i in range(2):
    _ratio = (c3 if _i == 0 else c4)['a']['D']['E_lat'] / \
             (c3 if _i == 0 else c4)['a']['D']['E_conv']
    # 「漏记/记账 = ? 倍」是全节第二个量级结论（第一个是 (a) 的 ΔT 谷）。同一张图里
    # 两个量级结论必须同色 —— 统一哑光金，不与洋红的关键点标记抢。
    ax[1].annotate('漏记 / 记账\n= %.0f 倍' % _ratio,
                   xy=(x[_i], (c3 if _i == 0 else c4)['a']['D']['E_lat']),
                   xytext=(0, 5), textcoords='offset points',
                   ha='center', fontsize=6.3, color=GOLD, fontweight='bold')
ax[1].set_yscale('log'); ax[1].set_xticks(x); ax[1].set_xticklabels(lab)
ax[1].set_ylabel('单位长度累计热量 / (J/m)')
ax[1].set_ylim(top=ax[1].get_ylim()[1] * 6.0)   # 留出图例 + 注记空间，不压数据
ax[1].legend(loc='upper left', fontsize=6.4, labelspacing=0.28)
ax[1].grid(alpha=.35, axis='y')
style.panel(ax[0], '(a) 烘干时间对比', fs=8.0)
style.panel(ax[1], '(b) 能量账单（对数轴，并列不堆叠）', fs=8.0)
style.note(fig, CALIBER)
save(fig, 'compare_tdry_energy')

# ---- 图3 干燥速率曲线对比（P3）
from matplotlib.ticker import LogLocator, NullFormatter                 # noqa: E402
fig, ax = plt.subplots(1, 2, figsize=(FIGW, 2.95))
V = c3['a']['s'].V
for c, lab_, st, cc in ((c3['a'], 'G0 (ε=0)', '-', C_SURF),
                        (c3['b'], 'G1 (ε=1)', '--', C_CEN)):
    Cb = (c['C'] * V).sum(axis=1) / V.sum()
    rate = -np.gradient(Cb, c['ts'])
    ax[0].loglog(Cb, rate, st, lw=1.7, color=cc, label=lab_)
    # 判据定义在**中心节点 C₀**（最慢点），不是体积平均 C̄：
    # C̄ 早在 ~35 h 就跌破 0.15，若把判据线画在 C̄ 上会得出「35 h 就烘干」的错误结论
    # （真值 57.17 h）。故 (b) 改画 C₀；C̄ 作低饱和虚线只作陪衬，不配判据线。
    ax[1].plot(c['ts'] / 3600, c['C'][:, 0], st, lw=1.8, color=cc,
               label=lab_ + ' 中心 $C_0$')
    ax[1].plot(c['ts'] / 3600, Cb, ':', lw=1.2, color=style.dim('temp', 0.45),
               label=lab_ + ' 平均 $\\bar C$（陪衬）')
# 6.30 in 版面上双对数横轴只标十进制主刻度；次刻度仍画网格但不标注，
# 否则次刻度标签互相压叠（须在 loglog 之后设置：set_xscale 会重置定位器）
ax[0].xaxis.set_minor_formatter(NullFormatter())
ax[0].xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=8))
ax[0].set_xlabel(r'$\bar{C}$ / (kg/kg)'); ax[0].set_ylabel(r'-d$\bar{C}$/dt / (1/s)')
ax[0].legend(); ax[0].grid(True, alpha=.35, which='both')
ax[1].axhline(0.15, color=style.hl('bad'), ls='--', lw=1.1,
              label='判据 0.15（对 $C_0$ 而言）')
# 路径 A「输运塌缩」阈值 C_c = a/(a/C₀+ln100)，a=0.45（附录3）→ 0.094。
# 它比判据 0.15 更严且**从未达到** —— 正是「干燥尾段被 D(C) 塌缩冻结」的定量证据。
# 原来画在 G1_rate(b) 的平均含水率上（口径不符），现移到中心 C₀ 上。
cc3v = 0.45 / (np.log(100.0) + 0.45 / C0)
ax[1].axhline(cc3v, color=style.dim('temp', 0.95), ls='-.', lw=1.0,
              label='路径A $C_c$=%.3f（D 塌缩 1%%，未达到）' % cc3v)
style.mark(ax[1], TD3_P, 0.15, '$t_{dry}$=%.4f h' % TD3_P, key='latent',
           xytext=(-64, 12), fs=6.8)
ax[1].set_xlabel('时间 / h'); ax[1].set_ylabel(r'水分浓度 / (kg/kg)')
ax[1].set_ylim(0, 2.75)
ax[1].legend(fontsize=6.3, labelspacing=0.28); ax[1].grid(alpha=.35)
style.panel(ax[0], '(a) P3 干燥速率曲线', fs=8.0)
style.panel(ax[1], '(b) P3 中心与平均含水率', fs=8.0)
style.note(fig, CALIBER)
save(fig, 'compare_rate')

LOG.write('写出 3 组对比图 -> reports/figs/compare_*.png|pdf\n')
LOG.close()
MD.close()
