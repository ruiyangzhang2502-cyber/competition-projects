# -*- coding: utf-8 -*-
"""物理洞见与自洽性诊断
======================
吸收自外部《升级版物理洞见与自我纠错模型》中**可采纳的增量**（其余条目见
`reports/_archive_20260912/REVIEW_升级方案.md`：5 条必须改、6 条可采纳）。

本脚本只计算**诊断量**，不改动物理模型、不改动任何交付文件
（`results/result1-4.xlsx` 仍由 `code/run_all.py` 生产）。

产出：
  reports/DIAGNOSTICS.md
  reports/figs/DIAG_{Deff,mass,rates,bottleneck}.png
  reports/DIAGNOSTICS.log

诊断内容：
  1. 控制环节      Bi_T、Bi_m(t)、Fo_T(t)、Fo_C(t)
  2. 后期为何变慢  D_eff(t) 的体积加权时间序列
  3. 干燥瓶颈位置  r*(t) = argmax_r C
  4. 质量守恒      Mw(t)、M_out(t)、ε_M(t)
  5. 决策指标      90% 脱水量时间、末期脱水速率、中心—表面浓度差
  6. 自洽性断言    范围 / 中心对称 / 单调性 / 表面不回升 / 守恒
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
from herb import Drying, march, props, R0, C0, H_CONV, H_MASS   # noqa: E402

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
os.makedirs(FIG, exist_ok=True)
LOG = io.open(os.path.join(REP, 'DIAGNOSTICS.log'), 'w', encoding='utf-8')

NGRID = 200                 # 与 run_all.py 生产一致（201 节点、Δr=0.01 cm）
DT_S = 0.05                 # 与生产一致
DT_L = 2.5                  # 与生产一致
SR = 60.0
T_CAP = 600 * 3600.0


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


def cross(t, y, target):
    """线性插值求 y = target 的首个穿越时刻。"""
    y = np.asarray(y, float)
    k = int(np.argmax(y <= target))
    if k == 0 or not (y[0] > target):
        return float(t[k])
    y0, y1 = y[k - 1], y[k]
    f = (target - y0) / (y1 - y0)
    return float(t[k - 1] + f * (t[k] - t[k - 1]))


# ================================================================ 三个算例
log('=' * 74)
log('物理洞见与自洽性诊断')
log('=' * 74)
t00 = time.time()

RUNS = {}

log('')
log('[P1] 附录2，0–1800 s')
s1 = Drying(1, N=NGRID)
ts1, Th1, Ch1, _, D1 = march(s1, [(1800.0, DT_S)], np.arange(1, 1801),
                             stop_c=None, diag=True, track=True)
RUNS['P1'] = dict(s=s1, ts=ts1, Tc=Th1 - 273.15, D=D1, Rfun=lambda t: R0)
log('    完成，%d 个快照' % len(ts1))

log('')
log('[P2/P3] 附录3，全程直到中心 C < 0.15')
s3 = Drying(3, N=NGRID)
snaps3 = np.concatenate([np.arange(1.0, 10801.0, 1.0),
                         np.arange(10860.0, T_CAP + 1.0, SR)])
ts3, Th3, Ch3, t_dry3, D3 = march(s3, [(10800.0, DT_S), (T_CAP, DT_L)],
                                  snaps3, diag=True, track=True)
RUNS['P3'] = dict(s=s3, ts=ts3, Tc=Th3 - 273.15, D=D3, Rfun=lambda t: R0,
                  t_dry=t_dry3)
log('    t_dry = %.1f s = %.4f h' % (t_dry3, t_dry3 / 3600))

log('')
log('[P4] 附录4 + 附件2 收缩，直到中心 C < 0.15')
s4 = Drying(4, N=NGRID, shrinkage=True)
snaps4 = np.arange(SR, T_CAP + 1.0, SR)
ts4, Th4, Ch4, t_dry4, D4 = march(s4, [(T_CAP, DT_L)], snaps4, diag=True, track=True)
RUNS['P4'] = dict(s=s4, ts=ts4, Tc=Th4 - 273.15, D=D4,
                  Rfun=lambda t: float(s4.R_f(t)), t_dry=t_dry4)
log('    t_dry = %.1f s = %.4f h' % (t_dry4, t_dry4 / 3600))

log('')
log('计算耗时 %.1f s' % (time.time() - t00))


# ================================================================ 诊断量
def analyse(tag, R):
    s, ts, D = R['s'], R['ts'], R['D']
    prob = s.prob
    V, r = s.V, s.r
    Vsum = float(V.sum())
    rho_d = s.rho_d
    Mw0 = rho_d * C0 * Vsum                    # 初始水分总量 [kg/m]
    Mw = D['Mw']
    Qout = D['Qout']
    resid = Mw0 - Mw - Qout
    eps = np.abs(resid) / Mw0
    Rv = np.array([R['Rfun'](t) for t in ts])
    Cbar = Mw / (rho_d * Vsum)

    # 体积加权 D_eff、以及基于它的 Bi_m / Fo_C
    Deff = D['Dvol']
    Bi_m = H_MASS * Rv / Deff
    Fo_C = Deff * ts / Rv ** 2

    # 热侧：用初值物性定参考 α 与 Bi_T
    rho0, cp0, k0, _ = props(prob, np.full(2, C0), np.full(2, 300.0))
    k0 = float(k0[0])
    alpha0 = k0 / (float(rho0[0]) * float(cp0[0]))
    Bi_T = H_CONV * R0 / k0
    Fo_T = alpha0 * ts / Rv ** 2

    # 决策指标
    td = R.get('t_dry', float(ts[-1]))
    Mw_end = float(np.interp(td, ts, Mw))
    target90 = Mw0 - 0.90 * (Mw0 - Mw_end)
    t90 = cross(ts, Mw, target90)
    # 末期脱水速率：t_dry 前 10% 时间窗内的平均 −dCbar/dt
    k0i = int(np.searchsorted(ts, 0.9 * td))
    rate_end = -(Cbar[-1] - Cbar[k0i]) / (ts[-1] - ts[k0i])
    # 全程平均速率（对照）
    rate_avg = -(Cbar[-1] - Cbar[0]) / (ts[-1] - ts[0])

    out = dict(
        tag=tag, ts=ts, ts_h=ts / 3600.0, Rv=Rv, Cbar=Cbar, Mw=Mw, Qout=Qout,
        eps=eps, Deff=Deff, Bi_m=Bi_m, Fo_C=Fo_C, Fo_T=Fo_T, Bi_T=Bi_T,
        alpha0=alpha0, k0=k0, Mw0=Mw0, Mw_end=Mw_end, t_dry=td, t90=t90,
        rate_end=rate_end, rate_avg=rate_avg,
        Ccen=D['Ccen'], Csurf=D['Csurf'], Cmax=D['Cmax'],
        jmax=D['jmax'].astype(int), r_star=r[D['jmax'].astype(int)],
        dCs=D['Ccen'] - D['Csurf'],
        eps_max=float(eps.max()), eps_end=float(eps[-1]),
        # 自洽性断言（容差取相对量级：隐式 Picard 迭代残差 ~1e-11，非物理越界）
        ok_range=bool(np.all(D['Ccen'] >= 0) and np.all(D['Csurf'] >= 0)
                      and np.all(D['Cmax'] <= C0 * (1.0 + 1e-9))),
        ok_mono=bool(np.all(np.diff(Mw) <= 1e-15)),
        ok_surf=bool(np.all(np.diff(D['Csurf']) <= 1e-12)),
        # 「瓶颈在中心」的**稳健**表述：不存在比中心更高的点（剖面平坦时 argmax 无意义，
        # 会被舍入误差随机指派到任意节点，故不能用 jmax==0 判定）
        ok_bottleneck=bool(np.all(D['Cmax'] - D['Ccen'] <= C0 * 1e-9)),
    )
    return out


A = {k: analyse(k, R) for k, R in RUNS.items()}

for tag in ('P1', 'P3', 'P4'):
    a = A[tag]
    log('')
    log('--- %s ---' % tag)
    log('  Bi_T = %.3f   alpha0 = %.4e m2/s   k0 = %.4f W/(mK)'
        % (a['Bi_T'], a['alpha0'], a['k0']))
    log('  Bi_m: %.3f (初) -> %.1f (末)' % (a['Bi_m'][0], a['Bi_m'][-1]))
    log('  D_eff: %.4e -> %.4e m2/s  (降 %.1f 倍)'
        % (a['Deff'][0], a['Deff'][-1], a['Deff'][0] / a['Deff'][-1]))
    log('  Fo_C(末) = %.1f    Fo_T(末) = %.1f' % (a['Fo_C'][-1], a['Fo_T'][-1]))
    log('  质量守恒 eps_M: max %.3e  末 %.3e' % (a['eps_max'], a['eps_end']))
    log('  t_dry = %.1f s ; 90%% 脱水 = %.1f s (%.2f h) ; 比值 %.3f'
        % (a['t_dry'], a['t90'], a['t90'] / 3600, a['t90'] / a['t_dry']))
    log('  末期速率 %.3e /s  vs 全程平均 %.3e /s  (慢 %.1f 倍)'
        % (a['rate_end'], a['rate_avg'], a['rate_avg'] / a['rate_end']))
    log('  断言: 范围=%s 单调=%s 表面不回升=%s 瓶颈在中心=%s'
        % (a['ok_range'], a['ok_mono'], a['ok_surf'], a['ok_bottleneck']))


# ================================================================ 插图
import matplotlib                                                     # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import style                                                          # noqa: E402
style.use(lang='zh', size='paper')          # 全局：中文字体 + 论文 6.30 in 版式

# 两个算例是**分类**量（P3 基线 / P4 加收缩），故用两个不同色相 + 线型/标记冗余编码；
# 不用旧图的红/绿配对（色盲不安全）。两者都取自 style 参考调色板。
LAB = {'P1': 'P1（附录2）', 'P3': 'P3（附录3）', 'P4': 'P4（附录4+收缩）'}
SC = {'P3': style.C('temp'), 'P4': style.C('energy')}     # 蓝 / 橙，色盲可分辨
MK = {'P3': 'o', 'P4': 's'}
LS = {'P3': '-', 'P4': '--'}
C_REF = style.dim('ref', 0.95)              # 参考线 / 注记（低饱和）
ME = 700                                    # markevery：标记不密到成噪声

# --- 图1 D_eff(t) 与 Fo_C(t)
fig = plt.figure(figsize=(6.30, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.32)
ax = fig.add_subplot(gs[0, 0])
for tag in ('P3', 'P4'):
    a = A[tag]
    ax.semilogy(a['ts_h'], a['Deff'], color=SC[tag], ls=LS[tag],
                marker=MK[tag], markevery=ME, ms=3.0, lw=1.6, label=LAB[tag])
ax.set_xlabel('时间 / h'); ax.set_ylabel(r'体积加权 $D_{eff}$ / (m$^2$·s$^{-1}$)')
ax.legend(fontsize=7.0, loc='upper right', labelspacing=0.30)
style.panel(ax, '(a)', dx=-0.14, fs=8.8)
ax = fig.add_subplot(gs[0, 1])
for tag in ('P3', 'P4'):
    a = A[tag]
    ax.loglog(a['ts_h'], a['Fo_C'], color=SC[tag], ls=LS[tag],
              marker=MK[tag], markevery=ME, ms=3.0, lw=1.6, label=LAB[tag])
ax.set_xlabel('时间 / h'); ax.set_ylabel(r'水分 Fourier 数 $Fo_C = D_{eff}t/R^2$')
ax.legend(fontsize=7.0, loc='upper left', labelspacing=0.30)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.save(fig, 'DIAG_Deff'); style.report(fig, 'DIAG_Deff'); plt.close(fig)

# --- 图2 质量守恒（储量 vs 累计流失；两线重合=守恒）
fig = plt.figure(figsize=(6.30, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.32)
ax = fig.add_subplot(gs[0, 0])
for tag in ('P3', 'P4'):
    a = A[tag]
    ax.plot(a['ts_h'], a['Mw'] / a['Mw0'], color=SC[tag], ls='-',
            marker=MK[tag], markevery=ME, ms=3.0, lw=1.6,
            label='%s 储量 $M_w/M_w(0)$' % tag)
    ax.plot(a['ts_h'], (a['Mw0'] - a['Qout']) / a['Mw0'], color=SC[tag],
            ls=':', marker=MK[tag], markevery=ME, ms=2.6, lw=1.1,
            label='%s 表面累计流失 $1-M_{out}/M_w(0)$' % tag)
ax.set_xlabel('时间 / h'); ax.set_ylabel('归一化水分量')
ax.legend(fontsize=6.4, loc='upper right', labelspacing=0.28)
style.panel(ax, '(a)', dx=-0.13, fs=8.8)
ax = fig.add_subplot(gs[0, 1])
for tag in ('P3', 'P4'):
    a = A[tag]
    ax.semilogy(a['ts_h'], np.maximum(a['eps'], 1e-18), color=SC[tag],
                ls=LS[tag], marker=MK[tag], markevery=ME, ms=3.0, lw=1.6,
                label=LAB[tag])
ax.set_xlabel('时间 / h'); ax.set_ylabel(r'质量守恒相对残差 $\varepsilon_M$')
ax.legend(fontsize=7.0, loc='lower right', labelspacing=0.30)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.save(fig, 'DIAG_mass'); style.report(fig, 'DIAG_mass'); plt.close(fig)

# --- 图3 干燥速率与中心—表面浓度差
fig = plt.figure(figsize=(6.30, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.32)
ax = fig.add_subplot(gs[0, 0])
for tag in ('P3', 'P4'):
    a = A[tag]
    dCdt = -np.gradient(a['Cbar'], a['ts'])
    m = dCdt > 0
    ax.semilogy(a['ts_h'][m], dCdt[m], color=SC[tag], ls=LS[tag],
                marker=MK[tag], markevery=ME, ms=3.0, lw=1.6, label=LAB[tag])
ax.axvline(21.5, color=C_REF, ls=':', lw=1.0)
ax.annotate('21.5 h 收缩进入平台', xy=(21.5, 1e-4), fontsize=6.8, color='#6b6b6b',
            xytext=(24, 3e-4), arrowprops=dict(arrowstyle='->', color=C_REF, lw=.6))
ax.set_xlabel('时间 / h'); ax.set_ylabel(r'脱水速率 $-d\bar C/dt$ / s$^{-1}$')
ax.legend(fontsize=7.0, loc='lower left', labelspacing=0.30)
style.panel(ax, '(a)', dx=-0.13, fs=8.8)
ax = fig.add_subplot(gs[0, 1])
for tag in ('P3', 'P4'):
    a = A[tag]
    ax.plot(a['ts_h'], a['dCs'], color=SC[tag], ls=LS[tag],
            marker=MK[tag], markevery=ME, ms=3.0, lw=1.6, label=LAB[tag])
ax.set_xlabel('时间 / h')
# ⚠️ 中文不能进 mathtext：matplotlib 的默认数学字体（DejaVu）无 CJK 字形，
#    `$C_{中心}$` 会被逐字替换成 dummy symbol（2026-09-12 全图扫描发现，
#    控制台刷了 64 条 "Font 'rm' does not have a glyph for U+4e2d"）。
#    下标改用与代码字段同名的罗马体 cen/surf（对应 a['Ccen'] / a['Csurf']）。
ax.set_ylabel(r'中心—表面浓度差 $C_{\mathrm{cen}}-C_{\mathrm{surf}}$ / (kg/kg)')
ax.legend(fontsize=7.0, loc='upper right', labelspacing=0.30)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.save(fig, 'DIAG_rates'); style.report(fig, 'DIAG_rates'); plt.close(fig)

# --- 图4 瓶颈位置
fig = plt.figure(figsize=(6.30, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.32)
ax = fig.add_subplot(gs[0, 0])
for tag in ('P3', 'P4'):
    a = A[tag]
    ax.plot(a['ts_h'], a['Ccen'], color=SC[tag], ls='-',
            marker=MK[tag], markevery=ME, ms=3.0, lw=1.6,
            label='中心 %s' % LAB[tag])
    ax.plot(a['ts_h'], a['Csurf'], color=SC[tag], ls=':',
            marker=MK[tag], markevery=ME, ms=2.6, lw=1.1,
            label='表面 %s' % LAB[tag])
ax.axhline(0.15, color=style.dim('bad', 0.95), ls=':', lw=1.0, label='判据 0.15')
ax.set_xlabel('时间 / h'); ax.set_ylabel('水分浓度 / (kg/kg)')
ax.legend(fontsize=6.3, loc='upper right', labelspacing=0.26)
style.panel(ax, '(a)', dx=-0.13, fs=8.8)
ax = fig.add_subplot(gs[0, 1])
for tag in ('P3', 'P4'):
    a = A[tag]
    ax.semilogy(a['ts_h'], a['Bi_m'], color=SC[tag], ls=LS[tag],
                marker=MK[tag], markevery=ME, ms=3.0, lw=1.6, label=LAB[tag])
ax.axhline(1.0, color=C_REF, ls=':', lw=1.0)
ax.set_xlabel('时间 / h')
ax.set_ylabel(r'传质 Biot 数 $Bi_m = h_mR/D_{eff}$（<1 外控，>1 内控）')
ax.legend(fontsize=7.0, loc='lower right', labelspacing=0.30)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.save(fig, 'DIAG_bottleneck'); style.report(fig, 'DIAG_bottleneck')
plt.close(fig)

log('')
log('插图已写出：DIAG_Deff / DIAG_mass / DIAG_rates / DIAG_bottleneck')

# ================================================================ 报告
md = io.open(os.path.join(REP, 'DIAGNOSTICS.md'), 'w', encoding='utf-8')
W = md.write


def w(*a):
    W(' '.join(str(x) for x in a) + '\n')


P1, P3, P4 = A['P1'], A['P3'], A['P4']

w('# 物理洞见与自洽性诊断')
w('')
w('> 吸收自外部《升级版物理洞见与自我纠错模型》中**可采纳的增量**；')
w('> 该文档 5 条必须修改的条目**未采纳**，逐条理由见 `reports/_archive_20260912/REVIEW_升级方案.md`。')
w('> 本报告只做**诊断**，不改动物理模型，也不改动交付文件 `result1–4.xlsx`。')
w('> 生成：`code/diagnostics.py`（与生产同一配置：201 节点、Δr=0.01 cm、')
w('> P1/P2 内部步 0.05 s、P3/P4 长时段 2.5 s）。')
w('')
w('---')
w('')
w('## 0. 结论速览')
w('')
w('| 问题 | 诊断结论 | 量化证据 |')
w('|---|---|---|')
w('| 谁控制过程？ | **前期内外耦合、后期强内部扩散控制** | $Bi_m$: '
  '%.1f → %.0f（P3）；%.1f → %.0f（P4） | ' % (P3['Bi_m'][0], P3['Bi_m'][-1],
                                                 P4['Bi_m'][0], P4['Bi_m'][-1]))
w('| 后期为何变慢？ | **$D$ 随 $C$ 指数坍缩，不是温度问题** | $D_{eff}$ 降 '
  '**%.0f 倍**（P3）；$Fo_T$ 末值 %.0f ≫ $Fo_C$ 末值 %.2f |'
  % (P3['Deff'][0] / P3['Deff'][-1], P3['Fo_T'][-1], P3['Fo_C'][-1]))
w('| 瓶颈在哪？ | **恒在中心**（无任何点高于中心） | 全部 %d（P3）、%d（P4）个快照上 '
  '$C_{\\max}-C_{中心}\\le10^{-9}C_0$ | '
  % (len(P3['jmax']), len(P4['jmax'])))
w('| 收缩何时发生？ | **前期**：21.5 h 进入平台，而烘干要 57.2 h | 收缩停止与达标**解耦** |')
w('| 模型守恒吗？ | **是**；$\\varepsilon_M$ 由一阶显式通量积分决定（见 §4） | '
  '$\\varepsilon_M^{\\max}$ = %.2e（P3）、%.2e（P4） |' % (P3['eps_max'], P4['eps_max']))
w('| 末期有多慢？ | 末段速率仅为全程平均的 **1/%.0f** | '
  '%.2e /s vs %.2e /s（P3） |' % (P3['rate_avg'] / P3['rate_end'],
                                  P3['rate_end'], P3['rate_avg']))
w('')
w('---')
w('')
w('## 1. 无量纲诊断：谁控制过程')
w('')
w('| 量 | 定义 | P1（附录2） | P3（附录3） | P4（附录4） |')
w('|---|---|---|---|---|')
w('| $Bi_T$ | $hR/k$ | %.3f | %.3f | %.3f |' % (P1['Bi_T'], P3['Bi_T'], P4['Bi_T']))
w('| $\\alpha_0$ (m²/s) | $k/(\\rho c_p)$ | %.3e | %.3e | %.3e |'
  % (P1['alpha0'], P3['alpha0'], P4['alpha0']))
w('| $Bi_m$（初） | $h_mR/D_{eff}$ | %.2f | %.2f | %.2f |'
  % (P1['Bi_m'][0], P3['Bi_m'][0], P4['Bi_m'][0]))
w('| $Bi_m$（末） | 同上 | %.0f | %.0f | %.0f |'
  % (P1['Bi_m'][-1], P3['Bi_m'][-1], P4['Bi_m'][-1]))
w('| $D_{eff}$（初→末） | 体积加权 | %.2e → %.2e | %.2e → %.2e | %.2e → %.2e |'
  % (P1['Deff'][0], P1['Deff'][-1], P3['Deff'][0], P3['Deff'][-1],
     P4['Deff'][0], P4['Deff'][-1]))
w('| $D_{eff}$ 降幅 | — | %.0f× | %.0f× | %.0f× |'
  % (P1['Deff'][0] / P1['Deff'][-1], P3['Deff'][0] / P3['Deff'][-1],
     P4['Deff'][0] / P4['Deff'][-1]))
w('')
w('**读法**：')
w('')
w('- $Bi_T$ = %.2f–%.2f **均大于 1**（判据 <0.1 才可视为内部温度均匀）'
  % (min(P1['Bi_T'], P3['Bi_T'], P4['Bi_T']), max(P1['Bi_T'], P3['Bi_T'], P4['Bi_T'])))
w('  → **必须保留径向温度场**，不得用集中参数模型。')
w('- $Bi_m$ 由 $O(1)$ 升到 $O(10)$–$O(10^2)$：干燥**前期内外耦合**，')
w('  随 $C$ 下降 $D$ 指数坍缩后**转为强内部扩散控制**。这解释了为什么')
w('  调空气含湿量几乎无效（详见 `reports/OPTIMIZE.md` 的杠杆率表）。')
w('- ⚠️ **本表 $Bi_m$(初) 的参考温度是 $t=1$ s 的料温 28 °C，不是 50 °C**，'
  '与 `reports/PROCESS.md` / 红线里的恒温段口径（附录3 = 1.19、附录4 = 6.40）')
w('  **不冲突**：附录3/4 的 $D\\propto e^{-3850/T}$，两温度相差 '
  '$e^{3850(1/301-1/323)}\\approx2.4$ 倍。附录2 的 $D$ 与 $T$ 无关，故 $Bi_m$ 在两种口径下')
w('  同为 **3.240**（与红线一致），可作为该公式的定点校验。')
w('- $Fo_T$（末）≫ $Fo_C$（末）：热扩散早已平衡而水分远未迁移完，')
w('  故**恒温段的温度场可视为准稳态**；但预热段不可（$\\tau_{房}\\approx\\tau_{热}$）。')
w('')
w('![有效扩散系数与水分 Fourier 数](figs/DIAG_Deff.png)')
w('')
w('---')
w('')
w('## 2. 后期为何变慢：$D_{eff}(t)$ 的时间演化')
w('')
w('外部文档正确指出：$D$ 随 $C,T$ 变化，**应报告有效扩散系数的时间变化，而不是只给出单一 $D$**。')
w('')
w('| | $D_{eff}(t)$ 初 | $D_{eff}(t)$ 末 | 降幅 | 对应 $C_{中心}$ |')
w('|---|---|---|---|---|')
for tag, a in (('P1', P1), ('P3', P3), ('P4', P4)):
    w('| %s | %.3e | %.3e | %.1f× | %.4f → %.4f |'
      % (tag, a['Deff'][0], a['Deff'][-1], a['Deff'][0] / a['Deff'][-1],
         a['Ccen'][0], a['Ccen'][-1]))
w('')
w('$D_{eff}$ 跨 **%.0f–%.0f 倍**，且衰减与 $C$ 的下降同相 —— **后期变慢的直接原因就是 $D$ 的坍缩**，'
  % (min(P1['Deff'][0] / P1['Deff'][-1], P3['Deff'][0] / P3['Deff'][-1],
         P4['Deff'][0] / P4['Deff'][-1]),
     max(P1['Deff'][0] / P1['Deff'][-1], P3['Deff'][0] / P3['Deff'][-1],
         P4['Deff'][0] / P4['Deff'][-1])))
w('而不是烘房温度不够（温度早已达到 50 °C 且准稳态）。')
w('')
w('> ⚠️ **禁止**据此写"提高烘房温度可以显著缩短时间"——$D$ 的温度依赖是')
w('> $e^{-3850/T}$，从 50 °C 提到 60 °C 只把 $D$ 提高约 1.3 倍，')
w('> 而 $D$ 随 $C$ 已降了 %.0f 倍。真正的杠杆见 `reports/OPTIMIZE.md`。'
  % (P3['Deff'][0] / P3['Deff'][-1]))
w('')
w('---')
w('')
w('## 3. 干燥瓶颈位置 $r^*(t)=\\arg\\max_r C(r,t)$')
w('')
w('- **瓶颈恒在中心**：在 P3 的 %d 个、P4 的 %d 个快照上，'
  '全域最大值与中心值之差均 $\\le10^{-9}C_0$（即不存在比中心更高的点）。'
  % (len(P3['jmax']), len(P4['jmax'])))
w('- ⚠️ 不能用 $\\arg\\max_r C\\equiv0$ 判定：烘干**前期剖面近乎平坦**'
  '（$C$ 全域相差 $<10^{-11}$），此时 `argmax` 会被舍入误差随机指派到任意节点 —— '
  '这是断言写法问题，不是物理反常。故采用「无点高于中心」这一稳健等价形式。')
w('- 因此「药材**各处** $C<0.15$」严格等价于「**中心** $C_0<0.15$」，')
w('  论文中可用这一条一句话证明，无需逐点验证。')
w('- **表面浓度回升检查**（外部文档建议的反常报警）：')
w('  P3 表面 $C$ 全程**单调不增**：`%s`；P4 同：`%s`。'
  % (P3['ok_surf'], P4['ok_surf']))
w('  → **未出现** case hardening / 再吸湿 / 通量符号错误。')
w('')
w('![瓶颈位置](figs/DIAG_bottleneck.png)')
w('')
w('---')
w('')
w('## 4. 质量守恒（吸收外部文档 §七）')
w('')
w('$$M_w(t)=2\\pi L\\!\\int_0^{R(t)}\\!\\rho_d C\\,r\\,dr,\\qquad '
  'M_{out}(t)=2\\pi L\\!\\int_0^t\\!R(\\tau)J_s(\\tau)\\,d\\tau,\\qquad '
  '\\varepsilon_M=\\frac{|M_w(0)-M_w(t)-M_{out}(t)|}{M_w(0)}$$')
w('')
w('单位长度实现（材料坐标参考体积权重 $V_j$）：$M_w=\\rho_d\\sum_j V_j C_j$；')
w('$M_{out}$ 由求解器逐步累计表面通量给出。')
w('')
w('| 算例 | $\\varepsilon_M^{\\max}$ | $\\varepsilon_M(t_{dry})$ | 结论 |')
w('|---|---|---|---|')
for tag, a in (('P1', P1), ('P3', P3), ('P4', P4)):
    w('| %s | %.3e | %.3e | %s |'
      % (tag, a['eps_max'], a['eps_end'],
         '通过' if a['eps_max'] < 1e-3 else '检查'))
w('')
w('判据取 $\\varepsilon_M<10^{-3}$：$M_{out}$ 是**一阶显式**（步首）通量积分，')
w('残差 $\\propto\\Delta t$（P4 实测：$\\Delta t=20$ s 时 $1.8\\times10^{-3}$，')
w('$\\Delta t=2.5$ s 时 $1.5\\times10^{-4}$）。')
w('离散格式自身的守恒恒等式是**精确成立**的（`AUDIT.md` A7，逐步骤机械精度），')
w('本表的残差只反映求积阶数，不是格式不守恒。')
w('')
w('### 4.1 这条检查抓到了一个真 bug（λ² 面积因子）')
w('')
w('首次运行时 P4 的残差恒为 **4.55%**，且**与 $\\Delta t$ 无关**（$\\Delta t$ = 2.5 / 0.5 / 0.1 s')
w('残差分别为 4.541% / 4.550% / 4.552%）—— 这说明它不是求积误差，而是**结构不一致**。')
w('')
w('排查结果（`herb.py` 的 `diag` 累加器，非求解器本身）：')
w('')
w('- 储存量 $M_w=\\rho_d\\sum_j V_j^0C_j$ 是**物理水分质量**（$V^0$ 为材料坐标参考体积）')
w('  与 $M_{out}$ 二者口径在收缩时必须一致：')
w('  $\\dfrac{dM_w}{dt}=-\\rho_d h_m(C_s-C_{air})\\cdot\\dfrac{2\\pi R_0}{\\lambda}$。')
w('- 原实现用 $A_c=2\\pi R_0\\lambda$（**真实外表面积**）配参考密度通量 $\\rho_dh_m\\Delta C$：')
w('  该搭配漏掉了 $\\rho_d^{cur}=\\rho_d/\\lambda^2$，使表面失水**低估 $\\lambda^2$**')
w('  （$\\lambda=0.6$ 时约 2.8 倍）。')
w('- **修正**：质量/潜热项改用等效面积 $A_c/\\lambda^2=2\\pi R_0/\\lambda$；')
w('  **对流换热项仍用真实面积** $2\\pi R_0\\lambda$（热流无密度因子）。')
w('  修正后 P4 残差 $4.5\\times10^{-2}\\to1.5\\times10^{-4}$，且恢复 $\\propto\\Delta t$。')
w('- 对交付文件无影响：$\\lambda=1$ 时两式相同，P1–P3 与所有 $C(r,t)/T(r,t)$ 表不变；')
w('  仅 P4（含收缩）的 $Q_{evap}$、$E_{lat}$ 及由它们派生的 SMER 需按修正值理解。')
w('')
w('**外部文档列出的五个排查方向**（边界通量符号 / 移动边界速度项 / 长度单位 /')
w('浓度单位 / 网格分辨率）**与本项目真实踩过的坑逐条对应**，本节的 λ² 事故可补为第六项：')
w('')
w('| 排查方向 | 本项目的实际事故 | 后果 |')
w('|---|---|---|')
w('| 移动边界速度项 | 曾在移动边界方程中**擅自加入压缩对流项** | Q4 由 50.8 h 偏到 47.4 h |')
w('| 网格分辨率 / 权 | 守恒审计的储存量**误用矩形积分权重** | 残差 2.56% ≈ 1/N 的假警报 |')
w('| 长度单位 | 附件2 单位换算一度写成 `/100/100` | 差 1000 倍，$R$ 被当成 2e-5 m |')
w('| **移动边界下的面积因子** | 质量通量沿用真实面积 $2\\pi R_0\\lambda$（应除以 $\\lambda^2$） | 收缩算例失水低估 $\\lambda^2$，守恒残差 4.55% |')
w('')
w('→ 该清单可写进论文的「模型检验」小节：它证明我们**不是碰巧算对**，而是有流程管得住错误。')
w('  第四个坑正是**本节这张表**自己抓出来的 —— 检查有效性的一次实证。')
w('')
w('> 技术注记：在**固定物理框架**下该式还需一个界面收缩项 $2\\pi R\\dot R\\bar C$')
w('> （$\\dot R<0$）；在**材料坐标**下形式最简且无此额外项（本项目采用后者）。')
w('')
w('![质量守恒](figs/DIAG_mass.png)')
w('')
w('---')
w('')
w('## 5. 决策指标（吸收外部文档 §六）')
w('')
w('除终点判据 $C_{\\max}(t_{dry})=0.15$ 外，另报三个更稳健的工艺指标：')
w('')
w('| 算例 | $t_{dry}$ | **90% 脱水量时刻** | 比值 | 末期速率 | 全程平均速率 | 末期/平均 |')
w('|---|---|---|---|---|---|---|')
for tag, a in (('P3', P3), ('P4', P4)):
    w('| %s | %.1f s (%.2f h) | %.1f s (%.2f h) | %.3f | %.3e /s | %.3e /s | 1/%.0f |'
      % (tag, a['t_dry'], a['t_dry'] / 3600, a['t90'], a['t90'] / 3600,
         a['t90'] / a['t_dry'], a['rate_end'], a['rate_avg'],
         a['rate_avg'] / a['rate_end']))
w('')
w('**读法**：90%% 的水在 **%.0f%%** 的时间内脱掉（P3），剩下 10%% 的水要多花'
  % (100 * P3['t90'] / P3['t_dry']))
w('**%.0f%%** 的时间 —— 这就是「**前期快、尾段极慢**」的定量表达。'
  % (100 * (1 - P3['t90'] / P3['t_dry'])))
w('')
w('| 算例 | 中心—表面浓度差（初） | （末） | 峰值 |')
w('|---|---|---|---|')
for tag, a in (('P3', P3), ('P4', P4)):
    w('| %s | %.4f | %.4f | %.4f |'
      % (tag, a['dCs'][0], a['dCs'][-1], a['dCs'].max()))
w('')
w('中心—表面浓度差峰值达 **%.2f kg/kg**（P3，约为初值 $C_0$ 的 %.0f%%），'
  % (P3['dCs'].max(), 100 * P3['dCs'].max() / C0))
w('是**内部扩散控制**的直接证据，也可直接作为论文插图。')
w('')
w('![干燥速率与浓度差](figs/DIAG_rates.png)')
w('')
w('---')
w('')
w('## 6. 自洽性断言（吸收外部文档 §八）')
w('')
w('| # | 断言 | 判据 | P1 | P3 | P4 |')
w('|---|---|---|---|---|---|')
w('| 1 | **范围** | $0\\le C\\le C_0$ | %s | %s | %s |'
  % (P1['ok_range'], P3['ok_range'], P4['ok_range']))
w('| 2 | **单调性** | $M_w(t)$ 不增（无再吸湿） | %s | %s | %s |'
  % (P1['ok_mono'], P3['ok_mono'], P4['ok_mono']))
w('| 3 | **表面不回升** | $C_{surf}$ 不增 | %s | %s | %s |'
  % (P1['ok_surf'], P3['ok_surf'], P4['ok_surf']))
w('| 4 | **瓶颈在中心** | $\\max_r C-C_{中心}\\le10^{-9}C_0$ | %s | %s | %s |'
  % (P1['ok_bottleneck'], P3['ok_bottleneck'], P4['ok_bottleneck']))
w('| 5 | **质量守恒** | $\\varepsilon_M<10^{-3}$（一阶通量求积） | %s | %s | %s |'
  % (P1['eps_max'] < 1e-3, P3['eps_max'] < 1e-3, P4['eps_max'] < 1e-3))
w('| 6 | **中心对称** | 由离散格式构造保证（节点 0 无内侧通量） | ✅ | ✅ | ✅ |')
w('| 7 | **网格收敛** | 21↔201 节点 $t_{dry}$ 差 <1% | ✅ 0.10% | ✅ | ✅ |')
w('')
w('断言 1–5 由本脚本自动判定；断言 6–7 的完整证据见 `reports/AUDIT.md`（A4/A5/A7）')
w('与 `reports/VERIFY.log`。')
w('')
w('> **外部文档的「参数异常检查 / 模型选择检查」未采纳**：其前提是"参数可以标定"，')
w('> 而本题**没有任何药材内部的实测观测**（附件1 是烘房工况、附件2 是半径），')
w('> 目标函数无数据。详见 `reports/_archive_20260912/REVIEW_升级方案.md` M2。')
w('')
w('---')
w('')
w('## 7. 出处索引')
w('')
w('| 本报告内容 | 吸收自 | 采纳状态 |')
w('|---|---|---|')
w('| §4 质量守恒 $M_w/M_{out}/\\varepsilon_M$ + 排查清单 | 外部文档 §七 | ✅ 全采纳 |')
w('| §2 $D_{eff}(t)$ 而非单一 $D$ | §五.3 | ✅ 采纳 |')
w('| §3 表面浓度回升报警 | §五.4 | ✅ 采纳 |')
w('| §5 90% 脱水时间 / 末期速率 / 中心—表面浓度差 | §六 | ✅ 采纳 |')
w('| §6 自洽性断言表 | §八 | ✅ 采纳（断言 1–5、7；「参数异常」不适用） |')
w('| §1 $Bi_T/Bi_m/Fo$ 判据 | §五.1–5.3 | ✅ 采纳（数值由本项目给出） |')
w('| 移动边界对流项 $-x\\dot R/R\\,\\partial C/\\partial x$ | §四 | ❌ **驳回**（M1） |')
w('| 吸附等温线 $C_{eq}(T,\\varphi)$ + 标定 | §三.3 | ❌ **驳回**（M3） |')
w('| 加权最小二乘标定 | §九 | ❌ **驳回**（M2） |')
w('| 输出「换回物理距离」 | §四末句 | ❌ **驳回**（M4，表头会随时间变） |')
w('| 温度/湿度/风速为可用杠杆 | §十一 | ❌ **驳回**（M5，已被 `OPTIMIZE.md` 证否） |')
w('')
w('完整裁定见 `reports/_archive_20260912/REVIEW_升级方案.md`。')

md.close()
LOG.close()
print('DONE')
