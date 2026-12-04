# -*- coding: utf-8 -*-
"""临界含水率三路交叉 + 品质代理指标（补 02_创新路线.md 中标注"待算"的两条路径）

产出：
  reports/CRITERIA.md        路径 A/B/C 交叉表、品质代理指标表
  reports/figs/CRIT_*.png    插图

路径 A：输运塌缩      D(C)/D(C0) = 1%  → C_c
路径 B：干燥速率拐点  数值解 C̄(t) → dC̄/dt 的拐点（本文件新增，原先"待算"）
路径 C：饱和度阈值    附件2 R(t) + 干物质/ρ_s=1400 口径 → S(t) 穿越 S_c（本文件新增）

品质代理（题目未给任何品质参数，故只能用无量纲相对量，见 reports/红线与假设清单.md 红线6）
  t_eq(Ea)  等效常温 25 °C 暴露时间     —— 无量纲热历史积分，不需要指前因子
  t_over    表面过干（< 0.15）时长
  ΔT_pre    预热段最大内外温差
  ε_mis     名义失配应变（表面自由收缩 vs 实测 R(t)）

注意：两个场景都跑到 160 h（不停机），以便取到 C_center 低于 0.10 的尾段；
      t_dry（判据 0.15）由录制轨迹自行判定。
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
import herb                                                          # noqa: E402
from herb import Drying, march, R0, C0                               # noqa: E402
import style                                                         # noqa: E402

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
os.makedirs(FIG, exist_ok=True)
LOG = io.open(os.path.join(REP, 'CRITERIA.log'), 'w', encoding='utf-8')

R_GAS = 8.314
RHO_S = 1400.0            # 固相真密度假设 [kg/m³]（红线7：几何口径不自洽，改用此口径）
_trapz = np.trapezoid
SR = 60.0
DT = 20.0
T_CAP = 160 * 3600.0      # 160 h，足够覆盖 C_center < 0.09

# 本脚本为了一次跑完多条长时程而用**廉价网格**（N=20，见 run()）：廉价网格只决定
# **曲线的形状**。凡是要**印出数字**的 —— t_dry 标注、判据穿越时刻、§5.2 的过干
# 时长 —— 读者都会拿回去对表，故一律改用生产配置（N=200，表1–6 的口径）。
# ⚠️ 两者不可混写进同一句：表面穿越廉价值 12.57 h vs 生产值 12.54 h（差 0.2%），
#    而中心 t_dry 用的是 57.1719 h（生产）—— 混写就是一个"跨口径相减"的陪跑时长。
# 定义在文件顶部：底下的日志段（品质代理）也要用，早于绘图的 `style.use()`。
TD3_P, TD4_P = style.prod_tdry()
TS3_P, TS4_P = style.prod_cross()                 # 表面首次低于 0.15 /h（生产口径）


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


def smooth(y, w=15):
    k = np.ones(w) / w
    return np.convolve(np.pad(y, (w // 2, w // 2), mode='edge'), k, mode='valid')


def first_below(ts, y, thr):
    m = np.where(y < thr)[0]
    return float(ts[m[0]]) if len(m) else np.nan


t00 = time.time()

log('=' * 78)
log('临界含水率三路交叉 + 品质代理')
log('=' * 78)


def run(prob, shrink):
    s = Drying(prob, N=20, shrinkage=shrink, latent=0.0)
    snaps = np.arange(SR, T_CAP + 1e-9, SR)
    ts, Th, Ch, _, Dg = march(s, [(T_CAP, DT)], snaps, stop_c=None, diag=True)
    Cb = Ch @ s.V / s.V.sum()
    return s, ts, Th - 273.15, Ch, Cb, Dg


s3, ts3, Tc3, Ch3, Cb3, _ = run(3, False)
s4, ts4, Tc4, Ch4, Cb4, _ = run(4, True)
tdr3 = first_below(ts3, Ch3[:, 0], 0.15)
tdr4 = first_below(ts4, Ch4[:, 0], 0.15)
k3d = int(np.argmin(np.abs(ts3 - tdr3)))
k4d = int(np.argmin(np.abs(ts4 - tdr4)))
log('')
log('t_dry：P3 = %.2f h ；P4 = %.2f h' % (tdr3 / 3600, tdr4 / 3600))

# ================================================================ 0. 判据等价性
log('')
log('[0] 判据等价性核验：max_r C 是否恒为中心节点')
for tag, Ch in (('P3', Ch3), ('P4', Ch4)):
    am = np.argmax(Ch, axis=1)
    margin = float(np.min(Ch[:, 0] - Ch[:, 1:].max(axis=1)))
    log('    %s：argmax_r C 偏离 0 的步数 = %d / %d ；中心超出其余节点的最小余量 = %.3e'
        % (tag, int(np.sum(am != 0)), len(am), margin))

# ================================================================ 1. 路径 A
log('')
log('[1] 路径 A：输运塌缩  D(C)/D(C0) = 1%   →  C_c = a / (a/C0 + ln 100)')
AA = {}
for prob, a in ((2, 0.89), (3, 0.45), (4, 0.30)):
    AA[prob] = a / (a / C0 + np.log(100.0))
    log('    附录%d: a=%.2f  →  C_c = %.4f kg/kg' % (prob, a, AA[prob]))
log('    ⚠ 附录2 的 C_c=%.4f 只在 P1 成立；附录3/4 的 C_c=%.4f/%.4f 均**低于**题目判据 0.15'
    % (AA[2], AA[3], AA[4]))
for prob, ts, Ch in ((3, ts3, Ch3), (4, ts4, Ch4)):
    t = first_below(ts, Ch[:, 0], AA[prob])
    log('    附录%d 中心节点首次低于 C_c 的时刻 = %s' %
        (prob, ('%.2f h' % (t / 3600)) if np.isfinite(t) else '未达到（判据 0.15 之前已被判干）'))
tA = first_below(ts3, Ch3[:, 0], AA[3])
kA = int(np.argmin(np.abs(ts3 - tA))) if np.isfinite(tA) else len(ts3) - 1

# ================================================================ 2. 路径 B
log('')
log('[2] 路径 B：干燥速率拐点（原先"待算"，本文件补齐）')
u = -np.gradient(Cb3, ts3)
us = smooth(u, 15)
imax = int(np.argmax(us))
umax, tmax = float(us[imax]), float(ts3[imax])
log('    速率峰值 u_max = %.3e (kg/kg)/s 出现在 t = %.2f h，C̄ = %.4f'
    % (umax, tmax / 3600, Cb3[imax]))
BB = {}
for frac in (0.95, 0.90, 0.80, 0.50):
    m = np.where((ts3 > ts3[imax]) & (us < frac * umax))[0]
    if len(m):
        k = int(m[0])
        BB[frac] = (float(ts3[k]), float(Cb3[k]), float(Ch3[k, 0]))
        log('    u 降到峰值 %.0f%%  →  t = %7.2f h  C̄ = %.4f  C_center = %.4f'
            % (100 * frac, ts3[k] / 3600, Cb3[k], Ch3[k, 0]))
    else:
        BB[frac] = (np.nan,) * 3
lnu = np.log(np.maximum(us, 1e-30))
d2 = np.abs(np.gradient(np.gradient(lnu, ts3), ts3))
d2[:imax] = 0.0
kcur = int(np.argmax(d2))
log('    速率曲线最大曲率点  →  t = %.2f h  C̄ = %.4f  C_center = %.4f'
    % (ts3[kcur] / 3600, Cb3[kcur], Ch3[kcur, 0]))

# ================================================================ 3. 路径 C
log('')
log('[3] 路径 C：饱和度 S(t) 穿越 S_c（干物质 + ρ_s = %.0f 口径）' % RHO_S)
rho_d0 = float(herb.dry_density(4, C0))
Rf, t_rad_end, _ = herb.radius_function()
Cr_c = Ch4[k4d, -1]
lam_d = float(Rf(tdr4)) / R0
Cb_at_dry = float(Cb4[k4d])
alpha_C = (1.0 - lam_d) / (C0 - Cb_at_dry)
log('    收缩系数标定 alpha_C = %.4f (kg/kg)^-1  （用 t_dry 时刻的 C̄ 与 R(t) 反推）' % alpha_C)


def sat_state(ts, Cb, Cr):
    """返回 (phi, theta_w, S, lam)：φ 用干物质守恒 + ρ_s 口径"""
    lam_ = Rf(ts) / R0
    phi_ = 1.0 - rho_d0 / (RHO_S * lam_ ** 2)
    th_ = Cb * rho_d0 / (1000.0 * lam_ ** 2)
    return phi_, th_, th_ / phi_, lam_


phi4, th4, S4, lam4 = sat_state(ts4, Cb4, Ch4[:, -1])
log('    ρ_d0 = %.2f kg/m³ ；φ: %.4f → %.4f ；S: %.4f → %.4f'
    % (rho_d0, phi4[0], phi4[-1], S4[0], S4[-1]))
CC = {}
for Sc in (0.20, 0.25, 0.30):
    m = np.where(S4 < Sc)[0]
    if len(m):
        k = int(m[0])
        CC[Sc] = (float(ts4[k]), float(Cb4[k]), float(Ch4[k, 0]), float(phi4[k]))
        log('    S 穿越 %.2f  →  t = %7.2f h  C̄ = %.4f  C_center = %.4f  φ = %.4f'
            % (Sc, ts4[k] / 3600, Cb4[k], Ch4[k, 0], phi4[k]))
    else:
        CC[Sc] = (np.nan,) * 4
        log('    S 穿越 %.2f  →  未穿越（最低 S = %.4f）' % (Sc, S4[-1]))

# ================================================================ 4. 品质代理
log('')
log('[4] 品质代理指标（相对量；参数均为假设，见红线6）')


def t_eq(ts, Tsurf, Ea_kJ, kend=None):
    ts_, Ts_ = (ts[:kend + 1], Tsurf[:kend + 1]) if kend is not None else (ts, Tsurf)
    T = Ts_ + 273.15
    wgt = np.exp(-(Ea_kJ * 1000.0 / R_GAS) * (1.0 / T - 1.0 / 298.15))
    return float(_trapz(wgt, ts_) / 3600.0)


EA = (40.0, 60.0, 80.0, 100.0)
log('    截断到各自 t_dry；t_eq 单位 h（等效 25 °C 暴露）')
log('    %-6s %10s %10s %10s %10s' % ('场景', 'Teq40', 'Teq60', 'Teq80', 'Teq100'))
for tag, ts, Tc, ke in (('P3', ts3, Tc3, k3d), ('P4', ts4, Tc4, k4d)):
    log('    %-6s %10.1f %10.1f %10.1f %10.1f'
        % (tag, *[t_eq(ts, Tc[:, -1], e, ke) for e in EA]))
k18_3 = int(np.argmin(np.abs(ts3 - 1800.0)))
k18_4 = int(np.argmin(np.abs(ts4 - 1800.0)))
dT_pre3 = float(np.max(Tc3[:k18_3 + 1, -1] - Tc3[:k18_3 + 1, 0]))
dT_pre4 = float(np.max(Tc4[:k18_4 + 1, -1] - Tc4[:k18_4 + 1, 0]))
log('    预热段(0–1800 s) 最大内外温差：P3 %.3f K ；P4 %.3f K' % (dT_pre3, dT_pre4))
# 与 §5.2 的 .md 表同口径（生产值），日志与文档不会互相打架
for tag, t0v, td in (('P3', TS3_P, TD3_P), ('P4', TS4_P, TD4_P)):
    log('    %s 表面首次 < 0.15 于 %.2f h，此后过干 %.2f h（占 t_dry 的 %.1f%%）'
        % (tag, t0v, td - t0v, 100 * (td - t0v) / td))
lam_act = Rf(ts4) / R0
lam_free = 1.0 - alpha_C * (C0 - Ch4[:, -1])
emis = lam_act - lam_free
log('    名义失配应变 ε_mis：t=1800 s 为 %+.4f，全程峰值 %+.4f（正 = 表面受拉）'
    % (emis[k18_4], emis.max()))
log('    [注] 附件2 的 R(t) 与质量收支不自洽（红线7），该指标只能作相对比较。')

log('')
log('总耗时 %.1f s' % (time.time() - t00))

# ================================================================ 图
# `import style`（顶部已做）内部就先 `matplotlib.use('Agg')` 再 import pyplot，
# 后端在此已锁定；这里只需取 plt 并做版式配置。
import matplotlib.pyplot as plt                                      # noqa: E402
style.use(lang='zh', size='paper')          # 全局：中文字体 + 论文 6.30 in 版式

# TD3_P/TD4_P、TS3_P/TS4_P 已在文件顶部定义（底下的日志段也要用）。
# ⚠️ 行尾必须显式 '\n'：相邻字面量是拼接，不写就拼成一条 1.05 倍图宽的单行。
CALIBER = ('口径：曲线为廉价网格 N=20、dt=%.0f s（只决定曲线形状）；\n'
           '判据穿越点与 $t_{dry}$ 标注一律取生产配置（N=200、dt≤2.5 s，即表1–6 口径）：'
           'P3 %.2f / %.4f h，P4 %.2f / %.4f h（表面 / $t_{dry}$）。'
           % (DT, TS3_P, TD3_P, TS4_P, TD4_P))

# 语义配色（style 层）：中心=控制点→高饱和；表面/体积平均=同色相低饱和；
# 阈值=低饱和警示色；关键点 t_dry=全局强调色。
C_CEN = style.hl('moist')                    # 中心 C_0（最慢点，控制判据）
C_SURF = style.dim('moist', 0.75)            # 表面 C_s
C_BAR = style.dim('moist', 0.40)             # 体积平均 C̄（派生量，最淡）
C_CRIT = style.dim('bad', 0.95)              # 0.15 判据 / 路径 A 阈值
C_TDRY = style.hl('latent')                  # t_dry：唯一高饱和强调
C_RATE = style.C('temp')                     # 干燥速率主曲线

# 图上出现的 t_dry 一律用生产值（TD3_P/TD4_P），竖线与标注保持同一数字
TD3H, TD4H = TD3_P, TD4_P

# ---- 图 1：P3 干燥曲线（路径 A） + 干燥速率曲线（路径 B） ----
tc = BB[0.90][0]
# 表面首次 < 0.15（过干段起点）。⚠️ 用**生产口径**（TS3_P），不是本地廉价解的
# first_below(...)：这条竖线/阴影带的右端是生产的 TD3H，左端若用廉价值，
# 阴影带宽度就是两个口径相减。仍以**秒**存放，下游 `t0v3 / 3600` 不必改。
t0v3 = TS3_P * 3600.0
fig = plt.figure(figsize=(6.30, 3.10))
gs = fig.add_gridspec(1, 2, wspace=0.32)

ax = fig.add_subplot(gs[0, 0])
ax.axvspan(t0v3 / 3600, TD3H, color=style.dim('energy', 0.85),
           alpha=0.30, lw=0, zorder=0)       # 表面过干段（判据由中心控制）
ax.plot(ts3 / 3600, Cb3, color=C_BAR, lw=1.4, ls='--', label='体积平均 $\\bar C$')
ax.plot(ts3 / 3600, Ch3[:, 0], color=C_CEN, lw=1.9, label='中心 $C_0$')
ax.plot(ts3 / 3600, Ch3[:, -1], color=C_SURF, lw=1.2, label='表面 $C_s$')
ax.axhline(0.15, color=C_CRIT, ls=':', lw=1.0, label='判据 0.15')
ax.axhline(AA[3], color=C_CRIT, ls='--', lw=0.9,
           label='路径A $C_c$=%.3f（未达到）' % AA[3])
ax.axvline(TD3H, color=C_TDRY, lw=1.1, alpha=0.9)
# $t_{dry}$ 是全节的**交付数字**：点标记仍用品红（= 数据上的关键点），数字本身改用
# 哑光金 style.C('gold') —— 读者一眼能从满屏文字里挑出"要抄进论文的那个数"。
ax.plot([TD3H], [0.15], marker='o', ms=8, mfc=C_TDRY, mec='white', mew=1.4,
        zorder=6, clip_on=False)
ax.annotate('$t_{dry}$=%.1f h' % TD3H, xy=(TD3H, 0.15), xytext=(7, 10),
            textcoords='offset points', fontsize=7.0, color=style.C('gold'),
            fontweight='bold', zorder=7,
            arrowprops=dict(arrowstyle='-', color=C_TDRY, lw=1.0,
                            shrinkA=0, shrinkB=4))
ax.text(t0v3 / 3600.0 + 5.0, 1.60, '表面过干段（$C_s$<0.15）', fontsize=6.4,
        color='#9a6a3a', ha='center', va='center', rotation=90)
ax.set_xlabel('时间 / h'); ax.set_ylabel('水分浓度 / (kg/kg)')
ax.set_xlim(0, ts3[-1] / 3600); ax.set_ylim(0, 2.75)
# ⚠️ 图例右移（用户 2026-09-12「往右移一点」）。两次尝试的实测（`style.audit` 的
#    `_legend_hits` 把图例框换算成轴坐标打印出来，选 loc 时对着这个矩形挑空白）：
#      · 单列 + 'upper right'：框宽 ≈0.37 轴坐标，左边界落在 x≈0.60——
#        已经越过 $t_{dry}$=57.2 h 的洋红竖线（轴坐标 0.37），竖线不再被压。
#      · 双列：框宽翻倍到 ~0.99，横跨整个顶条，反而压住 $x<0.3$ 处仍在高位的
#        $C_0$/$C_s$ 曲线（实测 143 个数据顶点）与被阴影带盖住。
#    结论：**单列**才是对的（1 列宽、5 行高；右上角 x>0.6、y>0.3 是纯空白）。
ax.legend(fontsize=6.2, loc='upper right', ncol=1, labelspacing=0.28,
          handlelength=1.5, handletextpad=0.4, borderpad=0.30)
style.panel(ax, '(a)', dx=-0.11, fs=8.8)

ax = fig.add_subplot(gs[0, 1])
ax.semilogx(ts3 / 3600, us, color=C_RATE, lw=1.6, label='P3 干燥速率')
ax.axvline(tc / 3600, color=C_CRIT, ls='--', lw=1.0,
           label='速率降到峰值的 90%%（%.2f h）' % (tc / 3600))
style.mark(ax, tmax / 3600, umax, '速率峰值 %.2f h' % (tmax / 3600),
           key='latent', xytext=(9, 3), fs=7.0)
ax.set_xlabel('时间 / h（对数）'); ax.set_ylabel('干燥速率 / ((kg/kg)/s)')
# 速率在 30 h 后已降到峰值的千分之一以下，画到 260 h 有 3/4 面板是空白：
# 截到 t_dry 附近即可，尾段形状由图注的「指数长尾」说明承担。
ax.set_xlim(0.012, TD3H * 1.12)
# ⚠️ 顶部留白给图例：默认 5%% 边距下，图例框（顶条 y∈0.87–0.99）会压住 $x\\approx$0.2 处
#    仍在峰值附近的速率曲线（实测 5 个数据顶点）。把上界抬到 1.32·峰值后，
#    曲线最高点退到框下沿之下，图例独占顶条。
ax.set_ylim(0, umax * 1.32)
# 图例从 'lower left' 移到右上：原位置横跨面板 70% 宽度，把 0.15 h 的红色虚竖线
# 从中间截断（legend 底框 zorder 高于 axvline），读者看到的是"半条参考线"。
# 右上角在 x>1 h、y>1.4e-4 处无任何数据，是干净的空白象限。
ax.legend(fontsize=6.6, loc='upper right', labelspacing=0.30, handlelength=1.7,
          handletextpad=0.5, borderpad=0.35)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.note(fig, CALIBER)

style.save(fig, 'CRIT_rate'); style.report(fig, 'CRIT_rate'); plt.close(fig)

# ---- 图 2：P4 饱和度轨迹（路径 C） + 名义失配应变 ----
fig = plt.figure(figsize=(6.30, 3.10))
gs = fig.add_gridspec(1, 2, wspace=0.32)

ax = fig.add_subplot(gs[0, 0])
# S_c 是有序阈值：按穿越时刻早→晚取同色相饱和度渐变，视线落到最接近 t_dry 的那档
order = sorted([s for s in CC if np.isfinite(CC[s][0])], key=lambda s: CC[s][0])
handles = [plt.Line2D([], [], color='#6e6e6e', lw=1.6, label='$S(t)$')]
for Sc, c in zip(order, style.ramp('shrink', len(order))):
    t = CC[Sc][0] / 3600
    ax.axhline(Sc, color=c, ls='--', lw=1.2)
    ax.axvline(t, color=c, ls=':', lw=1.1)
    handles.append(plt.Line2D([], [], color=c, ls='--', lw=1.2,
                              label='$S_c$=%.2f（%.1f h）' % (Sc, t)))
ax.plot(ts4 / 3600, S4, color='#6e6e6e', lw=1.7)
ax.axvline(TD4H, color=C_TDRY, lw=1.2)
handles.append(plt.Line2D([], [], color=C_TDRY, lw=1.2,
                          label='$t_{dry}$=%.1f h' % (TD4H)))
ax.legend(handles=handles, fontsize=6.6, loc='upper right', labelspacing=0.28)
ax.set_xlabel('时间 / h'); ax.set_ylabel('饱和度 $S=\\theta_w/\\varphi$（$\\rho_s$=1400 口径）')
ax.set_xlim(0, ts4[-1] / 3600)
style.panel(ax, '(a)', dx=-0.12, fs=8.8)

ax = fig.add_subplot(gs[0, 1])
kpk = int(np.argmax(emis))
ax.plot(ts4 / 3600, emis, color=style.hl('stress'), lw=1.7,
        label='表面自由收缩 vs 实测 $R(t)$')
ax.axhline(0, color='#b0b0b0', lw=0.8, ls=':')
ax.axvline(TD4H, color=C_TDRY, lw=1.2,
           label='$t_{dry}$=%.1f h' % (TD4H))
style.mark(ax, ts4[kpk] / 3600, emis[kpk], '峰值 %+.3f' % emis[kpk],
           key='stress', xytext=(8, -1), fs=6.9)
ax.set_xlabel('时间 / h')
ax.set_ylabel('名义失配应变 $\\varepsilon_{mis}$（正 = 表面受拉）')
ax.set_ylim(0, 1.22 * emis.max())
# ⚠️ 图例原在 'lower right'，而这条曲线的**尾段整段贴在 y≈0.010**（峰值 0.172 在
#    x≈0.02 h，之后单调衰减到千分位并保持）—— 图例框（y≈0.005–0.028）正好压在那条
#    平线上，实测被压住 6728 个数据顶点（style.audit 的 _legend_hits 自检报出）。
#    改到 'upper right'：x>2 h 后曲线已降到 0.02 以下，y>0.12 整块空白，
#    且 $t_{dry}$=50.8 h 的洋红竖线（轴坐标 x≈0.31）落在图例框左边界之外。
ax.legend(fontsize=6.7, loc='upper right', labelspacing=0.30)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.note(fig, CALIBER)

style.save(fig, 'CRIT_S'); style.report(fig, 'CRIT_S'); plt.close(fig)
log('写出 2 张插图 -> reports/figs/CRIT_*.png')

# ================================================================ md
md = io.open(os.path.join(REP, 'CRITERIA.md'), 'w', encoding='utf-8')
W = md.write


def w(*a):
    W(' '.join(str(x) for x in a) + '\n')


w('# 临界含水率三路交叉与品质代理指标')
w('')
w('> 由 `code/criteria.py` 生成。补齐 `reports/_archive_20260912/头脑风暴/02_创新路线.md` 创新点 C 中标注"待算"的路径 B、C。')
w('> **所有品质数字均为相对/无量纲指标，参数属假设，不得写成实测保留率（红线 6）。**')
w('> t_dry：P3 = %.2f h，P4 = %.2f h（判据 max C < 0.15）。' % (TD3H, TD4H))
w('')
w('## 0. 判据等价性核验')
w('')
w('题目判据是「药材**各处**水分浓度低于 0.15」。数值核验 $\\arg\\max_r C$ 是否恒为中心节点：')
w('')
w('| 场景 | argmax 偏离 0 的步数 | 中心超出其余节点的最小余量 | 结论 |')
w('|---|---|---|---|')
for tag, Ch in (('P3', Ch3), ('P4', Ch4)):
    am = np.argmax(Ch, axis=1)
    mg = float(np.min(Ch[:, 0] - Ch[:, 1:].max(axis=1)))
    w('| %s | %d / %d | %.3e | %s |'
      % (tag, int(np.sum(am != 0)), len(am), mg,
         '中心恒为最慢点 ✓' if np.all(am == 0) else '存在非中心最慢点 ✗'))
w('')
w('## 1. 路径 A：输运塌缩')
w('')
w('$D(C)/D(C_0)=1\\%$，对 $D=b\\,e^{-a/C}$ 解得 $C_c=a/(a/C_0+\\ln 100)$（$b$ 与温度因子自动约掉）：')
w('')
w('| 附录 | a | $C_c$ /(kg/kg) | 中心首次低于 $C_c$ 的时刻 |')
w('|---|---|---|---|')
for prob, ts, Ch in ((2, ts3, Ch3), (3, ts3, Ch3), (4, ts4, Ch4)):
    t = first_below(ts, Ch[:, 0], AA[prob])
    w('| 附录%d | — | **%.4f** | %s |'
      % (prob, AA[prob], ('%.2f h' % (t / 3600)) if np.isfinite(t) else '未达到'))
w('')
w('> ⚠️ **附录2 的 $C_c\\approx%.3f$ 只在 P1 成立**；附录3/4 的 $C_c$ 分别为 %.3f / %.3f，**都低于题目判据 0.15**，'
  % (AA[2], AA[3], AA[4]))
w('> 即在 P3/P4 的终点处 $D$ 只塌缩到 $D(C_0)$ 的 %.1f%% / %.1f%%，而不是 1%%。'
  % (100 * np.exp(-0.45 / 0.15 + 0.45 / C0), 100 * np.exp(-0.30 / 0.15 + 0.30 / C0)))
w('> 这是**跨附录混用会犯的典型错误**（红线 4）。')
w('')
w('## 2. 路径 B：干燥速率拐点')
w('')
w('速率峰值 $u_{\\max}$ = %.3e (kg/kg)/s，出现在 **%.2f h**（$\\bar C$ = %.4f）。'
  % (umax, tmax / 3600, Cb3[imax]))
w('')
w('| 定义 | 转折时刻/h | $\\bar C$ | $C_{center}$ |')
w('|---|---|---|---|')
for frac in (0.95, 0.90, 0.80, 0.50):
    t, cb, cc = BB[frac]
    w('| u 降至峰值 %.0f%% | %.2f | %.4f | %.4f |' % (100 * frac, t / 3600, cb, cc))
w('| 速率曲线最大曲率点 | %.2f | %.4f | %.4f |'
  % (ts3[kcur] / 3600, Cb3[kcur], Ch3[kcur, 0]))
w('')
w('## 3. 路径 C：饱和度阈值')
w('')
w('口径：干物质守恒 + 固相真密度 $\\rho_s$ = %.0f kg/m³（**不用几何口径**，见红线 7）。' % RHO_S)
w('')
w('- $\\rho_{d0}$ = %.2f kg/m³' % rho_d0)
w('- 孔隙率 $\\varphi$: %.4f → %.4f' % (phi4[0], phi4[-1]))
w('- 饱和度 $S$: %.4f → %.4f' % (S4[0], S4[-1]))
w('')
w('| $S_c$ | 穿越时刻/h | $\\bar C$ | $C_{center}$ | $\\varphi$ |')
w('|---|---|---|---|---|')
for Sc in (0.20, 0.25, 0.30):
    t, cb, cc, ph = CC[Sc]
    if np.isfinite(t):
        w('| %.2f | %.2f | %.4f | %.4f | %.4f |' % (Sc, t / 3600, cb, cc, ph))
    else:
        w('| %.2f | 未穿越 | — | — | — |' % Sc)
w('')
w('## 4. 三路汇总')
w('')
w('| 路径 | 转折时刻/h | 该时刻 $\\bar C$ | 该时刻 $C_{center}$ |')
w('|---|---|---|---|')
w('| A 输运塌缩（附录3，$C_c$=%.4f） | %s | %.4f | %.4f |'
  % (AA[3], ('%.2f' % (tA / 3600)) if np.isfinite(tA) else '**未达到**（给终点值）',
     Cb3[kA], Ch3[kA, 0]))
t_, cb_, cc_ = BB[0.90]
w('| B 速率拐点（90%% 峰值） | %.2f | %.4f | %.4f |' % (t_ / 3600, cb_, cc_))
tS, cbS, ccS, phS = CC[0.25]
w('| C 饱和度（$S_c$=0.25） | %.2f | %.4f | %.4f |' % (tS / 3600, cbS, ccS))
w('')
w('**判据（沿用 03 的预设分支）**：三路接近 → 支持"$D(C)$ 连通性塌缩就是两阶段转折的物理原因"；')
w('不接近 → 如实报告不同机制主导。**无论哪种都必须写，且不得反推 $p_c$**（红线 1）。')
w('')
w('## 5. 品质代理指标')
w('')
w('### 5.1 等效常温暴露时间')
w('')
w('$t_{eq}(E_a)=\\int_0^{t_{dry}}\\exp\\left[-\\frac{E_a}{R}\\left(\\frac1T-\\frac1{298.15}\\right)\\right]dt$')
w('（表面温度轨迹，**不需要指前因子**；只用于横向比较工艺，不代表真实保留率）')
w('')
w('| 场景 | $E_a$=40 | 60 | 80 | 100 kJ/mol |')
w('|---|---|---|---|---|')
for tag, ts, Tc, ke in (('P3', ts3, Tc3, k3d), ('P4', ts4, Tc4, k4d)):
    w('| %s | %.1f h | %.1f h | %.1f h | %.1f h |'
      % (tag, *[t_eq(ts, Tc[:, -1], e, ke) for e in EA]))
w('')
w('### 5.2 其它代理量')
w('')
w('- 预热段（0–1800 s）最大内外温差：P3 **%.3f K**，P4 **%.3f K**（热冲击代理）' % (dT_pre3, dT_pre4))
# ⚠️ 起点与终点都必须取**生产口径**（TS*_P / TD*_P）：两者同源于 G0.npz 的 N=200
# 计算，相减才是真正的"陪跑时长"。用本地廉价解的 first_below(...) 会得到
# 12.57/44.67/78.0%（廉价起点 − 生产终点），是跨口径相减。
for tag, t0v, td in (('P3', TS3_P, TD3_P), ('P4', TS4_P, TD4_P)):
    w('- %s 表面首次低于 0.15 于 **%.2f h**，此后过干 **%.2f h**（占 t_dry 的 %.1f%%）'
      % (tag, t0v, td - t0v, 100 * (td - t0v) / td))
w('- 名义失配应变 $\\varepsilon_{mis}$（$\\alpha_C$ = %.4f (kg/kg)$^{-1}$）：'
  % alpha_C)
w('  t = 1800 s 为 **%+.4f**，全程峰值 **%+.4f**（正 = 表面受拉）。' % (emis[k18_4], emis.max()))
w('- ⚠️ 受红线 7 限制：附件2 的 R(t) 与质量收支不自洽，该指标只能作相对比较，不是真实应力。')
w('')
md.close()
log('写出 reports/CRITERIA.md')
LOG.close()
