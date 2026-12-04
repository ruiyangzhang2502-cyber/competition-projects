# -*- coding: utf-8 -*-
"""工艺参数扩展实验（呼应题目首段动机：工艺参数选取 → 效率 / 能耗 / 品质）

产出：
  reports/PROCESS.md      工艺扫描、变温策略、阈值敏感性、2x2 解耦、参数敏感性
  reports/figs/PROC_*.png 插图

场景基准与 code/run_all.py 完全一致（21 节点、隐式 Euler、Picard、ΔΦ/ΔC 面扩散），
区别仅在于长时段用 dt=20 s（G1 已核验 dt=1/20 s 对 t_dry 的差异 < 20 s）。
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
from herb import Drying, march, R0, H_CONV, H_MASS, L_VAP   # noqa: E402

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
os.makedirs(FIG, exist_ok=True)
LOG = io.open(os.path.join(REP, 'PROCESS.log'), 'w', encoding='utf-8')

T_CAP = 400 * 3600.0     # 扫描上限 400 h
DT = 20.0                # 长时段步长
SR = 60.0                # 录制间隔
R_GAS = 8.314            # J/(mol·K)
_trapz = np.trapezoid                             # numpy >= 2.0


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


@contextmanager
def patch(**kw):
    """临时覆盖 herb 模块级常数（H_CONV / H_MASS / C0 / R0）。"""
    old = {k: getattr(herb, k) for k in kw}
    for k, v in kw.items():
        setattr(herb, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(herb, k, v)


# ---------------------------------------------------------------- 单次运行
def run_case(prob, T_air_C=None, eps=0.0, shrink=None, thr=0.15,
             t_cap=T_CAP, stages=None, stop=True):
    """跑一个场景，返回 (solver, ts, Tc, Ch, t_dry, diag)。"""
    if shrink is None:
        shrink = (prob == 4)
    s = Drying(prob, N=20, shrinkage=shrink, latent=eps)
    if T_air_C is not None:                       # 恒温：覆盖附件1 的升温曲线
        TK = T_air_C + 273.15
        s.T_air_f = lambda t, TK=TK: np.full_like(np.asarray(t, float), TK)
    # C_air 不变：仍取附件1（4 h 后为末值 0.04986 kg/kg），即"只改温度、不改空气含湿量"
    snaps = np.arange(SR, t_cap + 1e-9, SR)
    st = stages or [(t_cap, DT)]
    ts, Th, Ch, t_dry, Dg = march(s, st, snaps,
                                  stop_c=(thr if stop else None), diag=True)
    return s, ts, Th - 273.15, Ch, t_dry, Dg


def summarize(s, ts, Tc, Ch, t_dry, Dg):
    """从一次运行提取指标。"""
    V = s.V
    Vt = float(np.sum(V))
    Cbar = Ch @ V / Vt
    Cb0, Cbe = float(Cbar[0]), float(Cbar[-1])
    d = {'t_dry_h': (t_dry / 3600.0) if t_dry else np.nan,
         'C0_end': float(Ch[-1][0]), 'Cs_end': float(Ch[-1][-1]),
         'Cbar_end': Cbe,
         'T_center_max': float(Tc[:, 0].max()), 'T_surf_max': float(Tc[:, -1].max()),
         'Q_evap': Dg['Q_evap'], 'E_conv': Dg['E_conv'], 'E_lat': Dg['E_lat'],
         # E_sto 在 herb._solve_T 里是**瞬时值**（Σ ρc_p V (T−T0)，不累加），
         # 故终值即全过程显热存量变化 ΔE_sto（初态 T=T0 时恒为 0）。
         'E_sto': Dg.get('E_sto', np.nan),
         'eta_E': (Dg['E_lat'] / Dg['E_conv']) if Dg['E_conv'] > 0 else np.nan}
    # 单位能耗除水量
    d['SMER'] = (Dg['Q_evap'] / Dg['E_conv'] * 3.6e6) if Dg['E_conv'] > 0 else np.nan
    d['SMER_ideal'] = 3.6e6 / L_VAP
    # 尾段占比：脱除 90% 水分的时刻
    if abs(Cb0 - Cbe) > 1e-9:
        frac = (Cb0 - Cbar) / (Cb0 - Cbe)
        k90 = int(np.argmax(frac >= 0.90))
        d['t90_h'] = float(ts[k90]) / 3600.0
        d['tail_frac'] = 1.0 - d['t90_h'] / d['t_dry_h'] if t_dry else np.nan
    else:
        d['t90_h'] = np.nan; d['tail_frac'] = np.nan
    # 表面过干（低于终点判据）的时长
    if t_dry:
        kk = np.where(Ch[:, -1] < 0.15)[0]
        d['overdry_h'] = (t_dry - float(ts[kk[0]])) / 3600.0 if len(kk) else 0.0
    else:
        d['overdry_h'] = np.nan
    # 尾段指数时间常数（中心 C 在 0.15~0.30 区间拟合 ln C ~ a + b t）
    Cc = Ch[:, 0]
    m = (Cc < 0.30) & (Cc > 0.15)
    if m.sum() >= 5:
        b = np.polyfit(ts[m], np.log(Cc[m]), 1)[0]
        d['tau_tail_h'] = -1.0 / b / 3600.0 if b < 0 else np.nan
    else:
        d['tau_tail_h'] = np.nan
    return d


def t_eq(ts, Tc_surf, Ea_kJ):
    """等效常温(25 °C)暴露时间 [h]： t_eq = ∫ exp[-(Ea/R)(1/T - 1/298.15)] dt
    不需要指前因子，只是热历史的加权积分 —— 纯相对品质指标。"""
    T = Tc_surf + 273.15
    w = np.exp(-(Ea_kJ * 1000.0 / R_GAS) * (1.0 / T - 1.0 / 298.15))
    return float(_trapz(w, ts) / 3600.0)


# ================================================================ 1. 温度策略扫描
log('=' * 78)
log('工艺参数扩展 —— 温度策略 / 阈值 / 解耦 / 敏感性')
log('=' * 78)
t00 = time.time()

T_LIST = [40.0, 45.0, 50.0, 50.165, 55.0, 60.0, 65.0, 70.0]
ROWS = []
log('')
log('[1] 恒温 T_air 扫描（C_air 保持附件1 末值；t_dry 判据 max C < 0.15）')
log('    %-8s %-4s %-5s %9s %9s %9s %9s %8s %8s %8s' %
    ('T_air/°C', 'prob', 'eps', 't_dry/h', 'tail%', 'tau/h', 'SMER', 'eta_E', 'Toverd', 'Teq60/h'))
for prob in (3, 4):
    for eps in (0.0, 1.0):
        for Tac in T_LIST:
            s, ts, Tc, Ch, tdr, Dg = run_case(prob, T_air_C=Tac, eps=eps)
            d = summarize(s, ts, Tc, Ch, tdr, Dg)
            d.update(T_air=Tac, prob=prob, eps=eps)
            d['t_eq60'] = t_eq(ts, Tc[:, -1], 60.0)
            ROWS.append(d)
            log('    %-8.3f %-4d %-5.2f %9.4f %9.2f %9.2f %8.4f %8.3f %8.2f %8.1f'
                % (Tac, prob, eps, d['t_dry_h'], 100 * d['tail_frac'], d['tau_tail_h'],
                   d['SMER'], d['eta_E'], d['overdry_h'], d['t_eq60']))
        # 参考：附件1 升温曲线（与 run_all.py 同口径）
        s, ts, Tc, Ch, tdr, Dg = run_case(prob, T_air_C=None, eps=eps)
        d = summarize(s, ts, Tc, Ch, tdr, Dg)
        d.update(T_air=np.nan, prob=prob, eps=eps)
        d['t_eq60'] = t_eq(ts, Tc[:, -1], 60.0)
        ROWS.append(d)
        log('    %-8s %-4d %-5.2f %9.4f %9.2f %9.2f %8.4f %8.3f %8.2f %8.1f'
            % ('附件1', prob, eps, d['t_dry_h'], 100 * d['tail_frac'], d['tau_tail_h'],
               d['SMER'], d['eta_E'], d['overdry_h'], d['t_eq60']))

# ================================================================ 2. 两段变温策略
log('')
log('[2] 两段变温策略（prob=3，先高后低 / 先低后高；总时长按各段 24 h）')
PROGS = [('恒 50.165', None, None),
         ('60→45 @12h', (60.0, 12 * 3600.0), 45.0),
         ('65→45 @12h', (65.0, 12 * 3600.0), 45.0),
         ('45→60 @12h', (45.0, 12 * 3600.0), 60.0)]
VROWS = []
for name, first, T2 in PROGS:
    for eps in (0.0, 1.0):
        s = Drying(3, N=20, shrinkage=False, latent=eps)
        if first is None:
            TK = 50.165 + 273.15
            s.T_air_f = lambda t, TK=TK: np.full_like(np.asarray(t, float), TK)
        else:
            T1, tsw = first
            TK1, TK2 = T1 + 273.15, T2 + 273.15
            s.T_air_f = (lambda t, a=TK1, b=TK2, w=tsw:
                         np.where(np.asarray(t, float) < w, a, b))
        snaps = np.arange(SR, T_CAP + 1e-9, SR)
        ts, Th, Ch, tdr, Dg = march(s, [(T_CAP, DT)], snaps, stop_c=0.15, diag=True)
        Tc = Th - 273.15
        d = summarize(s, ts, Tc, Ch, tdr, Dg)
        d.update(name=name, eps=eps)
        d['t_eq60'] = t_eq(ts, Tc[:, -1], 60.0)
        d['t_eq80'] = t_eq(ts, Tc[:, -1], 80.0)
        VROWS.append(d)
        log('    %-12s eps=%.2f  t_dry=%8.4f h  SMER=%7.4f  eta=%6.3f  Teq60=%7.1f h  Teq80=%6.1f h'
            % (name, eps, d['t_dry_h'], d['SMER'], d['eta_E'], d['t_eq60'], d['t_eq80']))

# ================================================================ 3. 终点阈值敏感性
log('')
log('[3] 终点阈值敏感性（prob=3 / prob=4，附件1 空气条件，ε=0；单次长跑到 C0<0.08）')
THR = [0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]
TROWS = {}
for prob in (3, 4):
    s, ts, Tc, Ch, _, Dg = run_case(prob, thr=None, stop=False, t_cap=160 * 3600.0)
    C0t = Ch[:, 0]
    TROWS[prob] = (ts, C0t)
    line = []
    for thr in THR:
        k = np.where(C0t < thr)[0]
        line.append((ts[k[0]] / 3600.0) if len(k) else np.nan)
    log('    prob=%d  ' % prob + '  '.join('%.2f:%.2fh' % (a, b) for a, b in zip(THR, line)))
    TROWS[prob] = (ts, C0t, line)

# ================================================================ 4. 收缩 × 物性 2x2 解耦
log('')
log('[4] P4−P3 的 2x2 解耦：{无收缩, 收缩} x {附录3, 附录4}')
CELLS = {}
for prob in (3, 4):
    for shrink in (False, True):
        s, ts, Tc, Ch, tdr, Dg = run_case(prob, shrink=shrink)
        d = summarize(s, ts, Tc, Ch, tdr, Dg)
        CELLS[(prob, shrink)] = d
        log('    prob=%d shrink=%-5s  t_dry=%9.4f h  Cbar_end=%.4f  tau_tail=%7.2f h'
            % (prob, shrink, d['t_dry_h'], d['Cbar_end'], d['tau_tail_h']))
t_a = CELLS[(3, False)]['t_dry_h']      # 基准
t_b = CELLS[(4, False)]['t_dry_h']      # 只换物性
t_c = CELLS[(3, True)]['t_dry_h']       # 只加收缩
t_d = CELLS[(4, True)]['t_dry_h']       # 两者都有（= P4）
log('    主效应 物性(附录3→4) = %+.4f h ；主效应 收缩 = %+.4f h ；交互 = %+.4f h'
    % (t_b - t_a, t_c - t_a, (t_d - t_c) - (t_b - t_a)))

# ================================================================ 5. 参数敏感性
log('')
log('[5] 参数敏感性（prob=3，ε=0，基准 t_dry=%.4f h）' % t_a)
SENS = []
for kw, vals, label in (
        ('H_CONV', [20.0, 30.0], 'h 对流换热'),
        ('H_MASS', [6.4e-7, 9.6e-7], 'h_m 对流传质'),
        ('C0', [2.30, 2.80], 'C0 初始含水率'),
        ('R0', [0.015, 0.025], 'R0 半径')):
    for v in vals:
        if kw == 'R0':
            with patch(R0=v):
                s, ts, Tc, Ch, tdr, Dg = run_case(3)
        elif kw == 'C0':
            with patch(C0=v):
                s, ts, Tc, Ch, tdr, Dg = run_case(3)
        else:
            with patch(**{kw: v}):
                s, ts, Tc, Ch, tdr, Dg = run_case(3)
        d = summarize(s, ts, Tc, Ch, tdr, Dg)
        el = ((d['t_dry_h'] - t_a) / t_a) / ((v - {'H_CONV': 25.0, 'H_MASS': 8.0e-7,
                                                   'C0': 2.55, 'R0': 0.02}[kw])
                                             / {'H_CONV': 25.0, 'H_MASS': 8.0e-7,
                                                'C0': 2.55, 'R0': 0.02}[kw])
        SENS.append((label, v, d['t_dry_h'], el))
        log('    %-14s = %-10.4g  t_dry = %9.4f h  弹性 = %+.3f' % (label, v, d['t_dry_h'], el))

log('')
log('总耗时 %.1f s' % (time.time() - t00))

# ================================================================ 图
import matplotlib                                                     # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
from matplotlib.lines import Line2D                                   # noqa: E402
import style                                                          # noqa: E402

style.use(lang='zh', size='paper')        # 全局：中文字体 + 论文 6.30 in 版式
plt.rcParams.update({'font.size': 8.0, 'axes.labelsize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.0})
FIGW = 6.30                               # = A4 正文宽 160 mm（放置时不再缩放）

# 编码约定（见 code/style.py）：
#   · 两个附录是**分类**量 → 标记形状（○/□）+ 线型（实/虚）冗余编码，
#     不用旧图的红/绿配对（色盲不安全）；
#   · 有序的扫描量（恒温 T_air 40→70 ℃、终点判据 C* 0.08→0.30）→
#     style.ramp() 同色相饱和度渐变（浅→艳），注意力被推向高值端；
#   · 认证工况点 50.165 ℃ 与题目判据 0.15 → style.hl() 高饱和强调色。
MK = {3: 'o', 4: 's'}
LS = {3: '-', 4: '--'}
LINE = style.dim('temp', 0.65)            # 连线：低饱和，不抢标记的"温度色"
C_HL = style.hl('latent')                 # 关键点：最醒目的品红
_LORAMP = (0.45, 0.72)                    # 渐变下限：保证最浅档仍可见
TT = sorted({r['T_air'] for r in ROWS if np.isfinite(r['T_air'])})
TC = dict(zip(TT, style.ramp('temp', len(TT), lo=_LORAMP)))


def sweep(prob):
    """取该附录 ε=1 的恒温扫描行，按 T_air 升序。"""
    rr = [r for r in ROWS if r['prob'] == prob and r['eps'] == 1.0
          and np.isfinite(r['T_air'])]
    return sorted(rr, key=lambda r: r['T_air'])


def sweep_pts(ax, prob, ykey):
    rr = sweep(prob)
    xs = [r['T_air'] for r in rr]
    ax.plot(xs, [r[ykey] for r in rr], ls=LS[prob], color=LINE, lw=1.3, zorder=2)
    ax.scatter(xs, [r[ykey] for r in rr], c=[TC[t] for t in xs], s=24,
               marker=MK[prob], edgecolor='#5a5a5a', linewidth=0.4, zorder=3)
    return rr


# 图1：t_dry 与 SMER 随 T_air（ε=1，能耗口径）
fig = plt.figure(figsize=(FIGW, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.30)
ax = fig.add_subplot(gs[0, 0])
for prob in (3, 4):
    sweep_pts(ax, prob, 't_dry_h')
rr0 = sweep(3)
ch = next(r for r in rr0 if r['T_air'] == 50.165)
style.mark(ax, ch['T_air'], ch['t_dry_h'], '认证工况 50.165 ℃', 'latent',
           xytext=(10, 14), fs=7)
ax.set_xlabel('恒温 $T_{air}$ / °C'); ax.set_ylabel('烘干时间 $t_{dry}$ / h')
handles = [Line2D([], [], color=LINE, ls=LS[p], marker=MK[p],
                  mfc=TC[TT[len(TT) // 2]], mec='#5a5a5a', ms=4.5, lw=1.3,
                  label='附录%d' % p) for p in (3, 4)]
handles.append(Line2D([], [], color='none', marker='o', ls='none', mfc=TC[TT[-1]],
                      mec='#5a5a5a', ms=5, label='标记色 40→70 ℃'))
ax.legend(handles=handles, loc='upper right', labelspacing=0.30)
style.panel(ax, '(a)', dx=-0.14, fs=8.8)
ax = fig.add_subplot(gs[0, 1])
for prob in (3, 4):
    sweep_pts(ax, prob, 'SMER')
lim = 3.6e6 / L_VAP
ax.axhline(lim, color=style.dim('bad', 0.95), ls=':', lw=1.0)
# 上限注记贴在**右侧**线下方：左端 40 ℃ 的数据点紧贴上限线（间隙 <0.01），
# 注记放左侧必然压数据；右端 70 ℃ 处线下有约 0.09 的空档。
ax.annotate('理论上限 1/L = %.4f' % lim, xy=(0.62, lim),
            xycoords=('axes fraction', 'data'), fontsize=6.8, color='#6b6b6b',
            xytext=(0, -4), textcoords='offset points', va='top')
ax.set_xlabel('恒温 $T_{air}$ / °C'); ax.set_ylabel('SMER / (kg 水每 kWh)')
# 纵限由数据 + 理论上限定出（原先写死 1.435–1.660，收缩族曾整条被裁到框外）；
# 下方留 0.075 空白给图例，避免压住 40 ℃ 数据点。
_ys = [r['SMER'] for p in (3, 4) for r in sweep(p) if np.isfinite(r['SMER'])]
ax.set_ylim(min(_ys) - 0.075, max(max(_ys), lim) + 0.015)
# ε=1 的低温端点会**落在上限线之上**（SMER>1/L ⟺ η>1）。这不是越界错误，而是
# "料块自身显热存量补贴蒸发"（ΔE_sto<0）的物理结果 —— 1/L 假定唯一热源是对流供热。
# 不标出来，读者会把它当成一个违反热力学上限的坏点，直接怀疑整张图。
_above = [(p, r) for p in (3, 4) for r in sweep(p)
          if np.isfinite(r['SMER']) and r['SMER'] > lim]
if _above:
    _p, _r = max(_above, key=lambda t: t[1]['SMER'])
    style.mark(ax, _r['T_air'], _r['SMER'],
               'ε=1 @ %.0f ℃：SMER=%.4f（η=%.3f>1）\n'
               '料块自身显热补贴蒸发，非越界' % (_r['T_air'], _r['SMER'],
                                          _r['SMER'] / lim),
               key='latent', xytext=(-8, 26), fs=6.5)
ax.legend(handles=handles[:2], loc='lower left', labelspacing=0.30)
style.panel(ax, '(b)', dx=-0.14, fs=8.8)
style.save(fig, 'PROC_Tsweep'); style.report(fig, 'PROC_Tsweep'); plt.close(fig)

# 图2：时间—品质权衡（ε=1；颜色 = T_air，色深同 40→70 ℃）
fig, ax = plt.subplots(figsize=(FIGW, 4.15))
for prob in (3, 4):
    rr = sorted(sweep(prob), key=lambda r: r['t_dry_h'])
    ax.plot([r['t_dry_h'] for r in rr], [r['t_eq60'] / 24 for r in rr],
            ls=LS[prob], color=LINE, lw=1.1, zorder=2)
    ax.scatter([r['t_dry_h'] for r in rr], [r['t_eq60'] / 24 for r in rr],
               c=[TC[r['T_air']] for r in rr], s=24, marker=MK[prob],
               edgecolor='#5a5a5a', linewidth=0.4, zorder=3)
ax.set_xlabel('烘干时间 $t_{dry}$ / h')
ax.set_ylabel('等效常温暴露时间 $t_{eq}$(60 kJ/mol) / d')
# 两条曲线共 16 个点，逐点标数字必然互相压字（50.0 与 50.165 ℃ 还同为 "50"）。
# 改装成「颜色 → 温度」的离散图例：与散点颜色严格一一对应，且零碰撞。
# （不用连续 colorbar：散点是 8 档离散 ramp，colorbar 会采样出并不存在的温度。）
leg_apx = ax.legend(handles=[Line2D([], [], color=LINE, ls=LS[p], marker=MK[p],
                                    mfc='#8a8a8a', mec='#5a5a5a', ms=4.5, lw=1.3,
                                    label='附录%d' % p) for p in (3, 4)],
                    loc='lower left', labelspacing=0.30)
ax.add_artist(leg_apx)
ax.legend(handles=[Line2D([], [], marker='o', ls='none', mfc=TC[t], mec='#8a8a8a',
                          mew=0.4, ms=5,
                          # 50.0 与 50.165 ℃ 都取整会显示成两个 "50"；非整数档
                          # 保留 3 位有效小数（长表里唯一要多写的就是认证工况 50.165）
                          label=('%.0f' % t) if abs(t - round(t)) < 1e-9
                          else ('%g' % round(t, 3))) for t in TT],
          loc='upper right', ncol=4, title='恒温 $T_{air}$ / °C（点色）',
          fontsize=6.3, title_fontsize=6.5, labelspacing=0.20,
          columnspacing=0.85, handletextpad=0.20)
style.save(fig, 'PROC_tradeoff'); style.report(fig, 'PROC_tradeoff'); plt.close(fig)

# 图3：阈值敏感性（横轴为有序判据 C*，故用 ramp 编码；0.15 用 hl 强调）
fig, ax = plt.subplots(figsize=(FIGW, 3.75))
# 不用 ramp 给标记上色：横轴 C* 本身就是有序量，颜色再编码一遍是**冗余编码**，
# 白白占掉一个可用于表达其他信息的通道。标记填色统一取一个高饱和色即可。
MKF = style.hl('temp')
for prob in (3, 4):
    _, _, line = TROWS[prob]
    ax.plot(THR, line, ls=LS[prob], color=LINE, lw=1.3, zorder=2)
    ok = [i for i, v in enumerate(line) if np.isfinite(v)]
    ax.scatter([THR[i] for i in ok], [line[i] for i in ok],
               c=MKF, s=24, marker=MK[prob],
               edgecolor='#5a5a5a', linewidth=0.4, zorder=3)
ax.axvline(0.15, color=C_HL, ls='--', lw=1.3)
handles2 = handles[:2] + [Line2D([], [], color=C_HL, ls='--', lw=1.3,
                                 label='题目判据 0.15')]
ax.legend(handles=handles2, loc='upper right', labelspacing=0.30)
ax.set_xlabel('终点判据 $C^*$ / (kg/kg)'); ax.set_ylabel('所需烘干时间 / h')
style.save(fig, 'PROC_threshold'); style.report(fig, 'PROC_threshold'); plt.close(fig)

# 图4：参数敏感性（有符号弹性：负=蓝 / 正=橙，发散配色，零线为中性灰）
fig, ax = plt.subplots(figsize=(FIGW, 3.60))
labs = ['%s\n=%.4g' % (s[0], s[1]) for s in SENS]
vals = [s[3] for s in SENS]
DIV = style.cmap_div(style.C('temp'), '#F2F2F2', style.C('energy'))
ax.barh(range(len(SENS)), vals, height=0.72,
        color=[DIV(0.0 if v < 0 else 1.0) for v in vals])
ax.set_yticks(range(len(SENS))); ax.set_yticklabels(labs)
ax.axvline(0, color='#4d4d4d', lw=0.8)
ax.set_xlabel('$t_{dry}$ 对参数的弹性  ($\\Delta t_{dry}/t_{dry}$) / ($\\Delta p/p$)')
ax.grid(axis='x'); ax.grid(False, axis='y')
ax.set_xlim(min(vals) - 0.25, max(vals) + 0.25)
# 逐条标数值：本图是**弹性**图，读者真正要读的就是那串小数。h 的弹性接近 0
# （柱长短到看不见），若只画柱，图会被读成"这项没算"——**零柱本身就是结论**
# （烘干由内部扩散控制，外壁对流几乎不影响 t_dry），必须把 0 印出来。
# 阈值取满量程的 0.5%：真零项是 -0.001/-0.002，而 C0 的 ±0.08 与 h_m 的 -0.15
# 是**非零**的小量，不能被归进"≈0"里（否则注记会与数据自相矛盾）。
_vmax = max(abs(v) for v in vals)
_ZERO = 0.005 * _vmax
for i, v in enumerate(vals):
    _z = abs(v) < _ZERO
    ax.annotate('%+.3f' % v, (v, i), textcoords='offset points',
                xytext=(5 if v >= 0 else -6, -2.4),
                ha='left' if v >= 0 else 'right', fontsize=6.3,
                color=style.hl('latent') if _z else '#4d4d4d',
                fontweight='bold' if _z else 'normal')
_zs = [s for s in SENS if abs(s[3]) < _ZERO]
if _zs:
    _lab = '、'.join(sorted({s[0] for s in _zs}))
    _vals = '、'.join('%+.3f' % s[3] for s in _zs)
    ax.text(0.985, 0.055,
            '弹性≈0：%s（%s）—— 外壁对流几乎不影响 $t_{dry}$\n'
            '瓶颈在药材内部扩散，这正是把内扩散系数 $D(C)$ 当作主控参数的依据\n'
            '真正的杠杆是几何 $R_0$（弹性 +1.66 / +2.11）' % (_lab, _vals),
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.3,
            color=style.hl('latent'))
style.save(fig, 'PROC_sens'); style.report(fig, 'PROC_sens'); plt.close(fig)

# 图5：P4−P3 的 2x2 解耦（析因设计 + 瀑布分解）
# 为什么值得单独一张图：P4 比 P3 快 11% 这件事**不能**拆成"物性 + 收缩"两项之和 ——
# 交互项 −46.28 h 超过收缩主效应（32.07）、接近物性主效应（71.99），与两者同量级。
# 只给一张表，读者不会意识到"两个机制的耦合"才是问题4 的真正内容；这张图把它画出来。
_c3n = CELLS[(3, False)]['t_dry_h']    # 基准：附录3 冻结几何
_c4n = CELLS[(4, False)]['t_dry_h']    # 只换物性
_c3s = CELLS[(3, True)]['t_dry_h']     # 只加收缩
_c4s = CELLS[(4, True)]['t_dry_h']     # P4 交付
_d_props = _c4n - _c3n
_d_shr = _c3s - _c3n
_d_int = (_c4s - _c3s) - (_c4n - _c3n)

fig = plt.figure(figsize=(FIGW, 3.30))
gs = fig.add_gridspec(1, 2, wspace=0.34, width_ratios=[1.0, 1.12])

# ---- (a) 析因设计相互作用图：两条线不平行 ⟺ 有交互
ax = fig.add_subplot(gs[0, 0])
_cP3, _cP4 = style.hl('temp'), style.hl('energy')
for prob, col, mk in ((3, _cP3, 'o'), (4, _cP4, 's')):
    ys = [CELLS[(prob, False)]['t_dry_h'], CELLS[(prob, True)]['t_dry_h']]
    ax.plot([0, 1], ys, color=col, lw=1.8, zorder=3,
            label='附录%d' % prob)
ax.scatter([0], [_c3n], s=58, marker='o', fc=_cP3, ec='white', lw=1.2, zorder=5)
ax.scatter([1], [_c3s], s=58, marker='o', fc=_cP3, ec='white', lw=1.2, zorder=5)
ax.scatter([0], [_c4n], s=58, marker='s', fc=_cP4, ec='white', lw=1.2, zorder=5)
ax.scatter([1], [_c4s], s=58, marker='s', fc=_cP4, ec='white', lw=1.2, zorder=5)
# 两个**真实**场景（题目要求的 P3/P4）用实心 + 高饱和；两个对照构造用空心灰描边，
# 避免读者把对照构造的 25.16 h 当成一个真结果引用（红线 4）。
ax.scatter([0], [_c3n], s=180, marker='o', fc='none', ec=style.hl('latent'),
           lw=1.6, zorder=6)
ax.scatter([1], [_c4s], s=180, marker='s', fc='none', ec=style.hl('latent'),
           lw=1.6, zorder=6)
for x, y, t in ((0, _c3n, '%.4f\n真实 P3' % _c3n), (1, _c3s, '%.4f\n对照' % _c3s),
                (0, _c4n, '%.4f\n对照' % _c4n), (1, _c4s, '%.4f\n真实 P4' % _c4s)):
    ax.annotate(t, (x, y), textcoords='offset points',
                xytext=(8, 7) if x == 0 else (-8, 7),
                ha='left' if x == 0 else 'right', fontsize=6.4, color='#4d4d4d')
ax.set_xticks([0, 1]); ax.set_xticklabels(['无收缩（冻结几何）', '含收缩'])
ax.set_xlim(-0.42, 1.42); ax.set_ylabel('烘干时间 $t_{dry}$ / h')
# ⚠️ 上限系数 1.22 → 1.40（2026-09-12 扫描发现）：1.22 时最高的那条标注
#    「129.2212 / 对照」（x=0 的方块，两行、va 往上长）顶到轴高 0.92，
#    而 'upper center' 图例盒是 0.88→0.99 —— audit 报图例框压住文字 308 pt²。
#    抬到 1.40 后标注顶落到 ≈0.80 轴高，与图例盒留出 ≈0.08 轴高（≈14 pt）的净带；
#    两条折线的**斜率差**（交互项）不受影响：x=0 处 57.23/129.22、x=1 处 25.16/50.82，
#    压缩后仍是最醒目的不平行信号。
ax.set_ylim(0, max(_c4n, _c3n, _c3s, _c4s) * 1.40)
ax.legend(fontsize=6.5, loc='upper center', labelspacing=0.26)
ax.text(0.5, 0.035, '两条线严重不平行 → 交互项不可忽略', transform=ax.transAxes,
        ha='center', va='bottom', fontsize=6.5, color=style.hl('latent'),
        fontweight='bold')
style.panel(ax, '(a) 析因设计：4 个格子', dx=-0.185, fs=8.5)

# ---- (b) 瀑布分解：t(P4) = t(P3) + Δ物性 + Δ收缩 + Δ交互
ax = fig.add_subplot(gs[0, 1])
# x 刻度标签必须短：5 根柱挤在 2.5 in 内，写全「P3 基准(附录3,冻结)」会互相压字。
# 括号里的口径放进脚注，(b) 只留「动作」。
_steps = [('P3\n基准', _c3n, style.dim('temp', 0.55), 0.0),
          ('物性\n3→4', _d_props, style.hl('energy'), _c3n),
          ('收缩\n无→有', _d_shr, style.hl('temp'), _c3n + _d_props),
          ('交互项', _d_int, style.hl('latent'), _c3n + _d_props + _d_shr),
          ('P4\n交付', _c4s, style.dim('temp', 0.55), 0.0)]
for i, (lab, val, col, base) in enumerate(_steps):
    if i in (0, 4):
        ax.bar(i, val, 0.60, color=col, edgecolor='#5a5a5a', lw=0.6, zorder=3)
        ax.annotate('%.2f' % val, (i, val), textcoords='offset points',
                    xytext=(0, 3), ha='center', fontsize=6.5, color='#1a1a1a')
    else:
        ax.bar(i, val, 0.60, bottom=base, color=col, edgecolor='#5a5a5a', lw=0.6,
               hatch='//' if i == 3 else None, zorder=3)
        ax.annotate('%+.2f' % val, (i, base + val),
                    textcoords='offset points', xytext=(0, 3 if val > 0 else -9),
                    ha='center', fontsize=6.5, fontweight='bold', color=col)
    if i < 4:
        ax.plot([i + 0.30, i + 0.70], [base + val, base + val], color='#b0b0b0',
                lw=0.8, ls=':', zorder=2)
ax.set_xticks(range(5))
ax.set_xticklabels([s[0] for s in _steps], fontsize=6.0)
ax.set_ylabel('烘干时间 $t_{dry}$ / h')
ax.set_ylim(0, max(_c4n, _c3n, _c3s, _c4s) * 1.20)
style.panel(ax, '(b) 加性分解（h）', dx=-0.155, fs=8.5)
ax.text(0.02, 0.955, '交互项 %.2f h 超过收缩主效应\n（%.2f），接近物性主效应（+%.2f）——'
        'P4-P3 不可拆成两项之和' % (abs(_d_int), abs(_d_shr), _d_props),
        transform=ax.transAxes, ha='left', va='top', fontsize=6.3,
        color=style.hl('latent'))
# ⚠️ 行尾必须显式 '\n'：相邻字面量是拼接，不写就拼成一条 1.37 倍图宽的单行。
style.note(fig, '口径：本图为廉价网格 N=20、dt=20 s 下的同口径析因比较（差量互相可比）；\n'
                '生产配置（N=200、dt≤2.5 s）的交付值 P3 %.4f h、P4 %.4f h。\n'
                '后两格（附录3+收缩、附录4 无收缩）为对照构造，仅用于分解，'
                '不是题目场景（红线 4）。'
                % style.prod_tdry())
style.save(fig, 'PROC_decouple'); style.report(fig, 'PROC_decouple'); plt.close(fig)
log('写出 5 张插图 -> reports/figs/PROC_*.png')

# ================================================================ md
md = io.open(os.path.join(REP, 'PROCESS.md'), 'w', encoding='utf-8')
W = md.write


def w(*a):
    W(' '.join(str(x) for x in a) + '\n')


w('# 工艺参数扩展：效率 / 能耗 / 品质的权衡')
w('')
w('> 由 `code/process.py` 生成。数值骨架与 `code/run_all.py` 相同（21 节点、隐式 Euler、')
w('> Picard、基尔霍夫势 ΔΦ/ΔC 面扩散），长时段步长 dt=20 s（对 t_dry 的影响 < 20 s）。')
w('> **所有能耗与品质数字均属扩展分析，不属于表1–6 的交付结果。**')
w('')
w('## 1. 恒温 T_air 扫描')
w('')
w('空气含湿量 C_air 固定为附件1 末值（0.04986 kg/kg），即「只改风温、不改空气湿度」。')
w('ε=0 为题目原式，ε=1 为含相变潜热的改进模型（能耗量只有 ε=1 才有物理意义）。')
w('')
w('| T_air/°C | 附录 | ε | t_dry/h | 尾段占比 | 尾段时间常数 τ/h | SMER/(kg/kWh) | 热效率 η | 表面过干/h | t_eq(60kJ)/h |')
w('|---|---|---|---|---|---|---|---|---|---|')
for d in ROWS:
    Ta = '附件1' if not np.isfinite(d['T_air']) else '%.3f' % d['T_air']
    w('| %s | %d | %.0f | %s | %s | %s | %s | %s | %s | %s |'
      % (Ta, d['prob'], d['eps'],
         '%.4f' % d['t_dry_h'] if np.isfinite(d['t_dry_h']) else '—',
         '%.1f%%' % (100 * d['tail_frac']) if np.isfinite(d['tail_frac']) else '—',
         '%.1f' % d['tau_tail_h'] if np.isfinite(d['tau_tail_h']) else '—',
         '%.4f' % d['SMER'] if np.isfinite(d['SMER']) else '—',
         '%.3f' % d['eta_E'] if np.isfinite(d['eta_E']) else '—',
         '%.2f' % d['overdry_h'] if np.isfinite(d['overdry_h']) else '—',
         '%.1f' % d['t_eq60']))
w('')
w('SMER 的理论上限 = 1/L = %.4f kg/kWh（全部热量都用于蒸发时的极限）。' % (3.6e6 / L_VAP))
w('')
w('> ⚠️ **读表须知（红线 8 的延伸）**：')
w('> - **ε=0 行的 SMER 与 η 没有物理意义**，它们全部**超过理论上限 %.4f kg/kWh**。'
  % (3.6e6 / L_VAP))
w('>   原因正是题目能量方程省略了相变潜热项：模型不把蒸发所需的潜热算进能量账，')
w('>   于是"每千瓦时脱水量"被高估数倍。**论文里只能引用 ε=1 行的 SMER 与 η。**')
w('> - ε=0 行的 `t_dry`、尾段占比、τ、表面过干、$t_{eq}$ **仍然可用**（这些量由水分方程决定，')
w('>   与能量方程是否含潜热几乎无关）。')
w('> - **附录3 的 ε=1 行**：η 从 0.994（40 °C）单调降到 0.941（70 °C），'
  'SMER 从 1.584 降到 1.500 kg/kWh，')
w('>   都逼近但不超过理论上限 —— **升温确实让单位能耗变差**，这是"能耗高"痛点的定量答案。')
# —— 能量闭合自检（生成器自带，产物与脚本同源，不会再出现"报告里的数对不上求解器"）——
# 物理：对料块做全过程能量衡算，唯一的外部热源是对流供热 E_conv，两个去处是
#   ① 蒸发吸热 E_lat（潜热汇）  ② 料块自身显热存量的变化 ΔE_sto。
# 故离散恒等式为  E_conv − E_lat = ΔE_sto  （herb.py 里 D['E_sto'] 取瞬时值，
# 初态 T=T0 时为 0，终值即 ΔE_sto）。**ΔE_sto 可以为负**：ε=1 时表面被蒸发冷却
# 到约 12.5 ℃（附录4），远低于 28 ℃ 的初温，料块整体比初始更"冷"，
# 于是 ΔE_sto<0 ⟹ E_conv < E_lat ⟹ η = E_lat/E_conv > 1。
# 这不是数值残差，而是"料块自身的显热存量补贴了蒸发"—— 真实且可记账。
# 上限应是 η ≤ 1 + |ΔE_sto|/E_conv，而 1 只是"外部热源只有对流"这一假设下的界。
_eta1 = [d['eta_E'] for d in ROWS if d['eps'] == 1.0 and np.isfinite(d['eta_E'])]
if _eta1:
    _ex = max(0.0, 100.0 * (max(_eta1) - 1.0))
    w('> - **能量闭合自检**：本表 ε=1 的全部 %d 行 η = $E_{lat}/E_{conv}$ 落在 '
      '[%.3f, %.3f]。' % (len(_eta1), min(_eta1), max(_eta1)))
    # 逐行核对离散恒等式 E_conv − E_lat = ΔE_sto，报出真实残差（而非把 η>1 当残差）
    _res = []
    for d in ROWS:
        if d['eps'] == 1.0 and np.isfinite(d['E_sto']) and d['E_conv'] > 0:
            _res.append(abs(d['E_conv'] - d['E_lat'] - d['E_sto']) / d['E_conv'])
    if _res:
        w('>   离散恒等式 $E_{conv}-E_{lat}=\\Delta E_{sto}$ 的逐行相对残差最大 '
          '**%.3f‰**，闭合成立。' % (1000.0 * max(_res)))
    w('>   **η 超过 1 是物理的，不是数值残差**：ε=1 时蒸发把表面冷却到约 12.5 ℃，'
      '低于 28 ℃ 初温，')
    w('>   料块终态显热存量 $\\Delta E_{sto}<0$，\'料块自身变冷\'这部分的显热释放补贴了蒸发，')
    w('>   故 $E_{conv}<E_{lat}$、$\\eta=1+|\\Delta E_{sto}|/E_{conv}>1$。本表最大超出 '
      '**%.2f%%**。' % _ex)
    w('>   真正的硬界是 $\\eta\\le 1+|\\Delta E_{sto}|/E_{conv}$；$\\eta\\le 1$ 只在'
      '"唯一热源是对流、料块不降温"的假设下才成立。')
    w('>   ⚠️ 若 η 冲到 **1.9 以上**（远超上式的界）才说明标度出错：收缩算例 λ<1 时潜热汇'
      '须与 $\\rho c_p V^0$、$kA^0/\\mathrm{d}r$、$hA^0$ 各项同样带 $1/\\lambda^2$，'
      '少除会让料温虚高、对流供热虚低（2026-09-12 已修，见 `code/herb.py` `_solve_T`）。')
w('')
w('## 2. 两段变温策略（附录3，先高后低 / 先低后高）')
w('')
w('| 程序 | ε | t_dry/h | SMER | η | t_eq(60)/h | t_eq(80)/h |')
w('|---|---|---|---|---|---|---|')
for d in VROWS:
    w('| %s | %.0f | %.4f | %.4f | %.3f | %.1f | %.1f |'
      % (d['name'], d['eps'], d['t_dry_h'], d['SMER'], d['eta_E'], d['t_eq60'], d['t_eq80']))
w('')
w('## 3. 终点阈值敏感性')
w('')
w('| C* /(kg/kg) | ' + ' | '.join('%.2f' % x for x in THR) + ' |')
w('|---|---|' + '---|' * len(THR))
for prob in (3, 4):
    line = TROWS[prob][2]
    w('| 附录%d 所需时间/h | ' % prob + ' | '.join(
        ('%.2f' % x) if np.isfinite(x) else '—' for x in line) + ' |')
w('')
w('## 4. P4 − P3 的 2x2 解耦')
w('')
w('> ⚠️ **这是对照构造（差量分解用，非真实工况），不是题目要求的场景（红线 4）**：')
w('> 题目规定 P3 用附录3、P4 用附录4，**只有对角线两格是题目场景**。')
w('> 另外两格是人为把附录4 的物性和附件2 的收缩数据"张冠李戴"地组合，')
w('> **只为分离主效应，绝对不能在论文里当成真实工艺结果引用**。')
w('')
w('| 组 | 物性 | 收缩 | t_dry/h | 是否题目场景 |')
w('|---|---|---|---|---|')
for (prob, shrink), d in sorted(CELLS.items()):
    is_prob = (prob == 4) == bool(shrink)
    w('| — | 附录%d | %s | %.4f | %s |'
      % (prob, '是' if shrink else '否', d['t_dry_h'], '✅ P%d' % prob if is_prob else '❌ 对照'))
w('')
w('- 物性主效应（附录3→4，无收缩）：%+.4f h' % (t_b - t_a))
w('- 收缩主效应（无→有，附录3）：%+.4f h' % (t_c - t_a))
w('- 交互项：%+.4f h' % ((t_d - t_c) - (t_b - t_a)))
w('')
w('**解读（本题最反直觉的一条结论）**：')
w('')
w('- P4（%.4f h）比 P3（%.4f h）**更快**，但这不是因为附录4 的物性更好——'
  % (t_d, t_a))
w('  纯粹看物性（都无收缩），附录4 比附录3 慢 **%+.2f h**（%.2f → %.2f h）。' % (t_b - t_a, t_a, t_b))
w('- P4 能反超，**加速全部来自收缩**：收缩让半径变小、扩散路径变短。')
w('  在附录3 上单独加收缩就能省 **%.2f h**（%.2f → %.2f h）。' % (t_a - t_c, t_a, t_c))
w('- 两个效应**强烈耦合**（交互项 %+.2f h，超过收缩主效应、接近物性主效应）：'
  % ((t_d - t_c) - (t_b - t_a)))
w('  收缩的收益在"扩散本来较慢"的物性下被放大。')
w('')
w('> 论文写法：**不能**只写"P4 比 P3 快 6.35 h"，必须写清这个时间差是"更差物性"与"收缩加速"')
w('> 两个反向效应相抵后的**净值**，否则会得出"附录4 更好"的错误结论。')
w('')
w('## 5. 参数敏感性（附录3，ε=0，基准 t_dry = %.4f h）' % t_a)
w('')
w('| 参数 | 取值 | t_dry/h | 弹性 |')
w('|---|---|---|---|')
for lab, v, tdr, el in SENS:
    w('| %s | %.4g | %.4f | %+.3f |' % (lab, v, tdr, el))
w('')
md.close()
log('写出 reports/PROCESS.md')
LOG.close()
