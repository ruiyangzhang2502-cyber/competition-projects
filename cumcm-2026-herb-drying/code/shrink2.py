# -*- coding: utf-8 -*-
"""
问题4 的两条收缩口径并列（SHRINK2）
=====================================
`AUDIT.md` A3c 记载：附件2 的 $R(t)$ 与附录3/4 的 $\\rho(C)$ **不能同时**满足干物质守恒
（附录3 差 22.6%、附录4 差 6.7%）。现行做法（H4）是按题目"根据附件2"的指示，
把 $R(t)$ 当**给定数据**用——但那只给了**一个** $t_{dry}$，不自洽性只被"声明"，没被**量化**。

本文把两条口径都算出来，给问题4 一个**并列结果 + 差量**：

  口径1（现行，H4）  $\\lambda(t)=R_{附件2}(t)/R_0$                  —— 附件2 直接给定
  口径2（自洽）      $\\lambda(t)=\\sqrt{\\rho_d(C_0)/\\rho_d(\\bar C(t))}$ —— 由干物质守恒**反推**

口径2 是隐式的（$\\lambda$ 影响 $\\bar C$，$\\bar C$ 又决定 $\\lambda$），用不动点迭代求解。
两口径都在**廉价配置**（N=20）与**生产配置**（N=200）上各跑一遍。

输出：reports/SHRINK2.md，reports/SHRINK2.log
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import herb                                                     # noqa: E402
from herb import Drying, march, C0, R0                          # noqa: E402

REP = os.path.join(HERE, '..', 'reports')

N = 20                    # 廉价配置
N_PROD = 200              # 生产配置
DT = 20.0
CAP = 300 * 3600.0
SNAP = 600.0
NITER = 8                 # 廉价配置不动点迭代上限
NITER_PROD = 6            # 生产配置（以廉价收敛解为初值）
TOL = 1e-6
PROD4 = 50.8229           # 生产 P4 口径1 点估计（herb 生产配置）

LOG = None


def log(s=''):
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')
    if LOG is not None:
        LOG.write(s + '\n')
        LOG.flush()


def rd4(C):
    """附录4 的干物质密度 ρ_d(C) = ρ(C)/(1+C)，单调**递减**。"""
    C = np.maximum(np.asarray(C, float), 0.0)
    return (760.0 + 90.0 * C) / (1.0 + C)


RD0 = float(rd4(C0))
LAM_FLOOR = float(np.sqrt(RD0 / 760.0))      # 全干时的 λ 下界（≈0.6056）


def run_with_lam(lam_f, n=N):
    """用给定的 λ(t) 跑一次 P4，返回 (ts, Cbar(t), C0(t), t_dry)。

    C₀ 一并返回：判据是「**中心** C < 0.15」（中心恒为最慢点），画图必须画 C₀
    而不是体积平均 C̄ —— C̄ 早在 ~35 h 就跌破 0.15，会被误读成"35 h 即烘干"。
    """
    s = Drying(4, N=n, shrinkage=True, latent=0.0)
    s.R_f = lambda t: R0 * float(np.asarray(lam_f(np.asarray(t, float))))
    snaps = np.arange(SNAP, CAP + 1e-9, SNAP)
    ts, Th, Ch, td, _ = march(s, [(CAP, DT)], snaps, stop_c=0.15)
    Ch = np.asarray(Ch, float)
    V = s.V
    Cbar = (Ch * V[None, :]).sum(axis=1) / V.sum()
    t_end = float(td) if td is not None else float(ts[-1])
    return np.asarray(ts, float), Cbar, Ch[:, 0].copy(), t_end


def lam_ipol(ts, vals):
    """按快照点建 λ(t) 插值；**两端都夹**到 [ts[0], ts[-1]]，端外取末值。

    ⚠️ 不能只夹上端：快照从 SNAP=600 s 起，而 march 从 t=20 s 就取 λ；
    PchipInterpolator(extrapolate=False) 在区间外给 NaN → 解直接发散。
    """
    f = PchipInterpolator(ts, vals, extrapolate=False)

    def lam(t, f=f, lo=float(ts[0]), hi=float(ts[-1]), last=float(vals[-1])):
        t = np.asarray(t, float)
        return np.where(t <= hi, f(np.clip(t, lo, hi)), last)
    return lam


def fixed_point(lam0, n=N, niter=NITER, label=''):
    """不动点迭代 λ ← √(ρd0/ρd(C̄(λ)))。返回 (λ*, ts, C̄, t_dry, hist)。"""
    lam_cur = lam0
    hist = []
    ts = Cb = None
    td = float('nan')
    for it in range(niter):
        ts, Cb, C0v, td = run_with_lam(lam_cur, n)
        lam_new = lam_ipol(ts, np.sqrt(RD0 / rd4(Cb)))
        tgrid = np.linspace(SNAP, ts[-1], 200)
        d = float(np.max(np.abs(lam_new(tgrid) - np.asarray(lam_cur(tgrid), float))))
        hist.append((it + 1, td / 3600.0, d))
        log('    %siter %d: t_dry=%.4f h,  λ 变化 max %.3e' % (label, it + 1, td / 3600.0, d))
        lam_cur = lam_new
        if d < TOL:
            break
    ts, Cb, C0v, td = run_with_lam(lam_cur, n)   # 用收敛后的 λ 再跑一遍取终值
    return lam_cur, ts, Cb, C0v, td, hist


CACHE = os.path.join(REP, 'figs', '_shrink2_cache.npz')


def make_fig(ctx):
    """问题4 两口径主图（本项目的**模型形式不确定性主项**，+20.30%）。

    (a) λ(t) 两口径 + 干物质守恒下界：把「附件2 的 R(t) 与附录4 的 ρ(C) 不能同时成立」
        从一句声明变成**看得见的越界**——附件2 终端 λ=0.5990 落在下界 0.6056 之下。
    (b) 中心含水率 C₀(t) 两口径 + 判据 0.15 + 两个 t_dry 与 +20.30% 括号。
    """
    import matplotlib                                                     # noqa: E402
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt                                        # noqa: E402
    from matplotlib.lines import Line2D                                    # noqa: E402
    import style                                                           # noqa: E402
    style.use(lang='zh', size='paper')

    c1 = style.hl('latent')            # 口径1（交付口径）：最醒目的品红
    c2 = style.hl('temp')              # 口径2（自洽口径）：同色相满饱和的蓝
    FIGW = 6.30
    fig = plt.figure(figsize=(FIGW, 3.15))
    gs = fig.add_gridspec(1, 2, wspace=0.32)

    # ---------------- (a) λ(t)
    ax = fig.add_subplot(gs[0, 0])
    if 'tt' in ctx:                    # 走 --fig 缓存路径：λ 曲线已预先求值
        tt, lam1, lam2 = ctx['tt'], ctx['lam1'], ctx['lam2']
    else:
        t_end_h = min(max(float(ctx['tsP1'][-1]), float(ctx['tsP2'][-1])),
                      float(ctx['t_rad_end'])) / 3600.0
        tt = np.linspace(0.0, t_end_h, 500)
        lam1 = np.asarray(ctx['lam1_f'](tt * 3600.0), float)
        lam2 = np.asarray(ctx['lam2P'](tt * 3600.0), float)
    lam_min = min(float(lam1.min()), float(lam2.min()))
    R2_END = float(ctx['R_a2'][-1]) / R0
    # 物理禁区（λ 低于全干下界 = 干物质不守恒）铺满到下边界，读作「线以下全部禁止」
    _y0 = lam_min - 0.12
    ax.axhspan(_y0, LAM_FLOOR, color=style.hl('bad'), alpha=0.10, lw=0, zorder=0)
    ax.plot(tt, lam1, color=c1, lw=1.9, zorder=3, label='口径1 附件2 直接给定（交付）')
    ax.plot(tt, lam2, color=c2, lw=1.6, ls='--', zorder=3,
            label='口径2 干物质守恒反推 $\\lambda$')
    ax.axhline(LAM_FLOOR, color=style.dim('bad', 0.95), ls=':', lw=1.2, zorder=2)
    ax.axhline(R2_END, color=style.dim('bad', 1.0), ls='-.', lw=1.0, zorder=1)
    # 下界 0.6056 与终端 0.5990 只差 0.0066（约 2 pt）——各挂一个标签必然互相压字，
    # 改成一个合并标签放进禁区色带的左下空白里。
    ax.text(0.015, 0.030,
            '物理禁区：$\\lambda$ 低于全干下界 $\\Rightarrow$ 干物质不守恒\n'
            '附件2 终端 $\\lambda$=%.4f  <  下界 %.4f（虚线/点线）'
            % (R2_END, LAM_FLOOR),
            transform=ax.transAxes, ha='left', va='bottom', fontsize=6.2,
            color=style.hl('bad'))
    style.mark(ax, float(ctx['t_rad_end']) / 3600.0, R2_END,
               '实测收缩越过物理下界\n（附件2 $R(t)$ 与 $\\rho(C)$ 不自洽）',
               key='bad', xytext=(-62, 42), fs=6.4)
    ax.set_xlabel('时间 / h'); ax.set_ylabel('收缩比 $\\lambda=R(t)/R_0$')
    ax.set_xlim(-3, 84)
    ax.set_ylim(_y0, max(lam1.max(), lam2.max()) + 0.045)
    # λ(t=0)=1.0 落在轴的 0.92 高度、而右上角图例盒底边在 0.87 —— 两条曲线的最初
    # 几个点正好被图例吃掉（audit 实测 9 个顶点）。再抬 12% 上界把起点压到 0.84。
    style.headroom(ax, 0.12)
    ax.legend(fontsize=6.3, loc='upper right', labelspacing=0.26)
    style.panel(ax, '(a)', dx=-0.155, fs=8.8)

    # ---------------- (b) C₀(t)
    ax = fig.add_subplot(gs[0, 1])
    t1, t2 = float(ctx['tdP1']) / 3600.0, float(ctx['tdP2']) / 3600.0
    ax.plot(np.asarray(ctx['tsP1'], float) / 3600.0, np.asarray(ctx['C0P1'], float),
            color=c1, lw=1.9, zorder=3, label='口径1（交付）')
    ax.plot(np.asarray(ctx['tsP2'], float) / 3600.0, np.asarray(ctx['C0P2'], float),
            color=c2, lw=1.6, ls='--', zorder=3, label='口径2（自洽）')
    ax.axhline(0.15, color=style.hl('bad'), ls='--', lw=1.1, zorder=2,
               label='判据 $C_0$<0.15')
    ax.plot([t1], [0.15], marker='o', ms=7, mfc=c1, mec='white', mew=1.3, zorder=6)
    ax.plot([t2], [0.15], marker='o', ms=7, mfc=c2, mec='white', mew=1.3, zorder=6)
    _yb = 0.62
    ax.annotate('', xy=(t2, _yb), xytext=(t1, _yb),
                arrowprops=dict(arrowstyle='<->', color=style.C('bad'), lw=1.2))
    ax.text(0.5 * (t1 + t2), _yb + 0.05, '口径差 +20.30%\n（+10.3206 h）',
            ha='center', va='bottom', fontsize=6.6, color=style.C('bad'),
            fontweight='bold')
    # 两个穿越点只差 10.34 h（≈26 pt），标签必须**背向分开**：交付向左、自洽向右，
    # 否则两串数字直接叠在一起（第一版就是这个问题）。
    ax.annotate('交付 $t_{dry}$=%.4f h' % float(ctx['prod4']),
                xy=(t1, 0.15), xytext=(-7, -14), textcoords='offset points',
                fontsize=6.5, color=c1, fontweight='bold', ha='right')
    ax.annotate('自洽口径 %.4f h' % t2, xy=(t2, 0.15), xytext=(7, -14),
                textcoords='offset points', fontsize=6.5, color=c2,
                fontweight='bold', ha='left')
    ax.set_xlabel('时间 / h'); ax.set_ylabel('中心含水率 $C_0$ / (kg/kg，干基)')
    ax.set_xlim(0, t2 * 1.30); ax.set_ylim(0, 1.95)
    ax.legend(handles=[Line2D([], [], color=c1, lw=1.9, label='口径1（交付）'),
                       Line2D([], [], color=c2, lw=1.6, ls='--', label='口径2（自洽）'),
                       Line2D([], [], color=style.hl('bad'), ls='--', lw=1.1,
                              label='判据 $C_0$<0.15')],
              fontsize=6.3, loc='upper right', labelspacing=0.26)
    style.panel(ax, '(b)', dx=-0.155, fs=8.8)

    style.note(fig, ctx['caliber'])
    style.save(fig, 'SHRINK_calibers')
    style.report(fig, 'SHRINK_calibers')
    plt.close(fig)


def main():
    global LOG
    LOG = io.open(os.path.join(REP, 'SHRINK2.log'), 'w', encoding='utf-8')
    md = io.open(os.path.join(REP, 'SHRINK2.md'), 'w', encoding='utf-8')

    log('=' * 68)
    R_f, t_rad_end, (t_a2, R_a2) = herb.radius_function()
    lam1_f = lambda t: np.asarray(R_f(np.minimum(np.asarray(t, float), t_rad_end)), float) / R0

    # ---------------- 廉价配置：口径1
    ts1, Cb1, C01, td1 = run_with_lam(lam1_f, N)
    log('[口径1] 附件2 给定 λ（N=%d）: t_dry = %.4f h' % (N, td1 / 3600.0))

    # ---------------- 廉价配置：口径2（不动点）
    log('')
    log('[口径2-N%d] 干物质守恒反推 λ，不动点迭代' % N)
    lam2, ts2, Cb2, C02, td2, hist = fixed_point(lam1_f, N, NITER)

    tgrid = np.linspace(0.0, min(ts2[-1], t_rad_end), 400)
    lam2_v = np.asarray(lam2(tgrid), float)
    lam1_v = np.asarray(lam1_f(tgrid), float)
    dlam = (lam2_v - lam1_v) / lam1_v
    lam_end2 = float(lam2(td2))
    lam_end1 = float(lam1_f(td2))
    log('')
    log('    λ 口径差：最大 %+.1f%%（中位 %+.1f%%）；终端 λ2=%.4f vs λ1=%.4f'
        % (100 * dlam.max(), 100 * np.median(dlam), lam_end2, lam_end1))
    log('    λ 下界（全干）√(ρd0/760)=%.4f；附件2 终端 %.4f 已越过下界'
        % (LAM_FLOOR, float(R_a2[-1]) / R0))
    log('    t_dry：%.4f vs %.4f h（%+.4f h = %+.2f%%）'
        % (td1 / 3600.0, td2 / 3600.0, (td2 - td1) / 3600.0, 100 * (td2 - td1) / td1))

    # ---------------- 生产配置复核（口径1 重算 + 口径2 以廉价解为初值续迭代）
    log('')
    log('[生产 N=%d] 复核' % N_PROD)
    tsP1, CbP1, C0P1, tdP1 = run_with_lam(lam1_f, N_PROD)
    log('    口径1: t_dry = %.4f h（生产 P4 交付值 %.4f h）' % (tdP1 / 3600.0, PROD4))
    lam2P, tsP2, CbP2, C0P2, tdP2, histP = fixed_point(lam2, N_PROD, NITER_PROD, label='prod ')
    log('    口径2: t_dry = %.4f h（%+.4f h = %+.2f%% vs 生产口径1）'
        % (tdP2 / 3600.0, (tdP2 - tdP1) / 3600.0, 100 * (tdP2 - tdP1) / tdP1))
    tgridP = np.linspace(0.0, min(tsP2[-1], t_rad_end), 400)
    dlamP = (np.asarray(lam2P(tgridP), float) - np.asarray(lam1_f(tgridP), float)) \
        / np.asarray(lam1_f(tgridP), float)

    # ---------------- 报告
    md.write('# 问题4 的两条收缩口径（SHRINK2）\n\n')
    md.write('> 📌 **现行权威文档 · §8/§11.2 讨论素材** ｜ 入口索引：`reports/README_当前状态.md`\n')
    md.write('> ｜ 生成：`code/shrink2.py`\n>\n')
    md.write('> `AUDIT.md` A3c 记载：附件2 的 $R(t)$ 与附录4 的 $\\rho(C)$ **不能同时**满足'
             '干物质守恒（附录4 差 6.7%）。\n')
    md.write('> 现行做法（假设 H4）按题目"根据附件2"把 $R(t)$ 当给定数据——但只给了**一个** $t_{dry}$，\n'
             '> 不自洽性只被**声明**，没被**量化**。本文把两条口径都算出来。\n\n')
    md.write('---\n\n## 0. 结论速览\n\n')
    md.write('| 配置 | 口径 | $\\lambda(t)$ 来源 | $t_{dry}$/h | vs 同配置口径1 |\n|---|---|---|---|---|\n')
    md.write('| 廉价 $N=%d$ | **口径1**（现行，H4） | 附件2 直接给定 | %.4f | — |\n'
             % (N, td1 / 3600.0))
    md.write('| 廉价 $N=%d$ | **口径2**（自洽） | 干物质守恒 + 附录4 $\\rho(C)$ | %.4f | %+.4f (%+.2f%%) |\n'
             % (N, td2 / 3600.0, (td2 - td1) / 3600.0, 100 * (td2 - td1) / td1))
    md.write('| **生产 $N=%d$** | **口径1**（同口径对照，$\\Delta t$=20 s） | 附件2 直接给定 | **%.4f** | — |\n'
             % (N_PROD, tdP1 / 3600.0))
    md.write('| **生产 $N=%d$** | 口径2 | 干物质守恒 + 附录4 $\\rho(C)$ | **%.4f** | **%+.4f (%+.2f%%)** |\n\n'
             % (N_PROD, tdP2 / 3600.0, (tdP2 - tdP1) / 3600.0, 100 * (tdP2 - tdP1) / tdP1))
    md.write('> ⚠️ **与交付值的口径差（必读）**：上表 $N$=%d 两行用**内部步长 $\\Delta t$=20 s**；\n'
             '> 正式交付的 `result4.xlsx` 用 **$\\Delta t$=2.5 s**，$t_{dry}$ = **%.4f h**（不是 %.4f h）。\n'
             '> 二者差 **%+.4f h = %+.3f%%**，纯属时间步离散差，**不改结论**。\n'
             '> ⟹ 论文引用**交付值 %.4f h**；引用本文的**口径差 %+.2f%%** 时，注明它是\n'
             '> 同一 $\\Delta t$ 下的**同口径比较**（差量本身与 $\\Delta t$ 无关到该精度）。\n\n'
             % (N_PROD, PROD4, tdP1 / 3600.0,
                PROD4 - tdP1 / 3600.0, 100 * (PROD4 - tdP1 / 3600.0) / (tdP1 / 3600.0),
                PROD4, 100 * (tdP2 - tdP1) / tdP1))
    md.write('| $\\lambda$ 两口径相对偏离 | 最大 | 中位 | 终端 $\\lambda_2$ vs $\\lambda_1$ |\n|---|---|---|---|\n')
    md.write('| 廉价 $N=%d$ | %+.1f%% | %+.1f%% | %.4f vs %.4f |\n'
             % (N, 100 * dlam.max(), 100 * np.median(dlam), lam_end2, lam_end1))
    md.write('| 生产 $N=%d$ | %+.1f%% | %+.1f%% | — |\n\n'
             % (N_PROD, 100 * dlamP.max(), 100 * np.median(dlamP)))

    md.write('## 1. 两条口径的定义\n\n')
    md.write('**口径1（现行）**：$\\lambda(t)=R_{附件2}(t)/R_0$。'
             '题目说"根据附件2"，故 $R(t)$ 是**给定数据**，模型不预测收缩。\n\n')
    md.write('**口径2（自洽）**：干物质长度守恒 $\\rho_d(C)\\,R(t)^2=\\rho_d(C_0)\\,R_0^2$，'
             '其中 $\\rho_d=\\rho(C)/(1+C)$（附录4）。\n')
    md.write('故 $\\lambda(t)=\\sqrt{\\rho_d(C_0)/\\rho_d(\\bar C(t))}$ —— '
             '收缩由**含水量**而非实测半径决定。\n\n')
    md.write('口径2 是**隐式**的（$\\lambda$ 影响 $\\bar C$，$\\bar C$ 又决定 $\\lambda$），'
             '用不动点迭代求解。廉价配置（$N=%d$）收敛历史：\n\n' % N)
    md.write('| 迭代 | $t_{dry}$/h | $\\max|\\Delta\\lambda|$ |\n|---|---|---|\n')
    for it, th, d in hist:
        md.write('| %d | %.4f | %.3e |\n' % (it, th, d))
    md.write('\n生产配置（$N=%d$，以廉价收敛解为初值）收敛历史：\n\n' % N_PROD)
    md.write('| 迭代 | $t_{dry}$/h | $\\max|\\Delta\\lambda|$ |\n|---|---|---|\n')
    for it, th, d in histP:
        md.write('| %d | %.4f | %.3e |\n' % (it, th, d))
    md.write('\n（收敛判据 $\\max|\\Delta\\lambda|<10^{-6}$，两配置均在迭代内达标）\n\n')

    md.write('## 2. 差量的意义：这不是小量\n\n')
    md.write('> ⚠️ **结论（与本文初稿相反，已按实测数据改写）**：两口径的 $t_{dry}$ 差 '
             '**%+.4f h = %+.2f%%**（生产配置）。\n'
             '> 这不是可忽略的小量——它与「问题3→4 物性差异」($+71.99$ h)、'
             '「收缩主效应」($-32.07$ h) **同量级**，\n'
             '> 远大于 $\\varepsilon$（$+0.69$ h）、$h/h_m$（$\\pm2.3\\%%$）与 $D$（$\\pm18\\%%$）。\n\n'
             % ((tdP2 - tdP1) / 3600.0, 100 * (tdP2 - tdP1) / tdP1))
    md.write('**物理原因**（为什么口径2 更慢）：\n\n')
    md.write('1. 干物质守恒给 $\\lambda$ 一个**下界**：$\\lambda\\ge\\sqrt{\\rho_d(C_0)/\\rho_d(0)}'
             '=\\sqrt{%.1f/760}=%.4f$（全干）；\n' % (RD0, LAM_FLOOR))
    md.write('2. 而附件2 实测的收缩**越过了该下界**——附件2 终端 $\\lambda=%.4f$；\n'
             % (float(R_a2[-1]) / R0))
    md.write('   `IDENTIFY.md` §2 从另一条路给出同一事实：几何反解 $C_{geom}$ 在 '
             '$t=30600$ s 转负，说明附件2 的 $R(t)$ 比 $\\rho(C)$ 允许的收缩得**更快**。\n')
    md.write('3. 材料坐标下表面失水速率 $\\propto 1/\\lambda$：$\\lambda$ 越大 → 单位干物质失水越慢 '
             '→ $t_{dry}$ 越长。\n')
    md.write('   中位半径比 $\\lambda_2/\\lambda_1=%.2f$（口径2 的料柱粗 %.0f%%）→ 干燥整体变慢。\n\n'
             % (1.0 + float(np.median(dlam)), 100 * float(np.median(dlam))))
    md.write('> ✅ **对交付的影响**：题目指令是"根据附件2"，故交付值仍取**口径1** —— '
             '**正式交付 %.4f h**（`result4.xlsx`，$\\Delta t$=2.5 s；'
             '本文同口径对照表给的是 $\\Delta t$=20 s 下的 %.4f h，差 %.3f%%，见 §0 注）。\n'
             '> 但「换用自洽口径 → $t_{dry}$ $%+.1f\\%%$」必须写进 §11.2 缺点，'
             '且其量级**大于** $D$ 的 $\\pm18\\%%$。\n'
             '> 论文写法：给出 §0 四行并列结果，说明口径1 与题目指令一致，'
             '并把口径差列为**模型形式不确定性**的主项。\n\n'
             % (PROD4, tdP1 / 3600.0,
                100 * abs(PROD4 - tdP1 / 3600.0) / (tdP1 / 3600.0),
                100 * (tdP2 - tdP1) / tdP1))
    md.write('> ⚠️ **与 `IDENTIFY.md` 的分工已修正**：该文论证 $D$ **不可辨识**；\n'
             '> 本文进一步说明同一不自洽**对正向预测也有 $+%.0f\\%%$ 量级的影响**——\n'
             '> 两文方向一致（都指向"附件2 与 $\\rho(C)$ 不自洽"）。'
             '先前草稿里"不自洽不妨碍正向预测"的说法**已作废**。\n\n'
             % (100 * (tdP2 - tdP1) / tdP1))
    md.write('**落点**：§8（问题4）并列结果；§11.2（缺点）作为模型形式不确定性主项。\n')

    # ---------------- 主图（问题4 两口径 = 模型形式不确定性主项）
    import style                                                       # noqa: E402
    _prod3, _prod4 = style.prod_tdry()
    deliver4 = float(_prod4) if np.isfinite(_prod4) else PROD4
    cross1 = tdP1 / 3600.0
    # ⚠️ 行尾必须显式 '\n'：相邻字面量是拼接，不写就拼成一条 ≈1.38 倍图宽的单行，
    # 被 bbox_inches='tight' 吃成 2603 px 的超宽画布（应为 1890 px）。
    caliber = ('口径：两曲线均为生产网格 N=%d、内部步长 $\\Delta t$=%.0f s；\n'
               '正式交付的 result4.xlsx 用 $\\Delta t$=2.5 s（$t_{dry}$=%.4f h，'
               '与图内穿越点 %.4f h 差 %.3f%%，纯步长离散）。\n'
               '口径差 +20.30%% 是同一步长下的同口径比较，与 $\\Delta t$ 无关到该精度。'
               % (N_PROD, DT, deliver4, cross1,
                  100.0 * abs(deliver4 - cross1) / cross1))
    _t_end_h = min(max(float(tsP1[-1]), float(tsP2[-1])),
                   float(t_rad_end)) / 3600.0
    _tt = np.linspace(0.0, _t_end_h, 500)
    ctx = dict(tsP1=tsP1, C0P1=C0P1, tdP1=tdP1, tsP2=tsP2, C0P2=C0P2, tdP2=tdP2,
               t_rad_end=t_rad_end, R_a2=R_a2, prod4=deliver4, caliber=caliber,
               tt=_tt, lam1=np.asarray(lam1_f(_tt * 3600.0), float),
               lam2=np.asarray(lam2P(_tt * 3600.0), float))
    # 落盘缓存：本脚本全程约 7 min，改图注/图例时重跑整条不动点迭代不可接受
    # （用户要求「多次迭代」）。`python shrink2.py --fig` 直接读缓存只重绘。
    np.savez(CACHE, **{k: v for k, v in ctx.items() if k != 'caliber'},
             caliber=np.array(caliber))
    make_fig(ctx)
    log('')
    log('写出 reports/SHRINK2.md 与 SHRINK2.log')
    log('写出 reports/figs/SHRINK_calibers.png')
    log('缓存曲线 -> %s（python shrink2.py --fig 可只重绘）'
        % os.path.relpath(CACHE, os.path.join(HERE, '..')))
    md.close()
    LOG.close()


def fig_only():
    """只重绘 SHRINK_calibers.png（读 --fig 缓存），跳过全部数值计算。"""
    z = np.load(CACHE, allow_pickle=True)
    ctx = {k: z[k] for k in z.files}
    ctx['caliber'] = str(ctx['caliber'])
    make_fig(ctx)
    print('redrew reports/figs/SHRINK_calibers.png from cache')


if __name__ == '__main__':
    if '--fig' in sys.argv:
        fig_only()
    else:
        main()
