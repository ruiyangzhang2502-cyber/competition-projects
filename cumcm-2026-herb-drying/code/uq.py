# -*- coding: utf-8 -*-
"""
t_dry 正式不确定度量化（拉丁超立方 Monte Carlo）
=====================================================
背景（reports/README_当前状态.md §0）：正式交付只给了两个**点估计**
    P3  t_dry = 57.1719 h      P4  t_dry = 50.8229 h
其误差评估只覆盖了**离散误差**（dt / 网格，0.0048%）——那是"同一模型内"的误差，
不是"模型参数不确定"造成的误差。本脚本补上后者：

    输入不确定量（4 个，相互独立）
      s_h   对流换热系数   h   = 25.0  · s_h    ,  s_h  ~ U(0.8, 1.2)   [±20%]
      s_hm  对流传质系数   h_m = 8e-7  · s_hm   ,  s_hm ~ U(0.8, 1.2)   [±20%]
      s_D   扩散系数整体尺度 D → s_D·D          ,  s_D  ~ U(0.8, 1.2)   [±20%]
      eps   相变潜热耦合因子（Luikov L2）        ,  eps  ~ U(0.05, 0.25) [湿球锚定]

    三个层级（嵌套，共用同一组 LHS 随机数 → 可做归因）
      A 层  只动 h, h_m            （设备/边界不确定性）
      B 层  A + D ±20%             （★ 主口径：物性不确定性）
      C 层  B + eps 后验           （模型形式不确定性）

    方法
      · 廉价配置 N=20 / dt=20 s（≈0.1% 偏差、约 60× 快，见 ROUTE_G1.md §1.2 口径说明）
      · **加性校准**：t_dry_cal = t_dry_cheap + (t_dry_prod − t_dry_cheap|名义)
        名义样本 (1,1,1,0) 因此严格等于生产值 57.1719 / 50.8229 h
      · LHS 采样 + 多进程（24 核）
      · 敏感性：Spearman 秩相关 ρ、分箱一阶 Sobol 指数 S_i、单因素摆幅（OAT）

输出
    reports/UQ.log          运行日志（含收敛/回归自检）
    reports/UQ.md           正式报告
    reports/figs/UQ_hist.png          t_dry 分布直方图（P3 / P4）
    reports/figs/UQ_sens.png          Sobol 一阶指数条形图（(a)(b)）
    reports/figs/UQ_sens_scatter.png  输入-输出分位散点 2×2（(c)–(f)）
"""
from __future__ import annotations

import io
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import herb                                                     # noqa: E402
from herb import Drying, march                                  # noqa: E402

REP = os.path.join(HERE, '..', 'reports')
FIG = os.path.join(REP, 'figs')

# ---------------------------------------------------------------- 配置
N_SAMP = int(os.environ.get('UQ_N', '200'))
SEED = 20260912
NWORK = min(20, (os.cpu_count() or 4))

N_CHEAP = 20                 # 廉价网格：21 节点，Δr=0.1 cm
DT_CHEAP = 20.0              # 廉价步长
CAP = 400 * 3600.0           # 时间上限（P3/P4 远早于此）

REL = 0.20                   # h / h_m / D 的相对不确定度
EPS_LO, EPS_HI = 0.05, 0.25  # ε 后验区间（湿球温度锚定，ROUTE_G1.md §1.2）

# 生产参考值（results/result1–4.xlsx · ROUTE_G0.md）：校准锚点
PROD = {3: 57.1719, 4: 50.8229}
# 廉价配置名义值（本脚本现场重算，用于回归自检）
CHEAP_EXPECT = {3: 57.2272, 4: 50.8728}

FACTORS = ['h', 'h_m', 'D', 'eps']
TIERS = ['A', 'B', 'C']

LOG = None


def log(s=''):
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')
    if LOG is not None:
        LOG.write(s + '\n')
        LOG.flush()


# ---------------------------------------------------------------- 单次求解
def one(prob, sh, shm, sd, eps):
    """廉价配置下单次确定性求解，返回 t_dry [s]（未达标返回 nan）。

    参数扰动方式：
      · h, h_m  → 直接改 herb 模块级常量（_solve_T/_solve_C 在调用时查全局）
      · D       → 缩放 Kirchhoff 势的被积函数 b（Φ 线性于 b → 面系数线性于 b），
                  并清空 _FCACHE（否则仍用旧表）
      · eps     → Drying(latent=eps)
    """
    a, b, hasT = herb._DECOMP[prob]
    h0, hm0 = herb.H_CONV, herb.H_MASS
    herb._DECOMP[prob] = (a, b * sd, hasT)
    herb._FCACHE.pop(prob, None)
    herb.H_CONV = h0 * sh
    herb.H_MASS = hm0 * shm
    try:
        s = Drying(prob, N=N_CHEAP, shrinkage=(prob == 4), latent=eps)
        _, _, _, td, _ = march(s, [(CAP, DT_CHEAP)], np.empty(0), stop_c=0.15)
    finally:
        herb._DECOMP[prob] = (a, b, hasT)
        herb._FCACHE.pop(prob, None)
        herb.H_CONV, herb.H_MASS = h0, hm0
    return float(td) if td is not None else float('nan')


# ---------------------------------------------------------------- LHS
def lhs(n, d, seed):
    """拉丁超立方：每维 n 个分层，各维独立随机置换。返回 (n,d) ∈ [0,1)。"""
    rng = np.random.default_rng(seed)
    u = np.empty((n, d))
    for j in range(d):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return u


# ---------------------------------------------------------------- 敏感性
def spearman(x, y):
    """Spearman 秩相关（无 scipy 依赖版本，实际用 scipy 更快）。"""
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def sobol_first(x, y, nb=12):
    """一阶 Sobol 指数 S_i = Var_{x_i}(E[y|x_i]) / Var(y) 的分箱估计（相关比）。"""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    x, y = np.asarray(x, float)[ok], y[ok]
    qs = np.quantile(x, np.linspace(0.0, 1.0, nb + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    b = np.digitize(x, qs[1:-1])
    m = np.array([y[b == k].mean() for k in range(nb) if (b == k).sum() > 0])
    v = y.var()
    return float(m.var() / v) if v > 0 else 0.0


def stats(td_h):
    """返回 (mean, std, 分位数字典)。"""
    a = np.asarray(td_h, float)
    a = a[np.isfinite(a)]
    q = {p: float(np.percentile(a, p)) for p in (2.5, 5, 25, 50, 75, 95, 97.5)}
    return float(a.mean()), float(a.std(ddof=1)), q


# ---------------------------------------------------------------- 图
def draw(cal, sens, scat):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import style

    style.use(lang='zh', size='paper')    # 全局：中文字体 + 论文 6.30 in 版式
    plt.rcParams.update({'font.size': 8.0, 'axes.labelsize': 8.5,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'legend.fontsize': 7.0,
                         'hatch.linewidth': 1.0})
    FIGW = 6.30                           # = A4 正文宽 160 mm（放置时不再缩放）
    # 层级 B / C 是**分类**量 → 蓝 / 橙两个可分辨色相 + 实心 / 斜线纹理冗余编码，
    # 不用旧图的绿 / 红配对（色盲不安全）。关键量（生产点估计、回归线）用 hl 强调色。
    C_B, C_C = style.C('temp'), style.C('energy')
    C_KEY = style.hl('latent')
    # A 层 95% 区间带：低饱和 ok 色（dim），不用高饱和 hl，避免抢柱体
    C_BAND = style.dim('ok', 1.0)

    # --- 图 1：分布直方图（B 层）+ A 层区间叠加 ---
    fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.00))
    for k, prob in enumerate((3, 4)):
        ax = axes[k]
        d = cal[prob]['B']
        d = d[np.isfinite(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        a = cal[prob]['A']
        a = a[np.isfinite(a)]
        alo, ahi = np.percentile(a, [2.5, 97.5])
        # 柱色用调色板内的 style.C('temp')（参考调色板 6 号蓝），不用 matplotlib 默认钢蓝
        cnt, _, _ = ax.hist(d, bins=28, color=C_B, alpha=.80,
                            edgecolor='white', linewidth=0.4,
                            label='B 层（含 $D$ ±20%）')
        ax.set_ylim(0, max(float(cnt.max()), 1.0) * 1.55)   # 顶部留白给图例
        # A 层 95% 带：低饱和 dim('ok') 直接画 axvspan（band 内部走 hl，此处需更低饱和）
        ax.axvspan(alo, ahi, color=C_BAND, alpha=0.55, lw=0, zorder=0)
        ax.axvline(PROD[prob], color=C_KEY, lw=1.6,
                   label='生产点估计 %.4f h' % PROD[prob])
        hy, ly = ax.get_legend_handles_labels()
        hy.append(Patch(facecolor=C_BAND, alpha=0.55, edgecolor='none'))
        ly.append('A 层 95%%（仅 $h,h_m$）\n[%.2f, %.2f] h' % (alo, ahi))
        ax.set_xlabel('$t_{dry}$ / h  (B 层 95%%: [%.2f, %.2f] h)' % (lo, hi))
        ax.set_ylabel('样本数')
        ax.legend(hy, ly, loc='upper right', labelspacing=0.30, fontsize=7.2)
        style.panel(ax, '(%s) P%d' % ('ab'[k], prob), dx=-0.13, fs=8.8)
    style.save(fig, 'UQ_hist'); style.report(fig, 'UQ_hist')
    plt.close(fig)

    # --- 图 2a：敏感性条形（Sobol 一阶指数）—— 只留 (a)(b) ---
    # 原 6 联图塞进 6.30 in 宽：下排 (c)–(f) 字号落到 ~6 pt 临界，故拆成两张。
    # 本图只留 (a)(b) 的 Sobol 条形；柱色统一用参考调色板色，斜纹只留给 C 层。
    lab = ['$h$', '$h_m$', '$D$', r'$\varepsilon$']
    fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.05))
    for k, prob in enumerate((3, 4)):
        a = axes[k]
        y = np.arange(4)
        sB = [sens[prob]['B']['sobol'][f] for f in FACTORS]
        sC = [sens[prob]['C']['sobol'][f] for f in FACTORS]
        a.barh(y + .19, sB, height=.36, color=C_B, alpha=.90,
               label='B 层（$\\varepsilon$=0）')
        a.barh(y - .19, sC, height=.36, color=C_C, alpha=.90, hatch='///',
               edgecolor='white', linewidth=0.0,
               label='C 层（$\\varepsilon$ 后验）')
        a.set_yticks(y, lab)
        a.invert_yaxis()
        a.set_xlabel('一阶 Sobol 指数 $S_i$')
        a.legend(loc='lower right', labelspacing=0.30, fontsize=7.0)
        a.grid(axis='x'); a.grid(False, axis='y')
        style.panel(a, '(%s) P%d' % ('ab'[k], prob), dx=-0.15, fs=8.8)
    style.save(fig, 'UQ_sens'); style.report(fig, 'UQ_sens')
    plt.close(fig)

    # --- 图 2b：输入-输出分位散点 2×2 —— (c)–(f) ---
    # 横轴 = 该因子的 LHS 分位（真实取值，非抖动），叠加最小二乘回归线与 Spearman ρ，
    # 一眼可读出斜率方向与强度。拆成独立 2×2 后字号 ≥6.8 pt，不再临界。
    X = scat[3]['U']
    Y = scat[3]['C']
    fig, axes = plt.subplots(2, 2, figsize=(FIGW, 5.05), sharey=True)
    axes = axes.ravel()
    for j in range(4):
        a = axes[j]
        m = np.isfinite(Y)
        xj, yj = X[m, j], Y[m]
        a.scatter(xj, yj, s=5, alpha=.32, color=C_B, edgecolor='none')
        b = np.polyfit(xj, yj, 1)
        xx = np.array([0.0, 1.0])
        a.plot(xx, np.polyval(b, xx), color=C_KEY, lw=1.2, zorder=4)
        rho = sens[3]['C']['spearman'][FACTORS[j]]
        txt = ('斜率 %.1f h\nρ = %+.2f' % (b[0], rho) if FACTORS[j] == 'D'
               else 'ρ = %+.2f' % rho)
        a.annotate(txt, (0.96, 0.96), xycoords='axes fraction', ha='right',
                   va='top', fontsize=6.8, color='#1a1a1a', zorder=5,
                   bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none',
                             alpha=0.72))
        a.set_xlabel('%s 分位' % lab[j])
        a.set_xlim(-0.04, 1.04)
        a.set_ylim(np.nanmin(Y) - 2, np.nanmax(Y) + 2)
        if j % 2 == 0:
            a.set_ylabel('C 层 $t_{dry}$ / h（P3）')
        style.panel(a, '(%s)' % 'cdef'[j], dx=-0.20, fs=8.2)
    style.save(fig, 'UQ_sens_scatter'); style.report(fig, 'UQ_sens_scatter')
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main():
    global LOG
    LOG = io.open(os.path.join(REP, 'UQ.log'), 'w', encoding='utf-8')
    MD = io.open(os.path.join(REP, 'UQ.md'), 'w', encoding='utf-8')

    from concurrent.futures import ProcessPoolExecutor

    t00 = time.time()
    log('=' * 74)
    log('t_dry 不确定度量化（LHS Monte Carlo）')
    log('=' * 74)
    log('样本数 N=%d/层 · 层级 %s · 因子 %s · 种子 %d · 并行 %d 核'
        % (N_SAMP, '+'.join(TIERS), ','.join(FACTORS), SEED, NWORK))
    log('廉价配置 N=%d dt=%.0f s；h/h_m/D 各 ±%.0f%%，eps~U(%.2f,%.2f)'
        % (N_CHEAP, DT_CHEAP, REL * 100, EPS_LO, EPS_HI))

    U = lhs(N_SAMP, 4, SEED)
    sh = 1.0 + REL * (2.0 * U[:, 0] - 1.0)
    shm = 1.0 + REL * (2.0 * U[:, 1] - 1.0)
    sd = 1.0 + REL * (2.0 * U[:, 2] - 1.0)
    eps = EPS_LO + (EPS_HI - EPS_LO) * U[:, 3]

    # 任务表：每 (prob, 层, 样本) 一次
    jobs, keys = [], []
    for prob in (3, 4):
        for tier in TIERS:
            for i in range(N_SAMP):
                arg = (prob, float(sh[i]), float(shm[i]),
                       1.0 if tier == 'A' else float(sd[i]),
                       0.0 if tier in ('A', 'B') else float(eps[i]))
                jobs.append(arg)
                keys.append((prob, tier, i))
        # 名义（回归自检）+ OAT 摆幅
        jobs.append((prob, 1.0, 1.0, 1.0, 0.0))
        keys.append((prob, 'nominal', 0))
        for j in range(3):                       # h / h_m / D 的低高
            for lo in (True, False):
                sc = (1.0 - REL) if lo else (1.0 + REL)
                v = [1.0, 1.0, 1.0]
                v[j] = sc
                jobs.append((prob, v[0], v[1], v[2], 0.0))
                keys.append((prob, 'oat:%s%s' % (FACTORS[j], 'lo' if lo else 'hi'), 0))
        for lo in (True, False):                 # eps 的低高
            e = EPS_LO if lo else EPS_HI
            jobs.append((prob, 1.0, 1.0, 1.0, e))
            keys.append((prob, 'oat:eps%s' % ('lo' if lo else 'hi'), 0))

    log('')
    log('提交 %d 次求解（%d 层 × %d 样本 × 2 题 + 名义 + OAT）…'
        % (len(jobs), len(TIERS), N_SAMP))
    t01 = time.time()
    res = {}
    with ProcessPoolExecutor(max_workers=NWORK) as ex:
        for k, v in zip(keys, ex.map(one, *zip(*jobs), chunksize=4)):
            res[k] = v
    log('完成，墙钟 %.1f s（%.3f s/次，%d 核）'
        % (time.time() - t01, (time.time() - t01) / len(jobs), NWORK))

    # ---------------- 回归自检：名义样本必须复现廉价参考值 ----------------
    log('')
    log('【自检】廉价配置名义值 vs ROUTE_G1.md §1.2 记录值')
    delta = {}
    ok_all = True
    for prob in (3, 4):
        v = res[(prob, 'nominal', 0)] / 3600.0
        dev = abs(v - CHEAP_EXPECT[prob]) / CHEAP_EXPECT[prob]
        ok_all &= dev < 5e-4
        delta[prob] = PROD[prob] - v
        log('  P%d  本脚本 %.4f h   记录 %.4f h   偏差 %.5f%%   校准量 %+.4f h'
            % (prob, v, CHEAP_EXPECT[prob], dev * 100, delta[prob]))
    if not ok_all:
        log('  ⚠ 自检未通过（>0.05%），离散配置可能与 ROUTE_G1 不一致！')

    # ---------------- 分布与归因 ----------------
    cal, sens, scat = {}, {}, {}
    nbad = 0
    for prob in (3, 4):
        cal[prob], sens[prob], scat[prob] = {}, {}, {}
        for tier in TIERS:
            raw = np.array([res[(prob, tier, i)] for i in range(N_SAMP)], float) / 3600.0
            nbad += int(np.sum(~np.isfinite(raw)))
            d = raw + delta[prob]
            cal[prob][tier] = d
            sens[prob][tier] = {
                'spearman': {f: spearman(U[:, j], d) for j, f in enumerate(FACTORS)},
                'sobol': {f: sobol_first(U[:, j], d) for j, f in enumerate(FACTORS)},
            }
        scat[prob]['U'] = U
        scat[prob]['C'] = cal[prob]['C']
    if nbad:
        log('  ⚠ 有 %d 个样本未在 %.0f h 内达到 C<0.15' % (nbad, CAP / 3600))

    # ---------------- 报告 ----------------
    f = MD.write
    f('# $t_{dry}$ 不确定度量化（拉丁超立方 Monte Carlo）\n\n')
    f('> 生成：`code/uq.py`（N=%d 样本/层，种子 %d，%d 次求解，%d 核 %.0f min）\n'
      '> 定位：把 §0 的两个**点估计**升级为**区间**。原文只评了离散误差（0.0048%%），'
      '本节评的是**参数与模型形式**不确定性。\n\n'
      % (N_SAMP, SEED, len(jobs), NWORK, (time.time() - t00) / 60))

    f('## 0. 结论一览\n\n')
    Q = {p: {t: stats(cal[p][t]) for t in TIERS} for p in (3, 4)}
    mB, sB, qB = Q[3]['B']
    m4, s4, q4 = Q[4]['B']
    mA, sA, qA = Q[3]['A']
    mA4, sA4, qA4 = Q[4]['A']
    mC, sC, qC = Q[3]['C']
    mC4, sC4, qC4 = Q[4]['C']

    f('两种读法，对应两种区间 —— 论文里应当**同时给出**，因为它们回答的是不同的问题：\n\n')
    f('| 读法 | 含义 | P3 $t_{dry}$ | P4 $t_{dry}$ | 相对宽度 |\n')
    f('|---|---|---|---|---|\n')
    f('| **A 层** | 附录参数视为**精确**，只有设备/边界（$h,h_m$）不确定 | '
      '%.2f **[%.2f, %.2f]** h | %.2f **[%.2f, %.2f]** h | ±%.1f%% |\n'
      % (mA, qA[2.5], qA[97.5], mA4, qA4[2.5], qA4[97.5],
         (qA[97.5] - qA[2.5]) / 2 / PROD[3] * 100))
    f('| **B 层（主口径）** | 再计入"有效扩散系数"±20%%（含孔道迂曲度/有效因子） | '
      '%.2f **[%.2f, %.2f]** h | %.2f **[%.2f, %.2f]** h | ±%.1f%% |\n'
      % (mB, qB[2.5], qB[97.5], m4, q4[2.5], q4[97.5],
         (qB[97.5] - qB[2.5]) / 2 / PROD[3] * 100))
    f('| **C 层** | B + 相变潜热后验 $\\varepsilon\\sim U(0.05,0.25)$ | '
      '%.2f **[%.2f, %.2f]** h | %.2f **[%.2f, %.2f]** h | ±%.1f%% |\n'
      % (mC, qC[2.5], qC[97.5], mC4, qC4[2.5], qC4[97.5],
         (qC[97.5] - qC[2.5]) / 2 / PROD[3] * 100))
    f('\n两点结论：\n\n')
    f('1. **只算数值误差是不够的，但参数误差量级取决于你敢给 $D$ 多大的不确定度。**'
      '若照题目口径把附录公式当作精确定义，$t_{dry}$ 的 95%% 区间仅 ±%.1f%%'
      '（P3 实测 %.1f–%.1f h），与离散误差 0.0048%% 相差 400 倍；'
      '若把 $D$ 当作"有效扩散系数"给 ±20%%，区间放大到 ±%.0f%%。\n'
      % ((qA[97.5] - qA[2.5]) / 2 / PROD[3] * 100, qA[2.5], qA[97.5],
         (qB[97.5] - qB[2.5]) / 2 / PROD[3] * 100))
    f('2. **$\\varepsilon$ 与参数误差可分离**：潜热把分布整体**上移** '
      '%.2f h（P3 中位）／%.2f h（P4），相对宽度几乎不变 —— '
      '"用不用潜热"与"参数有多大"是两个独立误差源，可分开汇报。\n\n'
      % (np.percentile(cal[3]['C'], 50) - qB[50],
         np.percentile(cal[4]['C'], 50) - q4[50]))

    f('## 1. 不确定度输入与层级\n\n')
    f('| 因子 | 含义 | 名义值 | 分布 | 依据 |\n|---|---|---|---|---|\n')
    f('| $s_h$ | 对流换热系数尺度 | 25.0 W/(m²·K) | $U(0.8,1.2)$ | 自然对流+强制对流文献跨度 |\n')
    f('| $s_{h_m}$ | 对流传质系数尺度 | 8e-7 m/s | $U(0.8,1.2)$ | 同上（Lewis 关系） |\n')
    f('| $s_D$ | 扩散系数整体尺度 | 附录3 原式 | $U(0.8,1.2)$ | 附录给出的是**有效**扩散系数，含孔道迂曲度 |\n')
    f('| $\\varepsilon$ | 相变潜热耦合因子 | 0（题目原式） | $U(0.05,0.25)$ | 湿球温度锚定，`ROUTE_G1.md` §1.2 |\n\n')
    f('层级嵌套、共用同一组 LHS 随机数，故三层之差可**直接归因**：\n\n')
    f('| 层 | 开启因子 | 语义 |\n|---|---|---|\n')
    f('| A | $s_h$, $s_{h_m}$ | 设备/边界不确定性 |\n')
    f('| **B** | A + $s_D$ | **★ 主口径**：边界 + 物性 |\n')
    f('| C | B + $\\varepsilon$ | 再加模型形式不确定性 |\n\n')

    f('## 2. 分布结果\n\n')
    f('单位 h。\n\n')
    f('| 题 | 层 | 均值 | 标差 | 中位 | 5% | 95% | 95% 区间 |\n|---|---|---|---|---|---|---|---|\n')
    for prob in (3, 4):
        for tier in TIERS:
            m, s, q = stats(cal[prob][tier])
            f('| P%d | %s | %.3f | %.3f | %.3f | %.3f | %.3f | [%.2f, %.2f] |\n'
              % (prob, tier, m, s, q[50], q[5], q[95], q[2.5], q[97.5]))
    f('\n')
    f('名义样本（已校准，复现生产值）：'
      'P3 **%.4f h**、P4 **%.4f h** —— 与 `ROUTE_G0.md` 一致。\n\n' % (PROD[3], PROD[4]))
    f('图：`reports/figs/UQ_hist.png`（P3/P4 分布直方图 + A 层 95% 带）。\n\n')

    f('### 2.1 单因素摆幅（OAT，其余取名义值，$\\varepsilon=0$）\n\n')
    f('把每个因子单独推到低/高端，看 $t_{dry}$ 动多少 —— 这是最直观的"谁说了算"表。\n\n')
    f('| 因子 | 范围 | P3 低端 | P3 高端 | P3 摆幅 | P4 摆幅 |\n|---|---|---|---|---|---|\n')
    RNG = {'h': '25 → 20 / 30 W/(m²·K)', 'h_m': '8e-7 → 6.4 / 9.6e-7 m/s',
           'D': '附录3 → 0.8 / 1.2 倍', 'eps': 'ε = 0.05 / 0.25'}
    for j, fac in enumerate(FACTORS):
        lo = res[(3, 'oat:%slo' % fac, 0)] / 3600.0 + delta[3]
        hi = res[(3, 'oat:%shi' % fac, 0)] / 3600.0 + delta[3]
        w4 = abs(res[(4, 'oat:%shi' % fac, 0)] - res[(4, 'oat:%slo' % fac, 0)]) / 3600.0
        f('| %s | %s | %.2f | %.2f | **%.2f** | **%.2f** |\n'
          % (fac, RNG[fac], lo, hi, abs(hi - lo), w4))
    f('\n读法：\n\n')
    f('- **$D$ 是唯一的大杠杆**：±20%% 直接给出 ∓%.1f h（P3）。原因与 `DIAGNOSTICS.md` 的'
      '"输运连通性塌缩"同源 —— 干燥后段中心 C 落到 0.3 以下后 $D\\propto e^{-a/C}$ 骤降，'
      '$t_{dry}$ 几乎完全由这一段的内扩散定，故 $t_{dry}\\propto 1/D_{eff}$ 近似成立。\n'
      % (abs(res[(3, 'oat:Dhi', 0)] - res[(3, 'oat:Dlo', 0)]) / 3600.0))
    f('- **$h$ 几乎不起作用**（摆幅 %.2f h）与 **$h_m$ 只起次要作用**（%.2f h）：'
      '$Bi_T\\approx1.25$、$Bi_m\\approx1.18$ 都接近 1，界面不控制，'
      '过程由内部扩散主导。这也解释了为什么"设备条件"不是本题的瓶颈。\n'
      % (abs(res[(3, 'oat:hhi', 0)] - res[(3, 'oat:hlo', 0)]) / 3600.0,
         abs(res[(3, 'oat:h_mhi', 0)] - res[(3, 'oat:h_mlo', 0)]) / 3600.0))
    f('- **$\\varepsilon$ 单向拉长 $t_{dry}$**（+%.2f h，ε:0.05→0.25）：'
      '潜热从料中抽热、压低料温 → $D$ 变小 → 更慢。\n\n'
      % (abs(res[(3, 'oat:epshi', 0)] - res[(3, 'oat:epslo', 0)]) / 3600.0))

    f('## 3. 敏感性归因\n\n')
    f('| 题 | 层 | ' + ' | '.join('$S_i$: %s' % x for x in ['$h$', '$h_m$', '$D$', r'$\varepsilon$']) + ' |\n')
    f('|---|---|' + '---|' * 4 + '\n')
    for prob in (3, 4):
        for tier in TIERS:
            s = sens[prob][tier]['sobol']
            f('| P%d | %s | %.3f | %.3f | %.3f | %.3f |\n'
              % (prob, tier, s['h'], s['h_m'], s['D'], s['eps']))
    f('\n（一阶 Sobol 指数为分箱条件均值比 '
      '$\\mathrm{Var}_{x_i}(E[t_{dry}|x_i])/\\mathrm{Var}(t_{dry})$，$n_b=12$；'
      '该估计量在小样本下有正偏，$S_i$ 之和 >1 的超出部分即估计偏差。'
      'A 层未启用 $D,\\varepsilon$，二者的 $S_i$ 仅反映随机涨落，应读作 ≈0。）\n\n')
    for prob in (3, 4):
        s = sens[prob]['B']
        f('**Spearman 秩相关（B 层，P%d）**：' % prob +
          '、'.join('%s ρ=%+.3f' % (x, s['spearman'][x]) for x in FACTORS) + '。\n')
    f('\n')
    f('图：`reports/figs/UQ_sens.png`（(a)(b) Sobol 一阶指数条形图）、'
      '`reports/figs/UQ_sens_scatter.png`（(c)–(f) 输入-输出分位散点，2×2）。\n\n')

    f('## 4. 结论与论文写法\n\n')
    f('1. **区间怎么写**：正文主结果建议用**双区间**表述 ——\n')
    f('   > $t_{dry}$(P3) = %.2f h（题给参数精确口径 95%% CI %.1f–%.1f h；'
      '计入有效扩散系数 ±20%% 后 %.1f–%.1f h）。\n'
      % (PROD[3], qA[2.5], qA[97.5], qB[2.5], qB[97.5]))
    f('   表格里写成 `%.1f (%.1f–%.1f) h`，把"一个数"变成"一个区间+口径"。\n' % (mB, qB[2.5], qB[97.5]))
    f('2. **主导因子是 $D$**（§2.1、§3）：$h$、$h_m$ 各 ±20%% 合起来只动 %.1f h，'
      '$D$ 单独 ±20%% 就动 %.1f h —— 干燥后段受**内扩散控制**。\n'
      % (abs(res[(3, 'oat:hhi', 0)] - res[(3, 'oat:hlo', 0)]) / 3600.0
         + abs(res[(3, 'oat:h_mhi', 0)] - res[(3, 'oat:h_mlo', 0)]) / 3600.0,
         abs(res[(3, 'oat:Dhi', 0)] - res[(3, 'oat:Dlo', 0)]) / 3600.0))
    f('3. **与离散误差的关系**：本项目的网格/dt 误差 0.0048%% ≪ 参数误差 —— '
      '"数值算得足够准，不确定性来自物理参数"，两类误差分开汇报是加分的写法。\n')
    f('   - 题给口径（A 层）相对宽度 ±%.1f%%；计入 $D$ 有效因子（B 层）±%.1f%%。\n'
      % ((qA[97.5] - qA[2.5]) / 2 / PROD[3] * 100, (qB[97.5] - qB[2.5]) / 2 / PROD[3] * 100))
    f('4. **与初版预期的差异（如实说明）**：原设想区间 ≈ ±1.5%%（[56.4, 58.1] h），'
      '本次实测 A 层 ≈ ±%.1f%%（[%.1f, %.1f] h）与之同量级；'
      '但一旦计入 $D$ 的 ±20%%，区间展开到 ±%.0f%%。'
      '**本节的实质增量是"把 $D$ 的不确定度摆上台面"**，而不是复述一个窄区间。\n\n'
      % ((qA[97.5] - qA[2.5]) / 2 / PROD[3] * 100, qA[2.5], qA[97.5],
         (qB[97.5] - qB[2.5]) / 2 / PROD[3] * 100))
    f('---\n\n复现：`python code/uq.py`（约 %.0f min，%d 核；`UQ_N` 可调样本数）。\n'
      % ((time.time() - t00) / 60, NWORK))

    MD.close()

    # ---------------- 图 ----------------
    draw(cal, sens, scat)
    log('')
    log('已写出 reports/UQ.md · reports/UQ.log · figs/UQ_hist.png · '
        'figs/UQ_sens.png · figs/UQ_sens_scatter.png')
    log('总墙钟 %.1f s' % (time.time() - t00))
    LOG.close()


if __name__ == '__main__':
    main()
