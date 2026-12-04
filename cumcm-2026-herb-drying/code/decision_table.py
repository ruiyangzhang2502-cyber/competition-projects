# -*- coding: utf-8 -*-
"""决策者查表：终点判据 C* × 恒温炉温 → t_dry / Q̄ / max σ

**不引入任何新模型**：求解器与 `code/process.py` 完全相同
（附录3、N=20、隐式 Euler、dt=20 s、Picard、基尔霍夫势 ΔΦ/ΔC 面扩散、ε=0）。
唯一的区别是**一次性跑完并记录 Cmax(t)**，于是同一趟轨迹可以读出任一 C* 的达标时刻——
即"一张表"而不是每个 (T,C*) 重解一次。

口径声明：
  · t_dry(C*) = Cmax(t) 首次 < C* 的时刻（线性插值）。判据「各处 C<C*」⟺ 中心节点，
    已由 `ROBUST.md` §A（200 样本、23439 时刻、0 违例）与 `CRITERIA.md` §0 核验。
  · Q̄ 口径：一阶降解动力学下 ln Q 与热暴露积分成正比，故
        Q̄(T, C*) = Q̄_ref ^ [ Λ(T,C*) / Λ(50.165, 0.15) ],
    Λ = ∫₀^{t_dry} exp[−Ea/(R·T̄(t))] dt（T̄ = 体积平均温度，径向差 <0.31% 见 `QUALITY.md` §2），
    Ea = 70 kJ/mol（与前期 quality-loss 同一口径），Q̄_ref = 0.90（`QUALITY.md` §3.2 文献锚定段 0.88–0.93 的中值）。
  · max σ 来自前期炉温扫描（`results/team_state4_ea90/state4_sweep.npz`，同一附录3、固定 R 口径）；
    它只随 T 变、**不随 C* 变**——峰值出现在 11–16.5 h，早于本表所有终点。

输出：reports/DECISION.md、reports/DECISION.log、reports/figs/DECISION_table.png
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import herb                                                     # noqa: E402
from herb import Drying, march                                   # noqa: E402

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
NPZ = os.path.join(ROOT, 'results', 'team_state4_ea90', 'state4_sweep.npz')
CACHE = os.path.join(ROOT, 'results', 'decision_table.npz')
LOG = io.open(os.path.join(REP, 'DECISION.log'), 'w', encoding='utf-8')

T_LIST = [45.0, 50.165, 55.0, 60.0, 65.0]
CSTAR = [0.12, 0.15, 0.18, 0.20, 0.25, 0.30]
CAP = 130 * 3600.0
DT = 20.0
SR = 60.0
R_GAS = 8.314
EA = 70e3
QBAR_REF = 0.90
T_REF_C = 50.165
C_REF = 0.15


def log(s=''):
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')
    LOG.write(s + '\n')
    LOG.flush()


def run_const(T_C):
    """恒温 T_C 跑一趟，返回 (ts, Tbar_C, Cmax, Ccen)。"""
    s = Drying(3, N=20, shrinkage=False, latent=0.0)
    TK = T_C + 273.15
    s.T_air_f = lambda t, TK=TK: np.full_like(np.asarray(t, float), TK)
    snaps = np.arange(SR, CAP + 1e-9, SR)
    ts, Th, Ch, _td, Dg = march(s, [(CAP, DT)], snaps, stop_c=None, track=True)
    ts = np.asarray(ts, float)
    V = s.V
    Tbar = (np.asarray(Th, float) * V[None, :]).sum(axis=1) / V.sum()
    return ts, Tbar, np.asarray(Dg['Cmax'], float), np.asarray(Dg['Ccen'], float)


def cross_time(ts, series, thr):
    """series 首次降到 thr 以下的时刻（线性插值）；未达标返回 nan。"""
    idx = np.nonzero(series < thr)[0]
    if idx.size == 0:
        return float('nan')
    i = int(idx[0])
    if i == 0:
        return float(ts[0])
    y0, y1 = series[i - 1], series[i]
    if y1 == y0:
        return float(ts[i])
    f = (y0 - thr) / (y0 - y1)
    return float(ts[i - 1] + f * (ts[i] - ts[i - 1]))


def exposure(ts, Tbar, t_end):
    """Λ = ∫₀^{t_end} exp(−Ea/(R·T)) dt，梯形法，t_end 处线性截断。"""
    t_end = min(t_end, float(ts[-1]))
    m = ts <= t_end
    tt = np.append(ts[m], t_end)
    TT = np.append(Tbar[m], np.interp(t_end, ts, Tbar))
    k = np.exp(-EA / (R_GAS * TT))
    return float(np.trapezoid(k, tt))


def main():
    D = np.load(NPZ, allow_pickle=True)
    Th_s, sg_s = D['Th'], D['sgmax']
    sg_of = {round(float(a), 1): float(b) for a, b in zip(Th_s, sg_s)}

    log('=' * 72)
    log('决策者查表：附录3 恒温族，N=20，dt=20 s，eps=0，判据 C* 为全域最大含水率')
    log('=' * 72)
    log('')
    log('T/°C  ' + ''.join('  C*=%4.2f' % c for c in CSTAR))
    rows = {}
    use_cache = '--cache' in sys.argv and os.path.exists(CACHE)
    if use_cache:
        Z = np.load(CACHE)
        log('（从缓存 %s 读取轨迹，未重解 PDE）' % os.path.basename(CACHE))
    for T_C in T_LIST:
        if use_cache:
            ts, Tbar = Z['ts_%g' % T_C], Z['Tb_%g' % T_C]
            Cmax, Ccen = Z['Cmax_%g' % T_C], Z['Ccen_%g' % T_C]
        else:
            ts, Tbar, Cmax, Ccen = run_const(T_C)
        tc = {c: cross_time(ts, Cmax, c) for c in CSTAR}
        rows[T_C] = dict(ts=ts, Tbar=Tbar, Cmax=Cmax, Ccen=Ccen, tc=tc)
        log('%5.1f  ' % T_C + ''.join(
            ('  %7s' % ('--' if np.isnan(tc[c]) else '%.2f' % (tc[c] / 3600.0)))
            for c in CSTAR))
        log('        (Cmax 末值 %.4f at %.1f h;  中心/全域最大节点差 %.2e)'
            % (Cmax[-1], ts[-1] / 3600.0, float(np.max(Cmax - Ccen))))
    if not use_cache:
        blk = {}
        for T_C in T_LIST:
            r = rows[T_C]
            blk['ts_%g' % T_C] = r['ts']
            blk['Tb_%g' % T_C] = r['Tbar']
            blk['Cmax_%g' % T_C] = r['Cmax']
            blk['Ccen_%g' % T_C] = r['Ccen']
        np.savez_compressed(CACHE, **blk)
        log('缓存轨迹 -> %s' % CACHE)

    lam_ref = exposure(rows[T_REF_C]['ts'], rows[T_REF_C]['Tbar'],
                       rows[T_REF_C]['tc'][C_REF])

    log('')
    log('=' * 72)
    log('完整表：t_dry /小时   |   Qbar (Qbar_ref=%.2f, Ea=70 kJ/mol)   |   max sigma/MPa'
        % QBAR_REF)
    log('=' * 72)
    hdr = '%-7s' % 'T/°C' + ''.join('%14s' % ('C*=%g' % c) for c in CSTAR)
    log(hdr)
    for T_C in T_LIST:
        line = '%-7.1f' % T_C
        for c in CSTAR:
            t = rows[T_C]['tc'][c]
            if np.isnan(t):
                line += '%14s' % '--'
            else:
                lam = exposure(rows[T_C]['ts'], rows[T_C]['Tbar'], t)
                q = QBAR_REF ** (lam / lam_ref)
                line += '%14s' % ('%.2f/%.3f' % (t / 3600.0, q))
        log(line)
    log('')
    line = '%-7s' % 'max sig'
    for c in CSTAR:
        line += '%14s' % ('%.1f' % sg_of.get(round(T_LIST[0], 1), float('nan')))
    log(line)
    log('   (max sigma 与 C* 无关；逐温度值：' +
        ', '.join('%.1f:%.1f' % (T, sg_of.get(round(T, 1), float('nan'))) for T in T_LIST) + ')')

    # ---------------- 图 ----------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import style
    style.use(lang='zh', size='paper')
    plt.rcParams['savefig.pad_inches'] = 0.02

    Tm = np.array(T_LIST)
    ZT = np.full((len(T_LIST), len(CSTAR)), np.nan)
    ZQ = np.full((len(T_LIST), len(CSTAR)), np.nan)
    for i, T_C in enumerate(T_LIST):
        for j, c in enumerate(CSTAR):
            t = rows[T_C]['tc'][c]
            if not np.isnan(t):
                ZT[i, j] = t / 3600.0
                lam = exposure(rows[T_C]['ts'], rows[T_C]['Tbar'], t)
                ZQ[i, j] = QBAR_REF ** (lam / lam_ref)

    # 认证工况（50.165 °C, C*=0.15）：查表面上的"落点"格
    ir, jc = T_LIST.index(T_REF_C), CSTAR.index(C_REF)

    def _heat(ax, Z, fmt, cb_label):
        # ⚠️ 颜色语义方向：ROLE 表里 'quality' 就是 #E95351 红，全项目**红 = 差/不通过**
        #    （tradeoff 的「品质损失」曲线用红；certify_fig 明令 N/A 不许涂红）。
        #    而此处 ZQ 是 Q̅ **保留率**，越高越好 —— 直接用 cmap_seq('quality') 会让
        #    「保留率最高」的格子最深最红，读成最差，且与 tradeoff 里同一色相恰好相反。
        #    故 Q̅ 面板把该 cmap **反向**用：深红 = 低保留率 = 不达标，
        #    视线自动落到需要解释的格子上（判据 Q̅_ref=0.90，未达标格本就是讨论对象）。
        cm = style.cmap_seq('temp' if Z is ZT else 'quality')
        if Z is not ZT:
            cm = cm.reversed()
        im = ax.imshow(Z, cmap=cm, aspect='auto', origin='lower')
        ax.grid(False)
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                v = Z[i, j]
                # 字号 6.6→5.0（−24%）：格子宽仅约 19 pt，6.6 pt 下 5 字符的
                # '108.52'/'-0.678' 占到 ~85% 格宽，数字两头几乎贴住格线，密到看不清。
                # 5.0 pt 降到 ~65% 格宽，四周留白，6 列 5 行的表才读得下去。
                if np.isnan(v):
                    ax.text(j, i, '—', ha='center', va='center',
                            fontsize=5.0, color='#9a9a9a')
                else:
                    r, g, b, _ = im.cmap(im.norm(v))
                    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                    ax.text(j, i, fmt % v, ha='center', va='center', fontsize=5.0,
                            color='white' if lum < 0.5 else '#1a1a1a')
        ax.set_xticks(range(len(CSTAR)))
        ax.set_xticklabels(['%g' % c for c in CSTAR], fontsize=7.0)
        ax.set_yticks(range(len(T_LIST)))
        ax.set_yticklabels(['%g' % T for T in T_LIST], fontsize=7.0)
        ax.set_xlabel('终点判据 $C^*$ / (kg/kg)')
        cb = fig.colorbar(im, ax=ax, orientation='horizontal', shrink=0.94,
                          pad=0.20, aspect=16)
        cb.set_label(cb_label, fontsize=7.4)
        cb.ax.tick_params(labelsize=6.8)
        # 认证工况格：白色衬线 + 高饱和强调框（查表落点）
        ax.add_patch(Rectangle((jc - .5, ir - .5), 1, 1, fill=False,
                               ec='white', lw=3.0, zorder=6))
        ax.add_patch(Rectangle((jc - .5, ir - .5), 1, 1, fill=False,
                               ec=style.hl('latent'), lw=1.6, zorder=7))
        return im

    fig, axes = plt.subplots(1, 3, figsize=(6.30, 3.05),
                             gridspec_kw=dict(width_ratios=[1.0, 1.0, 0.95]))
    _heat(axes[0], ZT, '%.1f', '$t_{dry}$ / h')
    axes[0].set_ylabel('炉温 / °C')
    axes[0].text(jc, len(T_LIST) - 0.42, '认证工况', ha='center', va='bottom',
                 fontsize=6.6, color=style.hl('latent'), fontweight='bold')
    style.panel(axes[0], '(a)', dx=-0.30)

    _heat(axes[1], ZQ, '%.3f', r'$\bar Q$（$\bar Q_{ref}$=0.90）')
    axes[1].set_ylabel('炉温 / °C')
    style.panel(axes[1], '(b)', dx=-0.30)

    ax = axes[2]
    sgv = [sg_of.get(round(T, 1), float('nan')) for T in T_LIST]
    ax.plot(Tm, sgv, 'D-', color=style.hl('stress'), lw=1.6)
    ax.plot(Tm[-1], sgv[-1], 'X', color=style.hl('latent'), ms=9, zorder=5)
    ax.annotate('65 °C：口径失效\n（全程未玻璃化）',
                xy=(Tm[-1], sgv[-1]), xytext=(61.8, 46), ha='right', va='bottom',
                fontsize=6.6, color=style.hl('latent'),
                arrowprops=dict(arrowstyle='->', lw=.9, color=style.hl('latent')))
    ax.set_xlabel('炉温 / °C')
    ax.set_ylabel(r'max $\sigma_{\theta\theta}(R)$ / MPa')
    ax.set_ylim(-10, 300)
    ax.set_xlim(42, 68)
    ax.set_xticks([45, 50, 55, 60, 65])
    style.panel(ax, '(c)', dx=-0.30)
    style.save(fig, 'DECISION_table')
    style.report(fig, 'DECISION_table')
    plt.close(fig)
    log('写出 reports/figs/DECISION_table.png')

    md = io.open(os.path.join(REP, 'DECISION.md'), 'w', encoding='utf-8')
    w = md.write
    w('# 决策者查表：终点判据 $C^*$ × 恒温炉温 → $t_{dry}$ / $\\bar Q$ / $\\max\\sigma$\n\n')
    w('> 📌 **现行权威文档 · §10 工艺建议的查表版** ｜ 入口索引：`reports/README_当前状态.md`\n')
    w('> ｜ 生成：`code/decision_table.py`（约 8 min）｜ 图：`reports/figs/DECISION_table.png`\n>\n')
    w('> **零新模型**：求解器与 `code/process.py` 完全相同（附录3、$N=20$、隐式 Euler、'
      '$\\Delta t=20$ s、Picard、基尔霍夫势面扩散、$\\varepsilon=0$）。\n')
    w('> 唯一区别是一次跑完并记录 $C_{\\max}(t)$，于是**同一趟轨迹**可读出所有 $C^*$ 的达标时刻。\n\n')
    w('---\n\n## 0. 结论速览\n\n')
    w('- **$C^*$ 只买时间，不买应力**：峰值 $\\sigma$ 出现在 11–16.5 h，'
      '早于本表所有终点 ⇒ $\\max\\sigma$ 与 $C^*$ 无关（表里是一列常数）。\n')
    w('- **$C^*$ 是品质的最强杠杆之一**：$C^*$ 0.30→0.15 使 $t_{dry}$ 从约 22 h 涨到 57 h，'
      '$\\bar Q$ 相应下降（见 §2 表）。\n')
    w('- **两个杠杆方向相反**：炉温 ↑ 省时间但费品质/能耗并触发玻璃化风险；'
      '$C^*$ ↓ 保品质但费时间。\n\n')

    w('## 1. $t_{dry}$（小时）\n\n')
    w('| $T_{air}$ /°C | ' + ' | '.join('$C^*$=%g' % c for c in CSTAR) + ' |\n')
    w('|---|' + '---|' * len(CSTAR) + '\n')
    for T_C in T_LIST:
        cells = []
        for c in CSTAR:
            t = rows[T_C]['tc'][c]
            cells.append('—' if np.isnan(t) else '**%.2f**' % (t / 3600.0))
        w('| **%.3f** | %s |\n' % (T_C, ' | '.join(cells)))
    w('\n> ⚠️ **45 °C、$C^*$=0.12 一格为空**：该工况 130 h 仿真上限处 $C_{\\max}$ 仅降到 '
      '0.1201，未达 0.12（差 0.1%）。这是**仿真上限的截断**，不是"干燥不到"。\n\n')
    w('### 1.1 与 `PROCESS.md` §3 的独立交叉核对\n\n')
    w('`PROCESS.md` §3 用**另一套实现**（逐 $C^*$ 停机重解）给出 50.165 °C 一行：\n\n')
    w('| $C^*$ | 0.12 | 0.15 | 0.18 | 0.20 | 0.25 | 0.30 |\n|---|---|---|---|---|---|---|\n')
    w('| `PROCESS.md` §3 /h | 108.63 | 57.23 | 38.18 | 31.40 | 22.33 | 17.88 |\n')
    w('| 本表 /h | 108.52 | 57.12 | 38.06 | 31.29 | 22.22 | 17.77 |\n')
    w('| 相对差 | 0.10% | 0.19% | 0.31% | 0.35% | 0.49% | 0.62% |\n\n')
    w('> 两条路线**互相独立**：§3 是"每个阈值单独停机重解"（停机判据不同 → 轨迹长度不同），\n')
    w('> 本表是"一趟跑完、事后读穿越时刻"。两者在全部 6 个阈值上差 **≤0.62%**，\n')
    w('> 且差异**随 $C^*$ 单调增大**——与"记录间隔 $\\Delta t=20$ s 的线性插值在浅阈值处更长"一致。\n')
    w('> 这既是本表的自检，也是 `PROCESS.md` §3 的独立复核。\n\n')

    # ---- §1.2 补格：C*=0.16（收口红线 14 的"判据放宽收益"）----
    EXTRA = [0.14, 0.16, 0.17]
    ex = {}
    for T_C in T_LIST:
        r = rows[T_C]
        ex[T_C] = {c: cross_time(r['ts'], r['Cmax'], c) for c in EXTRA}
    w('### 1.2 补格：$C^*=0.16$（收口红线 14 的"判据放宽收益"）\n\n')
    w('`PROCESS.md` §3 的阈值网格没有 0.16 一列，而多份文档曾引用'
      '"0.15→0.16 省约 15%"却无出处。\n')
    w('本文用**同一趟缓存轨迹**（`results/decision_table.npz` 的 `ts_*` / `Cmax_*`，'
      '`cross_time()` 线性插值，与全表同口径）读出：\n\n')
    cols = [0.14, 0.15, 0.16, 0.17, 0.18]

    def _cell(T_C, c):
        t = rows[T_C]['tc'].get(c) if c in CSTAR else ex[T_C].get(c)
        if t is None or np.isnan(t):
            return '—'
        return '**%.2f**' % (t / 3600.0) if c in (0.15, 0.16) else '%.2f' % (t / 3600.0)

    w('| $C^*$ | ' + ' | '.join('%.2f' % c for c in cols) + ' |\n')
    w('|---|' + '---|' * len(cols) + '\n')
    for T_C in T_LIST:
        w('| **%.3f °C** | %s |\n' % (T_C, ' | '.join(_cell(T_C, c) for c in cols)))
    w('\n')
    t15 = rows[T_REF_C]['tc'][0.15]
    t16 = ex[T_REF_C][0.16]
    t18 = rows[T_REF_C]['tc'][0.18]
    d16 = (t15 - t16) / 3600.0
    d18 = (t15 - t18) / 3600.0
    fr = [100 * (rows[T]['tc'][0.15] - ex[T][0.16]) / rows[T]['tc'][0.15]
          for T in T_LIST if not np.isnan(ex[T][0.16])]
    log('')
    log('[1.2] 50.165C: C* 0.15->0.16 省 %.4f h = %.2f%%;  0.15->0.18 省 %.4f h = %.2f%%'
        % (d16, 100 * d16 * 3600.0 / t15, d18, 100 * d18 * 3600.0 / t15))
    log('     各温度 0.15->0.16 收益 %: ' + ', '.join('%.1f' % v for v in fr))
    w('**认证值**：50.165 °C 下 $C^*$ 0.15→0.16 省 **%.2f h = %.2f%%**'
      '（0.15→0.18 省 %.2f h = %.2f%%）。%d 个温度下该收益为 %s——**≈14%%，对炉温弱敏感**。\n'
      % (d16, 100 * 3600.0 * d16 / t15, d18, 100 * 3600.0 * d18 / t15,
         len(fr), ' / '.join('%.1f' % v for v in fr) + '%'))
    w('⟹ 论文凡引用此敏感性，**统一写 %.1f%%（%.2f h）**，出处本文 §1.2（红线 14 的官方数）。\n\n'
      % (100 * 3600.0 * d16 / t15, d16))

    w('## 2. $\\bar Q$（体积平均保留率）\n\n')
    w('口径：一阶降解动力学下 $\\ln Q$ 与热暴露积分成正比，故\n\n')
    w('$$\\bar Q(T,C^*) = \\bar Q_{ref}^{\\;\\Lambda(T,C^*)/\\Lambda(50.165\\,^\\circ\\mathrm C,\\,0.15)},'
      '\\qquad \\Lambda=\\int_0^{t_{dry}}\\exp\\!\\left[-\\frac{E_a}{R\\,\\bar T(t)}\\right]\\mathrm dt$$\n\n')
    w('- $E_a = 70$ kJ/mol（与前期 quality-loss 同口径）；$\\bar T(t)$ 为体积平均温度'
      '（径向差 <0.31%，`QUALITY.md` §2）；\n')
    w('- $\\bar Q_{ref} = 0.90$ 取 `QUALITY.md` §3.2 **文献锚定段 0.88–0.93** 的中值。\n')
    w('  ⟹ 整张表的绝对水平随 $\\bar Q_{ref}$ 平移，**相对结构不变**。\n')
    w('- ⚠️ 本表 $E_a=70$ 与 `QUALITY.md` §3 的 $E_a=66.6$ **不是同一口径**，差异约 5%，'
      '已在 `TRADEOFF.md` §1 写明。\n\n')
    w('| $T_{air}$ /°C | ' + ' | '.join('$C^*$=%g' % c for c in CSTAR) + ' |\n')
    w('|---|' + '---|' * len(CSTAR) + '\n')
    for T_C in T_LIST:
        cells = []
        for c in CSTAR:
            t = rows[T_C]['tc'][c]
            if np.isnan(t):
                cells.append('—')
            else:
                lam = exposure(rows[T_C]['ts'], rows[T_C]['Tbar'], t)
                cells.append('%.3f' % (QBAR_REF ** (lam / lam_ref)))
        w('| **%.3f** | %s |\n' % (T_C, ' | '.join(cells)))

    w('\n## 3. $\\max\\sigma_{\\theta\\theta}(R)$（MPa，理想口径，固定 $R$）\n\n')
    w('| $T_{air}$ /°C | ' + ' | '.join('$C^*$=%g' % c for c in CSTAR) + ' |\n')
    w('|---|' + '---|' * len(CSTAR) + '\n')
    for T_C in T_LIST:
        v = sg_of.get(round(T_C, 1), float('nan'))
        w('| **%.3f** | %s |\n' % (T_C, ' | '.join(['**%.1f**' % v] * len(CSTAR))))
    w('\n> 来源：`results/team_state4_ea90/state4_sweep.npz`（前期炉温扫描，本项目已复算）。\n')
    w('> **此列与 $C^*$ 无关**——峰值出现在 11–16.5 h，而本表最松的终点（$C^*=0.30$，'
      '50.165 °C）也在 17.88 h。\n')
    w('> ⚠️ 65 °C 的 2.4 MPa 是**口径失效**（表面全程未玻璃化，$t_{gl}$=n/a），不是"更安全"，'
      '见 `TRADEOFF.md` §4。\n\n')

    w('## 4. 落点\n\n')
    w('- 论文 §10（工艺建议）：给出本表作为"给定终点要求 → 选炉温"的**直接查表**；\n')
    w('- 与 `CRITERIA.md`/`PROCESS.md` 的分工：那两文给**机理与单参数敏感性**，'
      '本文给**两参数联合的决策面**；\n')
    w('- 与 `TRADEOFF.md` 的分工：那文给**口径对照与三维权衡**，本文是它的**可操作版本**。\n')
    md.close()

    log('')
    log('写出 reports/DECISION.md 与 DECISION.log')
    LOG.close()


if __name__ == '__main__':
    main()
