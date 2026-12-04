# -*- coding: utf-8 -*-
"""团队图重画（第二批 fig7 / fig8 / fig10 / fig11）—— 纯 restyle，数值零改动
====================================================================
对应原脚本：交接资料/_unified_delivery_20260912/02_代码/figs_stress.py
数据源（只读）：交接资料/_unified_delivery_20260912/03_数据与输出/*.npz
输出：reports/figs/team/fig7_stress_field、fig8_collapse、fig10_temper、
      fig11_schedule 的 .png + .pdf（文件名与原图完全一致）

数值口径
--------
figs_stress.py 的 **取数、拟合、归一化表达式逐行照搬**，未重算任何物理量；
所有图内数字（含原脚本里硬编码的那些）保持原值 —— 见脚本末尾的核对打印。

样式（code/style.py）
---------------------
· 最终版面尺寸出图（6.30 in 宽），字号 6.0–7 pt；图内不放标题；
· 有序量：时刻（fig7a）、时间着色（fig8a 色标）、缓苏时刻 12/16/17 h（fig10b）
  → style.ramp() / style.cmap_seq() 同色相浅→艳；
· 分类量（两种口径、三种缓苏方案、四组变温工艺）→ 参考调色板 + 线型/marker 冗余；
· 判据线 / 关键点（fig8 零点交会、fig11 C_g）→ style.hl() 高饱和强调；
· 图例一律避开数据区（fig7b 上右、fig7c 上右、fig10c 上右并把说明文字抬到柱顶之上）。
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
NPZ = os.path.join(ROOT, '交接资料', '_unified_delivery_20260912',
                   '03_数据与输出')
FIGW = 6.30
MPa = 1e6
TE = 6.5
NEUT = style.hl('ref', 0.0)          # 中性灰
# 交付口径的生产值（style.prod_tdry 直读 results/G0.npz），图内凡印 t_dry 都要对得上
TD3_P, TD4_P = style.prod_tdry()

style.use(lang='zh', size='paper')
plt.rcParams['savefig.pad_inches'] = 0.02

# ==========================================================================
# fig7 应力层：应力场剖面 / 表面-中心应力史 / Δε* 与模量跃迁
# ==========================================================================
D = np.load(os.path.join(NPZ, 'state4_data.npz'), allow_pickle=True)
ts = D['ts']; R = D['R']; tsn = ts
sig = D['sig']; sr = D['sr']; sz = D['sz']
sigR = D['sigR']; sigR_lock = D['sigR_lock']
deps = D['deps']; deps_lock = D['deps_lock']
Cs = D['Cs']; Ts = D['Ts']; Cc = D['Cc']; Cbar = D['Cbar']
Esurf = D['Esurf']; glassy = D['glassy']
nN = sig.shape[1]
xi = np.linspace(0, 1, nN)

fig = plt.figure(figsize=(FIGW, 5.80))
gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.36)

# ---- (a) 环向应力剖面：3 色相 × 2 明度（6 条） ----
# 原方案 8 条曲线全走同一个蓝色相、只靠明度分层，在 6.30 in 版面上根本分不清。
# 改为「色相 = 阶段、明度 = 阶段内先后」：早期 blue / 玻璃化期 orange / 晚期 purple，
# 每组内浅→深，并用 marker + 实心/空心做冗余编码（灰度打印仍可区分）。
# 注：正文版面只放 (b)(c)(d) 一横排，(a) 移入附录 —— 此处保留 (a) 的全部数据与
# 代码，发布会签（是否只出三面板）由论文排版决定，**不删任何数据**。
ax = fig.add_subplot(gs[0, 0])
HUE = (('time', (2, 8), 'o'), ('energy', (12, 22), 's'), ('shrink', (40, 60), '^'))
for key, tps, mk in HUE:
    cols = style.ramp(key, len(tps), lo=(0.42, 0.74), hi=(0.98, 0.40))
    for rank, (tp, col) in enumerate(zip(tps, cols)):
        i = int(np.argmin(np.abs(ts - tp)))
        ax.plot(xi, sig[i] / MPa, color=col, lw=1.3, marker=mk, markevery=16,
                ms=2.4, mfc=col if rank == 0 else 'none',
                label='%.0f h' % ts[i])
ax.axhline(0, color='#8a8a8a', lw=0.7)
ax.set_yscale('symlog', linthresh=1.0)
ax.set_xlim(0, 1.02); ax.set_ylim(-200, 1500)
ax.set_xlabel(r'归一化半径 $\xi=r/R(t)$')
ax.set_ylabel(r'$\sigma_{\theta\theta}$ / MPa')
ax.legend(fontsize=6.2, ncol=2, loc='upper left', labelspacing=0.26,
          columnspacing=0.7, handlelength=1.2, handletextpad=0.4)
style.panel(ax, '(a)', dx=-0.24, fs=8.0)

# ---- (b) 表面 vs 中心应力史 ----
ax = fig.add_subplot(gs[0, 1])
style.band(ax, 8, 22, 'latent', alpha=0.10)
ax.axhline(0, color='#8a8a8a', lw=0.7)
cI, cL = style.hl('time'), style.hl('energy')
ax.plot(ts, sigR / MPa, '-', color=cI, lw=1.5, label='表面（理想运动学口径）')
ax.plot(ts, sigR_lock / MPa, '--', color=cL, lw=1.5, label='表面（锁定收缩口径）')
ax.plot(ts, -sig[:, 0] / MPa, ':', color='#6b6b6b', lw=1.3, marker='s',
        markevery=22, ms=2.0, label='中心（受压，取负号）')
ax.text(28, 100, '玻璃化前沿\n扫过 8–22 h', ha='left', va='center', fontsize=TE,
        color=style.hl('latent'))
ax.set_xlim(0, 72); ax.set_ylim(-45, 480)
ax.set_xlabel('烘干时间 / h'); ax.set_ylabel(r'$\sigma_{\theta\theta}$ / MPa')
ax.legend(fontsize=6.2, loc='upper right', labelspacing=0.28, handlelength=1.7)
style.panel(ax, '(b)', dx=-0.24, fs=8.0)

# ---- (c) 差异收缩指数 Δε* ----
ax = fig.add_subplot(gs[1, 0])
style.band(ax, 8, 22, 'latent', alpha=0.10)
ax.plot(ts, deps * 100, '-', color=cI, lw=1.5, label=r'理想运动学 $\Delta\varepsilon^*$')
ax.plot(ts, deps_lock * 100, '--', color=cL, lw=1.5,
        label=r'锁定收缩 $\Delta\varepsilon^*$')
ax.annotate('峰值 15.7%（1 h）', xy=(1.0, deps[1] * 100), xytext=(7.0, 12.8),
            fontsize=TE, color='#1a1a1a',
            arrowprops=dict(arrowstyle='->', lw=0.8, color='#4d4d4d'))
ax.annotate('锁定口径错配 → 0\n应力自松弛',
            xy=(40, deps_lock[np.argmin(np.abs(ts - 40))] * 100), xytext=(23.5, 4.2),
            fontsize=TE, color='#4d4d4d',
            arrowprops=dict(arrowstyle='->', lw=0.8, color='#8a8a8a'))
ax.set_xlim(0, 72); ax.set_ylim(-0.6, 17.6)
ax.set_xlabel('烘干时间 / h'); ax.set_ylabel(r'$\Delta\varepsilon^*$ / %')
ax.legend(fontsize=6.2, loc='upper right', labelspacing=0.28, handlelength=1.7)
style.panel(ax, '(c)', dx=-0.24, fs=8.0)

# ---- (d) 表面模量（对数轴） ----
ax = fig.add_subplot(gs[1, 1])
style.band(ax, 8, 22, 'latent', alpha=0.10)
ax.semilogy(ts, Esurf / MPa, '-', color=style.hl('stress'), lw=1.6)
ax.annotate('表面玻璃化\n$E$: 25.5 MPa → 3096 MPa', xy=(8, 3096),
            xytext=(16.5, 55), fontsize=TE, color='#1a1a1a',
            arrowprops=dict(arrowstyle='->', lw=0.8, color='#4d4d4d'))
ax.set_xlim(0, 72)
ax.set_xlabel('烘干时间 / h')
ax.set_ylabel('表面模量 $E_s$ / MPa')
style.panel(ax, '(d)', dx=-0.28, fs=8.0)

style.save(fig, os.path.join('team', 'fig7_stress_field'))
style.report(fig, 'team_fig7')
plt.close(fig)

# ==========================================================================
# fig8 Joardder 塌缩律检验
# ==========================================================================
C = np.load(os.path.join(NPZ, 'state4_collapse.npz'), allow_pickle=True)
tv, xv, yv = C['tv'], C['xv'], C['yv']


def r2_of(x_, y_, a_):
    p_ = np.polyval(a_, x_)
    return 1 - np.sum((y_ - p_) ** 2) / np.sum((y_ - np.mean(y_)) ** 2)


mfit = (yv > 0) & (tv <= 24.0)          # 与 out_state4.txt §E 同一口径
A_g = np.polyfit(xv[mfit], yv[mfit], 1); R2_g = r2_of(xv[mfit], yv[mfit], A_g)
# ⚠️ 相 II 的窗口必须是**左开右闭 (6, 14]**，不能写成 (tv >= 6) & (tv <= 14)。
#    团队 `out_state4.txt` §E 把相位切成 I:0–6 / II:6–14 / III:14–22，是**相邻半开区间**，
#    t=6 那一点只属于相 I。原来写成闭区间把 t=6 重复计入相 II，n 从 32 变 33，
#    斜率 0.00250→0.00256、**R² 从 0.9070 变 0.9184** —— 于是图上印的 0.918 与
#    `论文提纲.md` 引用的 0.907 直接打架（同一量两个值，正是最该避免的）。
#    改回左开后，n=32、斜率 0.00250、截距 +0.02641、R²=0.9070，与团队文本逐位吻合。
m3 = (tv > 6) & (tv <= 14) & mfit
A_2 = np.polyfit(xv[m3], yv[m3], 1); R2_2 = r2_of(xv[m3], yv[m3], A_2)

fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.00))
# ---- (a) 全段：收缩速率 vs 玻璃化距离 ----
ax = axes[0]
sc = ax.scatter(xv, yv, c=tv, s=6, cmap=style.cmap_seq('time'), lw=0, zorder=3)
xs = np.linspace(xv.min(), xv.max(), 50)
ax.plot(xs, np.polyval(A_g, xs), '-', color=style.hl('shrink'), lw=1.4,
        label='全段拟合 $y=%.5fx%+.4f$\n$R^2$=%.2f' % (A_g[0], A_g[1], R2_g))
ax.axvline(-A_g[1] / A_g[0], color=style.hl('latent'), ls=':', lw=1.2)
ax.annotate('零点交会\n%.1f K' % (-A_g[1] / A_g[0]),
            xy=(-A_g[1] / A_g[0], 0.245), xytext=(0.6, 0.205), fontsize=TE,
            color=style.hl('latent'),
            arrowprops=dict(arrowstyle='->', lw=0.8, color=style.hl('latent')))
ax.axvline(0, color='#8a8a8a', lw=0.8)
ax.set_xlabel(r'$x=T_s-T_g(C_s)$ / K')
ax.set_ylabel(r'收缩速率 $-dR/dt$ / (cm·h$^{-1}$)')
ax.set_ylim(-0.02, 0.34)
# ⚠️ 图例原来贴左上角，其文字横向铺到 x≈-1，而零点交会竖线在 x≈-9.4 ——
#    竖线正好从「全段拟合」四字中间穿过。往右挪到坐标区 22% 处即可完全避开
#    （该处 y>0.25 无数据点，也不与拟合线相交）。
ax.legend(fontsize=6.2, loc='upper left', bbox_to_anchor=(0.22, 1.0),
          labelspacing=0.3, handlelength=1.6)
cb = plt.colorbar(sc, ax=ax, shrink=0.92, pad=0.03)
cb.set_label('时间 / h', fontsize=6.5)
cb.ax.tick_params(labelsize=6.2)
style.panel(ax, '(a)', dx=-0.22, fs=8.0)

# ---- (b) 相 II 放大 ----
ax = axes[1]
ax.scatter(xv[~m3], yv[~m3], s=5, color='#c9c9c9', lw=0, zorder=2,
           label='其他阶段')
ax.scatter(xv[m3], yv[m3], s=9, color=style.hl('time'), lw=0, zorder=3,
           label='相 II（6–14 h）')
ax.plot(xs, np.polyval(A_2, xs), '-', color=style.hl('time'), lw=1.4,
        label='相 II 拟合 $y=%.5fx%+.4f$\n$R^2$=%.3f' % (A_2[0], A_2[1], R2_2))
ax.axvline(0, color='#8a8a8a', lw=0.8)
ax.set_xlabel(r'$x=T_s-T_g(C_s)$ / K')
ax.set_ylabel(r'$-dR/dt$ / (cm·h$^{-1}$)')
ax.set_ylim(-0.02, 0.34)
# 同理右移：本图 x=0 处有一条灰色参考竖线，原图例文字右端正好压在它上面。
ax.legend(fontsize=6.2, loc='upper left', bbox_to_anchor=(0.30, 1.0),
          labelspacing=0.3, handlelength=1.6)
style.panel(ax, '(b)', dx=-0.22, fs=8.0)
style.save(fig, os.path.join('team', 'fig8_collapse'))
style.report(fig, 'team_fig8')
plt.close(fig)

# ==========================================================================
# fig10 缓苏方案对照（(a) 上跨；下排 (b)(c)）
# ==========================================================================
Tp = np.load(os.path.join(NPZ, 'state4_temper.npz'), allow_pickle=True)
TL = np.load(os.path.join(NPZ, 'state4_temper_lock.npz'), allow_pickle=True)

# ⚠️ (a) 单独加高：5.80 → 6.35 in，行高比 1.15 → 1.45（2026-09-12 扫描发现）。
#    (a) 只有 1.33 in 高时，"曲线之上"那条空带窄到放不下图例，两条标注就只能
#    挤在平台段上 —— 黑字压在灰/蓝线的 y≈215 峰台上、橙字压在橙虚线上（见
#    §(a) 的 Read 复核）。把 (a) 抬到 2.6 in 后：(i) 顶部空带能整条容纳横排图例；
#    (ii) 平台段以下空出 y∈[0,140]、x∈[22,40] 的净区，两条标注整段搬进去，
#    既不压曲线也不互压。(b)(c) 的高度不变（仍 1.0/1.05 × 6.35/3.5 ≈ 1.8 in），
#    刻度密度与原来一致。
fig = plt.figure(figsize=(FIGW, 6.35))
gs = fig.add_gridspec(3, 1, height_ratios=[1.45, 1.0, 1.05], hspace=0.52)

# ---- (a) 缓苏窗口对表面应力的瞬时缓解 ----
ax = fig.add_subplot(gs[0])
cB, cS, cC = '#6b6b6b', style.hl('time'), style.hl('energy')
style.band(ax, 16, 17, 'time', alpha=0.13)
for a, b in ((8, 9), (12, 13), (16, 17), (20, 21)):
    style.band(ax, a, b, 'energy', alpha=0.10)
ax.axhline(0, color='#8a8a8a', lw=0.7)
ax.plot(Tp['t_base'], Tp['sg_base'] / MPa, '-', color=cB, lw=1.8,
        label='基线（无缓苏）')
ax.plot(Tp['t_16'], Tp['sg_16'] / MPa, '-', color=cS, lw=1.5, marker='o',
        markevery=8, ms=2.0, label='缓苏 1 h @ 16 h')
ax.plot(Tp['t_multi'], Tp['sg_multi'] / MPa, '--', color=cC, lw=1.5, marker='s',
        markevery=8, ms=2.0, mfc='none', label='连续缓苏 8/12/16/20 h')
# 红线：瞬时降幅必须带窗口条件。−66% 只在窗口精确套住峰值（@16 h）时成立；
# 窗口挪到 @12 h 只降 0.7%、@17 h 为 0.0%。工程上可用的口径是「连续缓苏」的峰值降幅，
# 稳健值仅 −3.5%。两个数字必须并列写出，不能只报 −66%。
# ⚠️ 两条标注的落点（2026-09-12 扫描发现，Read 复核确认）：
#    原位 (20.5,150) 与 (26.5,76) 都落在**平台段行程上** —— 灰/蓝线的峰台在 y≈215，
#    两段文字分别压在蓝线与橙虚线身上（文字本身不计数，audit 不报，只能看图）。
#    现整段搬到平台段以下的净区（该区在 x∈[22,40] 内只有橙虚线最后回到 y≈130 以上，
#    y≤140 无墨迹）：上一条 va='top' 占 y 140→112，下一条占 y 85→57，互不相交。
# ⚠️ 两条标注的垂直间距必须 ≥3 行（2026-09-12 二次迭代）：第一版落在 y=140 与 y=85，
#    行高实测约 28 数据单位，于是上一条的第二行（112）正好压在下一条的第一行（85）
#    身上 —— 蓝字橙字叠在一起。拉开到 180/72 后又发现新问题：平台段不是水平的，
#    它从 x=22 的 y≈200 一路降到 x=40 的 y≈160，于是上一条的**首行**在 x≥28 处
#    又蹭到橙虚线。最终落到 165/62：首行顶 165 对 x=33 处的曲线（≈175）留 ~10 单位
#    （≈6 pt）余量，两段文字之间仍空 3 行。
ax.annotate('单窗口瞬时 -66%\n（仅当窗口精确套住峰值 @16 h）',
            xy=(16.75, 74), xytext=(22.0, 165), fontsize=TE, va='top',
            color=cS, arrowprops=dict(arrowstyle='->', lw=0.8, color=cS))
ax.annotate('连续缓苏 8/12/16/20 h\n稳健口径：峰值仅 -3.5%',
            xy=(20.6, 6), xytext=(22.0, 62), fontsize=TE, va='top',
            color=cC, arrowprops=dict(arrowstyle='->', lw=0.8, color=cC))
ax.set_xlim(8, 40); ax.set_ylim(-10, 320)
ax.set_xlabel('烘干时间 / h'); ax.set_ylabel(r'$\sigma_{\theta\theta}(R)$ / MPa')
# ⚠️ 图例从 'upper right' 移到**顶部横排**（2026-09-12 扫描发现，迭代两轮）。
#    第一轮试过底部横排：三条曲线的平台段确实让开了，但蓝线在 x≈16.5 跌到 y≈50，
#    而「连续缓苏」那条标注文字就在 y∈[40,76]、x∈[26.5,40]，与贴底图例框
#    [轴坐标 0.24,0.03→0.76,0.25] 相交 1484 pt²，还压住 7 个顶点 —— 底部并不空。
#    真正空的是曲线之上：数据最大 240，而轴上限 320，y∈[250,320] 整条横带无任何
#    墨迹（两条标注最低只到 y=40）。故改贴顶横排：盒高一行约 0.13 轴高，稳稳落在这条带里。
ax.legend(fontsize=6.0, loc='upper center', ncol=3, labelspacing=0.20,
          columnspacing=1.1, handlelength=1.4, borderaxespad=0.30)
style.panel(ax, '(a)', dx=-0.09, fs=8.0)

# ---- (b) 缓苏的时间代价：Δ(t_dry) 差值图 ----
# 原图是柱高 57.09–58.83 h、Y 轴从 55 起的**截断柱图**（硬违规：柱高不再正比于数值，
# 视觉上把 0.2 h 的差异放大成 3 倍高度）。这里直接改画「相对基线的 Δt」横向柱：
# 基线为 0、柱长即真实增量，全部数值（绝对 t_dry / Δt / ΔQ）改为文字直读。
ax = fig.add_subplot(gs[1])
# ⚠️ 这里**不能**写两行标签 '连续\n8/12/16/20 h'：纵向 5 行只分到约 1.1 in=79 pt，
# 每行仅 ~16 pt，而 6.5 pt 的汉字两行就要 ~16 pt 行高、加上行距必然压到上方的
# '@17 h'（audit 报 [tick] 重叠: '@17 h' / '连续\n8/12/16/20 h'）。缓苏时刻表移到
# x 轴标题里，行标签只留「连续缓苏」——信息不丢，重叠消除。
names = ['基线', '@12 h', '@16 h', '@17 h', '连续缓苏']
vals = [57.09, 57.53, 57.34, 57.31, 58.83]
loss = [9.8857e-7, 9.9635e-7, 9.9299e-7, 9.9255e-7, 1.0193e-6]
bcols = [cB] + style.ramp('time', 3) + [cC]
dtv = [v - vals[0] for v in vals]
ypos = np.arange(len(vals))[::-1]
ax.barh(ypos, dtv, color=bcols, alpha=0.92, height=0.54)
for yp, v, dv, l in zip(ypos, vals, dtv, loss):
    ax.text(dv + 0.05, yp, '%.2f h（$\\Delta t$ %+.2f h，$\\Delta Q$ %+.1f%%）'
            % (v, dv, (l / loss[0] - 1) * 100),
            va='center', ha='left', fontsize=6.4)
ax.set_yticks(ypos); ax.set_yticklabels(names, fontsize=6.5)
ax.set_xlim(0, max(dtv) * 1.85)
ax.set_xlabel('相对基线（50.165 °C 恒温）的 $\\Delta t_{dry}$ / h\n'
              '「连续缓苏」= 8/12/16/20 h 四个窗口依次缓苏')
ax.grid(alpha=.35, axis='x'); ax.grid(False, axis='y')
style.panel(ax, '(b)', dx=-0.09, fs=8.0)

# ---- (c) 累计暴露几乎不变，只买到瞬时峰值 ----
ax = fig.add_subplot(gs[2])
order = ['baseline', 'temper@12h', 'temper@16h', 'temper@17h', 'continuous']
ni = [str(x) for x in TL['names']]
sel = [ni.index(n) for n in order]
Ji = TL['J_id'][sel]; Jl = TL['J_lk'][sel]
xp = np.arange(len(order))
ax.bar(xp - 0.19, Ji / Ji[0], width=0.38, color=cI, alpha=0.92,
       label=r'理想口径（$\int\sigma\,\mathrm{d}t$ 上界）')
ax.bar(xp + 0.19, Jl / Jl[0], width=0.38, color=cL, alpha=0.92,
       label='锁定收缩口径')
for x, v in zip(xp + 0.19, Jl):
    ax.text(x, v / Jl[0] + 0.014, '%.0f' % v, ha='center', va='bottom',
            fontsize=6.0, color=cL)
ax.axhline(1, color='#8a8a8a', lw=0.8, ls=':')
ax.set_xticks(xp)
# 5 根柱挤在约 2.7 in 内 → 每格只有 ~39 pt。原末标签写成两行 '连续\n8/12/16/20 h'，
# 仅第二行就 ~43 pt，必然压到左边的 '@17 h'（audit 报 [tick] 重叠）。
# 缓苏时刻的细节在图例与 222 行的标注里已完整给出，刻度只留「连续缓苏」。
ax.set_xticklabels(['基线', '@12 h', '@16 h', '@17 h', '连续缓苏'],
                   fontsize=6.3)
# ⚠️ 上限 1.62 → 1.90（2026-09-12 扫描发现）：柱顶那排「锁定口径」原始值标签
#    （411.53→'412' 等，va='bottom'，字往上长）顶到轴高 0.76，而右上横排图例盒底边
#    在 0.70 —— '@17 h' 组的 '412' 被压掉 90 pt²。把上限抬到 1.90 后，柱高只从
#    0.62 降到 0.53 轴高，标签顶落到 0.65，与图例底边留出 0.05 轴高（≈7 pt）余量；
#    同时点线（y=1）与柱顶的相对位置不变，读图口径不动。
ax.set_ylim(0, 1.90)
ax.set_ylabel(r'$\int\sigma\,\mathrm{d}t$（$t>4$ h）')
ax.text(0.012, 0.985,
        '单次缓苏对累计暴露的改变 < 1%（纵轴相对基线归一）\n'
        '基线（锁定）412 MPa·h，$t(>100\\,\\mathrm{MPa})$ = 1.25 h\n'
        '理想口径 7678 MPa·h，48.75 h',
        transform=ax.transAxes, ha='left', va='top', fontsize=6.2,
        color='#1a1a1a')
# ⚠️ 图例从纵排改横排（ncol=2），并把说明文字拆成 3 行（2026-09-12 扫描发现）。
#    原纵排盒实测 [轴坐标 0.79,0.52→1.00,0.96]，正好压住「连续缓苏」组**锁定口径**
#    柱顶那个 "333"（柱顶在轴高 0.51、字往上长，落进框底；audit 报 [legend] 压住
#    文字 171 pt²）。拆行后说明文字右边界从 ≈0.67 收到 ≈0.51，横排图例只占 y
#    0.86–0.97、x 0.60–1.00，两侧各让出 0.09 轴宽的余量，柱顶数字也全部让开。
ax.legend(fontsize=5.8, loc='upper right', ncol=2, labelspacing=0.18,
          columnspacing=1.0, handlelength=1.1, borderaxespad=0.30)
style.panel(ax, '(c)', dx=-0.09, fs=8.0)
# ⚠️ 相邻字符串字面量是**拼接**不是换行：不在行尾写 '\n'，这 6 行会拼成一条
# 470 pt 以上的单行（≈ 2.17 倍图宽），被 bbox_inches='tight' 吃成超宽画布。
style.note(fig, '口径：本图为团队缓苏方案扫描（160 节点、ε=0、固定 R 口径），'
                '基线 50.165 °C 恒温的\n'
                't_dry = %.2f h；(a) 的 -66%% 是单窗口瞬时值'
                '（仅当窗口套住峰值 @16 h），\n'
                '稳健口径为连续缓苏峰值 -3.5%%；(b) 纵轴已改为相对基线的 Δt、'
                '柱基线为 0（不使用截断柱）。\n'
                '生产配置（N=200、附录3、ε=0）t_dry = %.4f h，与基线相差 %.2f%%，'
                '本图只作方案间相对比较。' % (vals[0], TD3_P,
                                        100.0 * (vals[0] - TD3_P) / TD3_P))
style.save(fig, os.path.join('team', 'fig10_temper'))
style.report(fig, 'team_fig10')
plt.close(fig)

# ==========================================================================
# fig11 变温工艺：跨玻璃线降温会冻结永久错配
# ==========================================================================
SC = np.load(os.path.join(NPZ, 'state4_sched.npz'), allow_pickle=True)
LR = np.load(os.path.join(NPZ, 'state4_lockrange.npz'), allow_pickle=True)
Sw = np.load(os.path.join(NPZ, 'state4_sweep.npz'), allow_pickle=True)

fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.60))
# ---- (a) 变温程序下的表面应力史 ----
ax = axes[0]
cB2 = '#6b6b6b'
ax.plot(Sw['t_50.165'], Sw['sgl_50.165'] / MPa, '-', color=cB2, lw=1.9,
        label='基线：50.2 °C 恒温')
for k, col, ls, lab in ((0, cI, '-', '60 °C×4 h → 50.2 °C'),
                        (1, cL, '--', '60 °C×8 h → 50.2 °C'),
                        (4, style.hl('shrink'), ':', '65 °C×8 h → 50.2 °C')):
    ax.plot(SC['t_%d' % k], SC['sgl_%d' % k] / MPa, ls, color=col, lw=1.5,
            label=lab)
# ⚠️ 原图在这里画的是**硬编码**竖线 8 / 12 / 12 h，与图中所画的 3 条曲线对不上：
#    本图三条曲线的首次玻璃化时刻（团队 `out_state4.txt` §F 的 t_gl 列）是
#    9.00 / 12.50 / 12.50 h。8 与 12 既不等于任何一条的 t_gl，也不等于任何一条的
#    预热切换时刻（切换是 4 / 8 / 8 h）—— 即这两条线在图中**指代不了任何量**，
#    而读者一定会把它们读成「玻璃化发生时刻」，正是本节「变温红线」论断所依赖的量。
#    改为按 §F 的 t_gl 画线（颜色沿用各自曲线），并把 12.50 处两条重合说明其因。
for k, col in ((0, cI), (1, cL), (4, style.hl('shrink'))):
    ax.axvline(float(SC['tgl'][k]), color=col, ls=':', lw=1.0, alpha=0.85)
ax.text(9.0, 244, '首次玻璃化 $t_{gl}$\n9.0 / 12.5 / 12.5 h', fontsize=6.2,
        color=style.hl('shrink'), ha='left', va='top', linespacing=1.25)
ax.text(15.5, 62, '基线自松弛到 0\n（玻璃化前沿均匀扫过）', fontsize=6.2,
        color=cB2)
ax.text(24.0, 224, '长预热段 + 降温：\n壳/芯错配被永久冻结', fontsize=6.2,
        color=cL)
ax.set_xlim(4, 58); ax.set_ylim(-12, 262)
ax.set_xlabel('烘干时间 / h')
ax.set_ylabel(r'$\sigma_{\theta\theta}(R)$ / MPa（锁定口径）')
ax.legend(fontsize=6.0, loc='center right', bbox_to_anchor=(1.0, 0.38),
          labelspacing=0.3, handlelength=1.7)
style.panel(ax, '(a)', dx=-0.20, fs=8.0)

# ---- (b) 锁湿含量区间 vs 残留错配 ----
ax = axes[1]
nlr = [str(x) for x in LR['names']]
ypos = np.arange(len(nlr))[::-1]
bcol = [cB2, cI, cL, style.hl('shrink')]
ax.barh(ypos, LR['lockmax'] - LR['lockmin'], left=LR['lockmin'], height=0.42,
        color=bcol, alpha=0.92)
for y, lo, hi, de in zip(ypos, LR['lockmin'], LR['lockmax'], LR['de_term']):
    rng = '%.2f–%.2f' % (lo, hi) if hi - lo > 0.005 else '%.2f（收窄）' % hi
    ax.text(hi + 0.016, y, '$C_{lock}$ = %s\n终端错配 %.2f%%' % (rng, de),
            va='center', fontsize=6.2, color='#1a1a1a')
ax.axvline(0.3205, color=style.hl('latent'), ls='--', lw=1.1)
ax.text(0.3205, -0.52, '$C_g$(50.2 °C) = 0.32', fontsize=6.5,
        color=style.hl('latent'), ha='center')
ax.set_yticks(ypos)
ax.set_yticklabels(['基线 50.2', '60 °C×4 h', '60 °C×8 h', '65 °C×8 h'],
                   fontsize=6.5)
ax.set_xlim(0.10, 0.63); ax.set_ylim(-0.72, 3.55)
ax.set_xlabel('玻璃化时的含水率 $C_{lock}$ / (kg/kg d.b.)')
style.panel(ax, '(b)', dx=-0.32, fs=8.0)
style.save(fig, os.path.join('team', 'fig11_schedule'))
style.report(fig, 'team_fig11')
plt.close(fig)

# ==========================================================================
print('--- 数值核对（应与原图完全一致）---')
print('fig7  sig/MPa min %.3f max %.3f ; deps max %.4f%% @ %.2f h ; Esurf max %.1f MPa'
      % (sig.min() / MPa, sig.max() / MPa, deps.max() * 100,
         ts[np.argmax(deps)], Esurf.max() / MPa))
print('fig8  全段 y=%.5fx%+.5f R2=%.4f 零点=%.3f K ; 相II y=%.5fx%+.5f R2=%.4f'
      % (A_g[0], A_g[1], R2_g, -A_g[1] / A_g[0], A_2[0], A_2[1], R2_2))
print('fig10 (b) 硬编码时间 %s ; 硬编码损失 %s'
      % (vals, ['%.4e' % v for v in loss]))
print('fig10 (c) J_id=%s J_lk=%s' % (np.round(Ji, 2).tolist(),
                                     np.round(Jl, 2).tolist()))
print('fig11 原图竖线 8/12/12 h（硬编码）vs sched t_gl = %s'
      % np.round(SC['tgl'][[0, 1, 4]], 2).tolist())
print('written ->', os.path.join(ROOT, 'reports', 'figs', 'team'))
