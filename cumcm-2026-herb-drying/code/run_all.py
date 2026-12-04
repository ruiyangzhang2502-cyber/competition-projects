# -*- coding: utf-8 -*-
"""常规路线（G0）生产脚本
=========================
产出：
  results/result1.xlsx ~ result4.xlsx   按附件3 模板
  results/G0.npz                        剖面数据缓存（供对比脚本用）
  reports/ROUTE_G0.md                   表1–表6 + 烘干时间 + 诊断量
  reports/figs/*.png                    插图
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
from herb import Drying, march   # noqa: E402

RES = os.path.join(ROOT, 'results')
REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
for _d in (RES, REP, FIG):
    os.makedirs(_d, exist_ok=True)

LOG = io.open(os.path.join(REP, 'ROUTE_G0.log'), 'w', encoding='utf-8')


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


# ---------------------------------------------------------------- 写 xlsx
def write_xlsx(path, sheet_names, times, headers, arrays):
    """写 xlsx。result2 全程录制后行数 ~2.06e5，故优先用 xlsxwriter 流式写
    （constant_memory，红线 28）；无 xlsxwriter 时退回 openpyxl(write_only)。"""
    hdr = ['时间\\到药材中心的距离'] + list(headers)
    tvals = [int(round(t)) if abs(t - round(t)) < 1e-9 else float(t) for t in times]
    try:
        import xlsxwriter
    except ImportError:
        from openpyxl import Workbook
        wb = Workbook(write_only=True)
        for name, arr in zip(sheet_names, arrays):
            ws = wb.create_sheet(name)
            ws.append(hdr)
            for k, tv in enumerate(tvals):
                ws.append([tv] + [round(float(x), 4) for x in arr[k]])
        wb.save(path)
    else:
        wb = xlsxwriter.Workbook(path, {'constant_memory': True})
        for name, arr in zip(sheet_names, arrays):
            ws = wb.add_worksheet(name)
            ws.write_row(0, 0, hdr)
            for k, tv in enumerate(tvals):
                ws.write_row(k + 1, 0, [tv] + [round(float(x), 4) for x in arr[k]])
        wb.close()
    log('   写出 %s  (%d 行 x %d 列 x %d sheet)'
        % (os.path.basename(path), len(times), len(headers) + 1, len(arrays)))


T_CAP = 600 * 3600.0        # 600 h 上限（P3/P4 实际远早于此）

# 网格：N=200 → 201 节点、Δr=0.01 cm。0.1 cm 的输出点仍严格落在节点上（每 10 个）。
# 选 N=200 而非 N=20 的理由见 reports/AUDIT.md A5：N=20 的表面 C 有 ~3e-3 的离散误差。
NGRID = 200
STEP = NGRID // 20           # 0.1 cm = 10 个网格
NSUB = 21                    # 子采样后每 0.1 cm 一个点：0, 0.1, ..., 2.0 cm
SUB = slice(None, None, STEP)
# 论文表格的 5 个距离（0, 0.5, 1, 1.5, 2 cm）在**子采样数组**上的索引
NODE5 = [(NSUB - 1) * j // 4 for j in range(5)]      # [0, 5, 10, 15, 20]

# 内部时间步与输出间隔解耦：输出按题目要求（1 s / 60 s），内部步更细以保证收敛
DT_S = 0.05                 # P1/P2（及 P3 前 3 h）内部步长（输出每 1 s）
DT_L = 2.5                  # P3/P4 内部步长（输出每 60 s）

# 距离表头：模板用数值 0, 0.1, ..., 2（不是字符串 '0.0'/'2.0'）
HDR_R = [round(j * 0.1, 1) for j in range(21)]
HDR_R_SHRINK = [round(j * 0.1, 1) for j in range(20)] + ['药材表面']

log('=' * 74)
log('常规路线 G0 —— 生产计算')
log('=' * 74)

# 预检：交付文件必须可写（Windows 上 Excel 打开 xlsx 会加排他锁，
# 若不预检，会在跑完十几分钟计算后才在写文件处 PermissionError 崩掉）
for _f in ('result1.xlsx', 'result2.xlsx', 'result3.xlsx', 'result4.xlsx'):
    _p = os.path.join(RES, _f)
    if os.path.exists(_p):
        try:
            open(_p, 'r+b').close()
        except PermissionError:
            sys.stderr.write('❌ %s 被占用（多为 Excel 正打开该文件）：请先关闭再重跑\n' % _p)
            log('❌ 预检失败：%s 被占用（多为 Excel 正打开该文件）' % _p)
            raise SystemExit(2)

t00 = time.time()

# ================================================================ 问题1
log('')
log('[P1] 附录2 参数，预热平衡阶段 0–1800 s')
s1 = Drying(1, N=NGRID)
ts1, Th1, Ch1, _, _ = march(s1, [(1800.0, DT_S)], np.arange(1, 1801),
                            snap_interp=True)
Tc1 = Th1 - 273.15
V10 = Ch1[:, ::STEP]                       # 每 0.1 cm 取一个节点
write_xlsx(os.path.join(RES, 'result1.xlsx'), ['温度', '水分浓度'],
           ts1, HDR_R, [Tc1[:, ::STEP], V10])
log('    T: 中心 %.4f -> %.4f °C   表面 %.4f -> %.4f °C'
    % (Tc1[0][0], Tc1[-1][0], Tc1[0][-1], Tc1[-1][-1]))
log('    C: 中心 %.4f -> %.4f      表面 %.4f -> %.4f'
    % (Ch1[0][0], Ch1[-1][0], Ch1[0][-1], Ch1[-1][-1]))

# ================================================================ 问题2/3
log('')
log('[P2/P3] 附录3 参数，全程直到中心 C < 0.15')
# 录制口径（红线 22/28）：result2 录**整个烘干过程**（1 s 网格），且把穿越判据之后的
# 首个 60 s 行（205860 s）也录进 result3；故 march 用 stop_snap 越过 t_dry 再返回。
SNAP_CAP3 = 205860.0
s3 = Drying(3, N=NGRID)
snaps23 = np.arange(1.0, SNAP_CAP3 + 1.0, 1.0)
ts23, Th23, Ch23, t_dry3, D3 = march(
    s3, [(10800.0, DT_S), (T_CAP, DT_L)], snaps23,
    snap_slice=SUB, stop_snap=SNAP_CAP3, snap_interp=True)
Tc23 = Th23 - 273.15                          # 已按 SUB 子采样：21 列
k2 = np.searchsorted(ts23, np.ceil(t_dry3))   # result2 录到穿越后最近 1 s 行（含）
write_xlsx(os.path.join(RES, 'result2.xlsx'), ['温度', '水分浓度'],
           ts23[:k2 + 1], HDR_R, [Tc23[:k2 + 1], Ch23[:k2 + 1]])
# result3：每隔 60 s，从 60 s 起，到穿越判据后的首个 60 s 行（严格 60 s 网格）
sel3 = np.isclose(ts23 % 60.0, 0.0, atol=1e-9)
write_xlsx(os.path.join(RES, 'result3.xlsx'), ['Sheet1'],
           ts23[sel3], HDR_R, [Ch23[sel3]])
log('    result2 行数 = %d（1 s 网格，末行 %d s，中心 C=%.6f）'
    % (k2 + 1, int(ts23[k2]), Ch23[k2][0]))
log('    result3 行数 = %d（末行 %d s，中心 C=%.6f）'
    % (int(sel3.sum()), int(ts23[sel3][-1]), Ch23[sel3][-1][0]))
log('    t_dry(P3) = %.1f s = %.4f h = %.2f d' % (t_dry3, t_dry3 / 3600, t_dry3 / 86400))
log('    t_dry 处中心 C = %.6f' % D3['C_end'][0])

# ================================================================ 问题4
log('')
log('[P4] 附录4 参数 + 附件2 收缩，直到中心 C < 0.15')
SNAP_CAP4 = 183000.0                          # t_dry(≈182962.6 s) 之后的首个 60 s 行
s4 = Drying(4, N=NGRID, shrinkage=True)
snaps4 = np.arange(60.0, SNAP_CAP4 + 1.0, 60.0)
ts4, Th4, Ch4, t_dry4, D4 = march(s4, [(T_CAP, DT_L)], snaps4,
                                  snap_slice=SUB, stop_snap=SNAP_CAP4,
                                  snap_interp=True)
Tc4 = Th4 - 273.15                            # 已按 SUB 子采样：21 列
write_xlsx(os.path.join(RES, 'result4.xlsx'), ['Sheet1'],
           ts4, HDR_R_SHRINK, [Ch4])
log('    t_dry(P4) = %.1f s = %.4f h = %.2f d   R(t_dry) = %.4f cm'
    % (t_dry4, t_dry4 / 3600, t_dry4 / 86400, s4.R_f(t_dry4) * 100))
log('    t_dry 处中心 C = %.6f' % D4['C_end'][0])

np.savez_compressed(os.path.join(RES, 'G0.npz'),
                    ts1=ts1, Tc1=Tc1, C1=V10,
                    ts23=ts23, Tc23=Tc23, C23=Ch23, t_dry3=t_dry3,
                    ts4=ts4, Tc4=Tc4, C4=Ch4, t_dry4=t_dry4,
                    r=s1.r, step=STEP,
                    C_end3=D3['C_end'], C_end4=D4['C_end'])

log('')
log('总耗时 %.1f s' % (time.time() - t00))


# ================================================================ 表格
def pick(ts, arr, t):
    k = int(np.argmin(np.abs(ts - t)))
    return arr[k]


def fmt(v):
    return ' | '.join('%9.4f' % x for x in v)


# 表格与插图统一在**子采样视图**（每 0.1 cm 一个点，21 列）上取值，
# 这样 NODE5 = [0, 5, 10, 15, 20] 与网格数 N 无关，不会再出现索引错位。
# P3/P4 的 march 已按 snap_slice=SUB 直接返回 21 列，故不再二次切片。
T1S = Tc1[:, SUB]
C1S = Ch1[:, SUB]
T23S = Tc23
C23S = Ch23
C4S = Ch4
C4_END = D4['C_end'][SUB]
C3_END = D3['C_end'][SUB]

md = io.open(os.path.join(REP, 'ROUTE_G0.md'), 'w', encoding='utf-8')
W = md.write


def w(*a):
    W(' '.join(str(x) for x in a) + '\n')


w('# 常规路线 G0 结果（严格按题目附录公式）')
w('')
# 权威位标头：原先由人手加在产物里，run_all.py 一重跑就被冲掉（2026-09-12 修），
# 现由生成器自己写，保证「改脚本不改产物」的规矩。
w('> 📌 **现行权威文档 · 交付数字来源** ｜ 入口索引：`reports/README_当前状态.md`'
  ' ｜ 最后更新：2026-09-12')
w('> 表1–表6 与 $t_{dry}$ 的**唯一**抄写来源；对应 `results/result1–4.xlsx`。')
w('')
w('数值：顶点中心有限体积 **201 节点（Δr=0.01 cm）**，隐式 Euler，Picard 迭代，')
w('面扩散系数取基尔霍夫势精确形式 ΔΦ/ΔC。内部时间步：P1/P2 取 0.05 s；')
w('P3 前 3 h 取 0.05 s、之后取 2.5 s；P4 全程取 2.5 s。')
w('输出按题目要求（1 s / 60 s），所有数值保留四位小数。')
w('录制时刻一律按**步内线性插值**取到精确的录制时刻（P1–P4 统一；与 t_dry 同一口径）。')
w('注意：浮点累加使步末时刻相对整秒有 ~1.7e-8 s 的漂移，若直接取步末（零阶保持），')
w('录制点会被推到**下一个内部步末**——2.5 s 步长下相当于把 C 系统性记晚 2.5 s')
w('（穿越点附近约 3e-4，恰为四位小数末位量级）。线性插值把口径钉在真正的录制时刻上，')
w('插值误差上界 |C\'\'|·dt²/8 远小于四位小数输出精度（见 AUDIT.md 插值误差审计）。')
w('`result1` 录 0–1800 s；`result2` 录**整个烘干过程**（1 s × 0.1 cm）；')
w('`result3`/`result4` 录至穿越判据后的首个 60 s 录制行（红线 22）。')
w('网格与时间步的收敛性证据见 reports/AUDIT.md（A4 时间步、A5 网格）。')
w('')
w('## 表1  30 分钟内药材的温度（°C）')
w('')
w('| 时间/s | 0 cm | 0.5 cm | 1 cm | 1.5 cm | 2 cm |')
w('|---|---|---|---|---|---|')
for t in (100, 300, 600, 900, 1200, 1500, 1800):
    w('| %d | %s |' % (t, fmt(pick(ts1, T1S, t)[NODE5])))
w('')
w('## 表2  30 分钟内药材的水分浓度（kg/kg）')
w('')
w('| 时间/s | 0 cm | 0.5 cm | 1 cm | 1.5 cm | 2 cm |')
w('|---|---|---|---|---|---|')
for t in (100, 300, 600, 900, 1200, 1500, 1800):
    w('| %d | %s |' % (t, fmt(pick(ts1, C1S, t)[NODE5])))
w('')
w('## 表3  3 小时内药材的温度（°C）')
w('')
w('| 时间/h | 0 cm | 0.5 cm | 1 cm | 1.5 cm | 2 cm |')
w('|---|---|---|---|---|---|')
for h in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    w('| %.1f | %s |' % (h, fmt(pick(ts23, T23S, h * 3600)[NODE5])))
w('')
w('## 表4  3 小时内药材的水分浓度（kg/kg）')
w('')
w('| 时间/h | 0 cm | 0.5 cm | 1 cm | 1.5 cm | 2 cm |')
w('|---|---|---|---|---|---|')
for h in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    w('| %.1f | %s |' % (h, fmt(pick(ts23, C23S, h * 3600)[NODE5])))
w('')
w('## 表5  药材烘干过程的水分浓度（kg/kg，问题3）')
w('')
w('| 时间/h | 0 cm | 0.5 cm | 1 cm | 1.5 cm | 2 cm |')
w('|---|---|---|---|---|---|')
h5 = 6.0
while h5 * 3600 < t_dry3 - 1.0:
    w('| %.0f | %s |' % (h5, fmt(pick(ts23, C23S, h5 * 3600)[NODE5])))
    h5 += 6.0
w('| 烘干结束时间 %.4f | %s |' % (t_dry3 / 3600, fmt(C3_END[NODE5])))
w('')
w('## 表6  药材烘干过程的水分浓度（kg/kg，问题4，含收缩）')
w('')
w('| 时间/h | 0 cm | 0.5 cm | 1 cm | 1.5 cm | 药材表面 |')
w('|---|---|---|---|---|---|')
h6 = 6.0
while h6 * 3600 < t_dry4 - 1.0:
    w('| %.0f | %s |' % (h6, fmt(pick(ts4, C4S, h6 * 3600)[NODE5])))
    h6 += 6.0
w('| 烘干结束时间 %.4f | %s |' % (t_dry4 / 3600, fmt(C4_END[NODE5])))
w('')
w('> **坐标约定**：问题4 药材半径由附件2 给定，由 2.0 cm 收缩到 1.198 cm（λ=R/R₀ 由 1 降到 0.599）。')
w('> 末列「药材表面」是 t 时刻的**真实表面** r=R(t)；前面 0、0.5、1、1.5 cm 各列按')
w('> **物质（初始）坐标** r₀ 列示，即"该时刻位于 λ(t)·r₀ 处的物质点"。')
w('> 理由：R(t) 最终小于 1.9 cm，若把数值列理解为**当前**几何距离，则 t 较大时')
w('> 1.3–1.9 cm 各列会落到药材之外而无定义；物质坐标则始终有定义。')
w('> 数值解即在物质坐标 r₀∈[0,R₀] 上求解（坐标变换推导与自洽性检验见 reports/AUDIT.md A6b）。')
w('')
w('## 烘干时间')
w('')
w('| 问题 | 物性 | 收缩 | 烘干时间 t_dry |')
w('|---|---|---|---|')
w('| P2/P3 | 附录3 | 否 | %.0f s = %.4f h = %.2f d |'
  % (t_dry3, t_dry3 / 3600, t_dry3 / 86400))
w('| P4 | 附录4 | 是（附件2） | %.0f s = %.4f h = %.2f d |'
  % (t_dry4, t_dry4 / 3600, t_dry4 / 86400))
w('')
w('判据：药材**各处**水分浓度 < 0.15 kg/kg，即中心节点 C₀ < 0.15（最慢点）。')
md.close()
log('写出 reports/ROUTE_G0.md')


# ================================================================ 图
import matplotlib                                                    # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import style                                                         # noqa: E402
style.use(lang='zh', size='paper')
plt.rcParams.update({'font.size': 8.0, 'axes.labelsize': 8.2,
                     'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2,
                     'legend.fontsize': 7.0, 'savefig.pad_inches': 0.02})

r_cm = s1.r[SUB] * 100                       # 21 点：0, 0.1, ..., 2.0 cm
LBL_R = ['中心', '0.5 cm', '1.0 cm', '1.5 cm', '表面']
C_CRIT = style.hl('quality')                 # 判据 C=0.15 的强调色

# ---------------- 图 1：P1 预热平衡段剖面（0.5 h 内）----------------
fig, ax = plt.subplots(1, 2, figsize=(6.30, 2.90))
for _c, _t in zip(style.ramp('temp', 3), (300, 900, 1800)):
    ax[0].plot(r_cm, pick(ts1, T1S, _t), 'o-', ms=3, color=_c, label='t=%d s' % _t)
for _c, _t in zip(style.ramp('moist', 3), (300, 900, 1800)):
    ax[1].plot(r_cm, pick(ts1, C1S, _t), 'o-', ms=3, color=_c, label='t=%d s' % _t)
ax[0].set_xlabel('到中心的距离 / cm'); ax[0].set_ylabel('温度 / °C')
ax[0].legend(loc='upper left', fontsize=6.8); style.panel(ax[0], '(a)')
ax[1].set_xlabel('到中心的距离 / cm'); ax[1].set_ylabel('水分浓度 / (kg/kg)')
ax[1].legend(loc='lower left', fontsize=6.8); style.panel(ax[1], '(b)')
style.save(fig, 'P1_profile'); style.report(fig, 'P1_profile')
plt.close(fig)

# ---------------- 图 2：P2/P3 预热段剖面（3 h 内）----------------
fig, ax = plt.subplots(1, 2, figsize=(6.30, 2.90))
for _c, _h in zip(style.ramp('temp', 3), (0.5, 1.5, 3.0)):
    ax[0].plot(r_cm, pick(ts23, T23S, _h * 3600), 'o-', ms=3, color=_c,
               label='%.1f h' % _h)
for _c, _h in zip(style.ramp('moist', 3), (0.5, 1.5, 3.0)):
    ax[1].plot(r_cm, pick(ts23, C23S, _h * 3600), 'o-', ms=3, color=_c,
               label='%.1f h' % _h)
ax[0].set_xlabel('到中心的距离 / cm'); ax[0].set_ylabel('温度 / °C')
ax[0].legend(loc='center left', fontsize=6.8); style.panel(ax[0], '(a)')
ax[1].set_xlabel('到中心的距离 / cm'); ax[1].set_ylabel('水分浓度 / (kg/kg)')
ax[1].legend(loc='lower left', fontsize=6.8); style.panel(ax[1], '(b)')
style.save(fig, 'P2_profile'); style.report(fig, 'P2_profile')
plt.close(fig)

# ---------------- 图 3：P3（附录3，无收缩）----------------
fig, ax = plt.subplots(1, 2, figsize=(6.30, 2.95))
tt = ts23 / 3600.0
tp3 = t_dry3 / 3600.0
c5 = style.ramp('moist', 5)
for _j, _lb in enumerate(LBL_R):                 # 左：径向位置（有序）→ 同色相分层
    ax[0].plot(tt, C23S[:, NODE5[_j]], color=c5[_j], lw=1.2, label=_lb)
ax[0].axhline(0.15, color=C_CRIT, ls='--', lw=1.2, label='判据 0.15')
ax[0].axvline(tp3, color=style.dim('quality', 0.9), ls=':', lw=1.0)
ax[0].set_xlabel('时间 / h'); ax[0].set_ylabel('水分浓度 / (kg/kg)')
ax[0].legend(loc='upper right', ncol=2, fontsize=6.8, columnspacing=0.8)
style.mark(ax[0], tp3, 0.15, '$t_{dry}$=%.2f h' % tp3, key='quality',
           xytext=(-86, 10), fs=6.8)
style.panel(ax[0], '(a)', dx=-0.22)
c6 = style.ramp('moist', 6)
for _c, _h in zip(c6, (0, 12, 24, 36, 48, tp3)):  # 右：时刻快照（有序）
    _k = int(np.argmin(np.abs(ts23 - _h * 3600)))
    ax[1].plot(r_cm, C23S[_k], 'o-', ms=3, color=_c, label='%.0f h' % _h)
# 与 P4_C 的 (c) 同口径：线性纵轴下初始剖面（2.55）会把其余 5 条压到 y<0.5，
# 看不出剖面形状，故同样改对数纵轴。
ax[1].set_yscale('log')
ax[1].set_ylim(0.01, 6.0)
ax[1].set_xlabel('到中心的距离 / cm')
ax[1].set_ylabel('水分浓度 / (kg/kg)（对数）')
ax[1].legend(loc='lower left', fontsize=6.6, ncol=3, columnspacing=0.9)
style.panel(ax[1], '(b)', dx=-0.22)
style.save(fig, 'P3_C'); style.report(fig, 'P3_C')
plt.close(fig)

# ---------------- 图 4：P4（附录4，含附件2 收缩）----------------
fig = plt.figure(figsize=(6.30, 4.60))
gs = fig.add_gridspec(2, 2)
a0 = fig.add_subplot(gs[0, 0])
a1 = fig.add_subplot(gs[0, 1])
a2 = fig.add_subplot(gs[1, :])
tt4 = ts4 / 3600.0
for _j, _lb in enumerate(LBL_R):
    a0.plot(tt4, C4S[:, NODE5[_j]], color=c5[_j], lw=1.2, label=_lb)
a0.axhline(0.15, color=C_CRIT, ls='--', lw=1.2, label='判据 0.15')
a0.axvline(t_dry4 / 3600, color=style.dim('quality', 0.9), ls=':', lw=1.0)
a0.set_xlabel('时间 / h'); a0.set_ylabel('水分浓度 / (kg/kg)')
a0.legend(loc='upper right', ncol=2, fontsize=6.4, columnspacing=0.7)
style.panel(a0, '(a)', dx=-0.30)
tR = np.linspace(0, t_dry4, 400)
a1.plot(tR / 3600, s4.R_f(tR) * 100, lw=1.8, color=style.hl('shrink'))
a1.set_xlabel('时间 / h'); a1.set_ylabel('半径 R(t) / cm')
style.panel(a1, '(b)', dx=-0.30)
for _c, _h in zip(c6, (0, 12, 24, 36, 48)):
    _k = int(np.argmin(np.abs(ts4 - _h * 3600)))
    # 首个快照在 t=60 s 而非 0，标签按真实时刻写（写 "0 h" 会让人以为那条
    # 平直参考线在最后一点掉下去是画错了，其实只是表面在头一分钟已开始失水）
    _lb = '%.2f h' % (ts4[_k] / 3600.0) if _h == 0 else '%.0f h' % _h
    # 当前几何坐标 r = λ(t)·r₀，横轴只画到该时刻的真实表面 R(t)
    a2.plot(s4._lam(ts4[_k]) * s1.r[SUB] * 100, C4S[_k], 'o-', ms=3, color=_c,
            label=_lb)
_k = int(np.argmin(np.abs(ts4 - t_dry4)))
a2.plot(s4._lam(ts4[_k]) * s1.r[SUB] * 100, C4S[_k], 'o-', ms=3, color=c6[5],
        label='%.2f h（结束）' % (t_dry4 / 3600))
# 线性坐标下六条线里五条挤在 y<0.3（轴到 2.55），看不出剖面形状 → 用对数纵轴
a2.set_yscale('log')
a2.set_ylim(0.01, 6.0)
a2.axhline(0.15, color=C_CRIT, ls='--', lw=1.1, zorder=1)
# 判据注记放在**最右端**：各时刻剖面都在 x≈1.21 cm（收缩后的真实表面）就结束了，
# x>1.4 处只有初始剖面那条高线（y≈2.2），0.15 高度上是空的。
a2.text(1.42, 0.163, '判据 0.15', fontsize=6.3, color=C_CRIT,
        ha='left', va='bottom')
a2.set_xlabel('到中心的当前距离 / cm')
a2.set_ylabel('水分浓度 / (kg/kg)（对数）')
a2.legend(loc='lower left', ncol=3, fontsize=6.6, columnspacing=0.9)
style.panel(a2, '(c)', dx=-0.16)
style.save(fig, 'P4_C'); style.report(fig, 'P4_C')
plt.close(fig)

# ---------------- 图 5：P3 vs P4 中心含水率 ----------------
fig, ax = plt.subplots(figsize=(6.30, 3.10))
ax.plot(ts23 / 3600, C23S[:, 0], color=style.hl('time'), ls='-',
        label='P3 中心（附录3, 无收缩）')
ax.plot(ts4 / 3600, C4S[:, 0], color=style.hl('energy'), ls='--',
        label='P4 中心（附录4, 收缩）')
ax.axhline(0.15, color=C_CRIT, ls='-.', lw=1.2, label='判据 0.15')
ax.axvline(t_dry3 / 3600, color=style.dim('time', 0.9), ls=':', lw=1.0)
ax.axvline(t_dry4 / 3600, color=style.dim('energy', 0.9), ls=':', lw=1.0)
style.mark(ax, t_dry3 / 3600, 0.15, '$t_{dry}$=%.2f h' % (t_dry3 / 3600),
           key='time', xytext=(-8, 26), fs=6.8)
style.mark(ax, t_dry4 / 3600, 0.15, '$t_{dry}$=%.2f h' % (t_dry4 / 3600),
           key='energy', xytext=(10, 40), fs=6.8)
ax.set_xlabel('时间 / h'); ax.set_ylabel('中心水分浓度 / (kg/kg)')
ax.legend(loc='upper right', fontsize=6.8)
style.save(fig, 'P3P4_center'); style.report(fig, 'P3P4_center')
plt.close(fig)
log('写出 5 张插图 -> reports/figs/')
LOG.close()
