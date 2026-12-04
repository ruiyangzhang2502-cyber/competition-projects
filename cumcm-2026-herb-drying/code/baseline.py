# -*- coding: utf-8 -*-
"""Level 0 经验干燥动力学基线（Lewis / Henderson-Pabis / Page=Weibull）

目的
----
给 FVM 生产解（`t_dry`）一个**独立的降阶交叉校核**，并回答一个实际问题：
「三个参数的薄层干燥模型，能不能替代一维热质耦合 PDE 来预测烘干时间？」

结论先给（详见 reports/BASELINE.md）：**不能**。最好的 Level-0 模型
（Page≡Weibull，对数空间拟合）把 t_dry 低估 **17%**，而两套 FVM 网格之间的
相对差只有 **0.1%** —— 差两个数量级。Level-0 的定位是"量级估计与趋势判断"，
以及**给 PDE 提供必要性论证**。

⚠️ 两条必须先说清的结构性事实
----------------------------
1. **Page 与 Weibull 是同一个函数族**：
       Page     MR = exp(−k·tⁿ)
       Weibull  MR = exp(−(t/α)^β)      ⟺   α = k^(−1/n) ,  β = n
   把两个都当"独立模型"报参数是**重复计数**（本脚本给出机器精度级一致性校验）。
   真正独立的只有两类：指数型（Lewis 1 参 / Henderson-Pabis 2 参）与
   拉伸指数型（Page = Weibull 2 参）。

2. **拟合在 ln MR 空间进行**。这是干燥动力学的标准做法，也是唯一公平的做法：
   MR 空间的最小二乘被早期大 MR 值主导，而 t_dry 由尾段决定（尾部 dMR/dt 极小，
   微小 MR 残差对应巨大的时间误差）。本脚本同时给出对数空间与 MR 空间的指标。

⚠️ 关于"基线"的口径（诚实边界，见报告 §0.2）
-------------------------------------------
题目**没有给**药材失重曲线，只有空气温湿度 + 半径 + 物性公式。因此 MR(t) 只能有两个来源：
    (A) 由 FVM 自身解出的 C_center(t) / C̄(t) 构造 —— 属**降阶代理**，
        用于回答"PDE 曲线能否被 2 参数律复现"，**不是独立实验验证**；
    (B) 由附件2 的 R(t) 经固体质量守恒反推 —— 真正独立，但实测**不通过守恒检查**
        （§5 会推出负含水率），只能作为数据质量结论如实报告。
本脚本两者都算，并在报告中把口径差异写清楚，绝不含糊成"实验拟合"。

产出
----
  reports/BASELINE.md         三模型参数表 / 拟合优度 / t_dry 交叉校核 / 外推能力
  reports/BASELINE.log        运行日志
  reports/figs/BASE_fit.png   干燥曲线与三模型拟合（全段 + 尾段放大）
  reports/figs/BASE_tdry.png  t_dry 交叉校核柱状图
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import herb                                          # noqa: E402
from herb import Drying, march, C0                 # noqa: E402

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
os.makedirs(FIG, exist_ok=True)
LOG = io.open(os.path.join(REP, 'BASELINE.log'), 'w', encoding='utf-8')

# ---------------------------------------------------------------- 口径常数
PROB = 3                 # 附录3：烘干时间问题（P3）的指定物性
N_NODE = 20              # 与 compare/process/optimize 的对比实验一致（21 节点）
DT = 20.0                # s
SR = 60.0                # s，录制间隔
T_CAP = 200 * 3600.0     # s，跑到中心 C < 0.04 足够

# 生产解参照值（201 节点，见 reports/AUDIT.md A5 与红线 21）
TDRY_PROD_H = 205818.7 / 3600.0      # 57.1719 h
TDRY_COARSE_H = 206018.0 / 3600.0    # 57.2272 h


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


def cross_time(t_h, mr, target):
    """MR 单调下降，线性插值求 MR = target 的时刻 [h]。"""
    idx = np.where(mr <= target)[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    if i == 0:
        return float(t_h[0])
    f = (target - mr[i - 1]) / (mr[i] - mr[i - 1])
    return float(t_h[i - 1] + f * (t_h[i] - t_h[i - 1]))


# ================================================================ 1. 取 FVM 干燥曲线
_, C_air_f, _, raw_air = herb.air_functions()
CE = float(raw_air[2][-1])                    # 平衡含水率 ≈ 空气含湿量末值 0.04986
MR_STAR = (0.15 - CE) / (C0 - CE)             # 终点判据对应的水分比

log('=' * 78)
log('[1] FVM 干燥曲线（附录%d，N=%d 节点，dt=%.0f s，ε=0 即题目原式）' % (PROB, N_NODE + 1, DT))
s = Drying(PROB, N=N_NODE, shrinkage=False, latent=0.0)
snaps = np.arange(SR, T_CAP + 1e-9, SR)
ts, Th, Ch, t_dry_fvm, Dg = march(s, [(T_CAP, DT)], snaps, stop_c=0.15, diag=True)
Ccen = Ch[:, 0]                                # 中心节点（最慢点，判据用它）
Cbar = Ch @ s.V / float(np.sum(s.V))           # 体积平均
th = ts / 3600.0
MR_c = (Ccen - CE) / (C0 - CE)
MR_m = (Cbar - CE) / (C0 - CE)

log('    平衡含水率 C_e = %.5f kg/kg（取附件1 末值）' % CE)
log('    终点判据 MR* = (0.15−C_e)/(C0−C_e) = %.6f' % MR_STAR)
log('    FVM(21 节点) 中心穿越 t_dry = %.1f s = %.4f h' % (t_dry_fvm, t_dry_fvm / 3600.0))
log('    生产解(201 节点) t_dry = %.4f h（参照值，本脚本不重算）' % TDRY_PROD_H)
t_cross_m = cross_time(th, MR_m, MR_STAR)
log('    FVM(21 节点) 体积平均穿越 MR* 的时刻 = %.4f h（另一套口径，仅供对照）' % t_cross_m)

log('')
log('    曲线取样：t/h 与 中心MR / 平均MR')
for tt in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 56.0):
    k = int(np.searchsorted(th, tt))
    if k < len(th):
        log('      t=%6.2f h   MR_c=%.5f   MR_m=%.5f' % (th[k], MR_c[k], MR_m[k]))


# ================================================================ 2. 三个模型
class Model:
    """薄层干燥动力学模型 MR(t)；参数在 ln MR 空间拟合。"""

    NAME = {'lewis': 'Lewis（=Newton）', 'hp': 'Henderson-Pabis', 'page': 'Page（≡ Weibull）'}
    NPAR = {'lewis': 1, 'hp': 2, 'page': 2}

    def __init__(self, key):
        self.key = key
        self.name = self.NAME[key]
        self.npar = self.NPAR[key]
        self.p = None

    def predict(self, t, p):
        if self.key == 'lewis':
            return np.exp(-p[0] * t)
        if self.key == 'hp':
            return p[0] * np.exp(-p[1] * t)
        return np.exp(-p[0] * np.power(t, p[1]))

    def guess(self, t, y):
        """对数线性初值：y = ln MR ≈ ln a − k t"""
        m = (y > -3.0) & (y < -1e-4)
        if m.sum() < 3:
            m = y < -1e-4
        sl, ic = np.polyfit(t[m], y[m], 1)
        k = float(np.clip(-sl, 1e-4, 5.0))
        a = float(np.clip(np.exp(ic), 0.3, 1.5))
        return {'lewis': [k], 'hp': [a, k], 'page': [k, 1.0]}[self.key]

    def bounds(self):
        return {'lewis': ([1e-4], [10.0]),
                'hp': ([0.3, 1e-4], [1.5, 10.0]),
                'page': ([1e-4, 0.05], [10.0, 3.0])}[self.key]

    def fit(self, t, y):
        """y = ln MR。残差取对数空间（标准做法，尾段权重正确）。"""
        lo, hi = self.bounds()
        res = least_squares(lambda p: np.log(self.predict(t, p)) - y,
                            self.guess(t, y), bounds=(lo, hi),
                            xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=40000)
        self.p = res.x
        return self

    def t_at(self, mr_target):
        """解析反解 MR(t) = mr_target 的 t [h]。"""
        if self.p is None:
            return np.nan
        if self.key == 'lewis':
            return -np.log(mr_target) / self.p[0]
        if self.key == 'hp':
            v = np.log(self.p[0] / mr_target) / self.p[1]
            return v if v > 0 else np.nan
        return (-np.log(mr_target) / self.p[0]) ** (1.0 / self.p[1])

    def param_str(self):
        if self.key == 'lewis':
            return 'k = %.5f 1/h' % self.p[0]
        if self.key == 'hp':
            return 'a = %.5f , k = %.5f 1/h' % (self.p[0], self.p[1])
        return 'k = %.5f , n = %.5f' % (self.p[0], self.p[1])

    def extra_str(self):
        if self.key != 'page':
            return '—'
        k, n = self.p
        return 'α = %.4f h , β = %.5f' % (k ** (-1.0 / n), n)


def metrics(t, mr, mm):
    """同时给出对数空间与 MR 空间的拟合优度。"""
    mr = np.clip(mr, 1e-12, None)
    mm = np.clip(mm, 1e-12, None)
    lr = np.log(mm) - np.log(mr)
    r = mm - mr
    st = float(np.sum((mr - mr.mean()) ** 2))
    return {'ln_rmse': float(np.sqrt(np.mean(lr ** 2))),
            'ln_max': float(np.max(np.abs(lr))),
            'r2': 1.0 - float(np.sum(r ** 2)) / st if st > 0 else np.nan,
            'max': float(np.max(np.abs(r)))}


# ================================================================ 3. 三组拟合实验
#  E1 全段：MR ≥ MR*（全部数据）
#  E2 外推：只用 MR ≥ 0.5 拟合，再外推到 MR* —— 检验"能否替代 PDE 预测 t_dry"
#  E3 尾段：MR ∈ [MR*, 0.40] —— 只由尾段定标（事后拟合，非可用方案）
EXPS = [
    ('E1 全段', MR_c >= MR_STAR, 'MR ≥ MR*（全部数据）'),
    ('E2 外推', MR_c >= 0.50, '只用 MR ≥ 0.50 拟合，外推到 MR*'),
    ('E3 尾段', (MR_c >= MR_STAR) & (MR_c <= 0.40), 'MR ∈ [MR*, 0.40]'),
]
KEYS = ['lewis', 'hp', 'page']
RES = {}

for ename, mask, edesc in EXPS:
    log('')
    log('[%s] %s   （%d 点）' % (ename, edesc, int(mask.sum())))
    for key in KEYS:
        m = Model(key).fit(th[mask], np.log(MR_c[mask]))
        g = metrics(th[mask], MR_c[mask], m.predict(th[mask], m.p))
        tdr = m.t_at(MR_STAR)
        rel = 100.0 * (tdr - t_dry_fvm / 3600.0) / (t_dry_fvm / 3600.0)
        RES[(ename, key)] = dict(m=m, g=g, tdr=tdr, rel=rel)
        log('    %-18s %-28s lnRMSE=%.4f max|ln r|=%.4f R²(MR)=%.5f  '
            't_dry=%8.3f h (%+6.2f%%)'
            % (m.name, m.param_str(), g['ln_rmse'], g['ln_max'], g['r2'], tdr, rel))

# 校验 Page ≡ Weibull（同一函数族的两种写法）
mp = RES[('E1 全段', 'page')]['m']
k_, n_ = mp.p
alpha, beta = k_ ** (-1.0 / n_), n_
d = float(np.max(np.abs(np.exp(-k_ * np.power(th, n_)) - np.exp(-np.power(th / alpha, beta)))))
log('')
log('    同族校验：Page 与等价 Weibull 参数化 MC 曲线最大偏差 = %.3e（应≈0，机器精度）' % d)

# 对照：改用体积平均 MR（教科书薄层干燥的定义量），参考时刻换成平均穿越时刻
log('')
log('[对照] 改用体积平均 MR 构造曲线（参考时刻 = 平均穿越 MR* = %.4f h）：' % t_cross_m)
RES_AVG = {}
for key in KEYS:
    m = Model(key).fit(th, np.log(MR_m))
    g = metrics(th, MR_m, m.predict(th, m.p))
    tdr = m.t_at(MR_STAR)
    RES_AVG[key] = dict(m=m, g=g, tdr=tdr,
                        rel=100.0 * (tdr - t_cross_m) / t_cross_m)
    log('    %-18s %-28s lnRMSE=%.4f R²(MR)=%.5f  t_dry=%8.3f h (%+6.2f%%)'
        % (m.name, m.param_str(), g['ln_rmse'], g['r2'], tdr, RES_AVG[key]['rel']))


# ================================================================ 4. 附件2 的守恒检查
log('')
log('[5] 附件2 半径数据的守恒检查（口径 B：独立于 PDE 的数据路径）')
R_f, t_rad_end, raw_rad = herb.radius_function()
tR = np.asarray(raw_rad[0], float)
RR = np.asarray(raw_rad[1], float)
rho_d = herb.dry_density(PROB, C0)             # 干物质密度 = ρ(C0)/(1+C0)
ratio = (RR[0] / RR) ** 2                      # 体积收缩比 V0/V(t)
rd = rho_d * ratio                             # 固体守恒 ⟹ ρ_d(t) = ρ_d0·(R0/R)²
C_imp = (rd - 650.0) / (128.0 - rd)            # 附录3：ρ = 650 + 128C
log('    ρ_d(0) = ρ(C0)/(1+C0) = %.3f kg/m³（附录%d）' % (rho_d, PROB))
log('    t=0        R=%.4f cm  V0/V=%.4f  ρ_d=%8.3f  C_implied=%+9.4f'
    % (RR[0] * 100, ratio[0], rd[0], C_imp[0]))
log('    t=%.0f s  R=%.4f cm  V0/V=%.4f  ρ_d=%8.3f  C_implied=%+9.4f'
    % (tR[-1], RR[-1] * 100, ratio[-1], rd[-1], C_imp[-1]))
kb = int(np.argmax(C_imp < 0))
log('    ⚠️ C_implied 在 t = %.0f s（R = %.4f cm）处转为**负值** → 附件2 的收缩量'
    % (tR[kb], RR[kb] * 100))
log('       已超过按附录%d 密度公式能容纳的全部水量，**通不过固体质量守恒检查**。' % PROB)
log('       结论：口径 B 无法用于构造 MR(t)，只能作为数据质量结论如实报告（红线 7）。')


# ================================================================ 5. 图
import matplotlib                                                     # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import style                                                          # noqa: E402
style.use(lang='zh', size='paper')
plt.rcParams.update({'font.size': 8.0, 'axes.labelsize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.0})
FIGW = 6.30

COL = {'lewis': style.C(7), 'hp': style.C(2), 'page': style.C(6)}
LS = {'lewis': ':', 'hp': '--', 'page': '-'}
C_CRIT = style.hl('bad')          # 判据线：高饱和红（与三个模型色相不冲突）
C_FVM = '#595959'                 # FVM 数据点：无彩色，中性
E1 = {k: RES[('E1 全段', k)]['m'] for k in KEYS}
E2 = {k: RES[('E2 外推', k)]['m'] for k in KEYS}
# 交付口径的生产值（style.prod_tdry 直接读 results/G0.npz，避免手抄漂移）
TD3_P, TD4_P = style.prod_tdry()

fig, ax = plt.subplots(1, 2, figsize=(FIGW, 3.30))
tt = np.linspace(1e-3, th[-1] * 1.02, 3000)

ax[0].semilogy(th, MR_c, '.', color=C_FVM, ms=2.2, alpha=.45, label='FVM 中心 MR(t)')
for k in KEYS:
    ax[0].semilogy(tt, np.clip(E1[k].predict(tt, E1[k].p), 1e-6, None), LS[k],
                   color=COL[k], lw=1.7, label='%s（全段拟合）' % E1[k].name)
ax[0].axhline(MR_STAR, color=C_CRIT, lw=1.1, alpha=.75)
# ⚠️ 判据文字原来放在 x=0.30·t_end(=18 h)、y=MR*·1.35 处，正好横穿 x=20–45 h 的
#    FVM 数据点云与三条拟合线（实测灰点压在「0.0543」上）—— 判据数字是全图最该读清的
#    量，却被数据点穿过。改放红线**下方**：整条红线以下没有任何数据（MR 单调下降、
#    终值即 MR*），是图中唯一整幅空白的横带，va='top' 向下排，永不与数据相遇。
ax[0].text(1.0, MR_STAR * 0.90, 'MR* = %.4f（C = 0.15）' % MR_STAR,
           color=C_CRIT, fontsize=6.6, ha='left', va='top')
ax[0].set_xlabel('t / h'); ax[0].set_ylabel('水分比 MR')
ax[0].legend(loc='upper right', fontsize=6.4, labelspacing=0.3, handlelength=1.7)
ax[0].grid(True, alpha=.35, which='both')

# x 不再裁到尾部：尾段放大已由**对数 y 轴 + y 限**完成。原窗口从 0.45·t_end
# （= 25.7 h）起画，恰好把三个经验模型的穿越时刻（Page 10.7 h / H-P 19.7 h /
# Lewis 25.1 h）整段裁到框外 —— 连 'v' 标记都落在坐标区外，读者根本看不到。
sel = th >= 6.0
_NM = {'lewis': 'Lewis', 'hp': 'H-P', 'page': 'Page'}
ax[1].semilogy(th[sel], MR_c[sel], '.', color=C_FVM, ms=3.5, alpha=.5,
               label='FVM 中心 MR(t)')
for k in KEYS:
    td = E2[k].t_at(MR_STAR)
    # ⚠️ 原来把「模型名 + 穿越时刻」写成旋转 90° 的两行字，压在 x=10.7/19.7/25.1 h 的
    #    竖落线**正中** —— 点线从文字里穿过去，三条并排看像一片乱码（用户 2026-09-12
    #    指出"整体太杂乱"）。现改为：落线保留（细虚线 + 红线上一个 'v' 标记），
    #    穿越时刻**并入图例标签**，用同一个颜色把「模型 → 落线 → 时刻」串起来。
    #    这样读者仍不用自己去横轴量，而画面上不再有多余文字压线。
    ax[1].semilogy(tt, np.clip(E2[k].predict(tt, E2[k].p), 1e-8, None), LS[k],
                   color=COL[k], lw=1.7,
                   label='%s（MR≥0.5 外推）→ %.1f h' % (_NM[k], td))
    if np.isfinite(td):
        ax[1].plot([td], [MR_STAR], 'v', color=COL[k], ms=6)
        ax[1].plot([td, td], [MR_STAR, 0.52], ls=':', lw=1.0, color=COL[k], alpha=.85)
ax[1].plot([t_dry_fvm / 3600.0], [MR_STAR], marker='*', ms=13, ls='none',
           color=style.hl('latent'), mec='white', mew=0.6,
           label='FVM(21 节点) 真值 $t_{dry}$ = %.2f h' % (t_dry_fvm / 3600.0))
ax[1].axhline(MR_STAR, color=C_CRIT, lw=1.1, alpha=.75)
ax[1].set_xlabel('t / h'); ax[1].set_ylabel('水分比 MR')
ax[1].set_ylim(MR_STAR * .45, 0.6)
# ⚠️ 纵轴原来用默认的 log 主+次刻度：0.024–0.6 这段里 matplotlib 会把 0.03/0.04/0.05/
#    0.06 全标成 '3×10^-2'…'6×10^-2'，一行挤十来个刻度，是本图"乱"的一半来源。
#    显式给 6 个十进制刻度并关掉次刻度标注 —— 读者要的是"读到 0.05"，不是对数刻度美学。
from matplotlib.ticker import NullFormatter                                   # noqa: E402
ax[1].set_yticks([0.03, 0.05, 0.10, 0.20, 0.40, 0.60])
ax[1].set_yticklabels(['0.03', '0.05', '0.10', '0.20', '0.40', '0.60'])
ax[1].yaxis.set_minor_formatter(NullFormatter())
# 图例收回坐标区内右上：x≥28 h、y≥0.25 是整幅图的空白象限（数据尾段贴在 0.05 一线），
# 原先把图例横排挂在面板外下方，宽度跨到 (a) 面板底下，与脚注叠成一片。
ax[1].legend(loc='upper right', fontsize=6.2, labelspacing=0.30,
             handlelength=1.7, handletextpad=0.5, borderpad=0.35)
ax[1].grid(True, alpha=.35, which='both')
style.panel(ax[0], '(a) 全段拟合（附录3，ε=0）', fs=8.0)
style.panel(ax[1], '(b) 早期数据外推（竖落线 = 三模型穿越 MR*）', fs=8.0)
# ⚠️ 每行必须以 '\n' 结尾。相邻字符串字面量在 Python 里是**拼接**而非换行 ——
# 源码上看着排成 4 行，实际拼成一条 155 字的单行，fig.text 不换行，直接冲出
# 756 pt（6.30 in = 160 mm）的正文栏宽（实测溢出 779 pt），排版时才发现。
style.note(fig, '口径：判据「各处 $C$<0.15」等价于中心节点 $C_0$<0.15（最慢点，红线 3）。\n'
                '生产配置（N=200、dt≤2.5 s）P3 t_dry = %.4f h；本图 FVM 为 21 节点、\n'
                'dt=20 s，中心穿越 t_dry = %.4f h（与生产值差 %.3f%%，即网格无关性证据）；\n'
                '三个经验模型的 t_dry 采用「仅 MR≥0.5 拟合 + 外推」口径，'
                '只用于说明外推失效，不构成交付数字。'
           % (TD3_P, t_dry_fvm / 3600.0,
              100.0 * (t_dry_fvm / 3600.0 - TD3_P) / TD3_P))
style.report(fig, 'BASE_fit')
style.save(fig, 'BASE_fit')
plt.close(fig)

fig, ax = plt.subplots(figsize=(FIGW, 3.20))
labs = ['FVM\n201节点\n(生产)', 'FVM\n21节点\n(本脚本)'] + \
       ['%s\n(%d 参)' % (E1[k].name.split('（')[0], E1[k].npar) for k in KEYS]
vals = [TDRY_PROD_H, t_dry_fvm / 3600.0] + [E1[k].t_at(MR_STAR) for k in KEYS]
# 5 根柱只分**两类**（两根 FVM 同类、三根经验模型同类）→ 只给两个颜色，
# 靠 x 轴标签区分具体是哪一个。原方案给 5 根柱配 5 种分类色，是把有序/同类的
# 对象当分类量着色 —— 颜色没有承载任何信息，还暗示五者互不相干。
cFVM, cMOD = style.C('temp'), style.dim('energy', 0.75)
cols = [cFVM, cFVM] + [cMOD] * len(KEYS)
bars = ax.bar(range(len(vals)), vals, color=cols, alpha=.95)
for i, (b, v) in enumerate(zip(bars, vals)):
    # 第 0 根柱 = 生产配置（表1–6 的唯一来源）的 t_dry，是全图的**结论数字**：
    # 用哑光金（style.C('gold')，#B8860B）与其余灰色数值拉开层次，视线一眼落在它上面。
    ax.text(b.get_x() + b.get_width() / 2, v + 0.7, '%.2f h' % v,
            ha='center', fontsize=7.6, fontweight='bold',
            color=style.C('gold') if i == 0 else '#1a1a1a')
    if i >= 2:
        ax.text(b.get_x() + b.get_width() / 2, 1.6, '%+.1f%%'
                % (100 * (v - TDRY_PROD_H) / TDRY_PROD_H),
                ha='center', fontsize=6.8, color='w', fontweight='bold')
ax.axhline(TDRY_PROD_H, color=C_CRIT, ls='--', lw=1.2, alpha=.85,
           label='FVM 收敛值 %.4f h（201 节点·生产口径）' % TDRY_PROD_H)
ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=7.0)
ax.set_ylabel('$t_{dry}$ / h'); ax.set_ylim(0, max(vals) * 1.22)
ax.legend(fontsize=6.6, loc='upper right', labelspacing=0.3)
ax.grid(alpha=.35, axis='y')
# 同 BASE_fit：每行末尾必须显式 '\n'，否则相邻字面量拼成一条单行冲出正文栏宽。
style.note(fig, '口径：判据 = 中心节点 $C_0$ < 0.15（红线 3，不是体积平均）。\n'
                '生产配置（N=200、dt≤2.5 s）P3 t_dry = %.4f h、P4 = %.4f h，'
                '为论文表 1–6 的唯一来源；\n'
                '本图 FVM(21 节点) = %.4f h，与生产值相差 %.3f%%，'
                '用于网格无关性论证而非交付。'
           % (TD3_P, TD4_P, t_dry_fvm / 3600.0,
              100.0 * (t_dry_fvm / 3600.0 - TD3_P) / TD3_P))
style.report(fig, 'BASE_tdry')
style.save(fig, 'BASE_tdry')
plt.close(fig)
log('')
log('写出 reports/figs/BASE_fit.png , BASE_tdry.png')


# ================================================================ 6. 报告
md = io.open(os.path.join(REP, 'BASELINE.md'), 'w', encoding='utf-8')


def w(x=''):
    md.write(x + '\n')


best = min(KEYS, key=lambda k: RES[('E1 全段', k)]['g']['ln_rmse'])
worst = max(KEYS, key=lambda k: RES[('E1 全段', k)]['g']['ln_rmse'])

w('# Level 0 经验干燥动力学基线（Page / Weibull / Henderson-Pabis）')
w('')
w('> 脚本：`code/baseline.py`　日志：`reports/BASELINE.log`　图：`reports/figs/BASE_*.png`')
w('> 场景：附录3、21 节点、隐式 Euler、ε=0（题目原式）、附件1 空气条件。')
w('> **本文不产生任何交付数字**：`result1–4.xlsx` 与论文表 1–6 一律以 FVM 生产解为准。')
w('')
w('## 0. 结论速览')
w('')
w('| 项 | 结果 |')
w('|---|---|')
w('| 最好的 Level 0 模型 | **%s**（对数空间 lnRMSE = %.4f）'
  % (RES[('E1 全段', best)]['m'].name, RES[('E1 全段', best)]['g']['ln_rmse']))
w('| 它的 $t_{dry}$ 误差 | **%+.1f%%**（%.2f h vs FVM 生产解 %.4f h）'
  % (RES[('E1 全段', best)]['rel'], RES[('E1 全段', best)]['tdr'], TDRY_PROD_H))
w('| 两套 FVM 网格的相对差 | **%.2f%%**（网格无关性证据）'
  % abs(100 * (TDRY_COARSE_H - TDRY_PROD_H) / TDRY_PROD_H))
w('| 可否替代 PDE 定 $t_{dry}$ | **不能**（误差比网格不确定性大 ~2 个数量级） |')
w('| Level 0 的正确用途 | 量级估计、工艺趋势判断、**反证 PDE 的必要性** |')
w('')
w('## 0.1 两条必须先说清的结构性事实')
w('')
w('### (a) Page 与 Weibull 是同一个函数族')
w('')
w('$$\\text{Page: } MR=e^{-k t^{n}} \\qquad \\text{Weibull: } MR=e^{-(t/\\alpha)^{\\beta}}'
  ' \\qquad \\Longleftrightarrow \\qquad \\alpha=k^{-1/n},\\; \\beta=n$$')
w('')
w('所以"用 Page 和 Weibull 两个模型互相印证"是**重复计数**。本题真正独立的模型只有两类：')
w('')
w('| 类型 | 模型 | 参数数 | 长时渐近行为 |')
w('|---|---|---|---|')
w('| 指数型 | Lewis（=Newton） | 1 | 纯指数尾 |')
w('| 指数型 | Henderson-Pabis | 2 | 纯指数尾（带前置因子 $a$） |')
w('| 拉伸指数型 | **Page ≡ Weibull** | 2 | 次指数慢尾（$n<1$） |')
w('')
w('本脚本对 Page 每次都同时给出等价的 Weibull 参数 $(\\alpha,\\beta)$，并做一致性校验：')
w('两种参数化写出的曲线最大偏差 = **%.1e**（机器精度，即完全同一函数）。' % d)
w('')
w('### (b) 拟合在 $\\ln MR$ 空间进行')
w('')
w('这是干燥动力学的标准做法，也是唯一公平的做法。在 $MR$ 空间做最小二乘，')
w('残差被早期的大 $MR$ 值主导；而 $t_{dry}$ 完全由**尾段**决定，尾部 $|\\mathrm{d}MR/\\mathrm{d}t|$ 极小，')
w('一个 0.01 的 $MR$ 残差可以对应几十小时的时间误差。')
w('本报告同时给出对数空间与 $MR$ 空间的指标，读者可自行判断。')
w('')
w('## 0.2 "基线"的口径：本题没有实测失重曲线')
w('')
w('题目给的是空气温湿度 + 半径 + 物性公式，**没有给药材失重数据**。因此 $MR(t)$ 只有两条来路：')
w('')
w('| 口径 | 构造方式 | 是否独立 | 用途 |')
w('|---|---|---|---|')
w('| **A** | 由 FVM 自身解出的 $C_{center}(t)$ / $\\bar C(t)$ | ❌ 依赖主模型 | 只能当**降阶代理**（问"2 参数律能否复现 PDE 曲线"） |')
w('| **B** | 由附件2 的 $R(t)$ 经固体质量守恒反推 | ✅ 独立 | ❌ 实测**通不过守恒检查**（§5） |')
w('')
w('> **本文一律按口径 A 呈现，并明确标注为"降阶代理交叉校核"，不写成"实验拟合"。**')
w('> 这是本问题在方法上无法回避的边界，**不是**措辞问题：')
w('> 评委若追问"你的 $MR$ 数据哪来的"，答案只能是"FVM 自解"，必须主动写明。')
w('')
w('## 1. 口径与常数')
w('')
w('| 量 | 值 | 来源 |')
w('|---|---|---|')
w('| 平衡含水率 $C_e$ | %.5f kg/kg | 附件1 末值（4 h 后恒定） |' % CE)
w('| 初始含水率 $C_0$ | %.2f kg/kg | 附录1 初始条件 |' % C0)
w('| 终点含水率 | 0.15 kg/kg | 题目判据（药材**各处**） |')
w('| **终点水分比 $MR^*$** | **%.6f** | $(0.15-C_e)/(C_0-C_e)$ |' % MR_STAR)
w('| FVM $t_{dry}$（21 节点，中心） | %.4f h | 本脚本 `march()` 步内插值 |' % (t_dry_fvm / 3600.0))
w('| FVM 体积平均穿越 $MR^*$ | %.4f h | 另一套口径，仅供 §4 对照 |' % t_cross_m)
w('| FVM $t_{dry}$（201 节点·生产） | **%.4f h** | `reports/AUDIT.md` A5（论文引用用这个） |' % TDRY_PROD_H)
w('')
w('> 两套网格的 $t_{dry}$ 不能混用（红线 21）。§2–§3 的模型 $t_{dry}$ 与 **21 节点**的 FVM 同口径')
w('> 比较，§3.3 再折算到生产值。')
w('')
w('## 2. 拟合结果')
w('')
for ename, mask, edesc in EXPS:
    w('### %s —— %s' % (ename, edesc))
    w('')
    w('| 模型 | 参数 | lnRMSE | max\\|ln r\\| | R²(MR) | $t_{dry}$/h | 相对 FVM |')
    w('|---|---|---|---|---|---|---|')
    for key in KEYS:
        r = RES[(ename, key)]
        w('| %s | %s | %.4f | %.4f | %.5f | %.3f | **%+.2f%%** |'
          % (r['m'].name, r['m'].param_str(), r['g']['ln_rmse'], r['g']['ln_max'],
             r['g']['r2'], r['tdr'], r['rel']))
    w('')
    if ename == 'E1 全段':
        w('等价 Weibull 参数（Page 行）：%s。' % RES[(ename, 'page')]['m'].extra_str())
        w('')

w('![干燥曲线与三模型拟合](figs/BASE_fit.png)')
w('')
w('![t_dry 交叉校核](figs/BASE_tdry.png)')
w('')
w('## 3. 结论')
w('')
w('### 3.1 全段拟合：拉伸指数（Page/Weibull）最优，但仍不够好')
w('')
w('- 三模型的 lnRMSE：' + '　'.join(
    '%s = **%.4f**' % (RES[('E1 全段', k)]['m'].name.split('（')[0],
                       RES[('E1 全段', k)]['g']['ln_rmse']) for k in KEYS))
w('- **Page≡Weibull 明显胜出**（lnRMSE %.4f，仅为 %s 的 **%.0f%%**）。'
  % (RES[('E1 全段', 'page')]['g']['ln_rmse'],
     RES[('E1 全段', 'hp')]['m'].name,
     100 * RES[('E1 全段', 'page')]['g']['ln_rmse'] / RES[('E1 全段', 'hp')]['g']['ln_rmse']))
w('- **物理解释（本条最有价值）**：本题 $D(C)=b\\,e^{-a/C}$ 在小 $C$ 处塌缩')
w('  （附录2 在 $C=0.15$ 处 $D$ 只剩初值的 0.4%，见 `05_关键数值与公式.md`），')
w('  干燥尾段**不是指数衰减**而是越来越慢的次指数慢尾。指数型模型（Lewis/HP）')
w('  在数学上无法表达这种尾部，加前置因子 $a$ 也救不回来；')
w('  Page/Weibull 的 $n<1$ 恰好刻画它（本拟合 $n=%.3f$）。' % RES[('E1 全段', 'page')]['m'].p[1])
w('- 但**残差仍系统存在**：拟合出的 $t_{dry}$ 为 %.2f h，比 FVM 真值低 **%+.1f%%**。'
  % (RES[('E1 全段', best)]['tdr'], RES[('E1 全段', best)]['rel']))
w('  原因是中心干燥曲线是 **S 形**（初始平台 → 快速下降 → 慢尾），')
w('  而任何 2 参数模型只能表达"单调加速或单调减速"的单一形状。')
w('')
w('### 3.2 外推能力（E2）：这才是"能否替代 PDE"的关键测试')
w('')
w('| 模型 | 仅用 MR≥0.5 拟合后的 $t_{dry}$/h | FVM 真值/h | 相对误差 |')
w('|---|---|---|---|')
for key in KEYS:
    r = RES[('E2 外推', key)]
    w('| %s | %.3f | %.3f | **%+.2f%%** |'
      % (r['m'].name, r['tdr'], t_dry_fvm / 3600.0, r['rel']))
w('')
w('- 只用前半程数据外推，误差进一步放大。这说明 Level 0 模型**不能用来外推终点**。')
w('- **机理（注意不是"干燥被高估"，而是幂指数被早期形状带偏）**：')
w('  早期段（$MR\\ge0.5$）的中心曲线是**凸的**（先有平台、随后加速下降），')
w('  于是拟合出的 Page 指数 $n=%.2f>1$ —— 一条**超线性**律。'
  % RES[('E2 外推', 'page')]['m'].p[1])
w('  把它外推到 $MR^*$ 会**过冲**：$MR^*$ 处只需 $t=%.1f$ h，'
  % RES[('E2 外推', 'page')]['tdr'])
w('  而真值是 $%.1f$ h。真实曲线在后段转为**凹**（慢尾），恰好与超线性相反。' % (t_dry_fvm / 3600.0))
w('- 换句话说：**用早期数据拟合出的动力学参数，无法外推到深度干燥段**。')
w('  若工艺优化依赖这类外推，会得出"缩短一半时间"的错误结论。')
w('')
w('### 3.3 与生产解的最终交叉校核')
w('')
w('| 来源 | $t_{dry}$/h | 相对生产解 | 定位 |')
w('|---|---|---|---|')
w('| **FVM 201 节点（生产·权威）** | **%.4f** | — | 论文表 1–6 唯一来源 |' % TDRY_PROD_H)
w('| FVM 21 节点（同法粗网格） | %.4f | %+.2f%% | **网格无关性证据** |'
  % (t_dry_fvm / 3600.0, 100 * (t_dry_fvm / 3600.0 - TDRY_PROD_H) / TDRY_PROD_H))
for key in KEYS:
    r = RES[('E1 全段', key)]
    rel_prod = 100 * (r['tdr'] - TDRY_PROD_H) / TDRY_PROD_H
    w('| %s（全段拟合） | %.3f | %+.2f%% | 降阶代理，仅作交叉校核 |'
      % (r['m'].name, r['tdr'], rel_prod))
w('')
w('**这张表就是 Level 0 基线的全部价值所在**：')
w('')
w('- 两种 FVM 网格只差 **%.2f%%** —— 数值解本身是网格无关的；'
  % abs(100 * (TDRY_COARSE_H - TDRY_PROD_H) / TDRY_PROD_H))
w('- 最好的经验模型却差 **%.0f%%** —— 比数值不确定性大 **约 %.0f 倍**。'
  % (abs(RES[('E1 全段', best)]['rel']),
     abs(RES[('E1 全段', best)]['rel']) / abs(100 * (TDRY_COARSE_H - TDRY_PROD_H) / TDRY_PROD_H)))
w('- 所以：**题目要求解 PDE 是必要的，不是"为了复杂而复杂"**。')
w('  这正好回应了题目首段"如何选取工艺参数"的动机——')
w('  用经验模型选工艺会带来百分之十几的系统性偏差。')
w('')
w('## 4. 附：改用体积平均 $\\bar C$ 构造 MR 的对照')
w('')
w('体积平均 $MR$ 才是教科书薄层干燥的标准定义量。以 FVM 体积平均曲线自身的')
w('穿越时刻（$MR^*$，$t=%.4f$ h）为参考：' % t_cross_m)
w('')
w('| 模型 | 参数 | lnRMSE | R²(MR) | $t_{dry}$/h | 相对平均穿越时刻 |')
w('|---|---|---|---|---|---|')
for key in KEYS:
    r = RES_AVG[key]
    w('| %s | %s | %.4f | %.5f | %.3f | **%+.2f%%** |'
      % (r['m'].name, r['m'].param_str(), r['g']['ln_rmse'], r['g']['r2'], r['tdr'], r['rel']))
w('')
w('> **口径不可互换**：题目判据是"药材**各处** $C<0.15$"，最慢点在最内层，')
w('> 故本报告 $t_{dry}$ 一律以**中心节点**为准（红线 3）。此表只用来说明口径敏感性，')
w('> 不得把平均穿越时刻 %.2f h 当作答案。' % t_cross_m)
w('')
w('## 5. 口径 B（附件2 半径反推）的守恒检查：**不通过**')
w('')
w('若假定固体质量守恒，则干物质密度必须满足')
w('')
w('$$\\rho_d(t)=\\frac{m_s}{V(t)}=\\rho_d(0)\\left(\\frac{R_0}{R(t)}\\right)^{2}$$')
w('')
w('再由附录%d 的 $\\rho(C)=650+128C$ 反解 $\\rho(C)/(1+C)=\\rho_d(t)$ 得 $C$：' % PROB)
w('')
w('| t | R/cm | $V_0/V$ | $\\rho_d$/(kg/m³) | 反解 $C$/(kg/kg) |')
w('|---|---|---|---|---|')
for kk in (0, len(tR) // 4, len(tR) // 2, len(tR) - 1):
    w('| %.0f s | %.4f | %.4f | %.3f | **%+.4f** |'
      % (tR[kk], RR[kk] * 100, ratio[kk], rd[kk], C_imp[kk]))
w('')
w('- 反解 $C$ 在 $t=%.0f$ s（$R=%.2f$ cm）处**转为负值**。' % (tR[kb], RR[kb] * 100))
w('- 物理意义：附件2 记录的收缩量，已经超过按附录%d 密度公式所能容纳的**全部水量**。' % PROB)
w('- **结论**：附件2 的半径数据与水分收支**不自洽**（与红线 7 一致），')
w('  口径 B 无法用于构造 $MR(t)$。这是一条**数据质量结论**，如实报告即可，')
w('  不要为了"凑一条独立验证"而掩盖它。')
w('- 注：本题的饱和度分析已改用「干物质 + 固相真密度 $\\rho_s=1400$」口径（创新点 B），')
w('  与此处的结论并不冲突——两者都说明必须显式声明体积/质量口径。')

md.close()
log('写出 reports/BASELINE.md')
LOG.close()
