# -*- coding: utf-8 -*-
"""创新路线（G1）—— 相变潜热/Luikov 改进 + 连通性（逾渗）机理分析
==================================================================
产出：
  reports/ROUTE_G1.md          对比表 + 机理分析
  reports/figs/G1_*.png        插图
  results/G1.npz               对比数据缓存
"""
from __future__ import annotations

import io
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from herb import Drying, march, R0, C0, L_VAP, H_MASS, H_CONV   # noqa: E402

RES = os.path.join(ROOT, 'results')
REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
for _d in (RES, REP, FIG):
    os.makedirs(_d, exist_ok=True)

LOG = io.open(os.path.join(REP, 'ROUTE_G1.log'), 'w', encoding='utf-8')
MD = io.open(os.path.join(REP, 'ROUTE_G1.md'), 'w', encoding='utf-8')


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    MD.write(s + '\n')
    MD.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


CAP = 400 * 3600.0
DT_LONG = 20.0
EPS_LIST = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)


def run_case(prob, eps, t_end, dt, shrink=False, stop_c=None, diag=True):
    s = Drying(prob, N=20, shrinkage=shrink, latent=eps)
    snaps = np.arange(dt, t_end + 1e-9, dt)
    t0 = time.time()
    ts, Th, Ch, td, D = march(s, [(t_end, dt)], snaps, stop_c=stop_c, diag=diag)
    return s, ts, Th, Ch, td, D, time.time() - t0


# ================================================================ I0  湿球
log('# 创新路线 G1：相变潜热（Luikov L2）与连通性分析')
log('')
log('## 0. 潜热为什么不可忽略：Kossovitch 数与湿球温度')
log('')
cp1, rho1 = 2600.0, 820.0
rho_d1 = rho1 / (1.0 + C0)
dC = C0 - 0.15
dT = 50.165 - 28.0
Ko = rho_d1 * L_VAP * dC / (rho1 * cp1 * dT)
log('```')
log('单位体积显热（升温 ΔT=%.2f K）      ρ·cp·ΔT   = %.4e J/m³' % (dT, rho1 * cp1 * dT))
log('单位体积潜热（失水 ΔC=%.2f kg/kg）  ρ_d·L·ΔC = %.4e J/m³' % (dC, rho_d1 * L_VAP * dC))
log('Kossovitch 数  Ko = ρ_d·L·ΔC / (ρ·cp·ΔT) = %.1f' % Ko)
log('```')
log('')
log('**基准必须统一**：ρ_d = ρ(C₀)/(1+C₀) = %.1f kg/m³ 是干物质密度，'
    'ρ·cp 是**湿料**体积热容。'
    % rho_d1)
log('若写成 `Ko = L·ΔC/(cp·ΔT)` 会得到 %.0f —— 那是把「每 kg 干料」的潜热'
    '除上「每 kg 湿料」的显热，混了基准，**是错的**。' % (L_VAP * dC / (cp1 * dT)))
log('')


def p_sat(TK):
    """水饱和蒸气压 [Pa]，Antoine 式（0–100 °C）"""
    Tc = TK - 273.15
    return 133.322 * 10 ** (8.07131 - 1730.63 / (233.426 + Tc))


def wet_bulb(Tdry_C, W, p=101325.0):
    """空气湿球温度（迭代解湿度平衡）"""
    cpda, cpv, hfg = 1005.0, 1850.0, 2.45e6

    def Ws(Tc):
        ps = 133.322 * 10 ** (8.07131 - 1730.63 / (233.426 + Tc))
        return 0.622 * ps / (p - ps)

    f = lambda Tw: hfg * (Ws(Tw) - W) - (cpda + W * cpv) * (Tdry_C - Tw)
    return brentq(f, 0.0, Tdry_C - 1e-6)


Tw0 = wet_bulb(28.0, 0.01963)
Tw1 = wet_bulb(50.165, 0.04986)
log('附件1 首段（T=28.0 °C, W=0.0196，RH≈81%%）→ 湿球 **%.2f °C**；'
    '末段（T=50.17 °C, W=0.0499，RH≈57%%）→ 湿球 **%.2f °C**。' % (Tw0, Tw1))
log('')
log('恒速干燥期表面温度应落在**湿球温度**附近（%.1f–%.1f °C）。' % (Tw0, Tw1))
log('这道出了 ε 的真实取值区间：题目原式 ε=0 让表面趋向**干球** 50 °C（偏高），'
    '而 ε=1 把表面压到 12.5 °C（**远低于湿球**，偏高估计）。')
log('下面用 ε 扫描给出这一判断的定量依据。')
log('')

# ================================================================ I1  ε 敏感性
log('## 1. 相变因子 ε 敏感性')
log('')
log('改进的能量方程： `ρcp·∂T/∂t = (1/r)∂/∂r[r·k·∂T/∂r] + ε·ρ_d·L·∂C/∂t`')
log('ε=0 即题目原式；ε=1 即 Luikov L2 全相变耦合。')
log('')
log('### 1.1 P1 窗口（附录2，1800 s）')
log('')
log('| ε | T_center(1800s)/°C | T_surf(1800s)/°C | min T_surf/°C | C_surf(1800s) |')
log('|---|---|---|---|---|')
p1 = {}
for eps in EPS_LIST:
    s, ts, Th, Ch, _, D, wt = run_case(1, eps, 1800.0, 1.0)
    p1[eps] = (ts, Th, Ch, s)
    log('| %.2f | %.4f | %.4f | %.3f | %.5f |'
        % (eps, Th[-1][0] - 273.15, Th[-1][-1] - 273.15,
           Th[:, -1].min() - 273.15, Ch[-1][-1]))
log('')
log('> **关键**：附录2 的 `D = 7e-9·exp(−0.89/C)` **不含温度**，'
    '水分方程与能量方程完全解耦 ——')
log('> 无论 ε 取何值，P1 的水分浓度场逐点恒等，潜热**只改变温度场**。'
    '这正是「预热平衡阶段」两方程可分开处理的原因。')
log('')

log('### 1.2 长时间场景（判据 药材各处 C < 0.15，dt=%.0f s）' % DT_LONG)
log('')
log('| 场景 | ε | t_dry /h | min T_center/°C | min T_surf/°C | Q_evap /(kg/m) '
    '| E_lat /(J/m) | E_conv /(J/m) | E_lat/E_conv | 墙钟/s |')
log('|---|---|---|---|---|---|---|---|---|---|')
long_res = {}
for tag, prob, shrink in (('P3', 3, False), ('P4', 4, True)):
    for eps in EPS_LIST:
        s, ts, Th, Ch, td, D, wt = run_case(prob, eps, CAP, DT_LONG,
                                            shrink=shrink, stop_c=0.15)
        long_res[(tag, eps)] = dict(ts=ts, T=Th, C=Ch, td=td, D=D, wt=wt, s=s)
        log('| %s | %.2f | %.4f | %.4f | %.4f | %.4e | %.4e | %.4e | %.4f | %.1f |'
            % (tag, eps, td / 3600, Th[:, 0].min() - 273.15, Th[:, -1].min() - 273.15,
               D['Q_evap'], D['E_lat'], D['E_conv'], D['E_lat'] / D['E_conv'], wt))
log('')
log('Q_evap、E_lat、E_conv 均为**单位药材长度**的累计量（正值 = 失水 / 吸热）。')
log('')
log('> **E_lat 一列各 ε 相同不是 bug**：E_lat = L·Q_evap 是「实际蒸发掉的水带走的潜热」，')
log('> 而 Q_evap 由质量守恒决定（初含水 − 终含水），与能量方程怎么算无关 —— 所以 E_lat 在数值上')
log('> 就该与 ε 无关（P4 因收缩路径依赖，ε 间有 0.4% 的小差异）。')
log('> ε 改变的是**这些潜热从哪里来**（从对流供热里扣，还是从显热里扣），不是潜热总量本身。')
log('>')
log('> **E_lat/E_conv 一列要反过来读**：它衡量的是「对流供热的账面值」相对「真实潜热需求」差多少。')
log('> ε=0（题目原式）的 E_conv 只够覆盖真实潜热需求的 1/%.1f；'
    % (long_res[('P3', 0.0)]['D']['E_lat'] / long_res[('P3', 0.0)]['D']['E_conv']))
log('> 也就是说题目模型把干燥所需的能量**少算了 %.0f 倍**——不是"多花了 %.0f 倍能量"。'
    % (long_res[('P3', 0.0)]['D']['E_lat'] / long_res[('P3', 0.0)]['D']['E_conv'],
       long_res[('P3', 0.0)]['D']['E_lat'] / long_res[('P3', 0.0)]['D']['E_conv']))
log('')
log('> 对照湿球温度 %.1f–%.1f °C：ε=0 的表面最低温 28.0 °C（= 初温，全程只升不降），'
    'ε=1 则低至 %.1f °C。'
    % (Tw0, Tw1, long_res[('P3', 1.0)]['T'][:, -1].min() - 273.15))
log('> **物理上合理的 ε 应使表面温度落在湿球附近**，由表可见大约在 ε ≈ 0.1–0.25。'
    'ε=1（Luikov 全相变）在本问题参数下明显过强。')
log('')
log('> **口径说明**：本节 ε 扫描在统一廉价配置（N=20，dt=%.0f s）下进行，'
    '以保证各 ε 之间**离散条件完全相同** —— 对比的是 ε 的效应，不是绝对数值。' % DT_LONG)
try:
    _g0 = np.load(os.path.join(RES, 'G0.npz'))
    _tp = float(_g0['t_dry3'])
    _tc = long_res[('P3', 0.0)]['td']
    log('> 同一 P3/ε=0：生产配置（N=200，dt≤2.5 s）t_dry = %.4f h，廉价配置 %.4f h，'
        % (_tp / 3600, _tc / 3600))
    log('> 相差 %+.0f s（%+.3f%%）。论文最终数值一律取生产配置（reports/ROUTE_G0.md）。'
        % (_tc - _tp, (_tc - _tp) / _tp * 100))
except Exception as _e:
    log('> （未能读取 results/G0.npz：%s，口径说明省略）' % _e)
log('')

# ---- 能量收支
for tag in ('P3', 'P4'):
    d0, d1 = long_res[(tag, 0.0)], long_res[(tag, 1.0)]
    log('**%s 能量收支**（每米药材，初始侧面积 %.4f m²/m）：' % (tag, 2 * np.pi * R0))
    log('')
    log('| 项 | ε=0（题目原式） | ε=1（Luikov L2） | 倍数 |')
    log('|---|---|---|---|')
    log('| 对流供热 E_conv /(J/m) | %.4e | %.4e | %.2f× |'
        % (d0['D']['E_conv'], d1['D']['E_conv'], d1['D']['E_conv'] / d0['D']['E_conv']))
    log('| 蒸发水量 Q_evap /(kg/m) | %.4e | %.4e | %.3f× |'
        % (d0['D']['Q_evap'], d1['D']['Q_evap'], d1['D']['Q_evap'] / d0['D']['Q_evap']))
    log('| 潜热耗散 E_lat /(J/m) | 0（被忽略） | %.4e | — |' % d1['D']['E_lat'])
    log('| 末期显热蓄存 E_sto /(J/m) | %.4e | %.4e | — |'
        % (d0['D']['E_sto'], d1['D']['E_sto']))
    log('| 潜热/对流 | — | %.4f | — |' % (d1['D']['E_lat'] / d1['D']['E_conv']))
    log('')

# ================================================================ I2  主对比
log('## 2. G0(ε=0) vs G1(ε=1) 主对比')
log('')


def cmp_metrics(tsA, TA, CA, tsB, TB, CB, tdA, tdB):
    n = min(len(tsA), len(tsB))
    dT = TB[:n] - TA[:n]
    dC = CB[:n] - CA[:n]
    out = {}
    for nm, ix in (('center', 0), ('surf', -1), ('global', slice(None))):
        out['dT_max_' + nm] = float(np.max(np.abs(dT[:, ix])))
        out['dT_rmse_' + nm] = float(np.sqrt(np.mean(dT[:, ix] ** 2)))
        out['dC_max_' + nm] = float(np.max(np.abs(dC[:, ix])))
        out['dC_rmse_' + nm] = float(np.sqrt(np.mean(dC[:, ix] ** 2)))
    out['dt_dry'] = (tdB - tdA) / 3600.0
    return out


log('### 2.1 场量偏差')
log('')
log('| 场景 | 位置 | ΔT_max /K | ΔT_RMSE /K | ΔC_max | ΔC_RMSE |')
log('|---|---|---|---|---|---|')
mk1 = cmp_metrics(p1[0.0][0], p1[0.0][1], p1[0.0][2],
                  p1[1.0][0], p1[1.0][1], p1[1.0][2], 0.0, 0.0)
for nm, lab in (('center', '中心'), ('surf', '表面'), ('global', '全域')):
    log('| S1 (P1, 1800 s) | %s | %.4f | %.4f | %.3e | %.3e |'
        % (lab, mk1['dT_max_' + nm], mk1['dT_rmse_' + nm],
           mk1['dC_max_' + nm], mk1['dC_rmse_' + nm]))
for tag in ('P3', 'P4'):
    a, b = long_res[(tag, 0.0)], long_res[(tag, 1.0)]
    mk = cmp_metrics(a['ts'], a['T'], a['C'], b['ts'], b['T'], b['C'], a['td'], b['td'])
    long_res[(tag, 'mk')] = mk
    for nm, lab in (('center', '中心'), ('surf', '表面'), ('global', '全域')):
        log('| %s (全程) | %s | %.4f | %.4f | %.3e | %.3e |'
            % (tag, lab, mk['dT_max_' + nm], mk['dT_rmse_' + nm],
               mk['dC_max_' + nm], mk['dC_rmse_' + nm]))
log('')
log('### 2.2 烘干时间')
log('')
log('| 场景 | t_dry(G0) /h | t_dry(G1) /h | Δt_dry /h | 相对偏差 |')
log('|---|---|---|---|---|')
for tag in ('P3', 'P4'):
    a, b = long_res[(tag, 0.0)]['td'], long_res[(tag, 1.0)]['td']
    log('| %s | %.4f | %.4f | %+.4f | %+.2f%% |'
        % (tag, a / 3600, b / 3600, (b - a) / 3600, 100 * (b - a) / a))
log('')

# ================================================================ I3 连通性
log('## 3. 孔隙率 / 饱和度 / 逾渗连通性（P4 几何）')
log('')
sd = long_res[('P4', 0.0)]
ts4, C4 = sd['ts'], sd['C']
s4 = sd['s']
V = s4.V
rho_w = 1000.0
r = np.linspace(0.0, R0, 21)
Rt = np.array([float(s4.R_f(t)) for t in ts4])
lam = Rt / R0
Rmin = 1.198 / 100.0

Cbar = (C4 * V).sum(axis=1) / V.sum()
rho_app = 760.0 + 90.0 * Cbar                       # 表观密度（附录4）
theta_w = Cbar * rho_app / ((1.0 + Cbar) * rho_w)   # 体积含水率

log('### 3.1 纯几何：附件2 蕴含的硬约束')
log('')
log('干物质体积守恒（1D 径向，轴向不收缩）⟹ `φ(t) = 1 − (1−φ₀)(R₀/R)²`，'
    'φ ≥ 0 要求')
log('')
log('```')
log('1 − φ₀ ≤ (R_min/R₀)² = (%.3f/%.1f)² = %.4f  ⟹  **φ₀ ≥ %.4f**'
    % (Rmin * 100, R0 * 100, (Rmin / R0) ** 2, 1 - (Rmin / R0) ** 2))
log('```')
log('')
log('由附录4 反推初始体积含水率：`θ_w0 = C₀ρ(C₀)/[(1+C₀)ρ_w] = %.4f`。' % theta_w[0])
log('')
log('### 3.2 ⚠ 数据自洽性检验：附件2 与水分收支不自洽')
log('')
phiG = 1.0 - (1.0 - theta_w[0]) * (R0 / Rt) ** 2      # 取 φ₀ = θ_w0（近饱和假设）
SG = theta_w / phiG
log('取 φ₀ = θ_w0 = %.4f（初始近饱和，S₀ = 1）：' % theta_w[0])
log('')
log('| t/h | C̄ | θ_w | φ(几何) | S |')
log('|---|---|---|---|---|')
for h in (0, 3, 6, 12, 18, 24, 36, 50.9):
    k = int(np.argmin(np.abs(ts4 - h * 3600)))
    log('| %.1f | %.4f | %.4f | %.4f | %.4f |' % (h, Cbar[k], theta_w[k], phiG[k], SG[k]))
log('')
log('**S 在 t≈6 h 达到 %.4f > 1 —— 物理上不可能。**' % SG.max())
log('')
log('原因：附件2 给出的 R(t) 在前期收缩过快（0→6 h 半径即由 2.00 降到约 %.2f cm），'
    % (Rt[np.argmin(np.abs(ts4 - 6 * 3600))] * 100))
log('快于水分流失所能解释的体积减少。真实药材的干缩还包含受热软化、细胞塌陷等'
    '与含水率**非一一对应**的机制，附件2 是实测拟合，本身不满足模型的体积收支。')
log('**结论：不能直接用 `φ = 1 − (1−φ₀)(R₀/R)²` 做饱和度分析。**')
log('')
log('### 3.3 改用「干物质 + 固相真密度」口径')
log('')
log('设固相真密度 ρ_s，则 `φ(t) = 1 − ρ_d(t)/ρ_s`，其中均匀收缩下 '
    '`ρ_d(t) = ρ_d0/λ(t)²`。')
rho_s = 1400.0
rho_d0 = (760.0 + 90.0 * C0) / (1.0 + C0)
log('取 ρ_s = %.0f kg/m³（木质纤维素类固相约 1300–1500），ρ_d0 = %.2f kg/m³：'
    % (rho_s, rho_d0))
log('')
log('```')
log('φ₀ = 1 − ρ_d0/ρ_s = %.4f        （φ ≥ 0 要求 ρ_s ≥ ρ_d0/λ_min² = %.1f ✓）'
    % (1 - rho_d0 / rho_s, rho_d0 / lam.min() ** 2))
log('```')
log('')
phi = 1.0 - (rho_d0 / lam ** 2) / rho_s
S = theta_w / phi
log('| t/h | C̄ | θ_w | φ | S |')
log('|---|---|---|---|---|')
for h in (0, 6, 12, 18, 24, 30, 36, 42, 48, 50.9):
    k = int(np.argmin(np.abs(ts4 - h * 3600)))
    log('| %.1f | %.4f | %.4f | %.4f | %.4f |' % (h, Cbar[k], theta_w[k], phi[k], S[k]))
log('')
log('S 从 %.4f 单调降到 %.4f —— 这才是可用于逾渗分析的饱和度轨迹。'
    % (S[0], S[-1]))
log('')

# ================================================================ I4 C_c 三路
log('## 4. 临界含水率 C_c 的三路交叉')
log('')
log('### A. 输运塌缩 `D(C)/D(C₀) = 1%`')
log('')
log('由于 `D = b·exp(−a/C)·exp(−3850/T)`，在**同一温度**下 T 因子严格抵消，'
    '故 C_c 与温度无关：')
log('```')
log('C_c = a / [ ln(100) + a/C₀ ]')
log('```')
log('')
log('| 物性 | a | C_c | 与判据 0.15 的关系 |')
log('|---|---|---|---|')
for nm, a_ in (('附录2 (P1)', 0.89), ('附录3 (P2/P3)', 0.45), ('附录4 (P4)', 0.30)):
    cc = a_ / (np.log(100.0) + a_ / C0)
    log('| %s | %.2f | **%.4f** | %s |'
        % (nm, a_, cc, '判据高于塌缩点' if 0.15 > cc else '判据低于塌缩点'))
log('')
log('**这是纯代数结果，与 ε 无关**（两种路线的 D 公式相同），所以三路交叉的'
    '差异只可能来自 B、C。')
log('')
log('### B. 干燥速率拐点')
log('')
a3 = long_res[('P3', 0.0)]
ts3, C3 = a3['ts'], a3['C']
Cb3 = (C3 * V).sum(axis=1) / V.sum()
rate = -np.gradient(Cb3, ts3)
acc = np.gradient(rate, ts3)               # d²C̄/dt²（>0 表示降速）
m = rate > 0
kmax = int(np.argmax(acc))
_cb_knee = float(Cb3[kmax])
_t_knee = float(ts3[kmax]) / 3600.0
log('`−dC̄/dt` 从 t=0⁺ 起**单调下降**（%.3e → %.3e 1/s），全程**不存在恒速干燥段**。'
    % (rate[0], rate[-1]))
log('')
log('| t/h | C̄ | −dC̄/dt /(1/s) |')
log('|---|---|---|')
for h in (0.5, 3, 6, 12, 24, 36, 48, 57):
    k = int(np.argmin(np.abs(ts3 - h * 3600)))
    log('| %.1f | %.4f | %.3e |' % (h, Cb3[k], rate[k]))
log('')
log('→ 以「降速最快点」`max d²C̄/dt²` 作弱代理，得 C̄ ≈ %.4f（t ≈ %.2f h），'
    '**它并不是物理意义上的临界含水率**。' % (_cb_knee, _t_knee))
log('')
_D3b = 2.4e-3 * np.exp(-0.45 / 2.55) * np.exp(-3850.0 / 301.15)
_D3 = 2.4e-3 * np.exp(-0.45 / 2.55) * np.exp(-3850.0 / 323.0)
log('**原因**：附录3 的 D 随温度从 %.2e（28 °C）升到 %.2e m²/s（50 °C），'
    % (_D3b, _D3))
log('`Bi_m = h_m·R/D` 相应为 %.2f → %.2f（量级 1，内部扩散阻力略大于外部膜阻力，但不是 ≫1）。'
    % (H_MASS * R0 / _D3b, H_MASS * R0 / _D3))
log('真正的判据在计算里：**表面浓度从第一分钟起就往下掉**（C_thr=2.0 的前沿 t=0.13 h 就出现，'
    '见 §5），根本不存在「表面维持饱和」的恒速段。')
log('故速率从第一秒起就单调衰减；题目所说的「恒温干燥段」不是本模型的内部转折，'
    '而是外部烘房条件的描述。')
log('')
log('### C. 饱和度穿越 S_c')
log('')
log('| S_c | 穿越时刻 t/h | 对应 C̄ |')
log('|---|---|---|')
for Sc in (0.2, 0.25, 0.3, 0.4, 0.5):
    idx = np.where(S < Sc)[0]
    if len(idx):
        k = idx[0]
        log('| %.2f | %.2f | %.4f |' % (Sc, ts4[k] / 3600, Cbar[k]))
    else:
        log('| %.2f | 未穿越（末值 %.4f） | — |' % (Sc, S[-1]))
log('')
log('### 三路交叉结论')
log('')
_i3 = np.where(S < 0.3)[0]
_i2 = np.where(S < 0.2)[0]
_cc3 = ('%.4f' % Cbar[_i3[0]]) if len(_i3) else '未穿越'
_cc2 = ('%.4f' % Cbar[_i2[0]]) if len(_i2) else '未穿越（末值 S=%.4f）' % S[-1]
log('| 路径 | 依据 | C_c |')
log('|---|---|---|')
log('| A（附录3，P3 用） | D/D₀ = 1%% | %.4f |' % (0.45 / (np.log(100.0) + 0.45 / C0)))
log('| A（附录4，P4 用） | D/D₀ = 1%% | %.4f |' % (0.30 / (np.log(100.0) + 0.30 / C0)))
log('| B | 速率曲线拐点 | 不存在真拐点（单调降速），弱代理 %.3f |' % _cb_knee)
log('| C | S(t) 穿越 S_c=0.3 / 0.2 | %s / %s |' % (_cc3, _cc2))
log('')
log('**诚实结论**：三路**并不收敛**。路径 A 是纯代数塌缩（附录4 给 %.3f，'
    '远低于判据 0.15），路径 B 在本构关系下不存在，路径 C 给出 %s–%s。'
    % (0.30 / (np.log(100.0) + 0.30 / C0), _cc3, _cc2))
log('')
log('→ 「D(C) 塌缩」「逾渗断连」「两阶段转折」在本问题中是**三个不同尺度的现象**，'
    '不能互相印证。这本身是有价值的定量否定结论，避免了把类比当作机理。')
log('')

# ================================================================ I5 √t 前沿
log('## 5. 干燥前沿的 √t 律')
log('')
log('定义前沿 r_f(t) = 满足 C(r,t) = C_thr 的**最内侧**半径，干层厚度 e(t) = R₀ − r_f(t)。')
log('')
log('| C_thr | 首现 t₀/h | 触心 t_end/h | e = k·√(t−t₀)，k /(cm/√s) | R² |')
log('|---|---|---|---|---|')
front = {}
for Cthr in (1.0, 1.5, 2.0):
    tt, ee = [], []
    for k in range(len(ts3)):
        below = np.where(C3[k] < Cthr)[0]
        if len(below) and below[0] > 0:
            j = below[0]
            rr = np.interp(Cthr, [C3[k][j], C3[k][j - 1]], [r[j], r[j - 1]])
            tt.append(ts3[k])
            ee.append((R0 - rr) * 100)
    if len(tt) < 20:
        log('| %.1f | 未形成前沿 | — | — | — |' % Cthr)
        continue
    tt, ee = np.array(tt), np.array(ee)
    m2 = ee < 0.98 * R0 * 100                 # 剔除前沿已抵达中心之后的平台段
    tt, ee = tt[m2], ee[m2]
    x = np.sqrt(tt - tt[0])
    k_ = float((x * ee).sum() / (x * x).sum())          # 过原点最小二乘
    pred = k_ * x
    r2 = 1 - ((ee - pred) ** 2).sum() / ((ee - ee.mean()) ** 2).sum()
    front[Cthr] = (tt, ee, k_, r2)
    log('| %.1f | %.2f | %.2f | %.4f | %.4f |'
        % (Cthr, tt[0] / 3600, tt[-1] / 3600, k_, r2))
log('')
log('拟合窗口取「前沿出现 → 前沿抵达中心」；斜率过原点，故 e(t₀)=0 自动满足。')
log('')

# 前沿推进指数 α： e ∝ t^α
log('幂指数 α（e(t) vs t 双对数回归，同一窗口）：')
log('')
log('| C_thr | α | R² | 与 √t（α=0.5）比较 |')
log('|---|---|---|---|')
for Cthr, (tt, ee, k_, r2) in front.items():
    m2 = ee > 0.05
    ax = np.log(tt[m2]); ay = np.log(ee[m2])
    A = np.vstack([ax, np.ones_like(ax)]).T
    c, *_ = np.linalg.lstsq(A, ay, rcond=None)
    pr = A @ c
    r2b = 1 - ((ay - pr) ** 2).sum() / ((ay - ay.mean()) ** 2).sum()
    log('| %.1f | %.4f | %.4f | %s |'
        % (Cthr, c[0], r2b, '接近 √t' if abs(c[0] - 0.5) < 0.15 else '快于 √t'))
log('')

np.savez_compressed(os.path.join(RES, 'G1.npz'),
                    eps_list=np.array(EPS_LIST),
                    ts4=ts4, Cbar=Cbar, theta_w=theta_w, phi=phi, S=S, phiG=phiG, SG=SG,
                    ts3=ts3, Cb3=Cb3, rate=rate, r=r)
log('写出 results/G1.npz')

# ================================================================ 图
import matplotlib                                                    # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import style                                                          # noqa: E402
style.use(lang='zh', size='paper')           # 全局：中文字体 + 论文 6.30 in 版式
from matplotlib.ticker import NullFormatter                           # noqa: E402

# 配色（style.py）：
#   ε / C_thr / S_c 都是**有序**量 → 同色相饱和度渐变 ramp()，浅 → 艳；
#   P3/P4 是**分类**量 → 两色相 + 标记/线型冗余编码（不用红/绿配对）；
#   关键点（湿球锚、判据 0.15、D 塌缩点）→ hl() 强调 / dim() 压暗。
C_EPS = style.ramp('latent', len(EPS_LIST))       # ε：0 → 1 相变耦合由弱到强

# 本节 ε 扫描跑在统一廉价配置（N=20、dt=20 s）上，其 ε=0 的 t_dry 比生产配置
# （N=200、dt≤2.5 s ＝ 表1–6 口径）高约 0.1%。图内各 ε 之间可比，但印出的数字
# 与交付表有系统性小差，必须写出口径（详见 ROUTE_G1.md §1.2）。
TD3_P, TD4_P = style.prod_tdry()
# ⚠️ 行尾必须显式 '\n'：相邻字面量是拼接，不写就拼成一条 1.01 倍图宽的单行。
CALIBER = ('口径：本节 ε 扫描为统一廉价配置（N=20、dt=20 s），同一图内各 ε 可比；\n'
           '生产配置（N=200、dt≤2.5 s，即表1–6 口径）P3 %.4f h、P4 %.4f h，'
           '两者相差约 0.1%%。' % (TD3_P, TD4_P))

# --- 图1 P1 升温段：潜热对中心 / 表面温度的影响
fig = plt.figure(figsize=(6.30, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.30)
for j, (ix, dx) in enumerate(((0, -0.14), (-1, -0.16))):
    ax = fig.add_subplot(gs[0, j])
    for i, epsv in enumerate(EPS_LIST):
        ax.plot(p1[epsv][0] / 60.0, p1[epsv][1][:, ix] - 273.15,
                color=C_EPS[i], lw=1.5, label='ε=%.2f' % epsv)
    # 湿球温度带是**表面**的边界条件锚（恒速段表面温度应落在湿球附近），只画在 (b)。
    # 画到 (a) 中心温度上是概念错误：中心不受湿球约束，把两个不同物理量摆在同一
    # 高度上比较，读者会以为中心温度也应该落在带内。
    if j == 1:
        ax.axhspan(Tw0, Tw1, color=style.hl('latent'), alpha=0.12, lw=0,
                   zorder=0, label='湿球温度带 %.1f–%.1f°C' % (Tw0, Tw1))
        # ε=1（最艳的那条）把表面压到 12.5 ℃，**远低于**湿球下界 —— 这不是"模型坏了"，
        # 而是 ε=1 是潜热效应的**上界**（把全部相变潜热都计入、且无其他散热途径）。
        # 不写明，读者会把这条曲线读成一个越界的坏结果，进而怀疑整条 G1 路线。
        #
        # 位置约束（第一版踩过）：ε=1 曲线在 x≈4–11 min 区间内 y 只有 12.5→17 ℃，
        # 而右下方恰好是 (b) 唯一的空白区。若文字块左缘越过 x≈11 min，白底框就会把
        # ε=1 曲线**整段盖掉**（读者看到曲线凭空中断），这比压字更严重。
        # 故：① 文字压缩到 3 行、最长行约 88 pt ≈ 面板宽 0.52（左缘落在 x≈13 min）；
        #     ② 完整的物理解释从图内移到脚注（见下方 EPS_NOTE），图内只留结论。
        # 颜色用哑光金而非洋红：这三个数（12.5 / 25.5 / 0.10–0.25）是本节要读者
        # 抄走的**结论数字**；洋红留给数据关键点（转折点、判据穿越）。
        ax.annotate('ε=1 = 潜热上界（非失真）\n'
                    '表面最低 12.5 ℃ < 湿球 25.5 ℃\n'
                    '标定 ε≈0.10–0.25 落入湿球带',
                    xy=(0.985, 0.015), xycoords='axes fraction', ha='right',
                    va='bottom', fontsize=6.2, color=style.C('gold'), zorder=6,
                    fontweight='bold', linespacing=1.25,
                    bbox=dict(boxstyle='square,pad=0.22', fc='white', ec='none',
                              alpha=0.90))
    else:
        ax.text(0.035, 0.05, '中心温度不受湿球约束', transform=ax.transAxes,
                fontsize=6.4, color='#6b6b6b', ha='left', va='bottom', zorder=6,
                bbox=dict(boxstyle='square,pad=0.25', fc='white', ec='none',
                          alpha=0.88))
    ax.set_xlabel('时间 / min')
    ax.set_ylabel('中心温度 / °C' if j == 0 else '表面温度 / °C')
    style.panel(ax, '(a)' if j == 0 else '(b)', dx=dx, fs=8.8)
    # 图例占 0.01,0.80→0.54,0.99（a）/ 0.01,0.74→0.89,0.99（b）：(b) 多一条
    # 「湿球温度带 …」标签，盒子又宽又高。两条曲线都单调升到右上角，靠眼测调 loc
    # 必压曲线（audit 实测命中 122 / 271 个顶点）；改为把上界抬 40%（曲线上界降到
    # 1/1.40 = 0.71 < 图例底边 0.74）。改完必须跑 audit 复核。
    style.headroom(ax, 0.40)
    ax.legend(fontsize=7.0, loc='upper left', ncol=2, labelspacing=0.28,
              columnspacing=0.7, handlelength=1.3, borderpad=0.2)
# ε=1 的物理解释从图内移到脚注（图内只留 3 行结论，否则白底框会盖断 ε=1 曲线）。
# style.note 是 fig.text(..., va='top')，**两次调用会原地叠字**，必须用 '\n' 拼成一条。
# ⚠️ fig.text **不自动换行**：单行超过 ~453 pt（= 6.30 in = 160 mm 正文宽）会溢出图外，
#    再被 bbox_inches='tight' 吃进去，出图就宽于 A4 正文栏 —— 必须手工断行。
#    按 5.8 pt 计，单行安全上限约 60 个汉字（或 130 个西文）。
EPS_NOTE = ('ε=1 = 潜热效应上界（潜热全计入、无其他散热途径）：其表面 12.5 ℃ 低于湿球下界 25.5 ℃\n'
            '属模型上界而非失真；标定 ε≈0.10–0.25 时表面曲线落入湿球带。'
            '故正文能耗结论取 ε=1、温度结论取标定 ε。')
style.note(fig, CALIBER + '\n' + EPS_NOTE)
style.save(fig, 'G1_eps_T'); style.report(fig, 'G1_eps_T'); plt.close(fig)

# --- 图2 烘干时间对 ε 的敏感性 / 中心含水率 G0 vs G1
fig = plt.figure(figsize=(6.30, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.30)
ax = fig.add_subplot(gs[0, 0])
for tag, c, mk in (('P3', style.C('temp'), 'o'), ('P4', style.C('energy'), 's')):
    ax.plot(EPS_LIST, [long_res[(tag, e)]['td'] / 3600 for e in EPS_LIST],
            mk + '-', color=c, ms=3.6, lw=1.5, label=tag)
ax.set_xlabel('相变因子 ε')
# 纵轴必须截断：两条曲线分别落在 57→61 与 51→58 h，从 0 起会把「潜热拉长 3.7/7.0 h」
# 这个唯一结论压成看不见；截断轴会把小效应放大成跳台阶，故在轴名里写明截断。
ax.set_ylabel('烘干时间 $t_{dry}$ / h（纵轴自 45 h 起，已截断）')
ax.legend(fontsize=7.0, loc='best', labelspacing=0.30)
style.panel(ax, '(a)', dx=-0.14, fs=8.8)
ax = fig.add_subplot(gs[0, 1])
# 中心含水率：色相按 ε 有序（浅 = ε0，艳 = ε1），线型按场景作冗余编码
C_ER = style.ramp('latent', 2, lo=(0.55, 0.66), hi=(0.98, 0.44))
for tag, ls in (('P3', '-'), ('P4', '--')):
    n = min(len(long_res[(tag, 0.0)]['C']), len(long_res[(tag, 1.0)]['C']))
    th = long_res[(tag, 0.0)]['ts'][:n] / 3600.0
    ax.plot(th, long_res[(tag, 0.0)]['C'][:n, 0], color=C_ER[0], ls=ls, lw=1.3,
            label='%s ε=0' % tag)
    ax.plot(th, long_res[(tag, 1.0)]['C'][:n, 0], color=C_ER[1], ls=ls, lw=1.6,
            label='%s ε=1' % tag)
ax.axhline(0.15, color=style.dim('bad', 0.95), ls=':', lw=1.0, label='判据 0.15')
ax.set_xlabel('时间 / h'); ax.set_ylabel('中心水分浓度 / (kg/kg)')
ax.legend(fontsize=7.0, loc='upper right', labelspacing=0.28, handlelength=1.4,
          borderpad=0.2)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.note(fig, CALIBER)
style.save(fig, 'G1_compare'); style.report(fig, 'G1_compare'); plt.close(fig)

# --- 图3 P4 孔隙率 / 饱和度轨迹与逾渗阈值
fig = plt.figure(figsize=(6.30, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.30)
ax = fig.add_subplot(gs[0, 0])
# 几何口径是被 §3.2 否定的路径 → 同色相低饱和虚线，与固相口径拉开层次
ax.plot(ts4 / 3600, theta_w, color=style.hl('moist'), lw=1.6,
        label='体积含水率 θ_w')
ax.plot(ts4 / 3600, phi, color=style.hl('shrink'), lw=1.6,
        label='孔隙率 φ（固相口径）')
ax.plot(ts4 / 3600, phiG, color=style.dim('shrink', 0.85), ls='--', lw=1.2,
        label='孔隙率 φ（几何口径，含不自洽）')
ax.set_xlabel('时间 / h'); ax.set_ylabel('体积分数')
ax.legend(fontsize=7.0, loc='upper right', labelspacing=0.30)
style.panel(ax, '(a)', dx=-0.14, fs=8.8)
ax = fig.add_subplot(gs[0, 1])
# 阈值有序：浅 → 艳；三条阈值线并入图例——7 pt 内联标签无论放哪都被两条 S(t)
# 曲线穿过（见前一版 _preview）。
# ⚠️ 2026-09-12：原先写「右上角本为空域」是**看走眼**了 —— S(t) 一路升到右上角，
#    audit 实测图例盒 -0.02,0.78→0.99,0.99 压住 2345 个顶点，且左缘已经出轴。
#    现在靠①缩短标签②style.headroom 抬上界，两处一起解决。
for Sc, c in zip((0.2, 0.25, 0.3), style.ramp('temp', 3)):
    ax.axhline(Sc, color=c, ls=':', lw=1.0, label='阈值 %.2f' % Sc)
ax.plot(ts4 / 3600, S, color=style.hl('latent'), lw=1.8, label='固相口径 S(t)')
ax.plot(ts4 / 3600, SG, color=style.dim('latent', 0.85), ls='--', lw=1.2,
        label='几何口径 S(t)')      # 「含不自洽」已由下方 style.mark 就地标注，不重复
# 几何口径的 S(t) 峰值 > 1 —— 饱和度定义上不可能超过 1。这是「附件2 的 R(t) 与
# 附录4 的 ρ(C) 不能同时满足干物质守恒」的直接可见证据（A3c 给出偏差 6.7%），
# 必须标出来，否则读者会把它当成一条真结果去引用。
_ksg = int(np.argmax(SG))
if SG[_ksg] > 1.0:
    style.mark(ax, ts4[_ksg] / 3600, float(SG[_ksg]),
               '峰值 %.2f > 1\n物理不可能（口径不自洽）' % SG[_ksg],
               key='bad', xytext=(10, -30), fs=6.6)
ax.set_xlabel('时间 / h'); ax.set_ylabel('饱和度 S')
# 图例盒实测 -0.02,0.78→0.99,0.99 —— 左缘出轴（标签过长）、且压住 S(t) 的 2345 个顶点。
# 两处一起改：① 标签去掉与 style.mark 重复的「含不自洽」（那句已在图上标了）；
#            ② 上界抬 35%，把 S(t) 的平台段压到 0.74 以下。
ax.legend(fontsize=7.0, loc='upper right', ncol=2, labelspacing=0.28,
          columnspacing=0.7, handlelength=1.4)
style.headroom(ax, 0.35)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.note(fig, CALIBER)
style.save(fig, 'G1_S'); style.report(fig, 'G1_S'); plt.close(fig)

# --- 图4 干燥前沿的 √t 律
C_THR = style.ramp('latent', len(front))          # C_thr 有序：1.0 → 2.0
fig = plt.figure(figsize=(6.30, 2.95))
gs = fig.add_gridspec(1, 2, wspace=0.30)
ax = fig.add_subplot(gs[0, 0])
for i, (Cthr, (tt, ee, k_, r2)) in enumerate(front.items()):
    ax.plot(np.sqrt(tt - tt[0]), ee, '.', ms=2.6, color=C_THR[i],
            label='C_thr=%.1f' % Cthr)
    ax.plot(np.sqrt(tt - tt[0]), k_ * np.sqrt(tt - tt[0]), '-', lw=1.0,
            color=C_THR[i])
ax.set_xlabel(r'$\sqrt{t-t_0}$ / $\sqrt{s}$'); ax.set_ylabel('干层厚度 e / cm')
ax.legend(fontsize=7.0, loc='lower right', labelspacing=0.30)
style.panel(ax, '(a)', dx=-0.14, fs=8.8)
ax = fig.add_subplot(gs[0, 1])
for i, (Cthr, (tt, ee, k_, r2)) in enumerate(front.items()):
    ax.plot(tt / 3600, ee, '.', ms=2.6, color=C_THR[i], label='C_thr=%.1f' % Cthr)
ax.set_xlabel('时间 / h'); ax.set_ylabel('干层厚度 e / cm')
# ⚠️ (b) 的时间轴从 0 起，三条 e(t) 都从原点附近**单调上升**（自变量的平方根律只在
#    (a) 里是直线）。三个位置都不干净：
#      · lower right → 实测压 50 个顶点（t→57 h 三条线都在顶部，右下是曲线本体）；
#      · lower left  → 三条线都从原点出发，被起点占住；
#      · upper left  → 最陡的 C_thr=2.0 在 x≤0.38 内就爬到 0.99，仍压 3 个顶点。
#    故保留 upper left 并把上界抬 35%：数据上界 0.955 → 0.955/1.35 = 0.71 < 图例底边 0.78。
ax.legend(fontsize=7.0, loc='upper left', labelspacing=0.30)
style.headroom(ax, 0.35)
style.panel(ax, '(b)', dx=-0.16, fs=8.8)
style.note(fig, CALIBER)
style.save(fig, 'G1_front'); style.report(fig, 'G1_front'); plt.close(fig)

# --- 图5（原 G1_rate）已删除。
# 原因：它的 (a) 是单条 P3 速率曲线、与 compare_rate(a) 的 G0+G1 双曲线完全重复；
# (b) 又错把「各处 C<0.15」的判据线画在**体积平均 C̄** 上（C̄ 早在 ~35 h 就跌破
# 0.15，会被读成「35 h 即烘干」，真值 57.17 h）。其唯一独有信息 —— D 塌缩 1% 的
# 路径 A 阈值 C_c —— 已并入 compare_rate(b)（画在中心 C₀ 上，与判据同量）。
log('')
log('写出 4 张插图 -> reports/figs/G1_*.png（原 G1_rate 已并入 compare_rate(b)）')
MD.close()
LOG.close()
