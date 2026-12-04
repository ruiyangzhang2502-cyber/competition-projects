# -*- coding: utf-8 -*-
"""
A 题 药材烘干 —— 核心求解库
=====================================
模型（严格按题目）：
    ρ(C)·cp(C)·∂T/∂t = (1/r)·∂/∂r[ r·k(C)·∂T/∂r ]
    ∂C/∂t            = (1/r)·∂/∂r[ r·D(C,T)·∂C/∂r ]
边界（r=R）： −k·∂T/∂r = h·(T − T_air)     −D·∂C/∂r = h_m·(C − C_air)
中心（r=0）： 对称，通量为零
初值：        T=28 °C, C=2.55 kg/kg

数值：顶点中心有限体积（21 节点，Δr=0.1 cm）+ 隐式 Euler + Picard
扩展：shrinkage=True  → P4 移动边界（材料坐标，附件2 半径）
      latent=True     → 创新路线 G1：能量方程加相变潜热汇 ρ_d·L·∂C/∂t
"""
from __future__ import annotations

import os
import numpy as np
from scipy.interpolate import PchipInterpolator

# ---------------------------------------------------------------- 常量
H_CONV = 25.0        # W/(m^2·K)   对流换热系数
H_MASS = 8.0e-7      # m/s         对流传质系数
L_VAP = 2.26e6       # J/kg        汽化潜热（题目未给；仅创新路线使用）
T0_C = 28.0
T0_K = T0_C + 273.15
C0 = 2.55            # kg/kg
R0 = 0.02            # m  药材初始半径
DM = 0.001           # m  输出/网格间距 0.1 cm
N_NODE = 20          # 20 个单元 → 21 个节点 (0, 0.1, ..., 2.0 cm)

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEF = os.path.join(_HERE, '..', '原题文件夹（请勿删改内容）', 'A题', '附件')
DATA_DIR = os.environ.get('HERB_DATA', _DEF)


# ---------------------------------------------------------------- 物性
# E_a/R（单位 K），附录3/附录4 给定 3850 K（E_a = 3850×8.314 = 32.0 kJ/mol）。
# ED_K 是**可覆盖**的模块级开关，供不确定度扫描扰动 D 的「温度敏感性」。
# 默认 3850.0 时修正因子恒为 1.0（走早退分支），生产结果逐位不变。
ED_K = 3850.0
ED_TREF = 323.15          # 归一化参考温度（50 °C，即工况温度）


def _ed_corr(T):
    """把 E_a/R 由 3850 改成 ED_K 时，保持 T = ED_TREF 处 D 不变的修正因子。

        D_new(T) = D_old(T) · exp[−(E_a/R − 3850)·(1/T − 1/T_ref)]

    扰动的**只是曲线的温度斜率**（敏感度），不是幅值。
    """
    if ED_K == 3850.0:
        return 1.0
    T = np.asarray(T, float)
    return np.exp(-(ED_K - 3850.0) * (1.0 / T - 1.0 / ED_TREF))


def props(prob, C, T):
    """返回 (rho, cp, k, D)。C 单位 kg/kg，T 单位 K。"""
    C = np.asarray(C, dtype=float)
    T = np.asarray(T, dtype=float)
    Cs = np.maximum(C, 1e-12)
    if prob == 1:                                    # 附录2
        rho = np.full_like(Cs, 820.0)
        cp = np.full_like(Cs, 2600.0)
        k = np.full_like(Cs, 0.36)
        D = 7e-9 * np.exp(-0.89 / Cs)
    elif prob in (2, 3):                             # 附录3
        rho = 650.0 + 128.0 * Cs
        cp = 1450.0 + 2736.0 * Cs / (Cs + 1.0)
        k = 0.21 + 0.38 * Cs / (Cs + 1.0)
        D = 2.4e-3 * np.exp(-0.45 / Cs) * np.exp(-3850.0 / T) * _ed_corr(T)
    elif prob == 4:                                  # 附录4
        rho = 760.0 + 90.0 * Cs
        cp = 1850.0 + 2150.0 * Cs / (Cs + 1.0)
        k = 0.12 + 0.20 * Cs / (Cs + 1.0)
        D = 4.2e-4 * np.exp(-0.30 / Cs) * np.exp(-3850.0 / T) * _ed_corr(T)
    else:
        raise ValueError('prob must be 1, 2, 3 or 4')
    return rho, cp, k, D


def dry_density(prob, C):
    """干物质质量 / 当前总体积 = ρ(C)/(1+C)   （由题目 ρ(C) 直接推出）"""
    rho, _, _, _ = props(prob, C, np.full_like(np.asarray(C, float), T0_K))
    return rho / (1.0 + np.asarray(C, float))


# ---------------------------------------------------------------- Kirchhoff 势
# 题目给出的 D = f(C)·g(T)。当 D 在一个网格内跨越数个量级时，面通量必须用
# 基尔霍夫变换的精确形式  J = [Φ(C_{j+1}) − Φ(C_j)]/Δr,  Φ(C)=∫₀^C D dC，
# 即面有效扩散系数 = ΔΦ/ΔC。取 D 的调和平均会严重低估（本问题低 7 倍）。
_DECOMP = {1: (0.89, 7e-9, False), 2: (0.45, 2.4e-3, True),
           3: (0.45, 2.4e-3, True), 4: (0.30, 4.2e-4, True)}
_FCACHE = {}


def _Ffun(prob):
    """F(C) = ∫₀^C f(s) ds 的三次插值（f 为 D 的 C 依赖部分）"""
    if prob in _FCACHE:
        return _FCACHE[prob]
    a, b, hasT = _DECOMP[prob]
    # C < 0.01 时 f = b·exp(−a/C) 已下溢到 1e-47 量级，对积分无贡献；
    # 从 1e-2 起建表可避开 PCHIP 在零斜率区间上的除零溢出。
    s = np.logspace(-2, np.log10(3.0), 60000)
    v = b * np.exp(-a / s)
    F = np.concatenate([[0.0, 0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(s))])
    xs = np.concatenate([[0.0], s])
    f = PchipInterpolator(xs, F, extrapolate=True)
    _FCACHE[prob] = f
    return f


def face_D(prob, C, T):
    """面（j+1/2，j=0..N-1）上的有效扩散系数 = ΔΦ/ΔC"""
    F = _Ffun(prob)
    C = np.asarray(C, float)
    dC = C[1:] - C[:-1]
    dC = np.where(np.abs(dC) < 1e-12, 1e-12, dC)
    with np.errstate(over='ignore', invalid='ignore'):   # PCHIP 首区间斜率溢出（无害）
        ratio = (F(C[1:]) - F(C[:-1])) / dC
    _, _, hasT = _DECOMP[prob]
    if hasT:
        Tf = 0.5 * (np.asarray(T, float)[1:] + np.asarray(T, float)[:-1])
        ratio = ratio * np.exp(-3850.0 / Tf) * _ed_corr(Tf)
    return ratio


# ---------------------------------------------------------------- 附件数据
def _read_xlsx(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.worksheets[0]
    rows = [[c.value for c in r] for r in ws.iter_rows(min_row=2)]
    rows = [r for r in rows if r[0] is not None]
    return rows


_AIR = None
_RAD = None


def air_functions():
    """返回 (T_air(t) [K], C_air(t), t_data_end)。t>末值时保持末值恒定。"""
    global _AIR
    if _AIR is None:
        rows = _read_xlsx(os.path.join(DATA_DIR, '附件1.xlsx'))
        t = np.array([r[0] for r in rows], float)
        Ta = np.array([r[1] for r in rows], float) + 273.15
        Ca = np.array([r[2] for r in rows], float)
        ft, fc = PchipInterpolator(t, Ta), PchipInterpolator(t, Ca)

        def T_air(tt):
            tt = np.asarray(tt, float)
            return np.where(tt <= t[-1], ft(np.minimum(tt, t[-1])), Ta[-1])

        def C_air(tt):
            tt = np.asarray(tt, float)
            return np.where(tt <= t[-1], fc(np.minimum(tt, t[-1])), Ca[-1])

        _AIR = (T_air, C_air, float(t[-1]), (t, Ta, Ca))
    return _AIR


def radius_function():
    """返回 (R(t) [m], t_radius_end)。t>末值时保持 R 恒定（已停止收缩）。"""
    global _RAD
    if _RAD is None:
        rows = _read_xlsx(os.path.join(DATA_DIR, '附件2.xlsx'))
        t = np.array([r[0] for r in rows], float)
        R = np.array([r[1] for r in rows], float) / 100.0
        f = PchipInterpolator(t, R)

        def R_fun(tt):
            tt = np.asarray(tt, float)
            return np.where(tt <= t[-1], f(np.minimum(tt, t[-1])), R[-1])

        _RAD = (R_fun, float(t[-1]), (t, R))
    return _RAD


# ---------------------------------------------------------------- 三对角
def _thomas(a, b, c, d):
    """a: 下对角(长度 n，a[0] 未用), b: 主对角, c: 上对角(c[-1] 未用), d: 右端"""
    n = len(b)
    cp = np.empty(n)
    dp = np.empty(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


# ---------------------------------------------------------------- 求解器
class Drying:
    """一维径向圆柱烘干求解器。

    参数
    ----
    prob      : 1/2/3/4   决定物性公式
    N         : 单元数（节点数 N+1）
    shrinkage : True → 采用附件2 半径，材料坐标移动边界（P4）
    latent    : 相变因子 ε（Luikov L2）。0/False → 题目原式（无潜热）；1/True → ε=1
    rho_d     : 潜热项中的干物质密度；None → 取初值 ρ(C0)/(1+C0)
    """

    def __init__(self, prob, N=N_NODE, shrinkage=False, latent=False, rho_d=None):
        self.prob = prob
        self.N = N
        self.shrinkage = shrinkage
        self.eps_lat = float(latent)
        self.dr = R0 / N
        self.r = np.linspace(0.0, R0, N + 1)          # 参考坐标节点

        j = np.arange(N + 1)
        dr = self.dr
        # 控制体（参考体积，单位长度）
        V = np.empty(N + 1)
        V[0] = np.pi * (dr / 2.0) ** 2
        V[1:N] = 2.0 * np.pi * j[1:N] * dr * dr
        V[N] = np.pi * (R0 * dr - dr * dr / 4.0)
        self.V = V
        # 面位置与面积（参考状态）
        self.rf_out = np.concatenate([[(j[0] + 0.5) * dr],
                                      (j[1:N] + 0.5) * dr, [R0]])       # 每个节点的外侧面
        self.rf_in = np.concatenate([[0.0], (j[1:] - 0.5) * dr])         # 每个节点的内侧面
        self.A_out = 2.0 * np.pi * self.rf_out
        self.A_in = 2.0 * np.pi * self.rf_in
        self.A_out[N] = 2.0 * np.pi * R0
        self.A_in[0] = 0.0

        # 干物质密度（潜热项用）
        if rho_d is None:
            rho_d = float(dry_density(prob, C0))
        self.rho_d = rho_d

        self.T_air_f, self.C_air_f, self.t_air_end, _ = air_functions()
        self.R_f, self.t_rad_end, _ = radius_function()

    # ------------------------------------------------------------ 对外接口
    def run(self, t_end, dt, t_out=None, tol=1e-8, maxit=40, verbose=False):
        """积分到 t_end，输出 t_out 指定的时刻。返回 (times, T[C], Cbar, C_prof)。"""
        N = self.N
        T = np.full(N + 1, T0_K)
        C = np.full(N + 1, C0)
        times, T_hist, C_hist = [], [], []
        out_set = sorted(set(t_out)) if t_out is not None else None
        out_i = 0
        t = 0.0
        nstep = int(np.floor(t_end / dt + 1e-9))
        for step in range(1, nstep + 1):
            t_new = step * dt
            lam_old = self._lam(t)
            lam_new = self._lam(t_new)
            T, C = self._step(T, C, t, t_new, dt, lam_old, lam_new, tol, maxit)
            t = t_new
            if out_set is not None:
                while out_i < len(out_set) and out_set[out_i] <= t + 1e-9:
                    times.append(out_set[out_i])
                    T_hist.append(T.copy())
                    C_hist.append(C.copy())
                    out_i += 1
            if verbose and step % max(1, nstep // 10) == 0:
                print('  t=%9.1f  T_c=%6.2f  T_s=%6.2f  C_c=%.4f  C_s=%.4f'
                      % (t, T[0] - 273.15, T[-1] - 273.15, C[0], C[-1]))
        return np.array(times), np.array(T_hist), np.array(C_hist)

    def _lam(self, t):
        if not self.shrinkage:
            return 1.0
        return float(self.R_f(t)) / R0

    # ------------------------------------------------------------ 单步
    def _step(self, T, C, t0, t1, dt, lam0, lam1, tol, maxit):
        N = self.N
        lam = 0.5 * (lam0 + lam1)
        dlam = (lam1 - lam0) / dt
        # 驱动量取步右端点（与后向 Euler 的标准用法一致）。
        # 注：改用时间层平均（梯形）会消除右端点采样误差，但也同时破坏了它与
        # 后向 Euler 截断误差之间的部分抵消，实测反而使误差由 1.2e-4 增至
        # 2.2e-4 K（见 reports/AUDIT.md A4），故仍取右端点。
        Ta = float(self.T_air_f(t1))
        Ca = float(self.C_air_f(t1))
        Tsrc, Csrc = T.copy(), C.copy()
        lam2 = lam * lam
        for it in range(maxit):
            rho, cp, k, _D = props(self.prob, Csrc, Tsrc)
            # ---------------- 温度方程 ----------------
            Th = self._solve_T(Tsrc, rho, cp, k, T, C, Csrc, dt, lam, lam2, Ta)
            # ---------------- 水分方程 ----------------
            Ch = self._solve_C(Csrc, Tsrc, C, dt, lam2, Ca)
            # ---------------- 收敛判断 ----------------
            dT = np.max(np.abs(Th - Tsrc))
            dC = np.max(np.abs(Ch - Csrc))
            Tsrc, Csrc = Th, Ch
            if it > 0 and dT < tol * 1.0 and dC < tol * 1e-3:
                break
        return Tsrc, Csrc

    def _solve_T(self, T_iter, rho, cp, k, T_old, C_old, C_iter, dt, lam, lam2, Ta):
        """隐式 Euler 解温度（材料坐标）。T_old/C_old 为上一时间层。

        材料坐标下能量平衡： ρcp·V⁰·dT/dt = (1/λ²)·[A⁰k∂_{r₀}T] + (1/λ)·h·A⁰_R·(T_air−T)
        干基潜热汇 λ 恰好抵消： M_d·L·dC/dt = ρ_d0·V⁰·L·dC/dt
        """
        N = self.N
        dr = self.dr
        # 面导热系数（调和平均）
        kf = 2.0 * k[1:] * k[:-1] / (k[1:] + k[:-1])
        Gt = kf * self.A_out[:-1] / dr / lam2               # 节点 j ↔ j+1
        a = np.zeros(N + 1)
        b = np.zeros(N + 1)
        c = np.zeros(N + 1)
        d = np.zeros(N + 1)
        cap = rho * cp * self.V                             # 热容 [J/K]（参考体积）
        # 内部节点 0..N-1
        for j in range(N):
            g = Gt[j]
            b[j] += cap[j] / dt + g
            c[j] -= g
            a[j + 1] -= g
            b[j + 1] += g
        # 对流边界： h·A_R/λ
        gs = self.A_out[N] * H_CONV / lam
        b[N] += cap[N] / dt + gs
        for j in range(N + 1):
            d[j] = cap[j] / dt * T_old[j]
        d[N] += gs * Ta
        # 潜热汇（Luikov L2 相变项 ε·ρ_d·L·∂C/∂t）
        # 本方程各项均已乘以 1/λ²（cap 用参考体积 V⁰，Gt 与 gs 已显式带 1/λ²），
        # 故潜热项也必须同除 λ²：物理潜热 = ρ_d·L·V⁰·dC/dt（干基水质量对 λ 不变），
        # 而方程里出现的是它的 1/λ²。漏除会使收缩算例（λ<1）潜热汇偏小 λ² 倍，
        # 料温虚高、对流供热随之虚低 → ε=1 收缩口径 η=E_lat/E_conv 会 >1（见自检）。
        if self.eps_lat != 0.0:
            dC = (C_iter - C_old) / dt
            co = self.eps_lat * self.rho_d * L_VAP
            for j in range(N + 1):
                d[j] += co * self.V[j] * dC[j] / lam2
        # 节点 0 无内侧
        a[0] = 0.0
        return _thomas(a, b, c, d)

    def _face_D(self, C, T):
        """面有效扩散系数 ΔΦ/ΔC。测试可覆盖（如常 D 解析解对标）。"""
        return face_D(self.prob, C, T)

    def _solve_C(self, C_iter, T_iter, C_old, dt, lam2, Ca):
        N = self.N
        dr = self.dr
        # 基尔霍夫势精确面系数（D 跨数个量级时，调和平均严重低估通量）
        Df = self._face_D(C_iter, T_iter)
        Gc = Df * self.A_out[:-1] / dr / lam2               # 1/λ² 度量
        a = np.zeros(N + 1)
        b = np.zeros(N + 1)
        c = np.zeros(N + 1)
        d = np.zeros(N + 1)
        for j in range(N):
            g = Gc[j]
            b[j] += self.V[j] / dt + g
            c[j] -= g
            a[j + 1] -= g
            b[j + 1] += g
        # 表面传质：等效系数 h_m/λ
        gs = self.A_out[N] * H_MASS / np.sqrt(lam2)
        b[N] += self.V[N] / dt + gs
        for j in range(N + 1):
            d[j] = self.V[j] / dt * C_old[j]
        d[N] += gs * Ca
        a[0] = 0.0
        return _thomas(a, b, c, d)


# ---------------------------------------------------------------- 分段推进
def march(s, stages, snaps, stop_c=0.15, diag=False, track=False,
          snap_slice=None, stop_snap=None, snap_interp=False):
    """分段定步长隐式 Euler 推进（允许中途换步长）。

    stages : [(t_until, dt), ...]
    snaps  : 单调递增的录制时刻
    stop_c : 中心 C 低于该值时停机（判据「药材各处 < 0.15」）；None → 不停
    track  : True → 在每个快照处额外记录逐时刻标量序列（见下）
    snap_slice : 若给出（如 slice(None,None,10)），快照只保存该切片（省内存）
    stop_snap  : 若给出，检测到 t_dry 后**继续推进到该时刻**再返回
                 （用于把穿越之后的首个录制行也写进文件；默认 None → 立即返回）
    snap_interp: True → 落在内部步内部的录制点按**步内线性插值**取值
                 （与 t_dry 的插值口径一致）；默认 False → 取步末状态（零阶保持）
    返回   : (ts, T_hist, C_hist, t_dry, diag)

    t_dry 由内部步上的**线性插值**给出（不受 snaps 间隔限制）。
    diag 字典（每单位药材长度）：
        Q_evap  累计失水 [kg/m]      E_lat 累计潜热 [J/m]
        E_conv  累计对流供热 [J/m]   E_sto 瞬时显热蓄存 [J/m]
        T_end/C_end/t_end           停机（或末段结束）时刻的状态
    track=True 时另加（均为长度 len(ts) 的数组）：
        Mw     当前水分总量 ρ_d·ΣV_jC_j [kg/m]
        Qout   累计表面失水（= Q_evap 的时间序列）[kg/m]
        Ccen/Csurf/Cmax   中心/表面/全域最大水分浓度
        jmax   argmax_j C_j 的节点号（「干燥瓶颈位置」r*(t)）
        Dvol   体积加权平均扩散系数 ΣV_jD_j/ΣV_j [m²/s]
    """
    N = s.N
    T = np.full(N + 1, T0_K)
    C = np.full(N + 1, C0)
    t = 0.0
    ts, Th, Ch = [], [], []
    si = 0
    t_dry = None
    D = {'Q_evap': 0.0, 'E_lat': 0.0, 'E_conv': 0.0, 'E_sto': 0.0,
         'T_end': None, 'C_end': None, 't_end': None}
    if track:
        for _k in ('Mw', 'Qout', 'Ccen', 'Csurf', 'Cmax', 'jmax', 'Dvol'):
            D[_k] = []
    for (t_until, dt) in stages:
        n = int(round((t_until - t) / dt))
        for k in range(n):
            t1 = t + dt
            Ta = float(s.T_air_f(t1))
            Ca = float(s.C_air_f(t1))
            lam = s._lam(t1)
            Ac = 2.0 * np.pi * R0 * lam                 # 当前外表面积（单位长度）
            if diag:
                flux = s.rho_d * H_MASS * (C[-1] - Ca)   # kg/(m²·s)，蒸发为正
                # 质量与热量用的面积因子**不同**：
                #   · 质量：物质坐标下 dM/dt = ρ_d·h_m·ΔC·(2πR₀/λ)
                #     （由 ΣV⁰dC/dt = 2πR₀h_mΔC/λ 与 M=ρ_dΣV⁰C 推出；等价于
                #      物理面积 2πR₀λ 配 ρ_d^{cur}=ρ_d/λ² 的通量，即 Ac/λ²）
                #   · 热量：对流换热用真实外表面积 2πR₀λ，故直接用 Ac
                # λ=1（P1–P3 无收缩）时两者相同；收缩算例（P4）若质量沿用 Ac，
                # 会把表面失水低估 λ²（λ=0.6 时约 2.8 倍）→ 质量守恒残差 ~5%。
                Aq = Ac / (lam * lam)
                D['Q_evap'] += flux * Aq * dt
                D['E_lat'] += L_VAP * flux * Aq * dt
                D['E_conv'] += H_CONV * (Ta - T[-1]) * Ac * dt
            C0_before = float(C[0])
            # 步首状态（引用即可：_step 不原地修改输入，返回新数组）
            T_prev, C_prev = T, C
            T, C = s._step(T, C, t, t1, dt, s._lam(t), lam, 1e-8, 40)
            if diag:
                # 显热蓄存（相对初态，负值 = 料温已低于 28 °C）；只取瞬时值，不累加
                rho, cp, _, _ = props(s.prob, C, T)
                D['E_sto'] = float(np.sum(rho * cp * s.V * (T - T0_K)))
            if stop_c is not None and t_dry is None and C[0] < stop_c:
                # 步内线性插值：C₀ 自 C0_before 单调降到 C[0]，穿越 stop_c
                f = (stop_c - C0_before) / (C[0] - C0_before)
                t_dry = t + f * dt
                # 烘干结束时刻的剖面（供论文表「烘干结束时间」行）
                D['T_end'] = (1.0 - f) * T_prev + f * T
                D['C_end'] = (1.0 - f) * C_prev + f * C
                D['t_end'] = t_dry
            t = t1
            # 每阶段末step以**精确的 t_until** 作录制上限：t 是从 0 累加 n 次的浮点和，
            # 长时段会有 ~1e-9 s 的漂移，若只用 t+1e-9 判据会漏采阶段末快照（如 P1 的 t=1800）。
            lim = t_until if k == n - 1 else t
            while si < len(snaps) and snaps[si] <= lim + 1e-9:
                tsk = snaps[si]
                if snap_interp and tsk < t - 1e-12:
                    f = (tsk - (t - dt)) / dt        # 步内线性插值（与 t_dry 同口径）
                    Ts = (1.0 - f) * T_prev + f * T
                    Cs = (1.0 - f) * C_prev + f * C
                else:
                    Ts, Cs = T, C
                _sl = slice(None) if snap_slice is None else snap_slice
                Th.append(Ts[_sl].copy())
                Ch.append(Cs[_sl].copy())
                ts.append(tsk)
                if track:
                    jm = int(np.argmax(Cs))
                    D['Mw'].append(s.rho_d * float(np.dot(s.V, Cs)))
                    D['Qout'].append(D['Q_evap'])
                    D['Ccen'].append(float(Cs[0]))
                    D['Csurf'].append(float(Cs[-1]))
                    D['Cmax'].append(float(Cs[jm]))
                    D['jmax'].append(jm)
                    _Dv = props(s.prob, Cs, Ts)[3]
                    D['Dvol'].append(float(np.dot(s.V, _Dv) / s.V.sum()))
                si += 1
            if t_dry is not None and (stop_snap is None or t >= stop_snap - 1e-9):
                _finish_track(D)
                return np.array(ts), np.array(Th), np.array(Ch), t_dry, D
    if t_dry is None:
        D['T_end'] = T.copy()
        D['C_end'] = C.copy()
        D['t_end'] = t
    _finish_track(D)
    return np.array(ts), np.array(Th), np.array(Ch), t_dry, D


def _finish_track(D):
    """把 track 的 Python 列表转为 ndarray（未开启 track 时为空操作）。"""
    for k in ('Mw', 'Qout', 'Ccen', 'Csurf', 'Cmax', 'jmax', 'Dvol'):
        if k in D:
            D[k] = np.asarray(D[k], float)


# ---------------------------------------------------------------- 解析解（校验用）
def series_MR(mu_roots, Bi, Fo, nterms=None):
    """圆柱对流边界的平均水分比级数解 MR = Σ 4Bi²/(μ²(μ²+Bi²))·exp(-μ²Fo)"""
    mu = np.asarray(mu_roots, float)
    if nterms:
        mu = mu[:nterms]
    B = 4.0 * Bi ** 2 / (mu ** 2 * (mu ** 2 + Bi ** 2))
    return float(np.sum(B * np.exp(-mu ** 2 * Fo)))


def mu_roots(Bi, n=40, hi=200.0):
    """求解 μ·J1(μ) = Bi·J0(μ) 的正根（圆柱对流边界本征值）"""
    from scipy.special import j0, j1
    f = lambda m: m * j1(m) - Bi * j0(m)
    xs = np.linspace(1e-6, hi, 400000)
    v = f(xs)
    idx = np.where(np.diff(np.sign(v)) != 0)[0]
    roots = []
    for i in idx:
        lo, hi_ = xs[i], xs[i + 1]
        for _ in range(80):
            mid = 0.5 * (lo + hi_)
            if f(lo) * f(mid) <= 0:
                hi_ = mid
            else:
                lo = mid
        roots.append(0.5 * (lo + hi_))
        if len(roots) >= n:
            break
    return np.array(roots)
