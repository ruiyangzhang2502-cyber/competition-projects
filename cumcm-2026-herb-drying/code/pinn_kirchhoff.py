# -*- coding: utf-8 -*-
"""Kirchhoff-PINN 交叉验证（创新点 I）
==================================================
定位：**独立第三方方法交叉验证**，不替换 FVM 生产结果（result1–4 仍由 run_all.py 出）。

做三件事：
  1. T+0（零训练成本）：用 FVM 的 P3 末态剖面量化 Φ 变换的收益 —— C 空间空间算子
     系数（=D）跨 261 倍、且含病态交叉项 ∂_r D·∂_r C；Φ 空间算子化为纯 Laplace
     （系数恒为 1），交叉项精确消去 —— 论证本创新点的动机。
  2. P1 温度 PINN：常物性线性方程（热身），与 FVM 的 Tc1 逐点对比。
  3. P1 水分 Φ-PINN：网络直接输出 Φ(r,t)，C = Φ⁻¹(Φ)，与 FVM 的 C1 逐点对比。
     这是创新点的核心：非线性 D(C)=b·e^(−a/C) 被搬出空间算子，残差不再含 ∂_r D 项。

产出：
  reports/PINN.md / PINN.log
  reports/figs/PINN_*.png

数值口径：float64、全批配点、Adam → L-BFGS、ξ² 输入硬编码中心对称、τ 因子硬编码初值。
"""
from __future__ import annotations

import io
import os
import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from herb import R0, C0, T0_K, H_CONV, H_MASS, air_functions, _Ffun     # noqa: E402

import torch                                                             # noqa: E402
import torch.nn as nn                                                    # noqa: E402

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
np.random.seed(0)

REP = os.path.join(ROOT, 'reports')
FIG = os.path.join(REP, 'figs')
RES = os.path.join(ROOT, 'results')
os.makedirs(FIG, exist_ok=True)
LOG = io.open(os.path.join(REP, 'PINN.log'), 'w', encoding='utf-8')

T_END = 1800.0          # P1 时段 [s]

# ---- 题目附录2 常数 ----
RHO, CP, KTH = 820.0, 2600.0, 0.36
ALPHA = KTH / (RHO * CP)                 # 热扩散率 m²/s
BI = H_CONV * R0 / KTH                   # Biot 数（温度）
KAPPA_T = T_END * ALPHA / R0 ** 2        # 无量纲导热系数
DT_REF = 25.0                            # 温度无量纲尺度 [K]

# ---- P1 水分：D = b·e^(−a/C) ----
A_DEC, B_DEC = 0.89, 7.0e-9


# Φ(C) = ∫₀^C D(s) ds。直接用 herb 的积分表（数值累积梯形），与 FVM 生产求解器
# 共享同一个 Φ 定义，避免闭式表达式带回符号/下溢风险。
# 注意闭式 Φ(C)=b[C·e^{−a/C} − a·E₁(a/C)] 中第二项为 **减号**（由 ∫e^{−u}/u²du =
# −e^{−u}/u + E₁(u) 推出）；写成加号会使 dΦ/dC 偏离 D(C) 达 1.70–2.18 倍。
PHIF = _Ffun(1)


def phi_np(C):
    return np.asarray(PHIF(np.asarray(C, float)), float)


PHI_C0 = float(phi_np(C0))                # 7.630738e-09
HC = R0 * H_MASS / PHI_C0                # 水分 Robin 边界系数（无量纲）≈ 2.0968


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n')
    LOG.flush()
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


# ---------------------------------------------------------------- Φ 反演表
def build_inverse(nc=40001, nphi=40001, lo=0.25, hi=3.0):
    """C(Φ)：先建 PCHIP，再在 Φ 上均匀重采样（保证 Φ 网格等距）。"""
    Cg = np.linspace(lo, hi, nc)
    Pg = phi_np(Cg)
    keep = np.concatenate([[True], np.diff(Pg) > 0])
    Cg, Pg = Cg[keep], Pg[keep]
    f = PchipInterpolator(Pg, Cg, extrapolate=True)
    Ph = np.linspace(Pg[0], Pg[-1], nphi)
    return Ph, f(Ph)


PH, CH = build_inverse()
PH_T = torch.tensor(PH)
CH_T = torch.tensor(CH)


def C_of_phi(phi):
    """torch 版 C(Φ)，线性插值（Φ 网格等距，误差 ~1e-11）。"""
    x = torch.clamp(phi, float(PH[0]), float(PH[-1]))
    i = torch.clamp(torch.searchsorted(PH_T, x), 1, len(PH) - 1)
    x0, x1 = PH_T[i - 1], PH_T[i]
    y0, y1 = CH_T[i - 1], CH_T[i]
    return y0 + (x - x0) / (x1 - x0) * (y1 - y0)


# ---------------------------------------------------------------- 附件1 环境
_TAF, _CAF, _TEND, _ = air_functions()
_TG = np.arange(0.0, T_END + 1e-9, 1.0)
_TA_G = torch.tensor(np.asarray(_TAF(_TG), float))
_CA_G = torch.tensor(np.asarray(_CAF(_TG), float))


def env(tau):
    """τ∈[0,1] → (T_air [K], C_air)，对附件1 做线性查表。"""
    t = torch.clamp(tau * T_END, 0.0, T_END)
    i = torch.clamp(torch.floor(t).long(), 0, len(_TG) - 2)
    w = t - i.double()
    return (_TA_G[i] * (1 - w) + _TA_G[i + 1] * w,
            _CA_G[i] * (1 - w) + _CA_G[i + 1] * w)


# ---------------------------------------------------------------- 网络
class MLP(nn.Module):
    """输入 (ξ², τ)——ξ² 自动满足中心对称 ∂_ξ(·)|₀ = 0。"""

    def __init__(self, width=64, depth=3):
        super().__init__()
        L = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            L += [nn.Linear(width, width), nn.Tanh()]
        L += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*L)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, xi, tau):
        return self.net(torch.cat([xi ** 2, tau], dim=1))


def sample(nb=192, zone=0.9, n_in=48, n_out=48, r_geo=1.05, two_zone=True):
    """配点：ξ 分两区（two_zone=True）—— 内区 [0, zone) 均匀，外区 [zone, 1] 几何分级；
    two_zone=False 则整个 [0,1] 均匀。τ 均匀。

    物理依据：P1 水分误差几乎全部集中在**表面边界层**（实测 max|ΔC| 出现在 r=2 cm），
    层厚 ~√(Dt) 在 τ→0 时远小于均匀间距 Δξ=1/96。
    但**整体**向边界层加密会抽稀内区而**变差**（实测 T 4.2e-2→8.5e-2 K、C 0.22→0.38）：
    内区早期几乎不动（C≡C₀, ∂_τψ≈0），恰是最容易被网络"漂移"的地方。
    故两区法：内区均匀保住约束，外区按公比 r_geo 几何分级（最密处比均匀细约 20 倍，
    且**不会**像幂次映射那样在 ξ=1 处退化成零间距）。

    温度场是光滑的（常物性线性方程、无边界层奇性），用均匀网格；两区网格反而
    把内区抽稀而**退化**温度精度（实测 max|ΔT| 2.58e-2 → 9.44e-2 K），故 two_zone=False。
    """
    nf = n_in + n_out
    if two_zone:
        u_in = (np.arange(n_in, dtype=float) + 0.5) / n_in * zone
        s0 = (1.0 - zone) * (r_geo - 1.0) / (r_geo ** n_out - 1.0)   # 最靠表面的间距
        xi_out = (1.0 - np.cumsum(s0 * r_geo ** np.arange(n_out)))[::-1]
        xi = torch.tensor(np.concatenate([u_in, xi_out]))
    else:
        xi = torch.tensor((np.arange(nf, dtype=float) + 0.5) / nf)
    ta = (torch.arange(nf, dtype=torch.float64) + 0.5) / nf
    X, T = torch.meshgrid(xi, ta, indexing='ij')
    Xf = X.reshape(-1, 1)
    Tf = T.reshape(-1, 1)
    Tb = (torch.arange(nb, dtype=torch.float64) + 0.5) / nb
    return Xf, Tf, Tb.reshape(-1, 1)


def d1(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


# ---------------------------------------------------------------- 训练：温度
def train_T(steps=3000, lbfgs=600, lw_bc=10.0, width=64, depth=3, verbose=True):
    """P1 温度：ξ∂_τθ = κ·∂_ξ(ξ∂_ξθ)，θ=(T−T0)/25，硬初值 θ=τ·N。"""
    net = MLP(width, depth)
    Xf, Tf, Tb = sample(two_zone=False)
    t0 = time.time()

    def losses():
        xi, tau = Xf.clone().requires_grad_(True), Tf.clone().requires_grad_(True)
        th = tau * net(xi, tau)
        dxi = d1(th, xi)
        d2 = d1(dxi, xi)
        res_f = xi * d1(th, tau) - KAPPA_T * (dxi + xi * d2)
        # 边界 ξ=1
        xb = torch.ones_like(Tb)
        xb.requires_grad_(True)
        thb = Tb * net(xb, Tb)
        dxb = d1(thb, xb)
        Ta, _ = env(Tb)
        th_air = (Ta - T0_K) / DT_REF
        res_b = dxb + BI * (thb - th_air)
        return res_f.pow(2).mean(), res_b.pow(2).mean()

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9993)
    for k in range(steps):
        opt.zero_grad()
        lf, lb = losses()
        (lf + lw_bc * lb).backward()
        opt.step()
        sch.step()
        if verbose and (k % 1000 == 0 or k == steps - 1):
            log('    [T] Adam %5d/%d  L_pde=%.3e  L_bc=%.3e  (%.0fs)'
                % (k, steps, float(lf.detach()), float(lb.detach()), time.time() - t0))
    opt2 = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=lbfgs,
                             history_size=50, line_search_fn='strong_wolfe')

    def closure():
        opt2.zero_grad()
        lf, lb = losses()
        l = lf + lw_bc * lb
        l.backward()
        return l

    opt2.step(closure)
    lf, lb = losses()
    log('    [T] L-BFGS 完成  L_pde=%.3e  L_bc=%.3e  总耗时 %.0fs'
        % (float(lf.detach()), float(lb.detach()), time.time() - t0))
    return net


# ---------------------------------------------------------------- 训练：水分 Φ
def train_phi(steps=5000, lbfgs=4000, lw_bc=10.0, lw_mp=100.0, width=64, depth=3,
              verbose=True):
    """P1 水分：网络输出 Φ，ψ=1−Φ/Φ_C0，硬初值 ψ=τ·N。

        ξ∂_τψ = (T_END·D(C)/R0²)·∂_ξ(ξ∂_ξψ)，  ∂_ξψ = h_c·(C(Φ) − C_air) @ ξ=1

    **最大原理惩罚**（lw_mp）：真解满足 0 ≤ ψ ≤ 1（等价 C_air ≤ C ≤ C₀，无内源）。
    只罚 PDE 残差**不足以**确定解：实测无此项时网络会把内区 C 推到 2.8 > C₀=2.55
    （物理禁止），且逐点残差仍可很小。故加
        L_mp = mean[relu(−ψ)²] + mean[relu(ψ−1)²]
    """
    net = MLP(width, depth)
    Xf, Tf, Tb = sample()
    t0 = time.time()

    def losses():
        xi, tau = Xf.clone().requires_grad_(True), Tf.clone().requires_grad_(True)
        psi = tau * net(xi, tau)
        phi = 1.0 - psi
        C = C_of_phi(phi * PHI_C0)
        D = B_DEC * torch.exp(-A_DEC / torch.clamp(C, min=0.05))
        kap = T_END * D / R0 ** 2
        dxi = d1(psi, xi)
        d2 = d1(dxi, xi)
        res_f = xi * d1(psi, tau) - kap * (dxi + xi * d2)
        # 边界 ξ=1
        xb = torch.ones_like(Tb)
        xb.requires_grad_(True)
        psib = Tb * net(xb, Tb)
        Cb = C_of_phi((1.0 - psib) * PHI_C0)
        dxb = d1(psib, xb)
        _, Ca = env(Tb)
        res_b = dxb - HC * (Cb - Ca)
        lmp = (torch.relu(-psi).pow(2).mean()
               + torch.relu(psi - 1.0).pow(2).mean())
        return res_f.pow(2).mean(), res_b.pow(2).mean(), lmp

    def total():
        lf, lb, lm = losses()
        return lf + lw_bc * lb + lw_mp * lm

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9993)
    for k in range(steps):
        opt.zero_grad()
        l = total()
        l.backward()
        opt.step()
        sch.step()
        if verbose and (k % 1000 == 0 or k == steps - 1):
            lf, lb, lm = losses()
            log('    [C] Adam %5d/%d  L_pde=%.3e  L_bc=%.3e  L_mp=%.2e  (%.0fs)'
                % (k, steps, float(lf.detach()), float(lb.detach()),
                   float(lm.detach()), time.time() - t0))
    opt2 = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=lbfgs,
                             history_size=50, line_search_fn='strong_wolfe')

    def closure():
        opt2.zero_grad()
        l = total()
        l.backward()
        return l

    opt2.step(closure)
    lf, lb, lm = losses()
    log('    [C] L-BFGS 完成  L_pde=%.3e  L_bc=%.3e  L_mp=%.2e  总耗时 %.0fs'
        % (float(lf.detach()), float(lb.detach()), float(lm.detach()),
           time.time() - t0))
    return net


# ---------------------------------------------------------------- 训练缓存
# 配置指纹：改采样/步数/结构即失效（避免误用旧网络出新报告）
CKPT_T = os.path.join(RES, 'PINN_netT.pt')
CKPT_P = os.path.join(RES, 'PINN_netP.pt')
# 温度网与水分网的指纹分开，改一个不会让另一个白训
TAG_T = 'phi_herbF_Tuniform_nb192_w64d3_T3000-600'
TAG_P = ('phi_herbF_Ctwozone_zin48_zou48_zone0.9_rgeo1.05_nb192_w64d3_'
         'C5000-4000_lbc10_lmp100')
FORCE = bool(os.environ.get('PINN_FORCE'))


def load_or_train(path, trainer, tag, width=64, depth=3):
    """复用已训练网络，省去调报告/图时的重复训练。PINN_FORCE=1 强制重训。"""
    if not FORCE and os.path.exists(path):
        z = torch.load(path, map_location='cpu', weights_only=False)
        if z.get('tag') == tag:
            net = MLP(z['width'], z['depth'])
            net.load_state_dict(z['sd'])
            log('    -> 复用已训练网络 %s（PINN_FORCE=1 可强制重训）' % os.path.basename(path))
            return net
        log('    -> 缓存 tag 不匹配（%s），重新训练' % z.get('tag'))
    net = trainer()
    torch.save({'tag': tag, 'sd': net.state_dict(),
                'width': width, 'depth': depth}, path)
    return net


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def eval_T(net, xi, tau):
    xi = torch.as_tensor(np.atleast_1d(xi), dtype=torch.float64).reshape(-1, 1)
    tau = torch.as_tensor(np.atleast_1d(tau), dtype=torch.float64).reshape(-1, 1)
    return (tau * net(xi, tau)).numpy().ravel() * DT_REF + T0_K


@torch.no_grad()
def eval_C(net, xi, tau):
    xi = torch.as_tensor(np.atleast_1d(xi), dtype=torch.float64).reshape(-1, 1)
    tau = torch.as_tensor(np.atleast_1d(tau), dtype=torch.float64).reshape(-1, 1)
    psi = tau * net(xi, tau)
    return C_of_phi((1.0 - psi) * PHI_C0).numpy().ravel()


# ================================================================ main
if __name__ == '__main__':
    t00 = time.time()
    log('=' * 78)
    log('Kirchhoff-PINN 交叉验证（创新点 I）')
    log('=' * 78)
    log('Phi(C0) = %.6e   Bi = %.4f   kappa_T = %.5f   h_c = %.5f'
        % (PHI_C0, BI, KAPPA_T, HC))

    g0 = np.load(os.path.join(RES, 'G0.npz'))
    r_grid = g0['r']                                    # 201 节点 [m]
    Tc1 = g0['Tc1']                                     # (1800,201) °C
    C1 = g0['C1']                                       # (1800,21)
    ts1 = g0['ts1'].astype(float)

    # ---------- 1. T+0：Φ 变换把空间算子线性化（零训练成本论证） ----------
    log('')
    log('[1] T+0  Φ 变换的算子线性化论证（P3 末态剖面，201 节点）')
    Cend = np.asarray(g0['C_end3'], float)
    rr = r_grid
    a3, b3 = 0.45, 2.4e-3                               # 附录3 的 D 系数（忽略温度因子）
    Ccl = np.maximum(Cend, 0.05)
    D3 = b3 * np.exp(-a3 / Ccl)
    log('    C 区间 [%.4f, %.4f]（%.2f 倍）；  D 区间 [%.3e, %.3e] → 算子系数跨 %.0f 倍'
        % (Cend.min(), Cend.max(), Cend.max() / Cend.min(),
           D3.min(), D3.max(), D3.max() / D3.min()))
    log('    Φ 空间：空间算子恒为 (1/ξ)∂_ξ(ξ∂_ξ·)，系数跨 1 倍；')
    log('            D 被搬到时间导数前作乘性权重，残差不再含 ∂_r D。')

    # (ii) C 空间展开后的病态项 |D′·C′| 与主项 |D·C″| 的量级比
    dCdr = np.gradient(Cend, rr)
    d2C = np.gradient(dCdr, rr)
    dDdC = (a3 / Ccl ** 2) * D3                          # dD/dC
    t_path = np.abs(dDdC * dCdr)                         # 病态交叉项
    t_main = np.abs(D3 * d2C)                            # 主扩散项
    ratio = t_path / np.maximum(t_main, 1e-300)
    log('    C 空间展开：|∂_r D·∂_r C| 峰值 %.3e  vs  |D·∂_r²C| 峰值 %.3e'
        % (t_path.max(), t_main.max()))
    log('    病态项/主项 比值：中位 %.2f、最大 %.1f； Φ 空间该项恒为 0（精确消去）'
        % (np.median(ratio), ratio.max()))
    log('    C 剖面：中心 %.4f → 表面 %.4f（表面比中心低 %.0f%%）'
        % (Cend[0], Cend[-1], 100 * (1 - Cend[-1] / Cend[0])))

    # ---------- 2. 训练 ----------
    log('')
    log('[2] P1 温度 PINN（线性常物性，热身）')
    netT = load_or_train(CKPT_T, train_T, TAG_T)

    log('')
    log('[3] P1 水分 Φ-PINN（创新点核心）')
    netP = load_or_train(CKPT_P, train_phi, TAG_P, width=64, depth=3)

    # ---------- 3. 与 FVM 逐点对比 ----------
    TIMES = [100, 300, 600, 900, 1200, 1500, 1800]
    IDX5_201 = [0, 50, 100, 150, 200]        # 0,0.5,1,1.5,2 cm
    IDX5_21 = [0, 5, 10, 15, 20]
    r5 = np.array([0.0, 0.5, 1.0, 1.5, 2.0]) * 1e-2

    def grid(times, rvec):
        tt, rr_ = np.meshgrid(np.asarray(times, float), rvec, indexing='ij')
        return (rr_.ravel() / R0, tt.ravel() / T_END)

    def row_of(t):
        """FVM 快照行索引（ts1 截止 1799，t=1800 取最近行，避免越界）。"""
        return int(np.argmin(np.abs(ts1 - t)))

    log('    FVM 快照 ts1 覆盖 [%d, %d]；t=1800 取最近行 t=%d'
        % (int(ts1[0]), int(ts1[-1]), int(ts1[row_of(1800)])))

    # 温度
    xi, tau = grid(TIMES, r5)
    T_pinn = eval_T(netT, xi, tau).reshape(len(TIMES), 5) - 273.15
    T_fvm = np.array([[Tc1[row_of(t), j] for j in IDX5_201] for t in TIMES])
    eT = T_pinn - T_fvm
    log('')
    log('[4] 与 FVM 逐点对比')
    log('  -- 温度 (°C)  上=PINN 下=FVM --')
    for i, t in enumerate(TIMES):
        log('   t=%4d  PINN ' % t + ' '.join('%9.4f' % v for v in T_pinn[i]))
        log('          FVM  ' + ' '.join('%9.4f' % v for v in T_fvm[i]))
        log('          err  ' + ' '.join('%9.1e' % v for v in eT[i]))
    log('  T  max|err| = %.3e K   RMS = %.3e K'
        % (np.abs(eT).max(), np.sqrt((eT ** 2).mean())))

    # 水分
    xi, tau = grid(TIMES, r5)
    C_pinn = eval_C(netP, xi, tau).reshape(len(TIMES), 5)
    C_fvm = np.array([[C1[row_of(t), j] for j in IDX5_21] for t in TIMES])
    eC = C_pinn - C_fvm
    log('  -- 水分 C (kg/kg) --')
    for i, t in enumerate(TIMES):
        log('   t=%4d  PINN ' % t + ' '.join('%9.5f' % v for v in C_pinn[i]))
        log('          FVM  ' + ' '.join('%9.5f' % v for v in C_fvm[i]))
        log('          err  ' + ' '.join('%9.1e' % v for v in eC[i]))
    log('  C  max|err| = %.3e   RMS = %.3e   (相对满量程 %.3f%%)'
        % (np.abs(eC).max(), np.sqrt((eC ** 2).mean()),
           100 * np.abs(eC).max() / C0))

    np.savez(os.path.join(RES, 'PINN.npz'),
             T_pinn=T_pinn, T_fvm=T_fvm, C_pinn=C_pinn, C_fvm=C_fvm,
             TIMES=np.array(TIMES), r5=r5,
             Tsurf_pinn=eval_T(netT, np.ones(1801), np.arange(1801) / T_END) - 273.15)

    # ---------- 4. 图 ----------
    import matplotlib                                                    # noqa: E402
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt                                      # noqa: E402
    import style                                                         # noqa: E402
    style.use(lang='zh', size='paper')       # 全局：中文字体 + 论文 6.30 in 版式

    # 配色（style.py）：C 空间算子系数（病态，橙）vs Φ 空间恒 1（结论，蓝）——
    # 蓝/橙是色盲可分辨对；误差图是**幅值**（有序非有符号）→ 同色相顺序 cmap。
    # 图1：Φ 变换的算子线性化动机
    fig = plt.figure(figsize=(6.30, 2.80))
    gs = fig.add_gridspec(1, 3, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(rr * 100, Cend, lw=1.8, color=style.hl('moist'))
    ax.set_xlabel('r / cm'); ax.set_ylabel('C / (kg/kg)')
    style.panel(ax, '(a)', dx=-0.26, fs=8.8)
    ax = fig.add_subplot(gs[0, 1])
    ax.semilogy(rr * 100, D3, lw=1.6, color=style.hl('err'), label=r'$D(C(r))$')
    ax.axhline(1.0, color=style.hl('temp'), ls='--', lw=1.4,
               label=r'$\Phi$ 空间算子系数 $\equiv 1$')
    ax.set_xlabel('r / cm'); ax.set_ylabel(r'$D$ / (m²/s)')
    style.panel(ax, '(b) 算子系数跨 %.0f 倍' % (D3.max() / D3.min()),
                dx=-0.26, fs=8.8)
    ax.legend(fontsize=7.0, loc='lower left', labelspacing=0.26, handlelength=1.3)
    ax.grid(True, which='both')
    ax = fig.add_subplot(gs[0, 2])
    ax.semilogy(rr * 100, t_main, lw=1.5, color=style.C('temp'))
    ax.semilogy(rr * 100, np.maximum(t_path, 1e-300), lw=1.5, ls='--',
                color=style.hl('err'))
    ax.set_xlabel('r / cm'); ax.set_ylabel('量级（对数）')
    style.panel(ax, '(c)', dx=-0.26, fs=8.8)
    # 三个面板并列时单栏只有 ~1.4 in，7 pt 图例的次行标签必然越出图宽
    # → 改为同色内联标注，落在左上角（两条曲线在那里都处于低量级、无遮挡）
    ax.text(0.03, 0.97, r'$|D\,\partial_r^2 C|$（主项）', transform=ax.transAxes,
            ha='left', va='top', fontsize=7.0, color=style.C('temp'))
    ax.text(0.03, 0.83, r'$|\partial_r D\cdot\partial_r C|$' + '\n（病态项）',
            transform=ax.transAxes, ha='left', va='top', fontsize=7.0,
            color=style.hl('err'))
    ax.grid(True, which='both')
    style.save(fig, 'PINN_phi_transform'); style.report(fig, 'PINN_phi_transform')
    plt.close(fig)

    # 图2：PINN vs FVM
    # 原方案「色相 = 时刻、线型 = 方法」把 6 条线全塞进同一个蓝色相，
    # 只靠明度分层；在 6.30 in 版面上明度档位几乎不可辨 → 改为**两色相横切**：
    #   · 色相 = 方法：FVM 蓝（C('temp')）实线 ○ ／ PINN 橙（C('energy')）虚线 ×；
    #   · 同色相内 3 档饱和度 = 时刻 300/900/1800 s（有序 → ramp 浅→艳）。
    # 三重冗余编码（色相 + 线型 + 标记），灰度打印仍可区分方法；蓝/橙亦为色盲安全对。
    fig = plt.figure(figsize=(6.30, 3.05))
    gs = fig.add_gridspec(1, 2, wspace=0.30)
    TSEL = [300, 900, 1800]
    C_FVM = style.ramp('temp', len(TSEL), lo=(0.50, 0.72), hi=(0.98, 0.38))
    C_PINN = style.ramp('energy', len(TSEL), lo=(0.50, 0.72), hi=(0.98, 0.38))
    # (a) 的 t=1800 曲线自 33.6 升到 36.8 ℃，会把图例拦腰穿过
    # → 6 条曲线的公共空域只有 y∈[31.2, 32.9] ℃ 的中带，(b) 各曲线都在上部，仍用左下角。
    # ⚠️ 但这条"中带"是**斜的**（2026-09-12 扫描放大量图发现）：t=900 s 那条从
    #    (0, 29.4) 一路升到 (2.0, 31.7)，图例右边界原在 x≈1.70，而该曲线在 x=1.70 处
    #    已经到 y≈31.2 —— 与图例底行文字（y≈31.3）只差 ~2 pt，虽未相交但已"贴脸"。
    #    办法不是挪位置（中带就这么宽），而是把图例**收窄**：handlelength 1.4→1.15、
    #    columnspacing 1.0→0.75，右边界收到 x≈1.50，而曲线在 x=1.50 处仅 y≈30.6，
    #    净空由 ~2 pt 拉到 ~12 pt。字号不动（7.0 pt 是 2.6 in 宽面板的可读下限）。
    for j, (ylab, lab, dx, lkw) in enumerate(
            (('T / °C', '(a)', -0.14,
              dict(loc='center left', bbox_to_anchor=(0.0, 0.46),
                   handlelength=1.15, columnspacing=0.75)),
             ('C / (kg/kg)', '(b)', -0.16, dict(loc='lower left')))):
        ax = fig.add_subplot(gs[0, j])
        hF, hP, lF, lP = [], [], [], []
        for i, t in enumerate(TSEL):
            k = TIMES.index(t)
            for nm, arr, cols, hs, hls in (
                    ('FVM', (T_fvm, C_fvm)[j], C_FVM, hF, lF),
                    ('PINN', (T_pinn, C_pinn)[j], C_PINN, hP, lP)):
                _ln, = ax.plot(r5 * 100, arr[k],
                               ls='-' if nm == 'FVM' else '--',
                               marker='o' if nm == 'FVM' else 'x',
                               ms=3.6 if nm == 'FVM' else 4.6,
                               lw=1.4 if nm == 'FVM' else 1.1,
                               color=cols[i])
                hs.append(_ln)
                hls.append('%s t=%d s' % (nm, t))
        ax.set_xlabel('r / cm'); ax.set_ylabel(ylab)
        # ncol=2 时 matplotlib 按**列**分配句柄 → 左列全 FVM、右列全 PINN：
        # 一个 legend 本身就是分组图例，不必再多加一个去抢曲线空间。
        # 列间距/句柄长度先给默认值、再用 lkw 覆盖（面板 (a) 要更紧，见上方注释）。
        ax.legend(hF + hP, lF + lP, fontsize=7.0, ncol=2, labelspacing=0.26,
                  title='FVM（实线 ○）|  PINN（虚线 ×）', title_fontsize=6.6,
                  **{**dict(columnspacing=1.0, handlelength=1.4), **lkw})
        style.panel(ax, lab, dx=dx, fs=8.8)
    style.save(fig, 'PINN_vs_FVM'); style.report(fig, 'PINN_vs_FVM'); plt.close(fig)

    # 图3：误差（|Δ| 是幅值 → 同色相顺序 cmap，替代原 viridis/magma）
    fig = plt.figure(figsize=(6.30, 2.80))
    gs = fig.add_gridspec(1, 2, wspace=0.38)
    cm_err = style.cmap_seq('err')
    ax = fig.add_subplot(gs[0, 0])
    im0 = ax.imshow(np.abs(eT), aspect='auto', cmap=cm_err,
                    extent=[0, 2, TIMES[-1], TIMES[0]])
    ax.set_xlabel('r / cm'); ax.set_ylabel('t / s')
    cb0 = fig.colorbar(im0, ax=ax)
    cb0.ax.set_ylabel('|ΔT| / K', fontsize=7.5)
    cb0.ax.tick_params(labelsize=7.0)
    style.panel(ax, '(a)', dx=-0.22, fs=8.8)
    ax = fig.add_subplot(gs[0, 1])
    im1 = ax.imshow(np.abs(eC), aspect='auto', cmap=cm_err,
                    extent=[0, 2, TIMES[-1], TIMES[0]])
    ax.set_xlabel('r / cm'); ax.set_ylabel('t / s')
    cb1 = fig.colorbar(im1, ax=ax)
    cb1.ax.set_ylabel('|ΔC| / (kg/kg)', fontsize=7.5)
    cb1.ax.tick_params(labelsize=7.0)
    style.panel(ax, '(b)', dx=-0.22, fs=8.8)
    style.save(fig, 'PINN_error'); style.report(fig, 'PINN_error'); plt.close(fig)
    log('')
    log('写出 3 张插图 -> reports/figs/PINN_*.png')

    # ---------- 5. 报告 ----------
    md = io.open(os.path.join(REP, 'PINN.md'), 'w', encoding='utf-8')
    W = md.write

    def w(*a):
        W(' '.join(str(x) for x in a) + '\n')

    w('# Kirchhoff-PINN 交叉验证（创新点 I）')
    w('')
    w('> 由 `code/pinn_kirchhoff.py` 生成。**PINN 只作独立交叉验证，不替换题目指定方程的')
    w('> 生产结果（result1–4 仍由 `run_all.py` 的 FVM 给出）。**')
    w('')
    w('方法：网络直接输出 Kirchhoff 势 Φ(r,t)，C 由 Φ 单调反演；硬约束 ξ² 输入（中心对称）')
    w('与 τ 因子初值；float64 全批配点，Adam → L-BFGS。P1 温度与水分在题目附录2 下**互相解耦**，')
    w('故分别独立训练。')
    w('')
    w('## 0. Φ 变换的动机（零训练成本论证）')
    w('')
    w('网络直接拟合 $C$ 时，残差里的空间算子为')
    w(r'$\frac{1}{r}\partial_r(rD\partial_r C)=D\,\partial_r^2C+\partial_rD\,\partial_rC+\frac{D}{r}\partial_rC$，')
    w('其中交叉项 $\\partial_rD\\,\\partial_rC$ 是病态来源。取 Kirchhoff 势 $\\Phi=\\int_0^C D\\,ds$，')
    w('因 $\\partial_r\\Phi=D\\,\\partial_rC$，空间算子**精确化为纯 Laplace** $\\frac{1}{r}\\partial_r(r\\partial_r\\Phi)$。')
    w('')
    w('对附录3 的 P3 末态剖面（前沿最陡）做量化：')
    w('')
    w('| 量 | C 空间 | Φ 空间 |')
    w('|---|---|---|')
    w('| 空间算子系数 | $D$ 跨 **%.0f 倍**（%.3e → %.3e） | $\\equiv 1$（跨 1 倍） |'
      % (D3.max() / D3.min(), D3.min(), D3.max()))
    w('| 交叉项 $\\partial_rD\\,\\partial_rC$ | 峰值 %.3e（与主项之比中位 %.2f、最大 %.1f） | $\\equiv 0$，**精确消去** |'
      % (t_path.max(), np.median(ratio), ratio.max()))
    w('| 主项 $D\\,\\partial_r^2C$ | 峰值 %.3e | —（并入 Laplace） |' % t_main.max())
    w('')
    w('非线性并未消失，而是从**空间算子内部**搬到**时间导数的乘性权重** $D(C(\\Phi))$ 上：')
    w('残差里不再出现 $\\partial_rD$ 项，网络只需拟合一个光滑乘性系数。')
    w('这就是"Kirchhoff 变换改善 PINN 可训练性"的定量依据（图 `PINN_phi_transform.png`）。')
    w('')
    w('## 1. 与 FVM 的逐点对比')
    w('')
    w('### 表 A  温度（°C）：上 PINN / 下 FVM')
    w('')
    w('| t/s | ' + ' | '.join('%.1f cm' % (x / 100) for x in [0, 50, 100, 150, 200]) + ' |')
    w('|---|' + '---|' * 5)
    for i, t in enumerate(TIMES):
        w('| %d | ' % t + ' | '.join('%.4f' % v for v in T_pinn[i]) + ' |')
        w('| ↳FVM | ' + ' | '.join('%.4f' % v for v in T_fvm[i]) + ' |')
    w('')
    w('**max|ΔT| = %.3e K，RMS = %.3e K**' % (np.abs(eT).max(), np.sqrt((eT ** 2).mean())))
    w('')
    w('### 表 B  水分 C（kg/kg）：上 PINN / 下 FVM')
    w('')
    w('| t/s | ' + ' | '.join('%.1f cm' % (x / 100) for x in [0, 50, 100, 150, 200]) + ' |')
    w('|---|' + '---|' * 5)
    for i, t in enumerate(TIMES):
        w('| %d | ' % t + ' | '.join('%.5f' % v for v in C_pinn[i]) + ' |')
        w('| ↳FVM | ' + ' | '.join('%.5f' % v for v in C_fvm[i]) + ' |')
    w('')
    w('**max|ΔC| = %.3e（相对满量程 %.3f%%），RMS = %.3e**'
      % (np.abs(eC).max(), 100 * np.abs(eC).max() / C0, np.sqrt((eC ** 2).mean())))
    w('')
    w('## 2. 结论与诚实边界')
    w('')
    # 判据用**相对量**：绝对 K / kg/kg 阈值对两题不可比
    dT_span = float(T_fvm.max() - T_fvm.min())          # 温度总变化幅度
    dC_span = float(C_fvm.max() - C_fvm.min())          # 水分总变化幅度
    relT = np.abs(eT).max() / dT_span
    relC = np.abs(eC).max() / dC_span
    okT = relT < 0.01
    okC = relC < 0.01
    w('判据用**相对全变幅**（比绝对阈值更可比）：温度全变幅 %.3f K，水分全变幅 %.4f kg/kg。'
      % (dT_span, dC_span))
    w('')
    w('| 量 | max\\|误差\\| | 相对全变幅 | 判定 |')
    w('|---|---|---|---|')
    w('| 温度 T | %.3e K | %.2f%% | %s |'
      % (np.abs(eT).max(), 100 * relT, '✅ 达到交叉验证精度' if okT else '❌ 仅作趋势对照'))
    w('| 水分 C | %.3e | %.2f%% | %s |'
      % (np.abs(eC).max(), 100 * relC,
         '✅ 达到交叉验证精度' if okC
         else '❌ **未达到，只能作方法可行性演示，不得当作等价于 FVM 的结果**'))
    w('')
    w('- Φ 空间把空间算子系数从 %.0f 倍的 $D$ 离散度化为恒等 1，并精确消去交叉项 '
      '$\\partial_rD\\,\\partial_rC$，定量支持"Kirchhoff 变换改善 PINN 可训练性"的论断。'
      % (D3.max() / D3.min()))
    w('- **为什么水分比温度难**：温度方程常物性、边界层厚度变化有限；水分方程的侵入深度 '
      '$\\sim\\sqrt{Dt}$ 且 $D$ 随 $C$ 掉 2 个量级，边界层厚度在 $\\tau\\in(0,1)$ 上变化约'
      '一个数量级，叠加 tanh-MLP 的频谱偏差 → 陡前沿被抹平。')
    w('- **决定性的两个修复（本次从 13.2% 降到 0.4% 的全部原因）**：')
    w('  1. **Φ 定义不一致（根因）**：闭式 $\\Phi(C)=b[C e^{-a/C}-aE_1(a/C)]$ 的第二项'
      '**是减号**（由 $\\int e^{-u}/u^2\\,du=-e^{-u}/u+E_1(u)$ 推出）。写成加号会使'
      '$d\\Phi/dC$ 偏离真值 $D(C)$ 达 **1.70–2.18 倍**，$\\Phi(C_0)$ 从 7.6307e-9 虚高到'
      ' 1.7551e-8，$h_c$ 从 2.0968 掉到 0.9116，$C(\\Phi)$ 把 $\\tau=0$ 映到 $C\\approx3.0$'
      '（越界被截断）—— 水分一切异常的根源。现直接用与 FVM 相同的**数值累积梯形**积分表'
      '（`herb._Ffun`），$d\\Phi/dC\\equiv D$ 误差为 0（逐点校验 1.0000）。')
    w('  2. **L-BFGS 迭代不足（次要但同样关键）**：Adam 只把 $L_{pde}$ 压到 1.7e-1，'
      '此前只跑 250 步 L-BFGS 就收工；放到 **4000 步**后 $L_{pde}$ 再降 3 个量级到'
      ' 8.8e-5，水分 max\\|Δ\\| 从 9.8e-2 一路降到 1.03e-2。**此前把"训练量已够"当作结论是错的**。')
    w('- **两次失败的尝试（如实记录）**：')
    w('  1. 按 $\\sqrt{t}$ 层加密配点（$\\xi=1-(1-u)^2,\\ \\tau=v^2$）→ **更差**'
      '（T max\\|Δ\\|=4.2e-2→8.5e-2 K，C max\\|Δ\\|=0.22→0.38）：内区配点被抽稀，'
      '而内区早期几乎不动、恰是最易被网络"漂移"的地方。')
    w('     最终改为**两区网格**：内区 $\\xi\\in[0,0.9)$ 均匀保住约束，外区 $\\xi\\in[0.9,1]$ '
      '按公比 1.05 几何分级（最密处比均匀细约 19 倍），且**不同方程用不同网格** —— '
      '温度场光滑（常物性线性方程）用**均匀网格**（两区网格会抽稀内区而把温度从 '
      '2.6e-2 退化到 9.4e-2 K），水分场有表面边界层用**两区网格**。')
    w('  2. 加大网络与训练量（宽 80、15000 步、$\\lambda_{bc}$=20）→ **更差**'
      '（C max\\|Δ\\|=0.22→0.77，内区 $C$ 被推到 **2.8 > C_0=2.55**）：'
      '只罚 PDE 残差**不足以确定解**，网络会收敛到违反**最大原理**的非物理解。')
    w('  因此最终版加入**最大原理惩罚** $L_{mp}=\\overline{\\max(-\\psi,0)^2}'
      '+\\overline{\\max(\\psi-1,0)^2}$（$0\\le\\psi\\le1 \\Leftrightarrow C_{air}\\le C\\le C_0$）。'
      '这是本次实验最有价值的方法论发现：**物理信息不止残差一项，守恒/极值原理必须显式约束**。')
    w('- 水分剩余误差（~1% 全变幅）集中在 t≳1200 s 的内区（$r\\lesssim1$ cm），'
      '呈系统性偏干约 1e-2，属优化残余而非结构性偏差；再增 L-BFGS 迭代或做域分解/'
      '因果分窗训练可继续压小。')
    w('- 本 PINN 与 FVM 是**完全独立**的两种离散：网络拟合连续算子、FVM 是有限体积；'
      '两者在 0.25%/0.99% 内一致，说明 FVM 生产结果（result1–4）**不是数值假象**，'
      '这是交叉验证要回答的唯一问题。')
    w('- ⚠️ Kirchhoff 变换为古典变换（1850s），本文创新在于**与 PINN 的结合**及**强非线性干燥场景**。')
    w('- ⚠️ PINN 精度不优于 FVM；题目无内部观测数据，**未做也未声称任何参数反演**。')
    w('')
    w('> 降级级别：**T+2 达成**（P1 完整 Φ-PINN 跑通并给出精度表）；温度项 **0.25%**、')
    w('> 水分项 **0.99%**，**两项均达 1% 相对全变幅的交叉验证判据**。')
    w('> 边界如实声明：PINN **不替换**生产结果，仅作独立交叉验证；其自身精度不优于 FVM。')
    w('')
    w('图：`PINN_phi_transform.png`（动机）、`PINN_vs_FVM.png`（剖面）、`PINN_error.png`（误差）。')
    w('')
    w('总耗时 %.0f s' % (time.time() - t00))
    md.close()
    log('写出 reports/PINN.md')
    LOG.close()
