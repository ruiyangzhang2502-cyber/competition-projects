# -*- coding: utf-8 -*-
"""验证脚本：解析解对标、网格无关性、守恒检验、移动边界一致性"""
import io
import sys
import numpy as np
from scipy.special import j0, j1

sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
import herb
from herb import Drying, props, R0, C0, T0_K, H_MASS, mu_roots, series_MR, march

OUT = io.open('reports/VERIFY.log', 'w', encoding='utf-8')


def log(*a):
    s = ' '.join(str(x) for x in a)
    OUT.write(s + '\n')
    sys.stdout.write(s.encode('ascii', 'replace').decode('ascii') + '\n')


# ------------------------------------------------------------ 1. 解析解对标
def test_series():
    log('=' * 70)
    log('[1] 常 D 解析解对标（无穷圆柱对流边界级数解）')
    Dc = 4.938e-9
    Ca = 0.02
    saved = herb.props

    def const_props(prob, C, T):
        C = np.asarray(C, float)
        T = np.asarray(T, float)
        return (np.full_like(C, 820.0), np.full_like(C, 2600.0),
                np.full_like(C, 0.36), np.full_like(C, Dc))

    herb.props = const_props
    try:
        s = Drying(1, N=20)
        s._face_D = lambda C, T: np.full(np.size(C) - 1, Dc)
        s.T_air_f = lambda t: 310.0
        s.C_air_f = lambda t: Ca
        t_end = 20000.0
        t_out = [0, 600, 1200, 1800, 3600, 7200, 10800, 14400, 20000]
        ts, Th, Ch = s.run(t_end, 1.0, t_out)
    finally:
        herb.props = saved

    Bi = H_MASS * R0 / Dc
    mu = mu_roots(Bi, n=60)
    log('  Bi_m = %.4f   μ1..μ4 = %s' % (Bi, np.round(mu[:4], 5)))
    log('  %8s %14s %14s %10s' % ('t/s', 'MR_numeric', 'MR_series', 'rel.err'))
    ok = True
    for k, t in enumerate(ts):
        if t == 0:
            continue
        Fo = Dc * t / R0 ** 2
        mr_num = float(np.sum(Ch[k] * s.V) / np.sum(s.V) - Ca) / (C0 - Ca)
        mr_ser = series_MR(mu, Bi, Fo)
        e = abs(mr_num - mr_ser) / max(abs(mr_ser), 1e-12)
        ok &= e < 1e-3
        log('  %8.0f %14.6f %14.6f %10.2e' % (t, mr_num, mr_ser, e))
    # 径向剖面
    log('  -- 径向剖面 t=7200 s --')
    k = list(ts).index(7200)
    Fo = Dc * 7200 / R0 ** 2
    An = 2 * j1(mu) / (mu * (j0(mu) ** 2 + j1(mu) ** 2))
    log('  %8s %14s %14s' % ('r/cm', 'C_numeric', 'C_series'))
    for j in range(0, 21, 2):
        cs = Ca + (C0 - Ca) * float(np.sum(An * j0(mu * s.r[j] / R0) * np.exp(-mu ** 2 * Fo)))
        log('  %8.1f %14.6f %14.6f' % (s.r[j] * 100, Ch[k][j], cs))
    log('  结论：平均 MR 相对误差 < 1e-3 ?  %s' % ('是' if ok else '否'))
    return ok


# ------------------------------------------------------------ 2. 网格无关性
def test_grid():
    log('=' * 70)
    log('[2] 网格无关性（P1，1800 s）')
    res = {}
    for N in (10, 20, 40, 80):
        s = Drying(1, N=N)
        ts, Th, Ch = s.run(1800.0, 1.0, [1800.0])
        res[N] = (Th[0].copy(), Ch[0].copy())
        log('  N=%3d  T_center=%9.4f  T_surf=%9.4f  C_center=%8.5f  C_surf=%8.5f'
            % (N, Th[0][0] - 273.15, Th[0][-1] - 273.15, Ch[0][0], Ch[0][-1]))
    ref = res[80]
    for N in (10, 20, 40):
        # 插值到参考网格比较
        rj = np.linspace(0, R0, N + 1)
        Tr = np.interp(s.r, rj, res[N][0])
        Cr = np.interp(s.r, rj, res[N][1])
        log('  N=%3d vs N=80:  max|ΔT|=%.3e K   max|ΔC|=%.3e' %
            (N, np.max(np.abs(Tr - ref[0])), np.max(np.abs(Cr - ref[1]))))


# ------------------------------------------------------------ 3. 守恒检验
def test_conservation():
    log('=' * 70)
    log('[3] 质量守恒检验（P1，1800 s，累计失水 = 表面累计通量）')
    s = Drying(1, N=20)
    dt = 5.0
    T = np.full(21, T0_K)
    C = np.full(21, C0)
    t = 0.0
    flux_int = 0.0            # ∫ 2πR·h_m·(C_air − C_s) dt   （参考面积口径）
    for _ in range(int(1800 / dt)):
        t1 = t + dt
        Ta = float(s.T_air_f(t1))
        Ca = float(s.C_air_f(t1))
        Tn, Cn = s._step(T, C, t, t1, dt, 1.0, 1.0, 1e-8, 40)
        flux_int += 2 * np.pi * R0 * H_MASS * (Ca - Cn[-1]) * dt
        T, C, t = Tn, Cn, t1
    delta = float(np.sum((C - C0) * s.V))
    log('  体积加权 ΣΔC·V          = %.8e' % delta)
    log('  表面累计通量 ∫j·A dt    = %.8e' % flux_int)
    log('  相对偏差                = %.3e' % (abs(delta - flux_int) / abs(flux_int)))


# ------------------------------------------------------------ 4. 移动边界自洽性
def test_shrink_uniform():
    log('=' * 70)
    log('[4] 移动边界自洽性：均匀 C 在收缩下应保持不变')
    s = Drying(4, N=20, shrinkage=True)
    s.T_air_f = lambda t: T0_K          # 抑制干燥（T_air = 初温不驱动）
    s.C_air_f = lambda t: C0            # 外部水分 = 内部 → 无净通量
    T = np.full(21, T0_K)
    C = np.full(21, C0)
    t = 0.0
    for _ in range(200):
        t1 = t + 600.0
        T, C = s._step(T, C, t, t1, 600.0, s._lam(t), s._lam(t1), 1e-8, 40)
        t = t1
    log('  t=%.0f s (λ=%.4f)  max|C − C₀| = %.3e' % (t, s._lam(t), np.max(np.abs(C - C0))))
    log('  t=%.0f s  R(t) = %.4f cm' % (t, s.R_f(t) * 100))


# ------------------------------------------------------------ 5. P3 长时段无关性
def test_p3_grid_dt():
    """P3（附录3，判据 C<0.15）的网格与时间步无关性 —— 长时间强非线性下的收敛性。"""
    log('=' * 70)
    log('[5] P3 长时段无关性（附录3，跑到中心 C < 0.15）')
    ref = {}
    for N in (10, 20, 40):
        s = Drying(3, N=N)
        snaps = np.arange(60.0, 400 * 3600 + 1e-9, 60.0)
        ts, Th, Ch, tdr, _ = march(s, [(400 * 3600, 20.0)], snaps, stop_c=0.15)
        ref[N] = (tdr, float(Th[-1][0] - 273.15), float(Ch[-1][0]), float(Ch[-1][-1]))
        log('  N=%3d  t_dry=%9.1f s (%8.4f h)  T_c=%7.3f  C_c=%8.5f  C_s=%8.5f'
            % (N, tdr, tdr / 3600, ref[N][1], ref[N][2], ref[N][3]))
    log('  N=20 vs N=40:  Δt_dry = %.1f s (%.4f%%)'
        % (ref[20][0] - ref[40][0],
           100 * abs(ref[20][0] - ref[40][0]) / ref[40][0]))
    for dt in (40.0, 20.0, 10.0):
        s = Drying(3, N=20)
        snaps = np.arange(60.0, 400 * 3600 + 1e-9, 60.0)
        ts, Th, Ch, tdr, _ = march(s, [(400 * 3600, dt)], snaps, stop_c=0.15)
        log('  dt=%4.0f s  t_dry=%9.1f s (%8.4f h)' % (dt, tdr, tdr / 3600))


if __name__ == '__main__':
    ok1 = test_series()
    test_grid()
    test_conservation()
    test_shrink_uniform()
    test_p3_grid_dt()
    OUT.close()
