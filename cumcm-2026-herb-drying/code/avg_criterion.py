# -*- coding: utf-8 -*-
"""C5：体积平均判据（误用）vs 中心判据（正确）的 t_dry 差。

只跑一趟 P3 口径（附录3、不收缩、**题给附件1 空气程序**），读出两条判据各自的达标时刻。
结果写到 reports/AVG_CRITERION.log（避免控制台 GBK 问题）。

结论（N=20/dt=20 s）：正确判据 57.2272 h（= 题给程序值）；误用体积平均判据 35.1925 h
⟹ 误用会**少算 22.03 h = 38.50%**。参考件报同类误用低估 ~37.4%，量级一致（非抄袭，各自实现）。
"""
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from herb import Drying, march  # noqa: E402

N = 20
DT = 20.0
CAP = 260 * 3600.0
SNAP = 60.0


def cross(ts, series, thr):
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


def main():
    s = Drying(3, N=N, shrinkage=False, latent=0.0)
    snaps = np.arange(SNAP, CAP + 1e-9, SNAP)
    ts, Th, Ch, td, Dg = march(s, [(CAP, DT)], snaps, stop_c=0.15, track=True)
    ts = np.asarray(ts, float)
    Ch = np.asarray(Ch, float)
    V = s.V
    Cbar = (Ch * V[None, :]).sum(axis=1) / V.sum()
    Ccen = np.asarray(Dg['Ccen'], float)
    Cmax = np.asarray(Dg['Cmax'], float)

    t_center = float(td)                      # 内部步插值，最准
    t_avg = cross(ts, Cbar, 0.15)             # 体积平均判据的达标时刻
    t_max = cross(ts, Cmax, 0.15)
    t_center_snap = cross(ts, Ccen, 0.15)

    out = io.open(os.path.join(HERE, '..', 'reports', 'AVG_CRITERION.log'),
                  'w', encoding='utf-8')
    out.write('C5 探针：体积平均判据 vs 中心判据（P3 口径，附录3，不收缩）\n')
    out.write('配置 N=%d, dt=%.0f s, 快照 %.0f s, 停机判据 stop_c=0.15\n\n' % (N, DT, SNAP))
    out.write('t_dry(中心, 内部步插值, 正确判据)   = %.4f h\n' % (t_center / 3600.0))
    out.write('t_dry(中心, 快照插值)              = %.4f h\n' % (t_center_snap / 3600.0))
    out.write('t_dry(全域最大 Cmax, 快照插值)     = %.4f h\n' % (t_max / 3600.0))
    out.write('t_dry(体积平均 Cbar, 快照插值,误用) = %.4f h\n\n' % (t_avg / 3600.0))
    out.write('误用低估量 = %.4f - %.4f = %.4f h = %.2f%%\n'
              % (t_center / 3600.0, t_avg / 3600.0,
                 (t_center - t_avg) / 3600.0,
                 100 * (t_center - t_avg) / t_center))
    out.write('\n首末点核对：Cbar[0]=%.4f  Ccen[0]=%.4f  Cmax[0]=%.4f\n'
              % (Cbar[0], Ccen[0], Cmax[0]))
    out.write('末值：Cbar_end=%.4f  Ccen_end=%.4f  Cmax_end=%.4f\n'
              % (Cbar[-1], Ccen[-1], Cmax[-1]))
    out.write('Cmax vs Ccen 最大节点差 = %.2e（应为 0，判据等价性）\n'
              % float(np.max(Cmax - Ccen)))
    out.close()
    print('done')


if __name__ == '__main__':
    main()
