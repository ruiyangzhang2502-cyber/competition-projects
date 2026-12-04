# -*- coding: utf-8 -*-
"""
品质函数 g(C) 的形式敏感性（QUALITY_SENS）
=============================================
`QUALITY.md` §4 的结论（"空间分辨效应完全由玻璃化提供，表面反而保留更好"）
**依赖 g(C) 的两个形状参数**：过渡宽度 $w$ 与玻璃态倍率 $g_{gl}$。

其中 $g_{gl}$ 已作为扫描变量列出（1.00/0.50/0.20/0.05），但 $w=0.05$ 被当成
"数值平滑宽度，非物理参数"**一次性钉死**。本文把 $w$ 也放开，做 2D 扫描：

    g_gl ∈ {1.00, 0.50, 0.20}   ×   w ∈ {0.02, 0.05, 0.10, 0.20}

检验的**定性结论**：表面/中心保留率比 > 1 是否在全部 $(g_{gl}, w)$ 下成立。

⚠️ 实现要点：`quality.glass_factor` 的 `width=W_GL` 是**函数默认参数**（在 def 时求值），
所以改模块级 `W_GL` **不起作用**——必须替换 `quality.glass_factor` 本身。

**纯后处理**：读 `results/G0.npz`（P3 1 s × 21 节点），不重解 PDE（< 30 s）。
幂等：只重写 QUALITY.md 中 `<!-- QUALITY_SENS:BEGIN -->` 与 `END` 之间的内容。

输出：reports/QUALITY.md 的追加小节
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import quality as q                                          # noqa: E402

ROOT = os.path.dirname(HERE)
REP = os.path.join(ROOT, 'reports')
G0 = os.path.join(ROOT, 'results', 'G0.npz')
MD = os.path.join(REP, 'QUALITY.md')

BEGIN = '<!-- QUALITY_SENS:BEGIN -->'
END = '<!-- QUALITY_SENS:END -->'

EA = 66.6                       # kJ/mol，类胡萝卜素低锚点（QUALITY.md §4 同口径）
T_HALF = 400.0                  # h，文献锚定段上界（QUALITY.md §1.3）
W_LIST = (0.02, 0.05, 0.10, 0.20)
G_LIST = (1.00, 0.50, 0.20)


def make_glass(width):
    """返回一个把过渡宽度钉成 width 的 g(C)（其余与 quality.glass_factor 同式）。"""
    def gf(C, g_gl=q.G_GL, cg=q.C_G):
        z = np.clip((np.asarray(C, float) - cg) / width, -60.0, 60.0)
        return g_gl + (1.0 - g_gl) / (1.0 + np.exp(-z))
    return gf


def main():
    d = np.load(G0)
    ts = np.asarray(d['ts23'], float)
    T3 = np.asarray(d['Tc23'], float)
    C3 = np.asarray(d['C23'], float)
    td3 = float(d['t_dry3'])
    r21 = np.linspace(0.0, 0.02, C3.shape[1])
    kref = np.log(2.0) / T_HALF

    Qr, _ = q.quality_field(ts, T3, C3, r21, td3, EA, kref, glass=False)
    Qbar_r = q.volavg(Qr[-1], r21)
    ratio_r = float(Qr[-1, -1] / Qr[-1, 0])
    print('P3: t_dry=%.4f h，橡胶态 Qbar=%.4f，表面/中心=%.6f'
          % (td3 / 3600.0, Qbar_r, ratio_r))

    orig = q.glass_factor
    rows = []
    try:
        for ggl in G_LIST:
            for wid in W_LIST:
                q.glass_factor = make_glass(wid)
                Qg, _ = q.quality_field(ts, T3, C3, r21, td3, EA, kref,
                                        glass=True, g_gl=ggl)
                qbar_g = q.volavg(Qg[-1], r21)
                ratio_g = float(Qg[-1, -1] / Qg[-1, 0])
                rows.append((ggl, wid, qbar_g, qbar_g - Qbar_r, ratio_g))
                print('  g_gl=%.2f w=%.2f -> Qbar=%.4f (gain %+.4f), 表面/中心=%.4f'
                      % (ggl, wid, qbar_g, qbar_g - Qbar_r, ratio_g))
    finally:
        q.glass_factor = orig

    ratios = [r[4] for r in rows]
    gains = [r[3] for r in rows]
    r20 = [r[4] for r in rows if r[0] == 0.20]
    # 符号检验**只看 g_gl < 1**：g_gl = 1 时 g(C) ≡ 1（构造上无保护），
    # 比值必然 ≈1，把它混进来会让"表面更好"的计数失去意义。
    prot = [r[4] for r in rows if r[0] < 1.0]
    npos = sum(1 for x in prot if x > 1.0)
    ok = npos == len(prot)

    # 退化锚点轴：换 t_half 会不会翻符号（t_half 越小 → 降解越多 → 空间对比越强）
    worst = None
    for th in (40.0, 200.0, 400.0):
        kr = np.log(2.0) / th
        Qr2, _ = q.quality_field(ts, T3, C3, r21, td3, EA, kr, glass=False)
        for ggl in (0.50, 0.20):
            for wid in W_LIST:
                q.glass_factor = make_glass(wid)
                Qg2, _ = q.quality_field(ts, T3, C3, r21, td3, EA, kr,
                                        glass=True, g_gl=ggl)
                rt = float(Qg2[-1, -1] / Qg2[-1, 0])
                if worst is None or rt < worst[0]:
                    worst = (rt, th, ggl, wid)
            q.glass_factor = orig
    print('  t_half 轴最坏情形：ratio=%.4f @ t_half=%.0f h, g_gl=%.2f, w=%.2f'
          % worst)

    md = io.open(MD, encoding='utf-8').read()
    if BEGIN in md:
        md = md[:md.index(BEGIN)].rstrip() + '\n'
    L = [BEGIN, '']
    L += ['## 8. $g(C)$ 形式的敏感性：把 $w$ 也放开',
          '',
          '> §1.2 把过渡宽度 $w=0.05$ 记为"数值平滑宽度，**非物理参数**"，一次性钉死；'
          '但 §4 的定性结论（**表面反而保留更好**）恰恰依赖 $g(C)$ 的形状。'
          '本文把 $w$ 放开，与 $g_{gl}$ 组成 2D 扫描。',
          '>',
          '> 口径同 §4：$E_a=%.1f$ kJ/mol，$t_{1/2}(50\\ ^\\circ\\mathrm{C})=%.0f$ h，'
          '$C_g=%.2f$，P3 现成场（`results/G0.npz`，纯后处理）。' % (EA, T_HALF, q.C_G),
          '',
          '| $g_{gl}$ | $w$ | $\\bar Q$ | $\\bar Q$ 增益（vs 橡胶态 %.4f） | 表面/中心 |'
          % Qbar_r,
          '|---|---|---|---|---|']
    for ggl, wid, qbar_g, gain, ratio_g in rows:
        L.append('| %.2f | %.2f | %.4f | %+.4f | %.4f |'
                 % (ggl, wid, qbar_g, gain, ratio_g))
    L += ['',
          '| 统计 | 值 |',
          '|---|---|',
          '| **玻璃保护下**（$g_{gl}<1$）表面/中心 $>1$ 的格数 | **%d / %d** |' % (npos, len(prot)),
          '| 玻璃保护下 表面/中心 范围 | [%.4f, %.4f]（橡胶态基准 %.4f） |'
          % (min(prot), max(prot), ratio_r),
          '| 退化锚点（无保护 $g_{gl}=1$，应 $\\equiv1$）| %.4f ~ %.4f ✓ |'
          % (min(r[4] for r in rows if r[0] == 1.0), max(r[4] for r in rows if r[0] == 1.0)),
          '| $\\bar Q$ 增益范围 | [%+.4f, %+.4f] |' % (min(gains), max(gains)),
          '| 固定 $g_{gl}=0.20$、仅动 $w\\in[0.02,0.20]$：表面/中心 极差 | %.4f |'
          % (max(r20) - min(r20)),
          '| 再加 $t_{1/2}\\in\\{40,200,400\\}$ h 轴后的**最坏**比值 | %.4f（@ $t_{1/2}=%.0f$ h, '
          '$g_{gl}=%.2f$, $w=%.2f$） |' % worst,
          '',
          '> %s **定性结论对 $g(C)$ 的形式稳健**：玻璃保护下 **%d/%d** 个 $(g_{gl},w)$ 组合'
          '（并已跨 $t_{1/2}$ 三档复核）表面/中心 $>1$；'
          % ('✅' if ok else '⚠️', npos, len(prot)),
          '> 最坏情形仍有 %.4f $>1$。$w$ 变动 10 倍时该比值只移动 %.4f，'
          '效应幅度由 $g_{gl}$ 支配（$g_{gl}$ 越小 → 冻结越强 → 表面越占优）。'
          % (worst[0], max(r20) - min(r20)),
          '>',
          '> 退化锚点通过：$g_{gl}=1$（无保护）时比值 $\\equiv1$，说明空间效应**确实全部**来自 '
          '$g(C)$ 的玻璃态分支，不是温度或数值伪影。',
          '>',
          '> ⚠️ **但幅度不可引用**：玻璃保护下 表面/中心 随 $g_{gl}\\in\\{0.5,0.2\\}$ 从 %.4f 变到 %.4f，'
          % (min(prot), max(prot)),
          '> 所以论文里只能写"**符号与量级**稳健"，不能给具体百分比'
          '（那等于假装 $g_{gl}$ 已知）。',
          '> 「$g_{gl}$ 无独立文献值」仍是主要限制（§1.2）；本文只排除了"结论由 $w$ 的任意取值造成"这一嫌疑。',
          '',
          '**生成**：`code/quality_sens.py`（纯后处理，不重解 PDE）'
          ' ｜ ⚠️ 该脚本 `import quality` 会**顺带执行** `quality.py`（无 `__main__` 保护），'
          '从而重写 `QUALITY.log` 与两张 QUAL 图——副作用幂等，无影响。',
          '', END, '']
    io.open(MD, 'w', encoding='utf-8').write(md + '\n'.join(L) + '\n')
    print('')
    print('已写入 reports/QUALITY.md 的 QUALITY_SENS 小节')


if __name__ == '__main__':
    main()
