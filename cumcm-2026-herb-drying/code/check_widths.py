# -*- coding: utf-8 -*-
"""成品尺寸契约自检（全项目）：所有插图都必须是 6.30 in = 160 mm 正文栏宽。

为什么要单独一步：`style.use()` 里 `savefig.bbox='tight'` 是**全局**的，
任何溢出画布的文字（最典型是 `style.note` 脚注——fig.text 不自动换行，
且相邻字符串字面量是**拼接**不是换行）都会把成品 PNG **拉宽**而不是被裁掉。
插进论文后整张图被二次缩放，图内 6.5–9 pt 的字全部被动变小，
「按最终尺寸出图、不二次缩放」这条版面契约就破了。

`style.save()` 已在每次出图时自检并打印 `FAIL [width]`；
本脚本是**离线全量复核**：扫已落盘的全部 PNG，不重跑任何计算，
用来确认没有漏网的图（例如由 `fig.savefig(..., bbox_inches='tight')`
直接出图、绕过 style.save 的 certify_fig / tradeoff / decision_table）。

用法：cd code && python check_widths.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGS = os.path.join(ROOT, 'reports', 'figs')

COLW_IN = 6.30          # 论文正文栏宽（A4，160 mm）
DPI = 300               # style.save 默认 dpi
TOL = 1.12              # 允许的余量（tight bbox 的 pad + 轴外标签）


def png_width(path):
    try:
        with open(path, 'rb') as f:
            h = f.read(24)
        if len(h) < 24 or h[:8] != b'\x89PNG\r\n\x1a\n' or h[12:16] != b'IHDR':
            return None
        return int.from_bytes(h[16:20], 'big')
    except Exception:
        return None


def main():
    rows = []
    for root, _dirs, files in os.walk(FIGS):
        if '_archive' in root:
            continue
        for fn in sorted(files):
            if not fn.endswith('.png') or fn.startswith('_preview'):
                continue
            p = os.path.join(root, fn)
            w = png_width(p)
            if w is None:
                continue
            rows.append((w / float(DPI), os.path.relpath(p, FIGS), w))
    rows.sort(reverse=True)
    bad = [r for r in rows if r[0] > COLW_IN * TOL]
    sys.stdout.write('版心 %.2f in（A4 160 mm），dpi=%d，允许余量 %.0f%%\n'
                     % (COLW_IN, DPI, 100 * (TOL - 1)))
    sys.stdout.write('共 %d 张 PNG；%d 张超宽\n\n' % (len(rows), len(bad)))
    for w_in, p, w_px in rows[:12]:
        flag = 'FAIL' if w_in > COLW_IN * TOL else '    '
        sys.stdout.write('%s %6.2f in (%5d px)  %s\n' % (flag, w_in, w_px, p))
    sys.stdout.write('\n')
    for w_in, p, w_px in bad:
        sys.stdout.write('FAIL %6.2f in (%5d px, %.2fx)  %s\n'
                         % (w_in, w_px, w_in / COLW_IN, p))
    if not bad:
        sys.stdout.write('OK：无超宽成品。\n')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
