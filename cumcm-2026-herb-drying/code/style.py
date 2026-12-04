"""
code/style.py —— 全局科研配色与出图样式层（CUMCM 2026 A 药材烘干）
====================================================================
本模块是**所有绘图脚本的唯一配色/样式来源**。任何脚本不要再自己写
`plt.rcParams[...]` 或硬编码色值，统一 `import style; style.use()`。

三条设计原则（来自 scipilot-figure-skill + 用户指定的技法）
-----------------------------------------------------------
1. **参考调色板**：8 色，见 PALETTE，按序取用。
2. **饱和度对比（用户技法，核心）**：
   同一色相内用饱和度分层——**关键点/转折点高饱和，其余同色低饱和**。
   - 有序量（炉温 45→65 ℃、阈值 C_thr=1.0/1.5/2.0、时刻）→ `ramp()`，
     一个色相由浅到艳，天然表达"顺序"，且把注意力推向序列末端（或指定档）。
   - 热力图同理 → `cmap_seq()`（同色相白→艳渐变），**不用 jet/rainbow**。
   - 单点高亮（判据穿越点、转折点）→ `hl()`，同色相满饱和。
3. **色盲安全 + 冗余编码**：分类曲线同时用颜色 + 线型/marker 区分，
   `save(..., gray=True)` 出灰度版自检。

用法
----
    import style
    style.use()                                  # 中文字体 + 期刊尺寸 + rcParams
    c = style.C(0)                               # 参考色 0 号
    cols = style.ramp('T', 5)                    # 5 档同色相饱和度渐变（升序）
    cm = style.cmap_seq('T')                     # 同色相顺序热力图 cmap
    ax.plot(x, y, color=style.hl('T'))           # 高饱和强调色
    style.save(fig, 'G1_front')                  # 写 reports/figs/ ，png+pdf
"""
from __future__ import annotations

import colorsys
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# --------------------------------------------------------------------------
# 参考调色板（用户 2026-09-12 指定）
# --------------------------------------------------------------------------
PALETTE = [
    '#CC247C',  # 0 品红
    '#E95351',  # 1 红
    '#F7A24F',  # 2 橙
    '#FBEB66',  # 3 黄
    '#4EA660',  # 4 绿
    '#79CAFB',  # 5 浅蓝
    '#5292F7',  # 6 蓝
    '#AA77E9',  # 7 紫
]

# 语义角色 → 参考色下标（全项目统一，避免同一含义在不同图里换色）
ROLE = {
    'temp':    6,   # 温度 / 炉温 / 热
    'moist':   6,   # 含水率
    'time':    6,   # 时间
    'quality': 1,   # 品质保留 / 降解
    'stress':  4,   # 应力
    'energy':  2,   # 能耗
    'latent':  0,   # 潜热 / 湿球（创新点，用最醒目的品红）
    'shrink':  7,   # 收缩
    'err':     2,   # 误差
    'ok':      4,   # 通过
    'bad':     1,   # 不通过
    'ref':     5,   # 对照 / 参考件
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 项目根
FIGS = os.path.join(ROOT, 'reports', 'figs')

_CJK = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
        'DejaVu Sans']


# --------------------------------------------------------------------------
# 样式
# --------------------------------------------------------------------------
def use(lang: str = 'zh', size: str = 'paper', grid: bool = True) -> None:
    """应用全局样式。size: 'paper'（论文单栏/双栏）| 'wide'（横向长图）| 'slide'。"""
    base = {
        'paper':  dict(figsize=(7.2, 4.2), fs=9.0, lw=1.3, ms=4.5),
        'wide':   dict(figsize=(13.0, 4.4), fs=10.0, lw=1.5, ms=5.0),
        'slide':  dict(figsize=(9.5, 5.6), fs=11.0, lw=1.8, ms=6.0),
    }[size]
    plt.rcParams.update({
        'figure.figsize': base['figsize'],
        'figure.dpi': 120,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'figure.constrained_layout.use': True,
        'font.family': 'sans-serif',
        'font.sans-serif': _CJK if lang == 'zh' else ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': base['fs'],
        'axes.labelsize': base['fs'] + 0.5,
        'axes.titlesize': base['fs'] + 0.5,
        'xtick.labelsize': base['fs'] - 0.5,
        'ytick.labelsize': base['fs'] - 0.5,
        'legend.fontsize': base['fs'] - 0.5,
        'lines.linewidth': base['lw'],
        'lines.markersize': base['ms'],
        'axes.linewidth': 0.8,
        'axes.edgecolor': '#4d4d4d',
        'axes.labelcolor': '#1a1a1a',
        'text.color': '#1a1a1a',
        'xtick.color': '#4d4d4d',
        'ytick.color': '#4d4d4d',
        'axes.grid': grid,
        'grid.color': '#d9d9d9',
        'grid.linewidth': 0.6,
        'grid.alpha': 0.9,
        'axes.axisbelow': True,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'legend.handlelength': 1.6,
        'legend.borderaxespad': 0.3,
        'axes.unicode_minus': False,   # 中文字体缺 U+2212，改 ASCII 减号
        'pdf.fonttype': 42,            # 字体嵌入，期刊/评委 PDF 可复制文字
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'figure.autolayout': False,
    })


# --------------------------------------------------------------------------
# 颜色工具
# --------------------------------------------------------------------------
def _hex2hls(h: str):
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    return colorsys.rgb_to_hls(r, g, b)          # (h, l, s)


def _hls2hex(h, l, s):
    r, g, b = colorsys.hls_to_rgb(h, np.clip(l, 0, 1), np.clip(s, 0, 1))
    return '#%02X%02X%02X' % (round(r * 255), round(g * 255), round(b * 255))


# 语义命名色（用户 2026-09-12 指定）：图内**重点数字 / 结论句**用哑光金。
# 选 #B8860B（darkgoldenrod）而非亮金 #FFD700：亮金在白底上对比度仅 ~1.6:1，
# 6 pt 小字会糊成一片；哑光金对白 ~4.6:1，缩到 6 pt 仍可读，且不刺眼、不抢主体颜色。
NAMED = {'gold': '#B8860B'}


def _key(k):
    """'T' / 'temp' / 'gold' / 3 / '#RRGGBB' → hex。"""
    if isinstance(k, str) and k.startswith('#'):
        return k
    if isinstance(k, str) and k in NAMED:
        return NAMED[k]
    if isinstance(k, int):
        return PALETTE[k % len(PALETTE)]
    return PALETTE[ROLE.get(k, 0)]


def C(key=0) -> str:
    """取参考色。C(0)…C(7) 按序；C('latent') 按语义角色。"""
    return _key(key)


def ramp(key, n, lo=(0.30, 0.80), hi=(0.98, 0.42)):
    """
    同色相饱和度渐变（用户「饱和度对比」技法的实现）。

    返回 n 个色，由**低饱和浅色 → 高饱和艳色**。有序量（温度档、阈值档、
    时间档）用它排序着色：序列越靠后越醒目，读者注意力自动被推向结论端。

    lo/hi = (饱和度, 明度) 的起止；默认浅灰调 → 满饱和。
    """
    h = _hex2hls(_key(key))[0]
    s0, l0 = lo
    s1, l1 = hi
    if n == 1:
        return [_hls2hex(h, l1, s1)]
    out = []
    for i in range(n):
        t = i / (n - 1)
        out.append(_hls2hex(h, l0 + (l1 - l0) * t, s0 + (s1 - s0) * t))
    return out


def hl(key, level: float = 1.0) -> str:
    """高饱和**强调色**：关键点 / 转折点专用。level<1 可略微收敛。"""
    h = _hex2hls(_key(key))[0]
    return _hls2hex(h, 0.42 + 0.14 * (1 - level), 0.98 * level)


def dim(key, level: float = 0.35) -> str:
    """低饱和**背景色**：非重点曲线 / 参考线 / 背景带。"""
    h = _hex2hls(_key(key))[0]
    return _hls2hex(h, 0.78, 0.30 * level + 0.12)


def cmap_seq(key, name='seq'):
    """同色相顺序热力图 cmap（近白 → 满饱和），替代 viridis/jet。"""
    return LinearSegmentedColormap.from_list(
        name, ['#FFFFFF', dim(key, 0.5), _hls2hex(_hex2hls(_key(key))[0], 0.62, 0.75),
               _key(key)])


def cmap_div(lo='#5292F7', mid='#F2F2F2', hi='#CC247C', name='div'):
    """双色发散 cmap，用于有符号量（误差、残差、偏离基准）。中点必为浅灰。"""
    return LinearSegmentedColormap.from_list(
        name, [_hex2hls(lo) and lo, mid, _hex2hls(hi) and hi])


def cmap_cat(keys, name='cat'):
    """分类热力图 cmap（离散、色盲安全、低饱和底 + 高饱和重点）。"""
    from matplotlib.colors import ListedColormap
    return ListedColormap([_key(k) for k in keys], name=name)


# --------------------------------------------------------------------------
# 排版
# --------------------------------------------------------------------------
def panel(ax, label, dx=-0.085, dy=1.04, fs=None):
    """在子图左上角打 (a)/(b)/(c) 统一面板号（不要手摆 ax.text）。"""
    ax.text(dx, dy, label, transform=ax.transAxes, ha='left', va='bottom',
            fontsize=fs or plt.rcParams['axes.labelsize'] + 1, fontweight='bold',
            color='#1a1a1a')


def mark(ax, x, y, text, key='latent', xytext=(12, 14), fs=None, arrow=True):
    """高饱和标注**关键点**（转折点/判据穿越），带引线。"""
    ax.plot([x], [y], marker='o', ms=8, mfc=hl(key), mec='white', mew=1.4,
            zorder=6, clip_on=False)
    ax.annotate(text, xy=(x, y), xytext=xytext, textcoords='offset points',
                fontsize=fs or plt.rcParams['legend.fontsize'],
                color=hl(key), fontweight='bold',
                arrowprops=dict(arrowstyle='-', color=hl(key), lw=1.0,
                                shrinkA=0, shrinkB=4) if arrow else None,
                zorder=7)


def band(ax, x0, x1, key='ok', alpha=0.10):
    """低饱和背景带：标出达标区 / 可行域，不抢数据。"""
    ax.axvspan(x0, x1, color=hl(key), alpha=alpha, lw=0, zorder=0)


def headroom(ax, frac=0.30, where='top'):
    """只向上（或向下）扩一段空白，把图例的落点让出来。

    为什么需要（2026-09-12 用户点名「别让图例和图像重合」后加的）：
    单调上升的曲线（升温段、S(t)、e(t)…）天然把**右上角**填满，而人眼习惯把
    图例放右上；于是「图例压曲线」几乎必然发生。过去每张图各靠肉眼看 _preview
    调 loc，改一次数据就得重来。这里把它变成一个**可复算的量**：曲线上界占
    轴高的 1/(1+frac)，取 frac≥0.30 时上界落到 0.77 以下，而 7 pt、2 列、3 行
    的图例盒底边实测在 0.78–0.80（见 `audit` 打印的框坐标），故能不重叠。

    只改单侧：`margins(y=…)` 是两侧同加，会把贴 0 的曲线抬离横轴，改变读者对
    「从 0 起」的判读 —— 本函数保留 `ylim` 的原下界不动。

    用完请跑 `audit` 复核（它会打印图例盒的轴坐标与命中顶点数）。

    ⚠️ 对数轴要单独处理：`get_ylim()` 给的是**数据值**，直接加 30% 的数据跨度
    在对数轴上只等于零点几个 decade（10^0→10^1 时 pad=0.3，视野几乎没变）。
    故对数轴转为 log10 空间做同样的比例外扩。
    """
    y0, y1 = ax.get_ylim()
    log = (ax.get_yscale() == 'log' and y0 > 0)
    b0, b1 = (np.log10(y0), np.log10(y1)) if log else (y0, y1)
    pad = (b1 - b0) * frac
    lo, hi = (b0, b1 + pad) if where == 'top' else (b0 - pad, b1)
    ax.set_ylim(*(10.0 ** np.array([lo, hi])) if log else (lo, hi))


def note(fig, text, y=-0.005, size=5.8):
    """图外左下角一行小字（口径说明 / 数据来源）。

    为什么需要：多张对比图跑在**廉价网格**（N=20、dt=20 s）上，以便一次扫几十条
    长时程；它的 t_dry 与生产配置（N=200、dt≤2.5 s，即表1–6 的口径）有约 0.1%
    的系统偏移。图上若只印廉价值而不加口径说明，读者会与正文表格对不上账。
    统一从这一个函数出脚注，避免每张图各写一遍、口径还不一致。

    ⚠️ `fig.text` **不自动换行**，且相邻字符串字面量是**拼接**不是换行 ——
    脚注越长成品越宽（`savefig.bbox='tight'` 会把溢出部分算进画布）。
    云图类成品已按版心 6.30 in 出图，脚注必须在**每个 `\n` 处真的断行**。
    `size` 供少数「缩到版心后不再二次缩放」的图单独放大脚注（默认 5.8 pt）。
    """
    fig.text(0.0, y, text, ha='left', va='top', fontsize=size, color='#6b6b6b')


def prod_tdry():
    """生产配置（N=200）的 t_dry / h —— 交付表1–6 的口径，取自 results/G0.npz。

    图里凡是要**印出一个 t_dry 数字**，都必须用它，不能用本地廉价解的值：
    读者会拿这个数字回去对表6 的「烘干结束时间」行。
    """
    p = os.path.join(ROOT, 'results', 'G0.npz')
    try:
        g = np.load(p)
        return float(g['t_dry3']) / 3600.0, float(g['t_dry4']) / 3600.0
    except Exception:
        return float('nan'), float('nan')


def prod_cross(c_lim=0.15):
    """生产配置（N=200）**表面**首次低于 `c_lim` 的时刻 /h，取自 results/G0.npz。

    与 `prod_tdry()` 同一理由：凡是**印在图上/写进表里的判据穿越时刻**，读者都会
    拿回去对表，故必须用生产口径。`criteria.py` 的曲线本身跑在廉价网格（N=20）上
    —— 廉价值是 12.57 h，生产值是 12.54 h（差 0.2%），把两者写进同一句就是串口径。
    末节点 = 表面（herb 的顶点中心 FVM 节点序：0 = 轴心，-1 = 表面）。
    返回 `(P3, P4)`；找不到穿越（始终高于 `c_lim`）时给 nan。
    """
    p = os.path.join(ROOT, 'results', 'G0.npz')
    try:
        g = np.load(p)
    except Exception:
        return float('nan'), float('nan')
    out = []
    for kt, kc in (('ts23', 'C23'), ('ts4', 'C4')):
        ts = np.asarray(g[kt], float)
        cs = np.asarray(g[kc], float)[:, -1]
        m = np.where(cs <= c_lim)[0]
        if not len(m):
            out.append(float('nan'))
            continue
        i = int(m[0])
        if i == 0:
            out.append(float(ts[0]) / 3600.0)
            continue
        y0, y1 = float(cs[i - 1]), float(cs[i])
        f = (c_lim - y0) / (y1 - y0) if y1 != y0 else 0.0
        out.append(float(ts[i - 1] + f * (ts[i] - ts[i - 1])) / 3600.0)
    return out[0], out[1]


# --------------------------------------------------------------------------
# 导出与自检
# --------------------------------------------------------------------------
def _png_width(path):
    """只读 PNG 头 24 字节取宽（像素）。不依赖 PIL。"""
    try:
        with open(path, 'rb') as f:
            head = f.read(24)
        if len(head) < 24 or head[:8] != b'\x89PNG\r\n\x1a\n':
            return None
        if head[12:16] != b'IHDR':
            return None
        return int.from_bytes(head[16:20], 'big')
    except Exception:
        return None


# 允许的成品宽度余量。rcParams 里 savefig.bbox='tight' 是**全局**的，所以任何
# 溢出画布的文字（脚注、轴外图例）都会把成品**拉宽**，而不是被裁掉。全项目实测：
# 合规成品落在 0.99–1.08 ×（figsize×dpi），>1.25 必定是溢出。
WIDTH_TOL = 1.12


def save(fig, stem, gray=False, dpi=300, pdf=True, svg=False):
    """写 reports/figs/<stem>.png（+ .pdf，+ .svg）。gray=True 额外出灰度版供色盲自检。

    svg=True 额外出矢量 SVG，**默认关**：Word 2016+ 能直接插图并保持矢量（比 PDF
    好插），但云图类图面片极多（三维剖切图上万个多边形），SVG 体积会明显偏大，
    所以只给真正要贴进 Word 的少数几张开。

    顺带做**成品尺寸契约**自检：论文版心 160 mm = 6.30 in，所有插图都必须按这个
    宽度出图（否则插进正文会被二次缩放，图内 6.5–9 pt 的字全部被动变小）。
    这里直接量**成品 PNG 的像素宽**对 figsize×dpi —— 这是唯一能覆盖全部成因
    （脚注不换行、轴外图例、宽表格…）的确定性检查，比逐条查字符串可靠。
    """
    os.makedirs(FIGS, exist_ok=True)
    png = os.path.join(FIGS, stem + '.png')
    fig.savefig(png, dpi=dpi)
    if pdf:
        fig.savefig(os.path.join(FIGS, stem + '.pdf'))
    if svg:
        fig.savefig(os.path.join(FIGS, stem + '.svg'))
    if gray:
        try:
            from PIL import Image
            Image.open(png).convert('L').save(os.path.join(FIGS, stem + '_gray.png'))
        except Exception:
            pass
    w_px = _png_width(png)
    if w_px:
        want = float(fig.get_size_inches()[0]) * float(dpi)
        if w_px > want * WIDTH_TOL:
            print('[audit] FAIL [width] %s 成品宽 %d px = %.2f in，'
                  '超出声明的 %.2f in 版心 %.0f%% —— 有文字溢出画布，'
                  '插进论文会整体缩字。查该图所有 style.note 是否在行尾写了 \\n。'
                  % (stem, w_px, w_px / float(dpi), want,
                     100.0 * (w_px / want - 1.0)))
    return png


def audit(fig, verbose=True):
    """
    程序自检（确定性项）：缺字方框、文字被裁、刻度重叠。
    返回 issues 列表；打印摘要。**这是自检闭环的第 2 层**，第 3 层是用
    Read 工具读 PNG 对照 visual_review.md 的 8 项清单。
    """
    issues = []
    # 缺字是 matplotlib 的 UserWarning（"Glyph NNNN missing from font(s)..."），
    # 字符串里查不到，只能从 warning 抓 —— 这是「缺字方框」唯一的确定性信号。
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter('always')
        fig.canvas.draw()
        for w in wlist:
            msg = str(w.message)
            if 'missing from font' in msg:
                issues.append(('FAIL', 'glyph', msg[:110]))
    r = fig.canvas.get_renderer()
    figbb = fig.bbox

    # 1) 文字越界 / 缺字
    for ax in fig.get_axes():
        texts = ([ax.title, ax.xaxis.label, ax.yaxis.label]
                 + ax.get_xticklabels() + ax.get_yticklabels()
                 + list(ax.texts)
                 + (ax.get_legend().get_texts() if ax.get_legend() else []))
        for t in texts:
            s = t.get_text()
            if not s or not s.strip():
                continue
            if '\ufffd' in s or '□' in s:
                issues.append(('FAIL', 'glyph', f'缺字/方框: {s[:24]!r}'))
            try:
                bb = t.get_window_extent(renderer=r)
            except Exception:
                continue
            pad = 2
            if (bb.x0 < figbb.x0 - pad or bb.x1 > figbb.x1 + pad
                    or bb.y0 < figbb.y0 - pad or bb.y1 > figbb.y1 + pad):
                issues.append(('WARN', 'clip', f'文字出界: {s[:24]!r}'))

    # 1b) **图级文字（style.note 的脚注）单独查横向溢出 —— 判 FAIL 而非 WARN。**
    # 为什么必须单列：原 audit 只遍历 fig.get_axes()，而 style.note 用的是 fig.text()，
    # 属于 fig.texts，**从来没被检查过**。fig.text 不自动换行，一条长脚注会直接冲出
    # 6.30 in（=160 mm 正文栏宽），再被 bbox_inches='tight' 吃进去，产出的 PNG/PDF
    # 就宽于 A4 正文栏 —— 排版时才发现，且属于「图表尺寸契约」被破坏，不是小瑕疵。
    # （纵向溢出不算问题：脚注本来就画在坐标轴下方，tight 会自动把画布往下扩。）
    for t in fig.texts:
        s = t.get_text()
        if not s or not s.strip():
            continue
        if '\ufffd' in s or '□' in s:
            issues.append(('FAIL', 'glyph', f'脚注缺字: {s[:24]!r}'))
        try:
            bb = t.get_window_extent(renderer=r)
        except Exception:
            continue
        over = bb.x1 - (figbb.x1 - 2)
        if over > 0:
            issues.append(('FAIL', 'note',
                           '脚注横向溢出 %.0f pt（图宽 %.0f pt），最长行前 30 字: %r'
                           % (over, figbb.x1, s.split('\n')[0][:30])))

    # 2) 刻度标签相互重叠
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            labels = [t for t in axis.get_ticklabels() if t.get_text().strip()]
            bbs = []
            for t in labels:
                try:
                    bbs.append((t.get_text(), t.get_window_extent(renderer=r)))
                except Exception:
                    pass
            for i in range(len(bbs) - 1):
                a, b = bbs[i][1], bbs[i + 1][1]
                if a.overlaps(b):
                    ov = min(a.x1, b.x1) - max(a.x0, b.x0)
                    ov2 = min(a.y1, b.y1) - max(a.y0, b.y0)
                    if ov > 1.0 and ov2 > 1.0:
                        issues.append(('WARN', 'tick',
                                       f'刻度重叠: {bbs[i][0]!r} / {bbs[i+1][0]!r}'))
                        break

    # 3) 图例框压住数据点（用户 2026-09-12：「不要让图例和图像重合」）
    issues.extend(_legend_hits(fig, r))

    if verbose:
        fails = [i for i in issues if i[0] == 'FAIL']
        warns = [i for i in issues if i[0] == 'WARN']
        print(f'[audit] {len(fails)} FAIL / {len(warns)} WARN')
        for lv, kind, msg in issues[:20]:
            print(f'   {lv} [{kind}] {msg.encode("ascii", "replace").decode()}')
    return issues


def _data_pts(ax):
    """收集轴上所有"会被图例遮住的东西"的显示坐标。

    ⚠️ 2026-09-12 扩容（用户点名"别让图例和图像重合"时暴露的盲区）：
    原版只走 `ax.get_lines()`，于是 **scatter 画的散点（PathCollection）和
    bar 画的柱子（Rectangle）全都不算数** —— `OPT_pareto` 的六个系列全是
    `ax.scatter`，图例框明明压住了左上角两三个点，audit 却报 0，属于
    "扫描器看不见的东西就等于不存在"。三路都收：
      · Line2D：数据顶点（折线/`ls='none'` 的标记点）
      · PathCollection：`get_offsets()`（scatter）
      · Rectangle（柱）：顶边两角 + 顶边中点 —— 柱图上真正会被盖住的是
        柱顶和印在柱顶上的数字，柱底与 0 轴重合没必要数。
    """
    def _name(art, kind):
        lab = str(art.get_label() or '')
        # matplotlib 的"未署名"约定：plot/scatter 给 '_childN'，bar 给 '_nolegend_'。
        # **不能因为没署名就不数** —— 这些往往正是最要紧的原始数据点
        # （`OPT_pareto` 的三个家族系列就是无 label 的 scatter，图例恰好压住它们）。
        return lab if lab and not lab.startswith('_') else '（未署名%s）' % kind

    pts = []
    for ln in ax.get_lines():
        xy = ln.get_xydata()
        if xy is None or len(xy) == 0:
            continue
        arr = np.ma.asarray(xy, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            continue
        m = ~np.ma.getmaskarray(arr[:, :2]).any(axis=1)
        if m.any():
            pts.append((_name(ln, '折线'), arr[m][:, :2].data))
    for col in ax.collections:
        try:
            off = col.get_offsets()
        except Exception:
            continue
        if off is None or len(off) == 0:
            continue
        arr = np.ma.asarray(off, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            continue
        m = ~np.ma.getmaskarray(arr[:, :2]).any(axis=1)
        if m.any():
            pts.append((_name(col, '散点'), arr[m][:, :2].data))
    for pt in ax.patches:
        # 只收 Rectangle（bar 与高亮框）；axvspan 产生的 Polygon 没有 get_x，
        # 会在下面抛异常被跳过 —— 背景色块本来也不该算"被遮住的数据"。
        try:
            x, y = pt.get_x(), pt.get_y()
            w, h = pt.get_width(), pt.get_height()
        except Exception:
            continue
        pts.append((_name(pt, '柱'),
                    np.array([[x, y + h], [x + w / 2.0, y + h], [x + w, y + h]])))
    # 第四路：**文字注记**。2026-09-12 第二轮反馈暴露的盲区 —— `OPT2_grid` 面板 (b)
    # 的哑光金注记末尾 "9.05 K" 被图例框吃成 "0.05 K"，而当时扫描器只收折线/散点/柱子，
    # 文字根本不在视野里，audit 报 0 WARN。用户要的是"图例别和**图像**重合"，注记就是
    # 图像的一部分。取 `get_window_extent` 的四个角（含 annotate 的文本框）转回数据坐标。
    try:
        rnd = ax.figure.canvas.get_renderer()
    except Exception:
        rnd = None
    if rnd is not None:
        inv = ax.transData.inverted()
        for tx in ax.texts:
            if not str(tx.get_text()).strip():
                continue
            try:
                bb = tx.get_window_extent(renderer=rnd)
                txt = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
            except Exception:
                continue
            pts.append(('文字「%s」' % str(tx.get_text()).split('\n')[0][:12], txt))
    return pts


def _legend_hits(fig, renderer, minpts=3):
    """图例框压住的**数据顶点**数；>= minpts 报 WARN。

    为什么不比 artist 的 bbox：一条曲线的 bbox 覆盖整幅坐标区，与图例框永远相交，
    比出来全是假阳性。读者真正要看的量是**顶点**（数据点 / 标记），所以只数落在
    图例矩形内的顶点。阈值取 3：偶尔穿过一个端点标记不算问题，压住一小簇就是遮挡。
    """
    out = []
    for k, ax in enumerate(fig.get_axes()):
        leg = ax.get_legend()
        if leg is None:
            continue
        try:
            lb = leg.get_window_extent(renderer=renderer)
        except Exception:
            continue
        n = 0
        worst = ''
        for lab, xy in _data_pts(ax):
            try:
                pts = ax.transData.transform(xy)
            except Exception:
                continue
            c = int(np.sum((pts[:, 0] >= lb.x0) & (pts[:, 0] <= lb.x1)
                           & (pts[:, 1] >= lb.y0) & (pts[:, 1] <= lb.y1)))
            if c > n:
                worst = lab
            n += c
        if n >= minpts:
            # 把图例框在**轴坐标**下的位置一起打出来：改 loc / bbox_to_anchor 时
            # 直接对着这个矩形挑空白区，不必靠肉眼看缩略图猜。
            try:
                inv = ax.transAxes.inverted()
                ax0, ay0 = inv.transform((lb.x0, lb.y0))
                ax1, ay1 = inv.transform((lb.x1, lb.y1))
                pos = '%.2f,%.2f→%.2f,%.2f' % (ax0, ay0, ax1, ay1)
            except Exception:
                pos = '?'
            out.append(('WARN', 'legend',
                        '图例框压住 %d 个数据顶点（axes#%d；框[轴坐标] %s；主犯 %s）'
                        % (n, k, pos, worst or '-')))
        # 3b) **文字注记单独按矩形求交 —— 不看顶点。**
        # 为什么必须单列：`_data_pts` 把一段文字折算成 2 个角点（`get_window_extent`
        # 的 (x0,y0)、(x1,y1)），落在框内**最多计 2**，永远够不到 minpts=3 的阈值 ——
        # 于是一整行结论数字可以被图例吃掉大半而 audit 报 0。文字与曲线不同：曲线
        # 偶尔穿过一个端点标记无伤大雅，文字是不可分割的一个对象，压住就该报。
        # 判据用**重叠面积**而非"有交集"：图例框与文字的 bbox 差 0.5 pt 擦边不该报警。
        # 取 max(6 pt², 文字自身面积的 12%)：小字（6–7 pt，单行约 200 pt²）走面积比，
        # 大字走绝对量，两个尺度都不至于漏报或误报。
        for tx in ax.texts:
            s_tx = str(tx.get_text())
            if not s_tx.strip() or not tx.get_visible():
                continue
            try:
                tb = tx.get_window_extent(renderer=renderer)
            except Exception:
                continue
            ox = min(lb.x1, tb.x1) - max(lb.x0, tb.x0)
            oy = min(lb.y1, tb.y1) - max(lb.y0, tb.y0)
            # ⚠️ 必须先各自判正再相乘：两个方向都分离时 ox、oy 同为负数，乘积反而
            #    是个大正数 —— 自检时 B 组（文字稳稳在图外）就被误报成 18624 pt²。
            if ox <= 0 or oy <= 0:
                continue
            ov = ox * oy
            if ov > max(6.0, 0.12 * tb.width * tb.height):
                # 框与文字的**轴坐标**都打出来：调 loc/bbox_to_anchor 时要直接对着
                # 这两个矩形挑空白，否则只能反复跑脚本猜（本轮 fig10 就迭代了两次）。
                try:
                    inv = ax.transAxes.inverted()
                    q0 = inv.transform((lb.x0, lb.y0))
                    q1 = inv.transform((lb.x1, lb.y1))
                    t0 = inv.transform((tb.x0, tb.y0))
                    t1 = inv.transform((tb.x1, tb.y1))
                    pos = ('框 %.2f,%.2f→%.2f,%.2f / 文字 %.2f,%.2f→%.2f,%.2f'
                           % (q0[0], q0[1], q1[0], q1[1],
                              t0[0], t0[1], t1[0], t1[1]))
                except Exception:
                    pos = '?'
                out.append(('WARN', 'legend',
                            '图例框压住文字注记 %.0f pt²（axes#%d；%s；文字 %r）'
                            % (ov, k, pos, s_tx.split('\n')[0][:20])))
    return out


def report(fig, stem=None, verbose=True):
    """audit + （可选）存一张预览 PNG 供 Read 读图自检。"""
    if stem:
        os.makedirs(FIGS, exist_ok=True)
        fig.savefig(os.path.join(FIGS, '_preview_' + stem + '.png'), dpi=150)
    return audit(fig, verbose=verbose)


if __name__ == '__main__':
    use()
    print('PALETTE =', PALETTE)
    print('ramp temp n=5 ->', ramp('temp', 5))
    print('hl latent     ->', hl('latent'))
    for i in range(8):
        print('  C(%d) = %s' % (i, C(i)))
