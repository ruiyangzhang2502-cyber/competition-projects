"""code/contour.py —— 场分布云图（横截面 / r–t / 三维剖切）
====================================================================
补上图表体系里**唯一缺失的一类图**：空间云图。此前所有图都是 1D 径向剖面线
（`P3_C`/`P4_C`）或时间序列，没有一张能一眼看出「水分从表面向中心推进」的场图。

数据源与交付表**同源**：`results/G0.npz` 的生产快照（问题2/3 每 1 s、问题4 每 60 s，
径向 21 个材料节点 = 201 节点网格的 `r[::10]`）。**不重解**，只做可视化。

三张图（命名沿用领域标准叫法，见 `reports/论文提纲.md` 图表总表）
- `FIELD_xsec`  二维横截面等值云图（上排问题3 / 下排问题4，含收缩）
- `FIELD_rt`    半径–时间云图（含水率场的完整时空演化）
- `FIELD_3d`    三维域剖切云图（过轴剖切面 + 外柱面 + 顶盖）

三条不可违反的约定
1. **色标用 `turbo` 多色相**（用户 2026-09-12 指定「云图要彩色的」；见下方 `CMAP`
   处注释 —— 这条例外地**覆盖**了「同色相饱和度渐变」的通用约定，该约定是给折线用的）。
2. **干燥前沿 C=0.15 用高饱和洋红描线**（`style.hl('latent')`），即"观测到的关键点"
   用洋红、其余用低饱和 —— 「饱和度对比」技法。
3. **轴向均匀是模型事实**（1D 径向），三维图里的 z 方向被压缩显示，必须在图注里写明；
   不得让读者以为我们算了 2D/3D 温度场。同理，本文**没有用 COMSOL**，
   求解器是自写的顶点中心有限体积法（`herb.py`），论文不得写成"有限元/COMSOL 仿真"。
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import style

# 本模块三张云图**按论文版心宽出图**（见下方 `W_IN`），故用 'paper' 预设：
# 它只决定那些没显式给字号的元素（如 `style.mark` 的标注），显式字号见各函数。
style.use(size='paper')

ROOT = style.ROOT
NPZ = os.path.join(ROOT, 'results', 'G0.npz')
C0 = 2.55           # 初始干基含水率（附录2/3/4 一致）
C_FRONT = 0.15      # 烘干判据：各处 C < 0.15
VMIN = 0.05         # 色标下限（观测最低 0.0525，留一点余量）
VMAX = C0
# ⚠️ **必须用对数色标**：C 全程跨 2.55 → 0.05（约 1.7 个数量级），线性色标把
#    t≳24 h 的整个场压进最白的 0–0.3 区间，径向梯度**在视觉上消失**（实测 t=24 h
#    的三维剖切体是一片均匀灰白）。对数下 0.15 判据线附近才有分辨率，而那里正是
#    结论所在。色标见下方 `CMAP`（多色相 `turbo`），不再用同色相渐变。
NORM = LogNorm(vmin=VMIN, vmax=VMAX)
CB_TICKS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
# 色标（**用户 2026-09-12 明确指定**：云图要"彩色的"）。
# ⚠️ 这一条**覆盖**了 `feedback_figure_style.md` 里"热力图用同色相饱和度渐变、不用
#    jet/rainbow"的通用约定 —— 该约定是给**折线/多系列**用的（避免 8 色退化成彩虹噪声）；
#    云图只有**一个**标量场，多色相不会造成"归属混淆"，反而让干燥前沿两侧对比更强，
#    也更贴近参考件里 COMSOL 风格的红(高含水)-蓝(低含水)。
#
# ⚠️⚠️ **turbo 必须截断使用，不能整段拿来用**（2026-09-12 用户报"深红几乎全变黑"后修）。
#    实测 turbo 的相对亮度**在两端塌陷、中间最高**，并非单调（这条曾写错）：
#        t=0.0 #30123B Y=0.108 | 0.1 #4458CB 0.364 | 0.5 #A4FC3B 0.862
#        t=0.8 #EF5A11 Y=0.459 | 0.9 #C32402 0.266 | 1.0 #7A0402 **Y=0.114**
#    C0 = 2.55 恰是 vmax → 映射到 t=1.0 = #7A0402，亮度只比纯黑高一点：t=0 的整块
#    试样、以及各时刻的高含水核心区全部糊成"黑饼"，缩到论文版心（圆盘仅约 1 in）
#    后更甚。截断到 [_T0, _T1] 后全图**最低亮度 Y≈0.33**，两端都看得清，而多色相
#    （蓝→青→绿→黄→橙→红）的味道完全保留。
#    注意这只治"看着像黑的"，**不是 PDF 编码问题**：PNG、图形 PDF、论文 PDF 三处
#    实测同为 (122,4,2)，是色标本身的设计缺陷。
_T0, _T1 = 0.10, 0.86
CMAP = LinearSegmentedColormap.from_list(
    'turbo_trunc', plt.get_cmap('turbo')(np.linspace(_T0, _T1, 256)))
# 仍不用原版 `jet`：它在青/黄段有**感知假拐点**（人眼会看出并不存在的等值带），
# 且两端同样塌到近黑。`turbo` 截断后才是 jet 的正确替代品。
FRONT_C = style.hl('latent')        # 高饱和洋红 = 关键点（干燥前沿）
L_CM = 25.0         # 药材长度 25 cm（**只用于三维示意**，不进任何公式/结果表）

# --------------------------------------------------------------------------
# 出图尺寸：**按论文版心直接出图，插进正文不再二次缩放**
# --------------------------------------------------------------------------
# 正文栏宽 6.30 in（A4，160 mm）。`savefig.bbox='tight'` 会在紧包围盒外各加
# 0.1 in 的 pad（`savefig.pad_inches` 默认值），故画布须留出这 0.2 in；再留
# 一点余量，画布宽取 6.05 in，成品落在 6.1–6.2 in，稳在契约内。
# 契约本身由 `style.save()` 逐张自检 + `check_widths.py` 离线全量复核。
W_IN = 6.05
# 缩到版心后图内字号即最终字号（不再被论文二次缩小），故整体比 13 in 横版时
# 略增 0.5 pt；脚注同步从 5.8 增到 6.4（见 `style.note` 的 `size` 参数）。
NOTE_FS = 6.4


def cb_ticks(cb):
    """对数色标只标 0.05/0.1/0.2/0.5/1/2 这几个十进制整齐值。"""
    cb.set_ticks(CB_TICKS)
    cb.set_ticklabels(['0.05', '0.1', '0.2', '0.5', '1', '2'])
    cb.ax.tick_params(labelsize=8.0)


# --------------------------------------------------------------------------
def load():
    g = np.load(NPZ)
    r_cm = np.asarray(g['r'], float) * 100.0            # m → cm
    step = int(g['step'])
    rn = r_cm[::step]                                   # 21 个快照节点
    assert len(rn) == g['C23'].shape[1], (len(rn), g['C23'].shape)
    R0 = float(r_cm[-1])
    assert abs(R0 - 2.0) < 1e-9, R0
    out = dict(
        rn=rn, R0=R0,
        t3=np.asarray(g['ts23'], float), C3=np.asarray(g['C23'], float),
        t4=np.asarray(g['ts4'], float), C4=np.asarray(g['C4'], float),
        td3=float(g['t_dry3']), td4=float(g['t_dry4']),
    )
    return out


def lam_of_t(d):
    """问题4 的收缩比 λ(t) = R(t)/R₀（附件2 实测半径，PCHIP）。

    ⚠️ 单位陷阱：`herb.radius_function()` 返回**米**，而本模块的 `d['R0']` 是**厘米**
    （由 `r*100` 得到）。直接相除会得到 λ≈0.01，把问题4 的圆盘缩成一个点。
    这里先统一到米再算比值，返回的 λ 是无量纲量。
    """
    import herb
    Rf, t_end, _ = herb.radius_function()
    R0_m = d['R0'] / 100.0
    return lambda tt: Rf(np.minimum(np.asarray(tt, float), t_end)) / R0_m


def profile_at(t_s, ts, C, rn):
    """取 t 时刻的 21 节点径向剖面（最近邻；快照本身就是我们要的口径）。"""
    i = int(np.argmin(np.abs(ts - t_s)))
    return C[i], float(ts[i])


def _ipol(rn, c):
    return PchipInterpolator(rn, c, extrapolate=False)


# --------------------------------------------------------------------------
# A. 二维横截面等值云图
# --------------------------------------------------------------------------
def disk(ax, rn, c, R_cm, t_lab, show_front=True, lam=1.0):
    """把 21 节点径向剖面画成圆形横截面。

    ⚠️ **问题4 的坐标换算（易错）**：`C4` 记录在**材料坐标** $r_0\\in[0,2]$ cm 上，
    而圆盘的物理半径是 $\\lambda R_0$。物理点 $\\rho$ 对应材料坐标 $r_0=\\rho/\\lambda$。
    若直接把剖面按 $\\rho$ 铺开（$\\lambda$ 当 1），画出来的只是剖面的**内段**，
    判据前沿会凭空消失（实测：$t$=24 h 的面板本该有 $C$=0.15 环，却整片无色）。
    """
    n = 261
    x = np.linspace(-R_cm, R_cm, n)
    X, Y = np.meshgrid(x, x)
    rho = np.hypot(X, Y)
    r_mat = rho / lam                       # 物理半径 → 材料坐标
    Z = _ipol(rn, c)(np.clip(r_mat, rn[0], rn[-1]))
    Zm = np.ma.masked_where(rho > R_cm, Z)
    # ⚠️ masked 数组走 imshow 才能保证圆边外的 NaN 不被插值污染成 0；
    #    pcolormesh+gouraud 会在边界处把 NaN 当 0 参与加权，边缘出现假低值环。
    ax.imshow(Zm, extent=[-R_cm, R_cm, -R_cm, R_cm], origin='lower',
              cmap=CMAP, norm=NORM, interpolation='bilinear', zorder=1)
    if show_front and np.nanmin(Z) < C_FRONT:
        ax.contour(X, Y, np.ma.masked_invalid(Z), levels=[C_FRONT],
                   colors=[FRONT_C], linewidths=1.2, zorder=4)
    if show_front:
        # 干燥前沿收缩到轴心时（$t_{dry}$ 那一格）2D 等值线退化成一点、画不出来，
        # 该格会看着像"还没达标"。与 slice3d 同一处理：改画一个洋红点。
        r_f = float(np.interp(C_FRONT, c[::-1], rn[::-1])) * lam
        if float(np.min(c)) < C_FRONT and r_f < 0.02 * R_cm:
            ax.plot([0.0], [0.0], marker='o', ms=3.6, mew=0, ls='none',
                    color=FRONT_C, zorder=6)
    ax.add_patch(Circle((0, 0), R_cm, fill=False, ec='#4d4d4d', lw=0.8, zorder=5))
    ax.set_aspect('equal')
    ax.set_xlim(-2.15, 2.15)
    ax.set_ylim(-2.15, 2.15)
    ax.axis('off')
    ax.set_title(t_lab, fontsize=8.5, pad=2.0)


def fig_xsec(d):
    hrs = [0.0, 6.0, 24.0, 48.0]
    lam = lam_of_t(d)
    # 2×5 圆盘按版心宽出图：每格约 1.1 in，圆盘直径约 1.0 in（插进正文的原尺寸）。
    fig, axs = plt.subplots(2, 5, figsize=(W_IN, 3.15))
    mappable = None
    for row, (tag, ts, C, td) in enumerate([
            ('问题3（无收缩）', d['t3'], d['C3'], d['td3']),
            ('问题4（含收缩）', d['t4'], d['C4'], d['td4'])]):
        for col, t_h in enumerate(hrs + [td / 3600.0]):
            ax = axs[row, col]
            c, t_hit = profile_at(t_h * 3600.0, ts, C, d['rn'])
            last = (col == 4)
            # λ 取**标称时刻** t_h 而非快照时刻 t_hit：快照从 t=1 s（问题3）/60 s
            # （问题4）起录，用 t_hit 会把 t=0 那格的半径印成 1.99 cm，与正文
            # 「由 2.000 cm 收缩」对不上（λ(0)=1 才是几何初值）。
            lm = 1.0 if row == 0 else float(lam(t_h * 3600.0))
            R = lm * d['R0']
            # 末列标题写成 $t_{dry}$：格宽只有 1.1 in，'$t=t_{dry}$=50.82 h'
            # 会顶破格宽并盖到邻格，故省去等号前那个 $t$（图注已写明是烘干结束时刻）。
            lab = ('$t_{dry}$=%.2f h' % (t_hit / 3600.0) if last
                   else '$t$=%.0f h' % (t_hit / 3600.0))
            if row == 1:
                lab += '\n$R$=%.2f cm' % R
            disk(ax, d['rn'], c, R, lab, lam=lm)
            mappable = ax.images[0]
    cb = fig.colorbar(mappable, ax=axs.ravel().tolist(), fraction=0.020, pad=0.012)
    cb.set_label('干基含水率 $C$ (kg/kg，对数色标)', fontsize=8.5, labelpad=6)
    cb_ticks(cb)
    # 脚注每行都必须**真的** \n 断行：fig.text 不自动换行，长行会把成品拉宽。
    style.note(fig, '色标 0.05→2.55 kg/kg（对数）；洋红线 = 干燥前沿 $C$=0.15（判据），水分由表及里推进。\n'
                    '数据：results/G0.npz 生产快照（N=200，Δr=0.01 cm）；问题4 圆盘半径按附件2 实测 $R(t)$ 收缩，\n'
                    '标题内 $R$ 为该时刻外表半径。本图为轴对称一维径向场的横截面呈现，非二维求解。',
               size=NOTE_FS)
    return fig


# --------------------------------------------------------------------------
# B. 半径–时间云图
# --------------------------------------------------------------------------
def rt_panel(ax, ts, C, rn, td, R0, lam=None, tmax=None):
    sel = np.unique(np.linspace(0, len(ts) - 1, 700).astype(int))
    T = ts[sel] / 3600.0
    # 把 21 节点剖面先重采样到细径向网格再画：表面处 C 在 0.1 cm 内掉一个数量级，
    # 数据分辨率（0.1 cm）远低于渲染分辨率时，Gouraud 会在陡梯度带出现可见的
    # 竖条纹理（缩略图上尤其明显，易被读成"分层结构"）。重采样后色带连续。
    # 2026-09-12 实测：1:1 放大后原图右缘本已平滑，此步属**廉价保险**，非纠错。
    rf = np.linspace(rn[0], rn[-1], 181)
    F = np.array([_ipol(rn, C[i])(rf) for i in sel], float)
    if lam is None:
        X = np.tile(rf, (len(sel), 1))
    else:
        X = lam(ts[sel])[:, None] * rf[None, :]
    # ⚠️ contour 要求 x/y 与 z 同为 2D：T 必须也铺成网格，否则
    #    "Number of dimensions of x (2) and y (1) do not match"。
    TT = np.tile(T[:, None], (1, F.shape[1]))
    pcm = ax.pcolormesh(X, TT, F, cmap=CMAP, norm=NORM,
                        shading='gouraud', rasterized=True)
    # 干燥前沿等高线
    ax.contour(X, TT, F, levels=[C_FRONT], colors=[FRONT_C], linewidths=1.3)
    if lam is not None:
        tt = np.linspace(ts[0], ts[-1], 400)
        ax.plot(lam(tt) * R0, tt / 3600.0, color='#1a1a1a', lw=1.0, ls='--',
                label='收缩后外表半径 $R(t)$')
        # 图例放**右上**：λ(t) 曲线从左上方一路降到右下方，是一条对角线；左上/右下
        # 两个常规位置都恰好压在曲线起点/终点上（audit 报过"压住 21 个顶点"）。
        # 右上（r≈1.4–2.0, t≈53–60 h）落在**顶部空白带**内：问题4 的数据只到
        # 50.82 h，那条带子里一个色块顶点都没有（见 `rt_panel` 的 ylim 余量）。
        # $t_{dry}$ 标注改到左上（见 `fig_rt`），与图例在同一带子里左右分开。
        ax.legend(loc='upper right', fontsize=8.0)
    ymax = (tmax or ts[-1]) / 3600.0
    ax.set_xlim(0, 2.05)
    # 顶部留 16% 余量：那条带子里既没有色块、也没有曲线，$t_{dry}$ 标注（左上）
    # 与图例（右上）才能上下错开而不相交。没有余量时标注会压在干燥前沿曲线上，
    # 余量不足（9%）时又与图例框相交 —— 两者都已被 audit 报过。
    ax.set_ylim(0, ymax * 1.16)
    # 显式给刻度：MaxNLocator 会在视野外多算一个 70 的刻度，audit 把它记成
    # 「文字出界」（该刻度根本不画，属误报），显式设定即可一并消掉。
    ax.set_yticks(np.arange(0.0, ymax * 1.16, 10.0))
    ax.set_xlabel('半径 $r$ (cm)', fontsize=9.5)
    ax.set_ylabel('时间 $t$ (h)', fontsize=9.5)
    return pcm


def fig_rt(d):
    # 两格并排，各约 2.7 in 宽；标题必须短到能进格宽（长标题会把成品拉宽）。
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.80))
    lam = lam_of_t(d)
    p0 = rt_panel(axs[0], d['t3'], d['C3'], d['rn'], d['td3'], d['R0'],
                  tmax=d['td3'])
    p1 = rt_panel(axs[1], d['t4'], d['C4'], d['rn'], d['td4'], d['R0'],
                  lam=lam, tmax=d['td3'])
    axs[0].set_title('(a) 问题3：无收缩', fontsize=9.5)
    # ---- 陪跑期标注（仅面板 a）---------------------------------------------
    # 正文 §7.2 的核心批评是"表面早已达标、中心还在走"，用一个周期把这句话画出来：
    # 横线 = 表面降到 C=0.15 的时刻，阴影带 = 其后到 t_dry 的"陪跑期"。
    # ⚠️ 时刻必须走 `style.prod_cross()`（生产口径，直接读 G0.npz）——`criteria.py`
    #    的曲线跑在廉价网格 N=20 上，其表面穿越点 12.57 h 与生产值 12.54 h 差 0.2%，
    #    而这里的 t_dry 是生产的 57.1719 h：跨口径相减会得到一个假的"陪跑时长"。
    # 阴影带 zorder 压在色场**之上**（色场默认 zorder≈1）：alpha 0.10 的灰既标出
    #   区间、又整体提亮一档，反衬文字；若压在其下则完全看不见。
    # 文字落在色场内部的深红区上，深色字必须描白边（halo）才读得出。
    t_surf = style.prod_cross()[0]          # P3 表面首次 < 0.15 /h（生产口径）
    t_cen = d['td3'] / 3600.0
    ax = axs[0]
    ax.axhspan(t_surf, t_cen, color='#8c8c8c', alpha=0.15, lw=0, zorder=1.55)
    ax.axhline(t_surf, color='#3f3f3f', lw=1.1, ls='-.', zorder=6)
    ax.text(0.05, t_surf + 1.5,
            '表面 %.2f h 达标\n此后陪跑 %.2f h（%.1f%%）'
            % (t_surf, t_cen - t_surf, 100.0 * (t_cen - t_surf) / t_cen),
            fontsize=7.5, color='#111111', va='bottom', ha='left', zorder=7,
            linespacing=1.25,
            path_effects=[pe.withStroke(linewidth=2.4, foreground='white',
                                        alpha=0.9)])
    # 「空白区 = 已收缩掉的体积」移到图注与脚注（格宽放不下这么长的标题）。
    axs[1].set_title('(b) 问题4：含收缩', fontsize=9.5)
    # 标注一律引到标记点**正上方**的空白带（见 `rt_panel` 的 ylim 余量）：
    # 点右侧在 (a) 是彩色场、(b) 是收缩后仍在的场，都会压住色块。
    style.mark(axs[0], 0.0, d['td3'] / 3600.0, '$t_{dry}$=%.2f h' % (d['td3'] / 3600.0),
               'latent', xytext=(10, 8))
    style.mark(axs[1], 0.0, d['td4'] / 3600.0, '$t_{dry}$=%.2f h' % (d['td4'] / 3600.0),
               'latent', xytext=(10, 8))
    for ax, p in zip(axs, (p0, p1)):
        cb = fig.colorbar(p, ax=ax, fraction=0.034, pad=0.02)
        cb.set_label('$C$ (kg/kg，对数)', fontsize=8.5)
        cb_ticks(cb)
    style.note(fig, '同一对数色标（0.05→2.55 kg/kg）；洋红线 = $C$=0.15 干燥前沿。\n'
                    '(a) 点划线为表面达标时刻，其上方灰带 = 表面达标后中心仍在脱湿的「陪跑期」。\n'
                    '问题4 横轴为物理半径，随 $R(t)$ 由 2.00 cm 收缩到 1.20 cm，'
                    '右侧空白即已收缩掉的体积。',
               size=NOTE_FS)
    return fig


# --------------------------------------------------------------------------
# C. 三维域剖切云图
# --------------------------------------------------------------------------
ELEV3D, AZIM3D = 20.0, 48.0


def _quad_grid(Pg, Vg):
    """把参数网格 (m,n,3) + 标量 (m,n) 拆成四边形面片 (N,4,3) 与面值 (N,)。"""
    quads = np.stack([Pg[:-1, :-1], Pg[:-1, 1:], Pg[1:, 1:], Pg[1:, :-1]],
                     axis=2).reshape(-1, 4, 3)
    return quads, Vg[:-1, :-1].ravel()


EDGE_C = '#6e6e6e'      # 棱线用**中性灰**：深色柱面、亮色剖面、白纸底三处都看得见


def _rims(ax, R_cm):
    """画 3/4 圆柱的**可见棱线**。纯色面片不画棱线就读不出立体（用户 2026-09-12 要求）。

    只画真正看得见的棱，看不见的一律不画 —— 因为实体是一个整体集合、只排一次序，
    棱线统一压在它上面，画了就一定是"浮在表面"的透视错误：
      · 顶盖外缘：**整条** 3/4 弧都可见（它是全图最高的一条边，没有东西挡它）；
      · 底面外缘：只有**朝向相机的那半圈**可见，远侧半圈被实体自己挡住；
        可见区间即 $\\theta-\\mathrm{azim}\\in(-90°,90°)$ 与 $[90°,360°]$ 的交；
      · 两条切棱 $(0,R,z)$、$(R,0,z)$ + 轴心折棱 $(0,0,z)$：剖切边界，全可见；
      · 两条外柱面**侧影**竖线（$\\theta=\\mathrm{azim}\\pm90°$）：给圆柱以"圆"的轮廓；
      · 顶盖上两条径向边：剖切口那个 V 形口。
      底面那两条径向边在底盖上、朝向下方，不可见 —— 不画。
    """
    a = np.deg2rad(AZIM3D)
    zz = np.array([0.0, L_CM])
    thin, thick = 0.8, 1.15          # 侧影/外缘重一点，内部折棱轻一点

    def line(x, y, z, lw):
        ax.plot(x, y, z, color=EDGE_C, lw=lw, zorder=11,
                solid_capstyle='round')

    e = np.linspace(np.pi / 2.0, 2.0 * np.pi, 260)
    line(R_cm * np.cos(e), R_cm * np.sin(e), np.full_like(e, L_CM), thick)

    for lo, hi in ((np.pi / 2.0, a + np.pi / 2.0),
                   (a + 3.0 * np.pi / 2.0, 2.0 * np.pi)):
        t2 = np.linspace(lo, hi, 120)
        line(R_cm * np.cos(t2), R_cm * np.sin(t2), np.zeros_like(t2), thick)

    line([0, 0], [R_cm, R_cm], zz, thick)
    line([R_cm, R_cm], [0, 0], zz, thick)
    line([0, 0], [0, 0], zz, thin)
    for t in (a + np.pi / 2.0, a + 3.0 * np.pi / 2.0):
        line([R_cm * np.cos(t)] * 2, [R_cm * np.sin(t)] * 2, zz, thin)

    qq = np.linspace(0.0, R_cm, 60)
    line(np.zeros_like(qq), qq, np.full_like(qq, L_CM), thin)
    line(qq, np.zeros_like(qq), np.full_like(qq, L_CM), thin)


def slice3d(ax, rn, c, R_cm, t_lab, lam=1.0):
    """标准「切去一个象限」的剖切体（θ∈[90°,360°]），露三个面。

    ⚠️ 不能只"切一半"（θ∈[0,π]）：此时外柱面与过轴剖切面**同色**（柱面颜色是
    $C(R)$，t=0 时全场都是 2.55），渲染出来是一块没有形状线索的平板，读者认不出
    这是圆柱。切掉一个象限后，两个**互相垂直的平面**同时外露、且颜色是径向分布，
    加上余下的圆弧柱面，形体与梯度一眼可辨。

    ⚠️⚠️ **必须把四个构件合成一个 `Poly3DCollection` 并按真实投影深度排序**，
    不能分成 4 个 `plot_surface`。原因：matplotlib 的画家算法是**按 artist 整体**
    排一次的（每个 `plot_surface` 只有一个代表深度），于是外柱面那一大块会整体
    盖住与之相交的径向剖切面 —— 实测剖切面只剩下底部一小片，圆柱左侧看起来像
    被一块平板糊住、底部还多出一道月牙形亮边（用户 2026-09-12 报的就是这个）。
    合成单集合后逐面片排序才正确。

    ⚠️ `shade=False`：颜色本身就是数据，叠加光照只会把背光侧压暗、误导读数。
    **代价是纯色面片没有明暗，形体的立体感全靠棱线** —— 见 `_rims`（用户
    2026-09-12 追加要求「把边框强调一下，不然立体感看不出来」）。
    """
    # 相机 / 坐标范围 / 投影类型必须**先**定好：深度排序要用真实的投影矩阵。
    ax.view_init(elev=ELEV3D, azim=AZIM3D)
    ax.set_xlim(-R_cm, R_cm)
    ax.set_ylim(-R_cm, R_cm)
    ax.set_zlim(0, L_CM)
    ax.set_box_aspect((1.0, 1.0, 1.5))
    try:
        ax.set_proj_type('ortho')
    except Exception:
        pass
    Mp = ax.get_proj()

    # 同 disk()：物理半径 ÷ λ 才是材料坐标（问题4 的剖面记录在材料坐标上）
    _raw = _ipol(rn, c)
    f = lambda q: _raw(np.clip(np.asarray(q, float) / lam, rn[0], rn[-1]))

    nth, nz, nq = 120, 48, 44
    th = np.linspace(np.pi / 2.0, 2.0 * np.pi, nth)      # 余下的 3/4 圆弧
    zs = np.linspace(0.0, L_CM, nz)
    q = np.linspace(0.0, R_cm, nq)
    TH, Z2 = np.meshgrid(th, zs)
    Q, Z = np.meshgrid(q, zs)
    RR, TT = np.meshgrid(q, th)

    parts = [
        # (1) 外圆柱面（3/4 弧），颜色恒为 C(R)
        (np.stack([R_cm * np.cos(TH), R_cm * np.sin(TH), Z2], -1),
         np.full_like(TH, float(f(R_cm)))),
        # (2) 两个外露的**径向剖切面**：y=0 面上 x∈[0,R]；x=0 面上 y∈[0,R]
        (np.stack([Q, np.zeros_like(Q), Z], -1), f(Q)),
        (np.stack([np.zeros_like(Q), Q, Z], -1), f(Q)),
        # (3) 顶盖 / 底盖（去掉同一象限的扇形）
        (np.stack([RR * np.cos(TT), RR * np.sin(TT), np.full_like(RR, L_CM)], -1),
         f(RR)),
        (np.stack([RR * np.cos(TT), RR * np.sin(TT), np.zeros_like(RR)], -1),
         f(RR)),
    ]
    P = np.concatenate([_quad_grid(a, b)[0] for a, b in parts], axis=0)
    V = np.concatenate([_quad_grid(a, b)[1] for a, b in parts], axis=0)

    cen = P.mean(axis=1)
    tz = proj3d.proj_transform(cen[:, 0], cen[:, 1], cen[:, 2], Mp)[2]
    order = np.argsort(tz)               # 远 → 近
    # computed_zorder=False：实体与棱线的先后由我们指定。实体已自己逐面片排好序，
    # 棱线只画**可见**的那些（见 `_rims`），因此统一压在实体之上即为正解。
    ax.computed_zorder = False
    body = Poly3DCollection(P[order], facecolors=CMAP(NORM(V[order])),
                            linewidths=0, antialiased=False)
    body.set_zorder(10)
    ax.add_collection3d(body)

    _rims(ax, R_cm)

    # 干燥前沿：顶盖上的 C=0.15 等值弧
    if float(np.min(c)) < C_FRONT < float(np.max(c)):
        r_f = float(np.interp(C_FRONT, c[::-1], rn[::-1])) * lam   # 材料→物理半径
        if r_f < 0.02 * R_cm:
            # 前沿已收缩到轴心。此时 $r_f$≈0，仍按"弧"画会落下一个半径近零、
            # 看着像误标的洋红小点；明确画成轴心上的一个点（这正是 t_dry 的含义：
            # 最后干燥的中心恰好跌破 0.15）。
            ax.plot([0.0], [0.0], [L_CM], marker='o', ms=3.4, mew=0, ls='none',
                    color=FRONT_C, zorder=999)
        else:
            ax.plot(r_f * np.cos(th), r_f * np.sin(th),
                    np.full_like(th, L_CM + 1e-3), color=FRONT_C, lw=1.6,
                    zorder=999)
    # 固定刻度：默认 MaxNLocator 会在 x、y 轴上各给 9 个刻度，两个轴的标签在原点
    # 附近挤成一串（audit 也是靠这个报的 40+ 条 clip/overlap）。
    # 本图已缩到版心宽（每格仅约 1.9 in），x、y 再降到 3 个刻度才不互相压。
    tk = np.linspace(-R_cm, R_cm, 3)
    ax.set_xticks(tk)
    ax.set_yticks(tk)
    ax.set_zticks(np.linspace(0, L_CM, 6))
    # x、y 是**同一个径向坐标**（等值域、刻度完全相同），两套数字在左下角挤成
    # "2 2" / "-2 -2"（缩小到版心宽后尤其明显）。y 轴只留刻度线不标数字，
    # 读数由 x 轴给 —— 图注里说明这一点。
    ax.set_yticklabels([])
    ax.set_xlabel('$x$ (cm)', fontsize=8.0, labelpad=-6)
    ax.set_ylabel('$y$ (cm)', fontsize=8.0, labelpad=-6)
    ax.set_zlabel('$z$ (cm)', fontsize=8.0, labelpad=-4)
    ax.tick_params(labelsize=7.0, pad=-1)
    ax.set_title(t_lab, fontsize=8.5, pad=-4)


def fig_3d(d):
    fig = plt.figure(figsize=(W_IN, 2.55))
    lam = lam_of_t(d)
    times = [(0.0, '问题3 · $t$=0 h'), (24.0, '问题3 · $t$=24 h')]
    out = []
    for j, (t_h, lab) in enumerate(times, start=1):
        ax = fig.add_subplot(1, 3, j, projection='3d')
        c, t_hit = profile_at(t_h * 3600.0, d['t3'], d['C3'], d['rn'])
        slice3d(ax, d['rn'], c, d['R0'], lab)
        out.append(ax)
    ax = fig.add_subplot(1, 3, 3, projection='3d')
    c, t_hit = profile_at(d['td4'], d['t4'], d['C4'], d['rn'])
    lm = float(lam(t_hit))
    # 标题去「（含收缩）」：每格约 1.9 in，15 个字符的标题已到格宽上限，
    # 「含收缩」由横轴压缩的形体与图注说明。
    slice3d(ax, d['rn'], c, lm * d['R0'],
            '问题4 · $t_{dry}$=%.2f h' % (t_hit / 3600.0), lam=lm)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=NORM)
    cb = fig.colorbar(sm, ax=out + [ax], fraction=0.020, pad=0.02)
    cb.set_label('干基含水率 $C$ (kg/kg，对数色标)', fontsize=8.5, labelpad=6)
    cb_ticks(cb)
    style.note(fig, '三维形体由 1D 径向剖面绕轴旋转得到（模型为轴对称，$z$ 向无梯度）；\n'
                    '$z$ 轴 0–25 cm 为压缩显示（实际 $L/R_0$=12.5）；$x$、$y$ 同为径向坐标且刻度对称，只标 $x$ 轴。\n'
                    '洋红弧/点 = $C$=0.15 干燥前沿，$t_{dry}$ 时已收缩到轴心；求解器为自写有限体积法，非 COMSOL/有限元。',
               size=NOTE_FS)
    return fig


# --------------------------------------------------------------------------
# 打包（发给排版/团队，省得一张张找）
# --------------------------------------------------------------------------
STEMS = ['FIELD_xsec', 'FIELD_rt', 'FIELD_3d']

README_TXT = """\
CUMCM 2026 A 题「药材的烘干」—— 空间场云图（3 张）
================================================================
每个图名三份文件：
  .png   300 dpi 位图，直接插 Word 用（推荐，体积小）
  .pdf   矢量，LaTeX/PDF 排版用（**矢量的首选**，体积小）
  .svg   矢量，Word 2016+ 可直接「插入图片」并保持可缩放不糊
         ⚠️ FIELD_3d.svg 有一万多个多边形、约 10 MB（它的 PDF 只有 1.4 MB），
            只是给 Word 图个方便，能用 PDF 就别用这张 SVG

图名（与《论文提纲》图表总表一致，可直接抄进图注）
  FIELD_xsec  图X  药材横截面水分分布云图（上排问题3 · 下排问题4，含收缩）
  FIELD_rt    图X  含水率场半径–时间云图（干燥前沿推进过程）
  FIELD_3d    图X  三维域剖切云图（切去一个象限，露两个径向剖面 + 外柱面）

三张图共用的口径（写图注时务必带上）
  · 物理量：干基含水率 C (kg/kg)，初始 C0 = 2.55，烘干判据「各处 C < 0.15」。
  · **色标是对数的**（0.05 → 2.55 kg/kg，跨约 1.7 个数量级）。线性色标会把
    干燥后期整个场压成一片，看不出径向梯度，所以必须用对数——图注里要写明。
  · 色带是**截断的 turbo**（只取 0.10–0.86 段）。原版 turbo 两端亮度塌到
    Y≈0.11（#7A0402），高含水区整块糊成黑色；截断后最低 Y≈0.33。
    复现务必用 code/contour.py，不要直接 plt.get_cmap('turbo')。
  · 干燥前沿 C = 0.15 用高饱和洋红线标出。
  · FIELD_xsec / FIELD_rt 下排与 FIELD_3d 右图为问题4，横轴是**物理半径**，
    随 R(t) 收缩（附件2：R 由 2.00 cm 收缩到 1.20 cm，λ≈0.599），
    图上空白处即已收缩掉的体积。
  · 数据源 results/G0.npz，与交付表1–6 同一次生产计算（N=200、dt≤2.5 s）。

⚠️ 两条不能写错
  1. 本文**没有用 COMSOL，也没有用有限元（FEM）**。求解器是自写的**顶点中心
     有限体积法**（code/herb.py，隐式 Euler + Picard 迭代 + Thomas 追赶）。
     图注里出现「COMSOL 仿真」「有限元」属**虚假方法声明**，全文一处都不能有。
  2. 三维图的 z 轴 0–25 cm 是**压缩显示**（真实 L/R0 = 25/2 = 12.5），
     且模型是 1D 轴对称、z 方向本来就没有梯度，图注要说明，别让读者以为
     我们算了二维/三维场。
"""


def pack():
    """把三张云图的 PNG/PDF/SVG + 一份 README 打成一个 zip。"""
    import zipfile
    out = os.path.join(ROOT, 'reports', '云图_FIELD打包.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for stem in STEMS:
            for ext in ('.png', '.pdf', '.svg'):
                p = os.path.join(style.FIGS, stem + ext)
                if os.path.exists(p):
                    z.write(p, stem + ext)
        z.writestr('README_图注口径.txt', README_TXT)
    print('  -> %s  %.2f MB' % (os.path.relpath(out, ROOT),
                                os.path.getsize(out) / 1e6))


# --------------------------------------------------------------------------
def main():
    d = load()
    print('[contour] t_dry3=%.4f h  t_dry4=%.4f h' % (d['td3'] / 3600.0, d['td4'] / 3600.0))
    for f, stem in ((fig_xsec(d), 'FIELD_xsec'),
                    (fig_rt(d), 'FIELD_rt'),
                    (fig_3d(d), 'FIELD_3d')):
        # svg=True：这三张是要贴进论文 Word 的云图，交一版矢量（PDF 同期照出）
        style.save(f, stem, svg=True)
        style.report(f, stem)
        print('  ->', stem)
        plt.close(f)
    pack()


if __name__ == '__main__':
    main()
