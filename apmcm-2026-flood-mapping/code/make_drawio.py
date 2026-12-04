"""Generate non-data diagrams: .drawio source + equivalent PDF rendering.

Same layout data drives both outputs, so the PDF is a faithful render of the .drawio file.
drawio-desktop CLI is not installed on this machine; the PDF is rendered with matplotlib.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

STYLES = {
    "data":    dict(fill="#e8f0fe", edge="#1a73e8", text="#0b2a5b"),
    "method":  dict(fill="#fff2cc", edge="#bf9000", text="#3d2f00"),
    "result":  dict(fill="#d9ead3", edge="#38761d", text="#0f2a0b"),
    "input":   dict(fill="#f3f3f3", edge="#7f7f7f", text="#222222"),
    "accent":  dict(fill="#fce5cd", edge="#cc4125", text="#4a1210"),
}
FONT = 9.2


def node(nid, x, y, w, h, text, kind):
    return dict(id=nid, x=x, y=y, w=w, h=h, text=text, kind=kind)


def edge(src, dst, style="v", dashed=False, label=""):
    return dict(src=src, dst=dst, style=style, dashed=dashed, label=label)


def _anchor(n, side):
    x, y, w, h = n["x"], n["y"], n["w"], n["h"]
    return {
        "top": (x + w / 2, y),
        "bottom": (x + w / 2, y + h),
        "left": (x, y + h / 2),
        "right": (x + w, y + h / 2),
        "center": (x + w / 2, y + h / 2),
    }[side]


def _edge_pts(es, nodes, sides=None):
    a, b = nodes[es["src"]], nodes[es["dst"]]
    st = es["style"]
    if st == "v":
        p0, p1 = _anchor(a, "bottom"), _anchor(b, "top")
    elif st == "h":
        p0, p1 = _anchor(a, "right"), _anchor(b, "left")
    elif st == "hl":
        p0, p1 = _anchor(a, "left"), _anchor(b, "right")
    elif st == "v-r":
        p0, p1 = _anchor(a, "right"), _anchor(b, "top")
    elif st == "v-l":
        p0, p1 = _anchor(a, "left"), _anchor(b, "top")
    elif st == "vup":
        p0, p1 = _anchor(a, "top"), _anchor(b, "bottom")
    else:  # "auto": center-to-center
        p0, p1 = _anchor(a, "center"), _anchor(b, "center")
    return p0, p1


def render_pdf(spec, path):
    W, H = spec["size"]
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    nodes = {n["id"]: n for n in spec["nodes"]}
    for es in spec.get("edges", []):
        p0, p1 = _edge_pts(es, nodes)
        color = "#555555"
        arr = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10,
                              color=color, linewidth=1.0,
                              linestyle="--" if es["dashed"] else "-",
                              shrinkA=0, shrinkB=0, zorder=1,
                              connectionstyle="arc3,rad=0.0")
        ax.add_patch(arr)
        if es.get("label"):
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            ax.text(mx, my, es["label"], fontsize=7, color="#555555",
                    ha="center", va="bottom", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    for n in spec["nodes"]:
        s = STYLES[n["kind"]]
        box = FancyBboxPatch((n["x"], n["y"]), n["w"], n["h"],
                             boxstyle="round,pad=0.02,rounding_size=0.08",
                             linewidth=1.0, edgecolor=s["edge"], facecolor=s["fill"], zorder=3)
        ax.add_patch(box)
        ax.text(n["x"] + n["w"] / 2, n["y"] + n["h"] / 2, n["text"],
                ha="center", va="center", fontsize=FONT, color=s["text"], zorder=4,
                linespacing=1.25)
    if spec.get("title"):
        ax.set_title(spec["title"], fontsize=11, pad=2)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def render_drawio(spec, path, scale=72.0):
    cells = []
    nodes = spec["nodes"]
    for n in nodes:
        s = STYLES[n["kind"]]
        x = n["x"] * scale
        y = n["y"] * scale
        w = n["w"] * scale
        h = n["h"] * scale
        text = n["text"].replace("\n", "<br>")
        style = (f"rounded=1;whiteSpace=wrap;html=1;fillColor={s['fill']};"
                 f"strokeColor={s['edge']};fontColor={s['text']};fontSize=11;")
        cells.append(
            f'<mxCell id="n_{n["id"]}" value="{text}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')
    for i, es in enumerate(spec.get("edges", [])):
        style = "endArrow=block;html=1;rounded=0;strokeColor=#555555;"
        if es["dashed"]:
            style += "dashed=1;"
        dash = es.get("label") or ""
        cells.append(
            f'<mxCell id="e_{i}" value="{dash}" style="{style}" edge="1" parent="1" '
            f'source="n_{es["src"]}" target="n_{es["dst"]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    W = int(spec["size"][0] * scale)
    H = int(spec["size"][1] * scale)
    xml = (
        '<mxfile host="app.diagrams.net">\n'
        f'  <diagram id="d1" name="Page-1">\n'
        f'    <mxGraphModel dx="1200" dy="900" grid="1" gridSize="10" guides="1" tooltips="1" '
        f'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" math="0" shadow="0">\n'
        '      <root>\n'
        '        <mxCell id="0"/>\n'
        '        <mxCell id="1" parent="0"/>\n'
        '        ' + "\n        ".join(cells) + "\n"
        '      </root>\n'
        '    </mxGraphModel>\n'
        '  </diagram>\n'
        '</mxfile>\n'
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)


# ---------------------------------------------------------------- roadmap
ROADMAP = dict(
    title="",
    size=(9.6, 10.2),
    nodes=[
        # column headers
        node("h_in", 0.45, 0.20, 2.55, 0.5, "Inputs / Data", "input"),
        node("h_me", 3.55, 0.20, 2.55, 0.5, "Method (modeling chain)", "input"),
        node("h_out", 6.65, 0.20, 2.55, 0.5, "Outputs / Results", "input"),
        # stage 1
        node("i1", 0.45, 1.00, 2.55, 1.05, "Attachment 1\n1000 triplets (256×256)\nbefore-S2 / after-SAR / labels", "data"),
        node("m1", 3.55, 1.00, 2.55, 1.05, "Q1: preprocessing & baselines\nB0 → B2 · SmallUNet(5ch)", "method"),
        node("o1", 6.65, 1.00, 2.55, 1.05, "Q1 seal: B2_ensemble\nWAPE 0.135 · IoU 0.759", "result"),
        # stage 2
        node("i2", 0.45, 2.55, 2.55, 1.05, "Q1 frozen baseline\n+ scene diagnosis", "data"),
        node("m2", 3.55, 2.55, 2.55, 1.05, "Q2: multi-source fusion (A3 5ch)\nOOF threshold 0.31 · 3 seeds", "method"),
        node("o2", 6.65, 2.55, 2.55, 1.05, "Q2 seal: A3 model\nOOF IoU 0.761 · F1 0.865", "result"),
        # stage 3
        node("i3", 0.45, 4.10, 2.55, 1.05, "Hengzhou 2026-07:\nS2 L2A 07-13 · S1 RTC 07-16 · OSM", "data"),
        node("m3", 3.55, 4.10, 2.55, 1.05, "Q3: apply frozen A3 (τ=0.31)\n+ NDWI pre-existing water", "method"),
        node("o3", 6.65, 4.10, 2.55, 1.05, "Q3: 12.05 km² new inundation\n0.35% of 3452.8 km²", "result"),
        # stage 4
        node("i4", 0.45, 5.65, 2.55, 1.05, "WorldPop 2020 (1 km) +\nOSM buildings / roads / facilities", "data"),
        node("m4", 3.55, 5.65, 2.55, 1.05, "Q4: 1 km exposure, intensity classes,\nweighted composite scoring", "method"),
        node("o4", 6.65, 5.65, 2.55, 1.05, "Q4: 3452 units scored\nTop-10 risk band · sensitivity", "result"),
        # stage 5
        node("i5", 0.45, 7.20, 2.55, 1.10, "Q3 inundation + Q4 exposure\n+ resource assumptions", "data"),
        node("m5", 3.55, 7.20, 2.55, 1.10, "Q5: capacity-constrained p-median\n(greedy + swap + assignment)", "method"),
        node("o5", 6.65, 7.20, 2.55, 1.10, "5 depots · 64,875 packs/day\nrecommendation letter", "result"),
        # final
        node("fin", 3.55, 8.95, 2.55, 0.7, "Paper: five problems + verification", "accent"),
    ],
    edges=(
        # horizontal in each stage
        [edge("i1", "m1", "h"), edge("m1", "o1", "h"),
         edge("i2", "m2", "h"), edge("m2", "o2", "h"),
         edge("i3", "m3", "h"), edge("m3", "o3", "h"),
         edge("i4", "m4", "h"), edge("m4", "o4", "h"),
         edge("i5", "m5", "h"), edge("m5", "o5", "h")]
        # method chain (main vertical spine)
        + [edge("m1", "m2", "v"), edge("m2", "m3", "v"), edge("m3", "m4", "v"), edge("m4", "m5", "v")]
        # stage 1 -> stage 2 handoff
        + [edge("o1", "i2", "v-l"), edge("o2", "i3", "v-l"), edge("o3", "i4", "v-l"), edge("o4", "i5", "v-l")]
        + [edge("m5", "fin", "v")]
    ),
)

# ---------------------------------------------------------------- A3 model
MODEL = dict(
    title="",
    size=(6.0, 8.0),
    nodes=[
        node("inp", 0.55, 0.35, 2.3, 0.75, "Input 5ch 256×256\nB, G, R, NIR, SAR", "data"),
        node("e1", 0.55, 1.55, 2.3, 0.75, "Encoder-1 · 16ch\nConv3×3-BN-ReLU ×2", "method"),
        node("e2", 0.55, 2.75, 2.3, 0.75, "Encoder-2 · 32ch\n+ MaxPool2", "method"),
        node("e3", 0.55, 3.95, 2.3, 0.75, "Encoder-3 · 64ch\n+ MaxPool2", "method"),
        node("bot", 1.85, 5.30, 2.3, 0.75, "Bottleneck · 128ch\n+ MaxPool2", "method"),
        node("d3", 3.15, 3.95, 2.3, 0.75, "Decoder-3 · 64ch\nUpConv + concat(skip) ×2", "method"),
        node("d2", 3.15, 2.75, 2.3, 0.75, "Decoder-2 · 32ch\nUpConv + concat(skip) ×2", "method"),
        node("d1", 3.15, 1.55, 2.3, 0.75, "Decoder-1 · 16ch\nUpConv + concat(skip) ×2", "method"),
        node("out", 3.15, 0.35, 2.3, 0.75, "1×1 Conv → sigmoid\nP(new inundation)", "result"),
    ],
    edges=[
        edge("inp", "e1", "v"), edge("e1", "e2", "v"), edge("e2", "e3", "v"),
        edge("e3", "bot", "v"),
        edge("bot", "d3", "v-r"),
        edge("d3", "d2", "vup"), edge("d2", "d1", "vup"),
        edge("d1", "out", "vup"),
        edge("e1", "d1", "h", dashed=True, label="skip"),
        edge("e2", "d2", "h", dashed=True, label="skip"),
        edge("e3", "d3", "h", dashed=True, label="skip"),
    ],
)

# ---------------------------------------------------------------- Q3 flow
FLOW_Q3 = dict(
    title="",
    size=(7.2, 10.4),
    nodes=[
        node("d1", 1.1, 0.25, 5.0, 0.72, "S2 L2A 2026-07-13 (49QCF/49QCE/49QBF)\n+ S1 RTC VV 2026-07-16 (2 scenes)", "data"),
        node("m1", 1.1, 1.30, 5.0, 0.62, "Mosaic to EPSG:32649 · 10 m · 9100×7700 grid", "method"),
        node("m2", 1.1, 2.25, 5.0, 0.62, "Cloud/invalid mask (SCL ∈ {0,1,3,8,9,10,11})", "method"),
        node("b1", 4.55, 3.25, 2.2, 0.85, "NDWI = (G−NIR)/(G+NIR)\n> 0 → existing water", "method"),
        node("m3", 1.1, 3.25, 2.6, 0.95, "5-channel stack\nB,G,R,NIR + SAR dB[−25,0]→[0,255]", "method"),
        node("m4", 1.1, 4.45, 2.6, 0.62, "Standardize with A3 train mean/std", "method"),
        node("m5", 1.1, 5.35, 2.6, 0.95, "Sliding-window inference 256×256,\nstride 192 · 3 seeds → mean probability", "method"),
        node("m6", 1.1, 6.60, 2.6, 0.62, "Binary threshold τ = 0.31 → class map", "method"),
        node("m7", 1.1, 7.55, 5.8, 0.95, "Area statistics: new area, share of\n3452.8 km², seed CI, τ-sensitivity", "result"),
        node("out", 1.1, 8.85, 5.8, 0.85, "Q3 products: 12.05 km² new (0.35%),\nexisting water 120.3 km², valid obs 70.6%", "result"),
    ],
    edges=[
        edge("d1", "m1", "v"), edge("m1", "m2", "v"),
        edge("m2", "m3", "v"), edge("m2", "b1", "v-r"),
        edge("m3", "m4", "v"), edge("m4", "m5", "v"), edge("m5", "m6", "v"),
        edge("m6", "m7", "v"), edge("b1", "m7", "v"),
        edge("m7", "out", "v"),
    ],
)

# ---------------------------------------------------------------- Q4 flow
FLOW_Q4 = dict(
    title="",
    size=(8.6, 8.2),
    nodes=[
        node("q3", 0.3, 0.3, 2.4, 0.8, "Q3 class map\n(1 new / 2 existing / 255 nodata)", "data"),
        node("osm", 0.3, 1.45, 2.4, 0.8, "OSM Hengzhou boundary\n(3452.8 km²)", "data"),
        node("wp", 6.0, 0.3, 2.4, 0.8, "WorldPop 2020\n1 km population", "data"),
        node("poi", 6.0, 1.45, 2.4, 0.8, "OSM blocks\nbuildings/roads/hospitals/schools", "data"),
        node("a1", 0.3, 2.65, 2.4, 0.9, "10 m → 1 km aggregation\nnew area · valid obs · existing water", "method"),
        node("a2", 0.3, 3.80, 2.4, 0.7, "Unit study-area\n(a_region, obs fraction)", "method"),
        node("a3", 6.0, 2.65, 2.4, 0.9, "Density resample\ndensity × 1 km² → population", "method"),
        node("a4", 6.0, 3.80, 2.4, 0.9, "Grid assignment\ncounts · 50 m-sampled road length", "method"),
        node("tab", 2.95, 3.0, 2.7, 1.5, "1 km unit table (3452 units)\nnew area · ratio · intensity\npop · buildings · roads · facilities", "method"),
        node("norm", 2.95, 4.95, 2.7, 0.75, "Clipped min–max normalization\n(P2–P98)·", "method"),
        node("wgt", 2.95, 5.95, 2.7, 0.85, "Composite score (weights)\nflood .30 · pop .25 · bldg .15\nroad .10 · intensity .10 · facility .10", "method"),
        node("out", 2.55, 7.15, 3.5, 0.8, "Scores, ranks, intensity map\n+ sensitivity (ρ, Top-10 overlap)", "result"),
    ],
    edges=[
        edge("q3", "a1", "v"), edge("osm", "a2", "v"),
        edge("wp", "a3", "v"), edge("poi", "a4", "v"),
        edge("a1", "tab", "v-r"), edge("a2", "tab", "v-r"),
        edge("a3", "tab", "v-l"), edge("a4", "tab", "v-l"),
        edge("tab", "norm", "v"), edge("norm", "wgt", "v"), edge("wgt", "out", "v"),
    ],
)

# ---------------------------------------------------------------- Q5 flow
FLOW_Q5 = dict(
    title="",
    size=(7.0, 9.8),
    nodes=[
        node("d1", 1.2, 0.25, 4.6, 0.8, "Q3 inundation map\n+ Q4 exposure & scores (1 km)", "data"),
        node("m1", 1.2, 1.40, 4.6, 0.8, "Demand units: new inundation ≥ 0.01 km²\nand population > 0 → 173 units", "method"),
        node("m2", 1.2, 2.55, 4.6, 0.9, "Demand  d_i = P_i (1+βR_i)(0.6+0.4 score_i/100)\nβ = 1.0 · total 64,875 packs/day (κ=1)", "method"),
        node("m3", 1.2, 3.80, 4.6, 0.8, "Candidate depots: R ≤ 5% and road-accessible\n→ 1719 units", "method"),
        node("m4", 1.2, 4.95, 4.6, 0.7, "Euclidean distance matrix (km)\n(no routing data — registered assumption)", "method"),
        node("m5", 1.2, 6.00, 4.6, 0.8, "Weighted p-median: greedy insertion\n+ 1-swap refinement (K = 5)", "method"),
        node("m6", 1.2, 7.15, 4.6, 0.8, "Capacity-aware assignment\nC = 1.2 × mean load = 15,570 packs/day", "method"),
        node("m7", 1.2, 8.30, 4.6, 0.75, "Constraint checks + sensitivity (K, C, β)", "result"),
    ],
    edges=[
        edge("d1", "m1", "v"), edge("m1", "m2", "v"), edge("m2", "m3", "v"),
        edge("m3", "m4", "v"), edge("m4", "m5", "v"), edge("m5", "m6", "v"),
        edge("m6", "m7", "v"),
    ],
)

FIGS = {
    "fig_roadmap": ROADMAP,
    "fig_model": MODEL,
    "fig_flow_q3": FLOW_Q3,
    "fig_flow_q4": FLOW_Q4,
    "fig_flow_q5": FLOW_Q5,
}


def main():
    os.makedirs("figures", exist_ok=True)
    for name, spec in FIGS.items():
        render_drawio(spec, f"figures/{name}.drawio")
        render_pdf(spec, f"figures/{name}.pdf")
        print("wrote", name)


if __name__ == "__main__":
    main()
