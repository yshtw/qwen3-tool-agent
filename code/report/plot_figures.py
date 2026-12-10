"""Report figures from code/report/results.json (collect_results.py): the learning curve on the public test set along the final
adapter's training lineage (Q4), and deal price against deal volume for the checkpoints and reference timing policies (Q6).

  python code/report/plot_figures.py --results code/report/results.json --out report/figures [--lang en|zh]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # categorical slots 1-3 of the reference palette, in fixed order
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

TXT = {
    "en": {"steps": "training steps (cumulative over stages)", "p1": "Part 1 (public)", "headline": "headline (weighted step acc.)",
           "must": "must-call step acc.", "acc": "accuracy (%)", "p2a": "Part 2: orders", "order": "order accuracy", "volume": "deal volume",
           "pct": "%", "p2b": "Part 2: deal price", "price": "relative deal price", "base": "base", "baseline": "baseline",
           "gold": "gold timing", "first legal offer": "first legal offer", "offer <= target": "offer ≤ target",
           "offer <= 1.10 x target": "offer ≤ 1.1×target", "accept rule (neg_policy)": "accept rule (labels)",
           "vol_x": "deal volume (%)", "price_y": "relative deal price (lower is better)", "ckpt": "checkpoints along the lineage",
           "side": "later branches (not kept)", "policy": "timing policies replayed on gold histories", "final": "final (v5)",
           "better": "better"},
    "zh": {"steps": "訓練步數（各階段累計）", "p1": "Part 1（public）", "headline": "headline（加權 step 準確率）",
           "must": "must-call step 準確率", "acc": "準確率（%）", "p2a": "Part 2：下單", "order": "order 準確率", "volume": "deal volume",
           "pct": "%", "p2b": "Part 2：成交價", "price": "相對成交價", "base": "base", "baseline": "門檻",
           "gold": "gold 時機", "first legal offer": "第一個有效報價", "offer <= target": "報價 ≤ target",
           "offer <= 1.10 x target": "報價 ≤ 1.1×target", "accept rule (neg_policy)": "下單規則（標籤）",
           "vol_x": "deal volume（%）", "price_y": "相對成交價（越低越好）", "ckpt": "主線 checkpoint",
           "side": "之後的分支（未採用）", "policy": "在 gold 歷史上重播的時機策略", "final": "最終（v5）", "better": "較佳"},
}


def setup(lang):
    if lang == "zh":
        path = os.path.expanduser("~/Library/Fonts/cwTeXQKai-Medium.ttf")
        font_manager.fontManager.addfont(path)
        family = [font_manager.FontProperties(fname=path).get_name()]
    else:
        family = ["TeX Gyre Termes", "Times New Roman", "Times", "DejaVu Serif"]
    plt.rcParams.update({"font.family": "serif", "font.serif": family, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42,
                         "axes.unicode_minus": False})


def stage_marks(ax, rows, top=True):
    bounds = {}
    for r in rows:
        if r["stage"] != "base":
            lo, hi = bounds.get(r["stage"], (r["step"], r["step"]))
            bounds[r["stage"]] = (min(lo, r["step"]), max(hi, r["step"]))
    starts = {"v2": 0, "v3": 3278, "v4": 5578, "v5": 7940}
    for st, s0 in starts.items():
        if st not in bounds:
            continue
        ax.axvline(s0, color=GRID, lw=0.8, zorder=0)
        if top:
            ax.text(s0 + 80, 1.01, st, transform=ax.get_xaxis_transform(), va="bottom", ha="left", fontsize=7, color=MUTED)


def learning_curve(res, out, t):
    rows = res["lineage"]
    xs = [r["step"] for r in rows]
    fig = plt.figure(figsize=(5.5, 4.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.55, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    for y in (50, 60, 70):
        ax.axhline(y, color=MUTED, lw=0.6, ls=(0, (3, 3)), zorder=1)
        ax.text(9264 + 250, y, f"{t['baseline']} {y}%", va="center", ha="left", fontsize=6.5, color=MUTED)
    ax.plot(xs, [r["headline"] for r in rows], color=BLUE, lw=2, marker="o", ms=3.5, label=t["headline"], zorder=3)
    ax.plot(xs, [r["must_call"] for r in rows], color=ORANGE, lw=2, marker="o", ms=3.5, label=t["must"], zorder=3)
    last = rows[-1]
    ax.annotate(f"{last['headline']:.1f}", (last["step"], last["headline"]), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK)
    if rows[0]["stage"] == "base":
        ax.annotate(f"{t['base']} {rows[0]['headline']:.1f}", (0, rows[0]["headline"]), xytext=(5, -2), textcoords="offset points",
                    fontsize=7, color=INK, va="top")
    stage_marks(ax, rows)
    ax.set_xlim(-200, 10600)
    ax.set_ylabel(t["acc"])
    ax.set_title(t["p1"], loc="left", color=INK, pad=13)
    ax.legend(loc="lower right", ncol=2)

    ax2 = fig.add_subplot(gs[1, 0])
    od = [r for r in rows if r["n_orders"] >= 10]          # the base places a single order
    ax2.plot([r["step"] for r in od], [r["order"] for r in od], color=BLUE, lw=2, marker="o", ms=3, label=t["order"])
    ax2.plot(xs, [r["volume"] for r in rows], color=ORANGE, lw=2, marker="o", ms=3, label=t["volume"])
    stage_marks(ax2, rows, top=False)
    ax2.set_xlim(-200, 9700)
    ax2.set_ylabel(t["pct"])
    ax2.set_xlabel(t["steps"], fontsize=7.5)
    ax2.set_title(t["p2a"], loc="left", color=INK)
    ax2.legend(loc="lower right")

    ax3 = fig.add_subplot(gs[1, 1])
    pr = [(r["step"], r["price"]) for r in rows if r["price"] == r["price"] and r["volume"] >= 1]   # the base closes 1 deal: no price
    ax3.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (3, 3)))
    ax3.plot([p[0] for p in pr], [p[1] for p in pr], color=BLUE, lw=2, marker="o", ms=3)
    stage_marks(ax3, rows, top=False)
    ax3.set_xlim(-200, 9700)
    ax3.set_ylabel(t["price"])
    ax3.set_xlabel(t["steps"], fontsize=7.5)
    ax3.set_title(t["p2b"], loc="left", color=INK)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def price_volume(res, out, t):
    """(a) every policy and the kept checkpoints; (b) the region around the final adapter, where they crowd."""
    fig, (ax, az) = plt.subplots(1, 2, figsize=(5.5, 2.9), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.3})
    pol = res["policies"]
    keep = [r for r in res["lineage"] if r["tag"] in ("v2_3278", "v3_2300", "v4_2362", "v5_1324")]
    side = res["side"]
    name = lambda r: t["final"] if r["tag"] == res["final"] else r["tag"].replace("_", "@")   # noqa: E731

    def draw(a, labels):
        for k, v in pol.items():
            star = k == "gold timing"
            a.scatter(v["volume"], v["price"], s=45 if star else 18, marker="*" if star else "D", facecolor="white", edgecolor=INK2, lw=1, zorder=3)
        a.plot([r["volume"] for r in keep], [r["price"] for r in keep], color=BLUE, lw=1.2, zorder=2)
        a.scatter([r["volume"] for r in keep], [r["price"] for r in keep], s=24, color=BLUE, edgecolor="white", lw=1, zorder=4)
        a.scatter([r["volume"] for r in side], [r["price"] for r in side], s=24, color=ORANGE, edgecolor="white", lw=1, zorder=4)
        for key, (dx, dy, ha) in labels.items():
            v = pol.get(key) or next((r for r in keep + side if r["tag"] == key), None)
            if v is None:
                continue
            txt = t["gold"] if key == "gold timing" else t[key] if key in t else name(v)
            bold = key == res["final"]
            a.annotate(txt, (v["volume"], v["price"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, ha=ha, va="center",
                       color=INK if bold or key in [r["tag"] for r in keep + side] else INK2, fontweight="bold" if bold else "normal")

    draw(ax, {"gold timing": (-6, 7, "right"), "first legal offer": (-6, 0, "right"), "offer <= target": (6, 0, "left"),
              "v2_3278": (5, 5, "left")})
    ax.set_xlim(52, 103)
    ax.set_ylim(0.995, 1.058)
    zx, zy = (85.5, 101.5), (0.997, 1.026)
    ax.add_patch(plt.Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], fill=False, ec=MUTED, lw=0.7, ls=(0, (2, 2))))
    ax.set_xlabel(t["vol_x"])
    ax.set_ylabel(t["price_y"])
    ax.set_title("(a)", loc="left", color=INK)

    draw(az, {"gold timing": (-6, 0, "right"), "offer <= 1.10 x target": (-6, 0, "right"), "accept rule (neg_policy)": (-6, -7, "right"),
              "v3_2300": (0, 8, "center"), "v4_2362": (6, 3, "left"), "v5_1324": (6, 4, "left"), "v6_1218": (-6, -4, "right"),
              "v7_1137": (6, -6, "left")})
    az.set_xlim(*zx)
    az.set_ylim(*zy)
    az.set_xlabel(t["vol_x"])
    az.set_title("(b)", loc="left", color=INK)
    az.annotate("", xy=(0.97, 0.3), xytext=(0.82, 0.45), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    az.text(0.81, 0.47, t["better"], transform=az.transAxes, fontsize=6.8, color=MUTED, ha="right")
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label=t["ckpt"]), plt.Line2D([], [], marker="o", ls="", color=ORANGE, label=t["side"]),
         plt.Line2D([], [], marker="D", ls="", mfc="white", mec=INK2, label=t["policy"])]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), fontsize=7)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    a = ap.parse_args()
    setup(a.lang)
    res = json.load(open(a.results))
    os.makedirs(a.out, exist_ok=True)
    sfx = "" if a.lang == "en" else "_zh"
    learning_curve(res, os.path.join(a.out, f"learning_curve{sfx}.pdf"), TXT[a.lang])
    price_volume(res, os.path.join(a.out, f"price_volume{sfx}.pdf"), TXT[a.lang])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
