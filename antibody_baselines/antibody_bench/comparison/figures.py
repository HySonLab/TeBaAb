"""Static figures. Light mode, values printed on the marks, backing table
alongside — so identity and magnitude never depend on colour alone. Every
figure skips itself if the baseline it needs did not run."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M

# Validated categorical slots, light surface, in fixed order. Never cycled.
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
S1_TINT = "#cce3fd"
INK, SUBTLE, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def _setup():
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "figure.dpi": 130, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "regular",
        "axes.labelcolor": SUBTLE, "text.color": INK,
        "xtick.color": SUBTLE, "ytick.color": SUBTLE,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    })
    return plt


def _clean(ax, keep=("bottom",), grid_axis="y"):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
    for s in keep:
        ax.spines[s].set_color("#cccccc")
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _save(fig, out_dir, name, show=True):
    plt = _setup()
    path = Path(out_dir) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return path


# ------------------------------------------------------------------ figures
def fig_head_to_head(designs, target, out_dir, region="H_CDR3", show=True):
    plt = _setup()
    same, other = M.head_to_head(designs, target, region)
    if not len(same):
        print(f"No baseline reported {region} recovery on {target} - skipping.")
        return None
    fig, ax = plt.subplots(figsize=(7.8, 0.75 * len(same) + 1.9))
    y = np.arange(len(same))[::-1].astype(float)
    bars = ax.barh(y, same["aar"] * 100, height=0.5, color=S1, zorder=3)
    for b in bars:
        ax.text(b.get_width() + 0.3, b.get_y() + b.get_height() / 2,
                f"{b.get_width():.1f}%", va="center", ha="left",
                fontsize=9.5, color=INK, zorder=4)
    rnd = M.RANDOM_RECOVERY * 100
    ax.axvline(rnd, ls="--", lw=1.2, color=S2, zorder=2)
    ax.annotate(f"random choice ({rnd:.0f}%)", xy=(rnd, 1.0),
                xycoords=("data", "axes fraction"), xytext=(0, 4),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=8.8, color=S2, annotation_clip=False)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{b}\n{m}, n={int(r['n'])}" for (b, m), r in same.iterrows()],
                       fontsize=9.3, color=INK)
    ax.set_xlabel(f"{region.replace('_', '-')} sequence recovery (%)")
    ax.set_xlim(0, max(same["aar"].max() * 100, rnd) + 4)
    ax.set_title(f"{region.replace('_', '-')} on {target}", loc="left", pad=24)
    _clean(ax, keep=("bottom",), grid_axis="x")
    path = _save(fig, out_dir, "fig1_head_to_head", show)
    if len(other) and show:
        print("Reported on a DIFFERENT target, so not comparable with the above: "
              + "; ".join(f"{b} on {t} {r['aar']:.1%} (n={int(r['n'])})"
                          for (b, t), r in other.iterrows()))
    return path


def fig_position_profiles(profiles, designs, out_dir, region="H_CDR3", show=True):
    plt = _setup()
    items = [(k, v) for k, v in profiles.items() if k[1] == region][:3]
    if not items:
        print(f"No baseline exported {region} loop sequences - skipping.")
        return None
    widths = [len(p) for _, p in items]
    fig, axes = plt.subplots(1, len(items),
                             figsize=(1.0 + 0.62 * sum(widths), 3.4),
                             gridspec_kw={"width_ratios": widths, "wspace": 0.22},
                             squeeze=False)
    for ax, ((b, reg), pr) in zip(axes[0], items):
        x = np.arange(len(pr))
        anchor = (pr["part"] == "framework anchor").values
        bars = ax.bar(x, pr["recovered"] * 100, width=0.62,
                      color=[S2 if a else S1 for a in anchor], zorder=3)
        for bb, v in zip(bars, pr["recovered"] * 100):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 2.5, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=9, color=INK, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.native}{r.pos}" for r in pr.itertuples()],
                           color=INK, family="monospace", fontsize=8.6)
        ax.set_ylim(0, 115)
        win = designs.loc[(designs.baseline == b) & (designs.region == reg),
                          "native_seq"].dropna().iloc[0]
        ax.set_title(f"{b} · {reg.replace('_', '-')}\n`{win}`",
                     loc="left", pad=10, fontsize=10, color=INK)
        _clean(ax)
    axes[0][0].set_ylabel("designs recovering\nthe native residue (%)")
    for ax in axes[0][1:]:
        ax.tick_params(axis="y", labelleft=False)
    fig.text(0.005, -0.08, "orange = framework anchor,  blue = canonical loop",
             fontsize=8.6, color=SUBTLE)
    return _save(fig, out_dir, "fig2_position_profiles", show)


def fig_per_cdr(designs, out_dir, baseline="AntibodyDesignBFN", show=True):
    plt = _setup()
    g = designs[(designs.baseline == baseline) & (designs["mode"] == "greedy")]
    if len(g) < 2:
        print(f"{baseline} did not design more than one CDR - skipping.")
        return None
    g = g.sort_values("region").set_index("region")
    fig, ax = plt.subplots(figsize=(1.45 * len(g) + 0.8, 4.0))
    x = np.arange(len(g))
    vals = g["aar_reported"].values * 100
    worst = int(np.argmin(vals))
    bars = ax.bar(x, vals, width=0.58, color=S1, zorder=3)
    bars[worst].set_color(S2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%",
                ha="center", va="bottom", fontsize=9.5, color=INK, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace("_", "-") for r in g.index], color=INK)
    ax.set_ylabel("greedy sequence recovery (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"{baseline} — {g.index[worst].replace('_', '-')} (orange) "
                 f"is the outlier", loc="left", pad=12, fontsize=11.5)
    _clean(ax)
    ax.tick_params(axis="x", pad=5)
    for xi, (nat, des) in enumerate(zip(g["native_seq"], g["designed_seq"])):
        ax.annotate(nat, (xi, 0), xytext=(0, -26), textcoords="offset points",
                    ha="center", va="top", fontsize=7.6, family="monospace",
                    color=SUBTLE, annotation_clip=False)
        ax.annotate(des, (xi, 0), xytext=(0, -37), textcoords="offset points",
                    ha="center", va="top", fontsize=7.6, family="monospace",
                    color=S2 if xi == worst else INK, annotation_clip=False)
    for label, dy in (("native", -26), ("designed", -37)):
        ax.annotate(label, (-0.5, 0), xytext=(-10, dy), textcoords="offset points",
                    ha="right", va="top", fontsize=7.6, color=SUBTLE,
                    annotation_clip=False)
    return _save(fig, out_dir, "fig3_per_cdr", show)


def fig_loop_rmsd(designs, out_dir, show=True):
    """Two panels, not one axis: the senses are different quantities."""
    plt = _setup()
    panels = []
    for sense, colour, title, sub_t in [
        ("vs_native", S1, "designed vs native loop",
         "aligned RMSD, lower = reproduces the crystal loop"),
        ("self_consistency", S2, "designed vs blind re-prediction",
         "framework-aligned RMSD, lower = the sequence folds back"),
    ]:
        d = designs[(designs.rmsd_sense == sense) & designs.loop_rmsd.notna()]
        if len(d):
            panels.append((d, colour, title, sub_t))
    if not panels:
        print("No baseline produced a scoreable loop RMSD - skipping.")
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(5.3 * len(panels), 3.8),
                             gridspec_kw={"wspace": 0.26}, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (sub, colour, title, sub_t) in zip(axes[0], panels):
        labels = list(dict.fromkeys(sub["baseline"]))
        top = max(3.0, sub["loop_rmsd"].max() * 1.22)
        for i, b in enumerate(labels):
            v = sub.loc[sub["baseline"] == b, "loop_rmsd"].dropna().values
            ax.scatter(np.full(len(v), i) + rng.uniform(-0.085, 0.085, len(v)), v,
                       s=46, color=colour, edgecolors=SURFACE, linewidths=1.2, zorder=3)
            ax.hlines(v.mean(), i - 0.26, i + 0.26, color=INK, lw=2, zorder=4)
            ax.text(i + 0.30, v.mean(), f"{v.mean():.2f}", ha="left", va="center",
                    fontsize=9, color=INK, zorder=5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, color=INK, fontsize=9.5)
        ax.set_xlim(-0.6, len(labels) - 0.35)
        ax.set_ylabel("RMSD (A)")
        ax.set_ylim(0, top)
        ax.set_title(f"{title}\n{sub_t}", loc="left", pad=10, fontsize=9.6, color=INK)
        _clean(ax)
    fig.text(0.005, -0.04, "horizontal bar = mean", fontsize=8.6, color=SUBTLE)
    return _save(fig, out_dir, "fig4_loop_rmsd", show)


def fig_structure_quality(designs, out_dir, show=True):
    """Clashes and chain breaks per structure — the one structural comparison
    that needs neither a native nor a folder."""
    plt = _setup()
    if "struct_clashes" not in designs:
        print("No structures were read - skipping.")
        return None
    sub = designs.dropna(subset=["struct_clashes"])
    if not len(sub):
        print("No structures were read - skipping.")
        return None
    g = (sub.groupby(["baseline", "structure_kind"])
         .agg(clashes=("struct_clashes", "mean"),
              breaks=("struct_ca_breaks", "mean"),
              n=("structure_path", "nunique")).reset_index())
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4),
                             gridspec_kw={"wspace": 0.28})
    for ax, col, label in ((axes[0], "clashes", "heavy-atom clashes < 2 A"),
                           (axes[1], "breaks", "CA-CA distances outside 3.4-4.2 A")):
        x = np.arange(len(g))
        colours = [S3 if k == "threaded" else S1 for k in g["structure_kind"]]
        bars = ax.bar(x, g[col], width=0.55, color=colours, zorder=3)
        for b, v in zip(bars, g[col]):
            ax.text(b.get_x() + b.get_width() / 2, v, f" {v:.1f}",
                    ha="center", va="bottom", fontsize=9, color=INK, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.baseline}\n{r.structure_kind}, n={int(r.n)}"
                            for r in g.itertuples()], fontsize=8.6, color=INK)
        ax.set_ylabel("mean per structure")
        top = float(g[col].max())
        # An all-zero column is a result, not an empty plot: anchor the axis at 0
        # and say so, rather than letting matplotlib invent a +/-0.04 range.
        ax.set_ylim(0, top * 1.25 if top > 0 else 1.0)
        if top == 0:
            ax.text(0.5, 0.5, "none in any structure", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10, color=SUBTLE, zorder=5)
        ax.set_title(label, loc="left", pad=10, fontsize=10, color=INK)
        _clean(ax)
    if (g["structure_kind"] == "threaded").any():
        fig.text(0.005, -0.10,
                 "green = threaded onto a crystal backbone, so clean geometry there "
                 "is the input's achievement, not the model's",
                 fontsize=8.6, color=S3)
    return _save(fig, out_dir, "fig5_structure_quality", show)


def fig_denovo_filter(designs, out_dir, config, show=True):
    plt = _setup()
    d = designs[designs.baseline == "RFantibody"].copy()
    for c in ("target_aligned_cdr_rmsd", "interaction_pae"):
        if c not in d:
            print("RFantibody did not run - skipping.")
            return None
    d = d.dropna(subset=["target_aligned_cdr_rmsd", "interaction_pae"])
    if not len(d):
        print("RFantibody did not run - skipping.")
        return None
    passed = d.get("passed_filters", pd.Series(False, index=d.index)).fillna(False)
    passed = passed.astype(str).str.lower().isin(["true", "1"]) \
        if passed.dtype == object else passed.astype(bool)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.scatter(d.loc[~passed, "target_aligned_cdr_rmsd"],
               d.loc[~passed, "interaction_pae"], s=58, color="#9e9e9e",
               edgecolors=SURFACE, linewidths=1.2, zorder=3, label="rejected")
    if passed.any():
        ax.scatter(d.loc[passed, "target_aligned_cdr_rmsd"],
                   d.loc[passed, "interaction_pae"], s=92, color=S1,
                   edgecolors=SURFACE, linewidths=1.6, zorder=4, label="kept")
        for _, r in d[passed].iterrows():
            ax.annotate(f"{r['sample_id']}   H3 = {r.get('h3', '')}",
                        (r["target_aligned_cdr_rmsd"], r["interaction_pae"]),
                        xytext=(11, 0), textcoords="offset points",
                        fontsize=9, color=INK, va="center", ha="left", zorder=5)
    ax.axvline(config.rf_max_cdr_rmsd, ls="--", lw=1, color=S2, zorder=2)
    ax.axhline(config.rf_max_pae, ls="--", lw=1, color=S2, zorder=2)
    ax.set_xlabel("target-aligned CDR RMSD (A)  — loop shape and pose together")
    ax.set_ylabel("interaction pAE")
    ax.set_title(f"RFantibody: {int(passed.sum())} of {len(d)} designs kept",
                 loc="left", pad=12)
    _clean(ax, grid_axis="both")
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    return _save(fig, out_dir, "fig6_denovo_filter", show)


def fig_availability(avail, out_dir, show=True):
    plt = _setup()
    from matplotlib.patches import Rectangle
    rows, cols = list(avail.index), list(avail.columns)
    colour = {"r": S1, "d": S1_TINT, "": SURFACE}
    glyph = {"r": "R", "d": "d", "": "\u2013"}
    text = {"r": "#ffffff", "d": INK, "": "#b0b0b0"}
    fig, ax = plt.subplots(figsize=(2.1 * len(cols) + 3.6, 0.42 * len(rows) + 1.6))
    for i, m in enumerate(rows):
        for j, c in enumerate(cols):
            s = avail.loc[m, c] or ""
            ax.add_patch(Rectangle((j + 0.03, i + 0.03), 0.94, 0.94,
                                   facecolor=colour[s],
                                   edgecolor="#d9d9d9" if s == "" else SURFACE,
                                   linewidth=1.2, zorder=3))
            ax.text(j + 0.5, i + 0.5, glyph[s], ha="center", va="center",
                    fontsize=10, color=text[s], zorder=4,
                    fontweight="bold" if s == "r" else "regular")
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))])
    ax.set_xticklabels(cols, rotation=0, ha="center", color=INK, fontsize=9.5)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks([i + 0.5 for i in range(len(rows))])
    ax.set_yticklabels(rows, color=INK, fontsize=9.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("R = reported by the repo    d = derived here    "
                 "\u2013 = not applicable to the task",
                 loc="left", pad=30, fontsize=10, color=SUBTLE)
    return _save(fig, out_dir, "fig7_availability", show)
