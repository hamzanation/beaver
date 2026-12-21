"""Build the paper's figures from the repo's result tables.

Run from anywhere with the repo venv:
    beaver-eval/Scripts/python.exe papers/intial_writeup/make_figures.py

Writes vector PDFs to FIGURES/beaver/ at print size (ACL column = 3.3in, text
width = 6.9in), so the font sizes set here are the sizes on the page. Figures have
no titles: the LaTeX captions carry that job.

Scoring conventions (also stated in the paper):
  corrected = HTML entities unescaped before execution (summary_ex_acc_sanitized.json),
              and for Haiku 4.5 at setting 2 the re-run with a larger token cap.
  The reasoning and convergence tables use the same corrected labels (BEAVER_LABELS=corrected).
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reasoning_analysis"))
from src import move_taxonomy as mt  # noqa: E402
from src import viz_common as vc  # noqa: E402
from src.figures_moves import MOVE_COLORS  # noqa: E402

OUT = Path(__file__).resolve().parent / "FIGURES" / "beaver"
OUT.mkdir(parents=True, exist_ok=True)
TABLES = ROOT / "reasoning_analysis" / "outputs" / "tables"
RUNS = ROOT / "eval" / "unified-output" / "fewshot"

COLUMN, WIDE = 3.3, 6.9
INK, INK2, MUTED, GRID, AXIS = vc.INK_PRIMARY, vc.INK_SECONDARY, vc.INK_MUTED, vc.GRIDLINE, vc.AXIS
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

# (model id, label, brand, tier); tier order follows model_pricing.csv within brand.
CURRENT = [
    ("claude-haiku-4-5", "Haiku 4.5", "anthropic", "small"),
    ("claude-sonnet-5", "Sonnet 5", "anthropic", "mid"),
    ("claude-opus-5", "Opus 5", "anthropic", "large"),
    ("gpt-5.6-luna", "Luna", "openai", "small"),
    ("gpt-5.6-terra", "Terra", "openai", "mid"),
    ("gpt-5.6-sol", "Sol", "openai", "large"),
]
PRIOR = [
    ("claude-haiku-4-5", "Haiku 4.5", "anthropic", "small"),
    ("claude-sonnet-4-5", "Sonnet 4.5", "anthropic", "mid"),
    ("gpt-5.4-mini", "GPT-5.4-mini", "openai", "small"),
    ("gpt-5.5", "GPT-5.5", "openai", "large"),
]
IDS = [m[0] for m in CURRENT]
LABEL = {m[0]: m[1] for m in CURRENT}
COLOR = {m[0]: vc.model_color(m[2], m[3]) for m in CURRENT}
PRETTY_BRAND = {"anthropic": "Anthropic", "openai": "OpenAI"}


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, length=2.5)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return 100 * (c - h), 100 * (c + h)


def exact(path):
    return json.load(open(path))["metrics"]["exact_matches"]


def one(pattern):
    hits = sorted(glob.glob(str(RUNS / pattern)))
    if len(hits) != 1:
        raise RuntimeError(f"{pattern}: expected 1 match, got {len(hits)}")
    return hits[0]


def fig_accuracy():
    """(a) hints vs. accuracy on prior-generation models; (b) what the scoring fixes changed."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.25), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.34})

    offsets = np.linspace(-0.045, 0.045, len(PRIOR))
    end = {}
    for (mid, lab, brand, tier), off in zip(PRIOR, offsets):
        k = [exact(one(f"20260731/{mid}-beaver-dw-setting{s}-log-*/summary_ex_acc_sanitized.json")) for s in range(3)]
        x = np.arange(3) + off
        lo, hi = zip(*[wilson(v, 100) for v in k])
        col = vc.model_color(brand, tier)
        a.vlines(x, lo, hi, color=col, linewidth=0.7, alpha=0.55, zorder=2)
        a.plot(x, k, color=col, linewidth=1.5, marker="o", markersize=4, markeredgecolor="white",
               markeredgewidth=0.7, zorder=3, label=lab)
        end[lab] = k[2]
    style(a)
    a.set_xticks(range(3))
    a.set_xticklabels(["S0: question\n+ schema", "S1: + gold tables,\ncolumns, joins", "S2: + domain know.,\ndecomposition"])
    a.set_ylabel("Execution accuracy (%)")
    a.set_ylim(0, 40)
    a.set_xlim(-0.2, 2.2)
    a.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.6, columnspacing=1)
    a.set_title("(a) Study 1: hint level", loc="left", fontsize=8, color=INK)

    y = np.arange(len(CURRENT))[::-1]
    for yi, (mid, lab, brand, tier) in zip(y, CURRENT):
        orig = exact(one(f"{mid}-beaver-dw-setting2-log-*/summary_ex_acc.json"))
        if mid == "claude-haiku-4-5":
            fix = exact(one(f"20261009_harness_fix/{mid}-*/summary_ex_acc_sanitized.json"))
        else:
            fix = exact(one(f"{mid}-beaver-dw-setting2-log-*/summary_ex_acc_sanitized.json"))
        col = vc.model_color(brand, tier)
        lo, hi = wilson(fix, 100)
        b.hlines(yi, lo, hi, color=col, linewidth=0.8, alpha=0.5, zorder=1)
        b.plot([orig, fix], [yi, yi], color=INK2, linewidth=1, zorder=2)
        b.scatter([orig], [yi], s=20, facecolor="white", edgecolor=col, linewidth=1, zorder=3)
        b.scatter([fix], [yi], s=24, color=col, edgecolor="white", linewidth=0.5, zorder=4)
        text = f"{fix}" if orig == fix else f"{orig}→{fix}"
        b.annotate(text, (hi, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
        print(f"  S2 {lab}: as scored {orig}, corrected {fix}")
    style(b, grid="x")
    b.set_yticks(y)
    b.set_yticklabels([m[1] for m in CURRENT])
    b.set_xlim(0, 56)
    b.set_xlabel("Execution accuracy (%), S2")
    b.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="as scored"),
        Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="corrected"),
    ], frameon=False, loc="lower right", handletextpad=0.2)
    b.set_title("(b) Study 2: models at S2", loc="left", fontsize=8, color=INK)
    save(fig, "accuracy")


def load_outcomes():
    cl = pd.read_csv(TABLES / "convergence_answer_clusters_unescaped.csv")
    out = pd.read_csv(TABLES / "convergence_prediction_outcomes_unescaped.csv")
    cl = cl.merge(out[["model", "instance_id", "error_type"]], on=["model", "instance_id"])
    cl["failed"] = cl.error_type.isin(["exec_error", "timeout", "no_prediction"])
    cl["group"] = cl.groupby(["instance_id", "cluster"]).model.transform("size")
    cl.loc[cl.failed, "group"] = 0
    return cl


GREEN = "#1baf7a"
RAMP = {1: "#dcdad3", 2: "#b9b2e3", 3: "#8a7fd0", 4: "#6455bd", 5: "#4a3aa7", 6: "#2e2378"}


def fig_answer_groups():
    cl = load_outcomes()
    wrong = cl[~cl.correct]
    per = pd.DataFrame({"n": cl.groupby("instance_id").correct.sum(),
                        "m": wrong.groupby("instance_id").group.max()}).fillna(0)
    cols = per.sort_values(["n", "m"], ascending=False).index.tolist()
    cell = cl.set_index(["model", "instance_id"])

    fig, ax = plt.subplots(figsize=(WIDE, 1.75))
    for xi, iid in enumerate(cols):
        for yi, m in enumerate(IDS[::-1]):
            r = cell.loc[(m, iid)]
            if r.correct:
                fc, ec = GREEN, "white"
            elif r.group == 0:
                fc, ec = "white", MUTED
            else:
                fc, ec = RAMP[int(r.group)], "white"
            ax.add_patch(plt.Rectangle((xi + .08, yi + .08), .84, .84, facecolor=fc, edgecolor=ec, linewidth=.35))
    nc = per.loc[cols, "n"].values
    cuts = [0] + [i for i in range(1, len(nc)) if nc[i] != nc[i - 1]] + [len(nc)]
    for s, e in zip(cuts[:-1], cuts[1:]):
        if s:
            ax.axvline(s, color=INK2, linewidth=.6)
        ax.text((s + e) / 2, 6.15, f"{int(nc[s])}/6 solved ({e - s})" if e - s > 12 else f"{int(nc[s])}/6\n({e - s})",
                ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(0, 6)
    ax.set_yticks(np.arange(6) + .5)
    ax.set_yticklabels([LABEL[m] for m in IDS[::-1]])
    ax.set_xticks([])
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(fc=GREEN, label="correct"), Patch(fc=RAMP[1], label="wrong, unique")]
    handles += [Patch(fc=RAMP[k], label=f"wrong, shared by {k}") for k in range(2, 7)]
    handles += [Patch(fc="white", ec=MUTED, lw=.5, label="failed / none")]
    ax.legend(handles=handles, frameon=False, ncol=8, loc="upper center", bbox_to_anchor=(.5, -.02),
              handlelength=1, handletextpad=.35, columnspacing=.9, fontsize=6.5)
    save(fig, "answer_groups")


def fig_shared_wrong():
    cl = load_outcomes()
    pairs = pd.read_csv(TABLES / "convergence_pairs_unescaped.csv")
    ran = set(map(tuple, cl.loc[~cl.failed, ["model", "instance_id"]].values))
    w = pairs[pairs.pair_kind.str.startswith("both_wrong")]
    w = w[[(a, i) in ran and (b, i) in ran for a, b, i in zip(w.model_a, w.model_b, w.instance_id)]]

    n = len(IDS)
    fig, ax = plt.subplots(figsize=(COLUMN, 2.5))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("v", ["#f3f1fb", "#4a3aa7"])
    grid = np.full((n - 1, n - 1), np.nan)
    for i in range(1, n):
        for j in range(i):
            a, b = IDS[i], IDS[j]
            g = w[((w.model_a == a) & (w.model_b == b)) | ((w.model_a == b) & (w.model_b == a))]
            k, t = int(g.same_answer.sum()), len(g)
            grid[i - 1, j] = k / t
            ax.text(j, i - 1, f"{100 * k / t:.0f}%\n{k}/{t}", ha="center", va="center", fontsize=6.3,
                    linespacing=.95, color="white" if k / t > .3 else INK)
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=.5, aspect="auto")
    ax.set_xticks(range(n - 1))
    ax.set_xticklabels([LABEL[m] for m in IDS[:-1]], rotation=30, ha="right")
    ax.set_yticks(range(n - 1))
    ax.set_yticklabels([LABEL[m] for m in IDS[1:]])
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    # Outline the within-brand cells so brand structure doesn't rely on color.
    for (x0, y0, wd, ht) in [(-.5, -.5, 1, 1), (-.5, .5, 2, 1), (2.5, 2.5, 1, 1), (2.5, 3.5, 2, 1)]:
        ax.add_patch(plt.Rectangle((x0, y0), wd, ht, fill=False, ec=INK, lw=.9, zorder=5))
    cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02)
    cb.set_label("same wrong result / both wrong and ran", fontsize=6.5, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, colors=INK2, length=2)
    save(fig, "shared_wrong")


def boot_ci(v, n=2000, seed=42):
    v = np.asarray(v, float)
    r = np.random.RandomState(seed)
    means = v[r.randint(0, len(v), (n, len(v)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def fig_style():
    m = pd.read_csv(TABLES / "master_analysis_table.csv")
    panels = [("n_words", "Words per trace\n(median, IQR)", True),
              ("first_person_per_100w", "First-person words\nper 100 words", False),
              ("hedging_per_100w", "Hedges\nper 100 words", False),
              ("grounding_rate_per_100w", "Prompt-vocabulary\nshare (%)", False)]
    fig, axes = plt.subplots(1, 4, figsize=(WIDE, 1.75), gridspec_kw={"wspace": .52})
    x = np.arange(6)
    for ax, (col, ylab, med) in zip(axes, panels):
        for xi, mid in zip(x, IDS):
            v = m.loc[m.model == mid, col].dropna().values
            if med:
                c, (lo, hi) = np.median(v), np.percentile(v, [25, 75])
            else:
                c = v.mean()
                lo, hi = boot_ci(v)
            ax.bar(xi, c, width=.68, color=COLOR[mid], zorder=2)
            ax.vlines(xi, lo, hi, color=INK, linewidth=.7, zorder=3)
        ax.axvline(2.5, color=AXIS, linewidth=.6, ls=(0, (3, 2)))
        style(ax)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[i].replace(" 4.5", "").replace(" 5", "") for i in IDS], rotation=45, ha="right",
                           rotation_mode="anchor", fontsize=6.8)
        ax.set_ylabel(ylab, fontsize=7.2, linespacing=.95)
        top = ax.get_ylim()[1]
        ax.text(1, top * 1.02, "Anthropic", ha="center", va="bottom", fontsize=6.8, color=INK2)
        ax.text(4, top * 1.02, "OpenAI", ha="center", va="bottom", fontsize=6.8, color=INK2)
    save(fig, "style_profile")


def fig_moves():
    d = pd.read_csv(TABLES / "move_distribution_by_model.csv").set_index("model")
    order = ["human"] + IDS
    names = {"human": "Human (n=5)", **LABEL}
    y = np.array([6.35, 5, 4, 3, 2, 1, 0], float)
    fig, ax = plt.subplots(figsize=(COLUMN, 2.5))
    left = np.zeros(len(order))
    for mv in mt.MOVES:
        share = 100 * d.loc[order, mv].values
        ax.barh(y, share, left=left, color=MOVE_COLORS[mv], height=.72, edgecolor="white", linewidth=.6,
                label=mv.replace("_", " "), zorder=2)
        left += share
    ax.annotate(f"{100 * d.loc['human', 'restate']:.0f}%", (100 * d.loc['human', 'restate'] / 2, y[0]),
                ha="center", va="center", fontsize=7, color="white")
    style(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(y)
    ax.set_yticklabels([names[m] for m in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of trace sentences (%)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.42, -.2), handlelength=1,
              handletextpad=.35, columnspacing=.8, fontsize=6.5)
    save(fig, "moves")


def fig_contrasts():
    panels = [("trace_cosine", "Trace embedding cosine\n(right = more alike)"),
              ("move_js", "Move-mix JS divergence\n(left = more alike)"),
              ("table_jaccard", "Tables in final SQL, Jaccard\n(right = more alike)")]
    comps = ["same_answer vs diff_answer (any)", "same_vs_diff_answer (both wrong)", "both_correct vs both_wrong"]
    labels = ["same − different\nanswer", "same wrong −\ndifferent wrong", "both correct −\nboth wrong"]
    data = {v: pd.read_csv(TABLES / f"convergence_contrasts_{v}.csv").set_index(["metric", "comparison"])
            for v in ("unescaped",)}
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 1.65), sharey=True, gridspec_kw={"wspace": .1})
    y = np.arange(3)[::-1]
    for ax, (metric, xl) in zip(axes, panels):
        for v, off, filled in (("unescaped", 0, True),):
            d = data[v].loc[[(metric, c) for c in comps]]
            ax.errorbar(d.mean_diff, y + off, xerr=[d.mean_diff - d.ci_low, d.ci_high - d.mean_diff], fmt="none",
                        ecolor=MUTED, elinewidth=.8, capsize=1.5, capthick=.6, zorder=3)
            ax.scatter(d.mean_diff, y + off, s=13, linewidth=.8, zorder=4, edgecolor=INK,
                       facecolor=INK if filled else "white")
            if filled:
                for yi, (_, r) in zip(y, d.iterrows()):
                    ax.annotate(f"n={int(r.n_instances)}", (r.ci_high, yi + off), xytext=(2, 0),
                                textcoords="offset points", va="center", fontsize=5.8, color=INK2)
        ax.axvline(0, color=INK2, linewidth=.7, zorder=1)
        style(ax, grid="x")
        ax.set_xlabel(xl, fontsize=7.2, linespacing=.95)
        ax.margins(x=.16)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=7, linespacing=.95)
    axes[0].set_ylim(-.5, 2.5)
    save(fig, "similarity_contrasts")


def fig_case_studies():
    labels = pd.read_csv(TABLES / "move_labels_per_sentence.csv")
    cl = pd.read_csv(TABLES / "convergence_answer_clusters_unescaped.csv").set_index(["instance_id", "model"])
    cases = [("dw_1191", "dw_1191: all six correct"), ("dw_1737", "dw_1737: all six wrong")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.85), sharey=True, gridspec_kw={"wspace": .32})
    y = np.arange(6)[::-1]
    for ax, (iid, title) in zip(axes, cases):
        c = labels[labels.instance_id == iid].groupby("model").predicted_move.value_counts().unstack(fill_value=0)
        c = c.reindex(IDS).fillna(0)
        tot = c.sum(axis=1).values
        left = np.zeros(6)
        for mv in mt.MOVES:
            s = 100 * c[mv].values / np.where(tot == 0, 1, tot) if mv in c else np.zeros(6)
            ax.barh(y, s, left=left, color=MOVE_COLORS[mv], height=.72, edgecolor="white", linewidth=.5,
                    label=mv.replace("_", " "), zorder=2)
            left += s
        for yi, m, t in zip(y, IDS, tot):
            r = cl.loc[(iid, m)]
            same = int((cl.loc[iid].cluster == r.cluster).sum())
            tag = "" if r.correct else (f", shared by {same}" if same > 1 else ", unique")
            ax.annotate(f"{int(t)} sent.{tag}", (100, yi), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=6.3, color=INK2)
        style(ax, grid=None)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of trace sentences (%)", fontsize=7.2)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[m] for m in IDS])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=8, loc="upper center", bbox_to_anchor=(.5, -.1), handlelength=1,
               handletextpad=.35, columnspacing=.9, fontsize=6.5)
    save(fig, "case_studies")


def fig_pretest():
    """Pre-test estimate vs. full-run accuracy; holdout runs coloured by setting."""
    v = pd.read_csv(ROOT / "eval" / "pretest" / "validation.csv")
    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    lim = 42
    ax.plot([0, lim], [0, lim], color=AXIS, linewidth=.7, ls=(0, (3, 2)), zorder=1)
    ax.axvline(10, color=GRID, linewidth=.8, zorder=0)
    ax.axhline(10, color=GRID, linewidth=.8, zorder=0)
    ax.text(10.6, lim - 1.5, "ready threshold", fontsize=6.3, color=INK2, va="top")
    set_col = {0: "#b9b2e3", 1: "#8a7fd0", 2: "#2e2378"}
    hold = v[v.role == "holdout"]
    for s in (0, 1, 2):
        d = hold[hold.setting == s]
        ax.scatter(100 * d.predicted_acc, 100 * d.actual_acc, s=22, color=set_col[s], edgecolor="white",
                   linewidth=.5, zorder=3, label=f"held out, S{s}")
    cal = v[v.role == "calibration"]
    ax.scatter(100 * cal.predicted_acc, 100 * cal.actual_acc, s=22, facecolor="white", edgecolor=INK2,
               linewidth=.8, zorder=2, label="calibration (Study 2)")
    style(ax, grid=None)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Estimate from 15 questions (%)")
    ax.set_ylabel("Full 100-question accuracy (%)")
    ax.legend(frameon=False, loc="lower right", handletextpad=.2, fontsize=6.5)
    mae = 100 * hold.abs_err.mean()
    print(f"  pretest holdout MAE {mae:.1f}, worst {100 * hold.abs_err.max():.1f}, verdict agree "
          f"{(hold.ready_predicted == hold.ready_actual).sum()}/{len(hold)}")
    save(fig, "pretest")


def report_numbers():
    cl = load_outcomes()
    n = cl.groupby("instance_id").correct.sum()
    z = cl[cl.instance_id.isin(n[n == 0].index) & ~cl.failed]
    g = z.groupby(["instance_id", "cluster"]).model.transform("size")
    print(f"all-wrong problems: {(n == 0).sum()}; executed {len(z)}; shared with another model {(g > 1).sum()} "
          f"({100 * (g > 1).mean():.1f}%)")
    w = cl[(~cl.correct) & ~cl.failed]
    g = w.groupby(["instance_id", "cluster"]).model.transform("size")
    print(f"all problems: executed wrong {len(w)}; shared {(g > 1).sum()} ({100 * (g > 1).mean():.1f}%)")


if __name__ == "__main__":
    fig_accuracy()
    fig_answer_groups()
    fig_shared_wrong()
    fig_style()
    fig_moves()
    fig_contrasts()
    fig_case_studies()
    fig_pretest()
    report_numbers()
