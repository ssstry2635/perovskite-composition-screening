"""Render manuscript figures from official data and experiment records."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from data_utils import ROOT, RESULTS, load, save_json

OUT = ROOT / "figures"
NAVY, BLUE, TEAL, ORANGE = "#182D47", "#176BA0", "#108376", "#B85C24"
GRAY, GRID, PALE = "#546679", "#E2E9EF", "#F0F5F9"
CASES = [(2, "full"), (2, "blind"), (3, "full"), (3, "blind")]
LABELS = [f"Q{p} {pool}" for p, pool in CASES]
STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "mathtext.fontset": "dejavusans",
         "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": "#8A9CAF",
         "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
         "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10,
         "axes.labelsize": 9, "axes.axisbelow": True, "grid.color": GRID,
         "grid.linewidth": .65, "legend.frameon": False, "legend.fontsize": 8,
         "xtick.major.size": 3, "ytick.major.size": 3, "pdf.fonttype": 42, "svg.fonttype": "none"}


def panel(ax, letter, title, grid="y"):
    ax.set_title(f"{letter}  {title}", loc="left", pad=8)
    if grid:
        ax.grid(axis=grid)


def save(fig, stem):
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=300)
    plt.close(fig)


def roadmap():
    fig, ax = plt.subplots(figsize=(7.25, 2.58), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 5.05))
    ax.axis("off")
    boxes = [(.12, 3.28, "Allowed compositions", "Composition pool and descriptors", BLUE),
             (4.22, 3.28, "Exact seed scores", r"Second-lowest score sets $U$", BLUE),
             (8.32, 3.28, "Partial tree pruning", r"Discard if $L(x)>U+\tau$", BLUE),
             (.12, .46, "Certify both answers", "Check the full-score minima", TEAL),
             (4.22, .46, "Joint 8-bit QUBO", "Decode the Kaiwu return", TEAL),
             (8.32, .46, "Score the survivors", "Retain finalists for both tasks", TEAL)]
    for x, y, title, subtitle, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 3.53, 1.14, boxstyle="round,pad=.10,rounding_size=.12",
                                   facecolor=PALE, edgecolor=color, lw=1.1))
        ax.text(x+1.765, y+.76, title, ha="center", va="center", weight="bold")
        ax.text(x+1.765, y+.32, subtitle, ha="center", va="center", color=GRAY, fontsize=8)
    for start, stop in [((3.78, 3.85), (4.08, 3.85)), ((7.9, 3.85), (8.18, 3.85)),
                        ((10.09, 3.09), (10.09, 1.79)), ((8.17, 1.03), (7.92, 1.03)),
                        ((4.07, 1.03), (3.78, 1.03))]:
        ax.add_patch(FancyArrowPatch(start, stop, arrowstyle="-|>", mutation_scale=10, color=GRAY, lw=1.1))
    save(fig, "fig_roadmap")


def distributions():
    cohorts = [("Training", load("02_castelli_train.csv"), BLUE, "-"),
               ("Validation", load("03_castelli_val.csv"), ORANGE, "--")]
    bins = np.arange(0, max(frame.V.max() for _, frame, _, _ in cohorts) + 4, 4)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.25, 2.77), layout="constrained")
    panel(a, "a", "Distribution over all labeled rows")
    panel(b, "b", "Cumulative lower tail")
    for name, frame, color, ls in cohorts:
        counts, edges = np.histogram(frame.V, bins=bins)
        a.stairs(100 * counts / len(frame), edges, color=color, ls=ls, lw=1.55,
                 label=f"{name} ($n={len(frame):,}$)")
        v = np.sort(frame.V.to_numpy())
        b.step(np.r_[0, v], np.arange(len(v)+1)/len(v), where="post", color=color, ls=ls, lw=1.55)
    a.set(xlabel="Observed violation $V$", ylabel="Rows per bin (%)")
    a.legend(loc="upper right")
    b.axvspan(0, 1, color=PALE)
    b.axvline(1, color=GRAY, lw=.7, ls=":")
    b.set(xlabel="Observed violation $V$", ylabel="Cumulative share", xlim=(0, 10), ylim=(0, .06))
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.text(.96, .06, "83 training and 27 validation\nrows below $V=1$", ha="right", va="bottom",
           fontsize=8, transform=b.transAxes, color=GRAY)
    save(fig, "fig_target_distribution")


def prediction_density(v, comparison):
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.88), layout="constrained", sharex=True, sharey=True)
    extent = (0, 5, 0, 5)
    collections = []
    for ax, letter, name, title in zip(axes, "ab", ("ridge_log", "blend"), ("Additive ridge", "Selected ensemble")):
        panel(ax, letter, title, grid=None)
        density = ax.hexbin(np.log1p(v.V), np.log1p(v[name]), gridsize=34, extent=extent,
                            cmap="Blues", mincnt=1, linewidths=0.)
        collections.append(density)
        ax.plot([0, 5], [0, 5], ls="--", color=ORANGE, lw=1.15)
        ax.text(.04, .93, f"RMSE = {comparison.loc[name, 'rmse']:.3f}", transform=ax.transAxes, va="top",
                bbox={"facecolor": "white", "edgecolor": GRID, "pad": 3}, fontsize=8)
        ax.set(xlabel=r"Observed $\ln(1+V)$", xlim=(0, 5), ylim=(0, 5), xticks=range(6), yticks=range(6))
    axes[0].set_ylabel(r"Predicted $\ln(1+\widehat V)$")
    shared = LogNorm(vmin=1, vmax=max(np.max(points.get_array()) for points in collections))
    for points in collections:
        points.set_norm(shared)
    fig.colorbar(collections[0], ax=axes, pad=.025, label="Validation rows per bin", fraction=.055)
    save(fig, "fig_validation_predictions")


def model_comparison(comp):
    names = {"ridge_log": "Additive ridge", "extra_log": "ExtraTrees", "extra_smooth": "Smoothed ExtraTrees",
             "hgb_log": "HGB", "hgb_weighted": "Weighted HGB", "physics_hgb": "Property HGB", "blend": "Ensemble"}
    comp = comp.sort_values("selection_score", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.57), layout="constrained", sharey=True)
    for ax, letter, col, title, limit, fmt in zip(axes, "ab", ("selection_score", "rmse"),
                                                 ("Ranking score", "Regression error"), (.67, 7.5), (".3f", ".2f")):
        panel(ax, letter, title, grid="x")
        for k, (name, row) in enumerate(comp.iterrows()):
            ax.hlines(k, 0, row[col], color=GRID, lw=1.5)
            ax.scatter(row[col], k, marker="D" if name == "blend" else "o",
                       s=33 if name == "blend" else 20, color=TEAL if name == "blend" else BLUE, zorder=3)
            ax.annotate(format(row[col], fmt), (row[col], k), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set(xlim=(0, limit), xlabel="Mean NDCG@50 and @100" if col == "selection_score" else "Validation RMSE")
    axes[0].set_yticks(range(len(comp)), [names[name] for name in comp.index])
    axes[0].invert_yaxis()
    save(fig, "fig_surrogate_comparison")


def retrieval(v):
    fig, ax = plt.subplots(figsize=(7.25, 2.95), layout="constrained")
    panel(ax, "", "Near-target retrieval at a fixed budget")
    budgets = np.arange(1, 201)
    truth = v.V.to_numpy() < 1
    lo, hi = hypergeom.ppf([.025, .975], len(v), truth.sum(), budgets[:, None]).T
    ax.fill_between(budgets, lo, hi, step="post", color=GRID, label="Random 95% interval")
    ax.plot(budgets, budgets * truth.sum() / len(v), ":", color=GRAY, lw=1.0, label="Random mean")
    for name, color, ls, label in [("blend", BLUE, "-", "Ensemble"), ("physics_hgb", TEAL, "--", "Property HGB"),
                                    ("ridge_log", ORANGE, "-.", "Additive ridge")]:
        hits = np.cumsum(truth[np.argsort(v[name], kind="stable")])[:200]
        ax.step(budgets, hits, where="post", color=color, ls=ls, lw=1.55, label=label)
        if name == "blend":
            ax.scatter(50, hits[49], s=26, color=color, zorder=4)
    ax.axvline(50, color=GRAY, alpha=.55, lw=.75, ls=":")
    ax.set(xlabel="Candidates checked", ylabel=r"Validation hits ($V<1$)", xlim=(0, 200), ylim=(0, 28))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, -.30), fontsize=7.5, columnspacing=1.05)
    save(fig, "fig_budget_retrieval")


def solver_figures():
    x = np.arange(4)
    diagnosis = pd.read_csv(RESULTS / "optimization/precision_energy_diagnosis.csv")
    diff = diagnosis.illegal_zero_state_energy - diagnosis.minimum_legal_quantized_energy
    fig, ax = plt.subplots(figsize=(7.25, 2.25), layout="constrained")
    panel(ax, "", "Energy advantage of an empty selection after rounding", "x")
    ax.axvspan(-175, 0, color="#FAF0E8", zorder=0)
    ax.axvline(0, color=GRAY, lw=.9)
    ax.barh(x, diff, color=[ORANGE if value < 0 else BLUE for value in diff], height=.49)
    ax.set(yticks=x, yticklabels=LABELS, xlabel=r"$E(\emptyset)-\min_{x\ {\rm legal}} E(x)$ (integer energy units)",
           xlim=(-175, max(65, diff.max()+24)))
    ax.invert_yaxis()
    for k, value in enumerate(diff):
        ax.annotate(f"{value:+.0f}", (value, k), xytext=(-5 if value < 0 else 5, 0), textcoords="offset points",
                    ha="right" if value < 0 else "left", va="center", fontsize=8, weight="bold")
    save(fig, "fig_precision_feasibility")



def main():
    validation = pd.read_csv(RESULTS / "problem1/validation_predictions.csv")
    comparison = pd.read_csv(RESULTS / "problem1/model_comparison.csv").set_index("model")
    with plt.rc_context(STYLE):
        roadmap()
        distributions()
        prediction_density(validation, comparison)
        model_comparison(comparison)
        retrieval(validation)
        solver_figures()
    manifest = {
        "fig_roadmap": {
            "source": "paper/main.tex",
            "purpose": "Certified search flow",
        },
        "fig_target_distribution": {
            "source": "02_castelli_train.csv and 03_castelli_val.csv",
            "purpose": "Violation and data-split distributions",
        },
        "fig_surrogate_comparison": {
            "source": "results/problem1/model_comparison.csv",
            "purpose": "Regression and ranking metrics",
        },
        "fig_validation_predictions": {
            "source": "results/problem1/validation_predictions.csv",
            "purpose": "Validation predictions by anion family",
        },
        "fig_budget_retrieval": {
            "source": "results/problem1/validation_predictions.csv",
            "purpose": "Near-target retrieval at different screening budgets",
        },
        "fig_chemistry_validation": {
            "source": "results/problem1/chemistry/validation.csv and grouped_metrics.csv",
            "purpose": "Blended surrogate validation and grouped weight comparison",
        },
        "fig_precision_feasibility": {
            "source": "results/optimization/precision_energy_diagnosis.csv",
            "purpose": "Empty-state and legal-state energies after rounding",
        },
    }
    save_json(OUT / "figure_sources.json", manifest)
    print("Updated figures and figure_sources.json.")


if __name__ == "__main__":
    main()
