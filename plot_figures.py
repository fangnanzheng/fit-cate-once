"""Render the 22 paper panels from the experiment tables in results/."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "figures"

BLUE = "tab:blue"
GRAY = "gray"
INK = "#252C32"
FIGURE_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": "#515B63",
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.grid.which": "major",
    "grid.color": "#E1E3E5",
    "grid.linewidth": 0.72,
    "grid.linestyle": "-",
}

BAR_FIGSIZE = (14, 7)
BAR_LEGEND = dict(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=True, fontsize=15)


def method_style(method: str) -> tuple[str, str, str, str]:
    return {
        "RV": ("RT(CATE)", BLUE, "o", "-"),
        "RC": ("RT(CATE)", BLUE, "o", "-"),
        "CATE": ("RT(CATE)", BLUE, "o", "-"),
        "CA": ("RT(CA)", "tab:orange", "^", "--"),
        "DM": ("RT(DM)", "tab:green", "s", "-."),
        "SS": ("RT(SS)", GRAY, "D", ":"),
    }[method]


@mpl.rc_context(FIGURE_STYLE)
def draw_rate_lines(
    summary: pd.DataFrame,
    methods: list[str],
    x_column: str,
    output_file: Path,
    *,
    size_plot: bool,
    y_limits: tuple[float, float],
) -> None:
    fig, axis = plt.subplots(figsize=(7, 7), layout="constrained")
    x_values = sorted(summary[x_column].unique())
    for method in methods:
        label, color, marker, line = method_style(method)
        part = summary.loc[summary["method"].eq(method)].sort_values(x_column)
        x = part[x_column].to_numpy()
        axis.fill_between(
            x,
            part["lower"].to_numpy(),
            part["upper"].to_numpy(),
            color=color,
            alpha=0.15,
            linewidth=0,
        )
        axis.plot(
            x,
            part["rate"],
            label=label,
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=2.2,
            markersize=8,
            markerfacecolor=color,
            markeredgewidth=1.8,
        )
    if size_plot:
        axis.axhline(0.1, color="black", linestyle="--", linewidth=2)
    axis.set_xticks(x_values)
    axis.set_xlabel("Lag size" if x_column == "lag" else "N", fontsize=24, labelpad=10)
    axis.set_ylabel("Type I error rate" if size_plot else "Power", fontsize=24, labelpad=10)
    axis.set_ylim(*y_limits)
    axis.tick_params(axis="both", labelsize=24)
    axis.legend(loc="upper left", frameon=False, fontsize=18)
    fig.savefig(output_file, dpi=300)
    plt.close(fig)


@mpl.rc_context(FIGURE_STYLE)
def draw_subgroup_power(summary: pd.DataFrame, output_file: Path) -> None:
    methods = ["RV", "CA", "DM", "SS"]
    groups = [1, 2, 3, 4, 5]
    x = np.arange(len(groups))
    width = 0.82 / len(methods)

    fig, axis = plt.subplots(figsize=BAR_FIGSIZE)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.96)
    for index, method in enumerate(methods):
        label, color, _, _ = method_style(method)
        part = summary.loc[summary["method"].eq(method)].set_index("subgroup").loc[groups]
        offset = (index - (len(methods) - 1) / 2) * width
        axis.bar(
            x + offset,
            part["rate"],
            yerr=2 * part["mcse"],
            width=width,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=1.6,
            ecolor=GRAY,
            capsize=4,
            error_kw={"elinewidth": 1.4},
        )
    axis.set_xticks(x, groups)
    axis.set_xlabel("Subgroup", fontsize=18, labelpad=10)
    axis.set_ylabel("Power", fontsize=18, labelpad=10)
    axis.set_ylim(0, 0.6)
    axis.set_yticks(np.arange(7) / 10)
    axis.tick_params(axis="both", labelsize=14)
    axis.legend(**BAR_LEGEND)
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Each CSV holds one panel. The t=1 and Fisher-combined lag tests have separate tables.
SIMULATED_FIGURES = (
    ("static/global/size.csv", "fig1_global_size_static.pdf", "N"),
    ("static/global/power.csv", "fig2_global_power_static.pdf", "N"),
    ("static/subgroups/power.csv", "fig3_subgroup_power_static.pdf", "subgroup"),
    ("lagged/time-lags/size.csv", "fig4_time-lag_size_lagged.pdf", "lag"),
    ("lagged/time-lags/power.csv", "fig5_time-lag_size_lagged.pdf", "lag"),
    ("lagged/lags/size.csv", "fig6_lag_size_lagged.pdf", "N"),
    ("lagged/lags/power.csv", "fig7_lag_power_lagged.pdf", "N"),
)


def draw_simulated_figures(results_dir: Path, output_dir: Path, panels=SIMULATED_FIGURES) -> list[Path]:
    outputs = []
    for relative, filename, x_column in panels:
        summary = pd.read_csv(results_dir / relative, float_precision="round_trip")
        output_file = output_dir / filename
        if x_column == "subgroup":
            draw_subgroup_power(summary, output_file)
        else:
            size_plot = relative.endswith("/size.csv")
            methods = ["RV" if relative.startswith("static/") else "RC", "CA", "DM", "SS"]
            limits = (min(-0.05, summary.lower.min() - 0.01),
                      max(0.55 if size_plot else 1.05, summary.upper.max() + 0.01))
            draw_rate_lines(summary, methods, x_column, output_file, size_plot=size_plot, y_limits=limits)
        outputs.append(output_file)
    return outputs


@mpl.rc_context(FIGURE_STYLE)
def draw_consistency(
    branch: str, output_file: Path, results_dir: Path = RESULTS / "consistency"
) -> None:
    summary = pd.read_csv(results_dir / branch / "convergence.csv", float_precision="round_trip").sort_values("N")

    fig, axis = plt.subplots(figsize=(7, 7))
    axis.plot(
        summary["N"],
        summary["mean_nmse"],
        color=BLUE,
        marker="o",
        linewidth=2.2,
        markersize=8,
        markerfacecolor=BLUE,
        markeredgewidth=1.8,
    )
    axis.set_xticks([10000, 20000])
    axis.set_xlabel("N", fontsize=24)
    axis.set_ylabel("NMSE", fontsize=24)
    axis.tick_params(axis="both", labelsize=24)
    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)


@mpl.rc_context(FIGURE_STYLE)
def draw_warm_start(output_file: Path, results_dir: Path = RESULTS / "consistency") -> None:
    summary = pd.read_csv(results_dir / "start" / "convergence.csv")
    styles = {
        "warm_start": ("Ours", BLUE, "o", "-"),
        "direct_from_scratch": ("R-learner", "tab:purple", "v", "--"),
    }

    fig, axis = plt.subplots(figsize=(7, 7))
    for method in ["warm_start", "direct_from_scratch"]:
        label, color, marker, line = styles[method]
        part = summary.loc[summary["method"].eq(method)].sort_values("M")
        axis.plot(
            part["M"],
            part["mean_nmse"],
            label=label,
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=2.2,
            markersize=8,
            markerfacecolor=color,
            markeredgewidth=1.8,
        )
    axis.set_xticks([1600, 3200])
    axis.set_xlabel("M", fontsize=24)
    axis.set_ylabel("NMSE", fontsize=24)
    axis.tick_params(axis="both", labelsize=24)
    axis.legend(loc="upper right", frameon=False, fontsize=18)
    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)


CHICAGO_GROUP_LABELS = {
    "Asian/Pacific Islander": "Asian/Pacific\nIslander",
    "Black": "Black",
    "Hispanic": "Hispanic",
    "Native American/Alaskan Native": "Native American/\nAlaskan Native",
    "White": "White",
}


@mpl.rc_context(FIGURE_STYLE)
def draw_chicago_panel(
    rows: pd.DataFrame, labels: list[str], x_label: str, output_file: Path, *, title: str,
) -> None:
    methods = ("CATE", "CA", "DM", "SS")
    fig, axis = plt.subplots(figsize=BAR_FIGSIZE)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.90)
    x = np.arange(len(labels))
    width = .8 / len(methods)
    for index, method in enumerate(methods):
        label, color, _, _ = method_style(method)
        offset = (index - (len(methods) - 1) / 2) * width
        axis.bar(x + offset, rows[label], width=width, label=label, color=color,
                 edgecolor="black", linewidth=1.6)

    axis.margins(x=.04)
    axis.set_ylim(0, 1.05)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_xticks(x, labels)
    axis.tick_params(axis="both", labelsize=14)
    axis.tick_params(axis="x", length=0, pad=5)
    axis.set_ylabel(r"$p$-value", fontsize=18, labelpad=10)
    axis.set_xlabel(x_label, fontsize=18, labelpad=10)
    axis.set_title(title, fontsize=20, pad=12)
    axis.legend(**BAR_LEGEND)
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_chicago_figures(results_file: Path, output_dir: Path) -> list[Path]:
    table = pd.read_csv(results_file).set_index(["outcome", "family", "hypothesis"]).sort_index()
    output_dir.mkdir(parents=True, exist_ok=True)
    quarter_labels = {"Q1": "Jan–Mar", "Q2": "Apr–Jun", "Q3": "Jul–Sep", "Q4": "Oct–Dec"}
    outputs = []
    outcomes = (
        (10, "complaints", "Complaints"),
        (12, "sustained", "Sustained or settled complaints"),
        (14, "force", "Use of force"),
    )
    for number, outcome, title in outcomes:
        subgroup_rows = table.loc[(outcome, "Race subgroup")].loc[list(CHICAGO_GROUP_LABELS)]
        subgroup_path = output_dir / f"fig{number}_chicago_subgroups_{outcome}.pdf"
        draw_chicago_panel(
            subgroup_rows, list(CHICAGO_GROUP_LABELS.values()), "Race/ethnicity group", subgroup_path, title=title,
        )
        cohort_rows = table.loc[(outcome, "Lag one")]
        cohort_labels = [f"{quarter_labels[quarter]}\n{year}"
                         for year, quarter, _ in map(str.split, cohort_rows.index)]
        cohort_path = output_dir / f"fig{number + 1}_chicago_cohorts_{outcome}.pdf"
        draw_chicago_panel(cohort_rows, cohort_labels, "Training cohort", cohort_path, title=title)
        outputs.extend((subgroup_path, cohort_path))
    return outputs


def draw_design_figures(results_dir: Path, output_dir: Path) -> list[Path]:
    """Use the main size/power style with the interval bounds in the saved tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for design, first_figure in (("parallel", 16), ("two_period_crossover", 18), ("repeated_crossover", 20)):
        for figure, measure in enumerate(("size", "power"), start=first_figure):
            summary = pd.read_csv(results_dir / design / f"{measure}.csv", float_precision="round_trip")
            output_file = output_dir / f"fig{figure}_global_{measure}_{design}.pdf"
            size_plot = measure == "size"
            draw_rate_lines(
                summary, ["CATE", "CA", "DM", "SS"], "N", output_file,
                size_plot=size_plot, y_limits=(-0.05, 0.55) if size_plot else (-0.05, 1.05),
            )
            outputs.append(output_file)
    return outputs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS, help="Directory containing the four experiment outputs")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Figure directory (default: figures/)")
    parser.add_argument("--dry-run", action="store_true", help="Render the first figure as an environment check.")
    args = parser.parse_args(argv)
    results_dir = args.results_dir
    output_dir = args.output.resolve()
    panels = SIMULATED_FIGURES
    if args.dry_run:
        output_dir = output_dir.parent / "dry_run" / output_dir.name
        panels = panels[:1]
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = draw_simulated_figures(results_dir / "simulated", output_dir, panels)
    if args.dry_run:
        print(f"Rendered {outputs[0]}")
        return

    consistency = results_dir / "consistency"
    draw_consistency("nonparametric", output_dir / "fig8_consistency_nonparametric.pdf", consistency)
    draw_warm_start(output_dir / "fig9_consistency_warm-start.pdf", consistency)
    draw_chicago_figures(results_dir / "real/Chicago.csv", output_dir)
    draw_design_figures(results_dir / "designs", output_dir)
    draw_consistency("parametric", output_dir / "fig22_consistency_parametric.pdf", consistency)
    print(f"Rendered 22 PDFs in {output_dir}")


if __name__ == "__main__":
    main()
