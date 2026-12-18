"""Figures for the wing optimization prediction, exploration and regret studies."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .local_prediction_metrics import RUN_LOCAL_SCORE_METRICS
from .surrogate_analysis import METHOD_DISPLAY_NAMES, METHODS


METHOD_COLORS = {
    "Case 1": mpl.colormaps["viridis"](.15),
    "Case 2": mpl.colormaps["viridis"](.50),
}


def apply_figure_style():
    """Apply a shared Matplotlib style to the BO figures."""
    plt.style.use("seaborn-v0_8-whitegrid")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "font.size": 9, "figure.dpi": 120,
        "figure.facecolor": "none", "figure.edgecolor": "none", "axes.facecolor": "none",
        "savefig.transparent": True, "savefig.facecolor": "none", "savefig.edgecolor": "none",
        "pdf.fonttype": 42, "svg.fonttype": "path", "text.usetex": False,
        "axes.titlesize": 10.5, "axes.titleweight": "normal", "axes.labelsize": 9.5,
        "axes.linewidth": .65, "axes.edgecolor": "#555555", "axes.labelcolor": "#333333",
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.color": "#333333", "ytick.color": "#333333", "text.color": "#333333",
        "grid.linewidth": .5, "savefig.bbox": None, "axes.unicode_minus": True,
    })


def save_figure(figure, directory, stem, *, formats=("pdf", "svg", "png"), dpi=300):
    """Write the same figure in each requested format on a transparent background."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        figure.savefig(
            directory / f"{stem}.{extension}", dpi=dpi, transparent=True,
            facecolor="none", edgecolor="none",
        )


def _style_axes(axis, *, vertical_grid=False):
    axis.grid(False, axis="x")
    if vertical_grid:
        axis.grid(True, axis="x", alpha=.12)
    axis.grid(True, axis="y", alpha=.35)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", pad=3)


def _draw_mean_interval(axis, x, mean, low, high, color):
    if np.isfinite([low, high]).all():
        axis.vlines(x, low, high, color=color, linewidth=1.35)
        axis.hlines([low, high], x - .045, x + .045, color=color, linewidth=1.15)
    axis.scatter([x], [mean], color=color, s=24, zorder=3)


def plot_prediction_metrics(
    summary, *, preliminary=False, point_description="3 own test points/run",
    title=None, show_footer=True,
):
    """Compare prediction scores and their confidence intervals across BO runs."""
    fig, axes = plt.subplots(2, 2, figsize=(16 / 2.54, 10.5 / 2.54))
    fig.subplots_adjust(left=.105, right=.985, top=.93, bottom=.17 if show_footer else .10,
                        hspace=.58, wspace=.38)
    if title is not None:
        fig.subplots_adjust(top=.86)
        fig.suptitle(title, fontsize=10.5, y=.99)

    indexed = summary.set_index("Method")
    if show_footer:
        counts = "; ".join(
            f"{METHOD_DISPLAY_NAMES[method]} (n={int(count)})"
            for method, count in indexed["GP seeds"].reindex(METHODS, fill_value=0).items()
        )
        state = "Preliminary; " if preliminary else ""
        fig.text(.53, .035, f"{state}{counts}\n{point_description}; 95% Student-t CIs across BO runs",
                 ha="center", va="center", fontsize=7.0)

    for panel, (axis, (_, label, units)) in enumerate(zip(axes.flat, RUN_LOCAL_SCORE_METRICS)):
        columns = [label, f"{label} CI low", f"{label} CI high"]
        for x, method in enumerate(METHODS):
            if method in indexed.index:
                mean, low, high = indexed.loc[method, columns].to_numpy(dtype=float)
                _draw_mean_interval(axis, x, mean, low, high, METHOD_COLORS[method])
            else:
                axis.text(x, .5, "No complete\nruns yet", transform=axis.get_xaxis_transform(),
                          ha="center", va="center", color="#777777", fontsize=8)
        endpoints = summary[columns].to_numpy(dtype=float)
        finite_endpoints = endpoints[np.isfinite(endpoints)]
        if label == "NLPD" and finite_endpoints.size and np.max(np.abs(finite_endpoints)) > 1_000:
            axis.set_yscale("symlog", linthresh=1.)
        axis.set_title(f"({chr(97 + panel)}) {label}", loc="left", pad=7)
        axis.set_ylabel("Nats" if units == "nats" else "Distance")
        axis.set_xticks([0, 1], [METHOD_DISPLAY_NAMES[method] for method in METHODS])
        axis.set_xlim(-.35, 1.35)
        _style_axes(axis)
    return fig


def plot_nearby_observations(report, radii):
    """Plot the fraction of BO queries near an earlier observation for two radii."""
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 7.2 / 2.54), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.965, top=.80, bottom=.28, wspace=.22)
    fig.suptitle("New BO points near previous observations", x=.105, y=.98,
                 ha="left", fontsize=10.5)
    summary = report["local_summary"]
    for panel, (axis, radius) in enumerate(zip(axes, radii)):
        at_radius = summary.loc[summary["Radius"].eq(radius)]
        for method in METHODS:
            curve = at_radius.loc[at_radius["Method"].eq(method)].sort_values("BO iteration")
            iterations = curve["BO iteration"].to_numpy(dtype=int)
            mean = curve["Mean cumulative fraction nearby"].to_numpy(dtype=float)
            low = np.clip(curve["95% CI low"].to_numpy(dtype=float), 0, 1)
            high = np.clip(curve["95% CI high"].to_numpy(dtype=float), 0, 1)
            axis.fill_between(iterations, low, high, color=METHOD_COLORS[method], alpha=.09, linewidth=0)
            axis.plot(iterations, mean, color=METHOD_COLORS[method], linewidth=1.6,
                      label=METHOD_DISPLAY_NAMES[method])
        axis.set_title(f"({chr(97 + panel)}) Radius $r={radius:.2f}$", loc="left", pad=7)
        axis.set_xlabel("BO iteration")
        axis.set_xlim(1, int(at_radius["BO iteration"].max()))
        axis.set_ylim(0, 1)
        axis.set_xticks([1, 25, 50, 75, 100])
        axis.yaxis.set_major_locator(mpl.ticker.MultipleLocator(.2))
        axis.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
        _style_axes(axis, vertical_grid=True)
    axes[0].set_ylabel("Cumulative nearby fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, ncols=2, loc="lower center",
                        bbox_to_anchor=(.535, .015), borderaxespad=0,
                        frameon=True, fancybox=False, framealpha=1,
                        facecolor="none", edgecolor=".55", fontsize=8.5,
                        handlelength=2.6, borderpad=.7, labelspacing=.65, columnspacing=1.5)
    legend.get_frame().set_linewidth(.65)
    return fig


def plot_distances_to_best(report):
    """Plot cumulative distributions of observation distances to each run's best point."""
    fig, axis = plt.subplots(figsize=(16 / 2.54, 10.2 / 2.54))
    fig.subplots_adjust(left=.13, right=.98, top=.89, bottom=.34)
    summary = report["summary"]
    for method in METHODS:
        curve = summary.loc[summary["Method"].eq(method)].sort_values("Radius")
        radius = curve["Radius"].to_numpy(dtype=float)
        mean = curve["Mean fraction within"].to_numpy(dtype=float)
        low = np.clip(curve["95% CI low"].to_numpy(dtype=float), 0., 1.)
        high = np.clip(curve["95% CI high"].to_numpy(dtype=float), 0., 1.)
        axis.fill_between(radius, low, high, step="post", color=METHOD_COLORS[method],
                          alpha=.14, linewidth=0)
        axis.step(radius, mean, where="post", color=METHOD_COLORS[method], linewidth=1.5,
                  linestyle="-" if method == "Case 1" else (0, (4, 2)),
                  label=f"{METHOD_DISPLAY_NAMES[method]} (n={int(curve['GP seeds'].iloc[0])} runs)")
    axis.set(xlim=(0., 2.), ylim=(0., 1.03),
             xlabel="Distance $r$ in normalized parameter coordinates",
             ylabel="Observations within distance $r$")
    axis.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1., decimals=0))
    axis.set_title("GP observations: distance to own best observation", loc="left", pad=8)
    handles, labels = axis.get_legend_handles_labels()
    handles.append(mpl.patches.Patch(facecolor=".5", alpha=.14, edgecolor="none"))
    labels.append("95% confidence intervals")
    axis.legend(handles, labels, loc="lower right", frameon=True, fancybox=False,
                facecolor="none", edgecolor=".55", fontsize=9, handlelength=2.8)
    _style_axes(axis)
    fig.text(.55, .145, "Nearest other observation to own best (normalized distance)",
             ha="center", va="center", fontsize=9)
    for position, method in zip((.30, .77), METHODS):
        nearest = report["metadata"]["nearest_other_by_method"][method]
        fig.text(position, .075,
                 f"{METHOD_DISPLAY_NAMES[method]}: {nearest['mean_normalized_distance']:.4g}\n"
                 f"(mean across {nearest['runs']} runs)",
                 ha="center", va="center", fontsize=9, color=METHOD_COLORS[method])
    return fig


def plot_simple_regret(report):
    """Compare the mean simple regret for the converged BO recommendations."""
    fig, axis = plt.subplots(figsize=(8.5 / 2.54, 6.6 / 2.54))
    fig.subplots_adjust(left=.21, right=.97, top=.85, bottom=.17)
    interval_values = []
    runs = report["runs"]
    summary = report["summary"]
    for index, method in enumerate(METHODS):
        if runs["Method"].eq(method).any():
            row = summary.loc[summary["Method"].eq(method)].iloc[0]
            mean, low, high = row["Mean regret"], row["95% CI low"], row["95% CI high"]
            interval_values.extend(value for value in (mean, low, high) if np.isfinite(value))
            _draw_mean_interval(axis, index, mean, low, high, METHOD_COLORS[method])
        else:
            axis.text(index, .5, "No converged\nruns yet", transform=axis.get_xaxis_transform(),
                      ha="center", va="center", color="#777777", fontsize=8)
    axis.set_title("(a) Approximate simple regret", loc="left", pad=7)
    axis.set(ylabel="Relative L1 distance", xlim=(-.35, 1.35))
    axis.set_xticks([0, 1], [METHOD_DISPLAY_NAMES[method] for method in METHODS])
    axis.axhline(0, color=".45", linewidth=.8)
    if interval_values:
        lower, upper = min(interval_values), max(interval_values)
        span = max(upper - lower, abs(np.mean(interval_values)) * .02, 1e-4)
        lower, upper = max(0., lower - .15 * span), upper + .15 * span
        precision = 10. ** np.floor(np.log10(span) - .5)
        axis.set_ylim(max(0., np.floor(lower / precision) * precision),
                      np.ceil(upper / precision) * precision)
    else:
        axis.set_ylim(0, 1)
    axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4, min_n_ticks=3))
    _style_axes(axis)
    axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3),
                          useOffset=False, useMathText=True)
    return fig
