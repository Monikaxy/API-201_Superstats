"""Reproduce the three findings in the updated NAVCO 2.1 memo.

Finding 1: concessions (including full success) are more common for nonviolent campaigns.
Finding 2: extreme repression is common for both groups and often co-occurs with concessions.
Finding 3: the gaps point the same way in 1945–1989 and 1990–2013.

Dependencies: pandas, numpy, xlrd, matplotlib.
Usage: python navco_replication.py "NAVCO2-1_ForPublication(1).xls"
You can also run the script without arguments and enter or drag in the workbook.
Figure 3 and the report table use campaign-clustered intervals by default (as cited in the memo);
add --ci independent to draw intervals that treat campaign-years as independent.
Results open in the default browser. Add --no-browser for batch runs.
Figures follow finding order: Figure 1 (Finding 1), Figure 2 (Finding 2), Figure 3 (Finding 3).
All rates and interval endpoints in the CSVs are percentages or percentage points.
"""

import argparse
import shlex
import sys
import webbrowser
from base64 import b64encode
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = {1: "Primarily nonviolent", 0: "Primarily violent"}
PERIODS = ("1945–1989", "1990–2013")
CONCESSION_LEVELS = {
    2: "Limited concession",
    3: "Significant concessions",
    4: "Full campaign success",
}
OUTCOMES = {
    "concession": "Concession or full success",
    "extreme_repression": "Extreme repression",
    "both": "Both in the same year",
}
RESPONSES = (
    "Extreme repression only", "Both in the same year",
    "Concession or full success only", "Neither",
)
Z_95 = 1.96
INK = "#192C3B"
BLUE = "#245888"
PALE_BLUE = "#B0CBDF"
SLATE = "#526575"
GRID = "#DBE3E9"


def load_sample(path):
    raw = pd.read_excel(path, usecols=["id", "year", "prim_meth", "progress", "repression"])
    valid = (
        raw["year"].between(1945, 2013)
        & raw["id"].notna()
        & raw["id"].ne(-99)
        & raw["prim_meth"].isin([0, 1])
        & raw["progress"].isin(range(6))
        & raw["repression"].isin(range(4))
    )
    data = raw.loc[valid].copy()
    if data.duplicated(["id", "year"]).any():
        raise ValueError("Duplicate campaign-year records in the analytic sample.")
    print(f"Campaign-years: {len(data):,} of {len(raw):,}; "
          f"distinct campaigns: {data['id'].nunique():,}.")
    print(f"Unknown repression: {raw['repression'].eq(-99).sum():,} records.")

    data["concession"] = data["progress"].isin(CONCESSION_LEVELS)
    data["extreme_repression"] = data["repression"].eq(3)
    data["both"] = data["concession"] & data["extreme_repression"]
    data["response"] = np.select(
        [data["both"], data["extreme_repression"], data["concession"]],
        [RESPONSES[1], RESPONSES[0], RESPONSES[2]],
        default=RESPONSES[3],
    )
    data["period"] = np.where(data["year"].le(1989), *PERIODS)
    return data


def contrast(outcome, cells):
    """Difference of cell means with independent and campaign-clustered SEs.

    Each cell is a disjoint subset and a signed contrast weight. The clustered
    calculation is CR1 for a saturated linear probability model.
    """
    gap, variance = 0.0, 0.0
    scores = []
    for cell, weight in cells:
        if cell.empty:
            raise ValueError(f"Empty comparison group for {outcome}.")
        p = cell[outcome].mean()
        gap += weight * p
        variance += weight**2 * p * (1 - p) / len(cell)
        scores.append(pd.Series(
            weight * (cell[outcome].to_numpy(dtype=float) - p) / len(cell),
            index=cell["id"].to_numpy(),
        ))

    contributions = pd.concat(scores)
    cluster_scores = contributions.groupby(level=0).sum()
    n, clusters, parameters = len(contributions), len(cluster_scores), len(cells)
    cluster_variance = np.nan
    if clusters > 1 and n > parameters:
        correction = clusters / (clusters - 1) * (n - 1) / (n - parameters)
        cluster_variance = correction * np.square(cluster_scores).sum()

    stats = {"difference_pp": 100 * gap, "campaign_clusters": clusters}
    for method, var in [("independent", variance), ("clustered", cluster_variance)]:
        se = np.sqrt(var)
        stats[f"se_{method}_pp"] = 100 * se
        stats[f"ci_{method}_lower_pp"] = 100 * (gap - Z_95 * se)
        stats[f"ci_{method}_upper_pp"] = 100 * (gap + Z_95 * se)
    return stats


def groups(data):
    return [data.loc[data["prim_meth"].eq(method)] for method in METHODS]


def compare(data, outcome, label, scope):
    nv, v = groups(data)
    stats = {
        "scope": scope,
        "outcome": label,
        "nonviolent_n": len(nv),
        "violent_n": len(v),
        "nonviolent_count": nv[outcome].sum(),
        "violent_count": v[outcome].sum(),
        "nonviolent_pct": 100 * nv[outcome].mean(),
        "violent_pct": 100 * v[outcome].mean(),
    }
    return stats | contrast(outcome, [(nv, 1), (v, -1)])


def response_table(data):
    rows = []
    for (method, label), group in zip(METHODS.items(), groups(data)):
        n, n_concession = len(group), group["concession"].sum()
        counts = group["response"].value_counts()
        for response in RESPONSES:
            count = counts.get(response, 0)
            rows.append({"method": label, "method_code": method, "response": response,
                         "count": count, "denominator": n, "percent": 100 * count / n})
        if n_concession:
            count = group["both"].sum()
            rows.append({"method": label, "method_code": method,
                         "response": "Extreme repression given concession or full success",
                         "count": count, "denominator": n_concession,
                         "percent": 100 * count / n_concession})
    return pd.DataFrame(rows)


def memo_chart(title, *, left, bottom=0.23):
    fig, ax = plt.subplots(figsize=(8.6, 3.65), facecolor="white")
    fig.subplots_adjust(left=left, right=0.955, top=0.73, bottom=bottom)
    fig.suptitle(title, x=0.038, y=0.94, ha="left", fontsize=15,
                 fontweight="bold", color=INK)
    fig.text(0.038, 0.035, "NAVCO 2.1  |  1945–2013", fontsize=8, color=SLATE)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=9, colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    return fig, ax


def finish_chart(fig, ax, path, *, legend_columns):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.03, 0.855),
               frameon=False, ncol=legend_columns, fontsize=9, labelcolor=INK)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def concession_breakdown(data):
    return pd.DataFrame(
        compare(data.assign(level=data["progress"].eq(code)), "level", label, "Overall")
        for code, label in CONCESSION_LEVELS.items()
    )


def plot_concession_breakdown(table, path):
    fig, ax = memo_chart("Figure 1. Concessions and full success by resistance method",
                         left=0.13)
    x = np.arange(len(table))
    width = 0.29
    for key, color, offset, method in (
        ("nonviolent_pct", BLUE, -width / 2, 1),
        ("violent_pct", "#A5B2BF", width / 2, 0),
    ):
        bars = ax.bar(x + offset, table[key], width, label=METHODS[method], color=color)
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in table[key]], padding=4,
                     fontsize=9.5, color=INK)
    ceiling = max(23, table[["nonviolent_pct", "violent_pct"]].max().max() * 1.16)
    ax.set(xticks=x, xticklabels=table["outcome"], ylim=(0, ceiling),
           ylabel="Share of campaign-years (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    finish_chart(fig, ax, path, legend_columns=2)


def plot_responses(table, path):
    shown = table.loc[table["response"].isin(RESPONSES)]
    rates = shown.pivot(index="method", columns="response", values="percent")
    rates = rates.reindex(index=list(METHODS.values())[::-1], columns=RESPONSES)
    colors = ("#B4BEC8", BLUE, PALE_BLUE, "#E3E9EE")
    fig, ax = memo_chart("Figure 2. Government responses in the same campaign-year",
                         left=0.235)
    left = np.zeros(len(rates))
    for (response, values), color in zip(rates.items(), colors):
        ax.barh(rates.index, values, left=left, color=color, label=response,
                height=0.44, edgecolor="white", linewidth=0.6)
        for y, (start, value) in enumerate(zip(left, values)):
            if value >= 8:
                ax.text(start + value / 2, y, f"{value:.0f}%", ha="center", va="center",
                        fontsize=10, fontweight="bold",
                        color="white" if response == RESPONSES[1] else INK)
        left += values.to_numpy()
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Share of campaign-years in each group (%)")
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    finish_chart(fig, ax, path, legend_columns=2)


def plot_periods(table, path, ci):
    fig, ax = memo_chart("Figure 3. Government response gaps across periods", left=0.31)
    ax.axvline(0, color=SLATE, linewidth=1)
    for period, color, marker, offset in zip(
        PERIODS, ("#6F92AC", BLUE), ("o", "s"), (-0.15, 0.15)
    ):
        rows = table.loc[table["scope"].eq(period)].set_index("outcome")
        rows = rows.reindex(OUTCOMES.values())
        estimates = rows["difference_pp"].to_numpy()
        lower = rows[f"ci_{ci}_lower_pp"].to_numpy()
        upper = rows[f"ci_{ci}_upper_pp"].to_numpy()
        y = np.arange(len(rows)) + offset
        ax.errorbar(estimates, y, xerr=[estimates - lower, upper - estimates],
                    color=color, fmt=marker, markersize=5, linewidth=1.6,
                    capsize=3, label=period)
    label = "independent campaign-years" if ci == "independent" else "clustered by campaign"
    ax.set(yticks=np.arange(len(OUTCOMES)), yticklabels=list(OUTCOMES.values()),
           xlabel=f"Nonviolent minus violent (percentage points)\n95% CI, {label}",
           ylim=(len(OUTCOMES)-0.54, -0.46))
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    finish_chart(fig, ax, path, legend_columns=2)


REPORT_CSS = """
:root {
    color-scheme: light;
    --ink: #192c3b;
    --muted: #4b6170;
    --blue: #245888;
    --line: #dbe3e9;
    --surface: #fff;
    --background: #f3f6f8;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--background); color: var(--ink);
       font: 16px/1.55 system-ui, sans-serif; }
main { width: min(1020px, calc(100% - 40px)); margin: 40px auto 56px; }
header { margin-bottom: 24px; }
h1, h2 { line-height: 1.15; margin: 0; }
h1 { font-size: clamp(27px, 5vw, 42px); letter-spacing: -.025em; }
h2 { font-size: 20px; }
p { margin: .6rem 0 0; }
.meta, .note { color: var(--muted); }
nav { display: flex; flex-wrap: wrap; gap: 8px 18px; margin-top: 13px; }
a { color: var(--blue); text-underline-offset: 3px; }
a:focus-visible { outline: 2px solid var(--blue); outline-offset: 4px; }
section, figure { padding: 22px; margin: 0 0 16px; background: var(--surface);
                  border: 1px solid var(--line); border-radius: 10px; }
.table-wrap { margin-top: 12px; overflow-x: auto; }
.results-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.results-table th, .results-table td { padding: 9px 12px; border-bottom: 1px solid var(--line);
                                      text-align: right; white-space: nowrap; }
.results-table th:first-child, .results-table td:first-child { text-align: left; }
.results-table thead { background: #eff4f7; }
.results-table tbody tr:last-child td { border-bottom: 0; }
.note, figcaption { font-size: .9rem; }
figure { padding: 14px 18px; }
figure img { display: block; width: 100%; height: auto; }
figcaption { padding: 0 4px 4px; }
ul { margin: .65rem 0 0; padding-left: 1.2rem; }
li { padding-block: 3px; }
@media (max-width: 560px) {
    main { width: calc(100% - 24px); margin-top: 24px; }
    section, figure { padding: 13px; }
}
@media print {
    body { background: white; color: black; }
    main { width: 100%; margin: 0; }
    section, figure { break-inside: avoid; }
    nav, #downloads { display: none; }
}
"""


def inline_file(path, mime_type):
    content = b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{content}"


def write_report(outdir, data, overall, exports, figures, ci):
    cols = ["outcome", "nonviolent_pct", "violent_pct", "difference_pp",
            f"ci_{ci}_lower_pp", f"ci_{ci}_upper_pp"]
    summary = overall.loc[:, cols].copy()
    summary["nonviolent_pct"] = summary["nonviolent_pct"].map("{:.1f}%".format)
    summary["violent_pct"] = summary["violent_pct"].map("{:.1f}%".format)
    summary["difference_pp"] = summary["difference_pp"].map("{:+.1f}".format)
    summary["interval"] = [
        f"{lo:+.1f} to {hi:+.1f}"
        for lo, hi in zip(summary.pop(cols[-2]), summary.pop(cols[-1]))
    ]
    summary.columns = ["Outcome", "Primarily nonviolent", "Primarily violent",
                       "Difference (pp)", "95% CI (pp)"]
    table = summary.to_html(index=False, border=0, classes="results-table")
    ci_label = ("campaign-clustered" if ci == "clustered"
                else "assuming independent campaign-years")

    charts = []
    for filename, alt in figures:
        image = inline_file(outdir / filename, "image/png")
        charts.append(
            f'<figure><img src="{image}" alt="{escape(alt)}" width="2064" height="876">'
            f'<figcaption><a href="{image}" download="{filename}">Download PNG</a></figcaption></figure>'
        )

    downloads = []
    for filename, label in exports:
        csv = inline_file(outdir / filename, "text/csv")
        downloads.append(f'<li><a href="{csv}" download="{filename}">{escape(label)} (CSV)</a></li>')

    report = outdir / "index.html"
    report.write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NAVCO 2.1 replication results</title>
<style>{REPORT_CSS}</style>
</head>
<body>
<main>
<header>
<h1>NAVCO 2.1 replication results</h1>
<p class="meta">1945–2013 · {len(data):,} campaign-years · {data["id"].nunique():,} campaigns</p>
<nav aria-label="Report sections">
<a href="#summary">Summary table</a><a href="#figures">Figures</a><a href="#downloads">Data downloads</a>
</nav>
</header>
<section id="summary" aria-labelledby="summary-title">
<h2 id="summary-title">Table 1. Government responses by resistance method</h2>
<div class="table-wrap">{table}</div>
<p class="note">Differences are nonviolent minus violent rates in percentage points (pp).
The intervals shown are {ci_label}. The downloadable table includes both methods.</p>
</section>
<div id="figures" role="region" aria-label="Figures">{"".join(charts)}</div>
<section id="downloads" aria-labelledby="downloads-title">
<h2 id="downloads-title">Data downloads</h2>
<ul>{"".join(downloads)}</ul>
</section>
</main>
</body>
</html>
""", encoding="utf-8")
    return report


def resolve_workbook(parser, workbook, script_dir):
    if workbook is None:
        for directory in (script_dir, Path.home() / "Downloads"):
            candidates = sorted(
                file for file in directory.glob("NAVCO2-1_ForPublication*.xls")
                if file.is_file()
            )
            if candidates:
                if len(candidates) == 1:
                    workbook = candidates[0]
                break

    if workbook is None:
        if sys.stdin.isatty():
            try:
                entered = input("Drag the NAVCO 2.1 Excel file into this terminal, then press Enter: ").strip()
            except KeyboardInterrupt:
                parser.exit(130, "\nRun cancelled.\n")
            except EOFError:
                parser.error("No workbook path was entered.")
            if not entered:
                parser.error("No workbook path was entered.")
            workbook = Path(entered).expanduser()
            if not workbook.is_file():
                # Finder can quote or escape paths when a file is dragged into Terminal.
                try:
                    parts = shlex.split(entered)
                except ValueError:
                    parser.error("The workbook path contains an unmatched quote.")
                if len(parts) == 1:
                    workbook = Path(parts[0])
        else:
            parser.error("Provide the NAVCO workbook path or run in an interactive terminal.")

    workbook = workbook.expanduser()
    if not workbook.is_file():
        parser.error(f"Workbook file not found: {workbook}")
    return workbook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, nargs="?", help="Path to the NAVCO workbook")
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--ci", choices=("independent", "clustered"), default="clustered",
                        help="Which confidence intervals to draw in Figure 3")
    parser.add_argument("--extra-figure", action=argparse.BooleanOptionalAction, default=True,
                        help="Include Figure 1 for Finding 1 (enabled by default)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Write the web report without opening the browser")
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    workbook = resolve_workbook(parser, args.workbook, script_dir)
    if args.outdir is None:
        base_dir = script_dir if args.workbook is None else Path.cwd()
        args.outdir = base_dir / "navco_results"
    print(f"Workbook: {workbook.resolve()}")
    data = load_sample(workbook)

    # Findings 1–2: overall concession (Finding 1); extreme repression and same-year overlap (Finding 2).
    overall = pd.DataFrame(compare(data, outcome, label, "Overall")
                           for outcome, label in OUTCOMES.items())
    responses = response_table(data)

    # Finding 3: compare the same outcomes across both periods and test the change in gaps.
    early, late = (data.loc[data["period"].eq(period)] for period in PERIODS)
    period_table = pd.DataFrame(
        compare(sample, outcome, label, period)
        for period, sample in zip(PERIODS, (early, late))
        for outcome, label in OUTCOMES.items()
    )
    early_nv, early_v = groups(early)
    late_nv, late_v = groups(late)
    changes = pd.DataFrame(
        {"outcome": label} | contrast(
            outcome, [(late_nv, 1), (late_v, -1), (early_nv, -1), (early_v, 1)]
        )
        for outcome, label in OUTCOMES.items()
    )

    # Appendix: stricter concession threshold, one year per campaign, and excluding method switchers.
    last = data.sort_values("year").groupby("id").tail(1)
    sensitivity_rows = [
        compare(data.assign(strict=data["progress"].isin([3, 4])), "strict",
                "Significant concession or full success", "Stricter outcome"),
    ]
    if last["prim_meth"].nunique() == 2:
        sensitivity_rows.extend(
            compare(last, outcome, label, "Last eligible year per campaign")
            for outcome, label in OUTCOMES.items()
        )
    else:
        print("Final-year sensitivity requires campaigns from both resistance groups.")
    # Drop campaigns whose primary method changed across years (they appear in both groups).
    switchers = data.groupby("id")["prim_meth"].transform("nunique").gt(1)
    print(f"Campaigns that switched primary method: {data.loc[switchers, 'id'].nunique()}.")
    sensitivity_rows.extend(
        compare(data.loc[~switchers], outcome, label, "Excluding method-switching campaigns")
        for outcome, label in OUTCOMES.items()
    )
    sensitivity = pd.DataFrame(sensitivity_rows)

    # Appendix diagnostics: campaign length, campaigns spanning both periods, smallest cell.
    years_per_campaign = data.groupby("prim_meth").agg(rows=("id", "size"), campaigns=("id", "nunique"))
    years_per_campaign["mean_years"] = years_per_campaign["rows"] / years_per_campaign["campaigns"]
    print("Mean campaign-years per campaign (0 = violent, 1 = nonviolent):",
          years_per_campaign["mean_years"].round(1).to_dict())
    spans = data.groupby("id")["period"].nunique().gt(1).sum()
    print(f"Campaigns spanning both periods: {spans}.")
    cells = [
        (scope, method, outcome, min(sample[outcome].sum(), (~sample[outcome]).sum()))
        for scope, frame in [("Overall", data), *zip(PERIODS, (early, late))]
        for method, sample in frame.groupby("prim_meth")
        for outcome in OUTCOMES
    ]
    print("Smallest with/without-outcome count in main comparisons:", min(cells, key=lambda c: c[3]))

    args.outdir.mkdir(parents=True, exist_ok=True)
    exports = [("table_1_overall.csv", "Overall comparison", overall)]
    figures = []

    # Figure 1 supports Finding 1 (with the overall table above).
    if args.extra_figure:
        breakdown = concession_breakdown(data)
        exports.append(("figure_1_concession_breakdown.csv", "Concession breakdown", breakdown))
        filename = "figure_1_concession_breakdown.png"
        plot_concession_breakdown(breakdown, args.outdir / filename)
        figures.append((filename, "Figure 1. Limited and significant concessions and full success by resistance method."))

    # Figure 2 supports Finding 2, and Figure 3 supports Finding 3.
    filename = "figure_2_responses.png"
    plot_responses(responses, args.outdir / filename)
    figures.append((filename, "Figure 2. Four combinations of government responses in the same campaign-year."))
    filename = "figure_3_period_gaps.png"
    plot_periods(period_table, args.outdir / filename, args.ci)
    figures.append((filename, "Figure 3. Differences between resistance groups in two periods, with 95% confidence intervals."))
    exports.extend([
        ("figure_2_responses.csv", "Same-year responses", responses),
        ("figure_3_period_gaps.csv", "Period comparisons", period_table),
        ("change_in_gap.csv", "Changes in gaps between periods", changes),
        ("appendix_sensitivity.csv", "Sensitivity checks", sensitivity),
    ])
    for filename, _, table in exports:
        table.to_csv(args.outdir / filename, index=False)

    report = write_report(args.outdir, data, overall,
                          [(filename, label) for filename, label, _ in exports],
                          figures, args.ci)
    print(f"Wrote tables and figures to {args.outdir.resolve()}")
    print(f"Web report: {report.resolve()}")
    if not args.no_browser:
        try:
            opened = webbrowser.open(report.resolve().as_uri(), new=2)
        except (OSError, webbrowser.Error):
            opened = False
        if not opened:
            print("Open index.html from the output folder to view the report.")


if __name__ == "__main__":
    main()
