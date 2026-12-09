"""Generate comparison.md and three charts from a run directory's summary.csv."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

DATASETS = {
    "msmarco/dl19/bm25": "MS MARCO DL19",
    "beir/trec-covid/bm25": "TREC-COVID",
    "beir/webis-touche2020/bm25": "Webis-Touché2020",
    "beir/trec-news/bm25": "TREC-News",
}
SERIES = [
    ("openai/gpt-6-luna", "listwise_rank_gpt", "GPT-6 luna\nListwise RankGPT", "#8dd3c7", ""),
    ("typesafe/jev-1.14", "choice", "Jev 1.14\nDecisions choice", "#90bafb", ""),
    ("typesafe/jev-1.14", "boolean", "Jev 1.14\nDecisions boolean", "#90bafb", "//"),
    ("liquid/d1.3-ultra", "choice", "d1.3-ultra\nDecisions choice", "#eab58b", ""),
    ("liquid/d1.3-ultra", "boolean", "d1.3-ultra\nDecisions boolean", "#eab58b", "//"),
]
CHARTS = [
    ("NDCG@10", "Ranking quality by dataset", "nDCG@10", "ndcg_by_dataset.png", 1, 0.2, "{x:.1f}", ".3f"),
    ("estimated_cost_usd", "Estimated API cost by dataset", "Estimated cost (USD)", "cost_by_dataset.png",
     1.05, 0.2, "${x:.2f}", ".2f"),
    ("elapsed_seconds", "Evaluation latency by dataset", "Wall time (minutes)", "latency_by_dataset.png",
     15, 3, "{x:g}", ".1f"),
]


def main(output):
    runs = pd.read_csv(output / "summary.csv").assign(
        model=lambda df: df["model"].str.removeprefix("openrouter/"),
        method=lambda df: df["comparer"].replace({
            "decisions_choice": "choice",
            "decision_boolean": "boolean",
        }),
    )
    if runs.duplicated(["dataset", "model", "method"]).any():
        raise ValueError("summary.csv has more than one row for a dataset/model/method run")
    datasets = {dataset: DATASETS.get(dataset, dataset)
                for dataset in [*DATASETS, *runs["dataset"]] if dataset in set(runs["dataset"])}
    present = set(runs[["model", "method"]].itertuples(index=False, name=None))
    known = {(model, method) for model, method, *_ in SERIES}
    series = [entry for entry in SERIES if tuple(entry[:2]) in present] + [
        (model, method, f"{model}\n{method}", None, "")
        for model, method in dict.fromkeys(runs[["model", "method"]].itertuples(index=False, name=None))
        if (model, method) not in known
    ]

    def complete_sum(values):
        return values.sum() if values.notna().all() else np.nan

    summary = runs.groupby(["model", "method"], as_index=False).agg(
        datasets=("dataset", "size"), ndcg=("NDCG@10", "mean"),
        cost=("estimated_cost_usd", complete_sum), seconds=("elapsed_seconds", complete_sum),
    ).sort_values("ndcg", ascending=False)
    lines = ["| model | method | datasets | avg nDCG | cost | time |", "|---|---|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        cost = f"${row.cost:.4f}" if pd.notna(row.cost) else "n/a"
        time = "n/a"
        if pd.notna(row.seconds):
            minutes, seconds = divmod(round(row.seconds), 60)
            time = f"{minutes}m {seconds:02d}s"
        lines.append(f"| {row.model} | {row.method} | {row.datasets} | {row.ndcg:.4f} | {cost} | {time} |")
    table = "\n".join(lines) + "\n"
    (output / "comparison.md").write_text(
        "Average nDCG@10 gives each dataset equal weight. Cost (estimated USD) and elapsed wall time "
        "are summed across the datasets each run covers; n/a means a run is missing that value.\n\n" + table,
        encoding="utf-8",
    )
    print(table, end="")

    plt.switch_backend("Agg")
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 19, "axes.labelsize": 12, "hatch.linewidth": 0.8})
    x = np.arange(len(datasets))
    spacing = 0.81 / len(series)
    for metric, title, ylabel, filename, ymax, tick, tick_label, bar_label in CHARTS:
        fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
        values = runs.pivot(index="dataset", columns=["model", "method"], values=metric).reindex(list(datasets))
        if metric == "elapsed_seconds":
            values /= 60
        for i, (model, method, label, color, hatch) in enumerate(series):
            scores = values[model, method]
            bars = ax.bar(x + (i - (len(series) - 1) / 2) * spacing, scores, width=spacing * 0.926, label=label,
                          color=color, hatch=hatch, edgecolor="#242936", linewidth=0.5)
            ax.bar_label(bars, labels=[f"{score:{bar_label}}" if pd.notna(score) else "" for score in scores],
                         padding=3, fontsize=8.5, color="#f3f5f7")
        # ax.set_title(title, loc="left", pad=16, fontweight="bold")
        ax.set_ylabel(ylabel, labelpad=11)
        ax.set_xticks(x, list(datasets.values()))
        ax.set_ylim(0, max(ymax, values.max().max() * 1.1))
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.yaxis.set_major_formatter(StrMethodFormatter(tick_label))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#555b63", alpha=0.45, linewidth=0.75)
        for spine in ax.spines.values():
            spine.set_color("#d6dbe0")
        ax.tick_params(pad=7)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.085), ncol=min(len(series), 5), frameon=False,
                  fontsize=10, columnspacing=2, handleheight=1.5)
        fig.savefig(output / filename, dpi=180, facecolor=fig.get_facecolor())
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, nargs="?",
                        default=Path(__file__).resolve().parent / "blitzrank_outputs" / "decisions",
                        help="directory containing summary.csv; outputs are written here")
    main(parser.parse_args().output_dir)
