"""Generate comparison.md and three charts from the adjacent summary.csv."""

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
    ("openai/gpt-6-luna", "listwise_rank_gpt", "GPT-6 Luna\nListwise RankGPT", "#8dd3c7", ""),
    ("typesafe/jev-1.14", "decisions choice", "JeV 1.14\nDecisions choice", "#90bafb", ""),
    ("typesafe/jev-1.14", "decisions boolean", "JeV 1.14\nDecisions boolean", "#90bafb", "//"),
    ("liquid/d1.3-ultra", "decisions choice", "D1.3 Ultra\nDecisions choice", "#eab58b", ""),
    ("liquid/d1.3-ultra", "decisions boolean", "D1.3 Ultra\nDecisions boolean", "#eab58b", "//"),
]
CHARTS = [
    ("NDCG@10", "Ranking quality by dataset", "nDCG@10", "ndcg_by_dataset.png", 1, 0.2, "{x:.1f}", ".3f"),
    ("estimated_cost_usd", "Estimated API cost by dataset", "Estimated cost (USD)", "cost_by_dataset.png",
     1.05, 0.2, "${x:.2f}", ".2f"),
    ("elapsed_seconds", "Evaluation latency by dataset", "Wall time (minutes)", "latency_by_dataset.png",
     15, 3, "{x:g}", ".1f"),
]


def main():
    output = Path(__file__).resolve().parent / "blitzrank_outputs" / "decisions"
    runs = pd.read_csv(output / "summary.csv").assign(
        model=lambda df: df["model"].str.removeprefix("openrouter/"),
        method=lambda df: df["comparer"].replace({
            "decisions_choice": "decisions choice",
            "decision_boolean": "decisions boolean",
        }),
    )
    metrics = [chart[0] for chart in CHARTS]
    expected = {(dataset, model, method) for dataset in DATASETS for model, method, *_ in SERIES}
    actual = set(runs[["dataset", "model", "method"]].itertuples(index=False, name=None))
    if len(runs) != len(expected) or actual != expected or runs[metrics].isna().any().any():
        raise ValueError("summary.csv must contain all 20 dataset/model/method runs with nDCG, cost, and time")

    summary = runs.groupby(["model", "method"], as_index=False).agg(
        ndcg=("NDCG@10", "mean"), cost=("estimated_cost_usd", "sum"), seconds=("elapsed_seconds", "sum"),
    ).sort_values("ndcg", ascending=False)
    lines = ["| model | method | avg nDCG | cost | time |", "|---|---|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        minutes, seconds = divmod(round(row.seconds), 60)
        lines.append(f"| {row.model} | {row.method} | {row.ndcg:.4f} | ${row.cost:.4f} | {minutes}m {seconds:02d}s |")
    table = "\n".join(lines) + "\n"
    (output / "comparison.md").write_text(
        "Average nDCG@10 gives each dataset equal weight. Cost (estimated USD) and elapsed wall time "
        "are summed across the four datasets.\n\n" + table,
        encoding="utf-8",
    )
    print(table, end="")

    plt.switch_backend("Agg")
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 19, "axes.labelsize": 12, "hatch.linewidth": 0.8})
    x = np.arange(len(DATASETS))
    for metric, title, ylabel, filename, ymax, tick, tick_label, bar_label in CHARTS:
        fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
        values = runs.pivot(index="dataset", columns=["model", "method"], values=metric).reindex(list(DATASETS))
        if metric == "elapsed_seconds":
            values /= 60
        for i, (model, method, label, color, hatch) in enumerate(SERIES):
            scores = values[model, method]
            bars = ax.bar(x + (i - 2) * 0.162, scores, width=0.15, label=label,
                          color=color, hatch=hatch, edgecolor="#242936", linewidth=0.5)
            ax.bar_label(bars, fmt=f"{{:{bar_label}}}", padding=3, fontsize=8.5, color="#f3f5f7")
        # ax.set_title(title, loc="left", pad=16, fontweight="bold")
        ax.set_ylabel(ylabel, labelpad=11)
        ax.set_xticks(x, list(DATASETS.values()))
        ax.set_ylim(0, max(ymax, values.max().max() * 1.1))
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.yaxis.set_major_formatter(StrMethodFormatter(tick_label))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#555b63", alpha=0.45, linewidth=0.75)
        for spine in ax.spines.values():
            spine.set_color("#d6dbe0")
        ax.tick_params(pad=7)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.085), ncol=5, frameon=False,
                  fontsize=10, columnspacing=2, handleheight=1.5)
        fig.savefig(output / filename, dpi=180, facecolor=fig.get_facecolor())
        plt.close(fig)


if __name__ == "__main__":
    main()
