"""Compare saved BlitzRank runs with paired nDCG@10 and runtime tests."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytrec_eval

OUTPUT = Path(__file__).resolve().parent / "blitzrank_outputs" / "decisions"
CACHE = Path(__file__).resolve().parent / ".cache" / "datasets"
LABELS = {
    ("openrouter/liquid/d1.3-ultra", "decision_boolean"): "D1.3 Ultra (boolean)",
    ("openrouter/liquid/d1.3-ultra", "decisions_choice"): "D1.3 Ultra (choice)",
    ("openrouter/typesafe/jev-1.14", "decision_boolean"): "JeV 1.14 (boolean)",
    ("openrouter/typesafe/jev-1.14", "decisions_choice"): "JeV 1.14 (choice)",
    ("openrouter/openai/gpt-6-luna", "listwise_rank_gpt"): "GPT-6 Luna (RankGPT)",
}
RUNTIME_PAIRS = [
    (LABELS[model, "decision_boolean"], LABELS[model, "decisions_choice"])
    for model in ("openrouter/liquid/d1.3-ultra", "openrouter/typesafe/jev-1.14")
]
PERMUTATIONS = 200_000
BOOTSTRAPS = 30_000


def load_measurements():
    summary = pd.read_csv(OUTPUT / "summary.csv")
    datasets, runtimes = {}, {}
    for dataset, runs in summary.groupby("dataset", sort=False):
        collection, split, _ = dataset.split("/")
        cache_name = f"{split}-passage" if collection == "msmarco" else f"beir-v1.0.0-{split}-test"
        cache, = (CACHE / cache_name).glob("*_bm25flat_k100.json")
        data = json.loads(cache.read_bytes())["data"]
        qrels = {
            qid: {doc.replace(" ", "_"): int(grade) for doc, grade in docs.items()}
            for qid, docs in data["qrels"].items()
        }
        query_ids = [str(item["hits"][0]["qid"]) for item in data["results"]]
        evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
        scores, seconds = {}, {}
        for row in runs.to_dict("records"):
            model, comparer = row["model"], row["comparer"]
            run_dir = OUTPUT / dataset / comparer / model.replace("/", "--")
            run_file, = run_dir.rglob("results.trec")
            with run_file.open() as stream:
                per_query = evaluator.evaluate(pytrec_eval.parse_run(stream))
            values = pd.Series({qid: result["ndcg_cut_10"] for qid, result in per_query.items()})
            if set(values.index) != set(qrels) or round(values.mean(), 5) != row["NDCG@10"]:
                raise ValueError(f"Saved rankings did not reproduce the reported score for {dataset}, {model}, {comparer}")
            label = LABELS[model, comparer]
            scores[label] = values
            if comparer in ("decision_boolean", "decisions_choice"):
                with run_file.with_name("tasks.jsonl").open() as stream:
                    tasks = {task["query_idx"]: task["latency_ms"] / 1000 for task in map(json.loads, stream)}
                if set(tasks) != set(range(len(query_ids))):
                    raise ValueError(f"Incomplete per-query times for {dataset}, {model}, {comparer}")
                seconds[label] = pd.Series({query_ids[idx]: duration for idx, duration in tasks.items()})
        datasets[dataset] = pd.DataFrame(scores).sort_index()
        runtimes[dataset] = pd.DataFrame(seconds).sort_index()
    names = ["dataset", "query_id"]
    wall_times = summary.assign(configuration=[LABELS[model, comparer] for model, comparer in zip(summary.model, summary.comparer)])
    return (pd.concat(datasets, names=names), pd.concat(runtimes, names=names),
            wall_times.pivot(index="dataset", columns="configuration", values="elapsed_seconds"))


def paired_tests(scores, pairs, effect):
    """Compare configurations on matched queries for nDCG@10 or latency.

    For each pair, subtract the second configuration from the first on each
    query. Average within datasets, then average the dataset means so each
    dataset contributes equally regardless of its query count.

    The 95% percentile bootstrap interval resamples paired query differences
    with replacement within each dataset. Separately, a two-sided permutation
    test randomly flips the sign of each query difference and counts draws
    at least as extreme as the observed effect in absolute value. Add one to
    both the count and the number of draws to get the unadjusted p-value.

    Runtime comparisons are exploratory: concurrent queries can share
    provider conditions, so query pairs are not independent run repeats.

    https://en.wikipedia.org/wiki/Bootstrapping_(statistics)
    https://en.wikipedia.org/wiki/Permutation_test#Paired_samples
    """
    rng = np.random.default_rng(20261207)
    results = []
    for a, b in pairs:
        groups = [part.to_numpy() for _, part in (scores[a] - scores[b]).groupby(level="dataset", sort=False)]
        observed = np.mean([group.mean() for group in groups])
        bootstrap = np.mean([group[rng.integers(len(group), size=(BOOTSTRAPS, len(group)))].mean(axis=1)
                             for group in groups], axis=0)
        lo, hi = np.quantile(bootstrap, [0.025, 0.975])

        weights = np.concatenate([group / (len(group) * len(groups)) for group in groups])
        extreme = 0
        for start in range(0, PERMUTATIONS, 5_000):
            batch_size = min(5_000, PERMUTATIONS - start)
            signs = 2 * rng.integers(0, 2, size=(batch_size, len(weights)), dtype=np.int8) - 1
            extreme += np.count_nonzero(np.abs(signs @ weights) >= abs(observed) - 1e-12)
        results.append({"configuration": a, "comparison": b, effect: observed,
                        "ci95_low": lo, "ci95_high": hi, "p_raw": (extreme + 1) / (PERMUTATIONS + 1)})
    return pd.DataFrame(results)


def write_report(stem, title, results, effect, effect_label, extra=""):
    lines = [
        f"# {title}", "",
        f"| Configuration | Comparison | {effect_label} | 95% bootstrap CI | Raw permutation p |",
        "|---|---|---:|---:|---:|",
    ]
    for row in results.itertuples(index=False):
        lines.append(f"| {row.configuration} | {row.comparison} | {getattr(row, effect):+.4f} | "
                     f"[{row.ci95_low:+.4f}, {row.ci95_high:+.4f}] | {row.p_raw:.4g} |")
    report = "\n".join(lines) + "\n" + extra
    results.to_csv(OUTPUT / f"{stem}.csv", index=False)
    (OUTPUT / f"{stem}.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    scores, runtimes, wall_times = load_measurements()
    scores.to_csv(OUTPUT / "per_query_ndcg10.csv")
    runtimes.to_csv(OUTPUT / "per_query_runtime_seconds.csv")
    write_report(
        "ndcg_significance", "Paired nDCG@10 tests",
        paired_tests(scores, itertools.combinations(LABELS.values(), 2), "delta_ndcg10"),
        "delta_ndcg10", "Δ nDCG@10",
    )

    runtime_results = paired_tests(runtimes, RUNTIME_PAIRS, "delta_seconds_per_query")
    wall_rows = []
    for boolean, choice in RUNTIME_PAIRS:
        boolean_seconds, choice_seconds = wall_times[boolean], wall_times[choice]
        delta = boolean_seconds - choice_seconds
        if delta.isna().any():
            raise ValueError(f"Incomplete wall times for {boolean} or {choice}")
        wall_rows.append({"model": boolean.split(" (")[0], "boolean_total_seconds": boolean_seconds.sum(),
                          "choice_total_seconds": choice_seconds.sum(), "wall_time_delta_seconds": delta.sum()})
    runtime_results = pd.concat([runtime_results, pd.DataFrame(wall_rows)], axis=1)
    wall_report = [
        "", "## End-to-end wall time", "",
        "| Model | Boolean total (s) | Choice total (s) | Δ wall time (s) |",
        "|---|---:|---:|---:|",
    ]
    for row in runtime_results.itertuples(index=False):
        wall_report.append(f"| {row.model} | {row.boolean_total_seconds:.1f} | {row.choice_total_seconds:.1f} | "
                           f"{row.wall_time_delta_seconds:+.1f} |")
    write_report(
        "runtime_significance", "Paired runtime tests",
        runtime_results, "delta_seconds_per_query", "Δ seconds/query", "\n".join(wall_report) + "\n",
    )


if __name__ == "__main__":
    main()
