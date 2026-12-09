"""Compare saved BlitzRank runs with paired nDCG@10 and runtime tests."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytrec_eval

from evaluate_decisions import PRICES_PER_MILLION

OUTPUT = Path(__file__).resolve().parent / "blitzrank_outputs" / "decisions"
CACHE = Path(__file__).resolve().parent / ".cache" / "datasets"
LABELS = {
    ("openrouter/liquid/d1.3-ultra", "decision_boolean"): "d1.3-ultra (boolean)",
    ("openrouter/liquid/d1.3-ultra", "decisions_choice"): "d1.3-ultra (choice)",
    ("openrouter/typesafe/jev-1.14", "decision_boolean"): "Jev 1.14 (boolean)",
    ("openrouter/typesafe/jev-1.14", "decisions_choice"): "Jev 1.14 (choice)",
    ("openrouter/openai/gpt-6-luna", "listwise_rank_gpt"): "GPT-6 luna (RankGPT)",
}
PERMUTATIONS = 200_000
BOOTSTRAPS = 30_000


def load_measurements(output):
    summary = pd.read_csv(output / "summary.csv")
    summary["configuration"] = [LABELS.get((model, comparer), f"{model.removeprefix('openrouter/')} ({comparer})")
                                for model, comparer in zip(summary.model, summary.comparer)]
    datasets, runtimes, costs = {}, {}, {}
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
        scores, seconds, dollars = {}, {}, {}
        for row in runs.to_dict("records"):
            model, comparer = row["model"], row["comparer"]
            run_dir = output / dataset / comparer / model.replace("/", "--")
            run_file, = run_dir.rglob("results.trec")
            with run_file.open() as stream:
                per_query = evaluator.evaluate(pytrec_eval.parse_run(stream))
            values = pd.Series({qid: result["ndcg_cut_10"] for qid, result in per_query.items()})
            if set(values.index) != set(qrels) or round(values.mean(), 5) != row["NDCG@10"]:
                raise ValueError(f"Saved rankings did not reproduce the reported score for {dataset}, {model}, {comparer}")
            label = row["configuration"]
            scores[label] = values
            if comparer in ("decision_boolean", "decisions_choice"):
                with run_file.with_name("tasks.jsonl").open() as stream:
                    tasks = {task["query_idx"]: task for task in map(json.loads, stream)}
                if set(tasks) != set(range(len(query_ids))):
                    raise ValueError(f"Incomplete per-query times for {dataset}, {model}, {comparer}")
                seconds[label] = pd.Series({query_ids[idx]: task["latency_ms"] / 1000 for idx, task in tasks.items()})
                if model not in PRICES_PER_MILLION:
                    continue
                input_price, output_price = PRICES_PER_MILLION[model]
                dollars[label] = pd.Series({
                    query_ids[idx]: (task.get("input_tokens_total", 0) * input_price
                                     + task.get("output_tokens_total", 0) * output_price) / 1_000_000
                    for idx, task in tasks.items()
                })
                if not np.isclose(dollars[label].sum(), row["estimated_cost_usd"]):
                    raise ValueError(f"Per-query costs did not reproduce the reported cost for {dataset}, {model}, {comparer}")
        datasets[dataset] = pd.DataFrame(scores).sort_index()
        runtimes[dataset] = pd.DataFrame(seconds).sort_index()
        costs[dataset] = pd.DataFrame(dollars).sort_index()
    names = ["dataset", "query_id"]
    by_comparer = summary.drop_duplicates(["model", "comparer"]).pivot(index="model", columns="comparer", values="configuration")
    decision_pairs = [tuple(pair) for pair in by_comparer.reindex(columns=["decision_boolean", "decisions_choice"])
                      .dropna().itertuples(index=False, name=None)]
    return (pd.concat(datasets, names=names), pd.concat(runtimes, names=names), pd.concat(costs, names=names),
            summary.pivot(index="dataset", columns="configuration", values="elapsed_seconds"),
            summary.pivot(index="dataset", columns="configuration", values="estimated_cost_usd"), decision_pairs)


def paired_tests(scores, pairs, effect):
    """Compare configurations on matched queries for nDCG@10, latency, or cost.

    For each pair, subtract the second configuration from the first on each
    query both configurations ran, skipping pairs with no shared queries. Average within datasets, then average the dataset means so each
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
        if a not in scores or b not in scores:
            continue
        differences = (scores[a] - scores[b]).dropna()
        if differences.empty:
            continue
        groups = [part.to_numpy() for _, part in differences.groupby(level="dataset", sort=False)]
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


def write_report(output, stem, title, results, effect, effect_label, extra="", fmt="+.4f"):
    lines = [
        f"# {title}", "",
        f"| Configuration | Comparison | {effect_label} | 95% bootstrap CI | Raw permutation p |",
        "|---|---|---:|---:|---:|",
    ]
    for row in results.itertuples(index=False):
        lines.append(f"| {row.configuration} | {row.comparison} | {getattr(row, effect):{fmt}} | "
                     f"[{row.ci95_low:{fmt}}, {row.ci95_high:{fmt}}] | {row.p_raw:.4g} |")
    report = "\n".join(lines) + "\n" + extra
    results.to_csv(output / f"{stem}.csv", index=False)
    (output / f"{stem}.md").write_text(report, encoding="utf-8")
    print(report)


def main(output):
    scores, runtimes, costs, wall_times, total_costs, decision_pairs = load_measurements(output)
    scores.to_csv(output / "per_query_ndcg10.csv")
    runtimes.to_csv(output / "per_query_runtime_seconds.csv")
    costs.to_csv(output / "per_query_cost_usd.csv")
    write_report(
        output, "ndcg_significance", "Paired nDCG@10 tests",
        paired_tests(scores, itertools.combinations(sorted(scores.columns, key=lambda label: list(LABELS.values()).index(label)
                                                     if label in LABELS.values() else len(LABELS)), 2), "delta_ndcg10"),
        "delta_ndcg10", "Δ nDCG@10",
    )

    for per_query, totals, stem, title, effect, effect_label, fmt, total_name, heading, unit, suffix, total_fmt in (
        (runtimes, wall_times, "runtime_significance", "Paired runtime tests", "delta_seconds_per_query",
         "Δ seconds/query", "+.4f", "wall_time", "End-to-end wall time", "s", "seconds", ".1f"),
        (costs, total_costs, "cost_significance", "Paired cost tests", "delta_usd_per_query",
         "Δ USD/query", "+.6f", "cost", "Total estimated cost", "USD", "usd", ".4f"),
    ):
        results = paired_tests(per_query, decision_pairs, effect)
        if results.empty:
            print(f"Skipping {title.lower()}: no model has both boolean and choice results")
            continue
        total_rows = []
        for boolean, choice in results[["configuration", "comparison"]].itertuples(index=False):
            shared = totals[[boolean, choice]].dropna()
            boolean_total, choice_total = shared[boolean], shared[choice]
            delta = boolean_total - choice_total
            total_rows.append({"model": boolean.split(" (")[0], f"boolean_total_{suffix}": boolean_total.sum(),
                               f"choice_total_{suffix}": choice_total.sum(),
                               f"{total_name}_delta_{suffix}": delta.sum()})
        results = pd.concat([results, pd.DataFrame(total_rows)], axis=1)
        total_report = [
            "", f"## {heading}", "",
            f"| Model | Boolean total ({unit}) | Choice total ({unit}) | Δ {total_name.replace('_', ' ')} ({unit}) |",
            "|---|---:|---:|---:|",
        ]
        for row in total_rows:
            model, boolean_total, choice_total, delta = row.values()
            total_report.append(f"| {model} | {boolean_total:{total_fmt}} | {choice_total:{total_fmt}} | "
                                f"{delta:+{total_fmt}} |")
        write_report(output, stem, title, results, effect, effect_label, "\n".join(total_report) + "\n", fmt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, nargs="?", default=OUTPUT,
                        help="directory containing summary.csv and the saved runs")
    main(parser.parse_args().output_dir)
