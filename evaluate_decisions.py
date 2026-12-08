"""Run or resume a subset of the Blitz-k10 benchmarks: uv run --env-file .env evaluate_decisions.py

Due to the dependency on pyserini, Java 21 is required as well.

If you experience failures related to Cuda, run with CUDA_VISIBLE_DEVICES=-1.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

from blitzrank import BlitzRank, evaluate
from blitzrank.engine.config import ComparerType

DATASETS = [
    "msmarco/dl19/bm25",
    "beir/trec-covid/bm25",
    "beir/webis-touche2020/bm25",
    "beir/trec-news/bm25",
]
MODELS = [
    ("openrouter/openai/gpt-6-luna", ComparerType.LISTWISE_RANK_GPT),
    ("openrouter/typesafe/jev-1.14", ComparerType.DECISIONS_CHOICE),
    ("openrouter/typesafe/jev-1.14", ComparerType.DECISIONS_BOOLEAN),
    ("openrouter/liquid/d1.3-ultra", ComparerType.DECISIONS_CHOICE),
    ("openrouter/liquid/d1.3-ultra", ComparerType.DECISIONS_BOOLEAN),
]


# OpenRouter standard rates in USD per million input/output tokens (2026-12-06).
PRICES_PER_MILLION = {
    "openrouter/openai/gpt-6-luna": (0.10, 0.50),
    "openrouter/typesafe/jev-1.14": (0.042, 0),
    "openrouter/liquid/d1.3-ultra": (0.042, 0),
}


def estimate_cost(task_log: Path, model: str, query_count: int) -> float | None:
    if not task_log.exists() or model not in PRICES_PER_MILLION:
        return None
    tasks = {}
    with task_log.open() as stream:
        for line in stream:
            task = json.loads(line)
            tasks[task["query_idx"]] = task
    if len(tasks) != query_count:
        return None
    input_price, output_price = PRICES_PER_MILLION[model]
    return sum(
        task.get("input_tokens_total", 0) * input_price
        + task.get("output_tokens_total", 0) * output_price
        for task in tasks.values()
    ) / 1_000_000


def logged_seconds(run_log: Path) -> float | None:
    if not run_log.exists():
        return None
    starts = []
    with run_log.open() as stream:
        for line in stream:
            timestamp, separator, _ = line.partition(" | ")
            if separator and len(timestamp) == 19 and timestamp[:4].isdigit():
                latest = datetime.fromisoformat(timestamp)
                if "Initializing experiment logger" in line:
                    starts.append([latest, latest])
                elif starts:
                    starts[-1][1] = latest
    return sum((end - start).total_seconds() for start, end in starts) if starts else None


def run(output_dir: Path, *, summary_only: bool = False):
    rows = []
    summary_file = output_dir / "summary.csv"
    for dataset in DATASETS:
        for model, comparer in MODELS:
            run_dir = output_dir / dataset / comparer.value / model.replace("/", "--")
            result_file = run_dir / "result.json"
            run_log = next(run_dir.rglob("run.log"), None)
            if result_file.exists():
                result = json.loads(result_file.read_text())
                status = "cached"
            elif summary_only:
                continue
            else:
                previous_seconds = logged_seconds(run_log) if run_log else None
                print(f"Running Blitz-k10 | {dataset} | {comparer.value} | {model}", flush=True)
                started = perf_counter()
                rankings, metrics = evaluate(
                    BlitzRank(window_size=10, comparer_type=comparer),
                    dataset=dataset, model=model, output_dir=run_dir,
                )
                result = {
                    "ranker": "Blitz-k10", "dataset": dataset, "comparer": comparer.value,
                    "model": model, "rankings": rankings, "metrics": metrics,
                    "elapsed_seconds": (previous_seconds or 0) + perf_counter() - started,
                }
                temporary = result_file.with_suffix(".tmp")
                temporary.write_text(json.dumps(result))
                temporary.replace(result_file)
                run_log = next(run_dir.rglob("run.log"), None)
                status = "done"

            elapsed = result.get("elapsed_seconds")
            if elapsed is None and run_log:
                elapsed = logged_seconds(run_log)
            cost = estimate_cost(run_log.with_name("tasks.jsonl"), model, len(result["rankings"])) if run_log else None
            metrics = result["metrics"]
            rows.append({
                "ranker": "Blitz-k10", "dataset": dataset, "comparer": comparer.value, "model": model,
                "elapsed_seconds": elapsed, "estimated_cost_usd": cost, **metrics,
            })
            temporary = summary_file.with_suffix(".tmp")
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(summary_file)

            time_label = f"{elapsed:.1f}s" if elapsed is not None else "n/a"
            cost_label = f"${cost:.4f}" if cost is not None else "n/a"
            scores = " | ".join(f"{key}={value:.3f}" for key, value in metrics.items() if key.endswith("@10"))
            print(f"Blitz-k10 | {dataset:<28} | {comparer.value:<17} | {model:<30} | "
                  f"time={time_label} | est. cost={cost_label} | {scores} ({status})", flush=True)

    if rows:
        costs = [row["estimated_cost_usd"] for row in rows if row["estimated_cost_usd"] is not None]
        if costs:
            print(f"Estimated API cost: ${sum(costs):.4f} across {len(costs)}/{len(rows)} reported runs "
                  "(standard token rates, not OpenRouter billing).")
        print(f"Summary: {summary_file}")
    else:
        print(f"No completed runs in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("blitzrank_outputs/decisions"),
                        help="directory for resumable checkpoints, results, and summary.csv")
    parser.add_argument("--summary-only", action="store_true", help="report completed runs without starting evaluations")
    args = parser.parse_args()
    run(args.output_dir, summary_only=args.summary_only)
