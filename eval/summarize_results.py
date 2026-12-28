"""Render saved evaluation results as Markdown tables.

Usage (repo root):
    backend/.venv/Scripts/python.exe eval/summarize_results.py
    backend/.venv/Scripts/python.exe eval/summarize_results.py --split dev
    backend/.venv/Scripts/python.exe eval/summarize_results.py --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "eval" / "results"

# Display order for the experiment table; unknown labels are appended alphabetically.
PREFERRED_ORDER = [
    "baseline_dense_500",
    "chunk300_dense",
    "chunk800_dense",
    "hybrid_500",
    "rerank_dense_500",
    "hybrid_rerank_500",
    "final_baseline_test",
    "final_dense_500_test",
    "final_chunk300_dense_test",
    "final_chunk800_dense_test",
    "final_hybrid_500_test",
    "final_rerank_dense_500_test",
    "final_hybrid_rerank_500_test",
]


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _ratio(numerator: int | None, denominator: int | None) -> str:
    if numerator is None or not denominator:
        return "n/a"
    return f"{numerator}/{denominator}"


def _seconds(ms: float | None) -> str:
    if ms is None:
        return "n/a"
    return f"{ms / 1000:.1f}"


def load_results(split: str | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "summary" not in data or "meta" not in data:
            continue
        if split and data["meta"].get("split") != split:
            continue
        data["_path"] = path.name
        items.append(data)

    order = {label: index for index, label in enumerate(PREFERRED_ORDER)}
    items.sort(key=lambda item: (order.get(item["meta"]["label"], len(order)), item["meta"]["label"]))
    return items


def markdown_table(results: list[dict[str, Any]]) -> str:
    if not results:
        return "_No evaluation results found._"
    header = (
        "| Run | Split | Config | N | Retrieval hit | Answer correct | Citation accuracy | "
        "Refusal accuracy (unans.) | False refusal (ans.) | Overall task acc. | "
        "Latency mean / median / p95 (s) | Cost |"
    )
    lines = [
        header,
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for result in results:
        meta = result["meta"]
        summary = result["summary"]
        records = result["per_question"]
        config = meta["config"]
        chunking = f"{config['chunk_size_tokens']}/{config['chunk_overlap_tokens']}"
        retrieval = config["retrieval_mode"] + (" + rerank" if config["rerank_enabled"] else "")
        config_label = f"{retrieval}, chunk {chunking}, top_k {config['top_k']}"
        latency = summary["latency_ms"]
        correct_citations = sum(1 for r in records if r.get("citation_accurate") is True)
        citation_evaluated = summary["citations_evaluated"]
        if citation_evaluated == 0:
            citation_ratio = "n/a"
        elif summary["citation_accuracy"] is not None:
            citation_ratio = f"{correct_citations}/{citation_evaluated}"
        else:
            citation_ratio = "n/a"
        false_refusals = sum(1 for r in records if r["answerable"] and r.get("refused"))
        false_refusal_rate = false_refusals / summary["n_answerable"] if summary["n_answerable"] else None
        overall_correct = sum(1 for r in records if r.get("answer_correct") or r.get("correct_refusal"))
        overall_rate = overall_correct / summary["n_questions"] if summary["n_questions"] else None
        row = (
            "| `{label}` | {split} | {config} | {n} | {rh} ({rh_pct}) | {ac} ({ac_pct}) | "
            "{ca} ({ca_pct}) | {ra} ({ra_pct}) | {fr} ({fr_pct}) | {oa} ({oa_pct}) | "
            "{mean} / {median} / {p95} | ${cost:.2f} |"
        ).format(
            label=meta["label"],
            split=meta["split"],
            config=config_label,
            n=summary["n_questions"],
            rh=_ratio(summary["retrieval_hits"], summary["n_answerable"]),
            rh_pct=_pct(summary["retrieval_hit_rate"]),
            ac=_ratio(summary["answers_correct"], summary["n_answerable"]),
            ac_pct=_pct(summary["answer_correctness"]),
            ca=citation_ratio,
            ca_pct=_pct(summary["citation_accuracy"]),
            ra=_ratio(summary["correct_refusals"], summary["n_unanswerable"]),
            ra_pct=_pct(summary["refusal_accuracy_unanswerable"]),
            fr=f"{false_refusals}/{summary['n_answerable']}",
            fr_pct=_pct(false_refusal_rate),
            oa=f"{overall_correct}/{summary['n_questions']}",
            oa_pct=_pct(overall_rate),
            mean=_seconds(latency["mean_ms"]),
            median=_seconds(latency["median_ms"]),
            p95=_seconds(latency["p95_ms"]),
            cost=summary["cost"]["usd_total"],
        )
        lines.append(row)
    return "\n".join(lines)


def failure_lines(result: dict[str, Any]) -> list[str]:
    label = result["meta"]["label"]
    lines = [f"### `{label}` failures ({len(result['summary']['failures'])})", ""]
    if not result["summary"]["failures"]:
        lines.append("_None._")
    for failure in result["summary"]["failures"]:
        cited = ", ".join(failure["cited"]) if failure["cited"] else "none"
        reasons = "; ".join(failure["reasons"])
        lines.append(
            f"- **{failure['id']}** ({failure['category']}): {failure['question']} — {reasons}. "
            f"Gold: {failure['gold'] or 'n/a'}; cited: {cited}."
        )
    lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--json", action="store_true", help="Print compact JSON summary instead")
    parser.add_argument("--failures", action="store_true", help="Also print failure details")
    args = parser.parse_args()
    results = load_results(None if args.split == "all" else args.split)
    if args.json:
        compact = [
            {
                "label": item["meta"]["label"],
                "split": item["meta"]["split"],
                "config": item["meta"]["config"],
                "summary": {
                    key: value
                    for key, value in item["summary"].items()
                    if key not in {"by_category", "failures"}
                },
                "failures": item["summary"]["failures"],
            }
            for item in results
        ]
        print(json.dumps(compact, indent=2))
        return 0
    print(markdown_table(results))
    if args.failures:
        print()
        for item in results:
            print("\n".join(failure_lines(item)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
