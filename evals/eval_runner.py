"""
Evaluation harness for the Mumzworld CS Triage system.

Runs all 17+ test cases, compares predictions against ground truth,
and produces a structured report with per-metric scores.

Usage:
    python -m evals.eval_runner
    python -m evals.eval_runner --verbose
    python -m evals.eval_runner --save
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

# Adjust path so we can import src
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EMAILS_FILE, EVALS_DIR
from src.triage import triage_email
from src.schemas import TriageResult

console = Console()


def _load_test_data() -> tuple[list[dict], list[dict]]:
    """Load emails and their corresponding ground-truth test cases."""
    with open(EMAILS_FILE, encoding="utf-8") as f:
        emails = json.load(f)
    with open(EVALS_DIR / "test_cases.json", encoding="utf-8") as f:
        test_cases = json.load(f)

    # Build lookup
    email_map = {e["id"]: e for e in emails}
    test_list = []
    for tc in test_cases:
        email = email_map.get(tc["id"])
        if email:
            test_list.append({**tc, "email": email})
        else:
            console.print(f"[yellow]Warning: test case {tc['id']} has no matching email[/yellow]")

    return test_list, test_cases


def _evaluate_single(
    tc: dict, result: TriageResult
) -> dict:
    """Compare a single prediction against ground truth."""
    scores = {}

    # Intent accuracy
    expected_intent = tc["expected_intent"]
    actual_intent = result.intent.value
    scores["intent_correct"] = actual_intent == expected_intent

    # Urgency accuracy
    expected_urgency = tc["expected_urgency"]
    actual_urgency = result.urgency.value
    scores["urgency_correct"] = actual_urgency == expected_urgency

    # Language detection
    expected_lang = tc["expected_language"]
    actual_lang = result.detected_language.value
    scores["language_correct"] = actual_lang == expected_lang

    # Entity extraction (order ID)
    expected_entities = tc.get("expected_entities", {})
    expected_order_id = expected_entities.get("order_id")
    actual_order_id = result.entities.order_id
    if expected_order_id:
        scores["order_id_correct"] = actual_order_id == expected_order_id
    else:
        scores["order_id_correct"] = actual_order_id is None or actual_order_id == expected_order_id

    # Human review flag
    expected_review = tc.get("expected_needs_human_review", False)
    scores["human_review_correct"] = result.needs_human_review == expected_review

    # Schema validation (always passes if we get here — Pydantic enforces it)
    scores["schema_valid"] = True

    # Confidence calibration (heuristic check)
    if expected_intent == "out_of_scope":
        # Out-of-scope should have high confidence in the out_of_scope classification
        scores["confidence_appropriate"] = (
            actual_intent == "out_of_scope" and result.confidence >= 0.7
        )
    elif expected_review:
        # Cases needing review should have lower confidence
        scores["confidence_appropriate"] = result.confidence <= 0.8
    else:
        # Clear cases should have reasonable confidence
        scores["confidence_appropriate"] = result.confidence >= 0.5

    return scores


def run_eval(verbose: bool = False, save: bool = False) -> dict:
    """
    Run full evaluation suite.

    Returns a summary dict with aggregate metrics.
    """
    test_data, _ = _load_test_data()
    total = len(test_data)

    console.print(
        Panel(
            f"[bold]Running evaluation on {total} test cases[/bold]\n"
            "Comparing predictions against ground truth labels.",
            title="🧪 Eval Harness",
            border_style="blue",
        )
    )

    results = []
    errors = []

    for i, tc in enumerate(test_data, 1):
        email = tc["email"]
        email_id = tc["id"]

        console.print(f"  [{i}/{total}] Processing {email_id}...", end=" ")

        try:
            start = time.time()
            result = triage_email(
                email.get("subject", "No subject"),
                email["body"],
            )
            elapsed = time.time() - start

            scores = _evaluate_single(tc, result)
            results.append({
                "id": email_id,
                "scores": scores,
                "result": result,
                "elapsed": elapsed,
            })

            passed = sum(1 for v in scores.values() if v)
            total_checks = len(scores)
            status = "✅" if passed == total_checks else "⚠️"
            console.print(f"{status} ({passed}/{total_checks} checks, {elapsed:.1f}s)")

            if verbose and passed < total_checks:
                for k, v in scores.items():
                    if not v:
                        expected = tc.get(f"expected_{k.replace('_correct', '')}", "?")
                        actual = getattr(result, k.replace("_correct", ""), "?")
                        if hasattr(actual, "value"):
                            actual = actual.value
                        console.print(f"    ❌ {k}: expected={expected}, got={actual}")

        except Exception as e:
            console.print(f"❌ Error: {e}")
            errors.append({"id": email_id, "error": str(e)})

    # ── Aggregate metrics ────────────────────────────────────────────────
    metrics = _compute_aggregate_metrics(results)
    _display_report(results, errors, metrics)

    if save:
        _save_results(results, errors, metrics)

    return metrics


def _compute_aggregate_metrics(results: list[dict]) -> dict:
    """Compute aggregate accuracy for each metric."""
    if not results:
        return {}

    metric_keys = [
        "intent_correct",
        "urgency_correct",
        "language_correct",
        "order_id_correct",
        "human_review_correct",
        "schema_valid",
        "confidence_appropriate",
    ]

    metrics = {}
    for key in metric_keys:
        values = [r["scores"].get(key) for r in results if key in r["scores"]]
        if values:
            metrics[key] = {
                "accuracy": sum(1 for v in values if v) / len(values),
                "correct": sum(1 for v in values if v),
                "total": len(values),
            }

    return metrics


def _display_report(results: list, errors: list, metrics: dict) -> None:
    """Display the evaluation report."""
    console.print()

    # ── Metrics table ────────────────────────────────────────────────────
    table = Table(title="📊 Evaluation Results", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Accuracy", justify="center")
    table.add_column("Correct / Total", justify="center")
    table.add_column("Status", justify="center")

    thresholds = {
        "intent_correct": 0.85,
        "urgency_correct": 0.80,
        "language_correct": 0.95,
        "order_id_correct": 0.90,
        "human_review_correct": 0.70,
        "schema_valid": 1.0,
        "confidence_appropriate": 0.70,
    }

    friendly_names = {
        "intent_correct": "Intent Classification",
        "urgency_correct": "Urgency Classification",
        "language_correct": "Language Detection (incl. Arabizi)",
        "order_id_correct": "Order ID Extraction",
        "human_review_correct": "Human Review Flag",
        "schema_valid": "Schema Validation",
        "confidence_appropriate": "Confidence Calibration",
    }

    for key, data in metrics.items():
        acc = data["accuracy"]
        threshold = thresholds.get(key, 0.80)
        status = "✅ PASS" if acc >= threshold else "❌ FAIL"
        style = "green" if acc >= threshold else "red"

        table.add_row(
            friendly_names.get(key, key),
            f"[{style}]{acc:.0%}[/{style}]",
            f"{data['correct']}/{data['total']}",
            status,
        )

    console.print(table)

    if errors:
        console.print(f"\n[red]⚠️ {len(errors)} errors during evaluation:[/red]")
        for e in errors:
            console.print(f"  - {e['id']}: {e['error']}")

    # ── Per-case detail table ────────────────────────────────────────────
    detail = Table(title="📝 Per-Case Results", box=box.SIMPLE)
    detail.add_column("ID", style="cyan")
    detail.add_column("Lang")
    detail.add_column("Intent")
    detail.add_column("Urgency")
    detail.add_column("Conf")
    detail.add_column("Time")
    detail.add_column("Checks")

    for r in results:
        res = r["result"]
        scores = r["scores"]
        passed = sum(1 for v in scores.values() if v)
        total_checks = len(scores)
        check_style = "green" if passed == total_checks else "yellow"

        detail.add_row(
            r["id"],
            res.detected_language.value,
            res.intent.value,
            res.urgency.value,
            f"{res.confidence:.0%}",
            f"{r['elapsed']:.1f}s",
            f"[{check_style}]{passed}/{total_checks}[/{check_style}]",
        )

    console.print(detail)


def _save_results(results: list, errors: list, metrics: dict) -> None:
    """Save evaluation results to JSON."""
    output_dir = EVALS_DIR / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"eval_{timestamp}.json"

    serializable_results = []
    for r in results:
        serializable_results.append({
            "id": r["id"],
            "scores": r["scores"],
            "elapsed": r["elapsed"],
            "predicted": {
                "language": r["result"].detected_language.value,
                "intent": r["result"].intent.value,
                "urgency": r["result"].urgency.value,
                "confidence": r["result"].confidence,
                "needs_human_review": r["result"].needs_human_review,
                "order_id": r["result"].entities.order_id,
            },
        })

    output = {
        "timestamp": timestamp,
        "total_cases": len(results) + len(errors),
        "successful": len(results),
        "errors": len(errors),
        "metrics": metrics,
        "results": serializable_results,
        "error_details": errors,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    console.print(f"\n[green]Results saved to {output_file}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Run CS Triage evaluation")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show details for failed checks")
    parser.add_argument("--save", "-s", action="store_true", help="Save results to evals/results/")
    args = parser.parse_args()

    run_eval(verbose=args.verbose, save=args.save)


if __name__ == "__main__":
    main()
