"""
CLI entrypoint for the Mumzworld CS Triage system.

Usage:
    # Interactive mode — type or paste an email
    python -m src.main

    # Process a single email from the test set
    python -m src.main --email-id email_01

    # Process all test emails
    python -m src.main --all

    # Process raw text directly
    python -m src.main --text "I want to return my order MW-2024-12345"
"""

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

from src.config import EMAILS_FILE
from src.triage import triage_email
from src.schemas import TriageResult, Urgency

console = Console()

# ── Urgency colour coding ────────────────────────────────────────────────────
URGENCY_COLORS = {
    Urgency.CRITICAL: "bold red",
    Urgency.HIGH: "red",
    Urgency.MEDIUM: "yellow",
    Urgency.LOW: "green",
}

URGENCY_EMOJI = {
    Urgency.CRITICAL: "🔴",
    Urgency.HIGH: "🟠",
    Urgency.MEDIUM: "🟡",
    Urgency.LOW: "🟢",
}


def _load_emails() -> list[dict]:
    """Load test emails from the JSON file."""
    with open(EMAILS_FILE, encoding="utf-8") as f:
        return json.load(f)


def _display_result(result: TriageResult, email_id: str = "") -> None:
    """Render a triage result as a rich formatted panel."""
    urgency_style = URGENCY_COLORS.get(result.urgency, "white")
    urgency_emoji = URGENCY_EMOJI.get(result.urgency, "⚪")

    # ── Header table ─────────────────────────────────────────────────────
    header = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    header.add_column("Key", style="bold cyan", width=20)
    header.add_column("Value")

    if email_id:
        header.add_row("Email ID", email_id)
    header.add_row("Language", f"{result.detected_language.value}")
    if result.arabizi_normalized:
        header.add_row("Arabizi → Arabic", result.arabizi_normalized[:120] + "..." if len(result.arabizi_normalized) > 120 else result.arabizi_normalized)
    header.add_row("Intent", f"[bold]{result.intent.value}[/bold]")
    if result.secondary_intent:
        header.add_row("Secondary Intent", result.secondary_intent.value)
    header.add_row(
        "Urgency", f"{urgency_emoji} [{urgency_style}]{result.urgency.value}[/{urgency_style}]"
    )
    header.add_row("Confidence", f"{result.confidence:.0%}")
    header.add_row(
        "Human Review",
        "[bold red]YES[/bold red]" if result.needs_human_review else "[green]No[/green]",
    )

    # ── Entities ─────────────────────────────────────────────────────────
    if result.entities.order_id:
        header.add_row("Order ID", result.entities.order_id)
    if result.entities.product:
        header.add_row("Product", result.entities.product)
    if result.entities.sentiment:
        header.add_row("Sentiment", result.entities.sentiment)

    if result.missing_info:
        header.add_row("Missing Info", ", ".join(result.missing_info))

    console.print(Panel(header, title="[bold]📋 Triage Result[/bold]", border_style="blue"))

    # ── Reasoning ────────────────────────────────────────────────────────
    console.print(Panel(result.reasoning, title="[bold]🧠 Reasoning[/bold]", border_style="dim"))

    # ── Suggested reply ──────────────────────────────────────────────────
    reply_style = "green" if not result.needs_human_review else "yellow"
    console.print(
        Panel(
            result.suggested_reply,
            title="[bold]💬 Suggested Reply[/bold]",
            border_style=reply_style,
        )
    )

    # ── Retrieved policies (collapsed) ───────────────────────────────────
    if result.retrieved_policies:
        policy_text = ""
        for i, p in enumerate(result.retrieved_policies, 1):
            snippet = p[:200] + "..." if len(p) > 200 else p
            policy_text += f"[dim]{i}. {snippet}[/dim]\n"
        console.print(Panel(policy_text, title="[bold]📑 Retrieved Policies[/bold]", border_style="dim"))

    console.print()


def _display_input(subject: str, body: str) -> None:
    """Show the input email before processing."""
    input_text = f"[bold]Subject:[/bold] {subject}\n\n{body}"
    console.print(
        Panel(
            input_text,
            title="[bold]📧 Input Email[/bold]",
            border_style="cyan",
        )
    )


def _process_email(subject: str, body: str, email_id: str = "") -> TriageResult:
    """Process a single email and display results."""
    _display_input(subject, body)

    with console.status("[bold blue]Triaging...[/bold blue]"):
        result = triage_email(subject, body)

    _display_result(result, email_id)
    return result


def _interactive_mode() -> None:
    """Interactive mode: user types/pastes an email."""
    console.print(
        Panel(
            "[bold]Mumzworld CS Triage System[/bold]\n"
            "AI-powered customer service email triage with Arabizi support\n\n"
            "Type an email subject and body, or press Ctrl+C to exit.",
            border_style="blue",
        )
    )

    while True:
        try:
            console.print("\n[bold cyan]Subject:[/bold cyan] ", end="")
            subject = input().strip()
            if not subject:
                console.print("[dim]Empty subject, skipping...[/dim]")
                continue

            console.print("[bold cyan]Body[/bold cyan] (enter a blank line to finish):")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            body = "\n".join(lines)

            if not body:
                console.print("[dim]Empty body, skipping...[/dim]")
                continue

            _process_email(subject, body)

        except KeyboardInterrupt:
            console.print("\n[dim]Goodbye![/dim]")
            break
        except EOFError:
            break


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mumzworld CS Triage — AI-powered email classification"
    )
    parser.add_argument(
        "--email-id",
        type=str,
        help="Process a specific email by ID (e.g., email_01)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all test emails",
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Process raw text directly (subject inferred as first line)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON instead of rich formatting",
    )
    args = parser.parse_args()

    if args.text:
        lines = args.text.strip().split("\n")
        subject = lines[0] if lines else "No subject"
        body = "\n".join(lines[1:]) if len(lines) > 1 else lines[0]
        result = _process_email(subject, body)
        if args.json:
            console.print_json(result.model_dump_json(indent=2))

    elif args.email_id:
        emails = _load_emails()
        email = next(
            (e for e in emails if e["id"] == args.email_id), None
        )
        if not email:
            console.print(f"[red]Email ID '{args.email_id}' not found.[/red]")
            sys.exit(1)
        result = _process_email(
            email.get("subject", "No subject"),
            email["body"],
            email["id"],
        )
        if args.json:
            console.print_json(result.model_dump_json(indent=2))

    elif args.all:
        emails = _load_emails()
        console.print(
            f"[bold]Processing {len(emails)} emails...[/bold]\n"
        )
        results = []
        for email in emails:
            try:
                result = _process_email(
                    email.get("subject", "No subject"),
                    email["body"],
                    email["id"],
                )
                results.append(
                    {"id": email["id"], "status": "ok", "result": result}
                )
            except Exception as e:
                console.print(
                    f"[red]Error processing {email['id']}: {e}[/red]"
                )
                results.append(
                    {"id": email["id"], "status": "error", "error": str(e)}
                )
            console.rule()

        # Summary table
        summary = Table(title="📊 Summary", box=box.ROUNDED)
        summary.add_column("Email ID", style="cyan")
        summary.add_column("Language")
        summary.add_column("Intent", style="bold")
        summary.add_column("Urgency")
        summary.add_column("Confidence")
        summary.add_column("Review?")

        for r in results:
            if r["status"] == "ok":
                res = r["result"]
                urg_emoji = URGENCY_EMOJI.get(res.urgency, "⚪")
                summary.add_row(
                    r["id"],
                    res.detected_language.value,
                    res.intent.value,
                    f"{urg_emoji} {res.urgency.value}",
                    f"{res.confidence:.0%}",
                    "⚠️" if res.needs_human_review else "✅",
                )
            else:
                summary.add_row(r["id"], "—", "ERROR", "—", "—", "—")

        console.print(summary)

    else:
        _interactive_mode()


if __name__ == "__main__":
    main()
