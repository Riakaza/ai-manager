#!/usr/bin/env python3
"""
AI Orchestrator V4.1 - Point d'entree CLI.
Usage:
  python main.py "ta tache"              # execution standard
  python main.py "ta tache" --mode debate # forcer un mode
  python main.py --analyze "ta tache"    # analyser sans executer
  python main.py --ranking               # voir le classement
  python main.py --stats                 # voir les stats
  python main.py --models                # lister les modeles
"""

import sys
import os
import argparse
import json

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from core.config import Config
from core.orchestrator import Orchestrator
from core.types import TaskRequest, OrchestrationMode, TaskTier

console = Console()


def show_analysis(orch, task, context=""):
    analysis = orch.supervisor.analyze(task, context)
    table = Table(title="Analyse Superviseur")
    table.add_column("Critere", style="cyan")
    table.add_column("Valeur", style="green")

    table.add_row("Difficulte", analysis.difficulty.value)
    table.add_row("Categorie", analysis.category.value)
    table.add_row("Mode recommande", analysis.recommended_mode.value)
    table.add_row("Tier", analysis.recommended_tier.value)
    table.add_row("Score minimum", str(analysis.min_score))
    table.add_row("Max iterations", str(analysis.estimated_iterations))
    console.print(table)

    console.print("\n[bold]Criteres de succes:[/bold]")
    for c in analysis.success_criteria:
        console.print(f"  [dim]-[/dim] {c}")

    best = orch.memory.get_best_model(analysis.category.value, analysis.difficulty.value)
    if best:
        console.print(f"\n[yellow]Modele recommande (historique):[/yellow] {best}")


def show_ranking(orch, category="", difficulty=""):
    rankings = orch.get_ranking(category, difficulty)
    if not rankings:
        console.print("[dim]Pas encore de donnees. Le classement se construit avec l'usage.[/dim]")
        return

    title = f"Classement Modeles"
    if category:
        title += f" ({category})"
    table = Table(title=title)
    table.add_column("#", style="bold")
    table.add_column("Modele")
    table.add_column("Score moy.", justify="right")
    table.add_column("Succes", justify="right")
    table.add_column("Duree moy.", justify="right")
    table.add_column("Iterations", justify="right")
    table.add_column("Taches", justify="right")

    for i, r in enumerate(rankings, 1):
        table.add_row(
            str(i),
            f"{r.model_id} ({r.provider})",
            f"{r.avg_score:.1f}",
            f"{r.success_rate*100:.0f}%",
            f"{r.avg_duration_ms:.0f}ms",
            f"{r.avg_iterations:.1f}",
            str(r.total_tasks),
        )
    console.print(table)


def show_stats(orch):
    stats = orch.get_stats()
    console.print(Panel(json.dumps(stats, indent=2), title="Statistiques"))


def show_models(orch):
    models = orch.registry.get_all_models()
    table = Table(title="Modeles Disponibles")
    table.add_column("Modele")
    table.add_column("Provider")
    table.add_column("Tier")
    table.add_column("Usage")
    table.add_column("Status")
    table.add_column("Score moy.")

    for m in models:
        usage = orch.registry.get_usage(m.id)
        status = "[red]QUOTA[/red]" if orch.registry.is_quota_likely_exceeded(m.id) else "[green]OK[/green]"
        model_stats = orch.memory.get_model_stats(m.id)
        score_str = f"{model_stats.avg_score:.1f}" if model_stats else "-"
        table.add_row(m.id, m.provider, m.tier.value, f"{usage}/{m.rpd}", status, score_str)

    console.print(table)
    console.print(f"\n[dim]Providers actifs: {', '.join(orch.get_available_providers())}[/dim]")


def run_task(orch, args):
    console.print(Panel(
        f"[bold cyan]AI Orchestrator V4.1[/bold cyan]\n"
        f"Mode: {args.mode} | Tier: {args.tier or 'auto'}",
        expand=False,
    ))

    request = TaskRequest(
        prompt=args.task,
        mode=OrchestrationMode(args.mode),
        tier=TaskTier(args.tier) if args.tier else None,
        preferred_provider=args.provider,
        preferred_model=args.model,
    )

    result = orch.run(request)

    if result.response:
        # Afficher le resultat
        title_parts = [
            f"[green]OK[/green]" if result.status.value == "success" else "[red]ECHEC[/red]",
            result.response.model_id,
            f"Score: {result.validation.score:.0f}/100" if result.validation else "",
            f"{result.total_attempts} iter.",
            f"{result.total_duration_ms:.0f}ms",
        ]
        console.print(Panel(
            result.response.content[:3000],
            title=" | ".join(t for t in title_parts if t),
        ))

        # Afficher progression des scores
        if result.history and len(result.history) > 1:
            scores = [h.get("score", 0) for h in result.history if "score" in h]
            if scores:
                console.print(f"[dim]Progression: {' -> '.join(f'{s:.0f}' for s in scores)}[/dim]")
    else:
        console.print(f"[red]Echec apres {result.total_attempts} tentatives[/red]")
        for h in result.history:
            console.print(f"  [dim]{h}[/dim]")


def main():
    parser = argparse.ArgumentParser(description="AI Orchestrator V4.1 — Tech Lead IA")
    parser.add_argument("task", nargs="?", help="Tache a executer")
    parser.add_argument("--mode", choices=["sequential", "debate", "specialization", "fallback"],
                        default="sequential")
    parser.add_argument("--tier", choices=["low", "medium", "high"])
    parser.add_argument("--provider", help="Forcer un provider")
    parser.add_argument("--model", help="Forcer un modele")
    parser.add_argument("--analyze", metavar="TASK", help="Analyser sans executer")
    parser.add_argument("--ranking", action="store_true", help="Classement des modeles")
    parser.add_argument("--ranking-category", help="Filtrer le classement par categorie")
    parser.add_argument("--stats", action="store_true", help="Statistiques")
    parser.add_argument("--models", action="store_true", help="Lister les modeles")
    args = parser.parse_args()

    config = Config()
    orch = Orchestrator(config)

    if args.analyze:
        show_analysis(orch, args.analyze)
    elif args.ranking:
        show_ranking(orch, args.ranking_category or "")
    elif args.stats:
        show_stats(orch)
    elif args.models:
        show_models(orch)
    elif args.task:
        run_task(orch, args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
