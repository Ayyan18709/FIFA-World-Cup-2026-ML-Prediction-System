"""
FIFA World Cup 2026 -- Master Prediction Pipeline
Run: python -m main  OR  python main.py
"""
import os, sys, json, time
import io

# Force UTF-8 stdout on Windows to handle unicode
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

# Rich with forced terminal so it works on Windows CMD
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn

sys.path.insert(0, os.path.dirname(__file__))
console = Console(force_terminal=True)


def main():
    console.print(Panel.fit(
        "[bold yellow]FIFA WORLD CUP 2026[/]\n"
        "[cyan]Machine Learning Prediction System[/]\n"
        "[dim]100,000 Monte Carlo Simulations | 5-Model Ensemble | 48 Teams | 12 Groups[/]",
        border_style="gold1",
    ))

    # ── STEP 1: Train models ─────────────────────────────────────────────────
    console.print("\n[bold cyan]Step 1/4  Training Match Prediction Models...[/]")
    from src.models.match_predictor import build_and_train
    trained = build_and_train(n_matches=8000)
    console.print("[green]Models trained and saved -> models/match_predictor.pkl[/]")

    # ── STEP 2: Run tournament simulations ───────────────────────────────────
    N_SIMS = 100_000
    console.print(f"\n[bold cyan]Step 2/4  Running {N_SIMS:,} Tournament Simulations...[/]")
    from src.simulation.tournament_sim import TournamentSimulator
    sim = TournamentSimulator(trained_models=trained)
    t0 = time.time()

    # Precompute ML probabilities, then simulate in 10 chunks for progress
    import warnings; warnings.filterwarnings("ignore")
    sim._cache = None
    console.print("  Precomputing ML match probabilities (one-time)...")
    from src.simulation.tournament_sim import build_prob_cache
    sim._cache = build_prob_cache(sim.trained)
    console.print(f"  Cached {len(sim._cache)} match probabilities")

    CHUNKS = 10
    chunk = N_SIMS // CHUNKS
    probs_accum = None
    with Progress(
        SpinnerColumn(),
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:.0f}%"),
        console=console,
    ) as prog:
        task = prog.add_task("Simulating...", total=N_SIMS)
        for i in range(CHUNKS):
            chunk_probs = sim.simulate(n=chunk, seed=i * 13)
            if probs_accum is None:
                probs_accum = chunk_probs
            else:
                for team in chunk_probs:
                    for stage in chunk_probs[team]:
                        probs_accum[team][stage] = (
                            probs_accum[team][stage] * i / (i + 1)
                            + chunk_probs[team][stage] / (i + 1)
                        )
            prog.advance(task, chunk)
    elapsed = time.time() - t0
    console.print(f"[green]{N_SIMS:,} simulations complete in {elapsed:.1f}s[/]")

    os.makedirs("reports", exist_ok=True)
    with open("reports/probs.json", "w") as f:
        json.dump(probs_accum, f, indent=2)

    # ── STEP 3: SHAP Analysis ────────────────────────────────────────────────
    console.print("\n[bold cyan]Step 3/4  Running SHAP Explainability Analysis...[/]")
    try:
        from src.explainability.shap_analysis import run_shap_analysis
        shap_df = run_shap_analysis(trained, n_background=500)
        console.print("[green]SHAP analysis complete[/]")
    except Exception as e:
        console.print(f"[yellow]SHAP skipped: {e}[/]")
        shap_df = pd.DataFrame({"feature": ["Elo Difference"], "mean_abs_shap": [1.0]})

    # ── STEP 4: Generate Report ──────────────────────────────────────────────
    console.print("\n[bold cyan]Step 4/4  Generating Reports and Visualizations...[/]")
    from src.reporting.report_generator import generate_html_report, _confidence_interval
    report_path = generate_html_report(probs_accum, shap_df)
    console.print(f"[green]Report -> {report_path}[/]")

    # ── Print final rankings ─────────────────────────────────────────────────
    ranked = sorted(probs_accum.items(), key=lambda x: x[1]["winner"], reverse=True)
    console.print("\n")
    console.print(Panel("[bold yellow]WORLD CUP WIN PROBABILITIES[/]", border_style="gold1"))

    table = Table(show_header=True, header_style="bold yellow", border_style="dim", min_width=110)
    table.add_column("#",        style="bold",       width=4)
    table.add_column("Team",     style="bold white", width=18)
    table.add_column("Win %",    style="bold green", justify="right", width=8)
    table.add_column("Final %",  justify="right", width=9)
    table.add_column("SF %",     justify="right", width=8)
    table.add_column("QF %",     justify="right", width=8)
    table.add_column("95% CI",   width=18)

    medals = {1: "#1", 2: "#2", 3: "#3"}
    for i, (team, r) in enumerate(ranked[:20], 1):
        lo, hi = _confidence_interval(r["winner"])
        medal = medals.get(i, str(i))
        table.add_row(
            medal, team,
            f"{r['winner']*100:.2f}%",
            f"{r['final']*100:.1f}%",
            f"{r['sf']*100:.1f}%",
            f"{r['qf']*100:.1f}%",
            f"{lo*100:.2f}%-{hi*100:.2f}%",
        )
    console.print(table)

    dark_horses = [t for t, r in ranked if 0.01 < r["winner"] < 0.06][:5]
    console.print(f"\n[bold cyan]Dark Horses:[/] {', '.join(dark_horses)}")
    console.print(f"[bold cyan]Most Likely Final:[/] {ranked[0][0]} vs {ranked[1][0]}")
    console.print(f"[bold cyan]Biggest Upset Risk:[/] {dark_horses[0] if dark_horses else 'N/A'}")
    console.print(f"\n[bold green]Full report saved: {os.path.abspath(report_path)}[/]\n")


if __name__ == "__main__":
    main()
