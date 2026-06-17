"""
Generate full tournament simulation report with visualizations.
Produces: HTML report, PNG charts, CSV tables.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

from src.data.tournament_data import ALL_TEAMS, FIFA_RANKINGS, ELO_RATINGS, GROUPS
from src.features.team_features import TEAM_FEATURES


def _confidence_interval(p: float, n: int = 100_000) -> tuple:
    se = np.sqrt(p * (1 - p) / n)
    return max(0, p - 1.96*se), min(1, p + 1.96*se)


def generate_win_probability_chart(probs: dict, output_dir: str) -> str:
    """Bar chart: top 20 teams by win probability."""
    ranked = sorted(probs.items(), key=lambda x: x[1]["winner"], reverse=True)[:20]
    teams  = [r[0] for r in ranked]
    wins   = [r[1]["winner"] * 100 for r in ranked]

    colors = []
    palette = ["#FFD700","#C0C0C0","#CD7F32"] + ["#4A90D9"]*17
    for i, _ in enumerate(teams):
        colors.append(palette[min(i, len(palette)-1)])

    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor("#0A0E1A")
    ax.set_facecolor("#0A0E1A")

    bars = ax.barh(teams[::-1], wins[::-1], color=colors[::-1],
                   edgecolor="#1E2A3A", linewidth=0.8, height=0.72)
    for bar, val in zip(bars, wins[::-1]):
        ax.text(bar.get_width() + 0.08, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}%", va="center", ha="left",
                color="white", fontsize=10, fontweight="bold")

    ax.set_xlim(0, max(wins) * 1.25)
    ax.set_xlabel("Win Probability (%)", color="white", fontsize=12)
    ax.set_title("🏆 FIFA World Cup 2026 — Championship Win Probabilities",
                 color="white", fontsize=15, fontweight="bold", pad=15)
    ax.tick_params(colors="white", labelsize=10)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E2A3A")
    ax.xaxis.set_tick_params(color="#1E2A3A")
    ax.grid(axis="x", color="#1E2A3A", linewidth=0.5, alpha=0.7)

    path = f"{output_dir}/win_probability.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0A0E1A")
    plt.close()
    return path


def generate_stage_heatmap(probs: dict, output_dir: str) -> str:
    """Heatmap: all 48 teams × 6 stages."""
    ranked = sorted(probs.items(), key=lambda x: x[1]["winner"], reverse=True)
    teams  = [r[0] for r in ranked]
    stages = ["qualified", "r32", "r16", "qf", "sf", "final", "winner"]
    labels = ["Group\nQualify", "Round\nof 32", "Round\nof 16",
              "Quarter\nFinal", "Semi\nFinal", "Final", "Winner"]

    data = np.array([[probs[t][s] for s in stages] for t in teams]) * 100

    fig, ax = plt.subplots(figsize=(16, 22))
    fig.patch.set_facecolor("#0A0E1A")
    ax.set_facecolor("#0A0E1A")

    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(labels, color="white", fontsize=10)
    ax.set_yticks(range(len(teams)))
    ax.set_yticklabels(teams, color="white", fontsize=8)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    for i in range(len(teams)):
        for j in range(len(stages)):
            val = data[i, j]
            color = "black" if val > 50 else "white"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=6.5, color=color, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cbar.ax.tick_params(colors="white")
    cbar.set_label("Probability (%)", color="white", fontsize=10)
    ax.set_title("FIFA World Cup 2026 — Stage Probability Heatmap (All 48 Teams)",
                 color="white", fontsize=13, fontweight="bold", pad=20)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E2A3A")

    path = f"{output_dir}/stage_heatmap.png"
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor="#0A0E1A")
    plt.close()
    return path


def generate_power_ranking_chart(output_dir: str) -> str:
    """Radar chart of top 8 teams across 5 dimensions."""
    top8 = ["Argentina", "France", "Spain", "England",
            "Brazil", "Portugal", "Germany", "Netherlands"]
    dims = ["Offensive", "Defensive", "History", "Pressure", "Star Power"]

    def norm(vals):
        mn, mx = min(vals), max(vals)
        return [(v - mn) / (mx - mn + 1e-9) * 100 for v in vals]

    fig, axes = plt.subplots(2, 4, figsize=(20, 10),
                             subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("#0A0E1A")
    angles = np.linspace(0, 2*np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    colors_list = ["#FFD700","#4A90D9","#E74C3C","#2ECC71",
                   "#9B59B6","#E67E22","#1ABC9C","#E91E63"]

    for idx, (team, ax) in enumerate(zip(top8, axes.flatten())):
        ax.set_facecolor("#0D1117")
        if team not in TEAM_FEATURES.index:
            continue
        row = TEAM_FEATURES.loc[team]
        raw = [
            float(row["offensive_str"]),
            float(row["defensive_str"]),
            float(row["historical_score"]),
            float(row["pressure_score"]),
            float(row["star_power"]),
        ]
        all_vals = [TEAM_FEATURES.loc[t, c] for t in top8
                    for c in ["offensive_str","defensive_str","historical_score",
                               "pressure_score","star_power"]]
        normed = norm(raw)
        values = normed + normed[:1]
        ax.plot(angles, values, color=colors_list[idx], linewidth=2)
        ax.fill(angles, values, color=colors_list[idx], alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dims, size=7, color="white")
        ax.set_yticklabels([])
        ax.set_ylim(0, 100)
        ax.set_title(team, size=10, color=colors_list[idx],
                     fontweight="bold", pad=10)
        ax.grid(color="#1E2A3A", linewidth=0.5)
        ax.spines["polar"].set_color("#1E2A3A")

    fig.suptitle("FIFA World Cup 2026 — Team Power Profiles (Top 8)",
                 color="white", fontsize=14, fontweight="bold", y=1.01)
    path = f"{output_dir}/power_radar.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0A0E1A")
    plt.close()
    return path


def generate_html_report(probs: dict, shap_df: pd.DataFrame,
                         output_dir: str = "reports") -> str:
    """Generate a full HTML report."""
    os.makedirs(output_dir, exist_ok=True)

    chart1 = generate_win_probability_chart(probs, output_dir)
    chart2 = generate_stage_heatmap(probs, output_dir)
    chart3 = generate_power_ranking_chart(output_dir)

    ranked  = sorted(probs.items(), key=lambda x: x[1]["winner"], reverse=True)
    dark_horses = [t for t, r in ranked if 0.01 < r["winner"] < 0.06][:5]
    top_finalists = [ranked[0][0], ranked[1][0]]
    top_semis = [r[0] for r in ranked[:4]]

    rows_html = ""
    for i, (team, r) in enumerate(ranked[:48], 1):
        lo, hi = _confidence_interval(r["winner"])
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}"
        rows_html += f"""
        <tr class="{'top3' if i <= 3 else ''}">
            <td>{medal}</td>
            <td><strong>{team}</strong></td>
            <td>{FIFA_RANKINGS.get(team, '-')}</td>
            <td>{ELO_RATINGS.get(team, '-'):.0f}</td>
            <td>{r['qualified']*100:.1f}%</td>
            <td>{r['r32']*100:.1f}%</td>
            <td>{r['r16']*100:.1f}%</td>
            <td>{r['qf']*100:.1f}%</td>
            <td>{r['sf']*100:.1f}%</td>
            <td>{r['final']*100:.1f}%</td>
            <td><strong>{r['winner']*100:.2f}%</strong></td>
            <td>{lo*100:.2f}% – {hi*100:.2f}%</td>
        </tr>"""

    shap_rows = ""
    for _, row in shap_df.head(15).iterrows():
        pct = row["mean_abs_shap"] / shap_df["mean_abs_shap"].max() * 100
        shap_rows += f"""
        <tr>
            <td>{row['feature']}</td>
            <td><div class="bar-fill" style="width:{pct:.0f}%"></div></td>
            <td>{row['mean_abs_shap']:.4f}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FIFA World Cup 2026 — ML Prediction System</title>
<style>
  :root {{
    --bg: #0A0E1A; --surface: #0D1117; --border: #1E2A3A;
    --gold: #FFD700; --accent: #4A90D9; --text: #E8EAF0;
    --muted: #6B7280; --green: #10B981; --red: #EF4444;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.6; }}
  header {{ background: linear-gradient(135deg, #0A0E1A 0%, #1a2744 50%, #0A0E1A 100%);
           border-bottom: 2px solid var(--gold); padding: 40px 60px; text-align: center; }}
  header h1 {{ font-size: 2.6rem; font-weight: 800; color: var(--gold); letter-spacing: -1px; }}
  header p {{ font-size: 1.1rem; color: var(--muted); margin-top: 8px; }}
  .badge {{ display: inline-block; background: var(--accent); color: white;
            padding: 3px 12px; border-radius: 20px; font-size: 0.75rem;
            font-weight: 700; margin: 4px 2px; }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 40px 30px; }}
  .section {{ margin: 50px 0; }}
  h2 {{ font-size: 1.7rem; font-weight: 700; color: var(--gold);
        border-left: 4px solid var(--gold); padding-left: 15px; margin-bottom: 25px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border);
           border-radius: 12px; padding: 25px; margin: 15px 0; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }}
  .stat-card {{ background: var(--surface); border: 1px solid var(--border);
                border-radius: 10px; padding: 20px; text-align: center; }}
  .stat-card .value {{ font-size: 2rem; font-weight: 800; color: var(--gold); }}
  .stat-card .label {{ font-size: 0.85rem; color: var(--muted); margin-top: 4px; }}
  img {{ max-width: 100%; border-radius: 10px; border: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th {{ background: #1a2744; color: var(--gold); padding: 10px 8px;
        text-align: left; font-weight: 700; border-bottom: 2px solid var(--border); }}
  td {{ padding: 9px 8px; border-bottom: 1px solid var(--border); vertical-align: middle; }}
  tr:hover {{ background: #101828; }}
  .top3 td {{ color: var(--gold); }}
  .bar-fill {{ background: linear-gradient(90deg, var(--accent), var(--gold));
               height: 10px; border-radius: 5px; min-width: 4px; }}
  .highlight {{ background: #1a2744; border-radius: 8px; padding: 15px 20px;
                border-left: 4px solid var(--green); margin: 10px 0; }}
  .dark-horse {{ border-left-color: var(--accent); }}
  footer {{ border-top: 1px solid var(--border); padding: 30px 60px;
            text-align: center; color: var(--muted); font-size: 0.85rem; }}
  @media (max-width: 900px) {{ .grid-3 {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>

<header>
  <h1>🏆 FIFA World Cup 2026</h1>
  <h1 style="font-size:1.6rem; color:white; margin-top:8px;">Machine Learning Prediction System</h1>
  <p>100,000 Monte Carlo Simulations &nbsp;|&nbsp; 5-Model Ensemble &nbsp;|&nbsp; 48 Teams &nbsp;|&nbsp; 12 Groups</p>
  <div style="margin-top:15px;">
    <span class="badge">XGBoost</span><span class="badge">LightGBM</span>
    <span class="badge">CatBoost</span><span class="badge">Random Forest</span>
    <span class="badge">Logistic Regression</span><span class="badge">SHAP</span>
  </div>
  <p style="margin-top:15px; font-size:0.85rem; color:#6B7280;">
    Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')}
  </p>
</header>

<div class="container">

  <!-- Key Findings -->
  <div class="section">
    <h2>📊 Key Findings</h2>
    <div class="grid-3">
      <div class="stat-card">
        <div class="value">{ranked[0][0]}</div>
        <div class="label">🥇 Favourite to Win</div>
      </div>
      <div class="stat-card">
        <div class="value">{ranked[0][1]['winner']*100:.1f}%</div>
        <div class="label">Championship Probability</div>
      </div>
      <div class="stat-card">
        <div class="value">{" vs ".join(top_finalists)}</div>
        <div class="label">Most Likely Final</div>
      </div>
    </div>
    <div class="grid-3" style="margin-top:20px;">
      <div class="highlight">
        <strong>🌟 Top Semifinalists:</strong> {", ".join(top_semis)}
      </div>
      <div class="highlight dark-horse">
        <strong>🌙 Dark Horses:</strong> {", ".join(dark_horses)}
      </div>
      <div class="highlight" style="border-left-color: var(--red);">
        <strong>⚡ Upset Watch:</strong> {dark_horses[0] if dark_horses else "N/A"}
      </div>
    </div>
  </div>

  <!-- Win Probability Chart -->
  <div class="section">
    <h2>🎯 Championship Win Probabilities</h2>
    <img src="{os.path.basename(chart1)}" alt="Win Probability Chart">
  </div>

  <!-- Stage Heatmap -->
  <div class="section">
    <h2>🗺️ Tournament Stage Probability Heatmap</h2>
    <img src="{os.path.basename(chart2)}" alt="Stage Heatmap">
  </div>

  <!-- Power Radar -->
  <div class="section">
    <h2>📡 Team Power Profiles</h2>
    <img src="{os.path.basename(chart3)}" alt="Power Radar Charts">
  </div>

  <!-- Full Table -->
  <div class="section">
    <h2>📋 Full Probability Table — All 48 Teams</h2>
    <div class="card" style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>#</th><th>Team</th><th>FIFA Rank</th><th>Elo</th>
            <th>Qualify</th><th>R32</th><th>R16</th><th>QF</th>
            <th>SF</th><th>Final</th><th>Win %</th><th>95% CI</th>
          </tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>
  </div>

  <!-- SHAP Feature Importance -->
  <div class="section">
    <h2>🔍 SHAP Feature Importance</h2>
    <div class="card" style="overflow-x:auto;">
      <table>
        <thead><tr><th>Feature</th><th>Importance</th><th>Mean |SHAP|</th></tr></thead>
        <tbody>{shap_rows}</tbody>
      </table>
    </div>
    {"<img src='shap/shap_summary.png' alt='SHAP Summary'>" if os.path.exists(f"{output_dir}/shap/shap_summary.png") else ""}
  </div>

</div>

<footer>
  <p>FIFA World Cup 2026 ML Prediction System &nbsp;|&nbsp;
     Powered by XGBoost · LightGBM · CatBoost · SHAP &nbsp;|&nbsp;
     100,000 Monte Carlo Simulations</p>
  <p style="margin-top:8px;">⚠️ This is a probabilistic forecast. Football is unpredictable — upsets happen!</p>
</footer>
</body>
</html>"""

    out_path = f"{output_dir}/report.html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML report saved -> {out_path}")
    return out_path


if __name__ == "__main__":
    import joblib
    import pandas as pd
    trained = joblib.load("models/match_predictor.pkl")
    probs = json.load(open("reports/probs.json"))
    shap_df = pd.read_csv("reports/shap/feature_importance.csv")
    generate_html_report(probs, shap_df)
