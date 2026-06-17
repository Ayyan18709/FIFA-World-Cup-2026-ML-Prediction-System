"""Team-level feature engineering for FIFA WC 2026 prediction."""
import numpy as np
import pandas as pd
from src.data.tournament_data import (
    ALL_TEAMS, FIFA_RANKINGS, ELO_RATINGS, WC_HISTORY, GROUPS, PLAYED_MATCHES
)

# ── Raw squad/form data (research-based estimates, June 2026) ────────────────
TEAM_RAW: dict = {
    # team: [avg_age, squad_val_M, star_power, avg_rating, xg_per90, xga_per90,
    #         poss_pct, shots_pg, clean_sheet_pct, pen_conv, ko_win_pct,
    #         pen_shootout_pct, coach_score, chem_score, top5_players, ucl_players]
    "Argentina":     [28.1, 920, 97, 8.4, 2.41, 0.82, 58, 15.2, 0.58, 0.82, 0.74, 0.75, 90, 88, 12, 18],
    "Spain":         [26.8, 1050, 93, 8.3, 2.38, 0.78, 65, 14.8, 0.61, 0.78, 0.70, 0.60, 87, 91, 14, 20],
    "France":        [27.4, 1100, 95, 8.4, 2.35, 0.79, 57, 15.6, 0.59, 0.80, 0.72, 0.67, 85, 84, 13, 19],
    "England":       [27.2, 1080, 92, 8.2, 2.22, 0.84, 56, 14.5, 0.55, 0.76, 0.68, 0.50, 82, 83, 13, 21],
    "Portugal":      [28.5, 980, 91, 8.2, 2.18, 0.86, 55, 14.9, 0.54, 0.79, 0.66, 0.65, 84, 82, 12, 18],
    "Brazil":        [26.5, 1020, 94, 8.3, 2.30, 0.80, 61, 15.4, 0.60, 0.81, 0.71, 0.58, 83, 86, 13, 17],
    "Netherlands":   [27.0, 870, 89, 8.1, 2.15, 0.88, 57, 14.2, 0.53, 0.77, 0.67, 0.67, 81, 85, 11, 17],
    "Germany":       [26.2, 950, 88, 8.1, 2.20, 0.87, 60, 14.6, 0.55, 0.75, 0.65, 0.60, 86, 87, 12, 19],
    "Belgium":       [29.1, 780, 86, 8.0, 2.05, 0.90, 55, 13.8, 0.52, 0.74, 0.63, 0.60, 79, 80, 10, 15],
    "Morocco":       [26.8, 420, 82, 7.8, 1.85, 0.72, 50, 12.5, 0.62, 0.72, 0.69, 0.75, 85, 89, 7, 9],
    "Croatia":       [29.8, 350, 80, 7.7, 1.75, 0.85, 52, 12.1, 0.54, 0.80, 0.70, 0.80, 82, 84, 6, 8],
    "Italy":         [27.5, 700, 83, 7.9, 1.95, 0.78, 57, 13.2, 0.58, 0.73, 0.62, 0.50, 80, 83, 9, 14],
    "Colombia":      [27.0, 460, 84, 7.9, 2.08, 0.89, 54, 13.5, 0.51, 0.76, 0.60, 0.55, 77, 78, 8, 10],
    "Uruguay":       [28.5, 380, 81, 7.7, 1.88, 0.83, 48, 12.8, 0.55, 0.75, 0.64, 0.60, 78, 79, 7, 9],
    "Mexico":        [27.8, 380, 78, 7.6, 1.82, 0.91, 53, 13.0, 0.48, 0.71, 0.58, 0.55, 75, 76, 6, 7],
    "United States": [25.2, 620, 79, 7.7, 1.90, 0.88, 52, 13.4, 0.50, 0.72, 0.60, 0.55, 76, 78, 8, 12],
    "Senegal":       [26.5, 310, 80, 7.7, 1.80, 0.86, 49, 12.6, 0.53, 0.70, 0.59, 0.58, 78, 80, 7, 8],
    "Japan":         [26.1, 320, 79, 7.7, 1.88, 0.84, 54, 13.2, 0.54, 0.73, 0.63, 0.60, 80, 85, 6, 8],
    "Switzerland":   [28.2, 380, 76, 7.6, 1.78, 0.86, 53, 12.8, 0.52, 0.71, 0.60, 0.65, 77, 79, 7, 9],
    "Ecuador":       [25.8, 230, 74, 7.5, 1.70, 0.90, 48, 12.2, 0.48, 0.68, 0.55, 0.50, 74, 74, 5, 5],
    "Austria":       [26.5, 420, 77, 7.6, 1.85, 0.88, 54, 13.0, 0.50, 0.72, 0.58, 0.55, 76, 77, 7, 9],
    "Norway":        [26.2, 380, 80, 7.7, 2.00, 0.90, 51, 13.8, 0.50, 0.74, 0.60, 0.55, 75, 76, 7, 9],
    "Turkey":        [27.0, 350, 75, 7.5, 1.72, 0.91, 50, 12.5, 0.49, 0.70, 0.57, 0.52, 73, 74, 6, 7],
    "South Korea":   [26.8, 290, 76, 7.6, 1.80, 0.88, 52, 12.8, 0.51, 0.71, 0.59, 0.58, 77, 78, 6, 8],
    "Algeria":       [27.2, 200, 72, 7.4, 1.65, 0.92, 47, 11.8, 0.46, 0.67, 0.53, 0.50, 71, 72, 4, 4],
    "Australia":     [27.5, 210, 71, 7.3, 1.62, 0.93, 47, 11.5, 0.46, 0.66, 0.52, 0.52, 70, 72, 4, 4],
    "Iran":          [28.5, 140, 68, 7.1, 1.45, 0.85, 45, 10.8, 0.50, 0.64, 0.54, 0.55, 72, 74, 3, 2],
    "Egypt":         [27.8, 200, 71, 7.3, 1.60, 0.88, 48, 11.8, 0.49, 0.68, 0.55, 0.55, 73, 72, 4, 3],
    "Canada":        [26.0, 340, 75, 7.5, 1.78, 0.90, 51, 12.5, 0.49, 0.70, 0.57, 0.52, 74, 76, 6, 7],
    "Paraguay":      [27.2, 160, 67, 7.1, 1.48, 0.88, 44, 11.0, 0.48, 0.65, 0.52, 0.50, 68, 70, 3, 2],
    "Sweden":        [27.8, 260, 73, 7.4, 1.68, 0.89, 50, 12.0, 0.50, 0.70, 0.56, 0.55, 74, 75, 5, 7],
    "Scotland":      [27.5, 230, 70, 7.2, 1.58, 0.92, 49, 11.5, 0.46, 0.67, 0.52, 0.50, 71, 72, 4, 5],
    "Ivory Coast":   [26.5, 220, 72, 7.3, 1.65, 0.91, 48, 12.0, 0.47, 0.68, 0.54, 0.52, 72, 73, 5, 5],
    "Czechia":       [28.0, 200, 70, 7.2, 1.55, 0.90, 49, 11.2, 0.47, 0.67, 0.53, 0.52, 72, 73, 4, 6],
    "Saudi Arabia":  [26.5, 140, 65, 7.0, 1.40, 0.90, 44, 10.5, 0.46, 0.63, 0.50, 0.50, 68, 70, 2, 1],
    "Tunisia":       [27.5, 140, 65, 7.0, 1.38, 0.91, 44, 10.2, 0.46, 0.63, 0.50, 0.50, 69, 70, 2, 2],
    "DR Congo":      [26.0, 110, 64, 6.9, 1.35, 0.93, 43, 10.0, 0.44, 0.62, 0.49, 0.48, 67, 68, 2, 1],
    "Cape Verde":    [27.0, 90,  62, 6.8, 1.30, 0.92, 42, 9.8,  0.44, 0.61, 0.48, 0.48, 66, 68, 2, 1],
    "Panama":        [27.5, 80,  60, 6.7, 1.25, 0.91, 41, 9.5,  0.44, 0.60, 0.47, 0.48, 65, 67, 1, 1],
    "Ghana":         [26.5, 160, 66, 7.0, 1.42, 0.92, 46, 10.8, 0.45, 0.64, 0.51, 0.50, 68, 69, 3, 2],
    "Jordan":        [26.5, 60,  58, 6.6, 1.18, 0.88, 41, 9.2,  0.45, 0.59, 0.47, 0.48, 64, 66, 1, 0],
    "Qatar":         [26.8, 100, 61, 6.8, 1.28, 0.92, 44, 9.8,  0.43, 0.61, 0.47, 0.48, 63, 65, 1, 0],
    "Uzbekistan":    [25.5, 80,  59, 6.6, 1.20, 0.90, 42, 9.4,  0.43, 0.60, 0.47, 0.48, 63, 65, 1, 0],
    "South Africa":  [26.5, 120, 62, 6.8, 1.30, 0.93, 43, 10.0, 0.43, 0.61, 0.47, 0.48, 65, 66, 2, 1],
    "Curacao":       [26.0, 70,  58, 6.5, 1.15, 0.94, 40, 9.0,  0.42, 0.59, 0.46, 0.48, 62, 64, 1, 0],
    "Iraq":          [26.5, 80,  59, 6.6, 1.18, 0.93, 41, 9.2,  0.43, 0.59, 0.46, 0.48, 63, 65, 1, 0],
    "New Zealand":   [27.0, 80,  58, 6.5, 1.15, 0.95, 40, 9.0,  0.42, 0.58, 0.46, 0.48, 62, 63, 1, 0],
    "Haiti":         [25.5, 50,  55, 6.3, 1.05, 0.96, 38, 8.5,  0.40, 0.57, 0.44, 0.45, 60, 62, 0, 0],
}

COLS = [
    "avg_age", "squad_val_M", "star_power", "avg_rating",
    "xg_per90", "xga_per90", "poss_pct", "shots_pg",
    "clean_sheet_pct", "pen_conv", "ko_win_pct", "pen_shootout_pct",
    "coach_score", "chem_score", "top5_players", "ucl_players"
]


def build_team_features() -> pd.DataFrame:
    """Build full feature matrix for all 48 teams."""
    rows = []
    for team in ALL_TEAMS:
        raw = TEAM_RAW.get(team, [27, 100, 55, 6.5, 1.1, 0.95, 42, 9, 0.42, 0.60, 0.47, 0.48, 63, 65, 1, 0])
        hist = WC_HISTORY.get(team, {"wins": 0, "finals": 0, "semis": 0, "appearances": 0, "best_finish": 48})
        rank = FIFA_RANKINGS.get(team, 70)
        elo  = ELO_RATINGS.get(team, 1500.0)

        # Composite scores
        ranking_score   = max(0, 100 - (rank - 1) * 1.8)
        elo_norm        = (elo - 1480) / (2082 - 1480) * 100
        offensive_str   = raw[4] * 30 + raw[7] * 2 + raw[2] * 0.2
        defensive_str   = (1 - raw[5]) * 40 + raw[8] * 20 + (100 - rank) * 0.2
        historical_score = (hist["wins"] * 15 + hist["finals"] * 8 +
                            hist["semis"] * 4 + hist["appearances"] * 0.5)
        pressure_score  = (raw[10] * 40 + raw[11] * 30 + raw[9] * 20 + raw[8] * 10)

        # Current form from played matches
        gf = gd = pts = 0
        for m in PLAYED_MATCHES:
            if m["home"] == team:
                gf += m["hg"]; gd += m["hg"] - m["ag"]
                pts += 3 if m["hg"] > m["ag"] else (1 if m["hg"] == m["ag"] else 0)
            elif m["away"] == team:
                gf += m["ag"]; gd += m["ag"] - m["hg"]
                pts += 3 if m["ag"] > m["hg"] else (1 if m["hg"] == m["ag"] else 0)

        rows.append({
            "team":             team,
            "fifa_rank":        rank,
            "elo_rating":       elo,
            "ranking_score":    ranking_score,
            "elo_norm":         elo_norm,
            "avg_age":          raw[0],
            "squad_val_M":      raw[1],
            "star_power":       raw[2],
            "avg_rating":       raw[3],
            "xg_per90":         raw[4],
            "xga_per90":        raw[5],
            "poss_pct":         raw[6],
            "shots_pg":         raw[7],
            "clean_sheet_pct":  raw[8],
            "pen_conv":         raw[9],
            "ko_win_pct":       raw[10],
            "pen_shootout_pct": raw[11],
            "coach_score":      raw[12],
            "chem_score":       raw[13],
            "top5_players":     raw[14],
            "ucl_players":      raw[15],
            "offensive_str":    offensive_str,
            "defensive_str":    defensive_str,
            "historical_score": historical_score,
            "pressure_score":   pressure_score,
            "wc_wins":          hist["wins"],
            "wc_finals":        hist["finals"],
            "wc_semis":         hist["semis"],
            "wc_appearances":   hist["appearances"],
            "best_finish":      hist["best_finish"],
            "current_pts":      pts,
            "current_gf":       gf,
            "current_gd":       gd,
        })
    return pd.DataFrame(rows).set_index("team")


TEAM_FEATURES: pd.DataFrame = build_team_features()

if __name__ == "__main__":
    print(TEAM_FEATURES[["fifa_rank","elo_rating","star_power","offensive_str","defensive_str","historical_score"]].sort_values("elo_rating", ascending=False).head(16))
