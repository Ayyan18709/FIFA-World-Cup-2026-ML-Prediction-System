"""Generate synthetic-but-realistic historical match dataset for model training."""
import numpy as np
import pandas as pd
from src.data.tournament_data import ELO_RATINGS, FIFA_RANKINGS, ALL_TEAMS


def _win_prob_elo(elo_home: float, elo_away: float, home_adv: float = 65.0) -> tuple:
    """Dixon-Coles style Elo win probability."""
    dr = (elo_home + home_adv - elo_away) / 400.0
    p_home = 1 / (1 + 10 ** (-dr))
    p_draw = max(0.05, 0.26 - abs(dr) * 0.06)
    p_home = p_home * (1 - p_draw)
    p_away = max(0.0, 1 - p_home - p_draw)
    total = p_home + p_draw + p_away
    return p_home/total, p_draw/total, p_away/total


def generate_historical_dataset(n_matches: int = 8000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic historical international match dataset.
    Each row is a match with team features + result label.
    """
    rng = np.random.default_rng(seed)
    teams = list(ELO_RATINGS.keys())
    rows = []
    for _ in range(n_matches):
        t1, t2 = rng.choice(teams, size=2, replace=False)
        elo1 = ELO_RATINGS[t1] + rng.normal(0, 30)
        elo2 = ELO_RATINGS[t2] + rng.normal(0, 30)
        r1   = FIFA_RANKINGS.get(t1, 60)
        r2   = FIFA_RANKINGS.get(t2, 60)
        neutral = rng.random() < 0.5
        hadv   = 0.0 if neutral else 65.0

        ph, pd_, pa = _win_prob_elo(elo1, elo2, hadv)
        outcome = rng.choice([0, 1, 2], p=[ph, pd_, pa])  # 0=home win,1=draw,2=away win

        rows.append({
            "home_team":          t1,
            "away_team":          t2,
            "home_elo":           elo1,
            "away_elo":           elo2,
            "elo_diff":           elo1 - elo2,
            "home_rank":          r1,
            "away_rank":          r2,
            "rank_diff":          r2 - r1,          # positive = home better
            "neutral":            int(neutral),
            "home_xg":            max(0.2, rng.normal(1.5 + (elo1-elo2)/600, 0.4)),
            "away_xg":            max(0.2, rng.normal(1.5 + (elo2-elo1)/600, 0.4)),
            "home_poss":          rng.normal(50 + (elo1-elo2)/100, 5),
            "home_star_power":    rng.normal(70 + (r2-r1)*0.3, 8),
            "away_star_power":    rng.normal(70 + (r1-r2)*0.3, 8),
            "result":             outcome,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_historical_dataset()
    print(df.head())
    print(df["result"].value_counts())
