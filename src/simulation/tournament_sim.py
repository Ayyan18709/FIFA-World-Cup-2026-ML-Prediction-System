"""
Monte Carlo tournament simulator — 100,000 full WC simulations.
Uses precomputed match probability cache for speed.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from typing import Dict, List, Tuple, Optional
from src.data.tournament_data import (
    GROUPS, UPCOMING_MATCHES, CURRENT_STANDINGS, ALL_TEAMS, ELO_RATINGS
)


_PEN_SCORES: Dict[str, float] = {
    "Argentina": 0.75, "Germany": 0.70, "Spain": 0.65, "France": 0.67,
    "England": 0.50, "Portugal": 0.65, "Brazil": 0.58, "Netherlands": 0.67,
    "Belgium": 0.60, "Morocco": 0.75, "Croatia": 0.80, "Italy": 0.50,
    "Colombia": 0.55, "Uruguay": 0.60, "Mexico": 0.55, "United States": 0.55,
    "Senegal": 0.58, "Japan": 0.60, "Switzerland": 0.65, "Ecuador": 0.50,
    "Austria": 0.55, "Norway": 0.55, "Turkey": 0.52, "South Korea": 0.58,
    "Algeria": 0.50, "Australia": 0.52, "Egypt": 0.55,
}


def _pen_prob(home: str, away: str) -> float:
    ph = _PEN_SCORES.get(home, 0.50)
    pa = _PEN_SCORES.get(away, 0.50)
    return ph / (ph + pa)


def _elo_probs(elo_h: float, elo_a: float, ko: bool = False,
               home_adv: float = 35.0) -> Tuple[float, float, float]:
    """Fast Elo-based probability. No draws in KO."""
    dr = (elo_h + (0 if ko else home_adv) - elo_a) / 400.0
    raw_ph = 1 / (1 + 10 ** (-dr))
    if ko:
        return raw_ph, 0.0, 1 - raw_ph
    p_draw = max(0.04, 0.24 - abs(raw_ph - 0.5) * 0.28)
    ph = raw_ph * (1 - p_draw)
    pa = (1 - raw_ph) * (1 - p_draw)
    return ph, p_draw, pa


def _ml_probs(home: str, away: str, neutral: bool, trained: dict) -> Tuple[float, float, float]:
    """Call ML ensemble — used for precompute only."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.models.match_predictor import predict_match
    r = predict_match(home, away, neutral=neutral, trained=trained)
    return r["p_home"], r["p_draw"], r["p_away"]


def build_prob_cache(trained: Optional[dict] = None) -> Dict[str, Tuple[float, float, float]]:
    """
    Precompute match probabilities for all possible pairs (group + all KO combos).
    Returns dict keyed by "home|away|ko" -> (ph, pd, pa).
    """
    cache: Dict[str, Tuple[float, float, float]] = {}
    elo = ELO_RATINGS

    # All unique pairs
    pairs = set()
    for m in UPCOMING_MATCHES:
        pairs.add((m["home"], m["away"], False))
    # All KO pairs (all combinations of 48 teams)
    teams = list(ELO_RATINGS.keys())
    for i, t1 in enumerate(teams):
        for t2 in teams[i+1:]:
            pairs.add((t1, t2, True))
            pairs.add((t2, t1, True))

    for h, a, ko in pairs:
        key = f"{h}|{a}|{int(ko)}"
        if key in cache:
            continue
        if trained and not ko:
            try:
                ph, pd, pa = _ml_probs(h, a, neutral=False, trained=trained)
            except Exception:
                ph, pd, pa = _elo_probs(elo.get(h, 1550), elo.get(a, 1550), ko)
        else:
            ph, pd, pa = _elo_probs(elo.get(h, 1550), elo.get(a, 1550), ko)
        cache[key] = (ph, pd, pa)
    return cache


class TournamentSimulator:
    def __init__(self, trained_models: Optional[dict] = None,
                 elo_override: Optional[Dict[str, float]] = None):
        self.elo = dict(ELO_RATINGS)
        if elo_override:
            self.elo.update(elo_override)
        self.trained = trained_models
        self._cache: Optional[Dict] = None

    def _get_probs(self, home: str, away: str, ko: bool) -> Tuple[float, float, float]:
        key = f"{home}|{away}|{int(ko)}"
        if self._cache and key in self._cache:
            return self._cache[key]
        return _elo_probs(self.elo.get(home, 1550), self.elo.get(away, 1550), ko)

    def _simulate_group_stage(self, rng) -> Dict[str, List[Dict]]:
        standings = {}
        for grp, teams in GROUPS.items():
            standings[grp] = {}
            for t in CURRENT_STANDINGS[grp]:
                standings[grp][t["team"]] = dict(t)

        for m in UPCOMING_MATCHES:
            g, h, a = m["group"], m["home"], m["away"]
            ph, pd_, pa = self._get_probs(h, a, ko=False)
            # Normalize to ensure exact sum = 1.0
            total = ph + pd_ + pa
            ph /= total; pd_ /= total; pa /= total
            r = rng.choice([0, 1, 2], p=[ph, pd_, pa])
            elo_h, elo_a = self.elo.get(h, 1550), self.elo.get(a, 1550)
            hg = int(rng.poisson(max(0.4, 1.3 + (elo_h - elo_a) / 800)))
            ag = int(rng.poisson(max(0.4, 1.3 + (elo_a - elo_h) / 800)))
            if r == 0:   hg = max(hg, ag + 1)
            elif r == 1: ag = hg = max(hg, ag)
            else:        ag = max(ag, hg + 1)
            for team, gf, ga in [(h, hg, ag), (a, ag, hg)]:
                s = standings[g][team]
                s["played"] += 1; s["gf"] += gf; s["ga"] += ga; s["gd"] += gf - ga
            if r == 0:
                standings[g][h]["won"] += 1; standings[g][h]["points"] += 3
                standings[g][a]["lost"] += 1
            elif r == 1:
                standings[g][h]["drawn"] += 1; standings[g][h]["points"] += 1
                standings[g][a]["drawn"] += 1; standings[g][a]["points"] += 1
            else:
                standings[g][a]["won"] += 1; standings[g][a]["points"] += 3
                standings[g][h]["lost"] += 1

        return {
            g: sorted(d.values(), key=lambda x: (x["points"], x["gd"], x["gf"]), reverse=True)
            for g, d in standings.items()
        }

    def _get_qualifiers(self, standings: Dict[str, List[Dict]]) -> List[str]:
        q, thirds = [], []
        for grp in sorted(standings.keys()):
            rows = standings[grp]
            q.append(rows[0]["team"])
            q.append(rows[1]["team"])
            if len(rows) > 2:
                thirds.append(rows[2])
        thirds.sort(key=lambda x: (x["points"], x["gd"], x["gf"]), reverse=True)
        q += [t["team"] for t in thirds[:8]]
        return q  # 32 teams

    def _ko_match(self, home: str, away: str, rng) -> str:
        ph, _, pa = self._get_probs(home, away, ko=True)
        s = ph + pa
        ph /= s; pa /= s
        if rng.random() < ph:
            return home
        # Extra time — slight adjustment
        et_ph = ph + 0.03
        et_pa = pa + 0.03
        et_s = et_ph + et_pa
        if rng.random() < et_ph / et_s:
            return home
        # Penalties
        return home if rng.random() < _pen_prob(home, away) else away

    def simulate(self, n: int = 100_000, seed: int = 0) -> Dict[str, Dict[str, float]]:
        rng = np.random.default_rng(seed)
        stages = ["qualified", "r32", "r16", "qf", "sf", "final", "winner"]
        counts: Dict[str, Dict[str, int]] = {t: {s: 0 for s in stages} for t in ALL_TEAMS}

        for _ in range(n):
            standings = self._simulate_group_stage(rng)
            qualifiers = self._get_qualifiers(standings)

            for t in qualifiers:
                counts[t]["qualified"] += 1

            rng.shuffle(qualifiers)
            # R32
            r16 = []
            for i in range(0, 32, 2):
                w = self._ko_match(qualifiers[i], qualifiers[i+1], rng)
                r16.append(w)
                counts[w]["r32"] += 1
            # R16
            qf = []
            for i in range(0, 16, 2):
                w = self._ko_match(r16[i], r16[i+1], rng)
                qf.append(w)
                counts[w]["r16"] += 1
            # QF
            sf = []
            for i in range(0, 8, 2):
                w = self._ko_match(qf[i], qf[i+1], rng)
                sf.append(w)
                counts[w]["qf"] += 1
            # SF
            finalists = []
            for i in range(0, 4, 2):
                w = self._ko_match(sf[i], sf[i+1], rng)
                finalists.append(w)
                counts[w]["sf"] += 1
            # Final
            for t in finalists:
                counts[t]["final"] += 1
            champ = self._ko_match(finalists[0], finalists[1], rng)
            counts[champ]["winner"] += 1

        return {t: {s: counts[t][s] / n for s in stages} for t in ALL_TEAMS}

    def simulate_with_ml(self, n: int = 100_000, seed: int = 0) -> Dict[str, Dict[str, float]]:
        """Build probability cache from ML model then simulate at full speed."""
        print("Precomputing match probabilities from ML ensemble (one-time)...")
        self._cache = build_prob_cache(self.trained)
        print(f"  Cached {len(self._cache)} match probability pairs")
        return self.simulate(n=n, seed=seed)


if __name__ == "__main__":
    sim = TournamentSimulator()
    print("Running 50,000 simulations (Elo-only, fast)...")
    results = sim.simulate(n=50_000)
    ranked = sorted(results.items(), key=lambda x: x[1]["winner"], reverse=True)
    print(f"\n{'Team':<20} {'Win%':>8} {'Final%':>8} {'SF%':>8} {'QF%':>8}")
    for team, r in ranked[:16]:
        print(f"{team:<20} {r['winner']*100:>7.2f}% {r['final']*100:>7.2f}% "
              f"{r['sf']*100:>7.2f}% {r['qf']*100:>7.2f}%")
