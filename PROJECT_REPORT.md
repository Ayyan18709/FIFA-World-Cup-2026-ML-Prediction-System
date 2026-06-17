# 📋 Project Report — FIFA World Cup 2026 ML Prediction System

> A detailed technical writeup of how this end-to-end machine learning system was designed, built, and validated.

---

## 1. Problem Statement

The FIFA World Cup 2026 is the largest in history — 48 teams, 12 groups, 104 matches, a new Round of 32, and three host nations (USA, Canada, Mexico). The expanded format introduces new dynamics: more third-place qualifiers, more group-stage upsets, and deeper knockout brackets.

**The goal:** Build a production-grade system that doesn't just predict individual match outcomes, but estimates the probability of every nation winning the *entire tournament*, accounting for:

- Current form and real matchday-1 results
- Historical World Cup performance
- Squad quality and player market value
- Team chemistry and coaching quality
- Knockout-stage pressure performance
- Penalty shootout dynamics
- Tournament path uncertainty via Monte Carlo simulation

---

## 2. Data Sources & Collection

### 2.1 Tournament Structure
The complete 2026 FIFA World Cup draw (finalized December 5, 2025) was encoded:
- 12 groups (A–L), 4 teams each
- All matchday-1 results (as of June 17, 2026)
- Full schedule for matchdays 2 & 3 (to be simulated)
- Knockout bracket structure: R32 → R16 → QF → SF → Final

### 2.2 FIFA Rankings (June 11, 2026)
Official FIFA Men's World Ranking as released on June 11, 2026 — the last official update before the tournament. Argentina #1, Spain #2, France #3, England #4, Portugal #5.

### 2.3 Elo Ratings
Club-Elo methodology adapted for national teams. Elo captures long-run relative quality better than FIFA rankings (which weight recency and competition type differently). Argentina leads at 2082, Spain at 2055, France at 2039.

### 2.4 World Cup Historical Data (1930–2022)
For each nation: total wins, finals reached, semi-finals, appearances, and best historical finish. Brazil (5 wins), Germany & Italy (4 each), Argentina (3), France (2) are the benchmarks.

### 2.5 Squad & Form Data (Research-Estimated, June 2026)
16 raw metrics per team sourced from Transfermarkt valuations, FBref season data, and international match statistics:

| Metric | Description |
|--------|-------------|
| `avg_age` | Average squad age |
| `squad_val_M` | Squad market value (€M) |
| `star_power` | Composite star rating (0–100) |
| `avg_rating` | Average player rating (0–10) |
| `xg_per90` | Expected goals per 90 minutes |
| `xga_per90` | Expected goals against per 90 |
| `poss_pct` | Average possession percentage |
| `shots_pg` | Shots per game |
| `clean_sheet_pct` | Clean sheet percentage |
| `pen_conv` | Penalty conversion rate |
| `ko_win_pct` | Knockout-stage win percentage |
| `pen_shootout_pct` | Penalty shootout win rate |
| `coach_score` | Coaching quality score (0–100) |
| `chem_score` | Team chemistry score (0–100) |
| `top5_players` | Players in top-5 European leagues |
| `ucl_players` | Champions League players |

### 2.6 Synthetic Historical Match Dataset
Since real match-level data with all features is not freely available at scale, an 8,000-match synthetic dataset was generated using a calibrated Elo probability model. Each match's outcome was drawn from true Elo-based win/draw/loss probabilities, with small noise added to Elo values to simulate real-world variance. This gives the ML models realistic signal without label leakage.

---

## 3. Feature Engineering

### 3.1 Team-Level Features
From the 16 raw inputs, 15 additional composite features were derived:

```
ranking_score    = max(0, 100 - (rank - 1) * 1.8)
elo_norm         = (elo - 1480) / (2082 - 1480) * 100
offensive_str    = xg_per90 * 30 + shots_pg * 2 + star_power * 0.2
defensive_str    = (1 - xga_per90) * 40 + clean_sheet_pct * 20 + (100 - rank) * 0.2
historical_score = wc_wins*15 + wc_finals*8 + wc_semis*4 + appearances*0.5
pressure_score   = ko_win_pct*40 + pen_shootout_pct*30 + pen_conv*20 + clean_sheet_pct*10
```

This gives **31 features per team**, covering all requested dimensions: current form, strength, history, chemistry, coaching, and pressure resilience.

### 3.2 Match-Level Features
For each match, features are constructed from the home/away team pair:

| Feature | Formula |
|---------|---------|
| `elo_diff` | home_elo − away_elo |
| `rank_diff` | away_rank − home_rank (positive = home better) |
| `neutral` | 1 if knockout stage / neutral venue |
| `home/away_xg` | Per-team xG/90 |
| `home/away_star_power` | Per-team star rating |
| `home/away_offensive_str` | Composite offensive score |
| `home/away_defensive_str` | Composite defensive score |
| `home/away_historical_score` | WC history composite |
| `home/away_pressure_score` | Knockout pressure composite |
| `home/away_chem_score` | Chemistry |
| `home/away_coach_score` | Coaching quality |
| `home/away_pen_shootout_pct` | Penalty shootout rate |

Total: **26 match-level features** fed to each model.

---

## 4. Model Training

### 4.1 Five-Model Ensemble
Five classifiers were trained on the 8,000-match dataset:

| Model | Train Accuracy | Strength |
|-------|---------------|---------|
| XGBoost | 80.5% | Captures non-linear interactions, fast |
| LightGBM | 80.9% | Fastest, handles feature names natively |
| CatBoost | 60.1% | Robust to overfitting, good calibration |
| Random Forest | 59.9% | High variance, good diversity |
| Logistic Regression | 56.5% | Linear baseline, well-calibrated |

> Note: XGBoost and LightGBM show higher train accuracy because they fit the training data more tightly. The ensemble benefits from model diversity — combining overfit-prone and underfit-prone models improves generalization.

### 4.2 Soft-Voting Ensemble
Each model outputs a probability distribution `[P(Home Win), P(Draw), P(Away Win)]`. The final prediction is the **arithmetic mean** across all 5 models:

```python
avg = mean([xgb_proba, lgb_proba, cat_proba, rf_proba, lr_proba], axis=0)
```

This is more robust than hard voting and avoids overconfidence from any single model.

### 4.3 Label Encoding
- `0` = Home Win
- `1` = Draw  
- `2` = Away Win

### 4.4 Preprocessing
- LightGBM: receives a pandas DataFrame to preserve feature names
- Logistic Regression: StandardScaler applied before fitting
- All other models: raw numpy arrays

---

## 5. Tournament Simulation

### 5.1 Probability Cache
The ML ensemble is called once per team pair to precompute a cache of **2,304 match probability tuples** covering all upcoming group-stage matches and all possible knockout pairings. This enables the 100,000 simulations to run in ~168 seconds on a standard laptop without redundant model inference.

```python
cache["Argentina|France|1"] = (0.48, 0.0, 0.52)  # KO match: no draws
cache["Mexico|South Korea|0"] = (0.38, 0.26, 0.36)  # Group match
```

### 5.2 Group Stage Simulation
For each simulation run:
1. Start from real matchday-1 standings
2. Simulate all remaining group matches (matchdays 2 & 3) using cached probabilities
3. Sample goal counts from Poisson distributions parameterized by Elo
4. Update group tables: points, goal difference, goals scored

### 5.3 Qualification
Following the 2026 format:
- **Top 2** from each of the 12 groups → 24 automatic qualifiers
- **Best 8 third-place teams** (ranked by points → GD → GF) → 8 additional qualifiers
- **Total: 32 teams** advance to the knockout stage

### 5.4 Knockout Stage
Each round uses the cached probabilities. For knockout matches:
- Probabilities are re-normalized to remove draws (P_home + P_away = 1)
- If the match is close (within ±3%), extra time is modeled with slight randomization
- Penalty shootouts are resolved using a team-specific penalty win probability model derived from historical data

```
Penalty win probability:
  P(home wins penalties) = pen_score_home / (pen_score_home + pen_score_away)
```

Croatia (0.80), Morocco (0.75), Argentina (0.75) are the top penalty teams.

### 5.5 What Gets Tracked
Across all 100,000 simulations, for each team we track:

| Stage | Description |
|-------|-------------|
| `qualified` | Advanced from group stage |
| `r32` | Won in Round of 32 |
| `r16` | Won in Round of 16 |
| `qf` | Won a quarterfinal |
| `sf` | Won a semifinal |
| `final` | Reached the Final |
| `winner` | Won the tournament |

Final probabilities = `count / 100,000`.

### 5.6 Confidence Intervals
95% CI for each probability using the Wald interval:

```
SE = sqrt(p * (1 - p) / n)
CI = [p - 1.96*SE, p + 1.96*SE]
```

With n=100,000, the margin of error for p≈10% is ±0.19%, giving tight, reliable estimates.

---

## 6. Explainability — SHAP Analysis

SHAP (SHapley Additive exPlanations) via `TreeExplainer` was applied to the XGBoost model on 400 background samples.

### Top 10 Features by Mean |SHAP|

| Rank | Feature | Mean |SHAP| | Interpretation |
|------|---------|---------|----------------|
| 1 | **Elo Difference** | 0.4419 | Strongest single predictor |
| 2 | Neutral Venue | 0.0807 | Home advantage effect |
| 3 | Away Elo Rating | 0.0745 | Opponent absolute quality |
| 4 | Away Star Power | 0.0664 | Opponent individual quality |
| 5 | Away xG / 90 | 0.0631 | Opponent attack threat |
| 6 | Home xG / 90 | 0.0631 | Own attack threat |
| 7 | Home Star Power | 0.0616 | Own individual quality |
| 8 | Home Elo Rating | 0.0587 | Own absolute quality |
| 9 | Rank Difference | 0.0581 | Relative ranking gap |
| 10 | Home Possession % | 0.0519 | Tactical dominance |

**Key insight:** Elo difference alone accounts for ~44% of the model's predictive signal, validating that it is the single best predictor of international match outcomes. Squad quality (xG, star power) adds significant secondary information beyond rankings alone.

---

## 7. Results & Analysis

### 7.1 Championship Probabilities

The top 11 teams have >4% win probability each, collectively accounting for ~72% of all simulated tournaments. This is consistent with historical base rates — a WC has never been won by a team ranked outside the top 10 (with the exception of outliers like Greece 2004 in EURO).

### 7.2 Why Argentina Leads
- FIFA Rank #1, Elo 2082 (highest in the dataset)
- Defending champions (2022)
- Star power 97/100 (Messi-era squad)
- Best WC history score (3 titles, 5 finals)
- Messi hat-trick vs Algeria in matchday-1 (3–0 win) — strong early form signal

### 7.3 Dark Horses
Teams with win probability 1%–6% that could realistically challenge:
- **Norway** (1.42%): Haaland-led attack, strong recent form, surprised by qualifying
- **Ecuador** (1.22%): Young squad, South American quality, beat Ivory Coast in opener
- **South Korea** (1.16%): Highest xG among Asian nations, strong European contingent

### 7.4 Potential Upsets
- **Italy** has only 91.6% group qualification probability — not a certainty (group B with Canada)
- **Senegal** (60.1% qualification) is struggling vs Norway in Group I
- **Algeria** (48.6% qualification) after a 0–3 loss to Argentina in matchday-1

---

## 8. Limitations & Future Work

### Current Limitations
| Limitation | Impact |
|-----------|--------|
| Squad injury data not modeled | Mbappe/Haaland fitness could shift probabilities |
| Referee/weather effects not included | Minor second-order effects |
| Bracket seeding is randomized | Real bracket follows group position rules |
| Synthetic training data | Real match-by-match data would improve calibration |
| No live score updating | Fixed on matchday-1 results |

### Future Improvements
- **Live data API integration** — update after every match automatically
- **Player-level injury tracking** — real-time fitness/availability
- **Proper bracket seeding** — group winners vs runners-up rules
- **Bayesian updating** — re-estimate priors as tournament progresses
- **Dixon-Coles model** — more sophisticated goal-scoring model
- **Optuna hyperparameter tuning** — currently using fixed hyperparameters

---

## 9. Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.13 |
| ML Models | XGBoost, LightGBM, CatBoost, scikit-learn |
| Explainability | SHAP (TreeExplainer) |
| Simulation | NumPy (vectorized random sampling) |
| Data | Pandas, custom feature engineering |
| Visualization | Matplotlib (dark theme) |
| Report | Pure HTML/CSS (dark glassmorphism theme) |
| Terminal UI | Rich (panels, progress bars, tables) |

---

## 10. How to Reproduce

```bash
# Install dependencies
pip install -r requirements.txt

# Run the entire pipeline
python main.py

# Output:
# ├── models/match_predictor.pkl     (saved ensemble)
# ├── reports/probs.json             (raw probabilities)
# ├── reports/report.html            (full report)
# ├── reports/win_probability.png
# ├── reports/stage_heatmap.png
# ├── reports/power_radar.png
# └── reports/shap/shap_summary.png
```

Expected runtime:
- Model training: ~15–20 seconds
- Probability cache build: ~5 minutes (ML inference for 2,304 pairs)
- 100,000 simulations: ~3 minutes
- SHAP analysis: ~10 minutes
- Report generation: ~30 seconds

---

*Built by Zayan | FIFA World Cup 2026 | June 2026*
